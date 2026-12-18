// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `f32_to_bf16_bits` helper in each bf16 kernel against a CPU round-to-nearest-even reference, bit for bit, on
//! every Vulkan compute device.
//!
//! Each kernel's helper is cut out of its source file (so the test follows the kernel, not a copy), wrapped in a
//! one-entry compute shader and run over ties, NaN payloads (every single mantissa bit, every combination of mantissa
//! bits 19 to 22 alone, a sweep of the rest), infinities, zeros, subnormals and a pseudo-random sweep. Needs `slangc`
//! (`SLANGC`, `VULKAN_SDK` or `PATH`) and a Vulkan driver. Test-only: dev-dependency, never published.

use std::path::PathBuf;
use std::process::Command;
use vulkane::safe::*;

type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Every kernel that carries the helper, by file stem.
const KERNELS: &[&str] = &[
    "affine_bf16",
    "binary_bf16",
    "cast_f32_to_bf16",
    "cast_f8e4m3_to_bf16",
    "cumsum_bf16",
    "index_add_bf16",
    "layer_norm_last_dim_backward_bf16",
    "layer_norm_last_dim_bf16",
    "pad_backward_reflect_bf16",
    "pad_backward_replicate_bf16",
    "reduce_bf16",
    "reduce_last_dim_bf16",
    "rms_norm_last_dim_bf16",
    "rope_bf16",
    "scatter_add_bf16",
    "softmax_bf16",
    "softmax_last_dim_backward_bf16",
    "unary_bf16",
];

/// f32 to bf16 bits: round to nearest, ties to even; a NaN keeps its sign and upper payload bits and is made quiet (the half crate's rule).
fn cpu_bf16(x: u32) -> u16 {
    if (x >> 23) & 0xFF == 0xFF && x & 0x007F_FFFF != 0 {
        return ((x >> 16) | 0x0040) as u16;
    }
    let lsb = (x >> 16) & 1;
    (x.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

fn vectors() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0x0000_0000,
        0x7FBF_FFFF,
        0x7FFF_FFFF,
        0xFFC1_2345,
        0x8000_0000,
        0x3F80_0000,
        0xBF80_0000,
        0x3F80_8000,
        0x3F81_8000,
        0x3F80_7FFF,
        0x3F80_8001,
        0x3F81_7FFF,
        0x3F81_8001,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
        0x7F7F_8000,
        0x7F7F_7FFF,
        0x7F80_0000,
        0xFF80_0000,
        0x0000_0001,
        0x8000_0001,
        0x0000_8000,
        0x0000_8001,
        0x0001_8000,
        0x007F_FFFF,
        0x807F_FFFF,
        0x0080_0000,
        0x0080_8000,
    ];
    for sign in [0u32, 0x8000_0000] {
        let nan = sign | 0x7F80_0000;
        for bit in 0..23 {
            v.push(nan | (1 << bit)); // every single mantissa bit
        }
        for hi in 0..16u32 {
            v.push(nan | (hi << 19)); // mantissa bits 19 to 22 alone (hi = 0 is infinity)
        }
        v.push(nan | 0x007F_FFFF);
        let mut m = 1u32;
        while m < 0x80_0000 {
            v.push(nan | m);
            m += 0x1_0101;
        }
    }
    let mut s = 0x9E37_79B9u32;
    for _ in 0..4096 {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v.push(s);
        v.push(s & 0xFFFF_0000 | 0x8000); // an exact tie on a random high half
    }
    if v.len() % 2 == 1 {
        v.push(0);
    }
    v
}

fn slangc() -> PathBuf {
    if let Ok(p) = std::env::var("SLANGC") {
        return p.into();
    }
    if let Ok(sdk) = std::env::var("VULKAN_SDK") {
        for sub in ["Bin", "bin"] {
            for exe in ["slangc.exe", "slangc"] {
                let p = PathBuf::from(&sdk).join(sub).join(exe);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    "slangc".into()
}

/// The text of `f32_to_bf16_bits` in `kernel`, from its signature to the closing brace at column 0.
fn helper_of(kernel: &str) -> std::result::Result<String, String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("kernels/{kernel}.slang"));
    let src = std::fs::read_to_string(&path)
        .map_err(|e| format!("{kernel}: {e}"))?
        .replace("\r\n", "\n");
    let at = src
        .find("f32_to_bf16_bits(float ")
        .ok_or_else(|| format!("{kernel}: no f32_to_bf16_bits helper"))?;
    let start = src[..at].rfind('\n').map_or(0, |i| i + 1); // the signature's line, whatever the parameter is called
    let end = src[start..]
        .find("\n}\n")
        .ok_or_else(|| format!("{kernel}: helper has no closing brace"))?
        + start
        + 2;
    Ok(src[start..end].to_string())
}

fn wrapper(helper: &str) -> String {
    format!(
        "{helper}\n\
         struct Params {{ uint n; uint _pad; }};\n\
         [[vk::binding(0, 0)]] StructuredBuffer<uint> input;\n\
         [[vk::binding(1, 0)]] RWStructuredBuffer<uint> output;\n\
         [[vk::binding(2, 0)]] ConstantBuffer<Params> p;\n\
         [shader(\"compute\")]\n[numthreads(64, 1, 1)]\n\
         void main(uint3 gid : SV_DispatchThreadID) {{\n\
             if (gid.x >= p.n) return;\n\
             output[gid.x] = (uint)f32_to_bf16_bits(asfloat(input[gid.x]));\n\
         }}\n"
    )
}

/// `slangc` runs. Without it the test skips by name, unless `FISHSTRINGER_REQUIRE_SLANGC` is set (CI with a pinned slangc).
fn slangc_runs() -> bool {
    Command::new(slangc()).arg("-v").output().is_ok()
}

fn spirv(kernel: &str, source: &str) -> R<Vec<u8>> {
    let dir = std::env::temp_dir().join("fishstringer-bf16-helper");
    std::fs::create_dir_all(&dir)?;
    let src = dir.join(format!("{kernel}.slang"));
    let out = dir.join(format!("{kernel}.spv"));
    std::fs::write(&src, source)?;
    let r = Command::new(slangc())
        .arg(&src)
        .args([
            "-profile", "glsl_450", "-entry", "main", "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(&out)
        .output()?;
    if !r.status.success() {
        return Err(format!(
            "{kernel}: slangc failed: {}{}",
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        )
        .into());
    }
    Ok(std::fs::read(&out)?)
}

fn buf(
    pd: &PhysicalDevice,
    d: &Device,
    size: u64,
    usage: BufferUsage,
    p: MemoryPropertyFlags,
) -> R<(Buffer, DeviceMemory)> {
    let b = Buffer::new(d, BufferCreateInfo { size, usage })?;
    let req = b.memory_requirements();
    let ty = pd
        .find_memory_type(req.memory_type_bits, p)
        .ok_or("no memory type")?;
    let m = DeviceMemory::allocate(d, req.size, ty)?;
    b.bind_memory(&m, 0)?;
    Ok((b, m))
}

#[test]
fn every_bf16_kernel_helper_matches_cpu_round_to_nearest_even_on_every_vulkan_device() -> R<()> {
    if !slangc_runs() {
        assert!(
            std::env::var_os("FISHSTRINGER_REQUIRE_SLANGC").is_none(),
            "FISHSTRINGER_REQUIRE_SLANGC is set but `slangc` could not be run"
        );
        eprintln!("skipping: `slangc` not found");
        return Ok(());
    }
    let bits = vectors();
    let n = bits.len();
    let want: Vec<u16> = bits.iter().map(|&b| cpu_bf16(b)).collect();
    let mut modules = Vec::new();
    for k in KERNELS {
        modules.push((*k, spirv(k, &wrapper(&helper_of(k)?))?));
    }
    let host = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT;
    let Ok(inst) = Instance::new(InstanceCreateInfo {
        application_name: Some("bf16-helper"),
        api_version: ApiVersion::V1_0,
        ..Default::default()
    }) else {
        eprintln!("skipping: no Vulkan instance");
        return Ok(());
    };
    let mut ran = 0;
    let mut failures: Vec<String> = Vec::new();
    for pd in inst.enumerate_physical_devices()? {
        let Some(qf) = pd.find_queue_family(QueueFlags::COMPUTE) else {
            continue;
        };
        let props = pd.properties();
        let name = format!(
            "{} [driver={:#x}]",
            props.device_name(),
            props.driver_version()
        );
        let device = pd.create_device(DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo::single(qf)],
            ..Default::default()
        })?;
        let queue = device.get_queue(qf, 0);
        let bind = |binding, descriptor_type| DescriptorSetLayoutBinding {
            binding,
            descriptor_type,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        };
        let sl = DescriptorSetLayout::new(
            &device,
            &[
                bind(0, DescriptorType::STORAGE_BUFFER),
                bind(1, DescriptorType::STORAGE_BUFFER),
                bind(2, DescriptorType::UNIFORM_BUFFER),
            ],
        )?;
        let layout = PipelineLayout::new(&device, &[&sl])?;
        let cp = CommandPool::new(&device, qf)?;
        let fence = Fence::new(&device)?;
        let in_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let out_len = (n * 4) as u64;
        let (ib, mut im) = buf(
            &pd,
            &device,
            in_bytes.len() as u64,
            BufferUsage::STORAGE_BUFFER,
            host,
        )?;
        im.map()?.as_slice_mut()[..in_bytes.len()].copy_from_slice(&in_bytes);
        let (ub, mut um) = buf(&pd, &device, 16, BufferUsage::UNIFORM_BUFFER, host)?;
        {
            let mut p = [0u8; 16];
            p[..4].copy_from_slice(&(n as u32).to_le_bytes());
            um.map()?.as_slice_mut()[..16].copy_from_slice(&p);
        }
        let mut worst = 0usize;
        for (kernel, spv) in &modules {
            let (ob, mut om) = buf(&pd, &device, out_len, BufferUsage::STORAGE_BUFFER, host)?;
            om.map()?.as_slice_mut()[..out_len as usize].fill(0xAA);
            let sm = ShaderModule::from_spirv_bytes(&device, spv)?;
            let pipe = ComputePipeline::new(&device, &layout, &sm, "main")?;
            let pool = DescriptorPool::new(
                &device,
                1,
                &[
                    DescriptorPoolSize {
                        descriptor_type: DescriptorType::STORAGE_BUFFER,
                        descriptor_count: 2,
                    },
                    DescriptorPoolSize {
                        descriptor_type: DescriptorType::UNIFORM_BUFFER,
                        descriptor_count: 1,
                    },
                ],
            )?;
            let set = pool.allocate(&sl)?;
            set.write_buffer(
                0,
                DescriptorType::STORAGE_BUFFER,
                &ib,
                0,
                in_bytes.len() as u64,
            );
            set.write_buffer(1, DescriptorType::STORAGE_BUFFER, &ob, 0, out_len);
            set.write_buffer(2, DescriptorType::UNIFORM_BUFFER, &ub, 0, 16);
            let mut cb = cp.allocate_primary()?;
            {
                let mut r = cb.begin()?;
                r.bind_compute_pipeline(&pipe);
                r.bind_compute_descriptor_sets(&layout, 0, &[&set]);
                r.dispatch((n as u32).div_ceil(64), 1, 1);
                r.end()?;
            }
            fence.reset()?;
            queue.submit(&[&cb], Some(&fence))?;
            fence.wait(u64::MAX)?;
            let got: Vec<u32> = om.map()?.as_slice()[..out_len as usize]
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let bad: Vec<usize> = (0..n).filter(|&i| got[i] != u32::from(want[i])).collect();
            println!("{name}: {kernel}: {n} vectors, {} differ", bad.len());
            if let Some(&i) = bad.first() {
                failures.push(format!(
                    "{name}: {kernel}: {} differ, first in {:#010x}: got {:#06x} want {:#06x}",
                    bad.len(),
                    bits[i],
                    got[i],
                    want[i]
                ));
            }
            worst = worst.max(bad.len());
        }
        let _ = worst;
        ran += 1;
    }
    if ran == 0 {
        eprintln!("skipping: no Vulkan compute device");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
