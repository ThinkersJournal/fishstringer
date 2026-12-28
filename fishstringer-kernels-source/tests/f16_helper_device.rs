// SPDX-License-Identifier: MIT OR Apache-2.0
//! The elementwise path's f16 helpers (`F16_HELPERS` in `fishstringer-slang-emit`) against the `half` crate, bit for bit, on
//! every Vulkan compute device: every one of the 65536 f16 patterns widened, and narrowing of ties, neighbours of every
//! f16 value, NaNs, infinities, subnormals and a pseudo-random sweep. The helpers are cut out of the emitter's source, so
//! the test follows the emitter and not a copy. Needs `slangc` (`SLANGC`, `VULKAN_SDK` or `PATH`) and a Vulkan driver.
//! Test-only: dev-dependency, never published.

use std::path::PathBuf;
use std::process::Command;
use vulkane::safe::*;

type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The text of the `F16_HELPERS` constant in the emitter.
fn helpers() -> R<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fishstringer-slang-emit/src/kernel_lower.rs");
    let src = std::fs::read_to_string(path)?.replace("\r\n", "\n");
    let open = "const F16_HELPERS: &str = \"";
    let at = src.find(open).ok_or("no F16_HELPERS")? + open.len();
    let end = src[at..].find("\";\n").ok_or("unterminated F16_HELPERS")? + at;
    Ok(src[at..end].to_string())
}

/// Each input word is widened (its low 16 bits) and narrowed (all 32 bits as a `float`); two output words per input.
fn wrapper(helpers: &str) -> String {
    format!(
        "{helpers}\n\
         struct Params {{ uint n; uint _pad; }};\n\
         [[vk::binding(0, 0)]] StructuredBuffer<uint> input;\n\
         [[vk::binding(1, 0)]] RWStructuredBuffer<uint> output;\n\
         [[vk::binding(2, 0)]] ConstantBuffer<Params> p;\n\
         [shader(\"compute\")]\n[numthreads(64, 1, 1)]\n\
         void main(uint3 gid : SV_DispatchThreadID) {{\n\
             if (gid.x >= p.n) return;\n\
             output[2u * gid.x] = asuint(f16_to_f32_((uint16_t)(input[gid.x] & 0xffffu)));\n\
             output[2u * gid.x + 1u] = (uint)f32_to_f16_(asfloat(input[gid.x]));\n\
         }}\n"
    )
}

/// (widened `f32` bits of the low half, narrowed f16 bits of the whole word), by the `half` crate.
fn want(x: u32) -> (u32, u32) {
    (
        half::f16::from_bits(x as u16).to_f32().to_bits(),
        u32::from(half::f16::from_f32(f32::from_bits(x)).to_bits()),
    )
}

fn vectors() -> Vec<u32> {
    // Every f16 pattern, as a word of its own (the widening input).
    let mut v: Vec<u32> = (0..=0xFFFFu32).collect();
    // Around every finite f16 value: itself, the tie above it, and one f32 step each side of the tie.
    for h in 0..0x7C00u16 {
        let a = half::f16::from_bits(h).to_f32();
        let b = if h == 0x7BFF {
            65536.0
        } else {
            half::f16::from_bits(h + 1).to_f32()
        };
        let mid = ((a + b) * 0.5).to_bits();
        for m in [a.to_bits(), mid - 1, mid, mid + 1] {
            v.push(m);
            v.push(m | 0x8000_0000);
        }
    }
    for sign in [0u32, 0x8000_0000] {
        for bit in 0..23 {
            v.push(sign | 0x7F80_0000 | (1 << bit)); // NaNs
        }
        v.extend([sign, sign | 0x7F80_0000, sign | 0x7FFF_FFFF, sign | 1]);
        v.extend([sign | 0x3300_0000, sign | 0x3300_0001, sign | 0x7F7F_FFFF]);
    }
    let mut s = 0x9E37_79B9u32;
    for _ in 0..8192 {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v.push(s);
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

/// `slangc` runs. Without it the test skips by name, unless `FISHSTRINGER_REQUIRE_SLANGC` is set (CI with a pinned slangc).
fn slangc_runs() -> bool {
    Command::new(slangc()).arg("-v").output().is_ok()
}

fn spirv(kernel: &str, source: &str) -> R<Vec<u8>> {
    let dir = std::env::temp_dir().join("fishstringer-f16-helper");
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
fn f16_helpers_match_the_half_crate_on_every_vulkan_device() -> R<()> {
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
    let want: Vec<u32> = bits
        .iter()
        .flat_map(|&b| <[u32; 2]>::from(want(b)))
        .collect();
    let modules = [("f16", spirv("f16", &wrapper(&helpers()?))?)];
    let host = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT;
    let Ok(inst) = Instance::new(InstanceCreateInfo {
        application_name: Some("f16-helper"),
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
        let out_len = (n * 8) as u64;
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
            let bad: Vec<usize> = (0..2 * n).filter(|&i| got[i] != want[i]).collect();
            println!("{name}: {kernel}: {n} vectors, {} differ", bad.len());
            if let Some(&i) = bad.first() {
                failures.push(format!(
                    "{name}: {kernel}: {} differ, first in {:#010x}: got {:#010x} want {:#010x} ({} output)",
                    bad.len(),
                    bits[i / 2],
                    got[i],
                    want[i],
                    ["widen", "narrow"][i % 2]
                ));
            }
        }
        ran += 1;
    }
    if ran == 0 {
        eprintln!("skipping: no Vulkan compute device");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
