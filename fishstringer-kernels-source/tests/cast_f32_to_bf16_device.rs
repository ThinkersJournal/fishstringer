// SPDX-License-Identifier: MIT OR Apache-2.0
//! `cast_f32_to_bf16.slang` against a CPU round-to-nearest-even reference, bit for bit, on every Vulkan compute device.
//!
//! The vector set covers ties (even and odd), values just under and over a tie, NaN payloads (including `0x7F800001`,
//! which must stay a NaN), infinities, zeros, subnormals and the largest finite value, plus a dense pseudo-random
//! sweep. Needs `slangc` (`SLANGC`, `VULKAN_SDK` or `PATH`) and a Vulkan driver; each device is reported by name and
//! driver version. Test-only: dev-dependency, never published.

use std::path::PathBuf;
use std::process::Command;
use vulkane::safe::*;

type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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
        0x8000_0000, // +-0
        0x3F80_0000,
        0xBF80_0000, // +-1
        0x3F80_8000, // tie, even neighbour below (1.0 + half ulp of bf16)
        0x3F81_8000, // tie, odd neighbour below: rounds up
        0x3F80_7FFF,
        0x3F80_8001,
        0x3F81_7FFF,
        0x3F81_8001, // either side of a tie
        0x7F7F_FFFF,
        0xFF7F_FFFF, // largest finite: a tie-or-above rounds to infinity
        0x7F7F_8000,
        0x7F7F_7FFF,
        0x7F80_0000,
        0xFF80_0000, // +-inf
        0x7F80_0001,
        0xFF80_0001, // NaN with the lowest payload bit only
        0x7F80_8000,
        0x7FBF_FFFF,
        0xFFC1_2345,
        0x7FC0_0000,
        0xFFC0_0000,
        0x7FFF_FFFF,
        0xFFFF_FFFF, // more NaN payloads
        0x7FA0_0000,
        0x7F81_0000,
        0x7FFF_8000,
        0x7FFF_0001,
        0x7FC0_0001,
        0x0000_0001,
        0x8000_0001, // smallest subnormals
        0x0000_8000,
        0x0000_8001,
        0x0001_8000,
        0x007F_FFFF,
        0x807F_FFFF, // subnormal ties, largest subnormal
        0x0080_0000,
        0x0080_8000, // smallest normal, its tie
    ];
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

/// `slangc` runs. Without it the test skips by name, unless `FISHSTRINGER_REQUIRE_SLANGC` is set (CI with a pinned slangc).
fn slangc_runs() -> bool {
    Command::new(slangc()).arg("-v").output().is_ok()
}

fn spirv() -> R<Vec<u8>> {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels/cast_f32_to_bf16.slang");
    let out = std::env::temp_dir().join("fishstringer-cast-f32-to-bf16.spv");
    let r = Command::new(slangc())
        .arg(&src)
        .args([
            "-profile", "glsl_450", "-entry", "main", "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(&out)
        .output()?;
    if !r.status.success() {
        return Err(format!(
            "slangc failed: {}{}",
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
fn the_f32_to_bf16_cast_matches_cpu_round_to_nearest_even_on_every_vulkan_device() -> R<()> {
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
    let spv = spirv()?;
    let host = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT;
    let Ok(inst) = Instance::new(InstanceCreateInfo {
        application_name: Some("cast-bf16"),
        api_version: ApiVersion::V1_0,
        ..Default::default()
    }) else {
        eprintln!("skipping: no Vulkan instance");
        return Ok(());
    };
    let mut ran = 0;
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
        let sm = ShaderModule::from_spirv_bytes(&device, &spv)?;
        let pipe = ComputePipeline::new(&device, &layout, &sm, "main")?;
        let cp = CommandPool::new(&device, qf)?;
        let fence = Fence::new(&device)?;

        let in_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let out_len = (n / 2 * 4) as u64;
        let (ib, mut im) = buf(
            &pd,
            &device,
            in_bytes.len() as u64,
            BufferUsage::STORAGE_BUFFER,
            host,
        )?;
        im.map()?.as_slice_mut()[..in_bytes.len()].copy_from_slice(&in_bytes);
        let (ob, mut om) = buf(&pd, &device, out_len, BufferUsage::STORAGE_BUFFER, host)?;
        om.map()?.as_slice_mut()[..out_len as usize].fill(0xAA);
        let (ub, mut um) = buf(&pd, &device, 16, BufferUsage::UNIFORM_BUFFER, host)?;
        {
            let mut p = [0u8; 16];
            p[..4].copy_from_slice(&(n as u32).to_le_bytes());
            um.map()?.as_slice_mut()[..16].copy_from_slice(&p);
        }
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
            r.dispatch(((n / 2) as u32).div_ceil(256), 1, 1);
            r.end()?;
        }
        fence.reset()?;
        queue.submit(&[&cb], Some(&fence))?;
        fence.wait(u64::MAX)?;
        let got: Vec<u16> = om.map()?.as_slice()[..out_len as usize]
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let bad: Vec<String> = (0..n)
            .filter(|&i| got[i] != want[i])
            .take(8)
            .map(|i| {
                format!(
                    "in {:#010x}: got {:#06x} want {:#06x}",
                    bits[i], got[i], want[i]
                )
            })
            .collect();
        println!(
            "{name}: {n} vectors, {} differ",
            (0..n).filter(|&i| got[i] != want[i]).count()
        );
        assert!(bad.is_empty(), "{name}: {}", bad.join("; "));
        ran += 1;
    }
    if ran == 0 {
        eprintln!("skipping: no Vulkan compute device");
    }
    Ok(())
}
