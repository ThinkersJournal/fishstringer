# Design note: a device profile for the Slang emitter (ROADMAP row 22)

Status: slice 1 is built as `Slang::lower_kernel_for_device`, over Unpopped's `DeviceLimits` and `check_device_limits`
(0.94.0); slices 2 and 3 are not built. Facts are read at `04ef255` (0.24.0) with `unpopped` 0.91.0.

## What can be tuned today

There are three sources of Slang here, and they differ in who owns the shape.

| Source | Where the shape comes from | Can a profile change it? |
|---|---|---|
| `Slang::lower_kernel` | `[numthreads]` is the kernel's `LaunchShape::block`, copied verbatim; shared array extents are the kernel's allocations | **No.** Thread and block ids and shared indexing are written against that shape, so a different one is a different kernel. The emitter can only check that it fits |
| `Slang::lower` (scalar elementwise) | a fixed `[numthreads(256, 1, 1)]` in the emitter | Yes. Each thread does one element, so any width gives the same results. The caller computes the group count from the width, so the width must be reported back |
| Hand-written kernels (`fishstringer-kernels-source`) | literals and `static const` in each file; most are 256 wide; no specialization constants | Only by making a constant a specialization constant or building variants. Either changes shipped `.spv` |

So "tune tile and workgroup shapes" for a `lower_kernel` kernel belongs to whoever **builds** the kernel (Unpopped, or Fuel
through it): they read the profile and choose the `LaunchShape` and tile sizes. The emitter's part is to say no, by name,
before the driver does.

## Proposal, in slices

1. **Fit check.** A `DeviceProfile` passed by the caller. `lower_kernel` returns a typed decline when the block exceeds
   the workgroup limits, static shared allocations exceed shared memory, or a stated subgroup size is outside the
   device's range. Without a profile, output is byte-identical to today's.
2. **Elementwise width.** `lower` picks the width from the profile and reports it in the returned interface. Default
   stays 256. Needs a measurement showing some width beats 256 on some card; without one, do not build it.
3. **Hand-written kernels.** One kernel at a time, only where a measurement shows a gain.

Draft shape for slice 1:

```rust
#[non_exhaustive]
pub struct DeviceProfile {
    pub max_workgroup_size: [u32; 3],
    pub max_workgroup_invocations: u32,
    pub max_shared_bytes: u32,
    pub subgroup_size: (u32, u32), // min, max
}
```

Cooperative matrix and int8 dot are left out of the first slice: nothing the emitter writes would read them yet, and
cooperative matrix shapes need the capability data ROADMAP row 18 waits on. The existing holds in
`SLANG_EMISSION_COVERAGE.md` are unchanged by this note.

## Limits read from two cards

`vulkaninfo`, 2026-12-10, one laptop. These are reported limits, not performance measurements.

| | RTX 4070 Laptop (driver 621.47) | Radeon 610M (driver 26.11.2) |
|---|---|---|
| `maxComputeSharedMemorySize` | 49152 | 32768 |
| `maxComputeWorkGroupInvocations` | 1024 | 1024 |
| subgroup size, min to max | 32 to 32 | 32 to 64 |
| `cooperativeMatrix` | true | true |
| 4x8-bit packed signed dot accelerated | true | true |

Tesla P40, Arc A770 and Radeon VII / MI50 are not measured.

## A case the fit check would catch

`flash_attention.slang` declares 8480 `float`s of `groupshared` (four 16×128 tiles, one 16×16, two of 16): **33920
bytes**. That is over the 610M's 32768 and under the 4070's 49152. This is from the declarations; the kernel was not run
on either card. Fuel does not route this kernel today (ROADMAP row 21).

## Answers (2026-12-10, relayed by the kernel cluster PM; read, not run)

- **Fuel** (at `15552ed4e`): wants slice 1's typed decline, since it checks none of these limits itself; slices 2 and 3
  only with a measurement. It can fill the subgroup range now (through `vulkane`'s size control, absent below Vulkan 1.3).
  It reads none of the other three fields, and `vulkane` has no safe accessor for them yet (Fuel has asked for getters).
- **Unpopped** (0.91.0): the limits type should be Unpopped's, so this crate does **not** define `DeviceProfile`. Its
  builders will not pick a `LaunchShape` from it; the caller passes the shape, and any measured chooser would be a
  separate function that offers candidates. Its existing `check_launch_limits` and `check_shared_size` over
  `capability::TargetCapabilities` cover most of slice 1. What is missing for Vulkan: per-axis block limits, the
  subgroup range, and a constructor that does not ask for CUDA-only fields. Unpopped will add a roadmap row for a
  neutral limits type and check.

Unpopped has since published that type (`capability::DeviceLimits`) and check (`kernel_interface::check_device_limits`),
and slice 1 uses them. The draft struct above was not built.
