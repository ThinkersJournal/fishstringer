# Design note: a device profile for the Slang emitter (ROADMAP row 22)

Status: slice 1 is built as `Slang::lower_kernel_for_device`, over Unpopped's `DeviceLimits` and `check_device_limits`
(0.94.0); slice 2 is built as `Slang::lower_spirv_with_width` (the caller states the width); slice 3 has six kernels, `matmul_tile8.slang`, `qmatvec_q4_0_word.slang`, `matmul_q4_0_tiled_word.slang`,
`qmatvec_q8_0_word.slang`, `qmatvec_q6_k_word.slang` and `qmatvec_q4_k_word.slang`. Facts are read at `04ef255` (0.24.0) with `unpopped` 0.91.0.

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

## Elementwise width, measured (2026-12-11)

GPU timestamps around one dispatch, device-local buffers, two `float` inputs and one output in the shape `lower`
writes, hand-written for the benchmark (not taken from the emitter) and compiled with `slangc` to SPIR-V. 40 timed
runs per cell with the widths interleaved; the whole benchmark was run twice. RTX 4070 Laptop (driver 621.47) and
Radeon 610M. Two bodies: `add` is `a + b`; `math` is `tanh(exp(a) * sqrt(b)) + log(a + b)`.

Median time at 16777216 elements, relative to width 256 (first run / second run; below 1 is faster):

| Card, body | 32 | 64 | 128 | 512 | 1024 |
|---|---|---|---|---|---|
| 610M, `math` | 0.963 / 0.962 | 0.968 / 0.966 | 0.978 / 0.974 | 1.037 / 1.025 | 1.057 / 1.063 |
| 610M, `add` | 1.028 / 1.004 | 1.031 / 1.000 | 1.019 / 1.009 | 1.014 / 1.003 | 0.991 / 0.988 |
| RTX 4070, `math` | 1.001 / 1.185 | 1.001 / 1.001 | 1.000 / 0.999 | 1.001 / 0.999 | 0.988 / 0.985 |
| RTX 4070, `add` | 1.009 / 1.009 | 1.000 / 0.998 | 1.000 / 0.999 | 1.002 / 1.001 | 1.008 / 1.007 |

- The one gain seen in both runs and above 2% is the 610M on `math`: widths 32 and 64 are 3 to 4% faster than 256.
  At 262144 elements the same direction shows (0.968 to 0.972).
- The RTX 4070 `math` figure at width 32 did not repeat (its second run had a wide spread).
- At 4096 elements the 4070's times are a few microseconds in steps of about one, too coarse to compare.

So slice 2 is built as a width the **caller** states, `Slang::lower_spirv_with_width`; the default stays 256. The
emitter does not pick a width from device limits: one card and one body are not enough to write that rule.

## Matrix multiply shape, measured (2026-12-12)

GPU timestamps around one dispatch of the committed `matmul.slang` and two variants of it that keep 64x64 output per
workgroup (so the same dispatch counts): 8x8 threads with 8x8 register tiles, and 32x32 threads with 2x2 tiles. Built
with `slangc` as `compile.sh` does, device-local buffers, square `M = N = K`, shapes interleaved, the whole run made
twice. The output of all three was bit-identical at every size on both cards, including sizes that are not multiples of
8 (1, 5, 65, 129, 257, 1001; 3 runs each there, so read those times as rough).

Median time of the 8x8 variant relative to `matmul.slang` (first run / second run; below 1 is faster):

| Size | RTX 4070 Laptop (driver 621.47) | Radeon 610M |
|---|---|---|
| 256 | 1.11 / 1.11 | 0.93 / 1.31 (wide spread) |
| 512 | 1.16 / 1.16 | 0.92 / 0.98 |
| 640 | 0.87 / 0.87 | 0.92 / 0.90 |
| 768 | 0.75 / 0.76 | 0.86 / 0.86 |
| 1024 | 0.64 / 0.63 | 0.89 / 0.89 |
| 1536 | 0.63 / 0.63 | 0.85 / 0.85 |
| 2048 | 0.63 / 0.64 | 0.93 / 0.93 |

The 32x32 variant was 1.7 to 2.3 times slower from 512 up on both cards and is not shipped. So the 8x8 shape is shipped
beside the old one as `matmul_tile8.slang`, for the caller to choose; `matmul.slang` is unchanged because it is the
faster one on the RTX 4070 at 512 and below. Non-square shapes and other cards are not measured.

## Q4_0 loads, measured (2026-12-12)

`qmatvec_q4_0.slang` and `matmul_q4_0_tiled.slang` load each element's scale, quant byte and `A` value separately.
`qmatvec_q4_0_word.slang` and `matmul_q4_0_tiled_word.slang` have each thread take a group of 4 quant bytes
(8 elements) as one word and the matching elements of `A` as two `float4`, with the same threads and dispatch counts.
The `compile.sh` builds, same method as above, random blocks, each output checked against a double-precision reference
on the CPU: the error over the sum of the terms' magnitudes was at most 1e-7 for old and new alike.

Median time of the new kernel relative to the old one (first run / second run; below 1 is faster; `-` not measured):

| M x N x K | RTX 4070 Laptop (driver 621.47) | Radeon 610M |
|---|---|---|
| 1 x 4096 x 32 | 0.90 / 0.89 | 1.22 / 1.11 |
| 1 x 4096 x 128 | 0.94 / 0.94 | 1.09 / 0.98 |
| 1 x 4096 x 512 | 0.60 / 0.60 | 0.60 / 0.63 |
| 1 x 4096 x 1024 | 0.40 / 0.38 | 0.35 / 0.52 |
| 1 x 4096 x 2048 | 0.31 / 0.29 | 0.33 / 0.54 |
| 1 x 4096 x 4096 | 0.27 / 0.26 | 0.30 / 0.44 |
| 1 x 4096 x 8192 | 0.25 / 0.26 | 0.31 / 0.39 |
| 1 x 32000 x 4096 | 0.30 / 0.36 | 0.27 / 0.32 |
| 2 x 4096 x 2048 | 0.42 / 0.43 | 0.44 / 0.44 |
| 8 x 4096 x 512 | 0.97 / 0.97 | 0.78 / 0.79 |
| 8 x 4096 x 4096 | 0.64 / 0.64 | 0.44 / 0.46 |
| 64 x 4096 x 1024 | 0.87 / 0.59 | 0.51 / 0.50 |
| 64 x 4096 x 4096 | 0.56 / 0.61 | - |
| 129 x 1025 x 2048 | 0.63 / 0.63 | - |
| 3 x 5 x 32 | 1.11 / 1.10 | - |

The `M = 1` rows are the gemv pair, the others the tiled pair. The 610M's second gemv run was noisy (a shared machine).
Two earlier shapes of the gemv are not shipped: one 32-element block per thread was about 2 times slower on the RTX
4070, and the word loads with scalar `A` loads made the tiled kernel about 2 times slower there from `M = 8`. Other
cards are not measured.

## Q8_0 loads, measured (2026-12-12)

`qmatvec_q8_0_word.slang` is to `qmatvec_q8_0.slang` what the Q4_0 word kernel is to its old one: each thread takes 8
quant bytes (8 elements) as two words and the matching elements of `A` as two `float4`. Same method as the Q4_0 section;
the error over the sum of the terms' magnitudes was at most 8.3e-8 for old and new alike. `M = 1`.

Median time of the new kernel relative to the old one (first run / second run; below 1 is faster):

| N x K | RTX 4070 Laptop (driver 621.47) | Radeon 610M |
|---|---|---|
| 4096 x 32 | 0.88 / 0.88 | 1.16 / 1.12 |
| 4096 x 128 | 0.88 / 0.88 | 1.11 / 1.10 |
| 4096 x 512 | 0.74 / 0.75 | 0.57 / 0.55 |
| 4096 x 1024 | 0.50 / 0.50 | 0.46 / 0.41 |
| 4096 x 2048 | 0.39 / 0.39 | 0.49 / 0.36 |
| 4096 x 4096 | 0.33 / 0.33 | 0.48 / 0.42 |
| 4096 x 8192 | 0.76 / 0.75 | 0.48 / 0.43 |
| 32000 x 4096 | 0.56 / 0.52 | 0.38 / 0.38 |

Other cards and `M > 1` are not measured.

## Q6_K loads, measured (2026-12-12)

`qmatvec_q6_k.slang` loads five bytes and one `A` value per element. In `qmatvec_q6_k_word.slang` a thread takes the 16
elements that share one word of `qh` bytes, loads quants and scales as words and `A` as four `float4`, and applies the
block's `d` once. Same method as the Q4_0 section, with random block bytes; the error over the sum of the terms'
magnitudes was at most 4.3e-8 for old and new alike. `M = 1`.

Median time of the new kernel relative to the old one (first run / second run; below 1 is faster):

| N x K | RTX 4070 Laptop (driver 621.47) | Radeon 610M |
|---|---|---|
| 4096 x 256 | 0.62 / 0.63 | 1.05 / 1.05 |
| 4096 x 512 | 0.38 / 0.39 | 0.84 / 0.82 |
| 4096 x 1024 | 0.26 / 0.26 | 0.58 / 0.55 |
| 4096 x 2048 | 0.22 / 0.22 | 0.31 / 0.30 |
| 4096 x 4096 | 0.20 / 0.20 | 0.35 / 0.27 |
| 4096 x 8192 | 0.19 / 0.19 | 0.28 / 0.26 |
| 32000 x 4096 | 0.23 / 0.24 | 0.27 / 0.27 |

The RTX 4070's 32000 row had a wide spread in both runs. Other cards are not measured.

## Q4_K loads, measured (2026-12-16)

Q4_K had no gemv. `qmatvec_q4_k.slang` is a new per-element baseline (one quant byte, one `A` value and the packed
scale and min per element); `qmatvec_q4_k_word.slang` takes one word of quant bytes (4 low-nibble and the 4 high-nibble
elements 32 on), loads `A` as two `float4`, and applies `d * sc` and `dmin * m` once per four elements. The baseline is
checked first: both kernels against an f64 reference written in the bench from ggml's `dequantize_row_q4_K` order,
random block bytes, `d` and `dmin` in [2^-11, 2^-10). Error over the sum of the terms' magnitudes was at most 2.2e-8 for
both. `M = 1`; one run, so no repeat spread beyond the IQR ratio (at most 1.11).

Median time of the word kernel relative to the baseline (below 1 is faster):

| N x K | RTX 4070 Laptop (driver 621.47) | Radeon 610M (driver 26.11.2) |
|---|---|---|
| 512 x 512 | 0.78 | 0.53 |
| 4096 x 1024 | 0.41 | 0.28 |
| 4096 x 4096 | 0.36 | 0.25 |

Absolute baseline at 4096 x 4096: 0.211 ms (4070), 4.69 ms (610M). Other shapes and cards are not measured. The
bench is outside the repo (`.lane-state/fishstringer-q4-bench/q4kbench`).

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

`flash_attention_lowmem.slang` is the same kernel with the V tile in the K tile's storage (V is loaded after the scores are
written and one more barrier separates the two): **25728 bytes**, under both limits. Measured 2026-12-17 on the RTX 4070
Laptop (driver 621.47) and the Radeon 610M (0x800161), 11 cases (Sk from 16 to 2048, causal, ALiBi, sliding window,
softcap, batch 2, GQA, head dim 64 to 128): its output is bit-identical to `flash_attention.slang`'s in every case on both
cards, and both are within 2.1e-7 of an f64 reference. The `.spv` is `flash_attention_lowmem.spv` (15316 bytes with
`slangc` 2026.8); a consumer picks it by the device's shared-memory limit. The extra barrier is pinned by
`kernels/test_flash_attention_lowmem.py`; the device does not show its removal, so the source test is the guard.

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
