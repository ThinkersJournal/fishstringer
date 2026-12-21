# fishstringer roadmap

Owner: the `fishstringer` lane. Priorities across the portfolio live in `C:\Projects\PORTFOLIO-ROADMAP.md`; this file is
this repo's own queue. Scope and rules: `docs/CHARTER.md`. Updated 2026-12-20 (main at 0.34.0, unpopped 0.152.1); the shipped `.spv` stay at slangc 2026.8 (PM ruling 2026-11-10).

## Done

| Row | What | Where |
|---|---|---|
| 1 | Charter and the inventory of every Slang file in the portfolio | `docs/CHARTER.md`, `docs/SLANG_INVENTORY.md` (#1) |
| 2 | Kernel sources moved here with history; Fuel and Vulkane copies reconciled | `fishstringer-kernels-source`, `docs/KERNEL_RECONCILIATION.md` (#2, #7) |
| 3 | Parser and emitter crates moved here | `fishstringer-slang-parse` (#4), `fishstringer-slang-emit` (#5) |
| 4 | Publish plan; CI on the whole workspace, pinned `slangc` job, manifest and script checks; branch protection | `docs/PUBLISH_PLAN.md`, `.github/workflows/ci.yml` (#3, #6) |
| 5 | `compile.sh` flags for consumers (`--src-dir`, `--print-manifest`, `--print-toolchain`, hard fail on a missing tool); the 27 `.glsl` removed (GLSL is Vulkane's) | #8, #9 |
| 6 | Published 0.0.12 and 0.0.13 (the PM publishes); `no_contraction.py` accepts an `--out-dir` outside the repo | #10 |
| 7 | Consumers switched: Vulkane on `~0.0.13` and deleting its copies (vulkane#148, #149); Fuel regenerated its 153 `.spv` from 0.0.13 (fuel#636, byte-equal to our tree) | consumer repos |
| 8 | Provenance: line overlap against llama.cpp (0 shared lines) and candle (0 shared lines in 150 files) | `docs/KERNEL_RECONCILIATION.md` |
| 9 | `spv_equiv.py`: a SPIR-V equivalence check that ignores debug records, id numbering and the order of instructions that cannot interact, so a consumer can gate a regeneration without a byte-compare | `kernels/spv_equiv.py`, `kernels/test_spv_equiv.py` (0.0.14) |
| 12 | `vulkane-slang-emit` and `-parse` 0.22.0 redirect crates published over `fishstringer-slang` 0.0.17 (tag v0.22.0; PM notice 2026-11-11; crates.io max_version 0.22.0 for both) | Vulkane, the PM |
| 15 | Unpopped's three Slang sizing docs and the corpus harness moved here (`fishstringer-slang-parse/examples/slang_corpus_report.rs`); `regen_gate.py` (pins slangc, regenerates, compares) | #12, #13 |
| 16 | NaN guards: `isnan` select in `unary*` (relu), `reduce*`, `reduce_last_dim*` (incl. the Wave path), because slangc 2026.8's `FMax`/`FMin` drop NaN (Fuel measured 72 of 72 cases on Vulkan) and Fuel pins NaN-propagating; regenerated at 2026.8, 12 kernels differ on purpose (0.0.17) | PR for 0.0.17 |
| 19 | The recorded gaps of the Slang target, each a typed `UnsupportedKernel` decline: dynamic shared extent, device/cluster barriers, cluster fence/atomic, sparse/scaled `Mma`, peer/cluster/multicast places, multi-device and cluster launches; plus the four held statements by name. Listed in the crate README. Doc row E18 | #21, #23, #24; `Mma` declines pinned in `tests/mma_decline_by_name.rs` |
| 17 | Slang `lower_kernel`: shape agreed with Unpopped, buffer addressing through views, differential harness. Doc rows E1-E3 | E1-E3 shipped (0.3.0); harness is row 20 |
| 20 | Launch-kernel cases for `lower_kernel` output in `unpopped-harness` (oracle against CpuC and a Vulkan device; strided views, launch shapes, Shared, barriers, atomics, 3-D ids) | unpopped-harness#19, #20 (0.0.20); measured below in `docs/SLANG_EMISSION_COVERAGE.md` |
| 13 | The 17 `n_sg` kernels re-verified at subgroup size 8: all match the CPU reference on Vulkane's Lavapipe CI job, and the old single-read combine is caught (fishstringer#14 closed 2026-12-07) | vulkane#227, `vulkane/tests/n_sg_kernels_live.rs` |

## Next

| Row | What | Blocked on |
|---|---|---|
| 10 | Consumers wire `kernels/regen_gate.py` (pins slangc, regenerates, `spv_equiv.py` against committed `.spv`, exits non-zero on a difference) into their regeneration gate | Fuel's lane (Vulkane commits no `.spv`); the script is here (#12). Asked 2026-12-16: Fuel has no request and nothing of its own depends on it |
| 11 | Handle live-test failures on kernels Fuel or Vulkane report (unary_f64, softmax_f64, the 26 stride-fix kernels) | a consumer report |
| 14 | `dequant_q4_km`: Fuel's committed `.spv` is not what `slangc` 2026.8 makes from Fuel's own source (see `docs/KERNEL_RECONCILIATION.md`); Fuel's regeneration replaced it, nothing to do here unless a live test objects | Fuel's live test. Asked 2026-12-16: Fuel has no request for it now |
| 18 | Slang emission of the kernel-layer constructs Slang can express, one row per family in `docs/SLANG_EMISSION_COVERAGE.md`: control flow (E4), `groupshared` static (E5) and dynamic (E6), barriers (E7), wave collectives (E8), block collectives (E9), atomics (E10), f16/bf16/packed (E11), multi-dim ids (E12), paged gather (E13), async copy as sync copy (E14), `Mma` (E15), calls/externs (E16), elementwise leftovers (E17) | E4-E7, E10-E13, E15b, E16, E17, E18, E19 shipped (E16 #40/#43: `Slang::lower_module` scalar calls, reference externs, buffer args, `CallTuple`, extern `"slang"` `Asm` as `spirv_asm`, `Shared`/`Private` alloc args, `Symbol` bodies stay a gap; E17 #44-#46, #58; E19 #39); E14 built (async copy as a synchronous copy); E8 built on the HLSL entries except Ballot; `Scan` is not supported; E9 slice built (block Reduce; no `*With`/tuple forms); E15 built for the dense f16-in, f32-accumulate atom (a 16x16x16 subgroup cooperative matrix, B zero-padded; checked against the oracle on the RTX 4070 and the Radeon 610M; runs used the device default subgroup size, none pinned), every other atom declines by name. Named blockers for each gap: `Scan` (subgroup and block), `Ballot`, `ReduceWith`/`ScanWith`/`CollectiveTuple` and the other `Mma` atoms and shapes are held by pm-kernels (no build until it says); PTX `Asm` bodies: Slang cannot express them; `Symbol` bodies: wait on a Slang body key from Unpopped |
| 21 | Slang `flash_attention` row-NaN poison flag: built, `spirv-val` OK, device-untested; unrouted because Fuel's Vulkan FlashAttn runs its own GLSL (pm-kernels ruling a, 2026-11-25) | patch `C:/Projects/.lane-state/fishstringer-flash-attn-q-nan-20261127.patch`, branch `wip/flash-attn-q-nan` @a0ee8c2; reopen when Fuel routes this kernel |
| 22 | Owner: `fishstringer`. The Slang emitter (`fishstringer-slang-emit`) takes a description of the target GPU (a device profile: subgroup size, shared memory, workgroup limits, cooperative matrix, int8 dot) and tunes tile and workgroup shapes for it, measured per card: Tesla P40, Arc A770, Radeon VII / MI50, RTX 4070 | Fuel: probes the device and passes the profile. Unpopped: its launch shape, which the shape choice touches. Cooperative matrix also needs the Vulkane/KISS capability data that row 18 (E15) waits on. Proposal and answers: `docs/design-device-profile.md`. Slice 1 (typed fit decline, `Slang::lower_kernel_for_device`) is built. Slice 2 (caller-stated elementwise width, `Slang::lower_spirv_with_width`) is built: 3 to 4% on the Radeon 610M for a math-heavy body. Slice 3 has six measured kernels: `qmatvec_q4_0_word.slang`, `matmul_q4_0_tiled_word.slang`, `qmatvec_q8_0_word.slang` and `qmatvec_q6_k_word.slang` (faster than the Q4_0, Q8_0 and Q6_K kernels beside them from K = 512 on two cards), `qmatvec_q4_k_word.slang` (0.25 to 0.78 of the new `qmatvec_q4_k.slang` baseline, both checked against an f64 reference), and `matmul_tile8.slang` (13 to 37% faster than `matmul.slang` from size 640 on the RTX 4070, 7 to 16% on the Radeon 610M); any further kernel needs its own measurement |

## Open decision (PM)

slangc 2026.21 (newest, 2026-11-04) is NOT adopted: against the 2026.8 output, 93 of 153 kernels identical, 39 equivalent,
21 different, all only `FMax`/`FMin` -> `NMax`/`NMin` (NaN suppressed; Fuel needs NaN-propagating, so the guards above come
first). `NMax`/`NMin` is right only for a NaN-suppressing max/min, and no kernel needs that (Fuel decomposes it). Re-measure
with `regen_gate.py` before any bump; the shipped `.spv` stay at 2026.8 (PM 2026-11-10).

## Not doing

- **Triton and Mojo.** Parked: there is no way to test either yet (PORTFOLIO-ROADMAP L2/L3). Reopen when there is.
- **GLSL, HLSL, WGSL, SPIR-V as languages** (Vulkane's), **CUDA** (Baracuda's), **Unpopped's IR**, and Fuel's and Vulkane's
  dispatch and runtime code. `spv_equiv.py` only compares the SPIR-V that our `compile.sh` produces.
- **Proving kernels numerically right.** `spv_equiv.py` is a structural check, not a proof, and runs nothing; numeric
  agreement is the consumer's live test on a device.
- **Algebraic equivalence** (reassociating adds, folding constants, swapping commutative operands). Reported as
  "different"; a consumer who cares runs its live test.
- **Publishing.** The PM publishes; this lane never does.
