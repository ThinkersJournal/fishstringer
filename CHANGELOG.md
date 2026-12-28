# Changelog

Entries are written by `tools/stamp-version.py` from the fragments in `changelog.d/` (see `changelog.d/README.md`).
History before this file existed is the ROADMAP's Done table and the merged PRs (#1 to #15); versions 0.0.12 to 0.0.17
were published to crates.io.

## 0.37.0 — **BREAKING**: take unpopped 0.168.1; decline `Prefetch` by name

`unpopped`, `unpopped-vocab` (and the dev dependencies `unpopped-convert`, `unpopped-cpu-c`) move from 0.166.9 to 0.168.1. The new statement `Prefetch` (an NVIDIA-only cache hint) declines by name. The launch cases `f16_fma`, `bf16_fma`, `u4_copy` and `i4_copy`, until now checked as text and `slangc` compiles only, were run on two Vulkan devices; see `docs/SLANG_EMISSION_COVERAGE.md`.

## 0.36.0 — **BREAKING**: take unpopped 0.166.9; lower `Abs` of `F16`/`Bf16` and the widening read of packed `U4`/`I4`

`unpopped`, `unpopped-vocab` (and the dev dependencies `unpopped-convert`, `unpopped-cpu-c`) move from 0.157.1 to 0.166.9, with `Cargo.lock`; the two new statements `ReleaseAsyncGlobal` and `CopyTensorMulticast` decline by name. The Slang emitter now prints `Abs` of an `F16` (the sign bit of its 16 raw bits cleared) and of a `Bf16` (the sign bit of its `float` cleared), and the read of a packed `U4`/`I4` buffer widened by a `Cast` to an integer: the buffer is read as `uint` words, element `i` is nibble `i & 7` of word `i >> 3`, zero-extended for `U4` and sign-extended for `I4`. Arithmetic, comparison and any other access on a 4-bit value still decline by name. The shared launch cases `f16_fma`, `bf16_fma`, `u4_copy` and `i4_copy` now lower and compile with `slangc`; no device run. The dev-dependency `vulkane` moves to 0.53.0 and `kiss-vulkan-vocab` to 0.53.0, and the lock takes `tree-sitter` 0.27.3.

## 0.35.1 — ROADMAP current

ROADMAP row 18 names a blocker for each gap that was not named: the held collective and `Mma` forms (pm-kernels), PTX `Asm` bodies (Slang cannot express them) and `Symbol` bodies (a Slang body key from Unpopped).

## 0.35.0 — **BREAKING**: take unpopped 0.157.1; decline its new statements by name

`unpopped`, `unpopped-vocab` (and the dev dependencies `unpopped-convert`, `unpopped-cpu-c`) move from 0.152.1 to 0.157.1, with `Cargo.lock`. 0.157 adds five `Stmt` variants (`MarkedMaskedLoad`, `AtomicRmwL2`, `LaneFact`, `SurfaceStore`, `ImageQuery`); the Slang emitter declines each by name with the typed `LowerError` rather than lowering it. Verified with `cargo check --workspace --all-targets` and the workspace tests under the build slot.

## 0.34.1 — ROADMAP current

ROADMAP header refreshed to the current version and `unpopped` pin; row 18 says the E15 device runs used the device default subgroup size, none pinned.

## 0.34.0 — **BREAKING**: take unpopped 0.152.1; decline `Place::PtrBytes` by name

`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` 0.152.1 (was 0.143.7), so a consumer no longer resolves two `unpopped` versions beside these crates. No source change was needed to compile. `Place::PtrBytes` (0.144.0, a typed load at a byte offset of a pointer local) declines by name, with a typed-decline test beside the other pointer forms; no lowering. Verified: the workspace builds and `cargo test --workspace` passes against 0.152.1.

## 0.33.9 — bf16-NaN-handling-aligned-with-the-CPU-path

bf16-NaN-handling-aligned-with-the-CPU-path

## 0.33.8 — bf16-NaN-handling-aligned-with-the-CPU-path

bf16-NaN-handling-aligned-with-the-CPU-path

## 0.33.7 — bf16-conversion-rounding-aligned-with-the-CPU-path

bf16-conversion-rounding-aligned-with-the-CPU-path

## 0.33.6 — CI

The `deny` job's cargo-deny action is repinned to the fix that restores the Docker action's `--all-features` default (coderipper 0.52.7); the job name, the checks and `deny.toml` are unchanged.

## 0.33.5 — the dense f16-in, f32-accumulate `Mma` atom lowers through a 16x16x16 cooperative matrix

`fishstringer-slang-emit` lowers `Stmt::Mma` for the `m16n8k16` f16-in, f32-accumulate atom on a 32-thread block: each lane's fragments go through `groupshared` tiles by the atom's own id maps, one `CoopMat<..., Subgroup, 16, 16, ...>` multiply-accumulate runs, B is zero-padded to 16 x 16 and the padding half of D is never read; plain group barriers only. Other atoms, other block sizes, sparse and block-scaled atoms still decline by name. The interface carries a note that the device must list the 16x16x16 shape. Verified: `slangc` compiles it and `spirv-val` accepts it (`tests/lower_mma_coopmat.rs`), and on the RTX 4070 Laptop and the Radeon 610M the output agrees with the CPU oracle within 8 ulps on three launch cases (small positive values, zero accumulator, largest finite f16 on a large accumulator).

## 0.33.4 — CI

The `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (cargo-deny 0.20.2, SHA-256 checked, no Docker Hub pull, which throttles) instead of the EmbarkStudios Docker image. The job name, the checks and `deny.toml` are unchanged.

— lane: coderipper

## 0.33.3 — `flash_attention_lowmem.slang`: flash attention in 25728 bytes of shared memory

`fishstringer-kernels-source` gains `kernels/flash_attention_lowmem.slang`, the `flash_attention.slang` kernel with the V tile stored in the K tile's shared memory (one extra barrier per K block), so it needs 25728 bytes instead of 33920 and fits devices limited to 32768, such as the Radeon 610M. `flash_attention.slang` and its SPIR-V are unchanged. Verified on the RTX 4070 Laptop and the Radeon 610M over 11 cases: output bit-identical to `flash_attention.slang` on both, and within 2.1e-7 of an f64 reference; `kernels/test_flash_attention_lowmem.py` checks the sizes and the barrier positions.

## 0.33.2 — `mma_fragment_ids` and `mma_fragment_table`: the fragment map of a dense `Mma` atom

`fishstringer-slang-emit` gains two functions that read an `MmaAtom`'s own layout (`MmaAtom::id`) and return, for the A, B and C/D operands, the logical column-major id of every lane's fragment value, as a vector or as a Slang `static const uint` table. A cooperative-matrix lowering will need the table to move the 32 lanes' fragments through a `groupshared` tile; no `Mma` lowers yet, and a dense `Mma` still declines by name. Verified on the CPU: every operand's map is a bijection onto its matrix, scatter then gather returns each lane's fragment, and the accumulator map equals the documented m16n8 layout (five tests in `tests/mma_fragment_addressing.rs`).

## 0.33.1 — a half-precision atomic declines by name

An `AtomicRmw` on an `F16` or `Bf16` element (what unpopped 0.143.7 lifts the Baracuda half-precision atomic add helper to) now declines with "a half-precision atomic" instead of the generic "an atomic on this element type". No lowering changes: `vulkaninfo` reports `shaderBufferFloat16AtomicAdd` false on the RTX 4070 Laptop and the Radeon 610M. Pinned by `a_half_precision_atomic_add_declines_by_name`.

## 0.33.0 — **BREAKING**: subgroup and block `Scan` of Sum/Prod is not supported

`Slang::lower_kernel_hlsl` and `lower_module_hlsl` no longer lower a `Scan` collective at subgroup or block scope: it now declines by name ("Scan collective: not supported on the Slang target"; at block scope, "block-scope collective other than Reduce"). Subgroup `Reduce`, `Shuffle`, `Broadcast`, `Vote` All/Any and block `Reduce` are unchanged. The text of 0.32.0 stays as published. Verified by the collectives tests.

## 0.32.1 — Q4_K gemv kernels `qmatvec_q4_k` and `qmatvec_q4_k_word` (ROADMAP row 22)

Adds two Slang kernels to `fishstringer-kernels-source`: a per-element Q4_K x F32 gemv baseline and a word-load variant. Both match an f64 reference built from ggml's `dequantize_row_q4_K` order (error over magnitude at most 2.2e-8). On the RTX 4070 Laptop (621.47) the word kernel takes 0.36 of the baseline's time at 4096 x 4096, on the Radeon 610M 0.25; measurements are in `docs/design-device-profile.md`. The parse corpus is now 156 kernels (61 residue, 95 unrecognized, 0 accepted).

## 0.32.0 — **BREAKING**: take unpopped 0.143.7; `CopyAsync`, `LoadLanes` and `StoreLanes` lower; HLSL entry points lower subgroup `Scan` and block `Reduce`/`Scan`

`Stmt::CopyAsync` now lowers on the Slang target as a plain per-thread loop of loads and stores over its `elems` elements (elements from `valid` on are zero-filled; the cache and prefetch hints are ignored). `AsyncCommit` and `AsyncWait` emit nothing, and the kernel's own block `Barrier` publishes the tile. Slang has no async copy, so the overlap of copy and compute is lost: correct, not fast, never a performance equivalent. A peer, cluster-peer or multicast end stays a named decline, and `AsyncCopyArrive` stays declined. Verified by the new `tests/lower_kernel_copy_async.rs` (text pinned, compiled with `slangc`); no device run yet.

`Slang::lower_kernel_hlsl` and `lower_module_hlsl` now also lower a subgroup `Scan` of `Sum` or `Prod` over `I32`/`U32`/`F32`: exclusive as `WavePrefixSum`/`WavePrefixProduct`, inclusive as that intrinsic joined with the lane's own value. It is the intrinsic only: no active-mask handling, nothing fused with a barrier. A `Scan` of any other op, `ReduceWith`/`ScanWith`, Ballot and block scope stay declined by name; the default `lower_kernel` still declines every collective. Verified by four new compile cases (slangc and dxc) and an exact-text test in `tests/lower_kernel_hlsl_collectives.rs`; no device run of the scans yet.

Block-scope `Reduce` and a Sum/Prod `Scan` now lower on the same HLSL entry points (E9), derived from those intrinsics: each subgroup folds with the wave intrinsic, one lane per subgroup writes its total to a `groupshared` array, a plain barrier, every thread folds the totals in subgroup order, and a second plain barrier. The block must be a whole number of subgroups of the launch-stated size; a float result differs from a device-native tree in rounding. `ReduceWith`/`ScanWith`/tuple forms and other scan ops stay declined by name. Verified by new cases in `tests/lower_kernel_hlsl_collectives.rs` (text pinned, compiled with slangc and dxc, refused for SPIR-V); no device run yet.

`LoadLanes` and `StoreLanes` now lower on a lone kernel: each is rewritten (by unpopped's own `resolve_aggregates`) into one scalar access per lane in lane order, a masked lane an `if` on that lane's mask, so a masked-off lane leaves memory untouched and a masked load takes that lane of `fill`. There is no wide load and no shuffle. A packed local is now an array of its lanes, written only by `Pack` and read only by `Extract`; any other use of a packed local (a load into one, one used whole, a `Bf16` lane) stays a named decline, and a kernel that also has aggregate groups or views keeps the old decline. Verified by the new `tests/lower_kernel_lane_access.rs` (text pinned, compiled with slangc); no device run yet.

Takes `unpopped`, `unpopped-vocab` and the sibling crates 0.143.7 (the 0.139 line had two copies next to Vulkane's). Its two new statements, `MbarArriveDrop` and `PrefetchBulk`, decline by name (NVIDIA-only), as do the other new forms (entry pointer params and struct pointer fields, shared pointer arrays, the wait-bulk-group read, the cluster peer pointer, the half/bf16 atomic add helper): none has a Slang spelling.

— lane: fishstringer

## 0.31.1 — feature

`AtomicCasWeak` lowers to a plain `InterlockedCompareExchange` (never fails spuriously, which a weak contract allows); `stored` is whether the value found was the expected one. No memory order, scope, coherent mark or barrier is spelled. F32 `Div` lowers to a correctly rounded sequence of floating-point operations (helper `div_f32_`) instead of declining; outside 2^-100..2^100 it falls back to a plain `/`. Both agree with the oracle on an RTX 4070 Laptop (driver 621.47) and a Radeon 610M (driver 0x800161): `Div` byte for byte over 32768 operand pairs. Tests pin the Slang spelling of a buffer with a record range (`MaskedLoad`/`MaskedStore` under `index < records`), which also agrees with the oracle on both devices in the unpopped-harness launch test. The ROADMAP header is brought to 0.31.0 / unpopped 0.139.0, and rows 10 and 14 record that Fuel has no request for either.

— lane: fishstringer

## 0.31.0 — breaking

Take unpopped 0.139.0 (with `unpopped-vocab`, `-convert`, `-cpu-c`). Its new `LoadLanes`, `StoreLanes`, `AtomicCasWeak`, `PtrCompare`, `Tcgen05WaitLd`, `Tcgen05WaitSt` and `Tcgen05Fence` statements decline by name on the Slang target.

— lane: fishstringer

## 0.30.0 — **BREAKING**: take unpopped 0.128.1; decline its new forms by name

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move from 0.119.1 to 0.128.1. Nothing new is
lowered. Declined by name: the statements `LaneShuffle`, `MbarInval`, `TileAxpby`, `TileShape`, `ClusterProxyFence` and
`Tcgen05St`; the `IntOp3` expression; the `TransposeM8N8` collective; the `AddFtz` atomic (never spelled as `Add`); a
kernel with `fast_math` set; and the element kinds `I2` and `U2`. `restrict_params` and `no_inline` only permit or hint,
so they leave the emitted text unchanged. Verified by `cargo test --workspace` and `cargo clippy --workspace
--all-targets`; no device run.

## 0.29.0 — **BREAKING**: take `unpopped` 0.119.1 (from 0.116.4)

`fishstringer-slang-emit` and `fishstringer-slang-parse` now depend on `unpopped`, `unpopped-convert` and
`unpopped-vocab` 0.119.1. Their public API takes `unpopped` types, so a consumer must move with them.

The emitter lowers none of the new forms; each is declined by name: pointer array locals
(`LocalDecl::pointer_array`), `Stmt::StorePtr`, `Stmt::PtrToInt`, the element kind `F8UE5M3`, and a pure extern call
used as a `While` condition or a `For` bound. Verified by the decline tests, including the published fixtures for the
two new statements.

Decline messages for held statements are reworded, so a consumer that matches on their text must update; an
internal notes file is removed from the repository.

## 0.28.0 — BREAKING

Takes `unpopped` 0.116.4 (with `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c`). Its types are part of this
crate's API, so callers must move to 0.116 with it. `fishstringer-slang-emit` declines the new forms by name:
`Stmt::TileConvert` and `ParamKind::PtrArray`. Text emitted for kernels that lowered before is not meant to change.

`fishstringer-kernels-source` adds `qmatvec_q4_0_word.slang` and `matmul_q4_0_tiled_word.slang` (ROADMAP row 22,
slice 3): the Q4_0 x F32 gemv and tiled matmul loading four quant bytes and two `float4` of `A` at a time, with the same
bindings, parameters and dispatch counts as the kernels beside them. The gemv takes 0.25 to 0.60 of the old time on an
RTX 4070 Laptop and 0.27 to 0.63 on a Radeon 610M at K from 512 to 8192; the tiled matmul 0.42 to 0.97 and 0.44 to
0.79 at the shapes measured. At small K (128 and below) there is no gain, and some cases are up to 22% slower. Sums are
added in another order, so results differ by rounding. The old kernels are unchanged. A consumer that commits its own
`.spv` will see the new outputs reported as `missing` by `regen_gate.py` until it adds or skips them.

`fishstringer-kernels-source` adds `qmatvec_q8_0_word.slang` (ROADMAP row 22, slice 3): the Q8_0 x F32 gemv loading
eight quant bytes and two `float4` of `A` at a time, with the same bindings, parameters and dispatch count as
`qmatvec_q8_0.slang`. It takes 0.33 to 0.76 of the old time on an RTX 4070 Laptop and 0.36 to 0.57 on a Radeon 610M
at the shapes measured with K from 512 to 8192. At K of 128 and below the 610M is 10 to 16% slower. Sums are added in
another order, so results differ by rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will
see the new output reported as `missing` by `regen_gate.py` until it adds or skips it.

`fishstringer-kernels-source` adds `qmatvec_q6_k_word.slang` (ROADMAP row 22, slice 3): the Q6_K x F32 gemv loading
words and taking 16 elements at a time, with the same bindings, parameters and dispatch count as `qmatvec_q6_k.slang`.
At the shapes measured with K from 1024 to 8192 it takes 0.19 to 0.26 of the old time on an RTX 4070 Laptop and 0.26 to
0.58 on a Radeon 610M; at K = 256 the 610M is 5% slower. Sums are added in another order, so results differ by
rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will see the new output reported as
`missing` by `regen_gate.py` until it adds or skips it.

## 0.27.1 — new kernel `matmul_tile8.slang`

`fishstringer-kernels-source` adds `matmul_tile8.slang` (ROADMAP row 22, slice 3): `matmul.slang` with 8x8 workgroups and
8x8 register tiles, with the same bindings, parameters and dispatch counts. Measured 13 to 37% faster than
`matmul.slang` at square sizes 640 to 2048 on an RTX 4070 Laptop and 7 to 16% on a Radeon 610M, and 11 to 16% slower on
the RTX 4070 at 256 and 512; the output was bit-identical. `matmul.slang` is unchanged. A consumer that commits its own
`.spv` will see the new output reported as `missing` by `regen_gate.py` until it adds or skips it.

## 0.27.0 — **BREAKING**: takes `unpopped` 0.115.1

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move from 0.112.0 to 0.115.1. `lower_kernel`
declines by name what is new: the `LoadGroup` statement, and an `ExternCall` with memory operands. Kernels without
them lower as before.

## 0.26.0 — **BREAKING**: take unpopped 0.112.0

Takes `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` 0.112.0 (was 0.106.1). `lower_kernel` now declines by name the statements 0.112.0 added: `MmaRawDescriptor`, `Tcgen05Shift`, the tensor-map family (`CopyTensor`, `PrefetchTensor`, `CopyTensorStore`, `GatherTensor`, `ScatterTensor`, `TensorMapReplace`, `TensorMapFence`, `TensorMapCopyFence`), `CopyBulkReduce`, `CopyBulkCluster`, `StoreAsyncCluster` and `AsyncCopyArrive`. Emitted output for every accepted kernel is unchanged. Verified: `cargo check --workspace --all-targets`; `fishstringer-slang-emit` lib tests (18) and `fishstringer-slang-parse` tests pass.

— lane: fishstringer

## 0.25.1 — elementwise workgroup width chosen by the caller

- Adds `Slang::lower_spirv_with_width`: `lower_spirv` with `[numthreads(width, 1, 1)]` in place of 256 (ROADMAP row 22,
  slice 2). The default of every other entry point is unchanged.
- Measured on two cards: widths 32 and 64 ran a math-heavy body 3 to 4% faster than 256 on a Radeon 610M; a plain add
  and an RTX 4070 showed no gain of that size. Numbers in `docs/design-device-profile.md`.
- Verified by `tests/elementwise_width.rs`, which shows that only the `[numthreads]` line changes. The new entry point's
  output has not been run on a device.

## 0.25.0 — **BREAKING**: take unpopped 0.106.1 and kiss-vulkan-vocab 0.45.2; add `Slang::lower_kernel_for_device`

`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped` 0.106.1 (was 0.91.2), with
`unpopped-vocab` and `unpopped-convert` to match, and `fishstringer-slang-emit` requires `kiss-vulkan-vocab` 0.45.2
(was 0.44.0). These are public dependencies, so this is breaking.

New: `Slang::lower_kernel_for_device(kernel, dynamic_counts, &DeviceLimits)` lowers a kernel as `lower_kernel` does and
returns `DeviceLowerError::DoesNotFit` when one block of it is over the device's per-axis or invocation limits, requires
a subgroup size the device does not offer, or needs more shared memory than it has. The text of a kernel that fits is
unchanged, and `lower_kernel` itself is unchanged (ROADMAP row 22, slice 1).

Every statement new in `unpopped` since 0.91.2 declines by name; none is lowered.
- Target gaps: `Tcgen05MmaPair`, `Tcgen05Cp`, `MarkedLoad`, `MarkedStore`, `AtomicLoad`, `AtomicStore`, `ReadCounter`,
  `RegisterBudget`, `StreamKShare`, `WorkRequest`, `GridRegisters`, `MaskedSync`, `MaskedCollective`, `MbarExpectTx`,
  `MbarTestWait`, `MbarInitFence`, `MbarCluster`, `CopyBulkMulticast`, `Tcgen05CommitMulticast`, `CopyBulkStore`,
  `BulkCommit`, `BulkWait`.
- Not lowered yet: `BindlessLoad`, `BindlessStore`.

## 0.24.1 — design note for the device profile (docs)

`docs/design-device-profile.md` (ROADMAP row 22): what a device profile can and cannot tune in the Slang emitter, a
three-slice proposal starting with a fit check, limits read from two Vulkan devices, and the finding that
`flash_attention.slang` declares 33920 bytes of shared memory, over the Radeon 610M's 32768. The note is documentation only.

Also takes `unpopped` 0.91.2 (with `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c`). No source or shipped
`.spv` changes; the declared minimum Rust versions are unchanged.

## 0.24.0 — **BREAKING**: take unpopped 0.91.0 and kiss-vulkan-vocab 0.44.0

`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped` 0.91.0 (was 0.80.0), and
`fishstringer-slang-emit` requires `kiss-vulkan-vocab` 0.44.0 (was 0.42.4). Both are public dependencies, so this is
breaking.

Nothing new is lowered. The new statements `LetGroup`, `AssignGroup`, `StoreAggregate`, `Trap`, `Print`, `Sleep`,
`Sample`, `MatVec` and `OuterAccumulate`, and the new expressions `Aggregate` and `Field`, are declined as not lowered
yet.

`Cargo.lock` takes `serde` 1.0.230 (1.0.229 is yanked); the `serde_json` dev-dependency now asks for at least 1.0.157.

Also adds ROADMAP row 22: the Slang emitter takes a description of the target GPU and tunes for it (documentation only).

Verified with `cargo test --workspace --all-features` (170 passed, 0 failed), clippy and rustdoc with warnings denied,
and `cargo deny check`. No device run.

## 0.23.0 — **BREAKING**: take unpopped 0.80.0 and kiss-vulkan-vocab 0.42.4

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move to 0.80.0, and `kiss-vulkan-vocab` to 0.42.4.
The upstream types are in this crate's public API, so consumers must move with it. Two new IR variants are declined by name:
`Stmt::WgmmaFence` (with the other `Wgmma` statements) and `ScalarExpr::ExternPure` (not lowered yet). Both have tests.

## 0.22.1 — device-run record for the launch cases (docs)

Records in `docs/SLANG_EMISSION_COVERAGE.md` that the `unpopped-harness` launch cases the emitter accepts, and integer `Binary(Min)`/`Binary(Max)`, agreed with the oracle on an AMD Radeon 610M and an NVIDIA RTX 4070 Laptop at 95c9e7f. Moves ROADMAP rows 17 and 20 to Done. Moves row 13 to Done: vulkane#227 matched the 17 `n_sg` kernels at subgroup size 8 on Lavapipe (fishstringer#14, closed). Docs only.

## 0.22.0 — **BREAKING**: take unpopped 0.75.9 and kiss-vulkan-vocab 0.42.0

Raises the `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` pins from 0.75.6 to 0.75.9 and `kiss-vulkan-vocab` from 0.40.0 to 0.42.0 (the vocab line vulkane 0.42.0 is published against), as pm-kernels asked after the vulkane 0.42.0 publish. No source change was needed. `cargo test --workspace` at this head: exit 0, 43 test-result lines, none with a failure. No device run here.

## 0.21.2 — `lower_kernel` lowers integer `Binary(Min|Max)`

A `Select` declines by name (float-only upstream; cond promotion and NaN cond unmeasured). `Binary(Min)` and `Binary(Max)` of two `I32` or two `U32` operands lower to `min(a, b)` / `max(a, b)` (exact, no NaN case). A float Min/Max declines by name (the NaN rule of the intrinsic is unmeasured). Found by unpopped (`min(tid, 3)` index). Verified by spelling and decline tests only; not device-run.

— lane: fishstringer

## 0.21.1 — take unpopped 0.75.6

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move from 0.75.0 to 0.75.6. No FishStringer source change. Verified with `cargo test --workspace --all-features`, clippy with `-D warnings` and `cargo fmt --check` on Windows; no device run.

## 0.21.0 — breaking

Take `unpopped` 0.75.0 and `kiss-vulkan-vocab` 0.40.0

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.75.0, and `kiss-vulkan-vocab` is 0.40.0. `unpopped` types are in this project's public API, so a consumer moves to the same `unpopped` version.

Upstream 0.72.0 widens `ScalarExpr::ConstInt` to `i128`; `lower_kernel` was adjusted for it. `fishstringer-slang-parse` lifts through `unpopped-convert`, so upstream converter changes since 0.70.2 can apply to lifted source; see the `unpopped` changelog.

Verified: `cargo test --workspace --all-features` with `FISHSTRINGER_REQUIRE_SLANGC=1` (slangc 2026.8), `cargo clippy --workspace --all-targets -- -D warnings` with and without `--all-features`, and `cargo fmt --check` pass. Not run on a device.

## 0.20.0 — BREAKING: take `unpopped` 0.70.2 and `kiss-vulkan-vocab` 0.39.0; decline pointer locals, `SetPtr` and `Place::Ptr` by name

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.70.2 (0.70.0 is breaking upstream), and `kiss-vulkan-vocab` is 0.39.0. The vocabulary stays 7. `lower_kernel` declines a pointer local, a `Stmt::SetPtr` and a `Place::Ptr` as typed gaps (test `pointer_decline_by_name.rs`). Verified: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings` (and the emitter with `--features convert`) and `cargo fmt --check` pass. Not device-run.

## 0.19.0 — **BREAKING**: take `unpopped` 0.69.0 (breaking upstream); `lower_kernel` lowers `Abs` of an `F32`

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.69.0, and `kiss-vulkan-vocab` is 0.38.2. `unpopped` types are in this project's public API, so a consumer moves to the same `unpopped` version.

`lower_kernel` emits `|x|` of an `F32` as a sign-bit clear. Other operand types decline by name. The `unpopped::launch_cases` case `fma_shape_f32` now lowers and compiles with `slangc`, so 10 of 11 cases lower. Not run on a device.

## 0.18.1 — `lower_kernel` lowers a grid-stride loop; `GridDim` of a parameter-derived grid declines

A `For` whose step is built from `BlockDim` and a fixed `GridDim` (products, sums, integer casts) is now emitted with that value; it declined before, so every `unpopped::launch_cases` case did. With `LaunchShape::grid_dims` set, `GridDim` declines by name. `tests/launch_corpus.rs` runs the corpus (11 cases at `unpopped` 0.68.0): 9 lower and compile with `slangc`; `fma_shape_f32` (unary `Abs`) and `div_f32` decline by name. Not run on a device.

Before 0.18.1 (0.4.0 to 0.17.0), a launch whose grid was given by dimensions (`LaunchShape::grid_dims`) had `GridDim` spelled from the placeholder `LaunchShape::grid` value, so the generated shader could compute with a grid size of 1; `lower_kernel` now declines that launch instead. The two library versions still on crates.io then were 0.16.1 and 0.17.0; earlier ones are yanked.

## 0.18.0 — **BREAKING**: take `unpopped` 0.68.0 (breaking upstream: `QualOp::Cos`)

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.68.0. Upstream, the exhaustive `QualOp` gained `Cos` and `ApproxSpelling` gained `Cosf`, so a downstream match on either needs the new arm. No `Qualified` operation is lowered; `lower_kernel` now names the op in that decline (`the qualified op Cos`).

## 0.17.1 — take `kiss-vulkan-vocab` 0.36.0

`fishstringer-slang-emit` moves from `kiss-vulkan-vocab` 0.6.0 to 0.36.0. The two published sources (`src/`) are identical and both are vocabulary 7, so `vulkan_arith_tokens()`, `KernelInterface::requires` and the emitted text do not change. Verified by diffing the two crate sources and by the workspace tests.

## 0.17.0 — **BREAKING**: take `unpopped` 0.67.0; `LaunchGrid` and `max_depth` decline by name

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.67.0 (breaking upstream: a new `Stmt::LaunchGrid` and `KernelFn::max_depth`). The Slang and HLSL entry points decline both by name with a typed `slang target gap: ` reason: the `LaunchGrid` statement wherever it sits, and a function that declares `max_depth` as a lone kernel, a module entry or a callee. `Slang::lower` is now documented as target-agnostic, with `lower_hlsl` and `lower_spirv` for f64. Pinned by `tests/published_fixtures_decline_by_name.rs`.

## 0.16.1 — f64 intrinsic spelling: `Slang::lower_hlsl` and `Slang::lower_spirv` added; f64 constants are `double` literals

`fishstringer-slang-emit`: f64 intrinsic spelling. Two new entries, `Slang::lower_hlsl(&KernelPlan)` (text `dxc` compiles as
HLSL) and `Slang::lower_spirv(&KernelPlan)` (text `slangc` compiles to SPIR-V). Each writes the same text as `Slang::lower`
except that some f64 ops are declined by name (`UnsupportedDtypeForOp`). `lower_hlsl` declines 32 (28 unary: `Sqrt Rsqrt Exp
Log Tanh Sigmoid Silu Sin Cos Floor Ceil Round Trunc Exp2 Log2 Expm1 Log10 Log1p Sinh Cosh Tan Asin Acos Atan Asinh Acosh
Atanh Cbrt`; 4 binary: `Pow Rem RemTrunc Atan2`). `lower_spirv` declines 24 of those 32 (22 unary, `Pow`, `Atan2`) and
spells the other 8 (`Sqrt Rsqrt Floor Ceil Round Trunc Rem RemTrunc`). `Slang::lower` is target-agnostic and unchanged. An f64
plan's finite constants now carry the `L` suffix, so they are `double` literals. Tests: `tests/f64_intrinsic_spelling.rs`
(DXIL from `dxc -T cs_6_6`; SPIR-V from `slangc` and `spirv-val`; the 8/24 split is pinned as an exact set and compared with
the measurement; controls). The SPIR-V measurement needs the Vulkan SDK's `spirv-dis` and `spirv-val`: it runs where they are installed and is skipped, printed as UNMEASURED, in the CI job. No device run.

## 0.16.0 — **BREAKING**: take unpopped 0.66.0: 22 CUDA libm members decline by name, `Stmt::ScheduleHint` omitted

Pins `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-convert` (and the `fixtures` dev-dependency) to 0.66.0 (migration text: the 0.66.0 entry of Unpopped's CHANGELOG.md). **Slang declines the 22 new libm members by name**, typed as `Decline::UnsupportedOp` and never a panic: `UnaryOp::{Erfinv, Erfcinv, Erfcx, Normcdf, Normcdfinv, Tgamma, Sinpi, Cospi, J0, J1, Y0, Y1, CylBesselI0, CylBesselI1, RoundAway}` and `BinaryOp::{Hypot, Rhypot, Ldexp, RemIeee, Fdim, Jn, Yn}`; shipped output for every other op is unchanged. **`Stmt::ScheduleHint` is omitted**, as `Assume` is: a scheduling hint means nothing and is never a fence or barrier. Pinned by `tests/libm_decline.rs`: one table over all 22 at f32 and f64 (44 cases, each must reach the Slang decline arm and name the op) and a byte-equal test for both `ScheduleHint` variants with a positive control. `cfamily::binary_f32/_f64` are not used here (grep: no call site; `assert_no_int_div_or_const` and `dtype_tag` are, and compile). Not shown: any device run.

— lane: fishstringer

## 0.15.0 — take unpopped 0.65.1 (BREAKING upstream; no source change here)

`unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` move from 0.64.0 to 0.65.1 in `fishstringer-slang-emit` and `fishstringer-slang-parse`. Unpopped 0.65.0 is breaking only for `cfamily::unary_f32`/`unary_f64` (now `Result`); this tree uses neither (it uses `cfamily::assert_no_int_div_or_const`, `dtype_tag`, `half_helpers`), so the take is a version bump. Verified at origin/main 87b8efe + this change: `cargo check --workspace --all-targets` clean, `cargo test --workspace` every result line `0 failed` (including `an_assume_never_changes_the_emitted_text_of_the_rest_of_the_kernel`), Cargo.lock holds one copy of each unpopped crate at 0.65.1. A PR vulkane waits on.

## 0.14.0 — take unpopped 0.64.0 (**BREAKING** upstream): `Stmt::Assume` is omitted from Slang output

`fishstringer-slang-emit`, `-slang-parse` and `-kernels-source` take `unpopped*` 0.64.0, whose exhaustive `Stmt` gains `Assume { cond }` (U50). `lower_kernel` now omits it: it is a pure value fact that reads, writes and orders nothing, and ignoring it is spec-permitted (`unpopped-cpu-c` does). `tests/lower_kernel_assume.rs` pins that a kernel with `Assume` statements emits byte-equal text to the same kernel without them (a statement that is not an Assume changes the text, as the control). An optimiser-hint lowering is a later row (UNVERIFIED against the target's documented hint). No other `Stmt` match needed a change: `gaps.rs` has a `_ => None` arm.

## 0.13.0 — take unpopped 0.63.3 (BREAKING upstream)

Take unpopped, unpopped-vocab, unpopped-cpu-c and unpopped-convert 0.63.3 (0.63.0-0.63.3; Numerics gains a spelling field). No `Numerics {` literal exists in this repo (git grep: 0 hits; control: `Stmt::Load` finds its uses), so no source change; the full workspace test run (declines by name, wide-int, tile, published fixtures) is green.

— lane: fishstringer

## 0.12.2 — test

Tests: I128/U128/I256/U256 operators in a kernel, and a module Call/CallTuple over them, decline by name (no emit, no panic); I32 controls lower.

— lane: fishstringer

## 0.12.1 — docs

ROADMAP row 18: E16, E17 and E19 are shipped (the row still said on-branch, next and in review).

— lane: fishstringer

## 0.12.0 — **BREAKING**: take unpopped 0.62.0; the tile statements and `MemorySpace::Tile` decline by name

Takes `unpopped`, `unpopped-convert`, `unpopped-cpu-c` and `unpopped-vocab` 0.62.0 (a PR vulkane waits on: it cannot move to 0.62 until this publishes). `Stmt` gained `TileLoad`, `TileMma`, `TileFill` and `TileStore`, and `MemorySpace` gained `Tile`; each is declined by name with a `slang target gap:` reason (the gap scan in `gaps.rs`, plus defence-in-depth arms in `kernel_lower.rs`). No transpose, no saturating variant. Verified: `cargo test --workspace` green (new `tile_decline_by_name.rs`; the published-fixtures table gained the four rows), `cargo clippy -D warnings`, `cargo tree -d` shows no duplicate `unpopped*`.

## 0.11.0 — **BREAKING**: take unpopped 0.61.0; HLSL consumer note; E17 round-trip tests

The three crates now require unpopped, unpopped-vocab, unpopped-convert and unpopped-cpu-c `0.61.0` (replacing 0.60.23); a consumer on `^0.60` needs the same bump, so vulkane-slang-emit's `fishstringer-slang-emit` pin moves with it.

unpopped 0.61.0 added the integer bit operations `Popc`, `Clz` and `Brev` to `UnaryOp`. Both Slang paths decline them **by name**: the elementwise speller (`slang_unary`, before the dtype check, with a backstop arm in the float speller) and the kernel path (a `ScalarExpr::Unary` arm that names the op; before it the decline said only "this expression"). Nothing new is lowered: HLSL has `countbits`, `firstbithigh` and `reversebits`, but none is spelled or measured here, and `firstbithigh(0)` is -1 where the IR's `Clz(0)` is the operand width, so a lowering needs an edge rule first. No spec section was read for this change. `tests/bit_ops_decline_by_name.rs` checks all three ops at I32 and U32 against a control kernel that lowers (the pre-fix decline did not name the op and failed the test). 64-bit rows are not lowered by the kernel path at all. `cargo test --workspace` passes at this commit; no device run.

Also in this release: (takes) The unpopped, unpopped-vocab, unpopped-cpu-c and unpopped-convert requirements move from 0.60.1 to 0.60.23 (crates.io). The workspace test suite passes unchanged. (superseded by 0.61.0.) (docs) `docs/hlsl-subgroup-consumer-note.md` states what `lower_kernel_hlsl_plain` needs and emits, quotes the DXC wave-intrinsics reference and the SM 6.6 `[WaveSize]` spec verbatim per intrinsic (inactive-lane, out-of-range-lane and type rules; where the spec states no result it says so), records one open item (a launch subgroup size outside 4..128 powers of two is not declined yet), and lists the 128/256-bit and E3M4/UE4M3 rows as scheduled emulation rows. Docs only; nothing was run. (tests) `tests/lower_multi_output_round_trip.rs` lifts the emitted two-output and hetero-u8 kernels back with unpopped-convert 0.60.23 `lift_elementwise_multi`. Output 1 and the u8 dtype return exactly; output 0 of the hetero kernel returns as the literal `tmp0 != 0.0` form (pinned, not claimed equal). Vacuity: wrong output counts refuse and a swapped-output source lifts to a different body. No device run.

## 0.10.1 — Slang `lower`: multi-output and hetero (u8 keep-mask) out-dtype plans, for interface callers

`Slang::lower_with` no longer refuses a plan with several outputs or an output whose dtype differs from the compute dtype (the u8
keep-mask of a dropout-class op). Like a runtime `Param`, such a plan changes the resource list the caller binds, so a legacy
caller is still refused (`UnsupportedPlanShape`, naming `CallerCaps::with_interface()`), and an interface caller gets explicit
`[[vk::binding]]` slots (inputs, then `output0..`, then the `Params_` block last), the `n` field and bounds guard, and a
`KernelInterface` whose per-output buffer dtype is `out_dtype_of(j)`. A single uniform output keeps its historical text and name
`output`. The bodies share one DAG (a value used by two outputs is computed once); the u8 conversion is applied at its own store,
never inside the shared node. A u8 output is declined with a typed error on a target that advertises no 8-bit arithmetic.
Verified: `tests/lower_multi_output.rs`, including slangc compiling both shapes and its reflected binding slots and `Params_`
offsets equalling the stated interface. NOT verified: a device run; the `fishstringer-slang-parse` lifter does not yet read the
multi-output form.

## 0.10.0 — **BREAKING**: take unpopped 0.60.1 (E1a: seven new `ElementKind` rows), each declined by name

`fishstringer-slang-emit` and `fishstringer-slang-parse` take `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` 0.60.1 (0.59.1 before; unpopped 0.60.0 is the BREAKING E1a release: seven new `ElementKind` variants `F128`, `I128`, `U128`, `I256`, `U256`, `F8E3M4`, `F8UE4M3` and `KernelError::DtypeNotComputed`). Breaking for our consumers because `ElementKind` is in our public API (the dependency-take rule, as for #51/#52/#53). No source change was needed: nothing in this emitter matches `ElementKind` exhaustively, the name tables end in a wildcard that declines. New test `new_dtype_rows_decline_by_name`: each of the seven is `DtypeSupport::Unsupported` on three targets (21 checks) and a launched copy kernel over each declines as `UnsupportedKernel` naming the dtype, with an F32 control that lowers. What Slang offers, measured with slangc 2026.8 by compiling `RWStructuredBuffer<T>` for HLSL (the Slang docs were not read): `float128_t`, `int128_t`, `uint128_t` are undefined identifiers; `FloatE4M3` and `FloatE5M2` exist; there is no E3M4 or unsigned-E4M3 type; so no new row has a spelling here. Verified: `cargo test --workspace --all-features` passes (0 failures), clippy `-D warnings` and `fmt --check` clean.

## 0.9.2 — CI: install a pinned dxc and make the HLSL compile assertions fatal without it

The `slang-emit` job downloads Microsoft's DirectXShaderCompiler release v1.9.2609 (`linux_dxc_2026_09_28.x86_x64.tar.gz`), checks its sha256 (`96faadc7...a39a1`, the digest GitHub records, re-computed by hand from a download on 2026-11-26) and sets `FISHSTRINGER_REQUIRE_DXC=1`, so the dxc assertions of `lower_kernel_hlsl_collectives` fail instead of skipping when dxc is absent. Nothing of dxc is vendored or redistributed (a CI download), so no THIRD-PARTY-NOTICES entry is added. UNMEASURED: the Linux asset has not been run by this lane (only the 1.9.0.5347 Windows dxc ran the assertions locally); the first CI run of this change is its first measurement, a failing download makes CI red, which is intended. Red-first for the env var, run locally (dxc 1.9.0.5347 on the Windows box): with dxc NOT on PATH and `FISHSTRINGER_REQUIRE_DXC=1` the test FAILS with `FISHSTRINGER_REQUIRE_DXC is set but `dxc` could not be run` (red); the same run with the variable unset passes without running dxc (the vacuous skip this change removes); with dxc on PATH and the variable set all 7 tests pass (green). The first CI run is read and reported by the fishstringer lane. Shader model 6.6 is the minimum for the plain HLSL (`[WaveSize]`; vulkane measured an error at cs_6_0 and cs_6_5).

## 0.9.1 — take unpopped 0.59.1 (`fixtures`): by-name decline tests driven by the published per-`Stmt` fixtures

`fishstringer-slang-emit` takes `unpopped`/`unpopped-vocab`/`unpopped-cpu-c`/`unpopped-convert` 0.59.1 and adds a dev-dependency on `unpopped` with the `fixtures` feature. New test `published_fixtures_decline_by_name`: every published fixture passes `check_kernel`/`check_module`, an explicit per-variant table (46 variants) records lowers / named gap / "not lowered yet", and a Slang-side mutant (disabling the Collective gap) fails two tests. The exclusive and inclusive Sum/Max/Min/Prod scans (0.58.4 added exclusive Max/Min/Prod) are declined by name as the collective gap. No emitter behaviour changed. Fuel's NaN-row results have not arrived, so the sign-guard follow-ups are still open.

## 0.9.0 — **BREAKING**: subgroup collectives lower on the new HLSL-only entry points (`Slang::lower_kernel_hlsl`, `lower_module_hlsl`)

Board 506. New public `Slang::lower_kernel_hlsl` and `Slang::lower_module_hlsl` lower a `Subgroup`-scope `Collective` to HLSL wave intrinsics: `Reduce` Sum/Prod/Max/Min/And/Or/Xor over `I32`/`U32`/`F32` (a float Max/Min declines by name: the HLSL NaN rule is unmeasured), `Shuffle` Idx/Up/Down/Xor (a lane with no source keeps its own value, as the oracle does), `Vote` All/Any (a `U32` 0/1) and `Broadcast`. The default `lower_kernel`/`lower_module` are unchanged and still decline every collective; `Scan`, `ReduceWith`/`ScanWith`, `CollectiveTuple`, `Vote` Ballot and block scope stay declined on both. Each collective is wrapped in `__target_switch { case hlsl: .. }` with no default, so `slangc` fails the text for SPIR-V, GLSL, Metal, WGSL and CUDA: the SPIR-V and GLSL declines are not lifted by the back door. Measured with slangc 2026.8: HLSL compiles, the other five targets fail, and an unguarded control compiles for all six. Test `lower_kernel_hlsl_collectives`: all 14 lowered forms compile for HLSL and are refused for SPIR-V and GLSL, a guard-removed mutant compiles for SPIR-V, the declines are named. A kernel with a collective must state ONE subgroup size (`LaunchShape::with_subgroup(n, n)`, a power of two from 4 to 128) or it declines by name: `n` is spelled as a literal in the shuffles and the entry carries `[WaveSize(n)]` (shader model 6.6; which driver accepts it is UNVERIFIED), because HLSL waves are 32 or 64 lanes and the oracle's `n` is the launch's. Shuffle edge rules follow the oracle: `Idx`/`Broadcast` read lane `operand mod n` (non-negative remainder), `Up`/`Down`/`Xor` keep the lane's own value when the source is outside `0..n`, an unsigned operand is compared in `uint` so a huge value cannot wrap into range. `I32` And/Or/Xor go through `uint` (dxc's `WaveActiveBit*` take only `uint`: found by vulkane with dxc 1.9.0.5347 on the first push, now asserted by running `dxc -T cs_6_6` on the `slangc -target hlsl` output of all 14 forms). The emitted text of `lower_kernel_hlsl` is Slang, not HLSL (dxc cannot read `__target_switch`): the pipeline is `slangc -target hlsl` then dxc. For a pure-Rust consumer that cannot run slangc (vulkane-hlsl-emit) a third public function, `Slang::lower_kernel_hlsl_plain`, returns the same lowering as plain HLSL with the intrinsics called directly and NO guard; the caller must prepend `#ifdef __spirv__ #error` and `#ifdef __SLANG__ #error` (vulkane's measurement: `__spirv__` is defined only by `dxc -spirv`, `__SLANG__` by slangc). Test: all 14 plain forms pass `dxc -T cs_6_6`, compile to SPIR-V under `dxc -spirv` without the guard (control) and fail there with it. NOT run on a device: the wave intrinsics are compiled, never executed, and WaveReadLaneAt with a per-lane (non-uniform) lane argument in Up/Down/Xor is UNVERIFIED against shader-model rules. Proposed 0.9.0: new public functions are additive, but a decline becomes a lowering on them, and a collective-using kernel's behaviour on the HLSL path is new (pm-assist rules).

## 0.8.0 — take unpopped 0.59.1 (U63 uniformity guard): dependency line only

`fishstringer-slang-emit` and `fishstringer-slang-parse` take `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` 0.59.1 (0.58.0 before). Dependency lines and `Cargo.lock` only; no source change, nothing breaks for our consumers (the new `KernelError::CollectiveAfterReturn` is a unit variant of a `non_exhaustive` enum, and we have no wildcard-arm dependence). Verified: `cargo test --workspace --all-features` passes on every test target (0 failures), including `fuzz.rs` and `backend_declines.rs` that baracuda's 0.59.1 bump was blocked on. This unblocks baracuda's dev-dep tests.

## 0.7.0 — **BREAKING**: takes unpopped 0.58.0 (breaking upstream); the new U8c statements decline by name

Take unpopped 0.58.0 (BREAKING upstream): `fishstringer-slang-emit`, `-parse` and `-kernels-source` now require unpopped, unpopped-vocab, unpopped-convert and unpopped-cpu-c 0.58.0. The new statements `Tcgen05Alloc`, `Tcgen05Dealloc`, `Tcgen05RelinquishPermit` are declined by name as target gaps (NVIDIA tensor memory, no Vulkan spelling), and `CopyUnpack` is held and declined by name. Test fixtures carry the new `Wgmma.a_regs` and `Tcgen05Mma.m/d_lane/b_ty/negate_*` fields; each new decline is pinned by a checker-valid-shaped case and mutant-checked (removing the `Tcgen05Alloc` gap arm fails the test).

`OP_SIGN` in unary, unary_f16, unary_bf16 and unary_f64 is now `isnan(x) ? 0 : sign(x)`. Measured by fuel (nan-sign-step): the unguarded SPIR-V FSign gives sign(NaN)=1.0 on the Radeon 610M (f32/f16/bf16; f64 ok) and 0 on the RTX 4070; KISS 6.2-0009 pins 0. Device run by fuel on branch bytes (ad5b324, slangc 2026.8): Radeon 610M sign(NaN)=0 on f32/f16/bf16/f64 with sign(+x)=1, sign(-x)=-1, sign(0)=0 intact; the published 0.6.0 bytes (byte-identical to a guard-removed mutant) give 1.0 on f32/f16/bf16. The RTX 4070 gives 0 either way (the driver lowers FSign NaN to 0), so it cannot tell guarded from unguarded.

NaN status of the other ops, by static read of the emitted text only (no device run, none claimed safe): the emitter's Sign/Step/Relu/Max/Min are written as compare-selects, but the measured Sign result shows a static read does not predict device behaviour, so all are UNMEASURED. Also UNMEASURED: Floor, Ceil, Round, Trunc, Pow, Atan2, FmaxIeee/FminIeee, FClamp, SmoothStep (raw GLSL.std.450 calls, NaN result implementation-defined).

— lane: fishstringer

`Place::Raw` and `Place::AllocRaw` now decline with their own reason instead of "this place" (`Place` is `#[non_exhaustive]`, so a residual arm stays). New test `u8c_statements_and_byte_places_decline_by_name` covers `Wgmma`, `WgmmaCommit`, `Tcgen05Mma`, `Tcgen05Ld`, `Place::Raw` and `Place::AllocRaw` (each must name itself and never say "this statement"/"this place"), with a control kernel. Mutation check: with the `Place` arms reverted the test fails on `Place::Raw` ("this place is not lowered yet"). Workspace test, clippy `-D warnings`, fmt green.

`Stmt::ProxyFence`, `Wgmma`/`WgmmaCommit`, `Tcgen05Mma`/`Tcgen05Ld` and `MemorySpace::Tensor` allocations are now recorded in `gaps.rs`, so they decline with `GAP_PREFIX` and a name (they are outside the Vulkan target for good). Before, a kernel carrying `Tcgen05Mma`/`Tcgen05Ld` (which unpopped requires to use a `Tensor` allocation) was declined as "a Constant or Global allocation" and the `stmts()` arms for them could never fire (aMusedPip review of #51, Medium). `lower_entry` also names `Tensor` in its allocation match. The `stmts()` arms for these variants stay as defence in depth, now commented as unreachable. `GridDepWait`/`GridDepLaunchDependents`/`MatrixLoad`/`MatrixStore` are NOT gaps (not taught yet) and still decline from `stmts()`.

The by-name test now builds checker-conforming kernels (32-lane subgroup, block 128, Shared/Private/Tensor allocations) and asserts the decline is not the unpopped checker's: the earlier test passed vacuously for `Wgmma`/`Tcgen05` because the checker's `WgmmaUnsupported`/`Tcgen05Unsupported` text also contains the name. Mutation check: with the `Tensor` allocation gap disabled the test fails on the Tcgen05 cases.

— lane: fishstringer

## 0.6.0 — **BREAKING**: take unpopped 0.57.0; U8c statements decline by name

`fishstringer-slang-emit` and `fishstringer-slang-parse` now depend on unpopped, unpopped-vocab, unpopped-cpu-c and unpopped-convert 0.57.0 (was 0.56.1), per docs/emitter-migration-u8c.md on unpopped. The statement lowering no longer has a wildcard arm: every `Stmt` variant is named, and `ProxyFence`, `Wgmma`, `WgmmaCommit`, `Tcgen05Mma` and `Tcgen05Ld` decline with `UnsupportedKernel` and a reason (Vulkan compute has no async proxy or tensor memory). Verified: `proxy_fence_declines_by_name` with an empty-kernel control; workspace test, clippy `-D warnings`, fmt and deny green; no kernel output changed.

## 0.5.1 — Slang entry-model reader (`SLANG.entry_model`) and `Backend::lower_with` / `CallerCaps` for runtime `Param`s; unpopped family 0.56.12

`fishstringer-slang-parse` gains `read_entry_model`, a CST reader wired into `SLANG` through `Frontend::with_entry_model`: the `[numthreads]` block, the `SV_DispatchThreadID` / `SV_GroupID` / `SV_GroupThreadID` / `SV_GroupIndex` semantics, and the file-scope `StructuredBuffer` / `RWStructuredBuffer` / `ConstantBuffer` globals the entry references, in slot order with the constant buffer last. A Slang entry whose resources are globals now lifts through `lift_kernel`; the six reference cases of unpopped-convert's `kernel_body_entry_model.rs` pass against this reader (`tests/entry_model.rs`), plus unreferenced-resource, constant-buffer-last and named-decline cases. `fishstringer-slang-emit` overrides `Backend::lower_with`: a plan that reads a runtime scalar `Param` is refused with `UnsupportedPlanShape` for a `CallerCaps::LEGACY` caller (`lower` and `try_generate` are that caller), and lowered for `CallerCaps::with_interface()` to a `ConstantBuffer` after the buffers with explicit `[[vk::binding]]` slots and a `KernelInterface` (bindings, params block, params); parameterless plans are byte-identical. The unpopped family moves 0.56.1 to 0.56.12 (crates.io). slangc compiles the new kernel; NOT device-run. Still open: tree-sitter-slang 0.3.1 puts `[shader("compute")]` in an ERROR node (the reader tolerates it).

All eight `arg_reduce_{last,any}_dim_{f32,f16,bf16,f64}` Slang kernels ignored NaN (every comparison against NaN is false), so `[1,NaN,0,5]` gave argmax 3 / argmin 2 where the torch convention, already the CPU rule, gives 1 / 1. They now use a NaN-aware comparator (`take_new`): a NaN displaces any non-NaN best, nothing displaces a NaN best except an earlier-index NaN (so both ops return the FIRST NaN), and the shared-memory tree merge treats two NaNs as equal so the lower index wins; without NaN, ties keep the first index and -0.0 == +0.0 as before, and an all-NaN row gives 0. Compiled with slangc 2026.8 via `kernels/compile.sh`, all 8 outputs pass `spirv-val --target-env vulkan1.1`. Rebuild: `fishstringer-kernels-source/kernels/compile.sh --out-dir DIR arg_reduce_*.slang` (slangc 2026.8, Python 3.15.2, Vulkan SDK 1.4.350.0 `spirv-val`). Device-run 2026-11-25 on the one adapter this lane has (AMD Radeon 610M, integrated; the RTX 4070 is not enumerated here) with the new `.spv` copied into a detached scratch worktree of fuel `680cf0f`: fuel's `vulkan_arg_nan_vectors_live` ran all 10 vectors x f32/f16/bf16/f64 x argmax/argmin; every non-skipped case got == want (e.g. `[1,NaN,0,5]` 1/1, `[1,5,NaN]` 2/2, `[NaN,1,5]` 0/0, `[3,NaN,NaN,1]` 1/1, 1024-row NaN@700 700/700; all-NaN, ties, +-0 and long-ties unchanged), 0 unlisted divergences. The test then FAILED by design: its 36 `KNOWN_DIVERGENT` pins (the old behaviour) now agree, so fuel must drop that list. bf16 cases on odd-length rows are skipped by the test (the kernel needs an even `n_cols`). Unchanged contract limit: the bf16 last-dim kernel needs an even `n_cols` (lane pair).

A plan kernel lowered with `CallerCaps::with_interface()` that reads a runtime `Param` now puts the element count first in its `ConstantBuffer`: `struct Params_ { uint n; float p0; ... }`, and its first statement after `uint i = tid.x;` is `if (i >= pb_.n) { return; }`, so a launch no longer has to be a multiple of 256. The interface's `params_block` states it: `n` (`u32`, offset 0), then `p<i>` at `4 + 4 * i`, size `4 + 4 * n_params`. Parameterless plans are unchanged: no block, no guard, exact dispatch, byte-identical text (asserted). Not part of any release yet (the block itself is row 1's, unreleased), so no consumer sees a layout change. Verified red-first (the block test failed before the change) and against two seeded mutants, each caught: the guard `>=` as `>`, and the `p<i>` offsets without the `+ 4`. slangc compiles the kernel; NOT device-run; the offsets are not yet cross-checked against slangc reflection for the plan path (the `lower_kernel` E2 test does that for the launched path). Multi-output and hetero out-dtype (the other two items in `docs/options-e17-slice3-abi.md`) are not in this commit.

## 0.5.0 — **BREAKING**: `VULKAN_ARITH_TOKENS` replaced by `vulkan_arith_tokens()` from the published `kiss-vulkan-vocab` 0.6.0

`fishstringer-slang-emit` now depends on `kiss-vulkan-vocab` 0.6.0 (crates.io) instead of carrying a hand copy of its `<arith>` names. The const `VULKAN_ARITH_TOKENS` (vocabulary 6, copied at Vulkane `e55e7fbc`) is gone; `vulkan_arith_tokens() -> Vec<&'static str>` returns `Arith::alphabet()`, which is vocabulary 7 and so also names the atomics tokens `a64`, `af32` and `af64`. `lower_kernel` emits none of those yet; only the list a consumer checks against grew. Verified red-first: the new test `the_token_list_is_the_published_vocabulary_not_a_copy` (the three atomics names come from the crate, the list equals `Arith::alphabet()`, `VOCABULARY_VERSION` is 7) failed to compile before the change and passes after; the existing token and gate tests pass unchanged; workspace tests, clippy `-D warnings` and `cargo deny` are clean. Migration: replace `VULKAN_ARITH_TOKENS` with `&vulkan_arith_tokens()`.

## 0.4.8 — CI moves the CodeRipper portfolio workflow pin to dc45e363

The `portfolio` job now calls the shared workflow at `dc45e3632ab9f471292458e5ccba5f375084a70a` (was `c72a6e03`). That commit installs CodeRipper 0.47.15 (its `CODERIPPER_VERSION`); coderipper main is 0.47.21, so the pin is not the newest release. CI configuration only; no code or version change. The job stays advisory, and this repo's lock carries no cookie.

## 0.4.7 — f32 `Copysign`/`Nextafter` lowered; canonical Apache-2.0 text in the root and `fishstringer-kernels-source`; `U64` shift mask

`Copysign` (inline) and `Nextafter` (helper `fs_nextafter`) now lower at f32 by bit operations on `asuint`; f64 still declines both, typed. Before this Slang refused both and Baracuda's cross-backend suite asserted the refusal, which now fails by design (pm-kernels approved, notice sent to baracuda). Verified by a Rust model of the same operations compared by bit pattern with std on an edge set (0, +-0, +-inf, NaN, sign crossing, subnormal boundary, MAX) and a seeded sample, seven seeded mutants each caught, the emitted text checked to contain the modelled operations, and `slangc` compiles. NOT device-run; `fs_nextafter` assumes denormals preserved (`-denorm-mode-fp32 preserve`, in the kernel header).
The root and `fishstringer-kernels-source` `LICENSE-APACHE` are the canonical Apache-2.0 text (the old copies lacked words; checked word for word against serde's), and the `U64` shift mask is 63.

## 0.4.6 — f32 `Erf`, `Erfc`, `Gelu`, `Lgamma` lower on the elementwise path (E17, second slice)

The emitter prepends f32 helper functions (`fs_erf`, `fs_erfc`, `fs_gelu`, `fs_lgamma`; erf by series below 1 and a continued fraction above, with `exp(-a*a)` split so the rounding of `a*a` is not amplified; lgamma by a shifted Stirling series with reflection for x <= 0) to a kernel that names one of them, and not otherwise. f64 declines them with a typed `UnsupportedDtype`. Generated kernels compile with `slangc`. Error is measured with an f32 Rust model of the same formulas against an f64 reference over sampled f32 bit patterns: erf 5 ULP, erfc 4, exact-erf gelu 5 (|x| < 12), lgamma 3 ULP for x >= 50. lgamma below 50 is stated as absolute error, 3.2e-5 on [-30, 50] with the poles excluded; its ULP error near the roots x = 1, 2 and on the negative axis is unbounded. This assumes accurate `exp`/`log`/`sin`; device primitive error is not measured (no device run). `Copysign` and `Nextafter` stay declined by design.

## 0.4.5 — `Cbrt`, `Asinh`, `Acosh`, `Atanh` lower on the elementwise path (E17, first slice)

`slang_unary_fp` now spells the four as inline polyfills (`fishstringer-slang-emit` `mod polyfill`) instead of declining. Generated kernels compile with `slangc`. An f32 Rust model of the same formulas, measured against an f64 reference over ~0.26M-1.0M sampled f32 bit patterns per op, gives a worst case of 3 ULP (asinh), 2 (acosh), 3 (atanh) and 1 (cbrt); this assumes accurate `log`/`sqrt`/`pow`, and device-side primitive error is not measured (no device run). `Erf`/`Erfc`/`Gelu`/`Lgamma` stay typed declines (they need a helper function), and `Copysign`/`Nextafter` stay declined by design (Baracuda's cross-backend suite asserts it; reversing is a decision for pm-kernels).

## 0.4.4 — `Slang::lower_module` grows buffer arguments, `CallTuple`, extern `spirv_asm` bodies and allocation arguments (E16, slices 2-5)

- **Buffer arguments.** A `Call` may pass the caller's buffer parameter (`CallArg::Buffer`) to a callee's buffer parameter. The Slang callee takes the binding and its strides and base as parameters (`RWStructuredBuffer<T> b<i>, int64_t b<i>_stride<d>…, int64_t b<i>_base`). The buffer's rank must be declared.
- **`CallTuple`.** A callee with `KernelFn::results` returns a struct `R<index>` (fields `v0, v1, …`, the first being `result`); `Stmt::CallTuple` unpacks it, a plain `Call` takes `.v0`. A results list of the wrong length is a typed decline.
- **Extern asm.** An `ExternCall` whose declaration has no `reference` but a `TargetBody` keyed `"slang"` with `BodyText::Asm` lowers to a Slang function `e<decl>` whose body is a `spirv_asm { … }` block (operands `{i}` become `$p<i>` and `result`). A reference still wins.
- **Allocation arguments.** A `Call` may pass a `Shared` or `Private` allocation (`CallArg::Alloc`) to a rank-1 buffer parameter as (array, stride 1, base 0); a callee passed an allocation at any call site takes that buffer as a generic `IRWArray<T>`.
- Still named declines: `Symbol` bodies, an `Asm` keyed to another target, `Constant` allocation arguments, several extern results, 16-bit float buffers in a callee. slangc-compiled in tests, not device-run.

## 0.4.3 — `deny.toml` allows CDLA-Permissive-2.0 (the portfolio template carries it)

Adds `CDLA-Permissive-2.0` (the webpki-roots data licence, allowed portfolio-wide) to the licence allow list of `deny.toml`, which stays `all-features = true` (PM ruling 2026-11-18). No crate of ours has it in its lockfile today (`webpki-roots` is absent from `Cargo.lock`), so this changes no check result; it keeps the template identical across the portfolio. Verified with `cargo deny check licenses`. No code change.

## 0.4.2 — tests pin the by-name refusal of `Collective` and `CollectiveTuple`, nested (no behaviour change)

A test (`collective_and_collective_tuple_decline_by_name_including_nested`) refuses every kind it builds (`Reduce`, `Scan`, `Broadcast`) as a `Collective` and as a `CollectiveTuple`, at the top level and nested in `If`, `For` and `While` bodies up to depth three (36 placements, counted), each with the `slang target gap: collective statement ...` reason. Control: the same nesting around a `Break` is not a gap. Mutation controls, each run and each failing the test: dropping the `Collective` arm, dropping the `For`/`While` recursion in `gaps.rs`, dropping the `If` recursion. `Shuffle` and `Vote` kinds are not built here. No code change.

## 0.4.1 — `Slang::lower_module` lowers a module's entry kernel with the helper functions and externs it calls (row 17 E16, first slice)

New public method `Slang::lower_module(&Module, entry)`: `Backend::lower_kernel` takes one `KernelFn` and cannot see a module, so the call constructs get their own entry point. The module goes through `check_module` first (acyclic call graph, valid callees). Every function the entry reaches is emitted callee-first as a Slang function `f<index>`; a `Stmt::Call` with scalar arguments becomes `l<r> = f<k>(args)`, and a `Stmt::ExternCall` whose declaration has a `reference` kernel emits a call of that reference body (the declaration's semantics by construction). Typed declines, reason starting `slang: `: an extern with no reference (`slang: ExternCall: no Slang body for extern `X``; `Asm` and `Symbol` bodies are not read in this slice), a buffer or allocation argument, `CallTuple`, a tuple-result callee, a callee with a launch, an allocation, a 16-bit float, or a read of a launch id. The gap scan runs on every reachable function. `lower_kernel` is unchanged. Tests (`tests/lower_module_calls.rs`, written red first) compile the call and extern outputs with `slangc` and pin each decline, with controls (the same extern with a reference lowers; a cyclic module is refused by the checker); `cargo test --workspace` and `cargo clippy --workspace --all-targets -D warnings` pass with `FISHSTRINGER_REQUIRE_SLANGC=1`. Not device-run. Additive.

## 0.4.0 — **BREAKING**: repin to unpopped 0.56.1, seven held statements refused by name; `lower_kernel` declares the capabilities a kernel needs as interface tokens (row 17 E19, option b)

`Slang::lower_kernel` now appends the capabilities the generated source needs to `KernelInterface::requires`, spelled as the `<arith>` names of the `vulkan:` vocabulary and sorted: `i64` (any `int64_t`, which includes the params block of every kernel with a buffer), `f16` and `st16` (`half` kernels), `i16` and `st16` (bf16, whose buffers are `uint16_t`). `f64` is reserved: no `F64` kernel lowers yet. The atomics tokens (`a64`, `af32`, `af64`) wait for the vocabulary's next version. New public items: `VULKAN_ARITH_TOKENS` (the vocabulary's names, copied from `kiss-vulkan-vocab` at Vulkane commit `e55e7fbc2090acc54d9a8e02b80b01f59a5a656c`) and `unmet_requirements(interface, target_arith)`, the reference consumer-side gate that returns the tokens a target lacks. Nothing in unpopped checks `requires` against a target and a name is free-form, so the gate lives with the consumer (a launcher, or Vulkane, that holds the device's tokens); tests pin every emitted token to the vocabulary list (with a control that a misspelling is not in it) and check that the gate names the missing token. Additive within this breaking release. The prose fidelity notes stay.
The root `README.md` no longer says the repository is a placeholder, and `ROADMAP.md` rows 17, 18 and 20 drop their stale "blocked on" text (docs only).
Docs: the mbarrier statements and `WgmmaWait`/`Tcgen05Commit` are recorded as held; with the 0.56.1 repin below the variants exist and are refused by name.
Repin to `unpopped`, `-vocab`, `-cpu-c`, `-convert` 0.56.1 (crates.io, no path patch): `Stmt::For` gained an `unroll` hint, which `lower_kernel` ignores (a hint, never a meaning), and the 0.56 mbarrier and matrix-wait statements are refused by name (`MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `WgmmaWait`, `Tcgen05Commit`: held and declined by name), one test covering all seven. Verified with `cargo test --workspace` and `cargo clippy --workspace --all-targets -D warnings` against 0.56.1.

**Breaking, for two reasons.** (1) The emit crates implement Unpopped's `Backend` and take its `KernelFn`, `ExprDag` and `KernelPlan` types, so moving 0.47 to 0.56.1 changes the public types consumers share with us. (2) The seven by-name declines (`MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `WgmmaWait`, `Tcgen05Commit`) turn what could have been lowerings into typed refusals. **Migration:** consumers pin `unpopped` ~0.56 together with this release.

## 0.3.10 — `lower_kernel` declines a dense `Mma` by name (row 17 E15 route b)

A dense `Mma` atom now declines with `slang: Mma: no cooperative-matrix shape for this atom `<name>` (kernel `<k>`)` instead of the generic "this statement is not lowered yet". It is not a target gap (no `slang target gap: ` prefix): mapping an atom to a `CoopMat` shape is route (a) of the coverage doc and needs the device's shape list (row E19) and a device measurement. Sparse and block-scaled atoms stay target gaps. Tested with a real `nvidia_m16n8k16_f16_f32` atom that passes `check_kernel`, with the control that the reason carries no gap prefix. Declines only; no kernel that lowered before changes.

## 0.3.9 — CI moves the CodeRipper portfolio workflow to the 0.47.5 pin

The `portfolio` job now calls the shared workflow at `c72a6e03479d914de8ea8a73609ba73e93a0de92` (installs CodeRipper 0.47.5). This repo has no `.coderipper.toml` and no `--skip-rule` or `check <rule>` use, so the rule-id migration tool had nothing to rewrite (`migrate-rule-ids.py --dry-run` exits 2: no `.coderipper.toml`; a search of tracked files for the 14 old names finds none). CI configuration only; no code or version change.

## 0.3.8 — every recorded Slang target gap has its own decline test; the README lists the whole boundary (row 17 E18)

Added the decline tests the gap list was missing: cluster-scope fence and atomic, `CopyAsync` into a cluster-peer place, `MulticastLoadReduce`, and the sparse (2:4) and block-scaled `Mma` atom arms (built from real `MmaAtom`s, with a dense atom as the control that is not a gap). Each asserts the `slang target gap: ` prefix and the construct named. The crate README now lists the full boundary in one place (dynamic shared extent, device and cluster barriers/fences/atomics, sparse and scaled `Mma`, peer/cluster/multicast places, multi-device and cluster launches) and drops the stale "needs unpopped 0.45" line. Tests and docs only; no behaviour change.

## 0.3.7 — `lower_kernel` lowers 64-bit locals and Cast; a paged gather compiles (row 17 E13)

`Slang::lower_kernel` now accepts `I64` locals and constants (`int64_t`) and `ScalarExpr::Cast` for the conversions a C cast does exactly: integer to integer with `Saturation::Wrap`, and integer or float to `F32`/`F16` with round-to-nearest-even and `Wrap`. Float to integer, any other rounding or saturation, and `Bf16` on either side decline by name. With the existing nested `For`, `If`, `I32` buffers and strided views, a FlashInfer-shaped paged gather written by hand in the IR now lowers: the page table (`indptr`, `indices`, `last_page_len` as `I32` buffers) is read into locals, the KV row offset is computed in `int64_t`, and the kernel compiles to SPIR-V with `slangc` (required, not skipped). 64-bit offsets need `shaderInt64`, the same feature the params block already records. Integer `Div`/`Rem` are not in the IR, so the gather loops over pages and rows instead of dividing. A buffer index is still 32-bit in Slang: a KV cache past 2^32 elements is the launcher's to avoid (physical-storage-buffer addressing is not used). Not run on a device, and not yet compared against the oracle or the CUDA launcher. Additive.

## 0.3.6 — `lower_kernel` lowers f16 and bf16 buffers, locals and arithmetic (row 17 E11)

`Slang::lower_kernel` now accepts `F16` and `Bf16` kernels. `F16` is Slang's `half` throughout (constants as `((half)x)`). `Bf16` has no Slang scalar, so a bf16 buffer is `StructuredBuffer<uint16_t>` read through `bf16_to_f32_` and written through `f32_to_bf16_` (round to nearest even, NaN stays a quiet NaN), bf16 locals and shared/private arrays are `float` holding a bf16-representable value, and every bf16 `Add`/`Sub`/`Mul` is rounded back with `bf16r_`; the generated source carries the three helpers and the float `-denorm-mode-fp32 preserve` argument. The interface gains a fidelity note that the kernel needs `shaderFloat16` and 16-bit storage (the capability vocabulary is row E19). A 16-bit float scalar parameter, packed (multi-lane) locals and fp8 still decline. An f16 and a bf16 `x*2+y` kernel compile to SPIR-V with `slangc` (required, not skipped). Not run on a device, so the bf16 rounding is not yet compared exhaustively against the oracle. Additive.

## 0.3.5 — `lower_kernel` lowers integer atomics (row 17 E10)

`Slang::lower_kernel` now lowers `AtomicRmw` (`Add`, `Max`, `Min`, `And`, `Or`, `Xor`, `Exchange`) as `InterlockedAdd/Max/Min/And/Or/Xor/Exchange(dest, value[, old])` and `AtomicCas` as `InterlockedCompareExchange(dest, expected, desired[, old])`, on an `I32`/`U32` buffer element or `groupshared` element, with the optional old value in a local. Slang takes neither a scope nor a memory order (Vulkan fixes the scope by the storage), so both are dropped and the atomic is at least as strong as asked. Float atomics decline by name (`a float atomic (needs VK_EXT_shader_atomic_float ...)`), as do 64-bit ones: the emitter cannot yet say the device has the feature (row E19). A cluster scope or a peer place is a named target gap. A histogram with a shared max and a CAS lock, and every integer combine, compile to SPIR-V with `slangc`; the float and cluster declines are tested. Additive. Not run on a device.

## 0.3.4 — `lower_kernel` lowers lane, subgroup and device ids (row 17 E12)

`Slang::lower_kernel` now lowers the remaining execution ids: `LaneId` is `WaveGetLaneIndex()`, `SubgroupSize` is `WaveGetLaneCount()`, `SubgroupId` is derived as `SV_GroupIndex / WaveGetLaneCount()` (the entry point gains an `SV_GroupIndex` argument), and `DeviceRank`/`DeviceCount` are the constants 0 and 1 (a multi-device launch is already a named gap). The subgroup ids read the device's subgroup size, so the sizes a kernel is valid for stay `LaunchShape::subgroup`, which the core-derived half of the `KernelInterface` already carries. A 3-D copy over an odd grid (block 4x2x2, grid 3x5x7) and every id compile to SPIR-V with `slangc`. Vulkan workgroup-size and dispatch limits are not checked by the emitter (they are device properties; row E19). Verified: workspace tests and `clippy -D warnings` pass. Not run on a device.

## 0.3.3 — `lower_kernel` lowers barriers and fences (row 17 E7)

`Slang::lower_kernel` now lowers `Barrier{Block}` to `GroupMemoryBarrierWithGroupSync()`, `Barrier{Subgroup}` to `AllMemoryBarrierWithWaveSync()`, and `Fence` at block, subgroup and device scope to `GroupMemoryBarrier()`, `AllMemoryBarrier()` and `DeviceMemoryBarrier()`. Slang's barriers take no memory order, so every `MemoryOrder` of a fence maps to the same full barrier: stronger, so correct, and the order distinction is lost (recorded in the module docs). Device and cluster barriers and cluster fences stay the named target gaps. With E5 this makes a cross-thread shared-memory kernel lowerable: a block reversal through a shared tile compiles to SPIR-V with `slangc` and its barrier sits between the write and the read (tested). Verified: workspace tests and `clippy -D warnings` pass. Not run on a device, so the reversal is not yet compared against the oracle.

## 0.3.2 — `lower_kernel` lowers static shared and private allocations (row 17 E5)

`Slang::lower_kernel` now lowers `Place::Alloc` on static allocations: a `Shared` one is a module-scope `groupshared T a<k>[N]` (an entry-local `groupshared` is not allowed in Slang), a `Private` one a function-local array. A `Constant` or `Global` allocation declines, because the IR gives a `Constant` allocation no initializer to emit; a launch-parameter extent stays the named target gap. Without the barriers of row E7 a shared array is only usable per thread, so the tile-transpose check waits for E7. Verified: a kernel using both spaces compiles to SPIR-V with `slangc`; both declines are tested; workspace tests and `clippy -D warnings` pass. Not run on a device.

## 0.3.1 — `lower_kernel` lowers control flow, masked access and comparisons (row 17 E4)

`Slang::lower_kernel` now lowers `If`, `While`, `For`, `Break`, `Continue`, `Return`, `MaskedLoad` and `MaskedStore`, with `CmpEq/Ne/Lt/Le/Gt/Ge` as conditions and masks (a non-comparison is tested `!= 0`). A masked access sits inside the branch, so memory is untouched when the mask is false. A `For` lowers only with a nonzero constant step, because the oracle traps on a zero step and a GPU cannot; any other step declines `For: step not a nonzero constant`. Locals are hoisted to one declaration at the top of the entry. Verified: a kernel using every one of these statements compiles to SPIR-V with `slangc`, the step declines are tested, workspace tests and `clippy -D warnings` pass. Not run on a device, so the loop and branch semantics are not yet compared against the oracle.

## 0.3.0 — **BREAKING**: `lower_kernel` buffers are strided views with a parameter block (row 17 E2)

`Slang::lower_kernel` now lowers scalar parameters (`F32`/`I32`/`U32`) and buffers of any declared rank as strided views: element offset `base + sum(coord_d * stride_d)` in `int64_t`, with every stride, base and scalar in one `ConstantBuffer` bound after the buffers. **Breaking for consumers of the 0.2.0 interface:** a rank-1 buffer is no longer a flat index, so every lowered kernel now carries a `ParamsBlock` (fields `b<i>_stride<d>`, `b<i>_base`, `p<i>`, `int64_t` strides/bases) and buffer binding slots are dense in buffer order. A buffer with no declared rank is declined. No shape field and no bounds check is emitted; the block needs `shaderInt64` (fidelity note on the interface). Verified: a new test compares the stated `ParamsBlock` offsets and size with `slangc -reflection-json`, and fails when the sizes are mutated; slangc compiles both kernels to SPIR-V; workspace tests and `clippy -D warnings` pass. Not run on a device. **Who is affected:** baracuda's Slang emitter and any consumer of `fishstringer-slang-emit` that launches a kernel from `Slang::lower_kernel`'s `KernelInterface`. **Migration:** read `interface.params_block` and upload each field at its stated offset (`b<i>_stride<d>` and `b<i>_base` as little-endian `i64`, `p<i>` as the scalar's type), bind the block at the slot after the last buffer binding, and read buffer slots from `interface.bindings` rather than assuming slot = parameter index.

## 0.2.0 — **BREAKING**: repin to unpopped 0.47.0 (sk8); `unpopped-convert` is its own crate

`fishstringer-slang-emit` and `fishstringer-slang-parse` now pin `unpopped`, `unpopped-vocab` and `unpopped-cpu-c` at 0.47.0 (structure_key sk8). The Unpopped `convert` feature became the crate `unpopped-convert`: the parse crate depends on it directly and imports `unpopped_convert::`; the emit crate's `convert` feature is now a marker feature that gates the round-trip unit test, with `unpopped-convert` as a dev-dependency. Verified: workspace build, `clippy -D warnings` and all workspace tests pass with `--all-features`; the structure-keyed conformance cells passed unchanged.

## 0.1.4 — Slang `lower_kernel` first slice (launched elementwise kernels)

`Slang::lower_kernel` now lowers a launched kernel with rank-1 `F32`/`I32`/`U32` buffer parameters, `Let`/`Load`/`Assign`/`Store` and `Local`/`Const`/`ConstInt`/`Exec`/`Add`/`Sub`/`Mul`, and returns a `KernelInterface` (entry symbol, one binding per buffer in order, the `slangc` denorm arguments). No parameter block yet: strided views and scalar parameters are doc row E2, so the layout test against slangc reflection comes with it. Anything else is `UnsupportedKernel` ("not lowered yet"); the gap declines run first. Verified: 3 new tests (lowers with its interface, `slangc` compiles the output to SPIR-V, what stays declined), workspace tests and clippy `-D warnings` pass. Not run on a device. ROADMAP row 17, doc row E1 in part.

## 0.1.3 — E3 re-scoped to harness 0.0.17; ROADMAP row 19 done, row 20 added

Docs only. `docs/SLANG_EMISSION_COVERAGE.md` E3 now says what `unpopped-harness` 0.0.17 provides (exhaustive unary-f32 plan-path compare on Vulkan) and what it does not (launch kernels, views, launch shapes); the harness is to be used from a separate test crate, never as a dev-dependency of the emit crate. ROADMAP row 19 moves to Done; new row 20 records the request to the Unpopped lane.

## 0.1.2 — Slang declines peer, cluster and multicast places and multi-device launches

Completes ROADMAP row 19 / doc E18: `Slang::lower_kernel` declines `Place::ClusterPeer`, `Place::Peer`, `Place::Multicast`, `MulticastLoadReduce`, `devices > 1` and cluster launches with the `slang target gap: ` prefix. Tests: 3 new in `slang_target_gaps_are_typed_declines.rs` (8 pass), including the one-device control. Not covered: `Mma` sparse/scaled arms (no test builds an atom). Stacked on #23 (unpopped 0.45.12).

## 0.1.1 — docs

Docs only.

## 0.1.0 — **BREAKING**: repin unpopped to 0.45.12; held statements decline by name

`fishstringer-slang-emit` and `fishstringer-slang-parse` move from `unpopped` 0.43.2 to 0.45.12 (the release with `KernelInterface`, unblocking ROADMAP row 17); `cargo test --workspace` passes unchanged. `Slang::lower_kernel` now declines `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple` by name (held). Tested for `AsyncCommit` and `AsyncWait`; the `CopyAsync` and `Collective` arms are untested (no test builds one).

## 0.0.22 — Slang target gaps are named typed declines

`Slang::lower_kernel` now declines dynamic shared extent, device/cluster-scope barriers, cluster-scope fence/atomic and sparse or block-scaled `Mma` with `UnsupportedKernel` whose reason starts with the new `GAP_PREFIX`; listed in the crate README (doc row E18, ROADMAP row 19, first part). Verified by `tests/slang_target_gaps_are_typed_declines.rs` (5 tests, including the no-gap control). Not covered: `Mma` atoms (no test builds one), peer/cluster places and `devices > 1` (need unpopped newer than 0.43.2).

## 0.0.21 — refresh the changelog tools to kit v3

Re-copies `tools/stamp-version.py` and `tools/check-fragment.py` from the portfolio kit (refactored after Codacy flagged the first copies: bandit subprocess use, cyclomatic complexity). No change in behaviour. Tooling only; no crate code changes.

Also adds `docs/SLANG_EMISSION_COVERAGE.md` (PR #20, merged unstamped; folded here at the PM's request): what `fishstringer-slang-emit` lowers today (scalar contiguous Elementwise only; `lower_kernel` is the typed decline) and one row per construct family it would need to emit everything Slang can express, with owner, size, the test that will show it and the typed decline for what Slang cannot express. ROADMAP rows 17 to 19. Docs only; spellings marked probe are unverified until slangc and a device run.

## 0.0.19 — ROADMAP row 12 done (redirect crates published)

Moves ROADMAP row 12 to Done: `vulkane-slang-emit` and `vulkane-slang-parse` 0.22.0 are on crates.io over `fishstringer-slang` 0.0.17 (PM notice 2026-11-11; crates.io max_version 0.22.0 for both). Docs only.

## 0.0.18 — changelog fragments and `tools/stamp-version.py`

The repository adopts the portfolio's fragment-plus-stamp flow (PM task 2026-11-12): a PR adds one `changelog.d/<topic>.md`
and edits no version line, `Cargo.lock` or `CHANGELOG.md`; the PM stamps the number at merge. Adds `tools/stamp-version.py`,
`tools/check-fragment.py`, the `Changelog fragment` workflow and `CHANGELOG.md`. No crate code changes.

## 0.0.17 — NaN-propagating max/min

NaN guards in 12 kernels: an `isnan` select in `unary*` (relu), `reduce*` and `reduce_last_dim*` (including the Wave path),
because slangc 2026.8's `FMax`/`FMin` drop NaN. Regenerated at slangc 2026.8; the 12 changed `.spv` differ on purpose
(PR #15). Fuel measured 72 of 72 cases per adapter (AMD 610M, RTX 4070) propagating NaN.
