kind: `CopyAsync` lowers as a synchronous copy; HLSL entry points lower `Scan` of Sum and Prod
---
`Stmt::CopyAsync` now lowers on the Slang target as a plain per-thread loop of loads and stores over its `elems` elements (elements from `valid` on are zero-filled; the cache and prefetch hints are ignored). `AsyncCommit` and `AsyncWait` emit nothing, and the kernel's own block `Barrier` publishes the tile. Slang has no async copy, so the overlap of copy and compute is lost: correct, not fast, never a performance equivalent. A peer, cluster-peer or multicast end stays a named decline, and `AsyncCopyArrive` stays declined. Verified by the new `tests/lower_kernel_copy_async.rs` (text pinned, compiled with `slangc`); no device run yet.

`Slang::lower_kernel_hlsl` and `lower_module_hlsl` now also lower a subgroup `Scan` of `Sum` or `Prod` over `I32`/`U32`/`F32`: exclusive as `WavePrefixSum`/`WavePrefixProduct`, inclusive as that intrinsic joined with the lane's own value. It is the intrinsic only: no active-mask handling, nothing fused with a barrier. A `Scan` of any other op, `ReduceWith`/`ScanWith`, Ballot and block scope stay declined by name; the default `lower_kernel` still declines every collective. Verified by four new compile cases (slangc and dxc) and an exact-text test in `tests/lower_kernel_hlsl_collectives.rs`; no device run of the scans yet.

— lane: fishstringer
