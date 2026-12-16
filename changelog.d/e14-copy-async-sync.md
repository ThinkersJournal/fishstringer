kind: `CopyAsync`, `AsyncCommit` and `AsyncWait` lower to a synchronous copy
---
`Stmt::CopyAsync` now lowers on the Slang target as a plain per-thread loop of loads and stores over its `elems` elements (elements from `valid` on are zero-filled; the cache and prefetch hints are ignored). `AsyncCommit` and `AsyncWait` emit nothing, and the kernel's own block `Barrier` publishes the tile. Slang has no async copy, so the overlap of copy and compute is lost: the result is correct, not fast, and is never a performance equivalent. A peer, cluster-peer or multicast end of the copy stays a named decline, and `AsyncCopyArrive` stays declined. Verified: new `tests/lower_kernel_copy_async.rs` (text pinned, compiled with `slangc`), the fixture table and the gap tests updated; no device run yet.

— lane: fishstringer
