kind: **BREAKING**: take unpopped 0.112.0
---
Takes `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` 0.112.0 (was 0.106.1). `lower_kernel` now declines by name the statements 0.112.0 added: `MmaRawDescriptor`, `Tcgen05Shift`, the tensor-map family (`CopyTensor`, `PrefetchTensor`, `CopyTensorStore`, `GatherTensor`, `ScatterTensor`, `TensorMapReplace`, `TensorMapFence`, `TensorMapCopyFence`), `CopyBulkReduce`, `CopyBulkCluster`, `StoreAsyncCluster` and `AsyncCopyArrive`. Emitted output for every accepted kernel is unchanged. Verified: `cargo check --workspace --all-targets`; `fishstringer-slang-emit` lib tests (18) and `fishstringer-slang-parse` tests pass.

— lane: fishstringer
