kind: **BREAKING**: take unpopped 0.106.1 and kiss-vulkan-vocab 0.45.2; add `Slang::lower_kernel_for_device`
---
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
