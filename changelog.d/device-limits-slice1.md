kind: **BREAKING**: take unpopped 0.94.0; add `Slang::lower_kernel_for_device`
---
`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped` 0.94.0 (was 0.91.2), with
`unpopped-vocab` and `unpopped-convert` to match. These are public dependencies, so this is breaking.

New: `Slang::lower_kernel_for_device(kernel, dynamic_counts, &DeviceLimits)` lowers a kernel as `lower_kernel` does and
returns `DeviceLowerError::DoesNotFit` when one block of it is over the device's per-axis or invocation limits, requires
a subgroup size the device does not offer, or needs more shared memory than it has. The text of a kernel that fits is
unchanged, and `lower_kernel` itself is unchanged (ROADMAP row 22, slice 1).

The statements `Tcgen05MmaPair` and `Tcgen05Cp`, new in `unpopped` since 0.91.2, decline by name.
