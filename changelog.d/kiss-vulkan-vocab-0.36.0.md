kind: take `kiss-vulkan-vocab` 0.36.0
---
`fishstringer-slang-emit` moves from `kiss-vulkan-vocab` 0.6.0 to 0.36.0. The two published sources (`src/`) are identical and both are vocabulary 7, so `vulkan_arith_tokens()`, `KernelInterface::requires` and the emitted text do not change. Verified by diffing the two crate sources and by the workspace tests.
