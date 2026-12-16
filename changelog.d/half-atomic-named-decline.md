kind: a half-precision atomic declines by name
---
An `AtomicRmw` on an `F16` or `Bf16` element (what unpopped 0.143.7 lifts the Baracuda half-precision atomic add helper to) now declines with "a half-precision atomic" instead of the generic "an atomic on this element type". No lowering changes: `vulkaninfo` reports `shaderBufferFloat16AtomicAdd` false on the RTX 4070 Laptop and the Radeon 610M. Pinned by `a_half_precision_atomic_add_declines_by_name`.
