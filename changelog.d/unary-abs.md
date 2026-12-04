kind: `lower_kernel` lowers `Abs` of an `F32`; take unpopped 0.69.0 and kiss-vulkan-vocab 0.38.2
---
`|x|` is emitted as a sign-bit clear. Other operand types decline by name. The `unpopped::launch_cases` case `fma_shape_f32` now lowers and compiles with `slangc`, so 10 of 11 cases lower. Not run on a device.

Dependency update: `unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` 0.69.0; `kiss-vulkan-vocab` 0.38.2.

The 0.18.1 entry gains a note on what earlier versions did with `GridDim` when the grid was given by dimensions.
