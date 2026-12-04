kind: **BREAKING**: take `unpopped` 0.69.0 (breaking upstream); `lower_kernel` lowers `Abs` of an `F32`
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.69.0, and `kiss-vulkan-vocab` is 0.38.2. `unpopped` types are in this project's public API, so a consumer moves to the same `unpopped` version.

`lower_kernel` emits `|x|` of an `F32` as a sign-bit clear. Other operand types decline by name. The `unpopped::launch_cases` case `fma_shape_f32` now lowers and compiles with `slangc`, so 10 of 11 cases lower. Not run on a device.
