kind: `lower_kernel` lowers `Abs` of an `F32`
---
`|x|` is emitted as a sign-bit clear. Other operand types decline by name. The `unpopped::launch_cases` case `fma_shape_f32` now lowers and compiles with `slangc`, so 10 of 11 cases lower. Not run on a device.
