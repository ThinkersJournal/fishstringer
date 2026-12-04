kind: `lower_kernel` lowers a grid-stride loop; `GridDim` of a parameter-derived grid declines
---
A `For` whose step is built from `BlockDim` and a fixed `GridDim` (products, sums, integer casts) is now emitted with that value; it declined before, so every `unpopped::launch_cases` case did. With `LaunchShape::grid_dims` set, `GridDim` declines by name. `tests/launch_corpus.rs` runs the corpus (11 cases at `unpopped` 0.68.0): 9 lower and compile with `slangc`; `fma_shape_f32` (unary `Abs`) and `div_f32` decline by name. Not run on a device.
