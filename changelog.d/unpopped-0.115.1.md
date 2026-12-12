kind: **BREAKING**: takes `unpopped` 0.115.1
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move from 0.112.0 to 0.115.1. `lower_kernel`
declines by name what is new: the `LoadGroup` statement, and an `ExternCall` with memory operands. Kernels without
them lower as before.
