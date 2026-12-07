kind: **BREAKING**: take unpopped 0.75.9 and kiss-vulkan-vocab 0.42.0
---
Raises the `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-convert` pins from 0.75.6 to 0.75.9 and `kiss-vulkan-vocab` from 0.40.0 to 0.42.0 (the vocab line vulkane 0.42.0 is published against), as pm-kernels asked after the vulkane 0.42.0 publish. No source change was needed. `cargo test --workspace` at this head: exit 0, 43 test-result lines, none with a failure. No device run here.
