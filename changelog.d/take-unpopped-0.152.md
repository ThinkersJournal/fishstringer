kind: **BREAKING**: take unpopped 0.152.1
---
`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` 0.152.1 (was 0.143.7), so a consumer no longer resolves two `unpopped` versions beside this crate. No source change was needed: the workspace builds, and `cargo test --workspace` passes, against 0.152.1. Forms new since 0.143.7 that the emitter does not lower still decline through its existing catch-all; declining `Place::PtrBytes` by name follows.
