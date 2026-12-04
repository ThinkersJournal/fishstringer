kind: take `unpopped` 0.69.1 and `kiss-vulkan-vocab` 0.39.0
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.69.1, and `kiss-vulkan-vocab` is 0.39.0. The vocabulary stays 7. No source change. Verified: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` pass. Not device-run.
