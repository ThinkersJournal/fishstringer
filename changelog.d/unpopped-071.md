kind: breaking
---
Take `unpopped` 0.71.0

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.71.0. `unpopped` types are in this project's public API, so a consumer moves to the same `unpopped` version. `kiss-vulkan-vocab` stays 0.39.0.

`fishstringer-slang-parse` lifts through `unpopped-convert`, so upstream's 0.71.0 converter changes can apply to lifted source; see the `unpopped` changelog (loop bounds that read memory, constant types and loop signedness, mutable reference parameters, `__shared__` pointer declarations declining).

Verified: `cargo test --workspace --all-features`, clippy with `-D warnings` and `cargo fmt --check` pass. Not run on a device.
