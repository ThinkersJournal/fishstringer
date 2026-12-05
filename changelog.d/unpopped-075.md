kind: breaking
---
Take `unpopped` 0.75.0 and `kiss-vulkan-vocab` 0.40.0

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.75.0, and `kiss-vulkan-vocab` is 0.40.0. `unpopped` types are in this project's public API, so a consumer moves to the same `unpopped` version.

Upstream 0.72.0 widens `ScalarExpr::ConstInt` to `i128`; `lower_kernel` was adjusted for it. `fishstringer-slang-parse` lifts through `unpopped-convert`, so upstream converter changes since 0.70.2 can apply to lifted source; see the `unpopped` changelog.

Verified: `cargo test --workspace --all-features` with `FISHSTRINGER_REQUIRE_SLANGC=1` (slangc 2026.8), `cargo clippy --workspace --all-targets -- -D warnings` with and without `--all-features`, and `cargo fmt --check` pass. Not run on a device.
