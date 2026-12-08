kind: **BREAKING**: take unpopped 0.80.0 and kiss-vulkan-vocab 0.42.4
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move to 0.80.0, and `kiss-vulkan-vocab` to 0.42.4.
The upstream types are in this crate's public API, so consumers must move with it. Two new IR variants are declined by name:
`Stmt::WgmmaFence` (with the other `Wgmma` statements) and `ScalarExpr::ExternPure` (not lowered yet). Both have tests.
