kind: **BREAKING**: take unpopped 0.91.0 and kiss-vulkan-vocab 0.44.0
---
`fishstringer-slang-emit` and `fishstringer-slang-parse` now require `unpopped` 0.91.0 (was 0.80.0), and
`fishstringer-slang-emit` requires `kiss-vulkan-vocab` 0.44.0 (was 0.42.4). Both are public dependencies, so this is
breaking.

Nothing new is lowered. The new statements `LetGroup`, `AssignGroup`, `StoreAggregate`, `Trap`, `Print`, `Sleep`,
`Sample`, `MatVec` and `OuterAccumulate`, and the new expressions `Aggregate` and `Field`, are declined as not lowered
yet.

`Cargo.lock` takes `serde` 1.0.230 (1.0.229 is yanked); the `serde_json` dev-dependency now asks for at least 1.0.157.

Also adds ROADMAP row 22: the Slang emitter takes a description of the target GPU and tunes for it (documentation only).

Verified with `cargo test --workspace --all-features` (170 passed, 0 failed), clippy and rustdoc with warnings denied,
and `cargo deny check`. No device run.
