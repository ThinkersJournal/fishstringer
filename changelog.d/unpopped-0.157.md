kind: **BREAKING**: take unpopped 0.157.1; decline its new statements by name
---
`unpopped`, `unpopped-vocab` (and the dev dependencies `unpopped-convert`, `unpopped-cpu-c`) move from 0.152.1 to 0.157.1, with `Cargo.lock`. 0.157 adds five `Stmt` variants (`MarkedMaskedLoad`, `AtomicRmwL2`, `LaneFact`, `SurfaceStore`, `ImageQuery`); the Slang emitter declines each by name with the typed `LowerError` rather than lowering it. Verified with `cargo check --workspace --all-targets` and the workspace tests under the build slot.
