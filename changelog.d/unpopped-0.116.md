kind: BREAKING
---
Takes `unpopped` 0.116.4 (with `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c`). Its types are part of this
crate's API, so callers must move to 0.116 with it. `fishstringer-slang-emit` declines the new forms by name:
`Stmt::TileConvert` and `ParamKind::PtrArray`. Text emitted for kernels that lowered before is not meant to change.
