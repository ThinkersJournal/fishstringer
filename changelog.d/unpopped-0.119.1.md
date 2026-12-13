kind: **BREAKING**: take `unpopped` 0.119.1 (from 0.116.4)
---
`fishstringer-slang-emit` and `fishstringer-slang-parse` now depend on `unpopped`, `unpopped-convert` and
`unpopped-vocab` 0.119.1. Their public API takes `unpopped` types, so a consumer must move with them.

The emitter lowers none of the new forms; each is declined by name: pointer array locals
(`LocalDecl::pointer_array`), `Stmt::StorePtr`, `Stmt::PtrToInt`, the element kind `F8UE5M3`, and a pure extern call
used as a `While` condition or a `For` bound. Verified by the decline tests, including the published fixtures for the
two new statements.

Decline messages for held statements are reworded, so a consumer that matches on their text must update; an
internal notes file is removed from the repository.
