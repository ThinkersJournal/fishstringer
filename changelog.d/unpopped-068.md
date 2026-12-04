kind: **BREAKING**: take `unpopped` 0.68.0 (breaking upstream: `QualOp::Cos`)
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` are now 0.68.0. Upstream, the exhaustive `QualOp` gained `Cos` and `ApproxSpelling` gained `Cosf`, so a downstream match on either needs the new arm. No `Qualified` operation is lowered; `lower_kernel` now names the op in that decline (`the qualified op Cos`).
