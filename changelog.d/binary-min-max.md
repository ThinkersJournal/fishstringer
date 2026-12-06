kind: `lower_kernel` lowers integer `Binary(Min|Max)`
---
A `Select` declines by name (float-only upstream; cond promotion and NaN cond unmeasured). `Binary(Min)` and `Binary(Max)` of two `I32` or two `U32` operands lower to `min(a, b)` / `max(a, b)` (exact, no NaN case). A float Min/Max declines by name (the NaN rule of the intrinsic is unmeasured). Found by unpopped (`min(tid, 3)` index). Verified by spelling and decline tests only; not device-run.

— lane: fishstringer
