kind: feature
---
`AtomicCasWeak` lowers to a plain `InterlockedCompareExchange` (never fails spuriously, which a weak contract allows); `stored` is whether the value found was the expected one. No memory order, scope, coherent mark or barrier is spelled. F32 `Div` lowers to a correctly rounded sequence of floating-point operations (helper `div_f32_`) instead of declining; outside 2^-100..2^100 it falls back to a plain `/`. Both agree with the oracle on an RTX 4070 Laptop (driver 621.47) and a Radeon 610M (driver 0x800161): `Div` byte for byte over 32768 operand pairs. Tests pin the Slang spelling of a buffer with a record range (`MaskedLoad`/`MaskedStore` under `index < records`), which also agrees with the oracle on both devices in the unpopped-harness launch test. The ROADMAP header is brought to 0.31.0 / unpopped 0.139.0, and rows 10 and 14 record that Fuel has no request for either.

— lane: fishstringer
