kind: feature
---
`AtomicCasWeak` lowers to a plain `InterlockedCompareExchange` (never fails spuriously, which a weak contract allows); `stored` is whether the value found was the expected one. No memory order, scope, coherent mark or barrier is spelled. It behaved as specified on an RTX 4070 Laptop (driver 621.47) and a Radeon 610M (driver 0x800161).
