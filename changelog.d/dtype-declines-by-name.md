kind: Changed
---
The elementwise path lowers `f16` and `bf16` on a target that advertises the `i16` and `st16` arithmetic capabilities: `uint16_t` storage, `float` arithmetic, each result rounded back to the narrow type (ties to even); `Div` and `Fma` at those dtypes decline by name; a body that only moves bits (copy, `neg`, `abs`, `copysign`, `max`, `min`, `select`) moves the raw 16-bit word, so a NaN keeps its bits. The other unlowered dtypes (f8e4m3fn, f8e5m2, i4, u4, b1, c64, c128) now decline with a sentence that names the dtype and what is missing, in place of one shared text.

— lane: fishstringer
