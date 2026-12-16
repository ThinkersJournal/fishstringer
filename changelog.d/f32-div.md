kind: feature
---
F32 `Div` lowers to a correctly rounded sequence of floating-point operations (helper `div_f32_`) instead of declining. It matched the oracle byte for byte on an RTX 4070 Laptop and a Radeon 610M over 32768 operand pairs; outside 2^-100..2^100 it falls back to a plain `/`.
