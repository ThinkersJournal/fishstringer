kind: new kernels `qmatvec_q4_0_word.slang` and `matmul_q4_0_tiled_word.slang`
---
`fishstringer-kernels-source` adds `qmatvec_q4_0_word.slang` and `matmul_q4_0_tiled_word.slang` (ROADMAP row 22,
slice 3): the Q4_0 x F32 gemv and tiled matmul loading four quant bytes and two `float4` of `A` at a time, with the same
bindings, parameters and dispatch counts as the kernels beside them. The gemv takes 0.25 to 0.60 of the old time on an
RTX 4070 Laptop and 0.27 to 0.63 on a Radeon 610M at K from 512 to 8192; the tiled matmul 0.42 to 0.97 and 0.44 to
0.79 at the shapes measured. At small K (128 and below) there is no gain, and some cases are up to 22% slower. Sums are
added in another order, so results differ by rounding. The old kernels are unchanged. A consumer that commits its own
`.spv` will see the new outputs reported as `missing` by `regen_gate.py` until it adds or skips them.
