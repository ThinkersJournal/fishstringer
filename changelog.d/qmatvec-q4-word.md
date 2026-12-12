kind: new kernel `qmatvec_q4_0_word.slang`
---
`fishstringer-kernels-source` adds `qmatvec_q4_0_word.slang` (ROADMAP row 22, slice 3): the Q4_0 x F32 gemv loading
four quant bytes at a time, with the same bindings, parameters and dispatch count as `qmatvec_q4_0.slang`. Measured at
N = 4096 and K from 512 to 8192: 14 to 44% faster on an RTX 4070 Laptop and 42 to 70% faster on a Radeon 610M; about
the same at K = 96 and below. Sums are added in another order, so results differ by rounding. `qmatvec_q4_0.slang` is
unchanged. A consumer that commits its own `.spv` will see the new output reported as `missing` by `regen_gate.py`
until it adds or skips it.
