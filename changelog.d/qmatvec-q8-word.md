kind: new kernel `qmatvec_q8_0_word.slang`
---
`fishstringer-kernels-source` adds `qmatvec_q8_0_word.slang` (ROADMAP row 22, slice 3): the Q8_0 x F32 gemv loading
eight quant bytes and two `float4` of `A` at a time, with the same bindings, parameters and dispatch count as
`qmatvec_q8_0.slang`. It takes 0.33 to 0.76 of the old time on an RTX 4070 Laptop and 0.36 to 0.57 on a Radeon 610M
at the shapes measured with K from 512 to 8192. At K of 128 and below the 610M is 10 to 16% slower. Sums are added in
another order, so results differ by rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will
see the new output reported as `missing` by `regen_gate.py` until it adds or skips it.
