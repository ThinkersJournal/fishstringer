kind: new kernel `qmatvec_q6_k_word.slang`
---
`fishstringer-kernels-source` adds `qmatvec_q6_k_word.slang` (ROADMAP row 22, slice 3): the Q6_K x F32 gemv loading
words and taking 16 elements at a time, with the same bindings, parameters and dispatch count as `qmatvec_q6_k.slang`.
At the shapes measured with K from 1024 to 8192 it takes 0.19 to 0.26 of the old time on an RTX 4070 Laptop and 0.26 to
0.58 on a Radeon 610M; at K = 256 the 610M is 5% slower. Sums are added in another order, so results differ by
rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will see the new output reported as
`missing` by `regen_gate.py` until it adds or skips it.
