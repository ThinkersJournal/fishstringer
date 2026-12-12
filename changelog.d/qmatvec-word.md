kind: BREAKING
---
Takes `unpopped` 0.116.4 (with `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c`). Its types are part of this
crate's API, so callers must move to 0.116 with it. `fishstringer-slang-emit` declines the new forms by name:
`Stmt::TileConvert` and `ParamKind::PtrArray`. Text emitted for kernels that lowered before is not meant to change.

`fishstringer-kernels-source` adds `qmatvec_q4_0_word.slang` and `matmul_q4_0_tiled_word.slang` (ROADMAP row 22,
slice 3): the Q4_0 x F32 gemv and tiled matmul loading four quant bytes and two `float4` of `A` at a time, with the same
bindings, parameters and dispatch counts as the kernels beside them. The gemv takes 0.25 to 0.60 of the old time on an
RTX 4070 Laptop and 0.27 to 0.63 on a Radeon 610M at K from 512 to 8192; the tiled matmul 0.42 to 0.97 and 0.44 to
0.79 at the shapes measured. At small K (128 and below) there is no gain, and some cases are up to 22% slower. Sums are
added in another order, so results differ by rounding. The old kernels are unchanged. A consumer that commits its own
`.spv` will see the new outputs reported as `missing` by `regen_gate.py` until it adds or skips them.

`fishstringer-kernels-source` adds `qmatvec_q8_0_word.slang` (ROADMAP row 22, slice 3): the Q8_0 x F32 gemv loading
eight quant bytes and two `float4` of `A` at a time, with the same bindings, parameters and dispatch count as
`qmatvec_q8_0.slang`. It takes 0.33 to 0.76 of the old time on an RTX 4070 Laptop and 0.36 to 0.57 on a Radeon 610M
at the shapes measured with K from 512 to 8192. At K of 128 and below the 610M is 10 to 16% slower. Sums are added in
another order, so results differ by rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will
see the new output reported as `missing` by `regen_gate.py` until it adds or skips it.

`fishstringer-kernels-source` adds `qmatvec_q6_k_word.slang` (ROADMAP row 22, slice 3): the Q6_K x F32 gemv loading
words and taking 16 elements at a time, with the same bindings, parameters and dispatch count as `qmatvec_q6_k.slang`.
At the shapes measured with K from 1024 to 8192 it takes 0.19 to 0.26 of the old time on an RTX 4070 Laptop and 0.26 to
0.58 on a Radeon 610M; at K = 256 the 610M is 5% slower. Sums are added in another order, so results differ by
rounding. The old kernel is unchanged. A consumer that commits its own `.spv` will see the new output reported as
`missing` by `regen_gate.py` until it adds or skips it.
