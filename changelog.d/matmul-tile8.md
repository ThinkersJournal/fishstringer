kind: new kernel `matmul_tile8.slang`
---
`fishstringer-kernels-source` adds `matmul_tile8.slang` (ROADMAP row 22, slice 3): `matmul.slang` with 8x8 workgroups and
8x8 register tiles, with the same bindings, parameters and dispatch counts. Measured 13 to 37% faster than
`matmul.slang` at square sizes 640 to 2048 on an RTX 4070 Laptop and 7 to 16% on a Radeon 610M, and 11 to 16% slower on
the RTX 4070 at 256 and 512; the output was bit-identical. `matmul.slang` is unchanged. A consumer that commits its own
`.spv` will see the new output reported as `missing` by `regen_gate.py` until it adds or skips it.
