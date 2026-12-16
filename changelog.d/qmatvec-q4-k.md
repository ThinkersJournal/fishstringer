kind: Q4_K gemv kernels `qmatvec_q4_k` and `qmatvec_q4_k_word` (ROADMAP row 22)
---
Adds two Slang kernels to `fishstringer-kernels-source`: a per-element Q4_K x F32 gemv baseline and a word-load variant. Both match an f64 reference built from ggml's `dequantize_row_q4_K` order (error over magnitude at most 2.2e-8). On the RTX 4070 Laptop (621.47) the word kernel takes 0.36 of the baseline's time at 4096 x 4096, on the Radeon 610M 0.25; measurements are in `docs/design-device-profile.md`. The parse corpus is now 156 kernels (61 residue, 95 unrecognized, 0 accepted).
