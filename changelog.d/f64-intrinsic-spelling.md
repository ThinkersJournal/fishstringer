kind: f64 intrinsic spelling: `Slang::lower_hlsl` and `Slang::lower_spirv` added; f64 constants are `double` literals
---
`fishstringer-slang-emit`: f64 intrinsic spelling. Two new entries, `Slang::lower_hlsl(&KernelPlan)` (text `dxc` compiles as
HLSL) and `Slang::lower_spirv(&KernelPlan)` (text `slangc` compiles to SPIR-V). Each writes the same text as `Slang::lower`
except that some f64 ops are declined by name (`UnsupportedDtypeForOp`). `lower_hlsl` declines 32 (28 unary: `Sqrt Rsqrt Exp
Log Tanh Sigmoid Silu Sin Cos Floor Ceil Round Trunc Exp2 Log2 Expm1 Log10 Log1p Sinh Cosh Tan Asin Acos Atan Asinh Acosh
Atanh Cbrt`; 4 binary: `Pow Rem RemTrunc Atan2`). `lower_spirv` declines 24 of those 32 (22 unary, `Pow`, `Atan2`) and
spells the other 8 (`Sqrt Rsqrt Floor Ceil Round Trunc Rem RemTrunc`). `Slang::lower` is target-agnostic and unchanged. An f64
plan's finite constants now carry the `L` suffix, so they are `double` literals. Tests: `tests/f64_intrinsic_spelling.rs`
(DXIL from `dxc -T cs_6_6`; SPIR-V from `slangc` and `spirv-val`; the 8/24 split is pinned as an exact set and compared with
the measurement; controls). No device run.
