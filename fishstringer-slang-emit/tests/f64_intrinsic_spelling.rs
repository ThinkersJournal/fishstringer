// SPDX-License-Identifier: MIT OR Apache-2.0
//! f64 intrinsic spelling. `Slang::lower_hlsl` (the text `dxc` compiles) declines 28 unary and 4 binary f64 ops by name;
//! `Slang::lower_spirv` (the text `slangc` compiles to SPIR-V) declines 22 unary and 2 binary of the same 32 by name and
//! spells the other 8; `Slang::lower` spells all 32, unchanged. Per-op classification is
//! measured from the DXIL `dxc -T cs_6_6` writes for the emitted text (an `fptrunc`/`fpext` or a `.f32` call), and, for
//! the SPIR-V-bound text, from the module `slangc -target spirv` writes (`OpFConvert`). Each measurement runs only when
//! `slangc`, `dxc`, `spirv-dis` and `spirv-val` are on PATH; `FISHSTRINGER_REQUIRE_SLANGC`, `FISHSTRINGER_REQUIRE_DXC` and
//! `FISHSTRINGER_REQUIRE_SPIRV_TOOLS` make the missing tool fatal.
//! NOT shown: any device run.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, GeneratedKernel, LowerError};
use unpopped::ir::{BinaryOp, OpDef, UnaryOp, input};
use unpopped::kernel::KernelFn;
use unpopped::plan::KernelPlan;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, TargetId, structure_key};

/// The HLSL-bound entry: `Slang::lower_hlsl` behind the `Backend` trait so `try_generate` can drive it.
struct SlangForHlsl;

impl Backend for SlangForHlsl {
    fn name(&self) -> &str {
        "slang-hlsl"
    }
    fn provider(&self) -> &str {
        "fishstringer"
    }
    fn lower_kernel(&self, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
        Slang.lower_kernel(kernel)
    }
    fn supports_dtype(
        &self,
        dtype: ElementKind,
        target: TargetId,
    ) -> unpopped::backend::DtypeSupport {
        Slang.supports_dtype(dtype, target)
    }
    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        Slang.lower_hlsl(plan)
    }
}

/// The SPIR-V-bound entry: `Slang::lower_spirv` behind the `Backend` trait.
struct SlangForSpirv;

impl Backend for SlangForSpirv {
    fn name(&self) -> &str {
        "slang-spirv"
    }
    fn provider(&self) -> &str {
        "fishstringer"
    }
    fn lower_kernel(&self, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
        Slang.lower_kernel(kernel)
    }
    fn supports_dtype(
        &self,
        dtype: ElementKind,
        target: TargetId,
    ) -> unpopped::backend::DtypeSupport {
        Slang.supports_dtype(dtype, target)
    }
    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        Slang.lower_spirv(plan)
    }
}

fn key(cat: OpCategory, arity: usize, dt: ElementKind) -> unpopped_vocab::StructureKey {
    let a = OperandDesc::new(1, &[7], &[1], dt, 4);
    structure_key(cat, &vec![a; arity + 1], ArchSku::Sm89)
}

fn gen_with(
    backend: &dyn Backend,
    def: &OpDef,
    cat: OpCategory,
    arity: usize,
    dt: ElementKind,
) -> Result<(String, String), String> {
    match try_generate(def, &key(cat, arity, dt), backend) {
        Ok(k) => Ok((k.source, k.name)),
        Err(e) => Err(format!("{e:?}")),
    }
}

/// Whether `name` runs. A missing tool skips the measurement (UNMEASURED) unless `require_var` is set in the environment.
fn tool(name: &str, arg: &str, require_var: &str) -> bool {
    let ok = Command::new(name).arg(arg).output().is_ok();
    if !ok {
        eprintln!(
            "UNMEASURED: `{name}` is not on PATH, so a measurement that needs it was skipped"
        );
        assert!(
            std::env::var_os(require_var).is_none(),
            "{require_var} is set but `{name}` could not be run"
        );
    }
    ok
}

fn slangc(source: &str, entry: &str, target: &str, out: &std::path::Path) {
    let src = out.with_extension("slang");
    std::fs::write(&src, source).expect("write");
    let o = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", entry, "-stage", "compute", "-target", target, "-o",
        ])
        .arg(out)
        .output()
        .expect("run slangc");
    assert!(
        o.status.success(),
        "slangc ({target}):\n{}\n{source}",
        String::from_utf8_lossy(&o.stderr)
    );
}

/// DXIL text for `source`, or `None` when slangc or dxc is not on PATH (UNMEASURED).
fn dxil(source: &str, entry: &str) -> Option<String> {
    if !(tool("dxc", "-help", "FISHSTRINGER_REQUIRE_DXC")
        && tool("slangc", "-v", "FISHSTRINGER_REQUIRE_SLANGC"))
    {
        return None;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let hlsl = dir.path().join("k.hlsl");
    slangc(source, entry, "hlsl", &hlsl);
    let asm = dir.path().join("k.asm");
    let o = Command::new("dxc")
        .args(["-T", "cs_6_6", "-E", entry])
        .arg(&hlsl)
        .arg("-Fc")
        .arg(&asm)
        .output()
        .expect("run dxc");
    assert!(
        o.status.success(),
        "dxc:\n{}\n{source}",
        String::from_utf8_lossy(&o.stderr)
    );
    Some(std::fs::read_to_string(&asm).expect("read asm"))
}

/// SPIR-V disassembly for `source` and whether `spirv-val --target-env vulkan1.2` accepts it, or `None` when slangc,
/// spirv-dis or spirv-val is not on PATH (UNMEASURED).
fn spirv_dis(source: &str, entry: &str) -> Option<(String, bool)> {
    if !(tool("spirv-dis", "--version", "FISHSTRINGER_REQUIRE_SPIRV_TOOLS")
        && tool("spirv-val", "--version", "FISHSTRINGER_REQUIRE_SPIRV_TOOLS")
        && tool("slangc", "-v", "FISHSTRINGER_REQUIRE_SLANGC"))
    {
        return None;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let spv = dir.path().join("k.spv");
    slangc(source, entry, "spirv", &spv);
    let o = Command::new("spirv-dis")
        .arg(&spv)
        .output()
        .expect("run spirv-dis");
    assert!(o.status.success(), "spirv-dis failed");
    let v = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&spv)
        .output()
        .expect("run spirv-val");
    Some((
        String::from_utf8_lossy(&o.stdout).into_owned(),
        v.status.success(),
    ))
}

/// The DXIL holds an f32 conversion or an f32 call.
fn has_f32_path(asm: &str) -> bool {
    asm.contains("fptrunc")
        || asm.contains("fpext")
        || asm.contains(".f32(")
        || asm.contains(".f16(")
}

const UNARY_SPELLED: [UnaryOp; 7] = [
    UnaryOp::Neg,
    UnaryOp::Abs,
    UnaryOp::Sqr,
    UnaryOp::Recip,
    UnaryOp::Relu,
    UnaryOp::Sign,
    UnaryOp::Step,
];
const UNARY_DECLINED: [UnaryOp; 28] = [
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Exp,
    UnaryOp::Log,
    UnaryOp::Tanh,
    UnaryOp::Sigmoid,
    UnaryOp::Silu,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Floor,
    UnaryOp::Ceil,
    UnaryOp::Round,
    UnaryOp::Trunc,
    UnaryOp::Exp2,
    UnaryOp::Log2,
    UnaryOp::Expm1,
    UnaryOp::Log10,
    UnaryOp::Log1p,
    UnaryOp::Sinh,
    UnaryOp::Cosh,
    UnaryOp::Tan,
    UnaryOp::Asin,
    UnaryOp::Acos,
    UnaryOp::Atan,
    UnaryOp::Asinh,
    UnaryOp::Acosh,
    UnaryOp::Atanh,
    UnaryOp::Cbrt,
];
/// Declined by both entry points, with their own text, before and after.
const UNARY_ALWAYS_DECLINED: [UnaryOp; 4] =
    [UnaryOp::Erf, UnaryOp::Erfc, UnaryOp::Gelu, UnaryOp::Lgamma];
const BINARY_SPELLED: [BinaryOp; 10] = [
    BinaryOp::Max,
    BinaryOp::Min,
    BinaryOp::FmaxIeee,
    BinaryOp::FminIeee,
    BinaryOp::CmpEq,
    BinaryOp::CmpNe,
    BinaryOp::CmpLt,
    BinaryOp::CmpLe,
    BinaryOp::CmpGt,
    BinaryOp::CmpGe,
];
const BINARY_DECLINED: [BinaryOp; 4] = [
    BinaryOp::Pow,
    BinaryOp::Rem,
    BinaryOp::RemTrunc,
    BinaryOp::Atan2,
];
const BINARY_ALWAYS_DECLINED: [BinaryOp; 2] = [BinaryOp::Copysign, BinaryOp::Nextafter];

fn unary_def(op: UnaryOp, dt: ElementKind) -> OpDef {
    OpDef::elementwise("u", 1, &[dt], input(0).unary(op))
}
fn binary_def(op: BinaryOp, dt: ElementKind) -> OpDef {
    OpDef::elementwise("b", 2, &[dt], input(0).binary(op, input(1)))
}
fn unary_with(b: &dyn Backend, op: UnaryOp, dt: ElementKind) -> Result<(String, String), String> {
    gen_with(b, &unary_def(op, dt), OpCategory::UnaryElementwise, 1, dt)
}
fn binary_with(b: &dyn Backend, op: BinaryOp, dt: ElementKind) -> Result<(String, String), String> {
    gen_with(b, &binary_def(op, dt), OpCategory::BinaryElementwise, 2, dt)
}

/// (a) The HLSL entry declines each listed f64 op by name.
#[test]
fn lower_hlsl_declines_the_listed_f64_ops_by_name() {
    let dt = ElementKind::F64;
    for op in UNARY_DECLINED {
        match unary_with(&SlangForHlsl, op, dt) {
            Ok((src, _)) => panic!("{op:?} at f64 was spelled by lower_hlsl:\n{src}"),
            Err(e) => {
                assert!(
                    e.contains(&format!("{op:?}")),
                    "{op:?}: the decline must name it: {e}"
                );
                assert!(e.contains("f64 intrinsic spelling"), "{op:?}: {e}");
            }
        }
    }
    for op in BINARY_DECLINED {
        match binary_with(&SlangForHlsl, op, dt) {
            Ok((src, _)) => panic!("{op:?} at f64 was spelled by lower_hlsl:\n{src}"),
            Err(e) => {
                assert!(
                    e.contains(&format!("{op:?}")),
                    "{op:?}: the decline must name it: {e}"
                );
                assert!(e.contains("f64 intrinsic spelling"), "{op:?}: {e}");
            }
        }
    }
}

/// (b) The default entry (SPIR-V-bound text) still spells every one of them, and the text is the same as before.
#[test]
fn lower_still_spells_the_listed_f64_ops() {
    let dt = ElementKind::F64;
    for op in UNARY_DECLINED {
        unary_with(&Slang, op, dt)
            .unwrap_or_else(|e| panic!("{op:?} must still spell through lower at f64: {e}"));
    }
    for op in BINARY_DECLINED {
        binary_with(&Slang, op, dt)
            .unwrap_or_else(|e| panic!("{op:?} must still spell through lower at f64: {e}"));
    }
    let (src, _) = unary_with(&Slang, UnaryOp::Sqrt, dt).unwrap();
    assert!(src.contains("output[i] = sqrt(input0[i]);"), "{src}");
    let (src, _) = unary_with(&Slang, UnaryOp::Floor, dt).unwrap();
    assert!(src.contains("output[i] = floor(input0[i]);"), "{src}");
}

/// Both entries agree everywhere the HLSL entry does not decline: byte-identical text.
#[test]
fn the_two_entries_write_the_same_text_for_everything_else() {
    for dt in [ElementKind::F32, ElementKind::F64] {
        for op in UNARY_SPELLED {
            assert_eq!(
                unary_with(&Slang, op, dt),
                unary_with(&SlangForHlsl, op, dt),
                "{op:?} {dt:?}"
            );
        }
        for op in BINARY_SPELLED {
            assert_eq!(
                binary_with(&Slang, op, dt),
                binary_with(&SlangForHlsl, op, dt),
                "{op:?} {dt:?}"
            );
        }
    }
    // f32 is untouched for the ops the HLSL entry declines at f64.
    for op in UNARY_DECLINED {
        assert_eq!(
            unary_with(&Slang, op, ElementKind::F32),
            unary_with(&SlangForHlsl, op, ElementKind::F32),
            "{op:?}"
        );
    }
    for op in BINARY_DECLINED {
        assert_eq!(
            binary_with(&Slang, op, ElementKind::F32),
            binary_with(&SlangForHlsl, op, ElementKind::F32),
            "{op:?}"
        );
    }
}

#[test]
fn ops_declined_by_both_entries_stay_declined_by_both() {
    let dt = ElementKind::F64;
    for op in UNARY_ALWAYS_DECLINED {
        assert!(unary_with(&Slang, op, dt).is_err(), "{op:?} lower");
        assert!(
            unary_with(&SlangForHlsl, op, dt).is_err(),
            "{op:?} lower_hlsl"
        );
    }
    for op in BINARY_ALWAYS_DECLINED {
        assert!(binary_with(&Slang, op, dt).is_err(), "{op:?} lower");
        assert!(
            binary_with(&SlangForHlsl, op, dt).is_err(),
            "{op:?} lower_hlsl"
        );
    }
}

/// The spelled ops carry no f32 conversion or call in the DXIL.
#[test]
fn spelled_f64_ops_have_no_f32_path_in_the_dxil() {
    let dt = ElementKind::F64;
    let mut measured = 0;
    for op in UNARY_SPELLED {
        let (src, name) =
            unary_with(&SlangForHlsl, op, dt).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        if let Some(asm) = dxil(&src, &name) {
            assert!(!has_f32_path(&asm), "{op:?}:\n{asm}");
            measured += 1;
        }
    }
    for op in BINARY_SPELLED {
        let (src, name) =
            binary_with(&SlangForHlsl, op, dt).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        if let Some(asm) = dxil(&src, &name) {
            assert!(!has_f32_path(&asm), "{op:?}:\n{asm}");
            measured += 1;
        }
    }
    eprintln!(
        "dxc measured {measured} of 17 spelled f64 ops (0 = dxc/slangc not on PATH: UNMEASURED)"
    );
}

/// The measurement that the declined list rests on: the DXIL of what `lower` writes for each listed op has an f32
/// conversion or call. A control kernel (an f64 add) has none, so the detector discriminates.
#[test]
fn the_declined_list_is_the_measured_list() {
    let dt = ElementKind::F64;
    let kernel = |e: &str| {
        format!(
            "StructuredBuffer<double> input0;\nRWStructuredBuffer<double> output;\n[shader(\"compute\")][numthreads(8,1,1)]\n\
             void k(uint3 t : SV_DispatchThreadID) {{ uint i = t.x; output[i] = {e}; }}\n"
        )
    };
    let Some(add) = dxil(&kernel("input0[i] + input0[i]"), "k") else {
        return;
    };
    assert!(
        !has_f32_path(&add),
        "control: an f64 add must show no f32 path:\n{add}"
    );
    let mut hits = 0;
    for op in UNARY_DECLINED {
        let (src, name) = unary_with(&Slang, op, dt).unwrap();
        let asm = dxil(&src, &name).expect("dxc ran above");
        assert!(
            has_f32_path(&asm),
            "{op:?} is on the declined list but its DXIL has no f32 path:\n{asm}"
        );
        hits += 1;
    }
    for op in BINARY_DECLINED {
        let (src, name) = binary_with(&Slang, op, dt).unwrap();
        let asm = dxil(&src, &name).expect("dxc ran above");
        assert!(
            has_f32_path(&asm),
            "{op:?} is on the declined list but its DXIL has no f32 path:\n{asm}"
        );
        hits += 1;
    }
    assert_eq!(hits, 32);
}

/// `lower_spirv` at f64: the 32 ops split into 8 spelled and 24 declined (22 unary, 2 binary). Each op is named once.
const SPIRV_SPELLED_UNARY: [UnaryOp; 6] = [
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Floor,
    UnaryOp::Ceil,
    UnaryOp::Trunc,
    UnaryOp::Round,
];
const SPIRV_SPELLED_BINARY: [BinaryOp; 2] = [BinaryOp::Rem, BinaryOp::RemTrunc];
const SPIRV_DECLINED_UNARY: [UnaryOp; 22] = [
    UnaryOp::Exp,
    UnaryOp::Log,
    UnaryOp::Tanh,
    UnaryOp::Sigmoid,
    UnaryOp::Silu,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Exp2,
    UnaryOp::Log2,
    UnaryOp::Expm1,
    UnaryOp::Log10,
    UnaryOp::Log1p,
    UnaryOp::Sinh,
    UnaryOp::Cosh,
    UnaryOp::Tan,
    UnaryOp::Asin,
    UnaryOp::Acos,
    UnaryOp::Atan,
    UnaryOp::Asinh,
    UnaryOp::Acosh,
    UnaryOp::Atanh,
    UnaryOp::Cbrt,
];
const SPIRV_DECLINED_BINARY: [BinaryOp; 2] = [BinaryOp::Pow, BinaryOp::Atan2];

/// The counts are reconciled here: 6 + 22 = the 28 unary ops of `UNARY_DECLINED`, 2 + 2 = the 4 binary ops of
/// `BINARY_DECLINED`; every op appears once, and the spelled and declined sets are disjoint.
#[test]
fn the_spirv_split_covers_the_32_ops_exactly_once() {
    let mut unary: Vec<String> = SPIRV_SPELLED_UNARY
        .iter()
        .chain(&SPIRV_DECLINED_UNARY)
        .map(|o| format!("{o:?}"))
        .collect();
    let mut want: Vec<String> = UNARY_DECLINED.iter().map(|o| format!("{o:?}")).collect();
    unary.sort();
    want.sort();
    assert_eq!(unary, want);
    let mut binary: Vec<String> = SPIRV_SPELLED_BINARY
        .iter()
        .chain(&SPIRV_DECLINED_BINARY)
        .map(|o| format!("{o:?}"))
        .collect();
    let mut want: Vec<String> = BINARY_DECLINED.iter().map(|o| format!("{o:?}")).collect();
    binary.sort();
    want.sort();
    assert_eq!(binary, want);
    assert_eq!(SPIRV_SPELLED_UNARY.len() + SPIRV_SPELLED_BINARY.len(), 8);
    assert_eq!(SPIRV_DECLINED_UNARY.len() + SPIRV_DECLINED_BINARY.len(), 24);
}

/// `lower_spirv` at f64 spells exactly the 8 and declines exactly the 24 by name; the spelled text is `lower`'s, byte for byte.
#[test]
fn lower_spirv_spells_the_8_and_declines_the_24_by_name() {
    let dt = ElementKind::F64;
    let (mut spelled, mut declined) = (0, 0);
    for op in SPIRV_SPELLED_UNARY {
        assert_eq!(
            unary_with(&SlangForSpirv, op, dt),
            unary_with(&Slang, op, dt),
            "{op:?}"
        );
        assert!(unary_with(&Slang, op, dt).is_ok(), "{op:?}");
        spelled += 1;
    }
    for op in SPIRV_SPELLED_BINARY {
        assert_eq!(
            binary_with(&SlangForSpirv, op, dt),
            binary_with(&Slang, op, dt),
            "{op:?}"
        );
        assert!(binary_with(&Slang, op, dt).is_ok(), "{op:?}");
        spelled += 1;
    }
    for op in SPIRV_DECLINED_UNARY {
        let e = unary_with(&SlangForSpirv, op, dt).expect_err(&format!("{op:?} must decline"));
        assert!(
            e.contains(&format!("{op:?}")) && e.contains("f64 intrinsic spelling"),
            "{op:?}: {e}"
        );
        declined += 1;
    }
    for op in SPIRV_DECLINED_BINARY {
        let e = binary_with(&SlangForSpirv, op, dt).expect_err(&format!("{op:?} must decline"));
        assert!(
            e.contains(&format!("{op:?}")) && e.contains("f64 intrinsic spelling"),
            "{op:?}: {e}"
        );
        declined += 1;
    }
    assert_eq!((spelled, declined), (8, 24));
    // f32 and the ops outside the 32 are untouched.
    for op in UNARY_DECLINED.iter().chain(&UNARY_SPELLED) {
        assert_eq!(
            unary_with(&SlangForSpirv, *op, ElementKind::F32),
            unary_with(&Slang, *op, ElementKind::F32),
            "{op:?} f32"
        );
    }
    for op in UNARY_SPELLED {
        assert_eq!(
            unary_with(&SlangForSpirv, op, dt),
            unary_with(&Slang, op, dt),
            "{op:?}"
        );
    }
    for op in BINARY_SPELLED {
        assert_eq!(
            binary_with(&SlangForSpirv, op, dt),
            binary_with(&Slang, op, dt),
            "{op:?}"
        );
    }
}

/// The measurement the SPIR-V split rests on, per op over the 32: `slangc -target spirv` on `lower`'s text, then
/// `spirv-val --target-env vulkan1.2`, then a search for `OpFConvert`. An op is "kept in f64" when the module is valid
/// and has none. The set of ops kept in f64 equals the 8 spelled ones (so the split cannot drift from the measurement).
/// Controls: an f64 add is valid with none; a double-float-double kernel shows `OpFConvert`; a kernel calling `exp` on a
/// double shows an invalid module.
#[test]
fn the_spirv_split_is_the_measured_split() {
    let dt = ElementKind::F64;
    let kernel = |e: &str| {
        format!(
            "StructuredBuffer<double> input0;\nRWStructuredBuffer<double> output;\n[shader(\"compute\")][numthreads(8,1,1)]\n\
             void k(uint3 t : SV_DispatchThreadID) {{ uint i = t.x; output[i] = {e}; }}\n"
        )
    };
    let Some((cast, _)) = spirv_dis(&kernel("(double)((float)input0[i])"), "k") else {
        return;
    };
    assert!(
        cast.contains("OpFConvert"),
        "control: a double->float->double kernel must show OpFConvert:\n{cast}"
    );
    let (add, valid) = spirv_dis(&kernel("input0[i] + input0[i]"), "k").expect("tools ran above");
    assert!(
        valid && !add.contains("OpFConvert"),
        "control: an f64 add is valid with no OpFConvert:\n{add}"
    );
    let (_, valid) = spirv_dis(&kernel("exp(input0[i])"), "k").expect("tools ran above");
    assert!(
        !valid,
        "control: a double exp must be rejected by spirv-val"
    );

    let mut all: Vec<(String, (String, String))> = vec![];
    for op in UNARY_DECLINED {
        all.push((format!("{op:?}"), unary_with(&Slang, op, dt).unwrap()));
    }
    for op in BINARY_DECLINED {
        all.push((format!("{op:?}"), binary_with(&Slang, op, dt).unwrap()));
    }
    assert_eq!(all.len(), 32);
    let mut kept: Vec<String> = vec![];
    for (op, (src, name)) in &all {
        let (dis, valid) = spirv_dis(src, name).expect("tools ran above");
        if valid && !dis.contains("OpFConvert") {
            assert!(
                dis.contains("OpCapability Float64"),
                "{op}: not an f64 module:\n{dis}"
            );
            kept.push(op.clone());
        }
    }
    let mut want: Vec<String> = SPIRV_SPELLED_UNARY
        .iter()
        .map(|o| format!("{o:?}"))
        .chain(SPIRV_SPELLED_BINARY.iter().map(|o| format!("{o:?}")))
        .collect();
    kept.sort();
    want.sort();
    assert_eq!(
        kept, want,
        "ops kept in f64 by the measurement vs the 8 spelled by lower_spirv"
    );
}

/// f64 constants are spelled as `double` literals (the `L` suffix); the DXIL holds the exact value. f32 is unchanged.
#[test]
fn f64_constants_are_double_literals() {
    let dt = ElementKind::F64;
    for v in [0.1f64, 1.0 / 3.0, -2.5e-7, 3.0e200, 4.0] {
        let def = OpDef::elementwise("c", 1, &[dt], input(0) * unpopped::ir::konst(v));
        for backend in [&Slang as &dyn Backend, &SlangForHlsl] {
            let (src, name) =
                gen_with(backend, &def, OpCategory::UnaryElementwise, 1, dt).expect("spells");
            let lit = format!("{v:?}L");
            assert!(
                src.contains(&lit),
                "f64 constant must carry the L suffix `{lit}`:\n{src}"
            );
            if let Some(asm) = dxil(&src, &name) {
                let as_f32 = v as f32 as f64;
                let widened = format!("0x{:016X}", as_f32.to_bits());
                if as_f32 != v {
                    assert!(
                        !asm.contains(&widened),
                        "{v:?}: the DXIL holds the f32 value {widened}:\n{asm}"
                    );
                }
                let exact = format!("0x{:016X}", v.to_bits());
                assert!(
                    asm.contains(&exact) || asm_has_decimal(&asm, v),
                    "{v:?}: the DXIL must hold {exact}:\n{asm}"
                );
            }
        }
    }
    let def = OpDef::elementwise(
        "c",
        1,
        &[ElementKind::F32],
        input(0) * unpopped::ir::konst(0.5),
    );
    let (src, _) = gen_with(
        &Slang,
        &def,
        OpCategory::UnaryElementwise,
        1,
        ElementKind::F32,
    )
    .unwrap();
    assert!(src.contains("* 0.5)") && !src.contains("0.5L"), "{src}");
}

/// LLVM prints `1.000000e-01` (six digits) only when that decimal IS the double.
fn asm_has_decimal(asm: &str, v: f64) -> bool {
    let six = format!("{v:.6e}");
    let parsed: f64 = six.parse().unwrap();
    parsed == v && {
        let (m, e) = six.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        let llvm = format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
        asm.contains(&llvm)
    }
}
