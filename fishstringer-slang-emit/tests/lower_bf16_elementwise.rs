// SPDX-License-Identifier: MIT OR Apache-2.0
//! The elementwise path lowers `bf16`: `uint16_t` storage, `float` arithmetic, every result rounded back to bf16 (ties to
//! even), as the oracle does. Gated on the `i16` and `st16` arithmetic capabilities. `Div` and `Fma` decline by name.
//! Text and a `slangc` compile only (skipped when `slangc` is not on PATH; `FISHSTRINGER_REQUIRE_SLANGC` makes it fatal).
//! NOT shown: a device run.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::ir::{OpDef, UnaryOp, input, konst};
use unpopped::{GeneratedKernel, try_generate};
use unpopped_vocab::{
    ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, TargetId, structure_key,
};

const VK16: &str = "vulkan:sg32.arith-i16-st16";

fn key(dt: ElementKind, target: &str) -> StructureKey {
    let a = OperandDesc::new(1, &[7], &[1], dt, 4);
    let mut k = structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
    k.target = TargetId::parse(target).expect("valid target token");
    k
}

fn bf16(body: unpopped::ir::Expr) -> OpDef {
    OpDef::elementwise("op", 2, &[ElementKind::Bf16], body)
}

/// `slangc` accepts the kernel.
fn compiles(g: &GeneratedKernel) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("k.slang");
    std::fs::write(&src, &g.source).unwrap();
    let out = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", &g.name, "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(dir.path().join("k.spv"))
        .args(["-denorm-mode-fp32", "preserve"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "slangc:\n{}\n{}",
        String::from_utf8_lossy(&out.stderr),
        g.source
    );
}

#[test]
fn add_widens_reads_rounds_the_result_and_narrows_the_store() {
    let g = try_generate(
        &bf16(input(0) + input(1)),
        &key(ElementKind::Bf16, VK16),
        &Slang,
    )
    .expect("lowers");
    for needle in [
        "StructuredBuffer<uint16_t> input0",
        "RWStructuredBuffer<uint16_t> output",
        "bf16_to_f32_(input0[i])",
        "bf16r_(",
        "f32_to_bf16_(",
    ] {
        assert!(
            g.source.contains(needle),
            "missing {needle:?}:\n{}",
            g.source
        );
    }
}

#[test]
fn a_constant_is_rounded_to_bf16() {
    // 0.1 is not a bf16 value; the literal in the source is the rounded one (0.10009765625).
    let g = try_generate(
        &bf16(input(0) * konst(0.1)),
        &key(ElementKind::Bf16, VK16),
        &Slang,
    )
    .expect("lowers");
    assert!(g.source.contains("0.10009765625"), "{}", g.source);
    assert!(
        !g.source.contains("0.1)") && !g.source.contains("0.1f"),
        "{}",
        g.source
    );
}

#[test]
fn divide_declines_by_name() {
    let r = try_generate(
        &bf16(input(0) / input(1)),
        &key(ElementKind::Bf16, VK16),
        &Slang,
    );
    let e = format!("{:?}", r.expect_err("declined"));
    assert!(e.contains("bf16 divide is not lowered yet"), "{e}");
}

#[test]
fn a_target_without_the_capabilities_refuses() {
    for t in [
        "cuda:sm89",
        "vulkan:sg32.arith-f16-i8",
        "vulkan:sg32.arith-i16",
    ] {
        let r = try_generate(
            &bf16(input(0) + input(1)),
            &key(ElementKind::Bf16, t),
            &Slang,
        );
        assert!(r.is_err(), "{t} must refuse bf16");
    }
}

#[test]
fn the_f32_control_is_unchanged() {
    let op = OpDef::elementwise("op", 2, &[ElementKind::F32], input(0) + input(1));
    let g = try_generate(&op, &key(ElementKind::F32, VK16), &Slang).expect("lowers");
    assert!(!g.source.contains("bf16"), "{}", g.source);
}

#[test]
fn the_source_compiles_with_slangc() {
    if Command::new("slangc").arg("-v").output().is_err() {
        assert!(
            std::env::var_os("FISHSTRINGER_REQUIRE_SLANGC").is_none(),
            "slangc missing"
        );
        eprintln!("skipping: `slangc` not on PATH");
        return;
    }
    // One computed body and one per kind of raw move (mask, compare-and-pick, select).
    for body in [
        input(0) * input(1) + konst(1.0),
        input(0).unary(UnaryOp::Abs).unary(UnaryOp::Neg),
        input(0).max(input(1)).min(input(0).unary(UnaryOp::Neg)),
        input(0).select(input(1), input(0).unary(UnaryOp::Neg)),
    ] {
        let g = try_generate(&bf16(body), &key(ElementKind::Bf16, VK16), &Slang).expect("lowers");
        compiles(&g);
    }
}

#[test]
fn a_bit_move_body_moves_the_raw_word() {
    // neg, abs and max never convert the stored word, so a NaN's bits survive.
    for (body, needle) in [
        (input(0).unary(UnaryOp::Neg), "^ 0x8000u"),
        (input(0).unary(UnaryOp::Abs), "& 0x7fffu"),
        (input(0).max(input(1)), "isnan("),
    ] {
        let g = try_generate(&bf16(body), &key(ElementKind::Bf16, VK16), &Slang).expect("lowers");
        assert!(
            g.source.contains(needle),
            "missing {needle:?}:\n{}",
            g.source
        );
        assert!(!g.source.contains("f32_to_bf16_(("), "{}", g.source);
        assert!(!g.source.contains("bf16r_(("), "{}", g.source);
    }
}
