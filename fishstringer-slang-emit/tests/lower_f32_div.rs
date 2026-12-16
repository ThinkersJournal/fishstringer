// SPDX-License-Identifier: MIT OR Apache-2.0
//! `F32` `Div` lowers to a correctly rounded divide built from floating-point operations (a reciprocal seed, fused
//! Newton step and fused residual corrections), not a plain `/` (SPIR-V OpFDiv, which Vulkan lets be 2.5 ULP off). The
//! helper is emitted only into a kernel that divides. Other element types still decline. The rounding itself is measured
//! on devices (an RTX 4070 Laptop, driver 621.47, and a Radeon 610M, driver 0x800161) by the unpopped-harness launch
//! tests `div_f32` and `div_f32_many`, which compare bytes with the oracle's IEEE quotient.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

fn kernel(dt: ElementKind, divide: bool) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    let (a, b) = (
        Box::new(ScalarExpr::Local(0)),
        Box::new(ScalarExpr::Local(1)),
    );
    let value = if divide {
        ScalarExpr::Div(a, b)
    } else {
        ScalarExpr::Add(a, b)
    };
    KernelFn::new(
        "k",
        dt,
        vec![
            Param::buffer("a", dt, BufferRole::Read, Some(1)),
            Param::buffer("b", dt, BufferRole::Read, Some(1)),
            Param::buffer("o", dt, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(dt), LocalDecl::scalar(dt)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Load {
                local: 1,
                place: at(1),
            },
            Stmt::Store {
                place: at(2),
                value,
            },
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

#[test]
fn f32_divide_uses_the_helper_and_compiles() {
    let g = Slang
        .lower_kernel(&kernel(ElementKind::F32, true))
        .expect("an F32 divide lowers");
    assert!(
        g.source.contains("float div_f32_(float a, float b)"),
        "{}",
        g.source
    );
    assert!(
        g.source.contains("= div_f32_(l0, l1)") || g.source.contains("div_f32_(l0, l1)"),
        "{}",
        g.source
    );
    assert!(g.source.contains("fma("), "{}", g.source);
    if Command::new("slangc").arg("-v").output().is_err() {
        assert!(
            std::env::var_os("FISHSTRINGER_REQUIRE_SLANGC").is_none(),
            "FISHSTRINGER_REQUIRE_SLANGC is set but `slangc` could not be run"
        );
        eprintln!("skipping: `slangc` not on PATH");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("k.slang");
    std::fs::write(&src, &g.source).expect("write");
    let out = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", &g.name, "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(dir.path().join("k.spv"))
        .output()
        .expect("run slangc");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stderr),
        g.source
    );
}

#[test]
fn the_helper_is_only_in_a_kernel_that_divides() {
    let g = Slang
        .lower_kernel(&kernel(ElementKind::F32, false))
        .expect("an F32 add lowers");
    assert!(!g.source.contains("div_f32_"), "{}", g.source);
}

#[test]
fn a_non_f32_divide_still_declines() {
    match Slang.lower_kernel(&kernel(ElementKind::I32, true)) {
        Err(LowerError::UnsupportedKernel { .. }) => {}
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}
