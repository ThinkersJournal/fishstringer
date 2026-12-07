// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integer `Binary(Min|Max)` lowers to HLSL `min`/`max`; a float one declines by name (mixed types are refused upstream by the kernel checker).
//! NOT shown: any device run (this checks the spelling and the declines).

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn store_of(ek: ElementKind, value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "minmax",
        ek,
        vec![Param::buffer("out", ek, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(ek)],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

#[test]
fn u32_min_and_max_lower() {
    let three = ScalarExpr::ConstInt(3, ElementKind::U32);
    let g = Slang
        .lower_kernel(&store_of(
            ElementKind::U32,
            bin(BinaryOp::Min, tid(), three.clone()),
        ))
        .expect("min lowers");
    assert!(g.source.contains("min("), "{}", g.source);
    let g = Slang
        .lower_kernel(&store_of(
            ElementKind::U32,
            bin(BinaryOp::Max, tid(), three),
        ))
        .expect("max lowers");
    assert!(g.source.contains("max("), "{}", g.source);
}

fn decline(k: &KernelFn) -> String {
    match Slang.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn float_min_decline_by_name() {
    let d = decline(&store_of(
        ElementKind::F32,
        bin(
            BinaryOp::Min,
            ScalarExpr::Const(2.0),
            ScalarExpr::Const(1.0),
        ),
    ));
    assert!(d.contains("Min"), "{d}");
}

#[test]
fn select_declines_by_name() {
    let c = bin(
        BinaryOp::CmpLt,
        ScalarExpr::Const(1.0),
        ScalarExpr::Const(2.0),
    );
    let sel = ScalarExpr::Select(
        Box::new(c),
        Box::new(ScalarExpr::Const(1.0)),
        Box::new(ScalarExpr::Const(0.0)),
    );
    let d = decline(&store_of(ElementKind::F32, sel));
    assert!(d.contains("Select"), "{d}");
}
