// SPDX-License-Identifier: MIT OR Apache-2.0
//! unpopped 0.128 forms that are not `Stmt` variants (those are in `published_fixtures_decline_by_name.rs`): the
//! `IntOp3` expression, the `AddFtz` atomic and `KernelFn::fast_math`. Each declines by name. `restrict_params` and
//! `no_inline` only permit or hint, so a kernel carrying them lowers to the same text.

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{IntOp3, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

/// `out[tid] = value(local0)` with `local0 = a[tid]`, over `U32`.
fn kernel(value: ScalarExpr) -> KernelFn {
    let dt = ElementKind::U32;
    let buf = |b| Place::Logical {
        buffer: b,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    KernelFn::new(
        "k",
        dt,
        vec![
            Param::buffer("a", dt, BufferRole::Read, Some(1)),
            Param::buffer("out", dt, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(dt)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: buf(0),
            },
            Stmt::Store {
                place: buf(1),
                value,
            },
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

fn decline(k: &KernelFn) -> String {
    match Slang.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn int_op3_declines_by_name() {
    let x = || Box::new(ScalarExpr::Local(0));
    let d = decline(&kernel(ScalarExpr::IntOp3(IntOp3::Bfi, x(), x(), x())));
    assert!(d.contains("IntOp3"), "{d}");
}

#[test]
fn fast_math_declines_by_name() {
    let d = decline(&kernel(ScalarExpr::Local(0)).with_fast_math());
    assert!(d.contains("fast-math"), "{d}");
}

#[test]
fn restrict_and_no_inline_do_not_change_the_text() {
    let plain = kernel(ScalarExpr::Local(0));
    let hinted = plain.clone().with_restrict(0).with_no_inline();
    let text = |k: &KernelFn| Slang.lower_kernel(k).expect("lowers").source;
    assert_eq!(text(&plain), text(&hinted));
}
