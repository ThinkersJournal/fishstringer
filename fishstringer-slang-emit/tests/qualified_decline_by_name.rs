// SPDX-License-Identifier: MIT OR Apache-2.0
//! unpopped 0.68.0 added `QualOp::Cos`. No `Qualified` operation is lowered, so the kernel path declines it by name and
//! never lowers the bare op.

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{Numerics, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

#[test]
fn qualified_approx_cos_declines_by_name() {
    let dt = ElementKind::F32;
    let buf = |b| Place::Logical {
        buffer: b,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    let value = ScalarExpr::Qualified(
        Box::new(ScalarExpr::Unary(
            UnaryOp::Cos,
            Box::new(ScalarExpr::Local(0)),
        )),
        Numerics {
            approx: true,
            ..Numerics::default()
        },
    );
    let kernel = KernelFn::new(
        "qcos",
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
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]));
    match Slang.lower_kernel(&kernel) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("the qualified op Cos"), "{detail}");
        }
        other => panic!(
            "expected a typed decline, got {:?}",
            other.map(|g| g.source)
        ),
    }
}
