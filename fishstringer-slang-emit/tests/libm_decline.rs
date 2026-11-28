// SPDX-License-Identifier: MIT OR Apache-2.0
//! unpopped 0.66.0: the 22 CUDA libm members (15 `UnaryOp`, 7 `BinaryOp`) have no Slang spelling here, so Slang
//! declines each BY NAME as a typed `Err`, never a panic (KISS-EMIT-6.8-0004). One table over all 22, at f32 and f64.
//! Also pins that `Stmt::ScheduleHint` is omitted: a kernel with one emits byte-equal text to the same kernel without.
//! NOT shown: any device behaviour; the declines say "not lowered yet", not "cannot be".

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, OpDef, ScalarExpr, UnaryOp, input};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, ScheduleHint, Stmt};
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const UNARY: [UnaryOp; 15] = [
    UnaryOp::Erfinv,
    UnaryOp::Erfcinv,
    UnaryOp::Erfcx,
    UnaryOp::Normcdf,
    UnaryOp::Normcdfinv,
    UnaryOp::Tgamma,
    UnaryOp::Sinpi,
    UnaryOp::Cospi,
    UnaryOp::J0,
    UnaryOp::J1,
    UnaryOp::Y0,
    UnaryOp::Y1,
    UnaryOp::CylBesselI0,
    UnaryOp::CylBesselI1,
    UnaryOp::RoundAway,
];
const BINARY: [BinaryOp; 7] = [
    BinaryOp::Hypot,
    BinaryOp::Rhypot,
    BinaryOp::Ldexp,
    BinaryOp::RemIeee,
    BinaryOp::Fdim,
    BinaryOp::Jn,
    BinaryOp::Yn,
];

/// Run `try_generate` without letting an unwind escape; return the error text (Debug of the whole error).
fn declined(def: &OpDef, cat: OpCategory, arity: usize, dt: ElementKind) -> String {
    let a = OperandDesc::new(1, &[7], &[1], dt, 4);
    let key = structure_key(cat, &vec![a; arity + 1], ArchSku::Sm89);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_generate(def, &key, &Slang)
    }));
    match outcome.expect("a libm member must be declined as a typed Err, never an unwind") {
        Err(e) => format!("{e:?}"),
        Ok(k) => panic!("Slang emitted for a declined libm member:\n{}", k.source),
    }
}

#[test]
fn all_22_libm_members_decline_by_name_at_f32_and_f64() {
    let mut n = 0;
    for dt in [ElementKind::F32, ElementKind::F64] {
        for op in UNARY {
            let def = OpDef::elementwise("lm", 1, &[dt], input(0).unary(op));
            let text = declined(&def, OpCategory::UnaryElementwise, 1, dt);
            assert!(
                text.contains("CUDA libm member"),
                "{op:?} at {dt:?}: must reach the Slang decline arm; got {text}"
            );
            assert!(
                text.contains(&format!("{op:?}")),
                "{op:?} at {dt:?}: decline must name it; got {text}"
            );
            n += 1;
        }
        for op in BINARY {
            let def = OpDef::elementwise("lm", 2, &[dt], input(0).binary(op, input(1)));
            let text = declined(&def, OpCategory::BinaryElementwise, 2, dt);
            assert!(
                text.contains("CUDA libm member"),
                "{op:?} at {dt:?}: must reach the Slang decline arm; got {text}"
            );
            assert!(
                text.contains(&format!("{op:?}")),
                "{op:?} at {dt:?}: decline must name it; got {text}"
            );
            n += 1;
        }
    }
    assert_eq!(n, 44, "22 members x 2 dtypes");
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn copy(extra: Vec<Stmt>) -> KernelFn {
    let buf = |b| Place::Logical {
        buffer: b,
        coords: vec![tid()],
    };
    let mut body = vec![Stmt::Load {
        local: 0,
        place: buf(0),
    }];
    body.extend(extra);
    body.push(Stmt::Store {
        place: buf(1),
        value: ScalarExpr::Local(0),
    });
    KernelFn::new(
        "copy",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

#[test]
fn schedule_hint_is_omitted_byte_equal() {
    let without = Slang.lower_kernel(&copy(vec![])).expect("lowers");
    let hints = vec![
        Stmt::ScheduleHint {
            hint: ScheduleHint::Barrier { mask: 0 },
        },
        Stmt::ScheduleHint {
            hint: ScheduleHint::GroupBarrier {
                mask: 1,
                size: 4,
                id: 0,
            },
        },
    ];
    let with = Slang
        .lower_kernel(&copy(hints))
        .expect("a ScheduleHint lowers");
    assert_eq!(with.source, without.source);
    // Positive control: a statement that is not a hint does change the text.
    let other = Slang
        .lower_kernel(&copy(vec![Stmt::Assign {
            local: 0,
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Local(0)),
                Box::new(ScalarExpr::Local(0)),
            ),
        }]))
        .expect("lowers");
    assert_ne!(other.source, without.source);
}
