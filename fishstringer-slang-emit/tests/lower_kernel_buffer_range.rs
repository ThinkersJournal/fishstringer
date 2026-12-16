// SPDX-License-Identifier: MIT OR Apache-2.0
//! A buffer with a record range (unpopped 0.143.1) is `MaskedLoad`/`MaskedStore` with the mask `index < records`; no
//! new IR form. This pins the Slang spelling: the access sits under the mask test, so an out-of-range index is never
//! read or written. The same kernel agrees with the oracle on an RTX 4070 Laptop (driver 621.47) and a Radeon 610M
//! (driver 0x800161) in the unpopped-harness launch test `buffer_range_i32`.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{I32, U32};

fn kernel() -> KernelFn {
    let tid = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let ci = |v: i128| ScalarExpr::ConstInt(v, I32);
    let in_range = ScalarExpr::Binary(
        BinaryOp::CmpLt,
        Box::new(tid()),
        Box::new(ScalarExpr::Local(0)),
    );
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![tid()],
    };
    KernelFn::new(
        "buffer_range",
        I32,
        vec![
            Param::buffer("a", I32, BufferRole::Read, Some(1)),
            Param::buffer("o", I32, BufferRole::Write, Some(1)),
            Param::scalar("n", U32, 0),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(I32)],
        Block(vec![
            Stmt::MaskedLoad {
                local: 1,
                place: at(0),
                mask: in_range.clone(),
                fill: ci(-7),
            },
            Stmt::MaskedStore {
                place: at(1),
                value: ScalarExpr::Add(Box::new(ScalarExpr::Local(1)), Box::new(ci(1))),
                mask: in_range,
            },
        ]),
    )
    .with_launch(LaunchShape::new([8, 1, 1], [1, 1, 1]))
}

#[test]
fn record_range_access_is_under_the_mask_and_compiles() {
    let g = Slang.lower_kernel(&kernel()).expect("lowers");
    assert!(g.source.contains("(tid_.x < l0)"), "{}", g.source);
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
