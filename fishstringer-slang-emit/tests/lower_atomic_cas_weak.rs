// SPDX-License-Identifier: MIT OR Apache-2.0
//! `AtomicCasWeak` (unpopped 0.133) is spelled as a plain `InterlockedCompareExchange`, which never fails spuriously: a
//! weak contract allows that. `stored` is whether the value found was the expected one. No memory order, scope,
//! coherent mark or barrier is spelled. The behaviour is measured on an RTX 4070 Laptop (driver 621.47) and a Radeon 610M
//! (driver 0x800161) by the unpopped-harness launch test `cas_weak_u32`.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{Bool, U32};

fn cell(i: i128) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(i, U32)],
    }
}

fn cu(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn kernel() -> KernelFn {
    KernelFn::new(
        "cas_weak",
        U32,
        vec![Param::buffer("c", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(Bool)],
        Block(vec![
            Stmt::AtomicCasWeak {
                place: cell(0),
                expected: cu(5),
                desired: cu(9),
                old: Some(0),
                stored: 1,
                order: MemoryOrder::Relaxed,
                failure: MemoryOrder::Relaxed,
                scope: Scope::Device,
            },
            Stmt::Store {
                place: cell(1),
                value: ScalarExpr::Local(0),
            },
            Stmt::If {
                cond: ScalarExpr::Local(1),
                then: Block(vec![Stmt::Store {
                    place: cell(2),
                    value: cu(1),
                }]),
                els: Block(vec![Stmt::Store {
                    place: cell(2),
                    value: cu(0),
                }]),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn weak_cas_is_a_plain_interlocked_compare_exchange() {
    let g = Slang.lower_kernel(&kernel()).expect("lowers");
    assert!(
        g.source.contains("InterlockedCompareExchange("),
        "{}",
        g.source
    );
    assert!(g.source.contains("l1 = (cw_o_ == cw_e_)"), "{}", g.source);
    for banned in ["globallycoherent", "volatile", "Atomic<", "Barrier"] {
        assert!(!g.source.contains(banned), "{banned} in\n{}", g.source);
    }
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
