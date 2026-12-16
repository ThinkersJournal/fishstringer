// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row B4 (union row 55): `LoadLanes` and `StoreLanes`, a packed value moved with a stride and, optionally, a per-lane mask.
//! Lowered as one scalar access per lane, in lane order, a masked lane an `if` on that lane's mask: no wide load, no shuffle,
//! no per-bit emulation of a packed mask. A masked-off lane leaves memory untouched; a masked load takes that lane of `fill`.
//! The emitted text is pinned and compiled with `slangc`; no device run yet.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Mul(Box::new(tid()), Box::new(u(8)))],
    }
}

/// Locals: 0 the loaded value, 1 the mask, 2 the fill (each four lanes). Reads `a` two apart under a mask, stores to `out` one
/// apart under the same mask.
fn kernel(masked: bool) -> KernelFn {
    let (mask, fill) = if masked {
        (Some(1), Some(2))
    } else {
        (None, None)
    };
    let mut body = vec![
        Stmt::Let {
            local: 1,
            init: ScalarExpr::Pack(vec![u(1), u(0), u(1), u(0)]),
        },
        Stmt::Let {
            local: 2,
            init: ScalarExpr::Pack(vec![ScalarExpr::Const(9.0); 4]),
        },
    ];
    body.push(Stmt::LoadLanes {
        local: 0,
        place: at(0),
        stride: u(2),
        mask,
        fill,
    });
    body.push(Stmt::StoreLanes {
        place: at(1),
        value: 0,
        stride: u(1),
        mask,
    });
    KernelFn::new(
        "lanes",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::packed(ElementKind::F32, 4),
            LocalDecl::packed(ElementKind::U32, 4),
            LocalDecl::packed(ElementKind::F32, 4),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

fn slangc_compiles(source: &str, entry: &str) {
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
    std::fs::write(&src, source).expect("write");
    let out = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", entry, "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(dir.path().join("k.spv"))
        .output()
        .expect("run slangc");
    assert!(
        out.status.success(),
        "slangc:\n{}\n{source}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_masked_strided_load_and_store_are_one_scalar_access_per_lane_under_an_if() {
    let g = Slang.lower_kernel(&kernel(true)).expect("lowers");
    let s = &g.source;
    // Four lane-ordered reads, each guarded by its own mask lane, each taking its own fill lane otherwise.
    for lane in 0..4 {
        assert!(s.contains(&format!("l1[{lane}] != 0")), "lane {lane}:\n{s}");
        assert!(
            s.contains(&format!("else {{ l{} = l2[{lane}]; }}", 3 + lane)),
            "{s}"
        );
    }
    assert_eq!(s.matches("= b0[").count(), 4, "{s}");
    assert_eq!(s.matches("b1[").count(), 4, "{s}");
    // Lane k reads k strides past lane 0: the address grows by the stride once per lane, never by a wide load.
    let reads: Vec<usize> = (0..4)
        .map(|k| s.find(&format!("l{}", 3 + k)).expect("temp"))
        .collect();
    assert!(reads.windows(2).all(|w| w[0] < w[1]), "{s}");
    assert!(!s.contains("float4") && !s.contains("Load4"), "{s}");
    slangc_compiles(s, &g.name);
}

#[test]
fn without_a_mask_every_lane_is_read_and_written() {
    let g = Slang.lower_kernel(&kernel(false)).expect("lowers");
    assert!(!g.source.contains("!= 0"), "{}", g.source);
    assert_eq!(g.source.matches("= b0[").count(), 4, "{}", g.source);
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn a_packed_local_that_is_not_made_by_pack_or_read_by_extract_still_declines() {
    let mut k = kernel(false);
    // Positive control above: the same kernel lowers. A load into the packed local is the thing that must decline.
    k.locals.push(LocalDecl::packed(ElementKind::F32, 4));
    k.body.0.push(Stmt::Load {
        local: 3,
        place: at(0),
    });
    let Err(e) = Slang.lower_kernel(&k) else {
        panic!("a load into a packed local lowered");
    };
    assert!(format!("{e:?}").contains("packed"), "{e:?}");
}
