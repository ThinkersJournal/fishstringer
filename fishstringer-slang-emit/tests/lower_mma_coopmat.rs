// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row E15: a dense f16-in, f32-accumulate `m16n8k16` atom on a 32-thread block lowers through a 16 x 16 x 16 subgroup
//! cooperative matrix (B zero-padded, the padding half of D never read). `slangc` compiles it and `spirv-val` accepts it;
//! the device run against the CPU oracle is in `unpopped-harness`. Every other atom or launch declines by name.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind::{F16, F32};

fn lane() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32, lane_slot: u32, per_lane: u32, v: u32) -> Place {
    let idx = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(lane()),
            Box::new(ScalarExpr::ConstInt(
                i128::from(per_lane),
                unpopped_vocab::ElementKind::U32,
            )),
        )),
        Box::new(ScalarExpr::ConstInt(
            i128::from(v),
            unpopped_vocab::ElementKind::U32,
        )),
    );
    let _ = lane_slot;
    Place::Logical {
        buffer,
        coords: vec![idx],
    }
}

fn frag(alloc: u32, v: u32) -> Place {
    Place::Alloc {
        alloc,
        index: ScalarExpr::ConstInt(i128::from(v), unpopped_vocab::ElementKind::U32),
    }
}

/// Each lane loads its A (8 f16), B (4 f16) and C (4 f32) fragment values from buffers, runs the atom, and stores its D.
fn kernel(atom: &MmaAtom, threads: u32) -> KernelFn {
    let mut body = Vec::new();
    let mut locals = Vec::new();
    let (na, nb, nc) = (atom.values(0), atom.values(1), atom.values(2));
    // Every `Load` declares its own local.
    let mut load_store = |load: Place, store: Place, ty| {
        let l = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load {
            local: l,
            place: load,
        });
        body.push(Stmt::Store {
            place: store,
            value: ScalarExpr::Local(l),
        });
    };
    for v in 0..na {
        load_store(at(0, 0, na, v), frag(0, v), F16);
    }
    for v in 0..nb {
        load_store(at(1, 0, nb, v), frag(1, v), F16);
    }
    for v in 0..nc {
        load_store(at(2, 0, nc, v), frag(2, v), F32);
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![],
    });
    let mut load_store = |load: Place, store: Place, ty| {
        let l = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load {
            local: l,
            place: load,
        });
        body.push(Stmt::Store {
            place: store,
            value: ScalarExpr::Local(l),
        });
    };
    for v in 0..nc {
        load_store(frag(3, v), at(3, 0, nc, v), F32);
    }
    let private =
        |name: &str, elem, n| AllocDecl::new(name, MemorySpace::Private, elem, Extent::Static(n));
    KernelFn::new(
        "mma_k",
        F32,
        vec![
            Param::buffer("a", F16, BufferRole::Read, Some(1)),
            Param::buffer("b", F16, BufferRole::Read, Some(1)),
            Param::buffer("c", F32, BufferRole::Read, Some(1)),
            Param::buffer("d", F32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(vec![
        private("fa", F16, na),
        private("fb", F16, nb),
        private("fc", F32, nc),
        private("fd", F32, nc),
    ])
}

fn decline(k: &KernelFn) -> String {
    match Slang.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn a_dense_f16_mma_lowers_to_a_16x16x16_cooperative_matrix_and_compiles() {
    let g = Slang
        .lower_kernel(&kernel(&MmaAtom::nvidia_m16n8k16_f16_f32(), 32))
        .expect("lowers");
    let s = &g.source;
    assert!(s.contains("using linalg;"), "{s}");
    assert!(
        s.contains("CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>"),
        "{s}"
    );
    assert!(s.contains("coopMatMulAdd<float, false>("), "{s}");
    // one barrier after the scatter, one after the store, one closing the statement; the dropped half of D is never read
    assert_eq!(
        s.matches("GroupMemoryBarrierWithGroupSync();").count(),
        3,
        "{s}"
    );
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
    std::fs::write(&src, s).expect("write");
    let spv = dir.path().join("k.spv");
    let out = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", &g.name, "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(&spv)
        .output()
        .expect("run slangc");
    assert!(
        out.status.success(),
        "slangc:\n{}\n{s}",
        String::from_utf8_lossy(&out.stderr)
    );
    if let Ok(v) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv)
        .output()
    {
        assert!(
            v.status.success(),
            "spirv-val:\n{}",
            String::from_utf8_lossy(&v.stderr)
        );
    }
}

#[test]
fn a_wider_block_declines_by_name() {
    // a 64-thread block holds two subgroups: not lowered
    let d = decline(&kernel(&MmaAtom::nvidia_m16n8k16_f16_f32(), 64));
    assert!(d.contains("Mma: no cooperative-matrix shape"), "{d}");
}
