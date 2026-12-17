// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row E15/E18: no `Mma` lowers yet. A dense atom declines by name (route (b)); a sparse or block-scaled atom is a
//! recorded gap of the target and starts with `GAP_PREFIX`. Each decline names the atom.

use fishstringer_slang_emit::{GAP_PREFIX, Slang};
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::kernel::{Block, KernelFn, Stmt};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind;

fn frag(name: &str, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, MemorySpace::Private, elem, Extent::Static(len))
}

fn kernel(atom: &MmaAtom, extra: Vec<u32>, mut allocs: Vec<AllocDecl>) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let mut base = vec![
        frag("a", ta, atom.values(0)),
        frag("b", tb, atom.values(1)),
        frag("c", tacc, atom.values(2)),
        frag("d", tacc, atom.values(2)),
    ];
    base.append(&mut allocs);
    KernelFn::new(
        "mma_k",
        ElementKind::F32,
        vec![],
        vec![],
        Block(vec![Stmt::Mma {
            atom: atom.clone(),
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            extra,
        }]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
    .with_allocs(base)
}

fn decline(k: &KernelFn) -> String {
    match Slang.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn a_dense_mma_declines_by_name_without_the_gap_prefix() {
    // the dense f16 atom on a 32-thread block lowers (`tests/lower_mma_coopmat.rs`); the others decline
    for atom in [
        MmaAtom::nvidia_m16n8k16_bf16_f32(),
        MmaAtom::nvidia_m16n8k8_tf32_f32(),
    ] {
        let d = decline(&kernel(&atom, vec![], vec![]));
        assert!(d.contains("Mma: no cooperative-matrix shape"), "{d}");
        assert!(d.contains(atom.name()), "{d}");
        assert!(!d.starts_with(GAP_PREFIX), "{d}");
    }
}

#[test]
fn a_sparse_mma_is_a_recorded_gap_naming_the_atom() {
    let atom = MmaAtom::nvidia_m16n8k16_sparse_f16_f32(ElementKind::U32).expect("atom");
    let metas: Vec<AllocDecl> = atom
        .extras()
        .enumerate()
        .map(|(i, (_, ty))| frag(&format!("x{i}"), ty, atom.values(3 + i)))
        .collect();
    let extra: Vec<u32> = (0..metas.len() as u32).map(|i| 4 + i).collect();
    let d = decline(&kernel(&atom, extra, metas));
    assert!(d.starts_with(GAP_PREFIX), "{d}");
    assert!(d.contains("sparse (2:4) Mma atom"), "{d}");
    assert!(d.contains(atom.name()), "{d}");
}
