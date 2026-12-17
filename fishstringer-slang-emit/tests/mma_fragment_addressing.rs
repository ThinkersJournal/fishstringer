//! The fragment map of a dense `Mma` atom: a CPU check of the scatter/gather a cooperative-matrix lowering would emit.

use fishstringer_slang_emit::{mma_fragment_ids, mma_fragment_table};
use unpopped::mma::MmaAtom;

fn atoms() -> Vec<MmaAtom> {
    vec![
        MmaAtom::nvidia_m16n8k16_f16_f32(),
        MmaAtom::nvidia_m16n8k16_bf16_f32(),
        MmaAtom::nvidia_m16n8k8_tf32_f32(),
    ]
}

#[test]
fn every_operand_is_a_bijection_onto_its_logical_matrix() {
    for atom in atoms() {
        for which in 0..3 {
            let (r, c) = atom.dims(which);
            let ids = mma_fragment_ids(&atom, which).expect("operand exists");
            assert_eq!(ids.len() as u32, atom.lanes() * atom.values(which));
            let mut seen = vec![false; (r * c) as usize];
            for id in ids {
                assert!(
                    id < r * c,
                    "{} operand {which}: id {id} past {r}x{c}",
                    atom.name()
                );
                assert!(
                    !std::mem::replace(&mut seen[id as usize], true),
                    "{}: id {id} twice",
                    atom.name()
                );
            }
            assert!(
                seen.iter().all(|s| *s),
                "{} operand {which}: an element no lane holds",
                atom.name()
            );
        }
    }
}

#[test]
fn scatter_then_gather_returns_every_lanes_fragment() {
    for atom in atoms() {
        for which in 0..3 {
            let (r, c) = atom.dims(which);
            let v = atom.values(which);
            let ids = mma_fragment_ids(&atom, which).unwrap();
            let frags: Vec<f64> = (0..atom.lanes() * v).map(|i| f64::from(i) + 0.5).collect();
            let mut tile = vec![f64::NAN; (r * c) as usize];
            for i in 0..(atom.lanes() * v) as usize {
                tile[ids[i] as usize] = frags[i];
            }
            let gathered: Vec<f64> = (0..(atom.lanes() * v) as usize)
                .map(|i| tile[ids[i] as usize])
                .collect();
            assert_eq!(gathered, frags, "{} operand {which}", atom.name());
        }
    }
}

#[test]
fn the_accumulator_map_is_the_documented_m16n8_layout() {
    // lane = tig + 4*gid, value = b0 + 2*b1 holds row gid + 8*b1, column 2*tig + b0 of the 16 x 8 column-major matrix.
    let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
    let ids = mma_fragment_ids(&atom, 2).unwrap();
    for lane in 0..32u32 {
        let (tig, gid) = (lane % 4, lane / 4);
        for value in 0..4u32 {
            let (b0, b1) = (value % 2, value / 2);
            let (row, col) = (gid + 8 * b1, 2 * tig + b0);
            assert_eq!(
                ids[(lane * 4 + value) as usize],
                row + 16 * col,
                "lane {lane} value {value}"
            );
        }
    }
}

#[test]
fn a_matrix_product_through_the_fragments_matches_the_direct_product() {
    // D = A.B + C with the three operands scattered from per-lane fragments, against a product built from the logical
    // element each lane value names.
    let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
    let (m, n, k) = (16usize, 8usize, 16usize);
    let value =
        |which: usize, lane: u32, v: u32| f64::from(which as u32 * 7 + lane * 3 + v) * 0.25 - 4.0;
    let mut tiles: Vec<Vec<f64>> = Vec::new();
    for which in 0..3 {
        let (r, c) = atom.dims(which);
        let mut tile = vec![0.0; (r * c) as usize];
        for lane in 0..32 {
            for v in 0..atom.values(which) {
                tile[atom.id(which, lane, v).unwrap() as usize] = value(which, lane, v);
            }
        }
        tiles.push(tile);
    }
    let (a, b, c) = (&tiles[0], &tiles[1], &tiles[2]);
    let mut d = vec![0.0; m * n];
    for col in 0..n {
        for row in 0..m {
            let mut acc = c[row + m * col];
            for kk in 0..k {
                acc += a[row + m * kk] * b[kk + k * col];
            }
            d[row + m * col] = acc;
        }
    }
    // Gather D back through the C/D map and compare with the element each lane's slot names.
    for lane in 0..32 {
        for v in 0..atom.values(2) {
            let id = atom.id(2, lane, v).unwrap() as usize;
            let (row, col) = (id % m, id / m);
            let mut acc = value(2, lane, v);
            for kk in 0..k {
                let a_el = a[row + m * kk];
                let b_el = b[kk + k * col];
                acc += a_el * b_el;
            }
            assert_eq!(d[id], acc);
        }
    }
}

#[test]
fn the_slang_table_lists_the_ids_and_an_unknown_operand_has_none() {
    let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
    let t = mma_fragment_table("fs_mma_c", &atom, 2).unwrap();
    assert!(t.starts_with("static const uint fs_mma_c[128] = { "), "{t}");
    assert_eq!(t.matches("u,").count() + 1, 128);
    assert!(mma_fragment_ids(&atom, 3).is_none());
}
