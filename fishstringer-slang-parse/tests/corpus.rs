// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Slang parser over the whole `fishstringer-kernels-source` corpus, with the same method as
//! Unpopped's `docs/slang-corpus-sizing.md` (`slang_corpus_report`): all three lifters are called
//! directly (never the combined `lift`, which reports only the last attempt's error), the declared
//! dtype is held at f32 for every file, and a file is bucketed by what the lifters said.
//!
//! The corpus is enumerated from `git ls-files`-equivalent knowledge only through the directory
//! listing filtered on the `.slang` extension, and the test prints how many non-`.slang` files
//! sit beside them, so a population mismatch is visible rather than absorbed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use fishstringer_slang_parse::SLANG;
use unpopped::LiftError;
use unpopped_convert::{lift_elementwise, lift_reduction, lift_scan};
use unpopped_vocab::ElementKind;

const F32: &[ElementKind] = &[ElementKind::F32];

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fishstringer-kernels-source/kernels")
}

fn bucket(src: &str, name: &str) -> &'static str {
    let ew = lift_elementwise(&SLANG, src, name, F32);
    if ew.is_ok() {
        return "accepted: elementwise";
    }
    let rd = lift_reduction(&SLANG, src, name, F32);
    if rd.is_ok() {
        return "accepted: reduction";
    }
    let sc = lift_scan(&SLANG, src, name, F32);
    if sc.is_ok() {
        return "accepted: scan";
    }
    let errs = [ew.unwrap_err(), rd.unwrap_err(), sc.unwrap_err()];
    if errs.iter().any(|e| matches!(e, LiftError::NotAKernel)) {
        "refused: NotAKernel"
    } else if errs
        .iter()
        .any(|e| matches!(e, LiftError::Inexpressible(_)))
    {
        "refused: Inexpressible (residue)"
    } else if errs
        .iter()
        .any(|e| matches!(e, LiftError::DtypeNotAdmissible { .. }))
    {
        "refused: DtypeNotAdmissible"
    } else {
        "refused: Unrecognized"
    }
}

#[test]
fn corpus_histogram_matches_the_baseline_from_unpopped() {
    let dir = corpus_dir();
    let all: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_file())
        .collect();
    let present = all.len();
    let mut slang: Vec<PathBuf> = all
        .into_iter()
        .filter(|p| p.extension().is_some_and(|x| x == "slang"))
        .collect();
    slang.sort();

    let mut hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    for p in &slang {
        let src = fs::read_to_string(p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        *hist.entry(bucket(&src, &name)).or_insert(0) += 1;
    }
    println!(
        "population: {} .slang files (of {present} files present)",
        slang.len()
    );
    for (k, v) in &hist {
        println!("{v:4}  {k}");
    }

    // Population: the 157 Slang kernels (positive control for the enumeration itself): the 147 that
    // Unpopped measured plus `qmatvec_q6_k` and `qmatvec_q8_0`, which Fuel added after Vulkane's copy,
    // and `matmul_tile8`, `qmatvec_q4_0_word`, `matmul_q4_0_tiled_word`, `qmatvec_q8_0_word`, `qmatvec_q6_k_word`, `qmatvec_q4_k`, `qmatvec_q4_k_word` and `flash_attention_lowmem`, written here.
    assert_eq!(slang.len(), 157, "the corpus is the 157 .slang kernels");
    // Every file is accounted for in exactly one bucket.
    assert_eq!(hist.values().sum::<usize>(), 157);
    // Baseline measured by Unpopped (docs/slang-corpus-sizing.md, Fuel ded9bed, 2026-09-25) over the
    // first 147: 53 residue, 94 unrecognized, 0 accepted. Re-measured 2026-11-07 here with those two
    // files removed: the same 53 / 94. The two added files are both residue, so 149 gives 55 / 94.
    // `matmul_tile8` is unrecognized, as `matmul` is: 150 gives 55 / 95.
    // `qmatvec_q4_0_word` and `matmul_q4_0_tiled_word` are residue: 152 gives 57 / 95.
    // `qmatvec_q8_0_word` is residue: 153 gives 58 / 95.
    // `qmatvec_q6_k_word` is residue: 154 gives 59 / 95.
    // `qmatvec_q4_k` and `qmatvec_q4_k_word`: 156 gives 61 / 95 if both are residue (confirmed by this test).
    // `flash_attention_lowmem` is residue: 157 gives 62 / 95 (confirmed by this test).
    assert_eq!(
        hist.get("refused: Inexpressible (residue)").copied(),
        Some(62)
    );
    assert_eq!(hist.get("refused: Unrecognized").copied(), Some(95));
    assert!(
        hist.keys().all(|k| k.starts_with("refused")),
        "0 accepted: {hist:?}"
    );
}
