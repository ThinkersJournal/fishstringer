// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row E14: `CopyAsync`, `AsyncCommit` and `AsyncWait` lower to a plain synchronous copy. Slang has no async copy, so each
//! thread copies its elements with ordinary loads and stores, the commit and wait emit nothing, and the IR's own block barrier
//! publishes the tile. The overlap of copy and compute is lost: this is a correctness lowering, never a performance one.
//! Value equality is checked on a device by the harness; here the emitted text is pinned and compiled with `slangc`.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, CacheHint, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn c(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn times4(e: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(e), Box::new(c(4)))
}

/// Each of 64 threads copies 4 elements of `a` into its slice of a shared tile, commits, waits, passes a block barrier, then
/// writes the second element of the slice of the thread opposite it to `out`.
fn kernel(valid: Option<ScalarExpr>, extra: Vec<Stmt>) -> KernelFn {
    let mut body = vec![
        Stmt::CopyAsync {
            dst: Place::Alloc {
                alloc: 0,
                index: times4(tid()),
            },
            src: Place::Logical {
                buffer: 0,
                coords: vec![times4(tid())],
            },
            elems: 4,
            valid,
            cache: CacheHint::Auto,
            l2_prefetch: None,
        },
        Stmt::AsyncCommit,
        Stmt::AsyncWait { pending: 0 },
        Stmt::barrier(Scope::Block),
    ];
    body.extend(extra);
    body.push(Stmt::Load {
        local: 0,
        place: Place::Alloc {
            alloc: 0,
            index: ScalarExpr::Add(
                Box::new(times4(ScalarExpr::Sub(Box::new(c(63)), Box::new(tid())))),
                Box::new(c(1)),
            ),
        },
    });
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 1,
            coords: vec![tid()],
        },
        value: ScalarExpr::Local(0),
    });
    KernelFn::new(
        "copy_async",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        ElementKind::F32,
        Extent::Static(256),
    )])
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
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
fn a_copy_async_is_a_plain_loop_of_loads_and_stores_then_the_irs_barrier() {
    let g = Slang.lower_kernel(&kernel(None, vec![])).expect("lowers");
    let copy = g
        .source
        .find("for (int cp0_ = 0; cp0_ < 4; cp0_++)")
        .expect("copy loop");
    let barrier = g
        .source
        .find("GroupMemoryBarrierWithGroupSync();")
        .expect("barrier");
    assert!(copy < barrier, "{}", g.source);
    // The loop moves one element per step from the source to the tile, in order.
    assert!(
        g.source.contains("a0[(tid_.x * ((uint)4)) + cp0_] = b0["),
        "{}",
        g.source
    );
    // Commit and wait add nothing: one barrier only, and no async-looking spelling.
    assert_eq!(
        g.source.matches("GroupMemoryBarrier").count(),
        1,
        "{}",
        g.source
    );
    let lower = g.source.to_lowercase();
    assert!(
        !lower.contains("commit") && !lower.contains("cp.async"),
        "{}",
        g.source
    );
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn elements_from_valid_on_are_zero_filled() {
    let g = Slang
        .lower_kernel(&kernel(Some(c(3)), vec![]))
        .expect("lowers");
    assert!(g.source.contains("if (cp0_ < ("), "{}", g.source);
    assert!(g.source.contains("} else { a0["), "{}", g.source);
    assert!(g.source.contains("= 0; }"), "{}", g.source);
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn two_copies_get_two_loop_counters() {
    let again = vec![Stmt::CopyAsync {
        dst: Place::Alloc {
            alloc: 0,
            index: times4(tid()),
        },
        src: Place::Logical {
            buffer: 0,
            coords: vec![times4(tid())],
        },
        elems: 2,
        valid: None,
        cache: CacheHint::Auto,
        l2_prefetch: None,
    }];
    let g = Slang.lower_kernel(&kernel(None, again)).expect("lowers");
    assert!(
        g.source.contains("cp0_") && g.source.contains("cp1_ < 2"),
        "{}",
        g.source
    );
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn the_commit_wait_pair_alone_emits_nothing() {
    let with = Slang.lower_kernel(&kernel(None, vec![])).expect("lowers");
    let more = Slang
        .lower_kernel(&kernel(
            None,
            vec![Stmt::AsyncCommit, Stmt::AsyncWait { pending: 1 }],
        ))
        .expect("lowers");
    assert_eq!(with.source, more.source);
}
