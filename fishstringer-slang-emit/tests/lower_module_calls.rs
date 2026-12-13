// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 17 / E16: `Slang::lower_module` lowers a module whose entry calls helper functions and externs. A scalar-argument
//! `Call` with a result becomes a Slang function, and an `ExternCall` with a `reference` kernel emits the reference body.
//! An extern with no reference and a `"slang"`-keyed `Asm` body becomes a `spirv_asm` function. A buffer argument is passed by alias (binding, strides, base); a `Shared` or `Private` allocation argument is passed as an array (stride 1, base 0) to a callee that takes that buffer as a generic `IRWArray<T>`. A callee with several results returns a struct and a `CallTuple` unpacks it. An extern with no reference, a Constant allocation and a launch-id read in a callee stay typed declines.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::LowerError;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BodyText, BufferRole, CallArg, Effects, ExternDecl, KernelFn, LocalDecl, MemAccess,
    MemOperand, Module, Param, Place, Stmt, TargetBody,
};
use unpopped_vocab::ElementKind;

const F: ElementKind = ElementKind::F32;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn out(i: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![i],
    }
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
    let res = Command::new("slangc")
        .arg(&src)
        .args([
            "-entry", entry, "-stage", "compute", "-target", "spirv", "-o",
        ])
        .arg(dir.path().join("k.spv"))
        .output()
        .expect("run slangc");
    assert!(
        res.status.success(),
        "slangc:\n{}\n{source}",
        String::from_utf8_lossy(&res.stderr)
    );
}

/// `fn(a, b) { r = a * b + a }` returning `r` (local 2).
fn helper() -> KernelFn {
    KernelFn::new(
        "mad",
        F,
        vec![Param::scalar("a", F, 0), Param::scalar("b", F, 1)],
        vec![LocalDecl::scalar(F); 3],
        Block(vec![Stmt::Let {
            local: 2,
            init: ScalarExpr::Add(
                Box::new(ScalarExpr::Mul(Box::new(l(0)), Box::new(l(1)))),
                Box::new(l(0)),
            ),
        }]),
    )
    .with_result(2)
}

/// The entry: `out[tid] = <call>` where the call's result lands in local 0 and the stores read it.
fn entry(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "entry",
        F,
        vec![Param::buffer("out", F, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(F); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.locals[0] = LocalDecl::scalar(F);
    k
}

fn store_local0() -> Stmt {
    Stmt::Store {
        place: out(tid()),
        value: l(0),
    }
}

fn decline(m: &Module) -> String {
    match Slang.lower_module(m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn a_scalar_call_with_a_result_lowers_and_compiles() {
    let m = Module::new(vec![
        entry(vec![
            Stmt::Call {
                callee: 1,
                args: vec![
                    CallArg::Scalar(ScalarExpr::Const(2.0)),
                    CallArg::Scalar(ScalarExpr::Const(3.0)),
                ],
                result: Some(0),
            },
            store_local0(),
        ]),
        helper(),
    ]);
    let g = Slang.lower_module(&m, 0).expect("lowers");
    assert!(g.source.contains("f1("), "{}", g.source);
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn an_extern_with_a_reference_kernel_emits_the_reference_body() {
    let decl = ExternDecl::new("fast_mad", vec![F, F], vec![F], Effects::pure()).with_reference(1);
    let m = Module::new(vec![
        entry(vec![
            Stmt::ExternCall {
                decl: 0,
                args: vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)],
                results: vec![0],
                places: Vec::new(),
            },
            store_local0(),
        ]),
        helper(),
    ])
    .with_externs(vec![decl]);
    let g = Slang.lower_module(&m, 0).expect("lowers");
    assert!(g.source.contains("f1("), "{}", g.source);
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn an_extern_with_no_reference_is_a_named_decline_and_the_control_lowers() {
    let mk = |with_ref: bool| {
        let mut decl = ExternDecl::new("mystery", vec![F, F], vec![F], Effects::pure());
        if with_ref {
            decl = decl.with_reference(1);
        }
        Module::new(vec![
            entry(vec![
                Stmt::ExternCall {
                    decl: 0,
                    args: vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)],
                    results: vec![0],
                    places: Vec::new(),
                },
                store_local0(),
            ]),
            helper(),
        ])
        .with_externs(vec![decl])
    };
    let d = decline(&mk(false));
    assert!(
        d.contains("slang: ExternCall: no Slang body for extern `mystery`"),
        "{d}"
    );
    assert!(
        Slang.lower_module(&mk(true), 0).is_ok(),
        "the control lowers"
    );
}

/// `fn(buf, i) { buf[i] = 7 }`: a callee with a buffer parameter (rank 1) and an integer index, no result.
fn writer(role: BufferRole) -> KernelFn {
    KernelFn::new(
        "writer",
        F,
        vec![
            Param::buffer("buf", F, role, Some(1)),
            Param::scalar("i", ElementKind::U32, 0),
        ],
        vec![LocalDecl::scalar(ElementKind::U32)],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![l(0)],
            },
            value: ScalarExpr::Const(7.0),
        }]),
    )
}

#[test]
fn a_buffer_argument_is_passed_by_alias_with_its_strides_and_compiles() {
    let m = Module::new(vec![
        entry(vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Buffer(0), CallArg::Scalar(tid())],
            result: None,
        }]),
        writer(BufferRole::ReadWrite),
    ]);
    let g = Slang.lower_module(&m, 0).expect("lowers");
    // The call passes the binding, its stride and its base; the callee reads them as parameters, not from `pb_`.
    assert!(
        g.source.contains("f1(b0, pb_.b0_stride0, pb_.b0_base,"),
        "{}",
        g.source
    );
    assert!(
        g.source
            .contains("RWStructuredBuffer<float> b0, int64_t b0_stride0, int64_t b0_base"),
        "{}",
        g.source
    );
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn shared_and_private_allocations_are_passed_as_generic_arrays_and_compile() {
    let mut e = entry(vec![
        Stmt::Call {
            callee: 1,
            args: vec![CallArg::Alloc(0), CallArg::Scalar(tid())],
            result: None,
        },
        Stmt::Call {
            callee: 1,
            args: vec![CallArg::Alloc(1), CallArg::Scalar(tid())],
            result: None,
        },
        Stmt::Call {
            callee: 1,
            args: vec![CallArg::Buffer(0), CallArg::Scalar(tid())],
            result: None,
        },
    ]);
    e.allocs = vec![
        AllocDecl::new("sh", MemorySpace::Shared, F, Extent::Static(4)),
        AllocDecl::new("pv", MemorySpace::Private, F, Extent::Static(4)),
    ];
    let m = Module::new(vec![e, writer(BufferRole::ReadWrite)]);
    let g = Slang.lower_module(&m, 0).expect("lowers");
    // Arrays pass as (array, stride 1, base 0); the callee takes the buffer as a generic array so one body serves both.
    for want in [
        "IRWArray<float>",
        "f1(a0, 1, 0,",
        "f1(a1, 1, 0,",
        "f1(b0, pb_.b0_stride0,",
    ] {
        assert!(
            g.source.contains(want),
            "missing `{want}`:
{}",
            g.source
        );
    }
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn a_constant_allocation_argument_is_still_a_named_decline() {
    let mut e = entry(vec![Stmt::Call {
        callee: 1,
        args: vec![CallArg::Alloc(0), CallArg::Scalar(tid())],
        result: None,
    }]);
    e.allocs = vec![AllocDecl::new(
        "k",
        MemorySpace::Constant,
        F,
        Extent::Static(4),
    )];
    let reader = KernelFn::new(
        "reader",
        F,
        vec![
            Param::buffer("buf", F, BufferRole::Read, Some(1)),
            Param::scalar("i", ElementKind::U32, 0),
        ],
        vec![LocalDecl::scalar(ElementKind::U32)],
        Block(vec![]),
    );
    let m = Module::new(vec![e, reader]);
    let d = decline(&m);
    assert!(d.contains("Constant"), "{d}");
}

#[test]
fn a_callee_that_reads_a_launch_id_is_a_named_decline() {
    let mut callee = helper();
    callee.locals.push(LocalDecl::scalar(F));
    callee.body.0.push(Stmt::Let {
        local: 3,
        init: ScalarExpr::Cast(
            Box::new(tid()),
            CastSpec {
                to: F,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
    });
    let m = Module::new(vec![
        entry(vec![
            Stmt::Call {
                callee: 1,
                args: vec![
                    CallArg::Scalar(ScalarExpr::Const(2.0)),
                    CallArg::Scalar(ScalarExpr::Const(3.0)),
                ],
                result: Some(0),
            },
            store_local0(),
        ]),
        callee,
    ]);
    assert!(decline(&m).contains("launch id"), "{}", decline(&m));
}

#[test]
fn a_cyclic_module_is_refused_by_the_checker() {
    let mut a = helper();
    a.body.0.push(Stmt::Call {
        callee: 1,
        args: vec![
            CallArg::Scalar(ScalarExpr::Const(1.0)),
            CallArg::Scalar(ScalarExpr::Const(1.0)),
        ],
        result: Some(2),
    });
    let m = Module::new(vec![
        entry(vec![Stmt::Call {
            callee: 1,
            args: vec![
                CallArg::Scalar(ScalarExpr::Const(1.0)),
                CallArg::Scalar(ScalarExpr::Const(1.0)),
            ],
            result: Some(0),
        }]),
        a,
    ]);
    assert!(decline(&m).contains("checker"), "{}", decline(&m));
}

/// `fn(a, b) -> (a * b, a + b)`: result local 2, extra result local 3.
fn pair_helper() -> KernelFn {
    KernelFn::new(
        "pair",
        F,
        vec![Param::scalar("a", F, 0), Param::scalar("b", F, 1)],
        vec![LocalDecl::scalar(F); 4],
        Block(vec![
            Stmt::Let {
                local: 2,
                init: ScalarExpr::Mul(Box::new(l(0)), Box::new(l(1))),
            },
            Stmt::Let {
                local: 3,
                init: ScalarExpr::Add(Box::new(l(0)), Box::new(l(1))),
            },
        ]),
    )
    .with_result(2)
    .with_results([3])
}

fn two_args() -> Vec<CallArg> {
    vec![
        CallArg::Scalar(ScalarExpr::Const(2.0)),
        CallArg::Scalar(ScalarExpr::Const(3.0)),
    ]
}

#[test]
fn a_tuple_call_unpacks_a_struct_result_and_compiles() {
    let m = Module::new(vec![
        entry(vec![
            Stmt::Call {
                callee: 1,
                args: two_args(),
                result: Some(2),
            },
            Stmt::CallTuple {
                callee: 1,
                args: two_args(),
                results: vec![0, 1],
            },
            Stmt::Store {
                place: out(tid()),
                value: ScalarExpr::Add(
                    Box::new(ScalarExpr::Add(Box::new(l(0)), Box::new(l(1)))),
                    Box::new(l(2)),
                ),
            },
        ]),
        pair_helper(),
    ]);
    let g = Slang.lower_module(&m, 0).expect("lowers");
    assert!(g.source.contains("struct R1"), "{}", g.source);
    assert!(
        g.source.contains(".v0") && g.source.contains(".v1"),
        "{}",
        g.source
    );
    slangc_compiles(&g.source, &g.name);
}

#[test]
fn a_tuple_call_with_the_wrong_number_of_results_is_refused_by_the_checker() {
    let m = Module::new(vec![
        entry(vec![
            Stmt::CallTuple {
                callee: 1,
                args: two_args(),
                results: vec![0, 1, 2],
            },
            store_local0(),
        ]),
        pair_helper(),
    ]);
    assert!(
        matches!(
            Slang.lower_module(&m, 0),
            Err(LowerError::UnsupportedKernel { .. })
        ),
        "a mismatched results list must be a typed decline"
    );
}

#[test]
fn an_extern_with_a_slang_asm_body_becomes_a_spirv_asm_function_and_compiles() {
    let mk = |target: &str, body: BodyText| {
        let decl = ExternDecl::new("fadd", vec![F, F], vec![F], Effects::pure())
            .with_body(TargetBody::new(target, body));
        Module::new(vec![entry(vec![
            Stmt::ExternCall {
                decl: 0,
                args: vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)],
                results: vec![0],
                places: Vec::new(),
            },
            store_local0(),
        ])])
        .with_externs(vec![decl])
    };
    let asm = |t: &str| BodyText::Asm {
        template: t.into(),
        constraints: String::new(),
    };
    let g = Slang
        .lower_module(&mk("slang", asm("OpFAdd $$float {2} {0} {1}")), 0)
        .expect("lowers");
    assert!(
        g.source
            .contains("spirv_asm { OpFAdd $$float result $p0 $p1 }"),
        "{}",
        g.source
    );
    slangc_compiles(&g.source, &g.name);
    // Controls: the same asm keyed to another target, and a symbol body, are the named decline.
    for m in [
        mk("cuda-ptx", asm("add.f32 {2}, {0}, {1};")),
        mk(
            "slang",
            BodyText::Symbol {
                library: "libm".into(),
                symbol: "fadd".into(),
            },
        ),
    ] {
        let d = decline(&m);
        assert!(d.contains("no Slang body for extern `fadd`"), "{d}");
    }
}

#[test]
fn an_extern_pure_value_is_a_named_decline() {
    let decl = ExternDecl::new("fast_mad", vec![F, F], vec![F], Effects::pure()).with_reference(1);
    let m = Module::new(vec![
        entry(vec![
            Stmt::Let {
                local: 0,
                init: ScalarExpr::ExternPure {
                    decl: 0,
                    ty: F,
                    args: vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)],
                },
            },
            store_local0(),
        ]),
        helper(),
    ])
    .with_externs(vec![decl]);
    let d = decline(&m);
    assert!(d.contains("ExternPure"), "{d}");
}

#[test]
fn an_extern_call_with_a_memory_operand_is_a_named_decline() {
    let mut effects = Effects::opaque();
    effects.writes = vec![MemorySpace::Global];
    let decl = ExternDecl::new("sink", vec![F], vec![], effects)
        .with_mem(MemOperand::new(F, MemAccess::Write))
        .with_body(TargetBody::new(
            "slang",
            BodyText::Asm {
                template: "OpStore {1} {0}".into(),
                constraints: String::new(),
            },
        ));
    let m = Module::new(vec![entry(vec![Stmt::ExternCall {
        decl: 0,
        args: vec![ScalarExpr::Const(2.0)],
        results: vec![],
        places: vec![out(tid())],
    }])])
    .with_externs(vec![decl]);
    let d = decline(&m);
    assert!(d.contains("ExternCall with memory operands"), "{d}");
}

#[test]
fn a_pointer_array_parameter_is_a_named_decline() {
    let mut k = entry(vec![]);
    k.params
        .push(Param::ptr_array("ptrs", F, BufferRole::Read, 2));
    let d = decline(&Module::new(vec![k]));
    assert!(d.contains("pointer array parameter `ptrs`"), "{d}");
}

/// unpopped 0.119.1 lets a pure extern call be a `While` condition or a `For` bound: still a named decline.
#[test]
fn an_extern_pure_loop_condition_or_bound_is_a_named_decline() {
    let decl = ExternDecl::new("fast_mad", vec![F, F], vec![F], Effects::pure()).with_reference(1);
    let call = || ScalarExpr::ExternPure {
        decl: 0,
        ty: F,
        args: vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)],
    };
    let n = ExternDecl::new("count", vec![], vec![ElementKind::U32], Effects::pure());
    let count = || ScalarExpr::ExternPure {
        decl: 1,
        ty: ElementKind::U32,
        args: vec![],
    };
    let zero = || ScalarExpr::ConstInt(0, ElementKind::U32);
    let loops = [
        Stmt::While {
            cond: call(),
            body: Block(vec![Stmt::Break]),
        },
        Stmt::For {
            local: 4,
            start: zero(),
            end: count(),
            step: ScalarExpr::ConstInt(1, ElementKind::U32),
            unroll: Default::default(),
            body: Block(vec![]),
        },
    ];
    for st in loops {
        let mut e = entry(vec![st]);
        e.locals.push(LocalDecl::scalar(ElementKind::U32));
        let m = Module::new(vec![e, helper()]).with_externs(vec![decl.clone(), n.clone()]);
        let d = decline(&m);
        assert!(d.contains("ExternPure"), "{d}");
    }
}
