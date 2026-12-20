// SPDX-License-Identifier: MIT OR Apache-2.0
//! unpopped pointer locals, `Stmt::SetPtr` and `Place::Ptr` (0.70.0), pointer arrays, `Stmt::StorePtr` and
//! `Stmt::PtrToInt` (0.119.0), `Place::PtrBytes` (0.144.0): each declines by name (a typed gap).

use fishstringer_slang_emit::{GAP_PREFIX, Slang};
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::MemorySpace;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, LocalDecl, Place, PtrBase, PtrExpr, Stmt};
use unpopped_vocab::ElementKind;

fn decline(locals: Vec<LocalDecl>, body: Vec<Stmt>) -> String {
    let k = KernelFn::new("k", ElementKind::F32, vec![], locals, Block(body));
    match Slang.lower_kernel(&k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn pointer_constructs_decline_by_name() {
    let zero = || ScalarExpr::ConstInt(0, ElementKind::U32);
    let cases = [
        (
            decline(
                vec![LocalDecl::pointer(ElementKind::F32, MemorySpace::Global)],
                vec![Stmt::Return],
            ),
            "pointer local",
        ),
        (
            decline(
                vec![],
                vec![Stmt::SetPtr {
                    local: 0,
                    value: PtrExpr::Base {
                        base: PtrBase::Buffer(0),
                        index: zero(),
                    },
                }],
            ),
            "SetPtr statement",
        ),
        (
            decline(
                vec![],
                vec![Stmt::Load {
                    local: 0,
                    place: Place::Ptr {
                        local: 0,
                        offset: zero(),
                    },
                }],
            ),
            "pointer place",
        ),
        (
            decline(
                vec![],
                vec![Stmt::Load {
                    local: 0,
                    place: Place::PtrBytes {
                        local: 0,
                        byte_offset: zero(),
                        elem: ElementKind::F32,
                    },
                }],
            ),
            "pointer byte-offset place",
        ),
        (
            decline(
                vec![LocalDecl::pointer_array(
                    ElementKind::F32,
                    MemorySpace::Global,
                    4,
                )],
                vec![Stmt::Return],
            ),
            "pointer array local",
        ),
        (
            decline(
                vec![],
                vec![Stmt::StorePtr {
                    array: 0,
                    index: zero(),
                    from: 1,
                }],
            ),
            "StorePtr/PtrToInt",
        ),
        (
            decline(vec![], vec![Stmt::PtrToInt { local: 0, from: 1 }]),
            "StorePtr/PtrToInt",
        ),
    ];
    for (d, what) in cases {
        assert!(d.starts_with(GAP_PREFIX), "{d}");
        assert!(d.contains(what), "{d}");
    }
}
