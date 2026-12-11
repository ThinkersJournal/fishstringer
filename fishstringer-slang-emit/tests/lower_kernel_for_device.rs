// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 22 slice 1: `lower_kernel_for_device` declines, typed, a kernel that does not fit the caller's device limits. A
//! kernel that fits gets exactly the text `lower_kernel` gives it.

use fishstringer_slang_emit::{DeviceLowerError, Slang};
use unpopped::backend::Backend;
use unpopped::capability::DeviceLimits;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, SubgroupSize};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::kernel_interface::{DeviceLimitError, SharedSizeError};
use unpopped_vocab::ElementKind;

/// A 64-wide kernel that stages `a[tid]` through 64 `float`s (256 bytes) of shared memory.
fn staged() -> KernelFn {
    let tid = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let buf = |b| Place::Logical {
        buffer: b,
        coords: vec![tid()],
    };
    let slot = || Place::Alloc {
        alloc: 0,
        index: tid(),
    };
    KernelFn::new(
        "staged",
        ElementKind::F32,
        vec![
            Param::buffer("a", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::F32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::scalar(ElementKind::F32),
            LocalDecl::scalar(ElementKind::F32),
        ],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: buf(0),
            },
            Stmt::Store {
                place: slot(),
                value: ScalarExpr::Local(0),
            },
            Stmt::Load {
                local: 1,
                place: slot(),
            },
            Stmt::Store {
                place: buf(1),
                value: ScalarExpr::Local(1),
            },
        ]),
    )
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        ElementKind::F32,
        Extent::Static(64),
    )])
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
}

fn limits(max_block: [u32; 3], invocations: u32, shared: u32) -> DeviceLimits {
    DeviceLimits::new(max_block, invocations, shared, SubgroupSize::new(32, 64))
}

fn misfit(k: &KernelFn, d: &DeviceLimits) -> DeviceLimitError {
    match Slang.lower_kernel_for_device(k, &[], d) {
        Err(DeviceLowerError::DoesNotFit(e)) => e,
        other => panic!("expected DoesNotFit, got {other:?}"),
    }
}

#[test]
fn a_kernel_exactly_at_every_limit_lowers_to_the_same_text() {
    let k = staged();
    let fitted = Slang
        .lower_kernel_for_device(&k, &[], &limits([64, 1, 1], 64, 256))
        .expect("fits");
    assert_eq!(
        fitted.source,
        Slang.lower_kernel(&k).expect("lowers").source
    );
}

#[test]
fn a_block_axis_over_the_limit_declines() {
    assert_eq!(
        misfit(&staged(), &limits([63, 1, 1], 64, 256)),
        DeviceLimitError::OverAxis {
            axis: 0,
            extent: 64,
            limit: 63
        }
    );
}

#[test]
fn too_many_invocations_declines() {
    assert_eq!(
        misfit(&staged(), &limits([64, 1, 1], 63, 256)),
        DeviceLimitError::OverInvocations {
            invocations: 64,
            limit: 63
        }
    );
}

#[test]
fn too_much_shared_memory_declines() {
    assert_eq!(
        misfit(&staged(), &limits([64, 1, 1], 64, 255)),
        DeviceLimitError::Shared(SharedSizeError::OverLimit {
            bytes: 256,
            limit: 255
        })
    );
}

#[test]
fn a_required_subgroup_size_the_device_lacks_declines() {
    let mut k = staged();
    k.launch = Some(LaunchShape::new([64, 1, 1], [1, 1, 1]).with_subgroup(8, 16));
    assert_eq!(
        misfit(&k, &limits([64, 1, 1], 64, 256)),
        DeviceLimitError::NoCommonSubgroupSize {
            kernel: SubgroupSize::new(8, 16),
            device: SubgroupSize::new(32, 64),
        }
    );
}

#[test]
fn a_kernel_that_does_not_lower_reports_the_lowering_decline_first() {
    let mut k = staged();
    k.launch = None;
    let got = Slang.lower_kernel_for_device(&k, &[], &limits([1, 1, 1], 1, 0));
    assert!(
        matches!(got, Err(DeviceLowerError::Lower(_))),
        "got {got:?}"
    );
}
