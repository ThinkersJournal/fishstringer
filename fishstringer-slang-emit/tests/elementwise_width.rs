// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Slang::lower_spirv_with_width` changes the `[numthreads]` line of an elementwise kernel and nothing else.
//! NOT shown: any device run, or `slangc` accepting the text.

use std::num::NonZeroU32;

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, CallerCaps, DtypeSupport, GeneratedKernel, LowerError};
use unpopped::ir::{OpDef, input};
use unpopped::plan::KernelPlan;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, TargetId, structure_key};

/// `lower_spirv` (`None`) or `lower_spirv_with_width` (`Some`) behind the `Backend` trait so `try_generate` can drive it.
struct AtWidth(Option<u32>);

impl Backend for AtWidth {
    fn name(&self) -> &str {
        "slang-width"
    }
    fn provider(&self) -> &str {
        "fishstringer"
    }
    fn supports_dtype(&self, dtype: ElementKind, target: TargetId) -> DtypeSupport {
        Slang.supports_dtype(dtype, target)
    }
    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        match self.0 {
            None => Slang.lower_spirv(plan),
            Some(w) => Slang.lower_spirv_with_width(
                plan,
                &CallerCaps::LEGACY,
                NonZeroU32::new(w).expect("test widths are not zero"),
            ),
        }
    }
}

fn add_f32(width: Option<u32>) -> String {
    let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
    let a = OperandDesc::new(1, &[7], &[1], ElementKind::F32, 4);
    let key = structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
    try_generate(&op, &key, &AtWidth(width))
        .expect("f32 add lowers")
        .source
}

#[test]
fn only_the_numthreads_line_follows_the_width() {
    let default = add_f32(None);
    assert_eq!(default.matches("[numthreads(256, 1, 1)]").count(), 1);
    for w in [1, 32, 64, 256, 1024] {
        assert_eq!(
            add_f32(Some(w)),
            default.replace(
                "[numthreads(256, 1, 1)]",
                &format!("[numthreads({w}, 1, 1)]")
            ),
            "width {w}"
        );
    }
}
