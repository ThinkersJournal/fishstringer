// SPDX-License-Identifier: MIT OR Apache-2.0
//! Each dtype the elementwise path does not lower yet declines with a sentence that names it and says what is missing,
//! not a shared "not spellable" text. The control is `f32`, which lowers.

use fishstringer_slang_emit::Slang;
use unpopped::ir::{OpDef, input};
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

fn decline_text(dt: ElementKind) -> Option<String> {
    let op = OpDef::elementwise("add", 2, &[dt], input(0) + input(1));
    let d = OperandDesc::new(1, &[7], &[1], dt, 4);
    let key = structure_key(OpCategory::BinaryElementwise, &[d, d, d], ArchSku::Sm89);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_generate(&op, &key, &Slang)
            .err()
            .map(|e| format!("{e:?}"))
    }));
    r.unwrap_or(None)
}

#[test]
fn each_unlowered_dtype_is_declined_by_name() {
    let cells: [(&str, ElementKind, &str); 9] = [
        ("f16", ElementKind::F16, "`st16` arithmetic capabilities"),
        ("bf16", ElementKind::Bf16, "`st16` arithmetic capabilities"),
        (
            "f8e4m3fn",
            ElementKind::Fp8E4M3FN,
            "decode and an encode helper",
        ),
        (
            "f8e5m2",
            ElementKind::Fp8E5M2,
            "decode and an encode helper",
        ),
        ("i4", ElementKind::I4, "nibble read-modify-write"),
        ("u4", ElementKind::U4, "nibble read-modify-write"),
        ("b1", ElementKind::B1, "bit read-modify-write"),
        (
            "c64",
            ElementKind::Complex64,
            "two-component struct element",
        ),
        (
            "c128",
            ElementKind::Complex128,
            "two-component struct element",
        ),
    ];
    for (name, dt, needle) in cells {
        let text = decline_text(dt).unwrap_or_else(|| panic!("{name}: expected a decline"));
        assert!(
            text.contains(needle),
            "{name}: decline lacks {needle:?}: {text}"
        );
    }
    assert!(
        decline_text(ElementKind::F32).is_none(),
        "control: f32 lowers"
    );
}
