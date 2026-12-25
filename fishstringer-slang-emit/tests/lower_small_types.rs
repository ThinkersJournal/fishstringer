// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Abs` of an `F16` or `Bf16` and the widening read of a packed `U4`/`I4` buffer: what the emitter now prints, for the
//! shared launch cases (`f16_fma`, `bf16_fma`, `u4_copy`, `i4_copy`). Text only; the `slangc` compile of the same cases is
//! in `launch_corpus.rs`.

use fishstringer_slang_emit::Slang;
use unpopped::backend::Backend;
use unpopped::launch_cases::launch_cases;

fn source(case: &str) -> String {
    let c = launch_cases()
        .into_iter()
        .find(|c| c.name == case)
        .unwrap_or_else(|| panic!("no launch case `{case}`"));
    Slang
        .lower_kernel(&c.kernel)
        .unwrap_or_else(|e| panic!("{case} declined: {e:?}"))
        .source
}

#[test]
fn abs_of_a_half_clears_bit_15() {
    let s = source("f16_fma");
    assert!(
        s.contains("asfloat16((uint16_t)(asuint16("),
        "no half Abs in:\n{s}"
    );
    assert!(s.contains("0x7fffu"), "{s}");
}

#[test]
fn abs_of_a_bf16_clears_the_sign_bit_of_its_float() {
    let s = source("bf16_fma");
    assert!(s.contains("asfloat(asuint("), "no bf16 Abs in:\n{s}");
    assert!(s.contains("0x7fffffffu"), "{s}");
}

#[test]
fn a_packed_u4_buffer_is_read_as_words_and_zero_extended() {
    let s = source("u4_copy");
    assert!(s.contains("StructuredBuffer<uint>"), "{s}");
    assert!(s.contains(">> 3]"), "word index missing in:\n{s}");
    assert!(s.contains("& 0xfu"), "{s}");
    assert!(
        !s.contains("<< 28u"),
        "a U4 read must not sign-extend:\n{s}"
    );
}

#[test]
fn a_packed_i4_buffer_is_read_as_words_and_sign_extended() {
    let s = source("i4_copy");
    assert!(s.contains("StructuredBuffer<uint>"), "{s}");
    assert!(s.contains("(int)("), "{s}");
    assert!(s.contains("<< 28u"), "{s}");
    assert!(s.contains(">> 28)"), "{s}");
}
