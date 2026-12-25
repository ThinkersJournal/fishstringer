// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped::launch_cases`, the shared cross-emitter corpus, through `Slang::lower_kernel`: the lowering-and-interface
//! half and a `slangc` compile. The case that declines is listed with its reason. Nothing here runs the kernels, so no result is compared with the oracle's bytes.

use std::process::Command;

use fishstringer_slang_emit::Slang;
use unpopped::backend::{Backend, LowerError};
use unpopped::kernel::ParamKind;
use unpopped::kernel_interface::KernelInterface;
use unpopped::launch_cases::launch_cases;

/// `(case, part of the decline reason)`. `params_block_i32`: a struct parameter declines by name (unpopped 0.139).
const DECLINED: [(&str, &str); 1] = [("params_block_i32", "a struct parameter")];

#[test]
fn every_launch_case_lowers_with_the_interface_and_compiles() {
    let slangc = Command::new("slangc").arg("-v").output().is_ok();
    assert!(
        slangc || std::env::var_os("FISHSTRINGER_REQUIRE_SLANGC").is_none(),
        "FISHSTRINGER_REQUIRE_SLANGC is set but `slangc` could not be run"
    );
    let cases = launch_cases();
    assert!(!cases.is_empty());
    for (name, _) in DECLINED {
        assert!(cases.iter().any(|c| c.name == name), "no case `{name}`");
    }
    let mut failures = Vec::new();
    for case in &cases {
        let expected = DECLINED.iter().find(|(n, _)| *n == case.name);
        let g = match Slang.lower_kernel(&case.kernel) {
            Ok(g) if expected.is_none() => g,
            Ok(_) => {
                failures.push(format!("{}: lowers, but is listed as declined", case.name));
                continue;
            }
            Err(LowerError::UnsupportedKernel { detail })
                if expected.is_some_and(|(_, why)| detail.contains(why)) =>
            {
                continue;
            }
            Err(e) => {
                failures.push(format!("{}: declined: {e:?}", case.name));
                continue;
            }
        };
        let got = g.interface().expect("the emitter states an interface");
        let want = KernelInterface::of(&case.kernel);
        // The core-derived half must be the kernel's own; every buffer parameter gets one binding, in order.
        let bound: Vec<usize> = got.bindings.iter().map(|b| b.param).collect();
        let buffers: Vec<usize> = want
            .params
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p.kind, ParamKind::Buffer { .. }))
            .map(|(i, _)| i)
            .collect();
        if got.launch != want.launch || got.params != want.params || bound != buffers {
            failures.push(format!("{}: interface {got:?}\nwanted {want:?}", case.name));
        }
        if !slangc {
            continue;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let src = dir.path().join("k.slang");
        std::fs::write(&src, &g.source).expect("write");
        let out = Command::new("slangc")
            .arg(&src)
            .args([
                "-entry", &g.name, "-stage", "compute", "-target", "spirv", "-o",
            ])
            .arg(dir.path().join("k.spv"))
            .output()
            .expect("run slangc");
        if !out.status.success() {
            failures.push(format!(
                "{}: slangc:\n{}\n{}",
                case.name,
                String::from_utf8_lossy(&out.stderr),
                g.source
            ));
        }
    }
    if !slangc {
        eprintln!("compile half skipped: `slangc` not on PATH");
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
