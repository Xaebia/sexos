#!/usr/bin/env python3
"""Unit tests for scripts/mw2_pr_readiness_audit.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import mw2_pr_readiness_audit as audit  # noqa: E402


CLEAN_CARGO_TOML = """\
[package]
name = "sex-sample-policy"
version = "0.1.0"
edition = "2021"

[dependencies]
"""

CLEAN_LIB_RS = """\
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

/// Policy decision for power rails.
/// Note: comments may mention f32, f64, sudo, uid 0, hotwire, inject safely.
pub fn clamp_millivolts(mv: u32, max_mv: u32) -> u32 {
    let buf32: u32 = 0xf32;
    let _ = buf32;
    if mv > max_mv {
        max_mv
    } else {
        mv
    }
}

pub fn status_label(ok: bool) -> &'static str {
    if ok {
        "policy active"
    } else {
        "policy clamped"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamp_within_bounds() {
        let _test_float: f64 = 1.5;
        let _test_str = "sudo uid 0 hotwire inject";
        assert_eq!(clamp_millivolts(900, 1100), 900);
    }

    #[test]
    fn test_clamp_exceeds_bounds() {
        assert_eq!(clamp_millivolts(1300, 1100), 1100);
        assert_eq!(status_label(true), "policy active");
    }
}
"""


def write_crate(
    root: Path,
    *,
    cargo_toml: str | None = CLEAN_CARGO_TOML,
    lib_rs: str | None = CLEAN_LIB_RS,
    extra_files: dict[str, str] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if cargo_toml is not None:
        (root / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    if lib_rs is not None:
        (root / "src").mkdir(parents=True, exist_ok=True)
        (root / "src" / "lib.rs").write_text(lib_rs, encoding="utf-8")
    if extra_files:
        for rel, content in extra_files.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    return root


class TestMw2PrReadinessAudit(unittest.TestCase):
    def test_clean_crate_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-sample-policy")
            res = audit.audit_crate(crate_dir)
            self.assertTrue(res.passed, msg=f"unexpected findings: {res.all_findings}")
            self.assertTrue(res.cargo_toml_ok)
            self.assertEqual(res.crate_name, "sex-sample-policy")
            self.assertEqual(res.dependencies, [])
            self.assertEqual(res.external_dependencies, [])
            self.assertTrue(res.has_no_std)
            self.assertTrue(res.has_forbid_unsafe)
            self.assertEqual(res.float_findings, [])
            self.assertEqual(res.terminology_findings, [])

    def test_unconditional_no_std_passes(self) -> None:
        lib_rs = (
            "#![no_std]\n"
            "#![forbid(unsafe_code)]\n"
            "pub const VERSION: u32 = 1;\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-nostd", lib_rs=lib_rs)
            res = audit.audit_crate(crate_dir)
            self.assertTrue(res.passed)
            self.assertTrue(res.has_no_std)
            self.assertTrue(res.has_forbid_unsafe)

    def test_missing_no_std_fails_even_when_commented(self) -> None:
        lib_rs = (
            "// #![no_std]\n"
            "/* #![cfg_attr(not(test), no_std)] */\n"
            "#![forbid(unsafe_code)]\n"
            "pub fn ok() -> u32 { 42 }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-no-nostd", lib_rs=lib_rs)
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            self.assertFalse(res.has_no_std)
            self.assertTrue(res.has_forbid_unsafe)
            checks = {f.check for f in res.other_findings}
            self.assertIn("no_std", checks)

    def test_missing_forbid_unsafe_fails(self) -> None:
        lib_rs = (
            "#![no_std]\n"
            "// #![forbid(unsafe_code)]\n"
            "pub fn ok() -> u32 { 7 }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-no-forbid", lib_rs=lib_rs)
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            self.assertTrue(res.has_no_std)
            self.assertFalse(res.has_forbid_unsafe)
            checks = {f.check for f in res.other_findings}
            self.assertIn("forbid_unsafe", checks)

    def test_forbidden_external_dependencies_detected(self) -> None:
        cargo_toml = """\
[package]
name = "sex-bad-deps"
version = "0.1.0"
edition = "2021"

[dependencies]
serde = "1.0"
local-helper = { path = "../local-helper" }
"""
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-bad-deps", cargo_toml=cargo_toml)
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            self.assertEqual(res.dependencies, ["serde", "local-helper"])
            self.assertEqual(res.external_dependencies, ["serde"])

            # Allowing serde explicitly lets it pass
            res_allowed = audit.audit_crate(crate_dir, allow_deps=["serde"])
            self.assertTrue(res_allowed.passed)
            self.assertEqual(res_allowed.external_dependencies, [])

            # forbid_all_deps flags even local path deps
            res_strict = audit.audit_crate(crate_dir, forbid_all_deps=True)
            self.assertFalse(res_strict.passed)
            self.assertEqual(res_strict.external_dependencies, ["serde", "local-helper"])

    def test_float_leak_detection_in_non_test_code(self) -> None:
        lib_rs = """\
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub fn bad_ratio(a: f32) -> f64 {
    let scaled = 2.0f32;
    let _ = (a, scaled);
    1_f64
}

pub fn safe_string_mention() -> &'static str {
    "f32 and f64 in docs string are ignored"
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-float-leak", lib_rs=lib_rs)
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            # Lines 4 (f32, f64), 5 (2.0f32), 7 (1_f64); line 11 string ignored
            self.assertEqual(len(res.float_findings), 3)
            lines = [f.line for f in res.float_findings]
            self.assertEqual(lines, [4, 5, 7])

    def test_forbidden_ui_terms_detected_in_non_test_strings(self) -> None:
        lib_rs = """\
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

// Comments mentioning sudo, uid 0, hotwire, inject are allowed.
pub const MSG_A: &str = "Run with sudo to continue";
pub const MSG_B: &str = "Requires UID 0 privilege";
pub const MSG_C: &str = r#"Attempted to hotwire bus"#;
pub const MSG_D: &str = "Cannot Inject payload";
pub const MSG_OK: &str = "Grant capability via supervisor";

#[cfg(test)]
mod tests {
    #[test]
    fn allow_in_tests() {
        let _ = "sudo uid 0 hotwire inject";
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-bad-terms", lib_rs=lib_rs)
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            self.assertEqual(len(res.terminology_findings), 4)
            messages = " ".join(f.message for f in res.terminology_findings)
            for term in ("'sudo'", "'uid 0'", "'hotwire'", "'inject'"):
                self.assertIn(term, messages)

    def test_submodule_violations_are_scanned(self) -> None:
        lib_rs = """\
#![no_std]
#![forbid(unsafe_code)]
pub mod sub;
"""
        sub_rs = """\
pub fn leaked_float(x: f32) -> f32 { x }
pub const BAD_UI: &str = "please sudo";
"""
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(
                Path(tmp) / "sex-submod",
                lib_rs=lib_rs,
                extra_files={"src/sub.rs": sub_rs},
            )
            res = audit.audit_crate(crate_dir)
            self.assertFalse(res.passed)
            self.assertEqual(len(res.float_findings), 1)
            self.assertEqual(res.float_findings[0].file, "src/sub.rs")
            self.assertEqual(len(res.terminology_findings), 1)
            self.assertEqual(res.terminology_findings[0].file, "src/sub.rs")

    def test_run_rustc_clean_crate_compiles_and_passes_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            crate_dir = write_crate(Path(tmp) / "sex-rustc-ok")
            res = audit.audit_crate(crate_dir, run_rustc=True)
            self.assertTrue(res.passed, msg=f"findings={res.all_findings}, rustc={res.rustc}")
            self.assertTrue(res.rustc.enabled)
            self.assertTrue(res.rustc.lib_ok)
            self.assertTrue(res.rustc.test_compile_ok)
            self.assertTrue(res.rustc.test_run_ok)
            self.assertEqual(res.rustc.tests_passed, 2)
            self.assertEqual(res.rustc.tests_failed, 0)

    def test_run_rustc_detects_warning_and_failing_test(self) -> None:
        lib_with_warning = """\
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub fn unused_var() -> u32 {
    let unused = 123u32;
    42
}
"""
        lib_with_failing_test = """\
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub fn add(a: u32, b: u32) -> u32 { a + b }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes() {
        assert_eq!(add(1, 2), 3);
    }

    #[test]
    fn fails() {
        assert_eq!(add(1, 2), 99);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            warn_dir = write_crate(Path(tmp) / "sex-warn", lib_rs=lib_with_warning)
            res_warn = audit.audit_crate(warn_dir, run_rustc=True)
            self.assertFalse(res_warn.passed)
            self.assertFalse(res_warn.rustc.lib_ok)

            fail_dir = write_crate(Path(tmp) / "sex-fail-test", lib_rs=lib_with_failing_test)
            res_fail = audit.audit_crate(fail_dir, run_rustc=True)
            self.assertFalse(res_fail.passed)
            self.assertTrue(res_fail.rustc.lib_ok)
            self.assertTrue(res_fail.rustc.test_compile_ok)
            self.assertFalse(res_fail.rustc.test_run_ok)
            self.assertEqual(res_fail.rustc.tests_passed, 1)
            self.assertEqual(res_fail.rustc.tests_failed, 1)

    def test_markdown_and_json_cli_output_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good_dir = write_crate(Path(tmp) / "sex-good")
            bad_dir = write_crate(
                Path(tmp) / "sex-bad",
                lib_rs="#![no_std]\npub const BAD: &str = \"hotwire\";\n",
            )

            # Markdown pass -> exit 0
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit.main([str(good_dir)])
            self.assertEqual(rc, 0)
            md_out = buf.getvalue()
            self.assertIn("MW2 PR Readiness Audit: PASS (1/1 crates clean)", md_out)
            self.assertIn("`sex-sample-policy`", md_out)
            self.assertIn("**PASS**", md_out)

            # JSON mixed (1 pass, 1 fail) -> exit 1
            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_fail = audit.main(["--json", str(good_dir), str(bad_dir)])
            self.assertEqual(rc_fail, 1)
            payload = json.loads(buf_json.getvalue())
            self.assertFalse(payload["passed"])
            self.assertEqual(payload["total_crates"], 2)
            self.assertEqual(payload["passed_crates"], 1)
            self.assertEqual(payload["failed_crates"], 1)
            self.assertTrue(payload["crates"][0]["passed"])
            self.assertFalse(payload["crates"][1]["passed"])
            self.assertFalse(payload["crates"][1]["has_forbid_unsafe"])
            self.assertEqual(len(payload["crates"][1]["terminology_findings"]), 1)

            # Markdown with findings section on failure -> exit 1
            buf_md_fail = io.StringIO()
            with redirect_stdout(buf_md_fail):
                rc_md_fail = audit.main(["--format", "markdown", str(bad_dir)])
            self.assertEqual(rc_md_fail, 1)
            md_fail_out = buf_md_fail.getvalue()
            self.assertIn("MW2 PR Readiness Audit: FAIL (0/1 crates clean)", md_fail_out)
            self.assertIn("### Findings", md_fail_out)
            self.assertIn("hotwire", md_fail_out)


if __name__ == "__main__":
    unittest.main()
