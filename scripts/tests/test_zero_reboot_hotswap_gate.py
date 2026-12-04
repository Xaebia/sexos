#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Wave 44 Zero-Reboot Live Hotswap & Fast-IPC Unified Gate Suite.

Fast (<1s) unittest suite enforcing Waves 40-43 structural & policy invariants
on the live repository:
  1. `crates/sex-hotswap/src/lib.rs` exports all 11 modules (`sxsx_capsule`,
     `quiesce_coordinator`, `sxkc_kernel_capsule`, `kernel_handoff_plan`,
     `shadow_canary`, `iommu_dma_preserve`, `time_travel_snapshot`,
     `live_filter_graft`, `x9_server_migrate`, `per_app_virtual_view`,
     `shadow_ab_driver`) and enforces `#![forbid(unsafe_code)]` + `no_std`.
  2. All 11 `crates/sex-hotswap/src/*.rs` module files exist, are non-empty,
     and contain zero `unsafe` constructs.
  3. `crates/sex-ipc-fast/src/lib.rs` exports all 9 modules (`direct_switch_ipc`,
     `io_uring_ipc_ring`, `pe_core_scheduler`, `per_core_slab_cap`,
     `adaptive_poll_dma`, `zc_pipe_splice`, `tlb_shootdown_batch`,
     `rt_deadline_guard`, `capability_membrane`) and enforces
     `#![forbid(unsafe_code)]` + `no_std`.
  4. All 9 `crates/sex-ipc-fast/src/*.rs` module files exist, are non-empty,
     and contain zero `unsafe` constructs.
  5. All 11 server `hotswap_state.rs` capsules (`sexdisplay`, `sexnet`,
     `sexfiles`, `sexbell`, `silk-shell`, `collar`, `sexdrive`, `sexusb`,
     `sexinput`, `sexacpi`, `cufflinks`) exist, are non-empty, and enforce
     `#![forbid(unsafe_code)]` with zero `unsafe` constructs.
  6. Live-update orchestrator & UI modules
     (`servers/patchwork/src/live_update_orchestrator.rs`,
     `apps/settings/src/hotswap_dashboard.rs`,
     `apps/spindle/src/live_inspector_ui.rs`,
     `servers/silk-shell/src/live_migration_hud.rs`) exist, enforce
     `#![forbid(unsafe_code)]`, and pass canonical SexOS terminology checks
     (zero forbidden UI strings `sudo`, `uid 0`, `hotwire`, `inject` in
     user-facing UI lines).
  7. E2E proof suites (`tests/e2e_zero_reboot_hotswap.rs`,
     `tests/e2e_w41_live_kernel_hotswap.rs`,
     `tests/e2e_w42_ipc_fast_invariants.rs`) exist, are non-empty, contain
     `>= 10` `#[test]` functions each, and enforce `#![forbid(unsafe_code)]`.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]

SEX_HOTSWAP_LIB = "crates/sex-hotswap/src/lib.rs"
SEX_HOTSWAP_MODULES: Tuple[str, ...] = (
    "sxsx_capsule",
    "quiesce_coordinator",
    "sxkc_kernel_capsule",
    "kernel_handoff_plan",
    "shadow_canary",
    "iommu_dma_preserve",
    "time_travel_snapshot",
    "live_filter_graft",
    "x9_server_migrate",
    "per_app_virtual_view",
    "shadow_ab_driver",
)

SEX_IPC_FAST_LIB = "crates/sex-ipc-fast/src/lib.rs"
SEX_IPC_FAST_MODULES: Tuple[str, ...] = (
    "direct_switch_ipc",
    "io_uring_ipc_ring",
    "pe_core_scheduler",
    "per_core_slab_cap",
    "adaptive_poll_dma",
    "zc_pipe_splice",
    "tlb_shootdown_batch",
    "rt_deadline_guard",
    "capability_membrane",
)

HOTSWAP_SERVERS: Tuple[str, ...] = (
    "sexdisplay",
    "sexnet",
    "sexfiles",
    "sexbell",
    "silk-shell",
    "collar",
    "sexdrive",
    "sexusb",
    "sexinput",
    "sexacpi",
    "cufflinks",
)

ORCHESTRATOR_AND_UI_FILES: Tuple[str, ...] = (
    "servers/patchwork/src/live_update_orchestrator.rs",
    "apps/settings/src/hotswap_dashboard.rs",
    "apps/spindle/src/live_inspector_ui.rs",
    "servers/silk-shell/src/live_migration_hud.rs",
)

RUNTIME_TERMINOLOGY_AUDIT_UI_FILES: Tuple[str, ...] = (
    "apps/settings/src/hotswap_dashboard.rs",
    "apps/spindle/src/live_inspector_ui.rs",
    "servers/silk-shell/src/live_migration_hud.rs",
)

E2E_SUITES: Tuple[str, ...] = (
    "tests/e2e_zero_reboot_hotswap.rs",
    "tests/e2e_w41_live_kernel_hotswap.rs",
    "tests/e2e_w42_ipc_fast_invariants.rs",
)
MIN_TESTS_PER_E2E_SUITE = 10

FORBID_UNSAFE_RE = re.compile(r"^\s*#!\[forbid\(\s*unsafe_code\s*\)\]", re.M)
NO_STD_RE = re.compile(
    r"^\s*#!\[(?:no_std|cfg_attr\([^]]*,\s*no_std\s*\))\]", re.M
)
UNSAFE_CONSTRUCT_RE = re.compile(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b)")
TEST_ATTR_RE = re.compile(r"^\s*#\[test\]", re.M)

# Constant definitions inside UI files that hold the forbidden-term blocklist
# used by their own runtime canonical terminology audits.
FORBIDDEN_BLOCKLIST_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+FORBIDDEN[A-Z0-9_]*\s*:\s*\[\s*&str\s*;\s*\d+\s*\]\s*="
)

FORBIDDEN_UI_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sudo", re.compile(r"\bsudo\b", re.IGNORECASE)),
    ("uid 0", re.compile(r"\buid\s*0\b", re.IGNORECASE)),
    ("hotwire", re.compile(r"\bhotwir(?:e|ed|ing)\b", re.IGNORECASE)),
    ("inject", re.compile(r"\binject(?:ed|ing|ion|s)?\b", re.IGNORECASE)),
)


def _strip_line_comments(source_text: str) -> str:
    return "\n".join(
        line for line in source_text.splitlines() if not line.lstrip().startswith("//")
    )


def strip_cfg_test_sections(source: str) -> str:
    """Return production Rust source with `#[cfg(test)]` modules removed."""
    lines = source.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("#[cfg(test)]"):
            brace_depth = 0
            seen_brace = False
            while i < n:
                line = lines[i]
                for ch in line:
                    if ch == "{":
                        brace_depth += 1
                        seen_brace = True
                    elif ch == "}":
                        brace_depth -= 1
                i += 1
                if seen_brace and brace_depth <= 0:
                    break
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def extract_string_literals_by_line(source: str) -> List[Tuple[int, str, str]]:
    """Extract `(line_no, raw_line, literal_text)` for Rust string literals,
    ignoring `//` line comments and `/* ... */` block comments."""
    raw_lines = source.splitlines()
    results: List[Tuple[int, str, str]] = []
    i = 0
    n = len(source)
    line_no = 1
    while i < n:
        ch = source[i]
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i)
            if nl == -1:
                break
            i = nl
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            if end == -1:
                break
            line_no += source[i : end + 2].count("\n")
            i = end + 2
            continue
        raw_match = re.match(r'b?r(#*)"', source[i:])
        if raw_match:
            hashes = raw_match.group(1)
            start_line = line_no
            content_start = i + raw_match.end()
            closing = '"' + hashes
            end = source.find(closing, content_start)
            if end == -1:
                break
            lit = source[content_start:end]
            raw_line = raw_lines[start_line - 1] if 1 <= start_line <= len(raw_lines) else ""
            results.append((start_line, raw_line, lit))
            line_no += source[i : end + len(closing)].count("\n")
            i = end + len(closing)
            continue
        if ch == '"' or (ch == "b" and i + 1 < n and source[i + 1] == '"'):
            start_line = line_no
            if ch == "b":
                i += 1
            i += 1
            buf: List[str] = []
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 < n:
                        buf.append(source[i : i + 2])
                        if source[i + 1] == "\n":
                            line_no += 1
                        i += 2
                        continue
                if c == '"':
                    i += 1
                    break
                if c == "\n":
                    line_no += 1
                buf.append(c)
                i += 1
            raw_line = raw_lines[start_line - 1] if 1 <= start_line <= len(raw_lines) else ""
            results.append((start_line, raw_line, "".join(buf)))
            continue
        i += 1
    return results


def check_forbid_unsafe_code(source_text: str) -> Tuple[bool, List[str]]:
    """Verify `#![forbid(unsafe_code)]` is present as real code and no `unsafe` constructs appear."""
    code_only = _strip_line_comments(source_text)
    errors: List[str] = []
    if not FORBID_UNSAFE_RE.search(code_only):
        errors.append("missing `#![forbid(unsafe_code)]` crate/module attribute")
    match = UNSAFE_CONSTRUCT_RE.search(code_only)
    if match:
        errors.append(f"found forbidden unsafe construct: {match.group(0)!r}")
    return (len(errors) == 0, errors)


def check_zero_unsafe_constructs(source_text: str) -> Tuple[bool, List[str]]:
    """Verify no `unsafe` block, fn, impl, or trait appears in non-comment Rust code."""
    code_only = _strip_line_comments(source_text)
    match = UNSAFE_CONSTRUCT_RE.search(code_only)
    if match:
        return (False, [f"found forbidden unsafe construct: {match.group(0)!r}"])
    return (True, [])


def check_no_std_attribute(source_text: str) -> Tuple[bool, List[str]]:
    """Verify `#![no_std]` or `#![cfg_attr(..., no_std)]` is declared as real code."""
    code_only = _strip_line_comments(source_text)
    if not NO_STD_RE.search(code_only):
        return (False, ["missing `#![no_std]` or `#![cfg_attr(not(test), no_std)]` attribute"])
    return (True, [])


def check_exported_modules(
    source_text: str, expected_modules: Sequence[str]
) -> Tuple[bool, List[str]]:
    """Verify every expected module is exported via `pub mod <name>;`."""
    code_only = _strip_line_comments(source_text)
    missing: List[str] = []
    for mod_name in expected_modules:
        decl_re = re.compile(rf"^\s*pub\s+mod\s+{re.escape(mod_name)}\s*;", re.M)
        if not decl_re.search(code_only):
            missing.append(mod_name)
    return (len(missing) == 0, missing)


def check_canonical_ui_terminology(source_text: str, rel_path: str) -> Tuple[bool, List[str]]:
    """Verify production user-facing UI string literals contain zero forbidden terms
    (`sudo`, `uid 0`, `hotwire`, `inject`)."""
    prod = strip_cfg_test_sections(source_text)
    violations: List[str] = []
    for line_no, raw_line, literal in extract_string_literals_by_line(prod):
        if FORBIDDEN_BLOCKLIST_DECL_RE.match(raw_line):
            continue
        for label, pattern in FORBIDDEN_UI_PATTERNS:
            if pattern.search(literal):
                violations.append(
                    f"{rel_path}:{line_no}: forbidden UI term `{label}` in literal {literal!r}"
                )
    return (len(violations) == 0, violations)


class TestZeroRebootHotswapGate(unittest.TestCase):
    def test_sex_hotswap_lib_exports_all_11_modules(self) -> None:
        """crates/sex-hotswap/src/lib.rs must publicly export all 11 Wave 40-43 modules."""
        self.assertEqual(len(SEX_HOTSWAP_MODULES), 11)
        lib_path = ROOT / SEX_HOTSWAP_LIB
        self.assertTrue(lib_path.is_file(), f"Missing {SEX_HOTSWAP_LIB}")
        self.assertGreater(lib_path.stat().st_size, 0, f"Empty {SEX_HOTSWAP_LIB}")

        lib_text = lib_path.read_text(encoding="utf-8")
        ok, missing = check_exported_modules(lib_text, SEX_HOTSWAP_MODULES)
        self.assertTrue(
            ok,
            f"{SEX_HOTSWAP_LIB} missing `pub mod` exports: {missing}",
        )

    def test_sex_hotswap_lib_forbids_unsafe_and_enforces_no_std(self) -> None:
        """crates/sex-hotswap/src/lib.rs must enforce #![forbid(unsafe_code)] and no_std."""
        lib_text = (ROOT / SEX_HOTSWAP_LIB).read_text(encoding="utf-8")
        ok_unsafe, errs_unsafe = check_forbid_unsafe_code(lib_text)
        self.assertTrue(ok_unsafe, f"{SEX_HOTSWAP_LIB}: {errs_unsafe}")

        ok_nostd, errs_nostd = check_no_std_attribute(lib_text)
        self.assertTrue(ok_nostd, f"{SEX_HOTSWAP_LIB}: {errs_nostd}")

    def test_sex_hotswap_all_11_module_files_exist_and_zero_unsafe(self) -> None:
        """All 11 crates/sex-hotswap/src/*.rs module files must exist, be non-empty, and have zero unsafe constructs."""
        failures: List[str] = []
        for mod_name in SEX_HOTSWAP_MODULES:
            rel = f"crates/sex-hotswap/src/{mod_name}.rs"
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing sex-hotswap module file: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty sex-hotswap module file: {rel}")
            ok, errs = check_zero_unsafe_constructs(path.read_text(encoding="utf-8"))
            if not ok:
                failures.extend(f"{rel}: {err}" for err in errs)
        self.assertEqual(failures, [], "sex-hotswap unsafe violations:\n" + "\n".join(failures))

    def test_sex_ipc_fast_lib_exports_all_9_modules(self) -> None:
        """crates/sex-ipc-fast/src/lib.rs must publicly export all 9 Wave 42-43 modules."""
        self.assertEqual(len(SEX_IPC_FAST_MODULES), 9)
        lib_path = ROOT / SEX_IPC_FAST_LIB
        self.assertTrue(lib_path.is_file(), f"Missing {SEX_IPC_FAST_LIB}")
        self.assertGreater(lib_path.stat().st_size, 0, f"Empty {SEX_IPC_FAST_LIB}")

        lib_text = lib_path.read_text(encoding="utf-8")
        ok, missing = check_exported_modules(lib_text, SEX_IPC_FAST_MODULES)
        self.assertTrue(
            ok,
            f"{SEX_IPC_FAST_LIB} missing `pub mod` exports: {missing}",
        )

    def test_sex_ipc_fast_lib_forbids_unsafe_and_enforces_no_std(self) -> None:
        """crates/sex-ipc-fast/src/lib.rs must enforce #![forbid(unsafe_code)] and no_std."""
        lib_text = (ROOT / SEX_IPC_FAST_LIB).read_text(encoding="utf-8")
        ok_unsafe, errs_unsafe = check_forbid_unsafe_code(lib_text)
        self.assertTrue(ok_unsafe, f"{SEX_IPC_FAST_LIB}: {errs_unsafe}")

        ok_nostd, errs_nostd = check_no_std_attribute(lib_text)
        self.assertTrue(ok_nostd, f"{SEX_IPC_FAST_LIB}: {errs_nostd}")

    def test_sex_ipc_fast_all_9_module_files_exist_and_zero_unsafe(self) -> None:
        """All 9 crates/sex-ipc-fast/src/*.rs module files must exist, be non-empty, and have zero unsafe constructs."""
        failures: List[str] = []
        for mod_name in SEX_IPC_FAST_MODULES:
            rel = f"crates/sex-ipc-fast/src/{mod_name}.rs"
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing sex-ipc-fast module file: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty sex-ipc-fast module file: {rel}")
            ok, errs = check_zero_unsafe_constructs(path.read_text(encoding="utf-8"))
            if not ok:
                failures.extend(f"{rel}: {err}" for err in errs)
        self.assertEqual(failures, [], "sex-ipc-fast unsafe violations:\n" + "\n".join(failures))

    def test_all_11_server_hotswap_capsules_exist_and_forbid_unsafe(self) -> None:
        """All 11 server hotswap_state.rs capsules must exist, be non-empty, and enforce #![forbid(unsafe_code)]."""
        self.assertEqual(len(HOTSWAP_SERVERS), 11)
        failures: List[str] = []
        for server in HOTSWAP_SERVERS:
            rel = f"servers/{server}/src/hotswap_state.rs"
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing server hotswap capsule: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty server hotswap capsule: {rel}")
            ok, errs = check_forbid_unsafe_code(path.read_text(encoding="utf-8"))
            if not ok:
                failures.extend(f"{rel}: {err}" for err in errs)
        self.assertEqual(
            failures,
            [],
            "Server hotswap_state.rs unsafe-code violations:\n" + "\n".join(failures),
        )

    def test_orchestrator_and_ui_modules_exist_and_forbid_unsafe(self) -> None:
        """Live-update orchestrator and all 3 hotswap/inspector/HUD UI modules must exist and forbid unsafe_code."""
        self.assertEqual(len(ORCHESTRATOR_AND_UI_FILES), 4)
        failures: List[str] = []
        for rel in ORCHESTRATOR_AND_UI_FILES:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing orchestrator/UI module: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty orchestrator/UI module: {rel}")
            ok, errs = check_forbid_unsafe_code(path.read_text(encoding="utf-8"))
            if not ok:
                failures.extend(f"{rel}: {err}" for err in errs)
        self.assertEqual(
            failures,
            [],
            "Orchestrator/UI unsafe-code violations:\n" + "\n".join(failures),
        )

    def test_orchestrator_and_ui_canonical_sexos_terminology(self) -> None:
        """Orchestrator and UI modules must contain zero forbidden UI strings (sudo, uid 0, hotwire, inject) in production UI lines."""
        violations: List[str] = []
        for rel in ORCHESTRATOR_AND_UI_FILES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            ok, errs = check_canonical_ui_terminology(text, rel)
            if not ok:
                violations.extend(errs)
        self.assertEqual(
            violations,
            [],
            "Canonical SexOS terminology violations:\n" + "\n".join(violations),
        )

        # Each of the 3 UI surfaces must also retain its runtime canonical terminology audit hook.
        for rel in RUNTIME_TERMINOLOGY_AUDIT_UI_FILES:
            prod = strip_cfg_test_sections((ROOT / rel).read_text(encoding="utf-8"))
            self.assertIn(
                "audit_canonical_terminology",
                prod,
                f"{rel} missing runtime canonical terminology audit hook",
            )

    def test_e2e_hotswap_and_ipc_fast_suites_exist_and_forbid_unsafe(self) -> None:
        """All 3 Wave 40-42 E2E suites must exist, have >= 10 #[test] cases each, and enforce #![forbid(unsafe_code)]."""
        self.assertEqual(len(E2E_SUITES), 3)
        failures: List[str] = []
        for rel in E2E_SUITES:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing E2E suite: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty E2E suite: {rel}")
            text = path.read_text(encoding="utf-8")
            test_count = len(TEST_ATTR_RE.findall(text))
            self.assertGreaterEqual(
                test_count,
                MIN_TESTS_PER_E2E_SUITE,
                f"{rel} expected >= {MIN_TESTS_PER_E2E_SUITE} #[test] functions, got {test_count}",
            )
            ok, errs = check_forbid_unsafe_code(text)
            if not ok:
                failures.extend(f"{rel}: {err}" for err in errs)
        self.assertEqual(
            failures,
            [],
            "E2E suite unsafe-code violations:\n" + "\n".join(failures),
        )

    def test_helper_validators_reject_regressions(self) -> None:
        """Self-check: unsafe, no_std, module-export, and canonical-terminology validators catch regressions."""
        ok_clean, errs_clean = check_forbid_unsafe_code(
            "#![forbid(unsafe_code)]\npub fn ok() -> u32 { 42 }\n"
        )
        self.assertTrue(ok_clean)
        self.assertEqual(errs_clean, [])

        ok_no_attr, _ = check_forbid_unsafe_code("//! #![forbid(unsafe_code)]\npub fn f() {}\n")
        self.assertFalse(ok_no_attr)

        ok_unsafe, _ = check_forbid_unsafe_code(
            "#![forbid(unsafe_code)]\npub fn bad() { unsafe {} }\n"
        )
        self.assertFalse(ok_unsafe)

        self.assertTrue(check_no_std_attribute("#![no_std]\n")[0])
        self.assertTrue(check_no_std_attribute("#![cfg_attr(not(test), no_std)]\n")[0])
        self.assertFalse(check_no_std_attribute("//! #![no_std]\npub fn f() {}\n")[0])

        ok_mods, missing = check_exported_modules("pub mod alpha;\npub mod beta;\n", ("alpha", "beta"))
        self.assertTrue(ok_mods)
        self.assertEqual(missing, [])

        ok_mods_bad, missing_bad = check_exported_modules("mod alpha;\n", ("alpha", "beta"))
        self.assertFalse(ok_mods_bad)
        self.assertEqual(missing_bad, ["alpha", "beta"])

        ok_ui_good, errs_ui_good = check_canonical_ui_terminology(
            'const FORBIDDEN: [&str; 4] = ["sudo", "uid 0", "hotwire", "inject"];\n'
            'pub const TITLE: &str = "Live Hotswap & Graft Inspector";\n'
            '#[cfg(test)]\nmod tests { fn t() { let _ = "sudo hotwire"; } }\n',
            "synthetic.rs",
        )
        self.assertTrue(ok_ui_good, f"Unexpected violations: {errs_ui_good}")

        for bad_word in ("sudo", "UID 0", "hotwire", "inject"):
            ok_ui_bad, errs_ui_bad = check_canonical_ui_terminology(
                f'pub const LABEL: &str = "Run {bad_word} action";\n',
                "synthetic.rs",
            )
            self.assertFalse(ok_ui_bad, f"Expected validator to reject {bad_word!r}")
            self.assertTrue(errs_ui_bad)


if __name__ == "__main__":
    unittest.main()
