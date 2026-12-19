#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for SexOS JavaScriptCore port, sex-libc blockers, sysroot deps, and Kaleidoscope wiring."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import webkit_port_gate as gate  # noqa: E402


class WebKitPortTests(unittest.TestCase):
    def test_sex_libc_webkit_blockers_present(self):
        gate.check_sex_libc()

    def test_webkit_deps_recipe_list(self):
        gate.check_webkit_deps_script()

    def test_no_fake_webkit_standin_present(self):
        gate.check_no_fake_webkit_standin()

    def test_ports_jsc_compiles_and_passes_smoke_without_wrpkru(self):
        gate.check_ports_jsc()

    def test_kaleidoscope_engine_wiring_present(self):
        gate.check_kaleidoscope_wiring(skip_cargo=True)

    def test_jsc_workflow_exists_and_uses_key_bytes(self):
        wf = ROOT / ".github/workflows/jsc.yml"
        self.assertTrue(wf.is_file())
        text = wf.read_text()
        self.assertIn("x86_64-sex-std.json", text)
        self.assertIn("ports/jsc/build_jsc.sh", text)
        self.assertIn("scripts/key_bytes.py", text)
        self.assertIn("SEXOS_JSC_LIB_DIR", text)

    def test_webkit_port_gate_cli_skip_cargo(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts/webkit_port_gate.py"), "--skip-cargo"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("[webkit.port.gate] PASS", r.stdout)

    def test_kaleidoscope_policy_rust_unit_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "webkit_policy_test"
            subprocess.run(
                [
                    "rustc", "--edition", "2021", "--test",
                    str(ROOT / "apps/web/src/webkit_policy.rs"),
                    "-o", str(bin_path),
                ],
                cwd=ROOT,
                check=True,
            )
            r = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            self.assertIn("5 passed; 0 failed", r.stdout)


if __name__ == "__main__":
    unittest.main()
