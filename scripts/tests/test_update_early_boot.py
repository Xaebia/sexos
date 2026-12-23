# SPDX-License-Identifier: GPL-3.0-only
"""Consistency tests for pre-Files early-boot counter, make_boot_image, update_gate, and OTA URLs."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class UpdateEarlyBootConsistency(unittest.TestCase):
    def test_make_boot_image_strips_stale_state_and_default_entry(self):
        mbi = load_mod("make_boot_image", "scripts/make_boot_image.py")
        sample = (
            "# SexOS boot menu\n"
            "# sexos-state version=3 candidate=4 current=b trial=pending prev=2 attempts=2\n"
            "DEFAULT_ENTRY=1\n"
            "TIMEOUT=1\n"
            ":SexOS\n"
            "    KERNEL_PATH=boot:///sexos-kernel\n"
            "    MODULE_PATH=boot:///boot.img\n"
        )
        cfg = mbi.installed_cfg(sample, wifi=False, sof=False, fonts=False)
        self.assertNotIn("# sexos-state ", cfg)
        self.assertNotIn("DEFAULT_ENTRY=", cfg)
        self.assertNotIn("boot:///boot.img", cfg)
        self.assertIn("KERNEL_PATH=boot:///sexos-kernel", cfg)

    def test_update_gate_checks_early_attempts_counter(self):
        gate = (ROOT / "scripts/update_gate.py").read_text()
        self.assertIn("st['attempts']", gate)
        self.assertIn("('b','pending','2','2','1')", gate)

    def test_signed_updates_doc_uses_xaebia_repo(self):
        doc = (ROOT / "docs/handoff/SIGNED_UPDATES_2026_11_10.md").read_text()
        self.assertIn("https://github.com/Xaebia/sexos/releases/latest/download/", doc)
        self.assertNotIn("xirtus/sexos", doc)
        self.assertIn("attempts=2", doc)


if __name__ == "__main__":
    unittest.main()
