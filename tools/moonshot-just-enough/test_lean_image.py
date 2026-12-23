#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
"""Tests for the repo-level lean image target (scripts/lean_image.py)."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import closure as C  # noqa: E402
import lean_image as L  # noqa: E402


def built_names(folder: str) -> list[str]:
    text = (ROOT / "sexos_build_spec.toml").read_text()
    return sorted(set(re.findall(rf"iso_root/{folder}/([A-Za-z0-9_.-]+)", text)))


class LeanImageTarget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        root = base / "iso_root"
        for folder in ("servers", "apps", "programs", "firmware"):
            (root / folder).mkdir(parents=True)
            for name in built_names(folder):
                (root / folder / name).write_bytes((folder + "/" + name).encode())
        (root / "boot/limine").mkdir(parents=True)
        for name in ("limine-bios-cd.bin", "limine-uefi-cd.bin", "limine-bios.sys"):
            (root / "boot/limine" / name).write_bytes(b"limine")
        (root / "sexos-kernel").write_bytes(b"kernel")
        (root / "boot.img").write_bytes(b"original boot image")
        (root / "limine.cfg").write_text((ROOT / "limine.cfg").read_text())
        cls.root = root
        cls.old_cfg = (root / "limine.cfg").read_text()
        cls.check = base / "nvk_sexos_rayquery_check"
        cls.check.write_bytes(b"# the real check is a Mesa CI artifact\n")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "lean"

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, variant: str, *extra_args: str):
        # The boot image builder is exercised by make_boot_image's own consumers;
        # here only the wrapper/provenance path is under test.
        def fake_boot(out: Path) -> Path:
            p = out / "iso_root/boot.img"
            p.unlink(missing_ok=True)  # never write through a hard link into the input root
            p.write_bytes(b"composed lean boot image")
            return p

        with mock.patch.object(L, "rebuild_boot_image", side_effect=fake_boot):
            return L.main([variant, "--root", str(self.root), "--check", str(self.check),
                           "--out", str(self.out), "--no-iso", *extra_args])

    def test_e2_goes_through_the_lean_target_and_records_artifacts(self):
        self.assertEqual(self.invoke("e2"), 0)
        m = json.loads((self.out / "lean-image.json").read_text())
        self.assertEqual(m["variant"], "e2")
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 75)
        self.assertEqual(m["nvidia_entry"]["handoff_count"], 15)
        self.assertEqual(m["nvidia_entry"]["removed"],
                         ["denim", "cufflinks", "sexuvc", "saddle"])
        self.assertEqual(m["artifacts"]["boot_img"]["path"], "iso_root/boot.img")
        self.assertEqual(m["artifacts"]["boot_img"]["bytes"], 24)
        self.assertEqual(len(m["artifacts"]["boot_img"]["sha256"]), 64)
        # The normal build root is input only.
        self.assertEqual((self.root / "limine.cfg").read_text(), self.old_cfg)
        self.assertEqual((self.root / "boot.img").read_bytes(), b"original boot image")

    def test_e2e3_is_one_program_and_75_pds(self):
        self.assertEqual(self.invoke("e2e3"), 0)
        m = json.loads((self.out / "lean-image.json").read_text())
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 75)
        self.assertEqual(m["programs"], 1)
        self.assertEqual(m["e3_program_store_diet"], True)
        self.assertTrue((self.out / "iso_root/programs" / "nvk_sexos_rayquery_check").is_file())

    def test_e3_can_keep_remote_control_program(self):
        self.assertEqual(self.invoke("e2e3", "--keep-program", "tether"), 0)
        m = json.loads((self.out / "lean-image.json").read_text())
        self.assertEqual(m["programs"], 2)
        self.assertEqual(m["extra_programs"], ["tether"])
        self.assertTrue((self.out / "iso_root/programs/tether").is_file())

    def test_refuses_to_overwrite_existing_output(self):
        self.assertEqual(self.invoke("e1"), 0)
        r = L.main(["e1", "--root", str(self.root), "--check", str(self.check),
                    "--out", str(self.out), "--no-iso"])
        self.assertEqual(r, 2)

    def test_x17_release_exposes_local_image_and_prune(self):
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "tools/x17_release.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--image-dir", r.stdout)
        self.assertIn("--prune-bin", r.stdout)


if __name__ == "__main__":
    unittest.main()
