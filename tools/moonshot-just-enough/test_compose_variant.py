#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
"""Tests for compose_variant.py: E1 control, E2 (NVIDIA entry minus 4 drivers), E3 (store diet).

Run:  python3 -m unittest discover -s tools/moonshot-just-enough -v
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import closure as C  # noqa: E402
import compose_variant as V  # noqa: E402

ROOT = C.DEFAULT_ROOT


def built_names(folder: str) -> list[str]:
    text = (ROOT / "sexos_build_spec.toml").read_text()
    return sorted(set(re.findall(rf"iso_root/{folder}/([A-Za-z0-9_.-]+)", text)))


def entries(cfg: str) -> dict[str, list[str]]:
    out, cur = {}, None
    for line in cfg.splitlines():
        if line.startswith(":"):
            cur = line[1:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return out


class ComposeVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp0 = tempfile.TemporaryDirectory()
        base = Path(cls.tmp0.name)
        r = base / "iso_root"
        for folder in ("servers", "apps", "programs", "firmware"):
            (r / folder).mkdir(parents=True)
            for n in built_names(folder):
                (r / folder / n).write_bytes((folder + "/" + n).encode())
        (r / "boot/limine").mkdir(parents=True)
        for n in ("limine-bios-cd.bin", "limine-uefi-cd.bin", "limine-bios.sys"):
            (r / "boot/limine" / n).write_bytes(b"limine")
        (r / "sexos-kernel").write_bytes(b"kernel")
        (r / "boot.img").write_bytes(b"boot image")
        (r / "limine.cfg").write_text((ROOT / "limine.cfg").read_text())
        cls.root = r
        cls.orig_cfg = (r / "limine.cfg").read_text()
        cls.check_bytes = b"# not the real check; the real one is a Mesa CI artifact\n"
        cls.check = base / "nvk_sexos_rayquery_check"
        cls.check.write_bytes(cls.check_bytes)
        cls.orig_program_bytes = sum(p.stat().st_size for p in (r / "programs").iterdir())
        cls.orig_payload = sum(p.stat().st_size for p in cls.root.rglob("*") if p.is_file())

    @classmethod
    def tearDownClass(cls):
        cls.tmp0.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def compose(self, variant):
        out = self.base / variant
        m = V.compose(ROOT, self.root, out, variant, self.check)
        return m, out, out / "iso_root"

    # -- helpers / model ------------------------------------------------

    def test_drop_nvidia_optional_is_surgical(self):
        new, removed = V.drop_nvidia_optional(self.orig_cfg)
        self.assertEqual(removed, ["denim", "cufflinks", "sexuvc", "saddle"])
        before, after = entries(self.orig_cfg), entries(new)
        self.assertEqual(list(before), list(after))
        for title in before:
            if title == V.NVIDIA_ENTRY:
                got = [l for l in after[title] if 'MODULE_PATH=boot:///servers/' in l]
                want = [l for l in before[title] if 'MODULE_PATH=boot:///servers/' in l
                        and not l.strip().endswith(tuple("/" + n for n in V.DROPPED_MODULES))]
                self.assertEqual(got, want)
                self.assertEqual(len(before[title]) - len(after[title]), 4)
            else:
                self.assertEqual(after[title], before[title], title)

    def test_drop_nvidia_optional_refuses_a_second_edit(self):
        once, _ = V.drop_nvidia_optional(self.orig_cfg)
        with self.assertRaisesRegex(ValueError, "no MODULE_PATH line"):
            V.drop_nvidia_optional(once)

    # -- E1 -------------------------------------------------------------

    def test_e1_is_the_control_image(self):
        m, out, iso = self.compose("e1")
        self.assertEqual(m["variant"], "e1")
        # the config is byte-for-byte the build's: still all 79 PDs and 19 handoffs
        self.assertEqual((iso / "limine.cfg").read_text(), self.orig_cfg)
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 79)
        self.assertEqual(m["nvidia_entry"]["handoff_count"], 19)
        self.assertEqual(m["nvidia_entry"]["module_paths"], 28)
        self.assertEqual(m["nvidia_entry"]["removed"], [])
        self.assertEqual(m["nvidia_entry"]["images"], 22)
        # exactly one added file; everything else is the build's
        self.assertTrue((iso / "programs" / V.CHECK_NAME).is_file())
        self.assertEqual((iso / "programs" / V.CHECK_NAME).read_bytes(), self.check_bytes)
        files = sorted(p.relative_to(iso).as_posix() for p in iso.rglob("*") if p.is_file())
        orig = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        self.assertEqual(files, sorted(orig + [f"programs/{V.CHECK_NAME}"]))
        self.assertEqual(m["programs"], len(built_names("programs")) + 1)
        self.assertIn("run /programs/nvk_sexos_rayquery_check", m["launch"])
        self.assertIn("[nvk.rayquery] complete", m["expected_markers"])

    # -- E2 -------------------------------------------------------------

    def test_e2_is_the_75_pd_closure(self):
        m, out, iso = self.compose("e2")
        self.assertEqual(m["nvidia_entry"]["module_paths"], 24)
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 75)
        self.assertEqual(m["nvidia_entry"]["handoff_count"], 15)
        self.assertEqual(m["nvidia_entry"]["images"], 18)
        self.assertEqual(m["nvidia_entry"]["removed"], ["denim", "cufflinks", "sexuvc", "saddle"])
        model = C.Model(ROOT)
        wl = C.nvk_rayquery_workload()
        r = C.compute_closure(model, wl)
        cfg = C.parse_limine_cfg((iso / "limine.cfg").read_text())
        self.assertEqual(model.boot_set_from_modules(cfg[V.NVIDIA_ENTRY]["modules"]), r.boot_safe)
        self.assertEqual(len(r.boot_safe), 75)
        self.assertEqual(r.removed, {"cufflinks", "denim", "saddle", "sexuvc"})

    def test_e2_boots_the_other_entries_unchanged(self):
        _, _, iso = self.compose("e2")
        before, after = entries(self.orig_cfg), entries((iso / "limine.cfg").read_text())
        for title in before:
            if title != V.NVIDIA_ENTRY:
                self.assertEqual(after[title], before[title], title)
        # only the four MODULE_PATH lines and the BLANK difference: line counts
        self.assertEqual(sum(len(v) for v in before.values()) - sum(len(v) for v in after.values()), 4)

    def test_control_and_e2_share_the_same_program_store(self):
        _, _, e1 = self.compose("e1")
        _, _, e2 = self.compose("e2")
        self.assertEqual(sorted(p.name for p in (e1 / "programs").iterdir()),
                         sorted(p.name for p in (e2 / "programs").iterdir()))
        # e2 saves the four optional driver images
        self.assertEqual(sum(p.stat().st_size for p in (e1 / "servers").iterdir()) -
                         sum(p.stat().st_size for p in (e2 / "servers").iterdir()), 0)

    # -- E3 -------------------------------------------------------------

    def test_e3_store_diet(self):
        m, out, iso = self.compose("e3")
        self.assertEqual(sorted(p.name for p in (iso / "programs").iterdir()), [V.CHECK_NAME])
        self.assertEqual((iso / "programs" / V.CHECK_NAME).read_bytes(), self.check_bytes)
        self.assertEqual(m["programs"], 1)
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 79)  # config untouched
        self.assertEqual(m["nvidia_entry"]["handoff_count"], 19)
        self.assertEqual((iso / "limine.cfg").read_text(), self.orig_cfg)
        want = self.orig_payload - self.orig_program_bytes + len(self.check_bytes)
        self.assertEqual(m["payload_bytes"], want)
        # every other folder is intact
        for folder in ("servers", "apps", "firmware"):
            self.assertEqual(sorted(p.name for p in (iso / folder).iterdir()),
                             sorted(p.name for p in (self.root / folder).iterdir()), folder)

    def test_e2e3_payload_is_the_134mb_formula(self):
        m, out, iso = self.compose("e2e3")
        self.assertEqual(m["nvidia_entry"]["pds_spawned"], 75)
        self.assertEqual(m["nvidia_entry"]["handoff_count"], 15)
        self.assertEqual(m["programs"], 1)
        # E2 changes module lines, not files: E2+E3 save the store exactly; the four
        # optional driver files stay on disk (other menu entries still name them).
        cfg2, _ = V.drop_nvidia_optional(self.orig_cfg)
        cfg_delta = len(self.orig_cfg.encode()) - len(cfg2.encode())  # the 4 deleted lines
        self.assertEqual(cfg_delta, 158)
        want = self.orig_payload - self.orig_program_bytes - cfg_delta + len(self.check_bytes)
        self.assertEqual(m["payload_bytes"], want)
        # the same arithmetic on the measured 2026-12-20 asset ISO
        meas = json.loads((HERE / "measurements-2026-12-20.json").read_text())
        prog = sum(v for k, v in meas["files"].items() if k.startswith("programs/"))
        after = meas["listed_bytes"] - prog - cfg_delta + len(self.check_bytes)
        self.assertEqual(after, 134170851 + len(self.check_bytes))

    # -- safety / refusals ---------------------------------------------

    def test_never_modifies_the_build_root(self):
        snapshot = {p.relative_to(self.root).as_posix(): p.stat().st_size
                    for p in self.root.rglob("*") if p.is_file()}
        for v in ("e1", "e2", "e3", "e2e3"):
            self.compose(v)
        self.assertEqual(snapshot,
                         {p.relative_to(self.root).as_posix(): p.stat().st_size
                          for p in self.root.rglob("*") if p.is_file()})
        self.assertEqual((self.root / "limine.cfg").read_text(), self.orig_cfg)
        self.assertFalse((self.root / "programs" / V.CHECK_NAME).exists())

    def test_refuses_existing_output_and_missing_check(self):
        out = self.base / "exists"
        out.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            V.compose(ROOT, self.root, out, "e1", self.check)
        with self.assertRaisesRegex(ValueError, "check binary not found"):
            V.compose(ROOT, self.root, self.base / "nope", "e1", self.base / "no-such-check")

    def test_manifest_is_written_outside_iso_root(self):
        m, out, iso = self.compose("e2e3")
        self.assertTrue((out / "variant.json").is_file())
        self.assertFalse((iso / "variant.json").exists())
        on_disk = json.loads((out / "variant.json").read_text())
        self.assertEqual(on_disk["variant"], "e2e3")
        self.assertEqual(on_disk["check_binary"]["sha256"], V._sha256(self.check))

    def test_manifest_json(self):
        m, out, _ = self.compose("e1")
        self.assertEqual(m["base_commit"], V._git(ROOT, "rev-parse", "HEAD"))
        self.assertEqual(m["check_binary"]["bytes"], len(self.check_bytes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
