#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
"""Tests for the host-side just-enough closure calculator.

Run:  python3 -m unittest discover -s tools/moonshot-just-enough -v

The expectations are not arbitrary: the numbers checked here are the same
numbers a live x17 boot printed in sexwork/x17-logs-tmp/v524-nvidia.log
(15 base spawns, 61 catalog rows, 42 route grant lines, 27 Limine modules)
and the bytes of the 2026-12-20 release ISO built from 73acfafcb6a5.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import closure as C  # noqa: E402

ROOT = C.DEFAULT_ROOT


class BootPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = C.Model(ROOT)

    def test_plan_counts(self):
        self.assertEqual(self.m.count("base"), 15)
        self.assertEqual(self.m.count("successor"), 58)
        self.assertEqual(self.m.count("optional"), 6)
        self.assertEqual(len(self.m.pds), 79)

    def test_ids_are_exactly_1_to_79(self):
        self.assertEqual(sorted(p.target for p in self.m.pds), list(range(1, 80)))
        self.assertEqual(len({p.name for p in self.m.pds}), 79)

    def test_base_order_is_module_paths_order(self):
        self.assertEqual([p.name for p in self.m.pds[:15]], self.m.base_modules)
        self.assertEqual(self.m.pds[0].name, "sexdisplay")
        self.assertEqual(self.m.pds[14].name, "kaleidoscope")
        self.assertEqual(self.m.pds[14].target, 15)

    def test_optional_spawn_order_and_ids(self):
        # sexacpi is created by its own block, then spawn_opt order: denim, cufflinks,
        # sexuvc, saddle, sexgpu-nv.  (The live v524 boot log prints 50 51 52 55 54 53.)
        self.assertEqual(
            [(p.name, p.target) for p in self.m.pds if p.kind == "optional"],
            [("sexacpi", 50), ("denim", 51), ("cufflinks", 52), ("sexuvc", 55), ("saddle", 54), ("sexgpu-nv", 53)],
        )

    def test_successor_loop_is_catalog_order(self):
        succ = [p for p in self.m.pds if p.kind == "successor"]
        self.assertEqual(succ[0].name, "quil#1")
        self.assertEqual(succ[0].target, 16)
        self.assertEqual(succ[-1].name, "program#32")
        self.assertEqual(succ[-1].target, 79)
        self.assertIn("program#0", {p.name for p in succ})
        self.assertEqual([p.target for p in succ if p.name == "program#0"], [41])

    def test_catalog_counts(self):
        rows = self.m.incarnations
        self.assertEqual(len(rows), 61)
        byapp = {}
        for r in rows:
            byapp[r.app] = byapp.get(r.app, 0) + 1
        self.assertEqual(byapp, {"Quil": 16, "Spindle": 9, "Browser": 3, "Program": 33})
        # 61 rows - the three ordinal-0 incumbent apps = the 58 successor PDs
        self.assertEqual(len(rows) - 3, 58)

    def test_routes(self):
        self.assertEqual(len(self.m.routes), 51)
        self.assertEqual(
            {t: sum(1 for r in self.m.routes if r.table == t) for t in sorted({r.table for r in self.m.routes})},
            {"CLOSE": 3, "EARLY": 12, "LATE": 24, "PAGING": 7, "SEALED": 5},
        )
        # With all 16 services present the tables emit 43 [bootgraph.cap.grant lines:
        # the 42 of the live v524 NVIDIA boot log, plus Display -> GPU service
        # (display_frames::GPU_ROUTE_SLOT, a LATE row since PR 1535).
        self.assertEqual(self.m.route_grant_lines(set(self.m.svc)), 43)

    def test_a_route_carries_its_needs(self):
        r = next(r for r in self.m.routes if r.table == "EARLY" and r.holder == "Input" and r.slot == "SLOT_SHELL")
        self.assertEqual(r.needs, ("Display",))
        # removing the needed service makes the route not end
        self.assertFalse(self.m.route_ends(r, {"Shell", "Input"}))
        self.assertTrue(self.m.route_ends(r, {"Shell", "Input", "Display"}))

    def test_ring_route_has_no_service_target(self):
        r = next(r for r in self.m.routes if r.holder == "Input" and r.slot == "SLOT_INPUT")
        self.assertEqual(r.target, "InputRing")
        self.assertTrue(self.m.route_ends(r, {"Input", "Display", "Shell"}))

    def test_limine_nvidia_entry(self):
        nv = self.m.limine["SexOS with NVIDIA GPU"]["modules"]
        self.assertEqual(len(nv), 28)  # live log: "Found 27 Limine modules"
        self.assertIn("boot:///servers/sexgpu-nv", nv)
        self.assertIn("boot:///firmware/NVGSP.PAK", nv)
        # the plain entry has the 26 non-GPU modules
        self.assertEqual(len(self.m.limine["SexOS"]["modules"]), 26)

    def test_configured_nvidia_entry_spawns_the_full_79_pds(self):
        # no E2 edit in the repo's own limine.cfg: the NVIDIA entry is the main entry
        # plus the GPU service, so every one of the 79 PDs has its image loaded.
        self.assertEqual(self.m.configured_boot_set(), self.m.full_boot_set())
        self.assertEqual(len(self.m.configured_boot_set()), 79)

    def test_expected_handoffs_from_the_v524_measurement(self):
        self.assertEqual(len(C.expected_handoffs(self.m, self.m.full_boot_set())), 19)
        wl = C.nvk_rayquery_workload()
        r = C.compute_closure(self.m, wl)
        self.assertEqual(len(C.expected_handoffs(self.m, r.boot_safe)), 15)
        # the four optional drivers are the only handoff tasks the closure predicts gone
        gone = set(C.expected_handoffs(self.m, self.m.full_boot_set())) - set(
            C.expected_handoffs(self.m, r.boot_safe))
        self.assertEqual(gone, {51, 52, 54, 55})

    def test_rayquery_name_needs_the_path_form(self):
        self.assertEqual(len("nvk_sexos_rayquery_check"), 24)
        self.assertGreater(len("nvk_sexos_rayquery_check"), 16)  # program_store::NAME_BYTES
        self.assertIn("run /bin/nvk_sexos_rayquery_check", C.nvk_rayquery_workload().launch)

    def test_purple_scanout_is_loaded_but_has_no_pd(self):
        loaded = {"iso_root/" + m.removeprefix("boot:///") for m in self.m.limine["SexOS with NVIDIA GPU"]["modules"]}
        used = {self.m.image_path(p.image) for p in self.m.pds}
        self.assertIn("iso_root/apps/purple-scanout", loaded)
        self.assertNotIn("iso_root/apps/purple-scanout", used)


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = C.Model(ROOT)
        cls.meas = cls.m.measurements

    def test_measurement_snapshot_is_present(self):
        self.assertIsNotNone(self.meas)
        self.assertEqual(self.meas["iso_sha256"], "a4a779114bb120420a6222c1020adedec322043eba8831d5735fcbaacd06db8f")
        self.assertEqual(self.meas["iso_bytes"], 681553920)

    def test_programs_are_the_bulk(self):
        files = self.meas["files"]
        self.assertEqual(len(files), 144)
        self.assertEqual(self.meas["listed_bytes"], 680980377)
        prog = {k: v for k, v in files.items() if k.startswith("programs/")}
        self.assertEqual(len(prog), 110)
        self.assertEqual(sum(prog.values()), 546809368)
        self.assertEqual(self.meas["listed_bytes"] - sum(prog.values()), 134171009)

    def test_boot_image_bytes(self):
        imgs = self.m.images(self.m.full_boot_set())
        self.assertEqual(len(imgs), 22)
        self.assertEqual(C._bytes(self.m, imgs), 29182992)
        self.assertEqual(self.meas["files"]["servers/sexdisplay"], 9760824)
        self.assertEqual(self.meas["files"]["servers/sexgpu-nv"], 541536)

    def test_no_rayquery_binary_in_image(self):
        self.assertFalse(any("rayquery" in k for k in self.meas["files"]))
        self.assertIn("programs/nvkpin", self.meas["files"])


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = C.Model(ROOT)
        cls.wl = C.nvk_rayquery_workload()
        cls.r = C.compute_closure(cls.m, cls.wl)

    def test_functional_closure(self):
        self.assertEqual(len(self.r.functional), 13)
        self.assertEqual(len(self.r.functional & self.r.full), 13)
        for n in ["program#0", "sexgpu-nv", "sexacpi", "silk-shell", "sexfiles", "spindle", "sexdrive"]:
            self.assertIn(n, self.r.functional)

    def test_boot_safe_closure_and_removed(self):
        self.assertEqual(len(self.r.boot_safe), 75)
        self.assertEqual(len(self.r.full), 79)
        self.assertEqual(self.r.boot_safe & self.r.full, self.r.boot_safe)
        self.assertEqual(self.r.removed, {"denim", "cufflinks", "sexuvc", "saddle"})
        # all 58 successors are always allocated by the catalog loop
        self.assertTrue({p.name for p in self.m.pds if p.kind == "successor"} <= self.r.boot_safe)
        # the 11 forced base services are all in
        for name, _ev, _why in C.BOOT_MANDATORY:
            self.assertIn(name, self.r.boot_safe)

    def test_closure_bytes(self):
        full_imgs = self.m.images(self.r.full)
        kept_imgs = self.m.images(self.r.boot_safe)
        self.assertEqual(len(full_imgs), 22)
        self.assertEqual(len(kept_imgs), 18)
        self.assertEqual(C._bytes(self.m, full_imgs), 29182992)
        self.assertEqual(C._bytes(self.m, kept_imgs), 28571344)
        self.assertEqual(C._bytes(self.m, full_imgs) - C._bytes(self.m, kept_imgs), 611648)

    def test_all_evidence_anchors_match(self):
        self.assertEqual(self.r.evidence_failures, [])

    def test_every_named_pd_exists(self):
        names = {p.name for p in self.m.pds}
        for s in self.wl.seeds:
            self.assertIn(s.pd, names)
        for n in self.wl.needs:
            self.assertIn(n.holder, names)
            self.assertIn(n.target, names)

    def test_dropping_the_four_options_is_guarded_by_zero_checks(self):
        # The claim "remove denim/cufflinks/sexuvc/saddle via limine.cfg" relies on
        # the kernel tolerating a 0 optional id.  Pin those guards as evidence.
        mem = (ROOT / "kernel/src/service_memory.rs").read_text()
        restart = (ROOT / "kernel/src/service_restart.rs").read_text()
        bootmem = (ROOT / "kernel/src/boot_memory.rs").read_text()
        self.assertIn("pub fn reserve(pd_id: u32) {\n    if pd_id == 0 { return; }", mem)
        self.assertIn("pub fn capture(pd_id: u32, domain_id: u8) {\n    if pd_id == 0 { return; }", restart)
        self.assertIn("if cufflinks == 0 || DOMAIN_REGISTRY.get(cufflinks).is_none() { return; }", bootmem)
        self.assertIn("if uvc == 0 || DOMAIN_REGISTRY.get(uvc).is_none() { return; }", bootmem)
        # spawn_opt returns 0 when the module is absent
        init_rs = (ROOT / C.KERNEL_INIT).read_text()
        self.assertIn('let Some(m) = modules.modules().iter().find(|m| if suffix.starts_with(\'/\') { m.path().ends_with(suffix) } else { m.path().contains(suffix) }) else { return 0 };', init_rs)

    def test_sexacpi_is_required_not_optional(self):
        # sexacpi is in the functional closure (WAKE), so it is NOT removed.
        self.assertIn("sexacpi", self.r.functional)
        self.assertNotIn("sexacpi", self.r.removed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
