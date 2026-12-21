#!/usr/bin/env python3
"""Tests for survey.py: the numbers in RESULT.md they re-derive from the tree."""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import survey  # noqa: E402

ROOT = HERE.parents[1]          # repo root when run from tools/moonshot-pd-fusion
SNAPSHOT = HERE / "evidence-logs-2026-12-18_19.json"


class TestRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.routes, cls.svc = survey.parse_routes(ROOT)

    def test_totals(self):
        self.assertEqual(len(self.routes), 48)
        self.assertEqual(dict(__import__("collections").Counter(r["array"] for r in self.routes)),
                         {"EARLY": 12, "LATE": 23, "PAGING": 7, "CLOSE": 3, "SEALED": 3})

    def test_flags(self):
        self.assertEqual(sum("OPT" in r["flags"] for r in self.routes), 20)
        self.assertEqual(sum(bool(r["needs"]) for r in self.routes), 13)
        self.assertEqual(sum(r["ring"] for r in self.routes), 1)
        pairs = {(r["caller"], r["target"]) for r in self.routes if not r["ring"]}
        self.assertEqual(len(pairs), 44)

    def test_close_slots(self):
        close = [r for r in self.routes if r["array"] == "CLOSE"]
        self.assertEqual(sorted(r["target"] for r in close), ["Browser", "Quil", "Spindle"])
        self.assertEqual(sorted(int(r["slot"].rsplit("=", 1)[1]) for r in close), [41, 42, 43])

    def test_known_edges(self):
        def one(caller, target, slot_sub):
            m = [r for r in self.routes if r["caller"] == caller and r["target"] == target
                 and slot_sub in r["slot"]]
            self.assertTrue(m, (caller, target, slot_sub))
            return m[0]
        files_drive = one("Files", "Drive", "SLOT_BLOCK")
        self.assertEqual(files_drive["array"], "LATE")
        self.assertIn("OPT", files_drive["flags"])
        spindle_files = one("Spindle", "Files", "SLOT_STORAGE")
        self.assertEqual(spindle_files["array"], "LATE")
        self.assertIn("OPT", spindle_files["flags"])
        shell_display = one("Shell", "Display", "SLOT_DISPLAY")
        self.assertEqual(shell_display["array"], "EARLY")
        self.assertEqual(shell_display["flags"], ["ALT"])


class TestCallsites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cen = survey.callsite_census(ROOT)

    def test_total(self):
        self.assertEqual(self.cen["total"], 502)

    def test_top_pair(self):
        self.assertEqual(self.cen["by_pair"][("servers/silk-shell", "sexdisplay")], 206)
        self.assertEqual(self.cen["by_pair"][("servers/linen", "sexfiles")], 20)
        self.assertEqual(self.cen["by_pair"][("servers/sexinput", "silk-shell")], 12)

    def test_multiline_call_is_seen(self):
        # servers/silkbar/src/main.rs:40-41 puts the slot on the second line.
        self.assertEqual(self.cen["by_pair"][("servers/silkbar", "sexdisplay")], 1)

    def test_one_files_drive_site(self):
        self.assertEqual(self.cen["by_pair"][("servers/sexfiles", "sexdrive")], 1)

    def test_census_is_a_surface_not_a_frequency(self):
        # 502 sites; the largest share is silk-shell->sexdisplay.  This asserts
        # only the ranking the report quotes, not a runtime frequency.
        self.assertEqual(self.cen["by_target"]["sexdisplay"], 223)


class TestHistoryPrediction(unittest.TestCase):
    def test_recorded_size(self):
        p = survey.history_prediction(3085)
        self.assertEqual(p["read"], 772)
        self.assertEqual(p["total"], 775)
        self.assertEqual(survey.history_prediction(4096)["total"], 1027)
        self.assertEqual(survey.history_prediction(24)["total"], 9)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_numbers(self):
        s = json.loads(SNAPSHOT.read_text())
        self.assertEqual(s["route_definitions"], 48)
        self.assertEqual(s["callsite_total"], 502)
        a = s["logs"]["v525-boot.log"]
        self.assertEqual(a["history_bytes"], 3085)
        self.assertEqual(a["history_entries"], 22)
        self.assertEqual(a["defer_by_caller_type"]["12:0x4b"], 424)
        self.assertEqual(a["route_recv_by_type"]["0x4b:caller=12"], 52)
        self.assertEqual(a["history_prediction"]["total"], 775)
        self.assertEqual(a["gate_ticks"], [174])
        self.assertEqual(s["logs"]["v533-boot.log"]["defer_by_caller_type"]["12:0x4b"], 558)

    def test_all_four_logs_same_history(self):
        s = json.loads(SNAPSHOT.read_text())
        self.assertEqual({l["history_bytes"] for l in s["logs"].values()}, {3085})
        self.assertEqual({l["history_entries"] for l in s["logs"].values()}, {22})


if __name__ == "__main__":
    unittest.main()
