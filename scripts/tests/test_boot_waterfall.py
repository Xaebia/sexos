# SPDX-License-Identifier: GPL-3.0-only
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boot_waterfall as bw  # noqa: E402

SAMPLE_LOG = """\
[0.0ms] [boot.kernel_entry] tsc=1000
[12.5ms] [smp.online] cores=16
[45.0ms] [boot.records] capacity=256 pool_bytes=1073741824 blocks=1 free_bytes=32000000000
[110.5ms] [boot.kernel.cost] window_cycles=1000000000 shootdowns=4 spawn_cycles=100000000 spawn_units=12 zero_cycles=560000000 zero_units=1073741824 serial_cycles=20000000 serial_units=50 pci_walk_cycles=30000000 pci_walk_units=24
[110.5ms] [boot.kernel.cost.more] log_cycles=15000000 log_units=40 services_cycles=5000000 services_units=3 memory_cycles=80000000 memory_units=10 grants_cycles=10000000 grants_units=16
[110.5ms] [boot.kernel.cost.more] iommu_cycles=40000000 iommu_units=4 devices_cycles=25000000 devices_units=6 capture_cycles=5000000 capture_units=1 records_cycles=120000000 records_units=1
[110.5ms] [boot.kernel.cost.more] dgpu_cycles=0 dgpu_units=0 devmgr_cycles=1000000 devmgr_units=1 network_cycles=2000000 network_units=1 revive_cycles=2000000 revive_units=1
[112.5ms] init: Ready for Scheduler.
[894.0ms] [linen.fast_paint] sid=200 seq=1 reason=remote_ready
"""

IMPROVED_LOG = SAMPLE_LOG.replace("zero_cycles=560000000 zero_units=1073741824", "zero_cycles=40000000 zero_units=1000000").replace(
    "window_cycles=1000000000", "window_cycles=480000000"
).replace("[112.5ms] init: Ready for Scheduler.", "[60.5ms] init: Ready for Scheduler.").replace(
    "[894.0ms] [linen.fast_paint]", "[838.0ms] [linen.fast_paint]"
)


class BootWaterfallTests(unittest.TestCase):
    def test_parses_cost_buckets_records_and_gaps(self):
        rep = bw.parse_boot_log(SAMPLE_LOG)
        self.assertEqual(rep["window_cycles"], 1_000_000_000)
        self.assertEqual(rep["shootdowns"], 4)
        self.assertAlmostEqual(rep["span_ms"], 100.0)
        self.assertEqual(rep["records"]["pool_bytes"], 1073741824)
        self.assertEqual(rep["buckets"][0]["name"], "zero")
        self.assertAlmostEqual(rep["buckets"][0]["ms"], 56.0)
        self.assertEqual(rep["buckets"][1]["name"], "records")
        self.assertTrue(rep["buckets"][1]["review_hint"])
        self.assertEqual(rep["largest_gaps"][0]["from"], "services_handed_over")
        self.assertEqual(rep["largest_gaps"][0]["to"], "desktop_ready")
        self.assertAlmostEqual(rep["largest_gaps"][0]["delta_ms"], 781.5)

    def test_tsc_hz_converts_untimestamped_log(self):
        plain = "\n".join(bw.parse_timestamp_prefix(line)[1] for line in SAMPLE_LOG.splitlines())
        rep = bw.parse_boot_log(plain, tsc_hz=2_500_000_000.0)
        self.assertEqual(rep["milestones_ms"], {})
        zero = next(b for b in rep["buckets"] if b["name"] == "zero")
        self.assertAlmostEqual(zero["ms"], 224.0)

    def test_compare_reports_and_json_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base.log"
            p_new = Path(td) / "new.log"
            p_base.write_text(SAMPLE_LOG, encoding="utf-8")
            p_new.write_text(IMPROVED_LOG, encoding="utf-8")

            base = bw.load_input(p_base)
            after = bw.load_input(p_new)
            delta = bw.compare_reports(base, after)
            zero_d = next(d for d in delta["buckets"] if d["name"] == "zero")
            self.assertEqual(zero_d["delta_cycles"], -520_000_000)
            desk_d = next(d for d in delta["milestones"] if d["name"] == "desktop_ready")
            self.assertAlmostEqual(desk_d["delta_ms"], -56.0)

            md = bw.render_markdown(after, delta)
            self.assertIn("zero", md)
            self.assertIn("review_before_defer", md)
            self.assertIn("-52.00", md)
            self.assertIn("-56.00", md)

    def test_self_roundtrip_json_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base.json"
            p_new = Path(td) / "new.log"
            p_base.write_text(json.dumps({"report": bw.parse_boot_log(SAMPLE_LOG)}), encoding="utf-8")
            p_new.write_text(IMPROVED_LOG, encoding="utf-8")
            base = bw.load_input(p_base)
            after = bw.load_input(p_new)
            delta = bw.compare_reports(base, after)
            zero_d = next(d for d in delta["buckets"] if d["name"] == "zero")
            self.assertEqual(zero_d["delta_cycles"], -520_000_000)

    def test_rejects_malformed_json_and_bad_flags(self):
        with tempfile.TemporaryDirectory() as td:
            for name, content in [
                ("bad.json", "{not json"),
                ("list.json", "[1, 2, 3]"),
                ("schema.json", '{"buckets": "oops", "milestones_ms": {}}'),
                ("empty_obj.json", "{}"),
            ]:
                p = Path(td) / name
                p.write_text(content, encoding="utf-8")
                self.assertEqual(bw.main([str(p)]), 2, f"expected exit 2 for {name}")
            valid = Path(td) / "ok.log"
            valid.write_text(SAMPLE_LOG, encoding="utf-8")
            self.assertEqual(bw.main([str(valid), "--span-ms", "-1"]), 2)
            self.assertEqual(bw.main([str(valid), "--tsc-hz", "0"]), 2)
            med = Path(td) / "med.json"
            med.write_text('{"median_ms": {"a": true, "b": 100, "c": 250}}', encoding="utf-8")
            rep = bw.load_input(med)
            self.assertEqual(rep["milestones_ms"], {"b": 100.0, "c": 250.0})

    def test_loads_boot_times_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "boot-times.json"
            p.write_text(
                json.dumps({"median_ms": {"kernel_entry": 100, "services_handed_over": 350, "desktop_ready": 1200}}),
                encoding="utf-8",
            )
            rep = bw.load_input(p)
            self.assertEqual(rep["largest_gaps"][0]["delta_ms"], 850.0)

    def test_missing_file_returns_nonzero(self):
        rc = bw.main(["/nonexistent/boot.log"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
