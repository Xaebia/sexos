# SPDX-License-Identifier: GPL-3.0-only
"""scripts/replay/extract.py reads trace lines the way harness::replay does."""
import importlib.util
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("replay_extract", ROOT / "scripts" / "replay" / "extract.py")
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)
DATA = ROOT / "crates" / "harness" / "tests" / "data"


class ExtractTest(unittest.TestCase):
    def test_sample_matches_the_rust_reader(self):
        # crates/harness/tests/replay.rs checks the same two files from Rust.
        t = extract.collect((DATA / "sample.log").read_text())
        self.assertEqual(extract.render(t["wifi"]), (DATA / "sample.trace").read_text())

    def test_prefixes_gaps_and_restarts(self):
        log = "09:00 x17> [trace.hda] s=0 e=\"r 0 1\"\n[trace.hda] s=2 e=\"r 0 2\"\n"
        with self.assertRaisesRegex(extract.TraceError, "1 line"):
            extract.collect(log)
        log = "[trace.hda] s=0 e=\"r 0 1\"\n[trace.hda] s=0 e=\"r 0 9\"\n[trace.hda] end=1 events=1 dropped=3\n"
        t = extract.collect(log)["hda"]
        self.assertEqual(t["events"], ["r 0 9"])
        self.assertIn("@ dropped 3", extract.render(t))

    def test_echoed_lines_are_taken_once(self):
        a = "[trace.d] s=0 e=\"R 64010 80000000 e9a\"\n"
        b = "[trace.d] s=1 e=\"r 64010 0\"\n"
        t = extract.collect(a + b + a + b)["d"]
        self.assertEqual(t["events"], ["R 64010 80000000 e9a", "r 64010 0"])

    def test_files_land_per_machine(self):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "tether.log"
            log.write_text("[trace.intel_display] s=0 e=\"@ edp 0;r 70008 80000000\"\n")
            rc = extract.main([str(log), "--machine", "x17r1", "--label", "boot1", "--date", "2026-12-06", "--out-dir", d])
            self.assertEqual(rc, 0)
            out = pathlib.Path(d) / "x17r1" / "intel-display-2026-12-06-boot1.trace"
            self.assertEqual(out.read_text(), "# harness-trace 1\n@ edp 0\nr 70008 80000000\n")


if __name__ == "__main__":
    unittest.main()
