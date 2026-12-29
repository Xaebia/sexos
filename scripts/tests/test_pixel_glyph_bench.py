#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/pixel_glyph_bench.py."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO / "scripts" / "pixel_glyph_bench.py"
SPEC = importlib.util.spec_from_file_location("pixel_glyph_bench", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules["pixel_glyph_bench"] = bench
SPEC.loader.exec_module(bench)


def _sample_report(
    overrides: dict[str, float] | None = None,
    *,
    commit: str = "d38347d29000",
    branch: str = "origin/master",
    caveat: str = "host-arm64, not bare-metal x17",
) -> dict:
    defaults = {
        "image_fit_opaque_us": 18000.0,
        "image_fit_alpha_us": 22000.0,
        "font_raster_ascii_us": 1500.0,
        "textedit_find_next_us": 12000.0,
        "textedit_find_all_us": 3500.0,
        "textedit_highlight_us": 2400.0,
    }
    if overrides:
        defaults.update(overrides)

    metrics = {}
    for spec in bench.METRIC_SPECS:
        k = spec["key"]
        p50 = float(defaults[k])
        metrics[k] = {
            "unit": spec["unit"],
            "direction": spec["direction"],
            "iters": 7,
            "min": round(p50 * 0.95, 3),
            "mean": round(p50 * 1.02, 3),
            "p50": round(p50, 3),
            "p99": round(p50 * 1.12, 3),
            "samples": [round(p50, 3)] * 7,
            "host_caveat": caveat,
        }

    return {
        "schema_version": bench.SCHEMA_VERSION,
        "tool": "pixel_glyph_bench",
        "generated_utc": "2026-12-24T17:45:00Z",
        "repo": {
            "path": str(REPO),
            "git_commit": commit,
            "git_branch": branch,
            "git_dirty": False,
        },
        "environment": {
            "arch": "arm64",
            "os": "Darwin",
            "host_caveat": caveat,
            "clock_source": "thread_cputime_ns",
            "rustc_version": "rustc 1.99.0-nightly",
        },
        "corpus": {
            "image_src": "2048x1536",
            "image_fit": "512x384",
            "image_src_pixels": 3145728,
            "image_out_pixels": 196608,
            "alpha_src_transparent_pixels": 500000,
            "alpha_out_zero_pixels": 12000,
            "font_glyphs": 95,
            "font_glyph_size": "24x24",
            "font_coverage_checksum": 12345,
            "find_next_bytes": 2097152,
            "find_next_queries": 8,
            "find_next_hits": 8,
            "find_all_bytes": 524288,
            "find_all_queries": 4,
            "find_all_hits": 5000,
            "highlight_lines": 2000,
            "highlight_spans": 20000,
        },
        "metrics": metrics,
    }


class PixelGlyphSchemaAndValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pgv-bench-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_valid_report_passes_schema_validation(self) -> None:
        rep = _sample_report()
        validated = bench.validate_report(rep)
        self.assertEqual(validated["schema_version"], 1)
        for key in bench.METRIC_KEYS:
            m = validated["metrics"][key]
            for stat in ("min", "p50", "p99", "iters", "host_caveat"):
                self.assertIn(stat, m)

    def test_malformed_baseline_rejected_fail_closed(self) -> None:
        # Non-JSON file
        bad_json = self.tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.load_report(bad_json)

        # Missing file
        with self.assertRaises(bench.BenchError):
            bench.load_report(self.tmp_path / "missing.json")

        # Wrong schema_version (including boolean True == 1)
        for bad_sv in (999, True, False, "1", None):
            with self.subTest(bad_sv=bad_sv):
                bad_ver = _sample_report()
                bad_ver["schema_version"] = bad_sv
                with self.assertRaises(bench.BenchError):
                    bench.validate_report(bad_ver)

        # Non-object optional metadata sections (repo / environment / corpus)
        for section in ("repo", "environment", "corpus"):
            for bad_obj in (None, [], "bad", 42):
                with self.subTest(section=section, bad_obj=bad_obj):
                    bad_sec = _sample_report()
                    bad_sec[section] = bad_obj
                    with self.assertRaises(bench.BenchError):
                        bench.validate_report(bad_sec)

        # Invalid quantile ordering (min > p50 and p50 > p99)
        bad_min = _sample_report()
        bad_min["metrics"]["image_fit_opaque_us"]["min"] = 99999.0
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_min)

        bad_p99 = _sample_report()
        bad_p99["metrics"]["font_raster_ascii_us"]["p99"] = 100.0
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_p99)

        # Missing required metric
        missing_metric = _sample_report()
        del missing_metric["metrics"]["textedit_highlight_us"]
        with self.assertRaises(bench.BenchError):
            bench.validate_report(missing_metric)

        # Non-positive / NaN / Inf / boolean / string metric values
        for bad_val in (0.0, -5.0, float("nan"), float("inf"), True, "100"):
            with self.subTest(bad_val=bad_val):
                bad_rep = _sample_report()
                bad_rep["metrics"]["textedit_find_next_us"]["p50"] = bad_val
                with self.assertRaises(bench.BenchError):
                    bench.validate_report(bad_rep)

        # Invalid iters (including bool True == 1)
        for bad_iters in (0, -1, True, False, "7", None):
            with self.subTest(bad_iters=bad_iters):
                bad_it = _sample_report()
                bad_it["metrics"]["textedit_find_all_us"]["iters"] = bad_iters
                with self.assertRaises(bench.BenchError):
                    bench.validate_report(bad_it)

        # Empty host_caveat
        no_caveat = _sample_report()
        no_caveat["metrics"]["image_fit_alpha_us"]["host_caveat"] = "   "
        with self.assertRaises(bench.BenchError):
            bench.validate_report(no_caveat)


class PixelGlyphComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pgv-cmp-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_comparison_delta_math_and_speedup(self) -> None:
        base = _sample_report(
            {
                "image_fit_opaque_us": 20000.0,
                "image_fit_alpha_us": 25000.0,
                "font_raster_ascii_us": 2000.0,
                "textedit_find_next_us": 10000.0,
                "textedit_find_all_us": 4000.0,
                "textedit_highlight_us": 2000.0,
            }
        )
        curr = _sample_report(
            {
                "image_fit_opaque_us": 5000.0,   # 4.00x faster (-75%)
                "image_fit_alpha_us": 12500.0,   # 2.00x faster (-50%)
                "font_raster_ascii_us": 1000.0,  # 2.00x faster (-50%)
                "textedit_find_next_us": 1000.0, # 10.00x faster (-90%)
                "textedit_find_all_us": 4400.0,  # +10% (within 15% -> OK)
                "textedit_highlight_us": 1000.0, # 2.00x faster (-50%)
            },
            commit="deadbeef1234",
            branch="feat/faster",
        )
        comp = bench.compare_reports(base, curr, max_regression_pct=15.0)
        self.assertTrue(comp["passed"])
        self.assertEqual(comp["regressed_metrics"], [])
        by_key = {r["metric"]: r for r in comp["rows"]}
        self.assertAlmostEqual(by_key["image_fit_opaque_us"]["delta_pct"], -75.0, places=2)
        self.assertAlmostEqual(by_key["image_fit_opaque_us"]["speedup"], 4.0, places=3)
        self.assertEqual(by_key["image_fit_opaque_us"]["status"], "FASTER")
        self.assertAlmostEqual(by_key["textedit_find_next_us"]["speedup"], 10.0, places=3)
        self.assertEqual(by_key["textedit_find_all_us"]["status"], "OK")
        expected_gm = (4.0 * 2.0 * 2.0 * 10.0 * (4000.0 / 4400.0) * 2.0) ** (1.0 / 6.0)
        self.assertAlmostEqual(comp["geomean_speedup"], expected_gm, places=2)

    def test_regression_gate_cli_exit_codes(self) -> None:
        base = _sample_report()
        # +15.0% exact boundary -> PASS (exit 0)
        at_limit = copy.deepcopy(base)
        for stat in ("min", "mean", "p50", "p99"):
            at_limit["metrics"]["font_raster_ascii_us"][stat] = round(
                base["metrics"]["font_raster_ascii_us"][stat] * 1.15, 3
            )
        # +15.1% -> FAIL (exit 1)
        over_limit = copy.deepcopy(base)
        for stat in ("min", "mean", "p50", "p99"):
            over_limit["metrics"]["font_raster_ascii_us"][stat] = round(
                base["metrics"]["font_raster_ascii_us"][stat] * 1.151, 3
            )

        base_path = self.tmp_path / "base.json"
        ok_path = self.tmp_path / "ok.json"
        bad_path = self.tmp_path / "bad.json"
        base_path.write_text(json.dumps(base), encoding="utf-8")
        ok_path.write_text(json.dumps(at_limit), encoding="utf-8")
        bad_path.write_text(json.dumps(over_limit), encoding="utf-8")

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc_ok = bench.main(
                [
                    "--from-json",
                    str(ok_path),
                    "--compare",
                    str(base_path),
                    "--max-regression-pct",
                    "15.0",
                ]
            )
        self.assertEqual(rc_ok, 0)
        self.assertIn("Regression gate: PASS", out_buf.getvalue())

        out_buf2 = io.StringIO()
        with contextlib.redirect_stdout(out_buf2):
            rc_fail = bench.main(
                [
                    "--from-json",
                    str(bad_path),
                    "--compare",
                    str(base_path),
                    "--max-regression-pct",
                    "15.0",
                ]
            )
        self.assertEqual(rc_fail, 1)
        self.assertIn("REGRESSION", out_buf2.getvalue())
        self.assertIn("font_raster_ascii_us", out_buf2.getvalue())

        # Malformed baselines via CLI return exit code 2 (fail-closed)
        for name, payload_str in (
            ("broken.json", "[]"),
            ("bool_sv.json", json.dumps({**_sample_report(), "schema_version": True})),
            ("null_repo.json", json.dumps({**_sample_report(), "repo": None})),
        ):
            with self.subTest(case=name):
                broken = self.tmp_path / name
                broken.write_text(payload_str, encoding="utf-8")
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc_err = bench.main(["--from-json", str(ok_path), "--compare", str(broken)])
                self.assertEqual(rc_err, 2)
                self.assertIn("Malformed baseline", err_buf.getvalue())

        # Invalid CLI parameters return exit code 2
        for bad_argv in (
            ["--from-json", str(ok_path), "--iters", "0"],
            ["--from-json", str(ok_path), "--max-regression-pct", "-1"],
            ["--no-such-flag"],
        ):
            with self.subTest(bad_argv=bad_argv):
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc_cli = bench.main(bad_argv)
                self.assertEqual(rc_cli, 2)

    def test_catastrophic_3000x_regression_no_value_error_and_exits_1(self) -> None:
        base = _sample_report()
        catastrophic = copy.deepcopy(base)
        for stat in ("min", "mean", "p50", "p99"):
            catastrophic["metrics"]["textedit_find_next_us"][stat] = round(
                base["metrics"]["textedit_find_next_us"][stat] * 3500.0, 3
            )

        comp = bench.compare_reports(base, catastrophic, max_regression_pct=15.0)
        self.assertFalse(comp["passed"])
        self.assertEqual(comp["regressed_metrics"], ["textedit_find_next_us"])
        self.assertGreater(comp["geomean_speedup"], 0.0)
        self.assertLess(comp["geomean_speedup"], 1.0)

        base_path = self.tmp_path / "base3k.json"
        cat_path = self.tmp_path / "cat3k.json"
        base_path.write_text(json.dumps(base), encoding="utf-8")
        cat_path.write_text(json.dumps(catastrophic), encoding="utf-8")

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = bench.main(["--from-json", str(cat_path), "--compare", str(base_path)])
        self.assertEqual(rc, 1)
        self.assertIn("REGRESSION", out_buf.getvalue())
        self.assertIn("textedit_find_next_us", out_buf.getvalue())


class PixelGlyphSvgTests(unittest.TestCase):
    def test_svg_well_formed_all_metrics_and_xss_escaped(self) -> None:
        xss_branch = 'feat/<script>alert("xss")</script>&\'test\''
        base = _sample_report(branch=xss_branch, commit="abc<&>\"'123")
        curr = _sample_report(
            {"image_fit_opaque_us": 4500.0, "textedit_highlight_us": 3000.0},
            branch=xss_branch,
            commit="def<&>\"'456",
            caveat='host-arm64 & <not "x17">',
        )

        # Comparison mode SVG
        svg_cmp = bench.render_svg(current=curr, baseline=base)
        self.assertNotIn("<script>", svg_cmp)
        self.assertIn("&lt;script&gt;", svg_cmp)
        root = ET.fromstring(svg_cmp)
        self.assertTrue(root.tag.endswith("svg"))
        full_text = "".join(root.itertext())
        for key in bench.METRIC_KEYS:
            self.assertIn(key, full_text)
        self.assertIn("4.00x", full_text)

        # Single-run mode SVG
        svg_single = bench.render_svg(current=curr)
        self.assertNotIn("<script>", svg_single)
        self.assertIn("&lt;script&gt;", svg_single)
        root_s = ET.fromstring(svg_single)
        self.assertTrue(root_s.tag.endswith("svg"))
        full_text_s = "".join(root_s.itertext())
        for key in bench.METRIC_KEYS:
            self.assertIn(key, full_text_s)

    def test_svg_short_bar_places_label_outside_in_light_ink_on_10x_speedup(self) -> None:
        base = _sample_report({"textedit_find_next_us": 12000.0})
        fast = _sample_report({"textedit_find_next_us": 1200.0})  # 10x speedup -> short bar (~43px)
        svg_cmp = bench.render_svg(current=fast, baseline=base)
        root = ET.fromstring(svg_cmp)

        target_label = "1,200.0 us (1.20 ms)"
        matched = [
            el for el in root.iter()
            if el.tag.endswith("text") and (el.text or "") == target_label
        ]
        self.assertEqual(len(matched), 1)
        el = matched[0]
        # Bar starts at x=320, width=43.0 -> label must sit to the right (x >= 363) in light ink
        self.assertGreaterEqual(float(el.attrib["x"]), 363.0)
        self.assertEqual(el.attrib["fill"], "#e6edf3")


class PixelGlyphEndToEndSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pgv-e2e-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_quick_compare_svg_end_to_end_real_crates(self) -> None:
        # Use a generous synthetic baseline so a single live --quick run exercises
        # compilation, execution, comparison gate, JSON output, and SVG generation.
        generous_base = _sample_report(
            {key: 1_000_000.0 for key in bench.METRIC_KEYS},
            commit="baseline0000",
            branch="origin/master",
        )
        base_path = self.tmp_path / "base.json"
        base_path.write_text(json.dumps(generous_base), encoding="utf-8")

        out_json = self.tmp_path / "quick.json"
        out_svg = self.tmp_path / "quick.svg"
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            rc = bench.main(
                [
                    "--repo",
                    str(REPO),
                    "--quick",
                    "--compare",
                    str(base_path),
                    "--json",
                    "--out",
                    str(out_json),
                    "--svg",
                    str(out_svg),
                ]
            )
        self.assertEqual(rc, 0, msg=stderr_buf.getvalue())
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_svg.is_file())

        data = json.loads(stdout_buf.getvalue())
        bench.validate_report(data)
        self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), data)
        self.assertTrue(data["comparison"]["passed"])

        # Verify real corpus properties
        corpus = data["corpus"]
        self.assertEqual(corpus["image_src"], "2048x1536")
        self.assertEqual(corpus["image_fit"], "512x384")
        self.assertEqual(corpus["image_out_pixels"], 512 * 384)
        self.assertGreater(corpus["alpha_src_transparent_pixels"], 0)
        self.assertGreater(corpus["alpha_out_zero_pixels"], 0)
        self.assertEqual(corpus["font_glyphs"], 95)
        self.assertEqual(corpus["font_glyph_size"], "24x24")
        self.assertGreater(corpus["font_coverage_checksum"], 0)
        self.assertEqual(corpus["find_next_bytes"], 2 * 1024 * 1024)
        self.assertEqual(corpus["find_next_queries"], 8)
        self.assertEqual(corpus["find_next_hits"], 8)
        self.assertEqual(corpus["find_all_bytes"], 512 * 1024)
        self.assertGreater(corpus["find_all_hits"], 100)
        self.assertEqual(corpus["highlight_lines"], 2000)
        self.assertGreater(corpus["highlight_spans"], 10000)

        for key in bench.METRIC_KEYS:
            m = data["metrics"][key]
            self.assertEqual(m["iters"], bench.QUICK_ITERS)
            self.assertGreater(m["min"], 0.0)
            self.assertGreaterEqual(m["p50"], m["min"])
            self.assertGreaterEqual(m["p99"], m["p50"])
            self.assertIn("not bare-metal x17", m["host_caveat"])

        # Verify SVG is valid XML and includes all metrics + comparison summary
        svg_root = ET.fromstring(out_svg.read_text(encoding="utf-8"))
        self.assertTrue(svg_root.tag.endswith("svg"))
        svg_text = "".join(svg_root.itertext())
        for key in bench.METRIC_KEYS:
            self.assertIn(key, svg_text)
        self.assertIn("Gate: PASS", svg_text)


if __name__ == "__main__":
    unittest.main()
