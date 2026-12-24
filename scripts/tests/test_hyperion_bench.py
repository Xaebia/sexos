#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/hyperion_bench.py."""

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
MODULE_PATH = REPO / "scripts" / "hyperion_bench.py"
SPEC = importlib.util.spec_from_file_location("hyperion_bench", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules["hyperion_bench"] = bench
SPEC.loader.exec_module(bench)


def _sample_report(
    overrides: dict[str, float] | None = None,
    *,
    commit: str = "ef0afb6b80b8",
    branch: str = "origin/master",
    caveat: str = "host-arm64, not bare-metal x17",
) -> dict:
    defaults = {
        "html_parse_us": 800.0,
        "css_styles_cold_us": 50000.0,
        "css_styles_warm_us": 40000.0,
        "layout_in_us": 1200.0,
        "query_selector_us": 1000.0,
        "shields_check_ns": 550.0,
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
        "tool": "hyperion_bench",
        "generated_utc": "2026-12-24T12:00:00Z",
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
            "rustc_version": "rustc 1.99.0-nightly",
            "psl_source": "cargo-registry:psl-2.1.249",
        },
        "corpus": {
            "dom_nodes": 5000,
            "element_nodes": 3000,
            "display_none_elements": 1050,
            "display_none_pct": 35.0,
            "css_rules": 2500,
            "adopted_sheets": 12,
            "query_count": 500,
            "shields_urls": 200,
            "shields_blocked": 70,
            "shields_allowed": 130,
            "viewport": "1280x800",
        },
        "metrics": metrics,
    }


class HyperionBenchSchemaAndValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="hyperion-bench-test-")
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

        # Wrong schema_version
        bad_ver = _sample_report()
        bad_ver["schema_version"] = 999
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_ver)

        # Missing required metric
        missing_metric = _sample_report()
        del missing_metric["metrics"]["shields_check_ns"]
        with self.assertRaises(bench.BenchError):
            bench.validate_report(missing_metric)

        # Non-positive / NaN / boolean metric values
        for bad_val in (0.0, -5.0, float("nan"), float("inf"), True, "100"):
            with self.subTest(bad_val=bad_val):
                bad_rep = _sample_report()
                bad_rep["metrics"]["html_parse_us"]["p50"] = bad_val
                with self.assertRaises(bench.BenchError):
                    bench.validate_report(bad_rep)

        # Missing host_caveat
        no_caveat = _sample_report()
        no_caveat["metrics"]["layout_in_us"]["host_caveat"] = ""
        with self.assertRaises(bench.BenchError):
            bench.validate_report(no_caveat)


class HyperionBenchComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="hyperion-cmp-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_comparison_delta_math_and_speedup(self) -> None:
        base = _sample_report(
            {
                "html_parse_us": 1000.0,
                "css_styles_cold_us": 50000.0,
                "css_styles_warm_us": 40000.0,
                "layout_in_us": 2000.0,
                "query_selector_us": 1000.0,
                "shields_check_ns": 500.0,
            }
        )
        curr = _sample_report(
            {
                "html_parse_us": 500.0,      # 2.00x faster (-50%)
                "css_styles_cold_us": 10000.0,  # 5.00x faster (-80%)
                "css_styles_warm_us": 4000.0,   # 10.00x faster (-90%)
                "layout_in_us": 2000.0,      # 1.00x (0%)
                "query_selector_us": 1100.0,  # +10% (within 15% gate -> OK)
                "shields_check_ns": 250.0,   # 2.00x faster (-50%)
            },
            commit="deadbeef1234",
            branch="feat/faster",
        )
        comp = bench.compare_reports(base, curr, max_regression_pct=15.0)
        self.assertTrue(comp["passed"])
        self.assertEqual(comp["regressed_metrics"], [])
        by_key = {r["metric"]: r for r in comp["rows"]}
        self.assertAlmostEqual(by_key["html_parse_us"]["delta_pct"], -50.0, places=2)
        self.assertAlmostEqual(by_key["html_parse_us"]["speedup"], 2.0, places=3)
        self.assertEqual(by_key["html_parse_us"]["status"], "FASTER")
        self.assertAlmostEqual(by_key["css_styles_warm_us"]["speedup"], 10.0, places=3)
        self.assertEqual(by_key["query_selector_us"]["status"], "OK")
        expected_gm = (2.0 * 5.0 * 10.0 * 1.0 * (1000.0 / 1100.0) * 2.0) ** (1.0 / 6.0)
        self.assertAlmostEqual(comp["geomean_speedup"], expected_gm, places=2)

    def test_regression_gate_cli_exit_codes(self) -> None:
        base = _sample_report()
        # +15.0% exact boundary -> PASS (exit 0)
        at_limit = copy.deepcopy(base)
        at_limit["metrics"]["layout_in_us"]["p50"] = round(
            base["metrics"]["layout_in_us"]["p50"] * 1.15, 3
        )
        # +15.1% -> FAIL (exit 1)
        over_limit = copy.deepcopy(base)
        over_limit["metrics"]["layout_in_us"]["p50"] = round(
            base["metrics"]["layout_in_us"]["p50"] * 1.151, 3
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
        self.assertIn("layout_in_us", out_buf2.getvalue())

        # Malformed baseline via CLI returns exit code 2 (fail-closed)
        broken = self.tmp_path / "broken.json"
        broken.write_text("[]", encoding="utf-8")
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_err = bench.main(["--from-json", str(ok_path), "--compare", str(broken)])
        self.assertEqual(rc_err, 2)
        self.assertIn("Malformed baseline", err_buf.getvalue())


class HyperionBenchSvgTests(unittest.TestCase):
    def test_svg_well_formed_all_metrics_and_xss_escaped(self) -> None:
        xss_branch = 'feat/<script>alert("xss")</script>&\'test\''
        base = _sample_report(branch=xss_branch, commit="abc<&>\"'123")
        curr = _sample_report(
            {"css_styles_warm_us": 10000.0, "shields_check_ns": 700.0},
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


class HyperionBenchEndToEndSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="hyperion-e2e-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_quick_end_to_end_real_crates_and_svg(self) -> None:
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

        # Verify real corpus properties
        corpus = data["corpus"]
        self.assertGreaterEqual(corpus["dom_nodes"], 4500)
        self.assertLessEqual(corpus["dom_nodes"], 5500)
        self.assertGreaterEqual(corpus["display_none_pct"], 30.0)
        self.assertLessEqual(corpus["display_none_pct"], 40.0)
        self.assertEqual(corpus["css_rules"], 2500)
        self.assertEqual(corpus["adopted_sheets"], 12)
        self.assertEqual(corpus["query_count"], 500)
        self.assertEqual(corpus["shields_urls"], 200)
        self.assertGreater(corpus["shields_blocked"], 50)
        self.assertGreater(corpus["shields_allowed"], 100)

        for key in bench.METRIC_KEYS:
            m = data["metrics"][key]
            self.assertEqual(m["iters"], bench.QUICK_ITERS)
            self.assertGreater(m["min"], 0.0)
            self.assertGreaterEqual(m["p50"], m["min"])
            self.assertGreaterEqual(m["p99"], m["p50"])
            self.assertIn("not bare-metal x17", m["host_caveat"])

        # Verify SVG is valid XML and includes all metrics
        svg_root = ET.fromstring(out_svg.read_text(encoding="utf-8"))
        self.assertTrue(svg_root.tag.endswith("svg"))
        svg_text = "".join(svg_root.itertext())
        for key in bench.METRIC_KEYS:
            self.assertIn(key, svg_text)


if __name__ == "__main__":
    unittest.main()
