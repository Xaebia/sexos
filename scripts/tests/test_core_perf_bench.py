#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/core_perf_bench.py."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "scripts" / "core_perf_bench.py"
SPEC = importlib.util.spec_from_file_location("core_perf_bench", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules["core_perf_bench"] = bench
SPEC.loader.exec_module(bench)


def _sample_report(
    overrides: dict[str, float] | None = None,
    *,
    units: dict[str, str] | None = None,
    directions: dict[str, str] | None = None,
) -> dict:
    defaults = {
        "io_ring.spsc_latency_ns": 15.0,
        "io_ring.spsc_throughput_mops": 65.0,
        "speech.mel_10s_ms": 2.2,
    }
    default_units = {
        "io_ring.spsc_latency_ns": "ns",
        "io_ring.spsc_throughput_mops": "Mops/s",
        "speech.mel_10s_ms": "ms",
    }
    default_dirs = {
        "io_ring.spsc_latency_ns": "lower_is_better",
        "io_ring.spsc_throughput_mops": "higher_is_better",
        "speech.mel_10s_ms": "lower_is_better",
    }
    if overrides:
        defaults.update(overrides)
    if units:
        default_units.update(units)
    if directions:
        default_dirs.update(directions)

    benchmarks = {}
    for key, p50 in defaults.items():
        val = float(p50)
        if val > 0.0:
            samples = [
                round(val * 0.95, 4),
                round(val * 0.99, 4),
                round(val, 4),
                round(val * 1.01, 4),
                round(val * 1.10, 4),
            ]
            stats = bench.summarize_samples(samples)
        else:
            stats = {
                "iters": 5,
                "min": round(val, 4),
                "mean": round(val, 4),
                "p50": round(val, 4),
                "p99": round(val, 4),
                "samples": [round(val, 4)] * 5,
            }
        benchmarks[key] = {
            "suite": key.split(".", 1)[0].replace("_", "-"),
            "crate": "sex-io-ring" if key.startswith("io_ring") else "sex-speech",
            "unit": default_units.get(key, "us"),
            "direction": default_dirs.get(key, "lower_is_better"),
            "warmup": 1,
            **stats,
            "source": "unit_test",
        }

    return {
        "schema_version": bench.SCHEMA_VERSION,
        "tool": bench.TOOL_NAME,
        "generated_utc": "2026-12-25T08:00:00Z",
        "suites": ["io-ring", "speech"],
        "repo": {
            "path": str(REPO),
            "git_commit": "9080d99ac000",
            "git_branch": "feat/mv18-core-perf-gate",
            "git_dirty": False,
        },
        "environment": {
            "arch": "arm64",
            "os": "Darwin",
            "rustc_version": "rustc 1.99.0-nightly",
            "cargo_version": "cargo 1.99.0-nightly",
            "host_caveat": "host-arm64 (Darwin), not bare-metal SexOS",
        },
        "benchmarks": benchmarks,
    }


class CorePerfCliAndDryRunTests(unittest.TestCase):
    def test_script_is_executable(self) -> None:
        self.assertTrue(SCRIPT_PATH.is_file())
        self.assertTrue(os.access(SCRIPT_PATH, os.X_OK))
        try:
            ls_res = subprocess.run(
                ["git", "-C", str(REPO), "ls-files", "-s", "scripts/core_perf_bench.py"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            ls_res = None
        if ls_res is not None and ls_res.returncode == 0 and ls_res.stdout.strip():
            self.assertTrue(
                ls_res.stdout.startswith("100755 "),
                f"expected git mode 100755, got {ls_res.stdout!r}",
            )

    def test_real_list_and_dry_run_subprocess(self) -> None:
        res_list = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--list", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_list.returncode, 0, res_list.stderr)
        listed = json.loads(res_list.stdout)
        self.assertIn("io-ring", listed["suites"])
        self.assertIn("archive", listed["suites"])
        self.assertIn("fast", listed["meta_suites"])
        self.assertIn("all", listed["meta_suites"])

        res_dry = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--suite", "all", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_dry.returncode, 0, res_dry.stderr)
        plan = json.loads(res_dry.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["suites"], list(bench.ALL_CONCRETE_SUITES))
        self.assertGreaterEqual(len(plan["steps"]), len(bench.ALL_CONCRETE_SUITES))

        # Plain-text --list and --dry-run modes also succeed cleanly
        for argv in (["--list"], ["--dry-run"], ["--dry-run", "--suite", "io-ring,archive"]):
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bench.main(argv)
                self.assertEqual(rc, 0)
                self.assertTrue(buf.getvalue().strip())

    def test_unknown_suite_and_dry_run_conflicts_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="core-perf-cli-") as td:
            out_path = Path(td) / "out.json"
            for argv in (
                ["--suite", "nonexistent-suite"],
                ["--dry-run", "--output", str(out_path)],
                ["--dry-run", "--compare", str(out_path)],
                ["--warmup", "-1"],
                ["--iters", "0"],
                ["--max-regression", "-0.1"],
                ["--max-regression", "nan"],
                ["--max-regression", "inf"],
            ):
                with self.subTest(argv=argv):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = bench.main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn("error:", err.getvalue())


class CorePerfValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="core-perf-val-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_valid_report_passes(self) -> None:
        rep = _sample_report()
        validated = bench.validate_report(rep)
        self.assertEqual(validated["schema_version"], 1)

    def test_summarize_samples_warmup_median_p99(self) -> None:
        s = bench.summarize_samples([30.0, 10.0, 20.0, 50.0, 40.0])
        self.assertEqual(s["iters"], 5)
        self.assertEqual(s["min"], 10.0)
        self.assertEqual(s["mean"], 30.0)
        self.assertEqual(s["p50"], 30.0)
        self.assertEqual(s["p99"], 50.0)

        s_even = bench.summarize_samples([40.0, 10.0, 20.0, 30.0])
        self.assertEqual(s_even["p50"], 25.0)
        self.assertEqual(s_even["p99"], 40.0)

        for bad in ([], [0.0], [-1.0], [float("nan")], [float("inf")], [True]):
            with self.subTest(bad=bad):
                with self.assertRaises(bench.BenchError):
                    bench.summarize_samples(bad)

    def test_rejects_nan_inf_bool_negative_zero_and_bad_quantiles(self) -> None:
        for bad_val in (0, 0.0, -5.0, float("nan"), float("inf"), float("-inf"), True, False, "15.0", None):
            for stat in ("min", "mean", "p50", "p99"):
                with self.subTest(stat=stat, bad_val=bad_val):
                    rep = _sample_report()
                    rep["benchmarks"]["io_ring.spsc_latency_ns"][stat] = bad_val
                    with self.assertRaises(bench.BenchError):
                        bench.validate_report(rep)

        # Samples containing invalid values or wrong length
        for bad_samples in (
            [15.0, 15.0, 15.0, 15.0],
            [15.0, 15.0, 0.0, 15.0, 15.0],
            [15.0, 15.0, -1.0, 15.0, 15.0],
            [15.0, 15.0, float("nan"), 15.0, 15.0],
            [15.0, 15.0, True, 15.0, 15.0],
        ):
            with self.subTest(bad_samples=bad_samples):
                rep = _sample_report()
                rep["benchmarks"]["io_ring.spsc_latency_ns"]["samples"] = bad_samples
                with self.assertRaises(bench.BenchError):
                    bench.validate_report(rep)

        # Quantile monotonicity violations
        bad_min = _sample_report()
        bad_min["benchmarks"]["io_ring.spsc_latency_ns"]["min"] = 999.0
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_min)

        bad_p99 = _sample_report()
        bad_p99["benchmarks"]["io_ring.spsc_latency_ns"]["p99"] = 1.0
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_p99)

        # Bad bool / wrong schema_version / bad tool / bad direction
        for bad_sv in (0, 2, True, False, "1", None):
            rep = _sample_report()
            rep["schema_version"] = bad_sv
            with self.assertRaises(bench.BenchError):
                bench.validate_report(rep)

        bad_dir = _sample_report()
        bad_dir["benchmarks"]["io_ring.spsc_latency_ns"]["direction"] = "sideways"
        with self.assertRaises(bench.BenchError):
            bench.validate_report(bad_dir)

    def test_rejects_corrupt_nonfinite_json_and_oversized_files(self) -> None:
        # Missing file & directory
        with self.assertRaises(bench.BenchError):
            bench.load_report(self.tmp_path / "does_not_exist.json")
        with self.assertRaises(bench.BenchError):
            bench.load_report(self.tmp_path)

        # Empty & corrupt JSON
        empty = self.tmp_path / "empty.json"
        empty.write_text("", encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.load_report(empty)

        corrupt = self.tmp_path / "corrupt.json"
        corrupt.write_text("{broken json", encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.load_report(corrupt)

        # Raw JSON NaN / Infinity tokens rejected by parse_constant
        for literal in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(literal=literal):
                raw_rep = json.dumps(_sample_report()).replace("15.0", literal, 1)
                p = self.tmp_path / f"nonfinite_{literal}.json"
                p.write_text(raw_rep, encoding="utf-8")
                with self.assertRaises(bench.BenchError):
                    bench.load_report(p)

        # Oversized file rejected via bounded read(MAX_JSON_BYTES + 1)
        oversized = self.tmp_path / "oversized.json"
        oversized.write_text("{" + (" " * 16) + "}", encoding="utf-8")
        with mock.patch.object(bench, "MAX_JSON_BYTES", 4):
            with self.assertRaises(bench.BenchError) as ctx:
                bench.load_report(oversized)
            self.assertIn("Oversized", str(ctx.exception))

    def test_rejects_duplicate_json_keys(self) -> None:
        raw_base = json.dumps(_sample_report())
        dup_p50 = raw_base.replace('"p50": 15.0', '"p50": 15.0, "p50": 14.0', 1)
        p_dup_stat = self.tmp_path / "dup_p50.json"
        p_dup_stat.write_text(dup_p50, encoding="utf-8")
        with self.assertRaises(bench.BenchError) as ctx1:
            bench.load_report(p_dup_stat)
        self.assertIn("Duplicate JSON key", str(ctx1.exception))

        dup_bench = raw_base.replace(
            '"speech.mel_10s_ms":',
            '"io_ring.spsc_latency_ns": {"stub": 1}, "speech.mel_10s_ms":',
            1,
        )
        # Put duplicate benchmark key cleanly by duplicating speech.mel_10s_ms entry
        rep = _sample_report()
        entry_json = json.dumps(rep["benchmarks"]["speech.mel_10s_ms"])
        dup_bench = raw_base.replace(
            '"speech.mel_10s_ms": ' + entry_json,
            '"speech.mel_10s_ms": ' + entry_json + ', "speech.mel_10s_ms": ' + entry_json,
            1,
        )
        p_dup_bench = self.tmp_path / "dup_bench.json"
        p_dup_bench.write_text(dup_bench, encoding="utf-8")
        with self.assertRaises(bench.BenchError) as ctx2:
            bench.load_report(p_dup_bench)
        self.assertIn("Duplicate JSON key", str(ctx2.exception))

        valid_p = self.tmp_path / "valid.json"
        valid_p.write_text(raw_base, encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = bench.main(["--input", str(valid_p), "--compare", str(p_dup_stat)])
        self.assertEqual(rc, 2)
        self.assertIn("Duplicate JSON key", err.getvalue())

    def test_rejects_samples_reconciliation_and_suite_mismatches(self) -> None:
        # Modified summary stat that disagrees with samples (even while ordered)
        rep_bad_mean = _sample_report()
        rep_bad_mean["benchmarks"]["io_ring.spsc_latency_ns"]["mean"] = 15.0
        with self.assertRaises(bench.BenchError) as ctx1:
            bench.validate_report(rep_bad_mean)
        self.assertIn("does not match samples summary", str(ctx1.exception))

        # Modified samples that change actual median without updating p50
        rep_bad_samples = _sample_report()
        rep_bad_samples["benchmarks"]["io_ring.spsc_latency_ns"]["samples"] = [
            14.25, 14.25, 16.49, 16.49, 16.5
        ]
        with self.assertRaises(bench.BenchError) as ctx2:
            bench.validate_report(rep_bad_samples)
        self.assertIn("does not match samples summary", str(ctx2.exception))

        # Duplicate suite in 'suites'
        rep_dup_suite = _sample_report()
        rep_dup_suite["suites"] = ["io-ring", "io-ring", "speech"]
        with self.assertRaises(bench.BenchError) as ctx3:
            bench.validate_report(rep_dup_suite)
        self.assertIn("duplicate suite", str(ctx3.exception))

        # Missing/extra suite relative to benchmarks
        rep_extra_suite = _sample_report()
        rep_extra_suite["suites"] = ["io-ring", "speech", "archive"]
        with self.assertRaises(bench.BenchError) as ctx4:
            bench.validate_report(rep_extra_suite)
        self.assertIn("does not match benchmark suites", str(ctx4.exception))


class CorePerfComparisonAndGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="core-perf-cmp-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def _write(self, name: str, payload: dict) -> Path:
        p = self.tmp_path / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_regression_pass_and_fail_both_directions(self) -> None:
        base = _sample_report(
            {
                "io_ring.spsc_latency_ns": 100.0,
                "io_ring.spsc_throughput_mops": 100.0,
                "speech.mel_10s_ms": 10.0,
            }
        )
        # Exact 15% boundary for both lower_is_better (+15%) and higher_is_better (-15%) -> PASS
        at_limit = _sample_report(
            {
                "io_ring.spsc_latency_ns": 115.0,
                "io_ring.spsc_throughput_mops": 85.0,
                "speech.mel_10s_ms": 8.0,
            }
        )
        comp_ok = bench.compare_reports(base, at_limit, max_regression_pct=15.0)
        self.assertTrue(comp_ok["passed"])
        self.assertEqual(comp_ok["regressed_benchmarks"], [])

        # Exceeds 15% on lower_is_better -> FAIL
        reg_lat = _sample_report(
            {
                "io_ring.spsc_latency_ns": 115.1,
                "io_ring.spsc_throughput_mops": 100.0,
                "speech.mel_10s_ms": 10.0,
            }
        )
        comp_fail_lat = bench.compare_reports(base, reg_lat, max_regression_pct=15.0)
        self.assertFalse(comp_fail_lat["passed"])
        self.assertEqual(comp_fail_lat["regressed_benchmarks"], ["io_ring.spsc_latency_ns"])

        # Exceeds 15% drop on higher_is_better -> FAIL
        reg_tput = _sample_report(
            {
                "io_ring.spsc_latency_ns": 100.0,
                "io_ring.spsc_throughput_mops": 84.9,
                "speech.mel_10s_ms": 10.0,
            }
        )
        comp_fail_tput = bench.compare_reports(base, reg_tput, max_regression_pct=15.0)
        self.assertFalse(comp_fail_tput["passed"])
        self.assertEqual(comp_fail_tput["regressed_benchmarks"], ["io_ring.spsc_throughput_mops"])

        # CLI exit codes: 0 on pass, 1 on regression, writes comparison JSON to --output
        base_p = self._write("base.json", base)
        ok_p = self._write("ok.json", at_limit)
        bad_p = self._write("bad.json", reg_lat)
        out_ok = self.tmp_path / "out_ok.json"
        out_bad = self.tmp_path / "out_bad.json"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ok = bench.main(
                ["--input", str(ok_p), "--compare", str(base_p), "--output", str(out_ok)]
            )
        self.assertEqual(rc_ok, 0)
        self.assertIn("Gate: PASS", buf.getvalue())
        self.assertTrue(json.loads(out_ok.read_text(encoding="utf-8"))["comparison"]["passed"])

        buf_fail = io.StringIO()
        with contextlib.redirect_stdout(buf_fail):
            rc_fail = bench.main(
                ["--input", str(bad_p), "--compare", str(base_p), "--output", str(out_bad)]
            )
        self.assertEqual(rc_fail, 1)
        self.assertIn("REGRESSION", buf_fail.getvalue())
        self.assertFalse(json.loads(out_bad.read_text(encoding="utf-8"))["comparison"]["passed"])

    def test_missing_or_mismatched_keys_and_units_rejected(self) -> None:
        base = _sample_report()

        # Missing key in current (valid single-suite report compared against 2-suite baseline)
        missing_cur = copy.deepcopy(base)
        del missing_cur["benchmarks"]["speech.mel_10s_ms"]
        missing_cur["suites"] = ["io-ring"]
        with self.assertRaises(bench.BenchError) as ctx1:
            bench.compare_reports(base, missing_cur)
        self.assertIn("missing in current", str(ctx1.exception))

        # Extra key in current (missing in baseline)
        extra_cur = copy.deepcopy(base)
        extra_cur["benchmarks"]["extra.metric_us"] = copy.deepcopy(
            base["benchmarks"]["speech.mel_10s_ms"]
        )
        with self.assertRaises(bench.BenchError) as ctx2:
            bench.compare_reports(base, extra_cur)
        self.assertIn("missing in baseline", str(ctx2.exception))

        # Unit mismatch
        bad_unit = _sample_report(units={"speech.mel_10s_ms": "us"})
        with self.assertRaises(bench.BenchError) as ctx3:
            bench.compare_reports(base, bad_unit)
        self.assertIn("Unit mismatch", str(ctx3.exception))

        # Direction mismatch
        bad_dir = _sample_report(directions={"speech.mel_10s_ms": "higher_is_better"})
        with self.assertRaises(bench.BenchError) as ctx4:
            bench.compare_reports(base, bad_dir)
        self.assertIn("Direction mismatch", str(ctx4.exception))

        # CLI returns exit code 2 for key/unit mismatch
        base_p = self._write("b.json", base)
        unit_p = self._write("u.json", bad_unit)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = bench.main(["--input", str(unit_p), "--compare", str(base_p)])
        self.assertEqual(rc, 2)
        self.assertIn("Unit mismatch", err.getvalue())

    def test_zero_baseline_rejected_fail_closed(self) -> None:
        zero_base = _sample_report({"speech.mel_10s_ms": 0.0})
        zero_base["benchmarks"]["speech.mel_10s_ms"]["min"] = 0.0
        zero_base["benchmarks"]["speech.mel_10s_ms"]["mean"] = 0.0
        zero_base["benchmarks"]["speech.mel_10s_ms"]["p99"] = 0.0
        zero_base["benchmarks"]["speech.mel_10s_ms"]["samples"] = [0.0] * 5

        cur = _sample_report()
        zero_p = self._write("zero_base.json", zero_base)
        cur_p = self._write("cur.json", cur)

        with self.assertRaises(bench.BenchError):
            bench.compare_reports(zero_base, cur)

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = bench.main(["--input", str(cur_p), "--compare", str(zero_p)])
        self.assertEqual(rc, 2)
        self.assertIn("error:", err.getvalue())


class CorePerfOutputParserTests(unittest.TestCase):
    def test_parsers_extract_real_cargo_outputs(self) -> None:
        self.assertEqual(
            bench.parse_io_ring_output(
                "[sex-io-ring.bench] ops=1000000 batch=32 elapsed=13.936ms throughput=71.76 Mops/s latency=13.9 ns/op"
            ),
            {"io_ring.spsc_latency_ns": 13.9, "io_ring.spsc_throughput_mops": 71.76},
        )
        self.assertEqual(
            bench.parse_speech_output(
                "BENCH_RESULT mel_10s_ms=2.221 (ref=123.724, 55.7x) mel_30s_ms=6.077 "
                "decode_32x4_50k_ms=72.239 (ref=285.223, 3.9x) decode_32x4_1k_ms=1.115 (ref=5.302, 4.8x)"
            ),
            {
                "speech.mel_10s_ms": 2.221,
                "speech.mel_30s_ms": 6.077,
                "speech.decode_32x4_50k_ms": 72.239,
                "speech.decode_32x4_1k_ms": 1.115,
            },
        )
        self.assertEqual(
            bench.parse_image_hotpaths_output(
                "[image_perf] fit_within 2048x1536->512x384 opaque=0.312ms alpha=0.771ms | "
                "1200x900->800x600 opaque=1.273ms | gif noise 200x=6.235ms (31.2us/decode)"
            ),
            {
                "image.fit_2k_opaque_ms": 0.312,
                "image.fit_2k_alpha_ms": 0.771,
                "image.gif_noise_decode_us": 31.2,
            },
        )
        self.assertEqual(
            bench.parse_bobbin_regalloc_output(
                "MV15-RDNA35 debug bench (4096 insts, 254 active + 1 reserved = 255 VGPRs, 4348 vregs): "
                "BEFORE=1626.5 us, AFTER=120.9 us, SPEEDUP=13.46x"
            ),
            {"bobbin.rdna35_regalloc_4096_us": 120.9},
        )
        self.assertEqual(
            bench.parse_js_shape_ic_output(
                "shape_ic bench (200000 iters): mono_ic=1.55 ns/op (310000 ns), chain_walk=26.68 ns/op (5336334 ns)"
            ),
            {"js.shape_ic_mono_ns": 1.55},
        )
        self.assertEqual(
            bench.parse_image_view_output(
                "\n".join(
                    [
                        "[BENCH] view_into 4K->1080p pct=75 (zoom<1 pan):",
                        "  BEFORE min=1059.6us p50=1294.6us p99=2101.6us",
                        "  AFTER  min=453.4us p50=576.5us p99=1780.2us",
                        "[BENCH] view_into 4K->1080p pct=100 (1:1 pan):",
                        "  AFTER  min=158.8us p50=177.9us p99=418.4us",
                        "[BENCH] view_into 4K->1080p pct=150 (zoom>1 pan):",
                        "  AFTER  min=330.6us p50=341.5us p99=428.6us",
                        "[BENCH] rotate_into 2048x1536 90deg:",
                        "  AFTER  min=911.9us p50=1145.2us p99=1446.0us",
                        "[BENCH] rotate_into 2048x1536 270deg:",
                        "  AFTER  min=969.1us p50=1153.1us p99=1407.6us",
                    ]
                )
            ),
            {
                "image.view_4k_pct75_us": 576.5,
                "image.view_4k_pct100_us": 177.9,
                "image.view_4k_pct150_us": 341.5,
                "image.rotate_2k_90deg_us": 1145.2,
                "image.rotate_2k_270deg_us": 1153.1,
            },
        )
        self.assertEqual(
            bench.parse_font_shaper_atlas_output(
                "\n".join(
                    [
                        "[BENCH] shaper_fast_shape: 0.50 us/para",
                        "[BENCH] shaper_fast_wrap: 0.87 us/para",
                        "[BENCH] glyph_atlas_hit: 1.77 ns/lookup",
                        "[BENCH] glyph_atlas_get_or_insert: 145.52 ns/op",
                    ]
                )
            ),
            {
                "font.shaper_fast_shape_us": 0.50,
                "font.shaper_fast_wrap_us": 0.87,
                "font.glyph_atlas_hit_ns": 1.77,
                "font.glyph_atlas_insert_ns": 145.52,
            },
        )
        self.assertEqual(
            bench.parse_font_raster_paired_output(
                "\n".join(
                    [
                        "[PAIRED] raster_64_quads_32x32: BEFORE 88.10 us -> AFTER 11.40 us (7.73x)",
                        "[PAIRED] stem_darken_32x32: BEFORE 3800.00 ns -> AFTER 479.43 ns (7.93x)",
                    ]
                )
            ),
            {
                "font.raster_64_quads_us": 11.40,
                "font.stem_darken_32x32_ns": 479.43,
            },
        )
        self.assertEqual(
            bench.parse_js_code_cache_output(
                "\n".join(
                    [
                        "[bench] 1_hot_lookups_512x5000                     min=  2850.96us  p50=  3633.21us  p99=  5075.08us",
                        "[bench] 2_lru_insert_evict_2000_cap512             min=   117.88us  p50=   240.58us  p99=   395.42us",
                        "[bench] 3_seen_insert_evict_6096_plus_dups         min=    82.29us  p50=   103.75us  p99=   404.96us",
                        "[bench] 4_hex_key_partition_5000                   min=   304.33us  p50=   472.79us  p99=   644.29us",
                        "[bench] 5_combined_session_mix                     min=  3048.42us  p50=  3841.96us  p99=  5618.25us",
                    ]
                )
            ),
            {
                "js.code_cache_hot_lookups_us": 3633.21,
                "js.code_cache_lru_evict_us": 240.58,
                "js.code_cache_seen_churn_us": 103.75,
                "js.code_cache_hex_partition_us": 472.79,
                "js.code_cache_combined_us": 3841.96,
            },
        )
        self.assertEqual(
            bench.parse_textedit_velocity_output(
                "\n".join(
                    [
                        "BENCH find::next 4MiB mid (exact)            min=     12.34 us  p50=     13.45 us  p99=     15.67 us",
                        "BENCH find::all 4MiB (exact, ~22k hits)      min=     80.00 us  p50=     82.00 us  p99=     90.00 us",
                        "BENCH highlight::line 10k Rust lines         min=    400.00 us  p50=    420.00 us  p99=    450.00 us",
                        "BENCH Highlighter::visible 40L @5000/10k     min=      5.00 us  p50=      5.50 us  p99=      6.00 us",
                        "BENCH RichEditor 200 cursor-nav keys (16KiB) min=     10.00 us  p50=     11.00 us  p99=     12.00 us",
                        "BENCH wrap::rows 1000 lines (180B @ 80c)     min=     25.00 us  p50=     27.00 us  p99=     30.00 us",
                    ]
                )
            ),
            {
                "textedit.find_next_4mib_mid_us": 13.45,
                "textedit.find_all_4mib_us": 82.00,
                "textedit.highlight_10k_lines_us": 420.00,
                "textedit.highlight_visible_40l_us": 5.50,
                "textedit.rich_editor_200_nav_us": 11.00,
                "textedit.wrap_1000_lines_us": 27.00,
            },
        )

    def test_cli_suite_output_with_mocked_runner(self) -> None:
        fake_report = _sample_report()
        with tempfile.TemporaryDirectory(prefix="core-perf-mock-") as td:
            out_path = Path(td) / "report.json"
            buf = io.StringIO()
            with mock.patch.object(bench, "run_suites", return_value=fake_report) as mocked:
                with contextlib.redirect_stdout(buf):
                    rc = bench.main(
                        ["--suite", "io-ring", "--output", str(out_path), "--json"]
                    )
            self.assertEqual(rc, 0)
            mocked.assert_called_once()
            written = bench.load_report(out_path, label="written report")
            self.assertEqual(written["benchmarks"]["io_ring.spsc_latency_ns"]["p50"], 15.0)
            self.assertEqual(json.loads(buf.getvalue())["tool"], bench.TOOL_NAME)

    def test_parsers_reject_nonfinite_missing_or_duplicate_values(self) -> None:
        with self.assertRaises(bench.BenchError):
            bench.parse_io_ring_output("no bench marker here")
        with self.assertRaises(bench.BenchError):
            bench.parse_io_ring_output(
                "[sex-io-ring.bench] ops=1000000 batch=32 elapsed=1.0ms throughput=NaN Mops/s latency=10.0 ns/op"
            )
        with self.assertRaises(bench.BenchError):
            bench.parse_speech_output(
                "BENCH_RESULT mel_10s_ms=0.0 (ref=1, 1x) mel_30s_ms=1.0 decode_32x4_50k_ms=2.0 (ref=3, 1x) decode_32x4_1k_ms=1.0"
            )
        with self.assertRaises(bench.BenchError) as ctx_js:
            bench.parse_js_code_cache_output(
                "\n".join(
                    [
                        "[bench] 1_hot_lookups_512x5000 min=1.0us p50=2.0us p99=3.0us",
                        "[bench] 1_hot_lookups_512x5000 min=1.0us p50=2.5us p99=3.0us",
                    ]
                )
            )
        self.assertIn("Duplicate metric marker", str(ctx_js.exception))

        with self.assertRaises(bench.BenchError) as ctx_te:
            bench.parse_textedit_velocity_output(
                "\n".join(
                    [
                        "BENCH find::next 4MiB mid (exact) min=1.0 us p50=2.0 us p99=3.0 us",
                        "BENCH find::next 4MiB mid (exact) min=1.0 us p50=2.5 us p99=3.0 us",
                    ]
                )
            )
        self.assertIn("Duplicate metric marker", str(ctx_te.exception))

        with self.assertRaises(bench.BenchError) as ctx_img:
            bench.parse_image_view_output(
                "\n".join(
                    [
                        "[BENCH] rotate_into 2048x1536 90deg:",
                        "  AFTER min=1.0us p50=2.0us p99=3.0us",
                        "[BENCH] rotate_into 2048x1536 90deg:",
                        "  AFTER min=1.0us p50=2.5us p99=3.0us",
                    ]
                )
            )
        self.assertIn("Duplicate metric marker", str(ctx_img.exception))

    def test_ephemeral_release_bin_path_respects_cargo_build_target(self) -> None:
        base_target = Path("/tmp/example-target")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CARGO_BUILD_TARGET", None)
            self.assertEqual(
                bench._ephemeral_release_bin_path(base_target, "harness"),
                base_target / "release" / "harness",
            )
        with mock.patch.dict(os.environ, {"CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu"}):
            self.assertEqual(
                bench._ephemeral_release_bin_path(base_target, "harness"),
                base_target / "x86_64-unknown-linux-gnu" / "release" / "harness",
            )

    def test_ephemeral_micro_suites_cleans_tmpdir_on_sigterm(self) -> None:
        import signal
        import textwrap

        prev = signal.getsignal(signal.SIGTERM)
        script = textwrap.dedent(
            f"""\
            import importlib.util
            import os
            import signal
            import sys
            import tempfile
            from pathlib import Path

            spec = importlib.util.spec_from_file_location("cpb", {str(SCRIPT_PATH)!r})
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            spec.loader.exec_module(m)
            td_file = Path(os.environ["TRACK_FILE"])
            orig_mk = tempfile.mkdtemp

            def mk(*a, **kw):
                d = orig_mk(*a, **kw)
                td_file.write_text(d, encoding="utf-8")
                return d

            tempfile.mkdtemp = mk
            m._run_subprocess = lambda *a, **kw: os.kill(os.getpid(), signal.SIGTERM)
            m.run_ephemeral_micro_suites(["voice"], repo=Path("."), target_dir=None, warmup=0, iters=1)
            """
        )
        with tempfile.TemporaryDirectory(prefix="core-perf-sigterm-") as td:
            track = Path(td) / "tmpdir_path.txt"
            env = dict(os.environ, TRACK_FILE=str(track))
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, -signal.SIGTERM, proc.stderr)
            created = Path(track.read_text(encoding="utf-8").strip())
            self.assertFalse(created.exists(), f"SIGTERM left tmp_dir behind: {created}")
        self.assertEqual(signal.getsignal(signal.SIGTERM), prev)


if __name__ == "__main__":
    unittest.main()
