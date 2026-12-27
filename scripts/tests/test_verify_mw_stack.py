#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/x17/verify_mw_stack.py."""
from __future__ import annotations

import http.client
import http.server
import io
import json
import socket
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "x17"))

import verify_mw_stack as mod  # noqa: E402

SAMPLE_LOG = "\r\n".join([
    "\x1b[32m[boot]\x1b[0m noisy serial banner",
    "remote> run +net kaleidoscope https://en.wikipedia.org/wiki/Main_Page",
    "[web.pace] ms=1000 frames=0 busy_ms=14 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=986",
    "remote> run +net kaleidoscope https://www.youtube.com/watch?v=abc",
    "[web.pace] ms=1000 frames=60 busy_ms=180 events=12 worst_event_ms=9 ticks=60 worst_tick_ms=12 poll=m1/f2+0/p1+0/w0 quiet=0",
    "remote> run +net kaleidoscope https://x.com/home",
    "[web.pace] ms=1000 frames=0 busy_ms=22 events=1 worst_event_ms=3 ticks=2 worst_tick_ms=2 poll=m0/f0+0/p0+0/w0 quiet=950",
    "interleaved garbage \x07\x1b[1;33mWARN\x1b[0m random line",
    "[rayshouse.rq] device ready ms=12",
    "[rayshouse.rq] pipeline ready ms=632",
    "[rayshouse.rq] step=1 opaque hits=136/136 wrong=0 build_ms=1.20 trace_ms=0.45",
    "[rayshouse.rq] step=2 tlas_update hits=152/152 wrong=0 build_ms=0.30 trace_ms=0.41",
    "[rayshouse.rq] PASS total_ms=650",
    "[nvk.rtpipe] pipeline=1 ms=632",
    "[nvk.rtpipe] cache hit=0 bytes=16384 load_ms=12 save_ms=4",
    "[nvk.rtpipe] pass=1 traced build_ms=1 trace_ms=2",
    "[nvk.rtpipe] pass=1 opaque hits=136 wrong=0 max_dt=0.000100 build_ms=1 trace_ms=2",
    "[nvk.rtpipe] pipeline=1 ms=45",
    "[nvk.rtpipe] cache hit=1 bytes=16384 load_ms=4 save_ms=0",
    "[nvk.rtpipe] pass=2 alpha hits=152 wrong=0 max_dt=0.000100 build_ms=1 trace_ms=2",
    "[nvk.rtpipe] complete",
    "[zebra] read @/data/zebra/model2.gguf: 1000 MiB in 1.0 s",
    "[sexdrive.nvme.batch] n=8 op=READ bytes=1048576 commands=1 in_flight_max=1 doorbells=1 limit=32 dma=loan total_mcycles=12 total_waits=8 total_mib=8 sleeps=0",
    "[sexdrive.nvme.wait] cid=7 head=7 phase=1 polls=4 turns=0 elapsed_ticks=0 result=Ok(())",
    "[sexdrive.nvme.wait] cid=8 head=8 phase=1 polls=6 turns=0 elapsed_ticks=0 result=Ok(())",
    "[sexdrive.nvme.wait] cid=9 head=9 phase=1 polls=100 turns=0 elapsed_ticks=1 result=Ok(())",
    "[sexdrive.nvme.poll.end] path=typed cid=10 found=1 status=0x0 cq_head=10 phase=1 polls=5",
    "[bobbinsuite] case=zebra_matvec_q4k result=pass values=6 wrong=0 worst_e9=12 bytes=2048 regs=32 shared=128 compile_ms=3 gpu_ms=1 fence_ok=true",
    "[bobbinsuite] case=satin_api result=pass wrong=0 error=none ms=4",
    "[bobbinsuite] case=satin_images result=pass wrong=0 error=none ms=5",
    "[bobbinsuite] complete passed=53/53 skipped=0 ms=420",
    "score boot firmware_ms=239000 kernel_to_desktop_ms=800 desktop_ms=239800 tsc_mhz=2496",
    "score mem free_mib=30300 kernel_heap_kib=1200 programs_mib=40 programs_peak_mib=64",
    "score launch name=jot us=45000 ms=45",
    "score idle pct_x10=950 cores=16 over_ms=2000",
    "score syscalls domains=12 dt_ms=0 syscalls_per_s=0 total_syscalls=1000 top5=baseline",
    "score syscalls domains=12 dt_ms=10000 syscalls_per_s=1420 total_syscalls=15200 top5=pd3:800",
    "score power mw=40000 samples=6 remaining_mwh=60000 on_battery=0",
    "score power mw=9200 samples=6 remaining_mwh=59500 on_battery=1",
]) + "\r\n"


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = mod.main(args)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class VerifyMwStackTests(unittest.TestCase):
    def test_v637_builtin_baselines_trace_to_history_jsonl(self) -> None:
        hist_path = ROOT / "docs" / "perf" / "x17" / "history.jsonl"
        rows = [json.loads(line) for line in hist_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        v637 = next(r for r in rows if r["image"] == "test/x17-581-v637")
        m, extra = v637["metrics"], v637["extra"]
        expected = {
            "boot_os_ms": float(m["boot_os_ms"]),
            "disk_read_mib_s": float(m["disk_read_mib_s"]),
            "idle_pct": float(m["idle_pct"]),
            "launch_editor_ms": float(m["launch_editor_ms"]),
            "score_mem_free_mib": float(extra["free_mib"]),
            "bobbinsuite_pass_ratio": 1.0,
        }
        self.assertEqual(extra["bobbinsuite_passed"], "53/53")
        for spec in mod.DEFAULT_METRICS:
            if spec.baseline is not None:
                self.assertIn(spec.key, expected, f"Non-null baseline {spec.key} lacks v637 provenance")
                self.assertAlmostEqual(spec.baseline, expected[spec.key], places=6)
                self.assertIn("docs/perf/x17/history.jsonl:2", spec.source)
            else:
                self.assertIn("unbaselined", spec.source)
        self.assertIsNone(mod.DEFAULT_SPECS_BY_KEY["score_power_mw"].baseline)
        self.assertIsNone(mod.DEFAULT_SPECS_BY_KEY["rayshouse_pipeline_ms"].baseline)

    def test_parse_full_synthetic_serial_log_and_cold_vs_warm_split(self) -> None:
        parsed = mod.parse_log_text(SAMPLE_LOG)
        self.assertEqual(parsed["correctness_failures"], [])
        self.assertEqual(parsed["details"]["rayshouse_cache_hits"], 1)
        self.assertEqual(parsed["details"]["rayshouse_cache_misses"], 1)
        self.assertEqual(parsed["details"]["power_ac_samples_skipped"], 1)
        self.assertEqual(parsed["details"]["nvme_dma_modes"], ["loan"])
        self.assertEqual(set(parsed["details"]["web_sites"].keys()), {"wikipedia", "youtube", "x"})
        # P1-4: cold vs warm SXPC never conflated.
        self.assertEqual(parsed["samples"]["nvk_rtpipe_pipeline_cold_ms"], [632.0])
        self.assertEqual(parsed["samples"]["nvk_rtpipe_pipeline_warm_ms"], [45.0])
        self.assertEqual(parsed["samples"]["nvk_rtpipe_cache_cold_load_ms"], [12.0])
        self.assertEqual(parsed["samples"]["nvk_rtpipe_cache_warm_load_ms"], [4.0])
        self.assertEqual(parsed["samples"]["score_power_mw"], [9200.0])
        self.assertEqual(parsed["samples"]["idle_syscalls_per_s"], [1420.0])
        self.assertEqual(parsed["samples"]["nvme_wait_polls"], [4.0, 6.0, 100.0, 5.0])

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "x17.log"
            json_med = Path(tmp) / "med.json"
            json_lat = Path(tmp) / "lat.json"
            md_out = Path(tmp) / "report.md"
            svg_out = Path(tmp) / "report.svg"
            log_path.write_text(SAMPLE_LOG, encoding="utf-8")

            rc, out, err = _run_cli([
                "--log", str(log_path),
                "--json-out", str(json_med),
                "--md-out", str(md_out),
                "--svg-out", str(svg_out),
                "--require-all",
            ])
            self.assertEqual(rc, 0, f"stderr={err} stdout={out}")
            report = json.loads(json_med.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["counts"]["MISSING"], 0)
            self.assertEqual(report["counts"]["REGRESSED"], 0)
            self.assertAlmostEqual(report["metrics"]["nvme_wait_polls"], 5.5)
            self.assertAlmostEqual(report["metrics"]["nvk_rtpipe_pipeline_cold_ms"], 632.0)
            self.assertAlmostEqual(report["metrics"]["nvk_rtpipe_pipeline_warm_ms"], 45.0)
            svg_root = ET.fromstring(svg_out.read_text(encoding="utf-8"))
            self.assertTrue(svg_root.tag.endswith("svg"))

            rc2, _, _ = _run_cli(["--log", str(log_path), "--aggregation", "latest", "--json-out", str(json_lat)])
            self.assertEqual(rc2, 0)
            self.assertAlmostEqual(json.loads(json_lat.read_text(encoding="utf-8"))["metrics"]["nvme_wait_polls"], 5.0)

            rc3, _, _ = _run_cli(["--json-in", str(json_med), "--require-all"])
            self.assertEqual(rc3, 0)

    def test_p0_1_nvk_rtpipe_real_opaque_alpha_wrong_detected(self) -> None:
        log = (
            "[nvk.rtpipe] pass=1 opaque hits=135 wrong=1 max_dt=0.010000 build_ms=1 trace_ms=2\n"
            "[nvk.rtpipe] pass=2 alpha hits=150 wrong=2 max_dt=0.020000 build_ms=1 trace_ms=2\n"
        )
        parsed = mod.parse_log_text(log)
        self.assertEqual(len(parsed["correctness_failures"]), 2)
        self.assertTrue(any("label=opaque wrong=1" in f for f in parsed["correctness_failures"]))
        self.assertTrue(any("label=alpha wrong=2" in f for f in parsed["correctness_failures"]))

    def test_p0_2_bobbinsuite_real_failure_lines_detected(self) -> None:
        log = "\n".join([
            "[bobbinsuite] case=zebra_matvec_q4k result=fail reason=compile",
            "[bobbinsuite] case=big_kernel result=fail reason=code_too_big bytes=99999",
            "[bobbinsuite] case=satin_api result=fail wrong=3 error=bad ms=10",
            "[bobbinsuite] case=satin_images result=fail wrong=1 error=mismatch ms=12",
            "[bobbinsuite] stopped step=offer reason=refused",
            "[bobbinsuite.fatal] panic at src/main.rs:42",
        ])
        parsed = mod.parse_log_text(log)
        self.assertEqual(len(parsed["correctness_failures"]), 6)

    def test_p1_2_real_subsystem_failure_lines_detected(self) -> None:
        log = "\n".join([
            "[rayshouse.rq] no GPU adapter",
            "[rayshouse.rq] no ray query on this adapter",
            "[rayshouse.rq] device refused: OOM",
            "[nvk.rtpipe] stopped step=features (no ray tracing pipelines)",
            "[nvk.rtpipe] no GPU offered to this program",
            "[nvk.rtpipe] no expected answers compiled in",
            "[sexdrive.nvme.batch.err] reason=cqe_timeout in_flight=2 head=4 phase=1",
            "[sexdrive.nvme.batch.stopped] errors=1 first_cid=9 first_status=0x2001 ready=0",
            "[sexdrive.nvme.wait] cid=9 head=9 phase=1 polls=100 turns=2 elapsed_ticks=5 result=Err(Deadline)",
            "score launch name=jot failed=shell",
            "score launch name=jot timeout_ms=15000 (no [jot.ready] in the log)",
        ])
        parsed = mod.parse_log_text(log)
        self.assertEqual(len(parsed["correctness_failures"]), 11, parsed["correctness_failures"])

    def test_p1_3_site_context_strict_domain_and_command_only(self) -> None:
        log = "\n".join([
            "remote> run +net kaleidoscope https://x.com/home",
            "[web.fetch] url=https://www.youtube.com/api/subresource",
            "[web.pace] ms=1000 frames=0 busy_ms=20 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=980",
            "remote> run +net kaleidoscope https://evil.com/?next=https://x.com/",
            "[web.pace] ms=1000 frames=0 busy_ms=77 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=920",
            "remote> run +net kaleidoscope https://notyoutube.com/watch?v=1",
            "[web.pace] ms=1000 frames=0 busy_ms=88 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=910",
            "remote> run +net kaleidoscope https://en.wikipedia.org/wiki/Rust",
            "[web.pace] ms=1000 frames=0 busy_ms=15 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=985",
        ])
        parsed = mod.parse_log_text(log)
        # [web.fetch] must NOT overwrite current_site from x.com to youtube.com.
        self.assertEqual(parsed["samples"].get("web_pace_x_busy_ms"), [20.0])
        self.assertNotIn("web_pace_youtube_busy_ms", parsed["samples"])
        self.assertEqual(parsed["samples"].get("web_pace_wikipedia_busy_ms"), [15.0])
        self.assertEqual(parsed["samples"]["web_pace_idle_busy_ms"], [20.0, 77.0, 88.0, 15.0])

    def test_p1_1_overflow_nonfinite_timeout_and_http_exception(self) -> None:
        # Huge score launch us= (>4300 digits) must fail cleanly with ValidationError (exit 2), not ValueError crash.
        huge_digits = "9" * 5000
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "huge.log"
            p.write_text(f"score launch name=jot us={huge_digits}\n", encoding="utf-8")
            rc, _, err = _run_cli(["--log", str(p)])
            self.assertEqual(rc, 2)
            self.assertIn("error:", err)

        # Extreme finite JSON values whose ratio overflows float must not crash json.dumps(allow_nan=False).
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            inp = Path(tmp) / "inp.json"
            jout = Path(tmp) / "out.json"
            base.write_text(json.dumps({
                "schema_version": 1,
                "name": "tiny",
                "metrics": {"x": {"subsystem": "nvme", "label": "x", "unit": "ms", "direction": "lower", "baseline": 1e-308}},
            }), encoding="utf-8")
            inp.write_text(json.dumps({"schema_version": 1, "metrics": {"x": 1e308}}), encoding="utf-8")
            rc, _, err = _run_cli(["--baseline", str(base), "--json-in", str(inp), "--json-out", str(jout)])
            self.assertEqual(rc, 1, err)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            x_row = next(r for r in rep["results"] if r["key"] == "x")
            self.assertIsNone(x_row["delta_pct"])
            self.assertIsNone(x_row["ratio"])
            self.assertEqual(x_row["status"], "REGRESSED")

        # Unbounded timeout rejected.
        for bad_t in ("0", "-1", "inf", "nan", "9999"):
            rc, _, _ = _run_cli(["--dry-run", "--timeout", bad_t])
            self.assertEqual(rc, 2, f"timeout={bad_t} should exit 2")

        # http.client.HTTPException caught cleanly.
        with mock.patch("urllib.request.OpenerDirector.open", side_effect=http.client.BadStatusLine("garbage")):
            with self.assertRaises(mod.ValidationError):
                mod.fetch_url_text("http://127.0.0.1:9999/log", timeout=1.0)

        # P2-2: -0.0 normalized to +0.0.
        val = mod.validate_number(-0.0, field="z")
        self.assertEqual(val, 0.0)
        self.assertEqual(str(val), "0.0")

    def test_p1_5_svg_strips_xml_noncharacters_and_surrogates(self) -> None:
        report = {
            "passed": True,
            "baseline_name": "v637 \ufffe\uffff\ud800 <bad>&\"'",
            "source": "log\uffff\udfff",
            "counts": {"IMPROVED": 0, "PASS": 1, "REGRESSED": 0, "UNBASELINED": 0, "MISSING": 0},
            "results": [{
                "key": "k", "subsystem": "web", "label": "bad\ufffe\ud800label",
                "unit": "ms", "direction": "lower", "value": 1.0, "baseline": 1.0,
                "delta_pct": 0.0, "ratio": 1.0, "status": "PASS",
            }],
        }
        svg = mod.render_svg(report)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertNotIn("\ufffe", svg)
        self.assertNotIn("\uffff", svg)

    def test_p2_1_p2_3_p2_4_content_length_warnings_dryrun_svg_md_escape(self) -> None:
        # P2-1: premature EOF vs Content-Length raises ValidationError.
        class TruncatedHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"short")

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TruncatedHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            with self.assertRaises(mod.ValidationError) as ctx:
                mod.fetch_url_text(f"http://127.0.0.1:{port}/t", timeout=1.0)
            self.assertIn("Truncated", str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()

        # P2-3: samples=0 / total=0 warnings, and --dry-run --svg-out rejected.
        parsed = mod.parse_log_text(
            "score power mw=9000 samples=0 remaining_mwh=50000 on_battery=1\n"
            "[bobbinsuite] complete passed=0/0 skipped=0 ms=1\n"
        )
        self.assertTrue(any("samples=0" in w for w in parsed["warnings"]))
        self.assertTrue(any("total=0" in w for w in parsed["warnings"]))
        rc, _, err = _run_cli(["--dry-run", "--svg-out", "/tmp/should_fail.svg"])
        self.assertEqual(rc, 2)
        self.assertIn("--svg-out", err)

        # P2-4: pipes and newlines escaped in markdown table cells.
        rep = {
            "passed": True,
            "baseline_name": "a|b\nc",
            "source": "s|1",
            "counts": {"IMPROVED": 0, "PASS": 1, "REGRESSED": 0, "UNBASELINED": 0, "MISSING": 0},
            "correctness_failures": [],
            "warnings": [],
            "results": [{
                "subsystem": "web|x", "label": "foo|bar\nbaz", "direction": "lower",
                "value": 1.0, "baseline": 1.0, "unit": "ms", "ratio": 1.0, "delta_pct": 0.0, "status": "PASS",
            }],
        }
        md = mod.render_markdown(rep)
        self.assertIn(r"web\|x", md)
        self.assertIn(r"foo\|bar baz", md)

    def test_strict_validation_rejects_bool_nan_inf_negative(self) -> None:
        bad_payloads = [
            '{"schema_version": 1, "metrics": {"boot_os_ms": true}}',
            '{"schema_version": 1, "metrics": {"boot_os_ms": false}}',
            '{"schema_version": 1, "metrics": {"boot_os_ms": NaN}}',
            '{"schema_version": 1, "metrics": {"boot_os_ms": Infinity}}',
            '{"schema_version": 1, "metrics": {"boot_os_ms": -12}}',
            '{"schema_version": 1, "metrics": {"boot_os_ms": {"samples": [10, true]}}}',
            '{"schema_version": 99, "metrics": {}}',
            '{"schema_version": true, "metrics": {}}',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, payload in enumerate(bad_payloads):
                p = Path(tmp) / f"bad_{i}.json"
                p.write_text(payload, encoding="utf-8")
                rc, _, err = _run_cli(["--json-in", str(p)])
                self.assertEqual(rc, 2)
                self.assertTrue(err.startswith("error:"))

    def test_dry_run_distinguishes_rayshouse_and_nvk_rtpipe(self) -> None:
        rc, out, _ = _run_cli(["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("cache: None", out)
        self.assertIn("nvk_rtpipe_check", out)

    def test_unreachable_url_and_redirect_refused_and_live_ok(self) -> None:
        port = _free_port()
        rc, _, err = _run_cli(["--url", f"http://127.0.0.1:{port}/logs", "--timeout", "0.5"])
        self.assertEqual(rc, 2)
        self.assertIn("Unreachable", err)

        class LogHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/r":
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:1/nope")
                    self.end_headers()
                    return
                body = b"score boot firmware_ms=1000 kernel_to_desktop_ms=850 desktop_ms=1850\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LogHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            rport = srv.server_address[1]
            rc2, _, err2 = _run_cli(["--url", f"http://127.0.0.1:{rport}/r", "--timeout", "1.0"])
            self.assertEqual(rc2, 2)
            self.assertIn("redirect refused", err2.lower())
            rc3, out3, err3 = _run_cli(["--url", f"http://127.0.0.1:{rport}/ok", "--timeout", "1.0"])
            self.assertEqual(rc3, 0, err3)
            self.assertIn("850 ms", out3)
        finally:
            srv.shutdown()
            srv.server_close()

        rc4, _, _ = _run_cli(["--url", "file:///etc/passwd"])
        self.assertEqual(rc4, 2)

    def test_svg_extreme_values_0x_1000x_missing_and_xml_escaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.json"
            base_path.write_text(json.dumps({
                "schema_version": 1,
                "name": 'v637 <script>&"quote"',
                "metrics": {
                    "zero_case": {"subsystem": "web", "label": "Zero <0x> & test", "unit": "ms", "direction": "lower", "baseline": 100.0},
                    "huge_case": {"subsystem": "nvme", "label": "Huge 1000x", "unit": "ms", "direction": "lower", "baseline": 1.0},
                    "zero_base": {"subsystem": "bobbin", "label": "Zero base", "unit": "ms", "direction": "lower", "baseline": 0.0},
                    "zero_base_same": {"subsystem": "bobbin", "label": "Zero base same", "unit": "ms", "direction": "lower", "baseline": 0.0},
                    "missing_case": {"subsystem": "power", "label": "Missing", "unit": "mW", "direction": "lower", "baseline": 5000.0},
                },
            }), encoding="utf-8")
            in_path = Path(tmp) / "in.json"
            in_path.write_text(json.dumps({
                "schema_version": 1,
                "metrics": {
                    "zero_case": 0.0,
                    "huge_case": 1000.0,
                    "zero_base": 5.0,
                    "zero_base_same": 0.0,
                },
            }), encoding="utf-8")
            svg_path = Path(tmp) / "extreme.svg"
            rc, _, _ = _run_cli(["--baseline", str(base_path), "--json-in", str(in_path), "--svg-out", str(svg_path)])
            self.assertEqual(rc, 1)
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("0.00x (-100.0%)", svg_text)
            self.assertIn("1000x (+99900%)", svg_text)
            self.assertIn("MISSING", svg_text)
            self.assertNotIn("<script>", svg_text)

    def test_cli_exit_codes_regression_correctness_and_require_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "reg.log"
            reg.write_text("score boot firmware_ms=1000 kernel_to_desktop_ms=1200 desktop_ms=2200\n", encoding="utf-8")
            rc_reg, out_reg, _ = _run_cli(["--log", str(reg)])
            self.assertEqual(rc_reg, 1)
            self.assertIn("REGRESSED", out_reg)

            corr = Path(tmp) / "corr.log"
            corr.write_text("[nvk.rtpipe] pass=1 opaque hits=135 wrong=1 max_dt=0.01 build_ms=1 trace_ms=2\n", encoding="utf-8")
            rc_corr, out_corr, _ = _run_cli(["--log", str(corr)])
            self.assertEqual(rc_corr, 1)
            self.assertIn("Correctness Failures", out_corr)

            partial = Path(tmp) / "partial.log"
            partial.write_text("score boot firmware_ms=1000 kernel_to_desktop_ms=894 desktop_ms=1894\n", encoding="utf-8")
            self.assertEqual(_run_cli(["--log", str(partial)])[0], 0)
            self.assertEqual(_run_cli(["--log", str(partial), "--require-all"])[0], 1)

    def test_p1_r1_r2_and_p2_a_b_residuals(self) -> None:
        # P1-R1: >4300-digit integer inside JSON input must exit 2 with ValidationError (no ValueError crash).
        huge_json = '{"schema_version": 1, "metrics": {"boot_os_ms": ' + ("9" * 5000) + "}}"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "huge.json"
            p.write_text(huge_json, encoding="utf-8")
            rc, _, err = _run_cli(["--json-in", str(p)])
            self.assertEqual(rc, 2)
            self.assertIn("error:", err)
            p_base = Path(tmp) / "huge_base.json"
            p_base.write_text(
                '{"schema_version": 1, "name": "x", "metrics": {"boot_os_ms": {"baseline": ' + ("9" * 5000) + "}}}",
                encoding="utf-8",
            )
            rc_b, _, err_b = _run_cli(["--dry-run", "--baseline", str(p_base)])
            self.assertEqual(rc_b, 2)
            self.assertIn("error:", err_b)

        # P1-R2: Run 1 unclassified pipeline= ms cleared on NVK_FINAL_RE / NVK_ERR_RE, never leaks into Run 2 warm bucket.
        rtpipe_log = "\n".join([
            "[nvk.rtpipe] pipeline=1 ms=632",
            "[nvk.rtpipe] complete",
            "[nvk.rtpipe] pipeline=1 ms=40",
            "[nvk.rtpipe] cache hit=1 bytes=16384 load_ms=3 save_ms=0",
            "[nvk.rtpipe] complete",
        ])
        parsed = mod.parse_log_text(rtpipe_log)
        self.assertEqual(parsed["samples"]["nvk_rtpipe_pipeline_warm_ms"], [40.0])
        self.assertTrue(any("unclassified nvk.rtpipe" in w for w in parsed["warnings"]))

        rtpipe_err_log = "\n".join([
            "[nvk.rtpipe] pipeline=1 ms=999",
            "[nvk.rtpipe] stopped step=features (no ray tracing pipelines)",
            "[nvk.rtpipe] pipeline=1 ms=42",
            "[nvk.rtpipe] cache hit=1 bytes=16384 load_ms=3 save_ms=0",
        ])
        parsed_err = mod.parse_log_text(rtpipe_err_log)
        self.assertEqual(parsed_err["samples"]["nvk_rtpipe_pipeline_warm_ms"], [42.0])
        self.assertTrue(any("cleared on error" in w for w in parsed_err["warnings"]))

        # P2-A & P2-B: [kaleidoscope.note] ignored; backslash host spoofing rejected.
        site_log = "\n".join([
            "remote> run +net kaleidoscope https://x.com/home",
            "[kaleidoscope.note] ref=https://en.wikipedia.org/wiki/Main_Page",
            "[web.pace] ms=1000 frames=0 busy_ms=11 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=989",
            r"remote> run +net kaleidoscope https://evil.com\@youtube.com/",
            "[web.pace] ms=1000 frames=0 busy_ms=55 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=945",
        ])
        sp = mod.parse_log_text(site_log)
        self.assertEqual(sp["samples"].get("web_pace_x_busy_ms"), [11.0])
        self.assertNotIn("web_pace_wikipedia_busy_ms", sp["samples"])
        self.assertNotIn("web_pace_youtube_busy_ms", sp["samples"])


if __name__ == "__main__":
    unittest.main()
