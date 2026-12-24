#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/x17/verify_mw_stack.py."""
from __future__ import annotations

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
    "[nvk.rtpipe] cache hit=1 bytes=16384 load_ms=4 save_ms=0",
    "[nvk.rtpipe] pipeline=1 ms=8",
    "[nvk.rtpipe] pass=1 traced build_ms=1 trace_ms=2",
    "[nvk.rtpipe] pass=1 PASS hits=136 wrong=0 max_dt=0.000100",
    "[nvk.rtpipe] complete",
    "[zebra] read @/data/zebra/model2.gguf: 1000 MiB in 1.0 s",
    "[sexdrive.nvme.batch] n=8 op=READ bytes=1048576 commands=1 in_flight_max=1 doorbells=1 limit=32 dma=loan total_mcycles=12 total_waits=8 total_mib=8 sleeps=0",
    "[sexdrive.nvme.wait] cid=7 head=7 phase=1 polls=4 turns=0 elapsed_ticks=0 result=Ok(())",
    "[sexdrive.nvme.wait] cid=8 head=8 phase=1 polls=6 turns=0 elapsed_ticks=0 result=Ok(())",
    "[sexdrive.nvme.wait] cid=9 head=9 phase=1 polls=100 turns=0 elapsed_ticks=1 result=Ok(())",
    "[sexdrive.nvme.poll.end] path=typed cid=10 found=1 status=0x0 cq_head=10 phase=1 polls=5",
    "[bobbinsuite] case=zebra_matvec_q4k result=pass values=6 wrong=0 worst_e9=12 bytes=2048 regs=32 shared=128 compile_ms=3 gpu_ms=1 fence_ok=true",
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
            "bobbinsuite_pass_ratio": 1.0,  # "53/53"
        }
        self.assertEqual(extra["bobbinsuite_passed"], "53/53")
        for spec in mod.DEFAULT_METRICS:
            if spec.baseline is not None:
                self.assertIn(spec.key, expected, f"Non-null baseline {spec.key} lacks v637 provenance")
                self.assertAlmostEqual(spec.baseline, expected[spec.key], places=6)
                self.assertIn("docs/perf/x17/history.jsonl:2", spec.source)
            else:
                self.assertIn("unbaselined", spec.source)
        # Specifically confirm score_power_mw & rayshouse_pipeline_ms are NOT fabricated.
        self.assertIsNone(mod.DEFAULT_SPECS_BY_KEY["score_power_mw"].baseline)
        self.assertIsNone(mod.DEFAULT_SPECS_BY_KEY["rayshouse_pipeline_ms"].baseline)

    def test_parse_full_synthetic_serial_log_and_median_vs_latest(self) -> None:
        parsed = mod.parse_log_text(SAMPLE_LOG)
        self.assertEqual(parsed["correctness_failures"], [])
        self.assertEqual(parsed["details"]["rayshouse_cache_hits"], 1)
        self.assertEqual(parsed["details"]["power_ac_samples_skipped"], 1)
        self.assertEqual(parsed["details"]["nvme_dma_modes"], ["loan"])
        self.assertEqual(set(parsed["details"]["web_sites"].keys()), {"wikipedia", "youtube", "x"})
        # AC score power line produced a warning and was excluded from battery samples.
        self.assertEqual(parsed["samples"]["score_power_mw"], [9200.0])
        self.assertTrue(any("on_battery=0" in w for w in parsed["warnings"]))
        # dt_ms=0 baseline line from `score syscalls` must be ignored.
        self.assertEqual(parsed["samples"]["idle_syscalls_per_s"], [1420.0])
        # Repeated NVMe poll samples: [4, 6, 100, 5] -> median=5.5, latest=5.0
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
            self.assertGreaterEqual(report["counts"]["IMPROVED"], 3)
            self.assertAlmostEqual(report["metrics"]["nvme_wait_polls"], 5.5)
            self.assertAlmostEqual(report["metrics"]["disk_read_mib_s"], 1000.0)
            self.assertAlmostEqual(report["metrics"]["boot_os_ms"], 800.0)
            self.assertAlmostEqual(report["metrics"]["bobbin_q4k_regs"], 32.0)

            # SVG must parse cleanly as valid XML.
            svg_root = ET.fromstring(svg_out.read_text(encoding="utf-8"))
            self.assertTrue(svg_root.tag.endswith("svg"))
            # Markdown includes delta table and baseline name.
            md = md_out.read_text(encoding="utf-8")
            self.assertIn("test/x17-581-v637", md)
            self.assertIn("IMPROVED", md)
            self.assertIn("UNBASELINED", md)

            # Latest aggregation selects 5.0 instead of median 5.5.
            rc2, _, _ = _run_cli([
                "--log", str(log_path),
                "--aggregation", "latest",
                "--json-out", str(json_lat),
            ])
            self.assertEqual(rc2, 0)
            rep_lat = json.loads(json_lat.read_text(encoding="utf-8"))
            self.assertAlmostEqual(rep_lat["metrics"]["nvme_wait_polls"], 5.0)

            # Round-trip --json-in from --json-out.
            rc3, _, _ = _run_cli(["--json-in", str(json_med), "--require-all"])
            self.assertEqual(rc3, 0)

    def test_regression_and_correctness_failure_exit_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "regressed.log"
            log_path.write_text(
                "score boot firmware_ms=240000 kernel_to_desktop_ms=1200 desktop_ms=241200 tsc_mhz=2496\n"
                "[zebra] read @/data/zebra/model2.gguf: 100 MiB in 0 s\n",
                encoding="utf-8",
            )
            rc, out, _ = _run_cli(["--log", str(log_path)])
            self.assertEqual(rc, 1)
            self.assertIn("REGRESSED", out)

            bad_corr = Path(tmp) / "bad_corr.log"
            bad_corr.write_text(
                "[rayshouse.rq] step=1 opaque hits=135/136 wrong=1 build_ms=1.0 trace_ms=0.5\n"
                "[rayshouse.rq] FAIL total_ms=650\n"
                "[bobbinsuite] case=zebra_matvec_q4k result=fail values=6 wrong=1 worst_e9=999 bytes=2048 regs=32 shared=128 compile_ms=3 gpu_ms=1 fence_ok=false\n",
                encoding="utf-8",
            )
            rc2, out2, _ = _run_cli(["--log", str(bad_corr)])
            self.assertEqual(rc2, 1)
            self.assertIn("Correctness Failures", out2)

    def test_require_all_fails_when_metrics_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "partial.log"
            log_path.write_text("score boot firmware_ms=1000 kernel_to_desktop_ms=894 desktop_ms=1894\n", encoding="utf-8")
            rc_ok, _, _ = _run_cli(["--log", str(log_path)])
            self.assertEqual(rc_ok, 0)
            rc_fail, _, _ = _run_cli(["--log", str(log_path), "--require-all"])
            self.assertEqual(rc_fail, 1)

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
                self.assertEqual(rc, 2, f"payload={payload} should exit 2, got {rc}")
                self.assertTrue(err.startswith("error:"), f"expected error message for {payload}, got {err!r}")

            bad_base = Path(tmp) / "bad_base.json"
            bad_base.write_text('{"schema_version": 1, "name": "x", "metrics": {"boot_os_ms": {"baseline": true}}}', encoding="utf-8")
            rc_b, _, _ = _run_cli(["--dry-run", "--baseline", str(bad_base)])
            self.assertEqual(rc_b, 2)

            rc_pct, _, _ = _run_cli(["--dry-run", "--regression-pct", "nan"])
            self.assertEqual(rc_pct, 2)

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
            self.assertEqual(rc, 1)  # huge_case and zero_base regressed
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("0.00x (-100.0%)", svg_text)
            self.assertIn("1000x (+99900%)", svg_text)
            self.assertIn("MISSING", svg_text)
            self.assertNotIn("<script>", svg_text)

    def test_dry_run_emits_plan_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            j_out = Path(tmp) / "plan.json"
            m_out = Path(tmp) / "plan.md"
            rc, out, _ = _run_cli(["--dry-run", "--json-out", str(j_out), "--md-out", str(m_out)])
            self.assertEqual(rc, 0)
            self.assertIn("[web.pace]", out)
            self.assertIn("zebra_matvec_q4k", out)
            self.assertIn("score power", out)
            plan = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(plan["mode"], "dry-run")
            self.assertTrue(m_out.exists())

    def test_unreachable_url_and_redirect_refused(self) -> None:
        port = _free_port()
        rc, _, err = _run_cli(["--url", f"http://127.0.0.1:{port}/logs", "--timeout", "0.5"])
        self.assertEqual(rc, 2)
        self.assertIn("Unreachable", err)

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/nope")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            rport = srv.server_address[1]
            rc2, _, err2 = _run_cli(["--url", f"http://127.0.0.1:{rport}/r", "--timeout", "1.0"])
            self.assertEqual(rc2, 2)
            self.assertIn("redirect refused", err2.lower())
        finally:
            srv.shutdown()
            srv.server_close()

        rc3, _, _ = _run_cli(["--url", "file:///etc/passwd"])
        self.assertEqual(rc3, 2)

    def test_site_context_resets_for_untracked_site(self) -> None:
        log = (
            "remote> run +net kaleidoscope https://x.com/home\n"
            "[web.pace] ms=1000 frames=0 busy_ms=20 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=980\n"
            "remote> run +net kaleidoscope https://example.com/\n"
            "[web.pace] ms=1000 frames=0 busy_ms=99 events=0 worst_event_ms=1 ticks=1 worst_tick_ms=1 poll=m0/f0+0/p0+0/w0 quiet=900\n"
        )
        parsed = mod.parse_log_text(log)
        self.assertEqual(parsed["samples"]["web_pace_x_busy_ms"], [20.0])
        self.assertEqual(parsed["samples"]["web_pace_idle_busy_ms"], [20.0, 99.0])

    def test_live_http_url_fetch_parses_log(self) -> None:
        class LogHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = b"score boot firmware_ms=1000 kernel_to_desktop_ms=850 desktop_ms=1850\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LogHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            rc, out, err = _run_cli(["--url", f"http://127.0.0.1:{port}/serial.log", "--timeout", "2.0"])
            self.assertEqual(rc, 0, err)
            self.assertIn("850 ms", out)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
