#!/usr/bin/env python3
"""Unit tests for `scripts/sex_perf_report.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sex_perf_report as spr  # noqa: E402


def _sample_trace() -> spr.TraceData:
    return spr.TraceData(
        boot_spans=[
            spr.BootSpan(1, 0, 0, 400_000, 0, True),  # kernel Init 400ms
            spr.BootSpan(2, 1, 400_000, 900_000, 0, True),  # sexdisplay Probe 500ms
            spr.BootSpan(2, 2, 900_000, 2_100_000, 0, True),  # sexdisplay FirmwareLoad 1200ms
            spr.BootSpan(7, 1, 500_000, 1_100_000, 0, False),  # sexusb Probe 600ms (non-crit on core 0)
            spr.BootSpan(11, 3, 2_100_000, 2_600_000, 1, True),  # linen-desktop Ready 500ms
        ],
        ipc_samples=[
            spr.IpcSample(10, 9, 102, 220, True),
            spr.IpcSample(10, 9, 102, 340, True),
            spr.IpcSample(10, 9, 102, 2_066, False),
        ],
        frame_samples=[
            spr.FrameSample(1, 500, 200, 1_100, 300, True),  # 2,100 us (360Hz PASS)
            spr.FrameSample(2, 2_000, 1_000, 3_000, 1_000, False),  # 7,000 us (4K60 PASS, 360Hz MISS)
            spr.FrameSample(3, 4_000, 2_000, 9_000, 3_000, False),  # 18,000 us (both MISS)
        ],
        dropped_count=7,
    )


class TestSexPerfReport(unittest.TestCase):
    def test_sxpt_v1_roundtrip_all_event_types(self) -> None:
        original = _sample_trace()
        blob = spr.encode_sxpt(original)
        self.assertEqual(blob[:4], b"SXPT")

        decoded = spr.parse_sxpt(blob)
        self.assertEqual(decoded.dropped_count, 7)
        self.assertEqual(decoded.boot_spans, original.boot_spans)
        self.assertEqual(decoded.ipc_samples, original.ipc_samples)
        self.assertEqual(decoded.frame_samples, original.frame_samples)

    def test_sxpt_v1_rejects_corrupted_crc32(self) -> None:
        blob = bytearray(spr.encode_sxpt(_sample_trace()))
        blob[spr.SXPT_HEADER_LEN + 3] ^= 0x55
        with self.assertRaisesRegex(spr.SxptFormatError, "CRC32 mismatch"):
            spr.parse_sxpt(bytes(blob))

    def test_sxpt_v1_rejects_bad_magic_and_version(self) -> None:
        blob = bytearray(spr.encode_sxpt(_sample_trace()))
        bad_magic = bytearray(blob)
        bad_magic[0] = ord("Z")
        with self.assertRaisesRegex(spr.SxptFormatError, "bad SXPT magic"):
            spr.parse_sxpt(bytes(bad_magic))

        bad_ver = bytearray(blob)
        bad_ver[4] = 9
        bad_ver[5] = 0
        with self.assertRaisesRegex(spr.SxptFormatError, "unsupported SXPT version"):
            spr.parse_sxpt(bytes(bad_ver))

        with self.assertRaisesRegex(spr.SxptFormatError, "too short"):
            spr.parse_sxpt(b"SXPT")

    def test_parse_json_trace_with_phase_names_and_ints(self) -> None:
        payload = json.dumps(
            {
                "dropped_count": 3,
                "boot_spans": [
                    {
                        "service_id": 2,
                        "phase": "FirmwareLoad",
                        "start_us": 100,
                        "end_us": 500,
                        "core_id": 1,
                        "critical_path": True,
                    },
                    {
                        "service_id": 7,
                        "phase": 1,
                        "start_us": 200,
                        "end_us": 350,
                        "core_id": 2,
                        "critical_path": False,
                    },
                ],
                "ipc_samples": [
                    {
                        "src_pd": 1,
                        "dst_pd": 9,
                        "op_code": 102,
                        "latency_ns": 290,
                        "fast_path": True,
                    }
                ],
                "frame_samples": [
                    {
                        "frame_seq": 42,
                        "cpu_build_us": 400,
                        "upload_us": 150,
                        "gpu_exec_us": 900,
                        "flip_wait_us": 200,
                        "direct_scanout": True,
                    }
                ],
            }
        )
        trace = spr.parse_json_trace(payload)
        self.assertEqual(trace.dropped_count, 3)
        self.assertEqual(len(trace.boot_spans), 2)
        self.assertEqual(trace.boot_spans[0].phase, 2)
        self.assertEqual(trace.boot_spans[1].phase, 1)
        self.assertEqual(trace.ipc_samples[0].latency_ns, 290)
        self.assertEqual(trace.frame_samples[0].total_us, 1_650)

    def test_compute_percentiles_matches_integer_nearest_rank(self) -> None:
        samples = [i * 10 for i in range(100, 0, -1)]
        stats = spr.compute_percentiles(samples)
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats.count, 100)
        self.assertEqual(stats.min, 10)
        self.assertEqual(stats.p50, 500)
        self.assertEqual(stats.p95, 950)
        self.assertEqual(stats.p99, 990)
        self.assertEqual(stats.max, 1000)
        self.assertEqual(stats.mean, 505)
        self.assertIsNone(spr.compute_percentiles([]))

    def test_analyze_boot_waterfall_top_bottlenecks_and_savings(self) -> None:
        report = spr.analyze_boot_waterfall(_sample_trace().boot_spans, top_n=2)
        self.assertEqual(report.total_boot_us, 2_600_000)
        self.assertFalse(report.meets_target_1500ms)
        self.assertEqual(len(report.top_bottlenecks), 2)
        self.assertEqual(report.top_bottlenecks[0].service_id, 2)  # sexdisplay
        self.assertEqual(report.top_bottlenecks[0].critical_us, 1_700_000)
        self.assertEqual(report.top_bottlenecks[1].service_id, 11)  # linen-desktop
        self.assertEqual(report.potential_parallel_savings_us, 900_000)
        self.assertEqual(report.potential_deferral_savings_us, 600_000)
        # Capped at total_boot_us - longest_critical_service_us = 900_000
        self.assertEqual(report.potential_total_savings_us, 900_000)

    def test_emit_folded_flamegraph_format(self) -> None:
        folded = spr.emit_folded_flamegraph(_sample_trace())
        lines = folded.splitlines()
        self.assertIn("boot;critical;sexdisplay;FirmwareLoad 1200000", lines)
        self.assertIn("boot;deferred;sexusb;Probe 600000", lines)
        self.assertIn("ipc;fast;pd10->pd9;op102 560", lines)
        self.assertIn("ipc;slow;pd10->pd9;op102 2066", lines)
        self.assertIn("frame;direct;gpu_exec 1100", lines)
        self.assertIn("frame;composited;gpu_exec 12000", lines)
        # Every line must conform to `<semicolon-stack> <positive-int>`
        for line in lines:
            stack, weight = line.rsplit(" ", 1)
            self.assertIn(";", stack)
            self.assertGreater(int(weight), 0)

    def test_emit_markdown_report_boot_waterfall_and_frame_budgets(self) -> None:
        md = spr.emit_markdown_report(_sample_trace(), top_n=3)
        self.assertIn("## 1. Boot Waterfall & Critical-Path Bottlenecks", md)
        self.assertIn("OVER TARGET", md)
        self.assertIn("`sexdisplay`", md)
        self.assertIn("Timeline (#=crit .=non-crit)", md)
        self.assertIn("## 2. IPC Latency Summary", md)
        self.assertIn("## 3. Frame-Budget Breakdown (360 Hz vs 4K60 HDMI)", md)
        self.assertIn("360 Hz Panel | 2,778 | 1/3", md)
        self.assertIn("4K60 HDMI | 16,667 | 2/3", md)

    def test_cli_auto_detects_sxpt_and_json(self) -> None:
        trace = _sample_trace()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sxpt_file = tmp_path / "trace.sxpt"
            sxpt_file.write_bytes(spr.encode_sxpt(trace))
            md_out = tmp_path / "report.md"
            fg_out = tmp_path / "stacks.folded"
            js_out = tmp_path / "summary.json"

            self.assertEqual(
                spr.main(["--input", str(sxpt_file), "--format", "markdown", "--output", str(md_out)]),
                0,
            )
            self.assertIn("SexOS `sex-perf` Trace Report", md_out.read_text(encoding="utf-8"))

            self.assertEqual(
                spr.main(["--input", str(sxpt_file), "--format", "flamegraph", "--output", str(fg_out)]),
                0,
            )
            self.assertIn("boot;critical;kernel;Init 400000", fg_out.read_text(encoding="utf-8"))

            self.assertEqual(
                spr.main(["--input", str(sxpt_file), "--format", "json", "--output", str(js_out)]),
                0,
            )
            summary = json.loads(js_out.read_text(encoding="utf-8"))
            self.assertEqual(summary["boot"]["total_boot_us"], 2_600_000)
            self.assertEqual(summary["ipc_ns"]["p50"], 340)
            self.assertEqual(summary["frame_us"]["p50"], 7_000)

    def test_empty_trace_renders_gracefully(self) -> None:
        empty = spr.TraceData()
        md = spr.emit_markdown_report(empty)
        self.assertIn("_No boot spans recorded._", md)
        self.assertIn("_No IPC samples recorded._", md)
        self.assertIn("_No frame samples recorded._", md)
        self.assertEqual(spr.emit_folded_flamegraph(empty), "")


if __name__ == "__main__":
    unittest.main()
