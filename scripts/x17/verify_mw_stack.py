#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""One-command x17 bare-metal proof runner & offline log analyzer for the MW stack.

Covers five subsystems using the exact log formats emitted by SexOS:
  1. Kaleidoscope `[web.pace]` timings (YouTube / X / Wikipedia + overall idle)
  2. `nvk.rtpipe` warm/cold `SXPC` pipeline cache (`sexos_nvk_rtpipe_check.c`) + `rays-house-rq` (`cache: None`)
  3. NVMe (`#1760`) adaptive poll / queue latency telemetry (`[sexdrive.nvme.*]` + Zebra direct read)
  4. Bobbin (`#1763`) `zebra_matvec_q4k` kernel latency / regs / suite pass ratio
  5. `score power` battery draw, `score idle`, `score syscalls`, plus core `v637` scoreboard rows

Pure Python 3 stdlib; zero external dependencies.

Input modes (mutually exclusive):
  --log <path>        Parse captured x17 serial / console / telemetry log offline.
  --json-in <path>    Re-score/report from a previously normalized metrics JSON file.
  --url <http://...>  Fetch live telemetry text from x17 tether server (strict timeout, no redirects).
  --dry-run / --print-plan  Print exact checks, baselines, and command sequence without hardware access.

Exit codes:
  0  OK (no regressions, no correctness failures; missing allowed unless --require-all)
  1  REGRESSED, correctness failure, or missing metrics under --require-all
  2  CLI / schema / validation / parse error or unreachable --url
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import math
import re
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from xml.sax.saxutils import escape as xml_escape

SCHEMA_VERSION = 1
DEFAULT_BASELINE_NAME = "test/x17-581-v637"
DEFAULT_BASELINE_REF = "docs/perf/x17/history.jsonl:2"
MAX_HTTP_BYTES = 16 * 1024 * 1024  # 16 MiB cap on live HTTP fetch
MAX_TIMEOUT_SECS = 3600.0
MAX_INT_DIGITS = 18

STATUS_IMPROVED = "IMPROVED"
STATUS_PASS = "PASS"
STATUS_REGRESSED = "REGRESSED"
STATUS_UNBASELINED = "UNBASELINED"
STATUS_MISSING = "MISSING"

VALID_DIRECTIONS = ("lower", "higher")
VALID_AGGREGATIONS = ("median", "latest")

ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
XML_INVALID_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")

# Real repo log patterns
WEB_PACE_RE = re.compile(
    r"\[web\.pace\]\s+"
    r"ms=(?P<ms>\d+)\s+"
    r"frames=(?P<frames>\d+)\s+"
    r"busy_ms=(?P<busy_ms>\d+)\s+"
    r"events=(?P<events>\d+)\s+"
    r"worst_event_ms=(?P<worst_event_ms>\d+)\s+"
    r"ticks=(?P<ticks>\d+)\s+"
    r"worst_tick_ms=(?P<worst_tick_ms>\d+)\s+"
    r"poll=(?P<poll>\S+)\s+"
    r"quiet=(?P<quiet>\d+)"
)
SITE_HINT_RE = re.compile(r"(?:\bsite=(?P<site>[a-zA-Z0-9._:/-]+)|(?P<url>https?://[^\s'\"<>]+))")

RAYSHOUSE_DEVICE_RE = re.compile(r"\[rayshouse\.rq\]\s+device ready ms=(?P<ms>\d+(?:\.\d+)?)")
RAYSHOUSE_PIPE_RE = re.compile(r"\[rayshouse\.rq\]\s+pipeline ready ms=(?P<ms>\d+(?:\.\d+)?)")
RAYSHOUSE_STEP_RE = re.compile(
    r"\[rayshouse\.rq\]\s+step=(?P<step>\d+)\s+(?P<label>\S+)\s+"
    r"hits=(?P<hits>\d+)/(?P<want>\d+)\s+wrong=(?P<wrong>\d+)\s+"
    r"build_ms=(?P<build_ms>\d+(?:\.\d+)?)\s+trace_ms=(?P<trace_ms>\d+(?:\.\d+)?)"
)
RAYSHOUSE_VERDICT_RE = re.compile(
    r"\[rayshouse\.rq\]\s+(?P<verdict>PASS|FAIL)\s+total_ms=(?P<total_ms>\d+(?:\.\d+)?)"
)
RAYSHOUSE_ERR_RE = re.compile(
    r"\[rayshouse\.rq\]\s+(?P<msg>no GPU adapter|no ray query on this adapter|device refused:.*)"
)

NVK_CACHE_RE = re.compile(
    r"\[nvk\.rtpipe\]\s+cache\s+hit=(?P<hit>[01])\s+bytes=(?P<bytes>\d+)\s+"
    r"load_ms=(?P<load_ms>\d+(?:\.\d+)?)\s+save_ms=(?P<save_ms>\d+(?:\.\d+)?)"
)
NVK_PIPE_RE = re.compile(r"\[nvk\.rtpipe\]\s+pipeline=(?P<pipeline>\d+)\s+ms=(?P<ms>\d+(?:\.\d+)?)")
NVK_PASS_TRACE_RE = re.compile(
    r"\[nvk\.rtpipe\]\s+pass=(?P<pass_id>\d+)\s+traced\s+"
    r"build_ms=(?P<build_ms>\d+(?:\.\d+)?)\s+trace_ms=(?P<trace_ms>\d+(?:\.\d+)?)"
)
# Real format from ports/mesa/winsys/sexos_nvk_rtpipe_check.c:1068
NVK_PASS_VERDICT_RE = re.compile(
    r"\[nvk\.rtpipe\]\s+pass=(?P<pass_id>\d+)\s+(?P<label>opaque|alpha|PASS|FAIL)\s+"
    r"hits=(?P<hits>\d+)\s+wrong=(?P<wrong>\d+)"
)
NVK_ERR_RE = re.compile(
    r"\[nvk\.rtpipe\]\s+(?P<msg>stopped step=.*|no GPU offered to this program|no expected answers compiled in)"
)
NVK_FINAL_RE = re.compile(r"\[nvk\.rtpipe\]\s+(?P<verdict>complete|FAILED)\b")

NVME_BATCH_RE = re.compile(
    r"\[sexdrive\.nvme\.batch\]\s+n=(?P<n>\d+)\s+op=(?P<op>READ|WRITE)\s+"
    r"bytes=(?P<bytes>\d+)\s+commands=(?P<commands>\d+)\s+in_flight_max=(?P<in_flight_max>\d+)\s+"
    r"doorbells=(?P<doorbells>\d+)\s+limit=(?P<limit>\d+)\s+dma=(?P<dma>\S+)\s+"
    r"total_mcycles=(?P<total_mcycles>\d+)\s+total_waits=(?P<total_waits>\d+)\s+"
    r"total_mib=(?P<total_mib>\d+)\s+sleeps=(?P<sleeps>\d+)"
)
NVME_BATCH_ERR_RE = re.compile(
    r"\[sexdrive\.nvme\.(?:batch\.err|batch\.stopped)\]\s+(?P<msg>.+)"
)
NVME_WAIT_RE = re.compile(
    r"\[sexdrive\.nvme\.wait\]\s+(?:batch=(?P<batch>\d+)|cid=(?P<cid>\d+))\s+"
    r"head=(?P<head>\d+)\s+phase=(?P<phase>\d+)\s+polls=(?P<polls>\d+)\s+"
    r"turns=(?P<turns>\d+)\s+elapsed_ticks=(?P<elapsed_ticks>\d+)\s+result=(?P<result>\S+)"
)
NVME_POLL_END_RE = re.compile(
    r"\[sexdrive\.nvme\.poll\.end\]\s+path=(?P<path>\S+)\s+cid=(?P<cid>\d+)\s+"
    r"found=(?P<found>\d+)\s+status=(?P<status>\S+)\s+cq_head=(?P<cq_head>\d+)\s+"
    r"phase=(?P<phase>\d+)\s+polls=(?P<polls>\d+)"
)
NVME_IRQ_SILENT_RE = re.compile(
    r"\[sexdrive\.nvme\.irq\.silent\]\s+waits=(?P<waits>\d+)\s+wakes=(?P<wakes>\d+)\s+polling=(?P<polling>\d+)"
)
ZEBRA_READ_RE = re.compile(r"\[zebra\]\s+read\s+\S+:\s+(?P<mib>\d+)\s+MiB\s+in\s+(?P<sec>\d+(?:\.\d+)?)\s+s")

BOBBIN_CASE_RE = re.compile(
    r"\[bobbinsuite\]\s+case=(?P<case>\S+)\s+result=(?P<result>pass|fail)\s+"
    r"values=(?P<values>\d+)\s+wrong=(?P<wrong>\d+)\s+worst_e9=(?P<worst_e9>\d+)\s+"
    r"bytes=(?P<bytes>\d+)\s+regs=(?P<regs>\d+)\s+shared=(?P<shared>\d+)\s+"
    r"compile_ms=(?P<compile_ms>\d+(?:\.\d+)?)\s+gpu_ms=(?P<gpu_ms>\d+(?:\.\d+)?)\s+"
    r"fence_ok=(?P<fence_ok>true|false|[01])"
)
BOBBIN_FAIL_REASON_RE = re.compile(
    r"\[bobbinsuite\]\s+case=(?P<case>\S+)\s+result=fail\s+reason=(?P<reason>\S+)"
)
BOBBIN_SPECIAL_RESULT_RE = re.compile(
    r"\[bobbinsuite\]\s+case=(?P<case>satin_api|satin_images)\s+result=(?P<result>pass|fail)\s+wrong=(?P<wrong>\d+)"
)
BOBBIN_STOPPED_RE = re.compile(r"\[bobbinsuite\]\s+stopped\s+step=(?P<step>\S+)\s+reason=(?P<reason>\S+)")
BOBBIN_FATAL_RE = re.compile(r"\[bobbinsuite\.fatal\]\s+(?P<msg>.+)")
BOBBIN_COMPLETE_RE = re.compile(
    r"\[bobbinsuite\]\s+complete\s+passed=(?P<passed>\d+)/(?P<total>\d+)\s+"
    r"skipped=(?P<skipped>\d+)\s+ms=(?P<ms>\d+(?:\.\d+)?)"
)

SCORE_POWER_RE = re.compile(
    r"score power\s+mw=(?P<mw>\d+(?:\.\d+)?)\s+samples=(?P<samples>\d+)\s+"
    r"remaining_mwh=(?P<remaining_mwh>\d+)\s+on_battery=(?P<on_battery>[01])"
)
SCORE_POWER_UNKNOWN_RE = re.compile(r"score power unknown\b")
SCORE_IDLE_RE = re.compile(r"score idle\s+pct_x10=(?P<pct_x10>\d+)\s+cores=(?P<cores>\d+)\s+over_ms=(?P<over_ms>\d+)")
SCORE_SYSCALLS_RE = re.compile(
    r"score syscalls\s+domains=(?P<domains>\d+)\s+dt_ms=(?P<dt_ms>\d+)\s+"
    r"syscalls_per_s=(?P<syscalls_per_s>\d+)\s+total_syscalls=(?P<total_syscalls>\d+)\s+top5=(?P<top5>\S+)"
)
SCORE_BOOT_RE = re.compile(
    r"score boot\s+firmware_ms=(?P<firmware_ms>\d+)\s+kernel_to_desktop_ms=(?P<kernel_to_desktop_ms>\d+)\s+"
    r"desktop_ms=(?P<desktop_ms>\d+)(?:\s+tsc_mhz=(?P<tsc_mhz>\d+))?"
)
SCORE_MEM_RE = re.compile(r"score mem\s+free_mib=(?P<free_mib>\d+)")
SCORE_LAUNCH_RE = re.compile(r"score launch\s+name=(?P<name>\S+)\s+us=(?P<us>\d+)")
SCORE_LAUNCH_ERR_RE = re.compile(r"score launch\s+name=(?P<name>\S+)\s+(?P<msg>failed=shell|timeout_ms=\d+.*)")


class ValidationError(ValueError):
    """Raised when input JSON, baselines, or numeric values fail strict validation."""


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    key: str
    subsystem: str
    label: str
    unit: str
    direction: str  # "lower" or "higher"
    baseline: float | None
    source: str
    agg: str = "median"  # "median" or "latest"
    note: str = ""


# Built-in v637 baselines: EVERY non-null value traces verbatim to docs/perf/x17/history.jsonl:2.
# Metrics absent from v637 history.jsonl stay explicitly None (unbaselined).
DEFAULT_METRICS: tuple[MetricSpec, ...] = (
    # 1. Kaleidoscope [web.pace]
    MetricSpec("web_pace_idle_busy_ms", "web", "Web pace idle busy (frames=0)", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; pr-1498 target < 200 ms)", note="pre-fix image 381 was 520..700 ms"),
    MetricSpec("web_pace_youtube_busy_ms", "web", "Web pace YouTube busy", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("web_pace_x_busy_ms", "web", "Web pace X busy", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("web_pace_wikipedia_busy_ms", "web", "Web pace Wikipedia busy", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("web_pace_worst_event_ms", "web", "Web pace worst event", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    # 2. nvk.rtpipe SXPC cold vs warm + rays-house-rq (cache: None)
    MetricSpec("rayshouse_pipeline_ms", "rayshouse", "rays-house-rq pipeline ready", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; cache: None)"),
    MetricSpec("rayshouse_trace_ms", "rayshouse", "rays-house-rq / rtpipe trace", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("rayshouse_total_ms", "rayshouse", "rays-house-rq total", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("nvk_rtpipe_cache_cold_load_ms", "rayshouse", "nvk.rtpipe SXPC cold load", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1747 hit=0)"),
    MetricSpec("nvk_rtpipe_cache_warm_load_ms", "rayshouse", "nvk.rtpipe SXPC warm load", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1747 hit=1)"),
    MetricSpec("nvk_rtpipe_pipeline_cold_ms", "rayshouse", "nvk.rtpipe pipeline create (cold)", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1747 hit=0)"),
    MetricSpec("nvk_rtpipe_pipeline_warm_ms", "rayshouse", "nvk.rtpipe pipeline create (warm)", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1747 hit=1)"),
    # 3. NVMe (#1760) adaptive poll / queue latency
    MetricSpec("nvme_wait_polls", "nvme", "NVMe wait polls", "polls", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1760)"),
    MetricSpec("nvme_wait_elapsed_ticks", "nvme", "NVMe wait elapsed ticks", "ticks", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1760)"),
    MetricSpec("nvme_batch_sleeps", "nvme", "NVMe batch sleeps (cumulative)", "sleeps", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1760)", agg="latest"),
    MetricSpec("disk_read_mib_s", "nvme", "Direct read throughput (Zebra)", "MiB/s", "higher", 837.0,
               f"{DEFAULT_BASELINE_REF} metrics.disk_read_mib_s ({DEFAULT_BASELINE_NAME})"),
    # 4. Bobbin (#1763) zebra_matvec_q4k
    MetricSpec("bobbin_q4k_gpu_ms", "bobbin", "Bobbin zebra_matvec_q4k GPU time", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1763)"),
    MetricSpec("bobbin_q4k_compile_ms", "bobbin", "Bobbin zebra_matvec_q4k compile", "ms", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1763)"),
    MetricSpec("bobbin_q4k_regs", "bobbin", "Bobbin zebra_matvec_q4k regs", "regs", "lower", None,
               "unbaselined (not in v637 history.jsonl; #1763)"),
    MetricSpec("bobbinsuite_pass_ratio", "bobbin", "Bobbin suite pass ratio", "ratio", "higher", 1.0,
               f"{DEFAULT_BASELINE_REF} extra.bobbinsuite_passed='53/53' ({DEFAULT_BASELINE_NAME})", agg="latest"),
    # 5. Power / idle / wakeups + v637 core scoreboard
    MetricSpec("score_power_mw", "power", "Idle power on battery", "mW", "lower", None,
               "unbaselined (not in v637 history.jsonl; SCOREBOARD.md shows '—')"),
    MetricSpec("idle_pct", "power", "Cores idle at desktop", "%", "higher", 93.2,
               f"{DEFAULT_BASELINE_REF} metrics.idle_pct ({DEFAULT_BASELINE_NAME})"),
    MetricSpec("idle_syscalls_per_s", "power", "Idle syscall wakeup rate", "calls/s", "lower", None,
               "unbaselined (not in v637 history.jsonl)"),
    MetricSpec("boot_os_ms", "power", "Boot OS kernel->desktop", "ms", "lower", 894.0,
               f"{DEFAULT_BASELINE_REF} metrics.boot_os_ms ({DEFAULT_BASELINE_NAME})"),
    MetricSpec("launch_editor_ms", "power", "Jot launch to first frame", "ms", "lower", 50.0,
               f"{DEFAULT_BASELINE_REF} metrics.launch_editor_ms ({DEFAULT_BASELINE_NAME})"),
    MetricSpec("score_mem_free_mib", "power", "Free memory at desktop", "MiB", "higher", 30257.0,
               f"{DEFAULT_BASELINE_REF} extra.free_mib ({DEFAULT_BASELINE_NAME})"),
)

DEFAULT_SPECS_BY_KEY: dict[str, MetricSpec] = {s.key: s for s in DEFAULT_METRICS}

DRY_RUN_COMMANDS: tuple[dict[str, str], ...] = (
    {"subsystem": "web", "cmd": "run +net kaleidoscope https://en.wikipedia.org/wiki/Main_Page && sleep 45 && hw web",
     "marker": "[web.pace]"},
    {"subsystem": "web", "cmd": "run +net kaleidoscope https://www.youtube.com/ && sleep 20 && hw web",
     "marker": "[web.pace]"},
    {"subsystem": "web", "cmd": "run +net kaleidoscope https://x.com/ && sleep 20 && hw web",
     "marker": "[web.pace]"},
    {"subsystem": "rayshouse", "cmd": "run rays-house-rq",
     "marker": "[rayshouse.rq] (wgpu; currently cache: None)"},
    {"subsystem": "rayshouse", "cmd": "run nvk_rtpipe_check && run nvk_rtpipe_check",
     "marker": "[nvk.rtpipe] cache hit=0 (cold) then hit=1 (warm SXPC)"},
    {"subsystem": "nvme", "cmd": "run zebra info @/data/zebra/model2.gguf && hw sexdrive.nvme.batch && hw sexdrive.nvme.wait",
     "marker": "[sexdrive.nvme.batch] / [sexdrive.nvme.wait] / [zebra] read"},
    {"subsystem": "bobbin", "cmd": "run bobbinsuite && hw bobbinsuite",
     "marker": "[bobbinsuite] case=zebra_matvec_q4k"},
    {"subsystem": "power", "cmd": "score boot && score mem && score idle && score launch jot [jot.ready] && score syscalls && sleep 10 && score syscalls && score power",
     "marker": "score power mw=... on_battery=1"},
)


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-finite JSON constant not allowed: {token}")


def strict_json_loads(text: str, *, origin: str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except ValidationError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValidationError(f"Invalid JSON in {origin}: {exc}") from exc


def validate_number(value: Any, *, field: str, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValidationError(f"Expected number for {field}, got null")
    if isinstance(value, bool):
        raise ValidationError(f"Expected number for {field}, got bool ({value!r})")
    if not isinstance(value, (int, float)):
        raise ValidationError(f"Expected number for {field}, got {type(value).__name__}")
    try:
        f = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValidationError(f"Number out of float range for {field}: {exc}") from exc
    if not math.isfinite(f):
        raise ValidationError(f"Expected finite number for {field}, got {value!r}")
    if f == 0.0:
        f = 0.0  # normalize -0.0 -> 0.0
    if f < 0.0:
        raise ValidationError(f"Expected non-negative number for {field}, got {f}")
    return f


def _safe_int(tok: str, *, field: str, max_digits: int = MAX_INT_DIGITS) -> int:
    if len(tok) > max_digits:
        raise ValidationError(f"Integer too large for {field} ({len(tok)} digits > {max_digits})")
    try:
        return int(tok)
    except (OverflowError, ValueError) as exc:
        raise ValidationError(f"Invalid integer for {field}: {tok!r}") from exc


def _safe_float(tok: str, *, field: str) -> float:
    if len(tok) > 64:
        raise ValidationError(f"Float token too long for {field}")
    try:
        f = float(tok)
    except (OverflowError, ValueError) as exc:
        raise ValidationError(f"Invalid float for {field}: {tok!r}") from exc
    v = validate_number(f, field=field, allow_none=False)
    assert v is not None
    return v


def validate_pct(value: Any, *, field: str) -> float:
    v = validate_number(value, field=field, allow_none=False)
    assert v is not None
    if v > 10000.0:
        raise ValidationError(f"Percentage {field} out of sane range: {v}")
    return v


def strip_ansi_and_normalize(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = ANSI_RE.sub("", text)
    return CTRL_RE.sub("", text)


def _host_matches(host: str, domains: tuple[str, ...]) -> bool:
    h = host.rstrip(".").lower()
    return any(h == d or h.endswith("." + d) for d in domains)


def _classify_site(raw_val: str) -> str | None:
    s = raw_val.strip().lower()
    if not s or "\\" in s:
        return None
    if s in ("youtube", "youtu"):
        return "youtube"
    if s in ("wikipedia", "wiki"):
        return "wikipedia"
    if s in ("x", "twitter"):
        return "x"
    parsed = urlparse(s if "://" in s else "https://" + s)
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    if _host_matches(host, ("youtube.com", "youtu.be")):
        return "youtube"
    if _host_matches(host, ("wikipedia.org",)):
        return "wikipedia"
    if _host_matches(host, ("x.com", "twitter.com")):
        return "x"
    return None


def _aggregate(samples: list[float], mode: str) -> float:
    if not samples:
        raise ValidationError("Cannot aggregate empty samples list")
    if mode == "latest":
        return samples[-1]
    return float(statistics.median(samples))


def _bool_token(tok: str) -> bool:
    return tok in ("true", "1")


def _safe_xml_text(text: Any) -> str:
    cleaned = XML_INVALID_RE.sub("", str(text))
    return xml_escape(cleaned, {'"': "&quot;", "'": "&apos;"})


def _md_cell(val: Any) -> str:
    return str(val).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("|", r"\|")


def load_baseline(path: Path | None) -> tuple[str, dict[str, MetricSpec], dict[str, dict[str, float]]]:
    """Return (baseline_name, specs_by_key, per_metric_thresholds)."""
    specs = dict(DEFAULT_SPECS_BY_KEY)
    thresholds: dict[str, dict[str, float]] = {}
    if path is None:
        return DEFAULT_BASELINE_NAME, specs, thresholds
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"Cannot read baseline file {path}: {exc}") from exc
    data = strict_json_loads(raw, origin=str(path))
    if not isinstance(data, dict):
        raise ValidationError(f"Baseline root must be a JSON object in {path}")
    sv = data.get("schema_version", SCHEMA_VERSION)
    if isinstance(sv, bool) or sv != SCHEMA_VERSION:
        raise ValidationError(f"Unsupported baseline schema_version: {sv!r} (expected {SCHEMA_VERSION})")
    name = data.get("name", path.stem)
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("Baseline 'name' must be a non-empty string")
    metrics_obj = data.get("metrics")
    if not isinstance(metrics_obj, dict) or not metrics_obj:
        raise ValidationError("Baseline 'metrics' must be a non-empty JSON object")

    for key, entry in metrics_obj.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(f"Invalid metric key in baseline: {key!r}")
        if not isinstance(entry, dict):
            base_val = validate_number(entry, field=f"baseline.metrics.{key}", allow_none=True)
            if key not in specs:
                raise ValidationError(f"Unknown metric {key!r} requires full object spec in baseline")
            old = specs[key]
            specs[key] = dataclasses.replace(old, baseline=base_val, source=f"baseline:{path.name}")
            continue
        old = specs.get(key)
        direction = entry.get("direction", old.direction if old else None)
        if direction not in VALID_DIRECTIONS:
            raise ValidationError(f"Metric {key!r} has invalid direction {direction!r}; expected {VALID_DIRECTIONS}")
        agg = entry.get("agg", old.agg if old else "median")
        if agg not in VALID_AGGREGATIONS:
            raise ValidationError(f"Metric {key!r} has invalid agg {agg!r}; expected {VALID_AGGREGATIONS}")
        if "baseline" not in entry:
            raise ValidationError(f"Metric {key!r} in baseline must include 'baseline' key (number or null)")
        base_val = validate_number(entry["baseline"], field=f"baseline.metrics.{key}.baseline", allow_none=True)
        subsystem = entry.get("subsystem", old.subsystem if old else "custom")
        label = entry.get("label", old.label if old else key)
        unit = entry.get("unit", old.unit if old else "")
        source = entry.get("source", f"baseline:{path.name}")
        note = entry.get("note", old.note if old else "")
        for sfield, sval in (("subsystem", subsystem), ("label", label), ("unit", unit), ("source", source), ("note", note)):
            if not isinstance(sval, str):
                raise ValidationError(f"Metric {key!r} field {sfield!r} must be a string")
        specs[key] = MetricSpec(
            key=key,
            subsystem=subsystem,
            label=label,
            unit=unit,
            direction=direction,
            baseline=base_val,
            source=source,
            agg=agg,
            note=note,
        )
        t_cfg: dict[str, float] = {}
        if "regression_pct" in entry:
            t_cfg["regression_pct"] = validate_pct(entry["regression_pct"], field=f"baseline.metrics.{key}.regression_pct")
        if "improve_pct" in entry:
            t_cfg["improve_pct"] = validate_pct(entry["improve_pct"], field=f"baseline.metrics.{key}.improve_pct")
        if t_cfg:
            thresholds[key] = t_cfg
    return name, specs, thresholds


def parse_log_text(raw: str) -> dict[str, Any]:
    """Parse captured x17 serial/console log text into raw samples, metadata, warnings, and correctness failures."""
    text = strip_ansi_and_normalize(raw)
    samples: dict[str, list[float]] = {}
    warnings: list[str] = []
    correctness_failures: list[str] = []
    details: dict[str, Any] = {
        "web_sites": {},
        "rayshouse_cache_hits": 0,
        "rayshouse_cache_misses": 0,
        "rayshouse_verdicts": [],
        "nvk_rtpipe_verdicts": [],
        "nvme_dma_modes": [],
        "nvme_irq_silent": 0,
        "bobbin_q4k": [],
        "power_ac_samples_skipped": 0,
    }
    current_site: str | None = None
    pending_rtpipe_ms: list[float] = []

    def add(key: str, val: float) -> None:
        v = validate_number(val, field=f"parsed.{key}", allow_none=False)
        assert v is not None
        samples.setdefault(key, []).append(v)

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        # Only update site context on command lines running kaleidoscope or explicit site= lines.
        low_line = stripped.lower()
        is_kaleidoscope_cmd = "kaleidoscope" in low_line and ("run " in low_line or low_line.startswith("remote>"))
        if is_kaleidoscope_cmd or "site=" in low_line:
            matched_hints = list(SITE_HINT_RE.finditer(stripped))
            if matched_hints:
                classified_any: str | None = None
                for hint_m in matched_hints:
                    candidate = hint_m.group("site") or hint_m.group("url") or ""
                    classified = _classify_site(candidate)
                    if classified is not None:
                        classified_any = classified
                current_site = classified_any

        m = WEB_PACE_RE.search(stripped)
        if m:
            frames = _safe_int(m.group("frames"), field=f"line {line_no} frames")
            busy_ms = _safe_float(m.group("busy_ms"), field=f"line {line_no} busy_ms")
            worst_event_ms = _safe_float(m.group("worst_event_ms"), field=f"line {line_no} worst_event_ms")
            quiet = _safe_int(m.group("quiet"), field=f"line {line_no} quiet")
            add("web_pace_worst_event_ms", worst_event_ms)
            if frames == 0:
                add("web_pace_idle_busy_ms", busy_ms)
            if current_site in ("youtube", "x", "wikipedia"):
                add(f"web_pace_{current_site}_busy_ms", busy_ms)
                s_info = details["web_sites"].setdefault(current_site, {"samples": 0, "quiet_max": 0, "frames_total": 0})
                s_info["samples"] += 1
                s_info["quiet_max"] = max(s_info["quiet_max"], quiet)
                s_info["frames_total"] += frames
            continue

        if RAYSHOUSE_DEVICE_RE.search(stripped):
            continue

        m = RAYSHOUSE_PIPE_RE.search(stripped)
        if m:
            add("rayshouse_pipeline_ms", _safe_float(m.group("ms"), field=f"line {line_no} rayshouse pipe ms"))
            continue

        m = RAYSHOUSE_STEP_RE.search(stripped)
        if m:
            wrong = _safe_int(m.group("wrong"), field=f"line {line_no} rayshouse wrong")
            add("rayshouse_trace_ms", _safe_float(m.group("trace_ms"), field=f"line {line_no} rayshouse trace_ms"))
            if wrong > 0:
                correctness_failures.append(f"line {line_no}: rayshouse.rq step={m.group('step')} wrong={wrong}")
            continue

        m = RAYSHOUSE_VERDICT_RE.search(stripped)
        if m:
            verdict = m.group("verdict")
            details["rayshouse_verdicts"].append(verdict)
            add("rayshouse_total_ms", _safe_float(m.group("total_ms"), field=f"line {line_no} rayshouse total_ms"))
            if verdict != "PASS":
                correctness_failures.append(f"line {line_no}: rayshouse.rq verdict={verdict}")
            continue

        m = RAYSHOUSE_ERR_RE.search(stripped)
        if m:
            correctness_failures.append(f"line {line_no}: rayshouse.rq {m.group('msg')}")
            continue

        m = NVK_PIPE_RE.search(stripped)
        if m:
            pending_rtpipe_ms.append(_safe_float(m.group("ms"), field=f"line {line_no} nvk.rtpipe pipeline ms"))
            continue

        m = NVK_CACHE_RE.search(stripped)
        if m:
            hit = _safe_int(m.group("hit"), field=f"line {line_no} cache hit", max_digits=1)
            load_ms = _safe_float(m.group("load_ms"), field=f"line {line_no} cache load_ms")
            if hit == 1:
                details["rayshouse_cache_hits"] += 1
                add("nvk_rtpipe_cache_warm_load_ms", load_ms)
                for p_ms in pending_rtpipe_ms:
                    add("nvk_rtpipe_pipeline_warm_ms", p_ms)
            else:
                details["rayshouse_cache_misses"] += 1
                add("nvk_rtpipe_cache_cold_load_ms", load_ms)
                for p_ms in pending_rtpipe_ms:
                    add("nvk_rtpipe_pipeline_cold_ms", p_ms)
            pending_rtpipe_ms.clear()
            continue

        m = NVK_PASS_TRACE_RE.search(stripped)
        if m:
            add("rayshouse_trace_ms", _safe_float(m.group("trace_ms"), field=f"line {line_no} nvk.rtpipe trace_ms"))
            continue

        m = NVK_PASS_VERDICT_RE.search(stripped)
        if m:
            label = m.group("label")
            wrong = _safe_int(m.group("wrong"), field=f"line {line_no} nvk.rtpipe wrong")
            if label == "FAIL" or wrong > 0:
                correctness_failures.append(
                    f"line {line_no}: nvk.rtpipe pass={m.group('pass_id')} label={label} wrong={wrong}"
                )
            continue

        m = NVK_ERR_RE.search(stripped)
        if m:
            if pending_rtpipe_ms:
                warnings.append(
                    f"line {line_no}: unclassified nvk.rtpipe pipeline= ms samples ({len(pending_rtpipe_ms)}) cleared on error"
                )
                pending_rtpipe_ms.clear()
            correctness_failures.append(f"line {line_no}: nvk.rtpipe {m.group('msg')}")
            continue

        m = NVK_FINAL_RE.search(stripped)
        if m:
            if pending_rtpipe_ms:
                warnings.append(
                    f"line {line_no}: unclassified nvk.rtpipe pipeline= ms samples ({len(pending_rtpipe_ms)}) cleared on run end"
                )
                pending_rtpipe_ms.clear()
            verdict = m.group("verdict")
            details["nvk_rtpipe_verdicts"].append(verdict)
            if verdict != "complete":
                correctness_failures.append(f"line {line_no}: nvk.rtpipe {verdict}")
            continue

        m = NVME_BATCH_RE.search(stripped)
        if m:
            add("nvme_batch_sleeps", _safe_float(m.group("sleeps"), field=f"line {line_no} nvme sleeps"))
            dma = m.group("dma")
            if dma not in details["nvme_dma_modes"]:
                details["nvme_dma_modes"].append(dma)
            continue

        m = NVME_BATCH_ERR_RE.search(stripped)
        if m:
            correctness_failures.append(f"line {line_no}: sexdrive.nvme {m.group('msg')}")
            continue

        m = NVME_WAIT_RE.search(stripped)
        if m:
            add("nvme_wait_polls", _safe_float(m.group("polls"), field=f"line {line_no} nvme polls"))
            add("nvme_wait_elapsed_ticks", _safe_float(m.group("elapsed_ticks"), field=f"line {line_no} nvme elapsed_ticks"))
            res_tok = m.group("result")
            if res_tok.startswith("Err("):
                correctness_failures.append(f"line {line_no}: sexdrive.nvme.wait result={res_tok}")
            continue

        m = NVME_POLL_END_RE.search(stripped)
        if m:
            add("nvme_wait_polls", _safe_float(m.group("polls"), field=f"line {line_no} nvme poll.end polls"))
            if m.group("found") == "0":
                warnings.append(f"line {line_no}: sexdrive.nvme.poll.end found=0 cid={m.group('cid')}")
            continue

        m = NVME_IRQ_SILENT_RE.search(stripped)
        if m:
            details["nvme_irq_silent"] += 1
            warnings.append(f"line {line_no}: NVMe IRQ fell back to polling (waits={m.group('waits')})")
            continue

        m = ZEBRA_READ_RE.search(stripped)
        if m:
            mib = _safe_float(m.group("mib"), field=f"line {line_no} zebra read mib")
            sec = _safe_float(m.group("sec"), field=f"line {line_no} zebra read sec")
            if sec > 0.0:
                add("disk_read_mib_s", round(mib / sec, 2))
            else:
                warnings.append(f"line {line_no}: ignored [zebra] read with sec=0")
            continue

        m = BOBBIN_CASE_RE.search(stripped)
        if m:
            case_name = m.group("case")
            res = m.group("result")
            wrong = _safe_int(m.group("wrong"), field=f"line {line_no} bobbin wrong")
            fence_ok = _bool_token(m.group("fence_ok"))
            if case_name == "zebra_matvec_q4k":
                gpu_ms = _safe_float(m.group("gpu_ms"), field=f"line {line_no} bobbin gpu_ms")
                compile_ms = _safe_float(m.group("compile_ms"), field=f"line {line_no} bobbin compile_ms")
                regs = _safe_float(m.group("regs"), field=f"line {line_no} bobbin regs")
                add("bobbin_q4k_gpu_ms", gpu_ms)
                add("bobbin_q4k_compile_ms", compile_ms)
                add("bobbin_q4k_regs", regs)
                details["bobbin_q4k"].append({
                    "result": res,
                    "wrong": wrong,
                    "bytes": _safe_int(m.group("bytes"), field=f"line {line_no} bobbin bytes"),
                    "regs": int(regs),
                    "shared": _safe_int(m.group("shared"), field=f"line {line_no} bobbin shared"),
                    "compile_ms": compile_ms,
                    "gpu_ms": gpu_ms,
                    "fence_ok": fence_ok,
                })
            if res != "pass" or wrong > 0 or not fence_ok:
                correctness_failures.append(
                    f"line {line_no}: bobbinsuite case={case_name} result={res} wrong={wrong} fence_ok={fence_ok}"
                )
            continue

        m = BOBBIN_FAIL_REASON_RE.search(stripped)
        if m:
            correctness_failures.append(
                f"line {line_no}: bobbinsuite case={m.group('case')} result=fail reason={m.group('reason')}"
            )
            continue

        m = BOBBIN_SPECIAL_RESULT_RE.search(stripped)
        if m:
            res = m.group("result")
            wrong = _safe_int(m.group("wrong"), field=f"line {line_no} bobbin special wrong")
            if res != "pass" or wrong > 0:
                correctness_failures.append(
                    f"line {line_no}: bobbinsuite case={m.group('case')} result={res} wrong={wrong}"
                )
            continue

        m = BOBBIN_STOPPED_RE.search(stripped)
        if m:
            correctness_failures.append(
                f"line {line_no}: bobbinsuite stopped step={m.group('step')} reason={m.group('reason')}"
            )
            continue

        m = BOBBIN_FATAL_RE.search(stripped)
        if m:
            correctness_failures.append(f"line {line_no}: bobbinsuite.fatal {m.group('msg')}")
            continue

        m = BOBBIN_COMPLETE_RE.search(stripped)
        if m:
            passed = _safe_int(m.group("passed"), field=f"line {line_no} bobbin passed")
            total = _safe_int(m.group("total"), field=f"line {line_no} bobbin total")
            if total > 0:
                add("bobbinsuite_pass_ratio", round(passed / total, 4))
            else:
                warnings.append(f"line {line_no}: bobbinsuite complete total=0 ignored")
            if passed != total:
                correctness_failures.append(f"line {line_no}: bobbinsuite complete passed={passed}/{total}")
            continue

        m = SCORE_POWER_RE.search(stripped)
        if m:
            on_battery = _safe_int(m.group("on_battery"), field=f"line {line_no} on_battery", max_digits=1)
            sample_count = _safe_int(m.group("samples"), field=f"line {line_no} power samples")
            if on_battery == 1 and sample_count > 0:
                add("score_power_mw", _safe_float(m.group("mw"), field=f"line {line_no} power mw"))
            elif on_battery == 1 and sample_count == 0:
                warnings.append(f"line {line_no}: score power samples=0 ignored")
            elif on_battery == 0:
                details["power_ac_samples_skipped"] += 1
                warnings.append(
                    f"line {line_no}: score power on_battery=0 (AC attached); excluded from battery idle power metric"
                )
            continue

        if SCORE_POWER_UNKNOWN_RE.search(stripped):
            warnings.append(f"line {line_no}: score power unknown (no battery _BST samples)")
            continue

        m = SCORE_IDLE_RE.search(stripped)
        if m:
            pct_x10 = _safe_int(m.group("pct_x10"), field=f"line {line_no} idle pct_x10")
            add("idle_pct", pct_x10 / 10.0)
            continue

        m = SCORE_SYSCALLS_RE.search(stripped)
        if m:
            dt_ms = _safe_int(m.group("dt_ms"), field=f"line {line_no} syscalls dt_ms")
            if dt_ms > 0:
                add("idle_syscalls_per_s", _safe_float(m.group("syscalls_per_s"), field=f"line {line_no} syscalls_per_s"))
            continue

        m = SCORE_BOOT_RE.search(stripped)
        if m:
            add("boot_os_ms", _safe_float(m.group("kernel_to_desktop_ms"), field=f"line {line_no} kernel_to_desktop_ms"))
            continue

        m = SCORE_MEM_RE.search(stripped)
        if m:
            add("score_mem_free_mib", _safe_float(m.group("free_mib"), field=f"line {line_no} free_mib"))
            continue

        m = SCORE_LAUNCH_ERR_RE.search(stripped)
        if m:
            correctness_failures.append(f"line {line_no}: score launch name={m.group('name')} {m.group('msg')}")
            continue

        m = SCORE_LAUNCH_RE.search(stripped)
        if m and m.group("name") == "jot":
            us = _safe_int(m.group("us"), field=f"line {line_no} score launch us")
            add("launch_editor_ms", round(us / 1000.0, 3))
            continue

    if pending_rtpipe_ms:
        warnings.append(
            f"unclassified nvk.rtpipe pipeline= ms samples ({len(pending_rtpipe_ms)}) with no trailing cache hit=0|1 line"
        )

    return {
        "samples": samples,
        "warnings": warnings,
        "correctness_failures": correctness_failures,
        "details": details,
    }


def parse_json_in(path: Path) -> dict[str, Any]:
    """Load and strictly validate a normalized metrics JSON input."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"Cannot read --json-in file {path}: {exc}") from exc
    data = strict_json_loads(raw, origin=str(path))
    if not isinstance(data, dict):
        raise ValidationError("--json-in root must be a JSON object")
    sv = data.get("schema_version", SCHEMA_VERSION)
    if isinstance(sv, bool) or sv != SCHEMA_VERSION:
        raise ValidationError(f"Unsupported --json-in schema_version: {sv!r} (expected {SCHEMA_VERSION})")
    metrics_obj = data.get("metrics")
    if not isinstance(metrics_obj, dict):
        raise ValidationError("--json-in must contain a 'metrics' JSON object")
    samples: dict[str, list[float]] = {}
    for key, val in metrics_obj.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(f"Invalid metric key in --json-in: {key!r}")
        if isinstance(val, dict):
            if "value" in val:
                v = validate_number(val["value"], field=f"metrics.{key}.value", allow_none=True)
                if v is not None:
                    samples[key] = [v]
            elif "samples" in val:
                arr = val["samples"]
                if not isinstance(arr, list):
                    raise ValidationError(f"metrics.{key}.samples must be a list")
                samples[key] = [
                    validate_number(item, field=f"metrics.{key}.samples[{i}]", allow_none=False)  # type: ignore[misc]
                    for i, item in enumerate(arr)
                ]
            else:
                raise ValidationError(f"metrics.{key} object must contain 'value' or 'samples'")
        elif val is not None:
            v = validate_number(val, field=f"metrics.{key}", allow_none=False)
            assert v is not None
            samples[key] = [v]

    warnings = data.get("warnings", [])
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        raise ValidationError("--json-in 'warnings' must be a list of strings")
    failures = data.get("correctness_failures", [])
    if not isinstance(failures, list) or not all(isinstance(f, str) for f in failures):
        raise ValidationError("--json-in 'correctness_failures' must be a list of strings")
    details = data.get("details", {})
    if not isinstance(details, dict):
        raise ValidationError("--json-in 'details' must be a JSON object")
    return {
        "samples": samples,
        "warnings": list(warnings),
        "correctness_failures": list(failures),
        "details": dict(details),
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise ValidationError(f"HTTP redirect refused ({code} -> {newurl}); redirects are disabled")


def fetch_url_text(url: str, *, timeout: float) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValidationError(f"Invalid --url (expected http(s)://host[:port]/path): {url!r}")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "sexos-verify-mw-stack/1"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status >= 400:
                raise ValidationError(f"HTTP fetch failed for {url}: status {status}")
            payload = resp.read(MAX_HTTP_BYTES + 1)
            if len(payload) > MAX_HTTP_BYTES:
                raise ValidationError(f"HTTP response from {url} exceeded {MAX_HTTP_BYTES} bytes cap")
            headers = getattr(resp, "headers", None)
            if headers is not None and not headers.get("Content-Encoding"):
                cl_raw = headers.get("Content-Length")
                if cl_raw is not None:
                    cl_s = cl_raw.strip()
                    if cl_s.isascii() and cl_s.isdigit():
                        expected = _safe_int(cl_s, field="Content-Length", max_digits=20)
                        if len(payload) != expected:
                            raise ValidationError(
                                f"Truncated HTTP response from {url}: got {len(payload)} bytes, expected Content-Length={expected}"
                            )
            return payload.decode("utf-8", errors="replace")
    except ValidationError:
        raise
    except urllib.error.HTTPError as exc:
        raise ValidationError(f"HTTP fetch failed for {url}: HTTP {exc.code} {exc.reason}") from exc
    except (http.client.HTTPException, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValidationError(f"Unreachable --url {url}: {exc}") from exc


def evaluate(
    parsed: dict[str, Any],
    *,
    baseline_name: str,
    specs: dict[str, MetricSpec],
    per_metric_thresholds: dict[str, dict[str, float]],
    regression_pct: float,
    improve_pct: float,
    aggregation_override: str | None,
    require_all: bool,
    source_desc: str,
) -> dict[str, Any]:
    samples_map: dict[str, list[float]] = parsed["samples"]
    rows: list[dict[str, Any]] = []
    counts = {
        STATUS_IMPROVED: 0,
        STATUS_PASS: 0,
        STATUS_REGRESSED: 0,
        STATUS_UNBASELINED: 0,
        STATUS_MISSING: 0,
    }

    for key, spec in specs.items():
        s_list = samples_map.get(key, [])
        agg_mode = aggregation_override if aggregation_override is not None else spec.agg
        t_cfg = per_metric_thresholds.get(key, {})
        reg_tol = t_cfg.get("regression_pct", regression_pct)
        imp_tol = t_cfg.get("improve_pct", improve_pct)

        if not s_list:
            status = STATUS_MISSING
            value = None
            delta_pct = None
            ratio = None
        else:
            value = _aggregate(s_list, agg_mode)
            if spec.baseline is None:
                status = STATUS_UNBASELINED
                delta_pct = None
                ratio = None
            elif spec.baseline == 0.0:
                if value == 0.0:
                    status = STATUS_PASS
                    delta_pct = 0.0
                    ratio = 1.0
                else:
                    delta_pct = None
                    ratio = None
                    status = STATUS_IMPROVED if spec.direction == "higher" else STATUS_REGRESSED
            else:
                try:
                    raw_delta = (value - spec.baseline) / spec.baseline * 100.0
                    raw_ratio = value / spec.baseline
                except OverflowError:
                    raw_delta = math.inf
                    raw_ratio = math.inf
                delta_pct = raw_delta if math.isfinite(raw_delta) else None
                ratio = raw_ratio if math.isfinite(raw_ratio) else None
                if delta_pct is not None:
                    signed_imp = -delta_pct if spec.direction == "lower" else delta_pct
                    if signed_imp < -reg_tol:
                        status = STATUS_REGRESSED
                    elif signed_imp > imp_tol:
                        status = STATUS_IMPROVED
                    else:
                        status = STATUS_PASS
                else:
                    # Extreme finite overflow: determine direction directly from value vs baseline.
                    better = value < spec.baseline if spec.direction == "lower" else value > spec.baseline
                    status = STATUS_IMPROVED if better else STATUS_REGRESSED

        counts[status] += 1
        rows.append({
            "key": key,
            "subsystem": spec.subsystem,
            "label": spec.label,
            "unit": spec.unit,
            "direction": spec.direction,
            "aggregation": agg_mode,
            "value": round(value, 6) if value is not None else None,
            "sample_count": len(s_list),
            "baseline": spec.baseline,
            "delta_pct": round(delta_pct, 3) if delta_pct is not None else None,
            "ratio": round(ratio, 6) if ratio is not None else None,
            "status": status,
            "regression_pct": reg_tol,
            "improve_pct": imp_tol,
            "source": spec.source,
            "note": spec.note,
        })

    for key in sorted(k for k in samples_map if k not in specs and samples_map[k]):
        s_list = samples_map[key]
        val = _aggregate(s_list, aggregation_override or "median")
        counts[STATUS_UNBASELINED] += 1
        rows.append({
            "key": key,
            "subsystem": "extra",
            "label": key,
            "unit": "",
            "direction": "lower",
            "aggregation": aggregation_override or "median",
            "value": round(val, 6),
            "sample_count": len(s_list),
            "baseline": None,
            "delta_pct": None,
            "ratio": None,
            "status": STATUS_UNBASELINED,
            "regression_pct": regression_pct,
            "improve_pct": improve_pct,
            "source": "extra (not in baseline)",
            "note": "",
        })

    correctness_failures = list(parsed["correctness_failures"])
    passed = (
        counts[STATUS_REGRESSED] == 0
        and len(correctness_failures) == 0
        and (not require_all or counts[STATUS_MISSING] == 0)
    )
    metrics_flat = {r["key"]: r["value"] for r in rows if r["value"] is not None}

    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_name": baseline_name,
        "source": source_desc,
        "require_all": require_all,
        "passed": passed,
        "counts": counts,
        "correctness_failures": correctness_failures,
        "warnings": list(parsed["warnings"]),
        "details": parsed["details"],
        "metrics": metrics_flat,
        "results": rows,
    }


def _fmt_num(val: float | None, unit: str = "") -> str:
    if val is None:
        return "—"
    if val == 0.0:
        s = "0"
    elif abs(val) >= 1000:
        s = f"{val:,.1f}" if val % 1 else f"{int(round(val)):,}"
    elif val % 1:
        s = f"{val:.2f}".rstrip("0").rstrip(".")
    else:
        s = f"{int(round(val))}"
    return f"{s} {unit}".strip() if unit else s


def _fmt_delta(row: dict[str, Any]) -> str:
    ratio = row["ratio"]
    delta_pct = row["delta_pct"]
    if ratio is None or delta_pct is None:
        return "—"
    if ratio == 0.0:
        return "0.00x (-100.0%)"
    if ratio >= 100.0:
        return f"{ratio:.0f}x ({delta_pct:+.0f}%)"
    return f"{ratio:.2f}x ({delta_pct:+.1f}%)"


def render_markdown(report: dict[str, Any]) -> str:
    counts = report["counts"]
    verdict = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"# x17 MW Stack Proof Report ({verdict})",
        "",
        f"- **Baseline:** `{_md_cell(report['baseline_name'])}`",
        f"- **Source:** `{_md_cell(report['source'])}`",
        f"- **Summary:** {counts[STATUS_IMPROVED]} improved · {counts[STATUS_PASS]} pass · "
        f"{counts[STATUS_REGRESSED]} regressed · {counts[STATUS_UNBASELINED]} unbaselined · "
        f"{counts[STATUS_MISSING]} missing",
        "",
        "| Subsystem | Metric | Current | Baseline | Ratio / Delta | Better | Status |",
        "|-----------|--------|--------:|---------:|--------------:|:------:|:------:|",
    ]
    for r in report["results"]:
        arrow = "↓" if r["direction"] == "lower" else "↑"
        lines.append(
            f"| {_md_cell(r['subsystem'])} | {_md_cell(r['label'])} | "
            f"{_md_cell(_fmt_num(r['value'], r['unit']))} | "
            f"{_md_cell(_fmt_num(r['baseline'], r['unit']))} | "
            f"{_md_cell(_fmt_delta(r))} | {arrow} | **{_md_cell(r['status'])}** |"
        )
    if report["correctness_failures"]:
        lines.extend(["", "## Correctness Failures", ""])
        for f in report["correctness_failures"]:
            lines.append(f"- {_md_cell(f)}")
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        for w in report["warnings"]:
            lines.append(f"- {_md_cell(w)}")
    lines.append("")
    return "\n".join(lines)


def render_svg(report: dict[str, Any]) -> str:
    """Render a self-contained, strictly valid XML SVG delta chart."""
    rows = report["results"]
    width = 960
    header_h = 84
    row_h = 30
    footer_h = 38
    height = header_h + max(len(rows), 1) * row_h + footer_h

    cx = 620.0
    half_bar = 135.0
    max_log_span = math.log1p(10.0)

    colors = {
        STATUS_IMPROVED: "#22c55e",
        STATUS_PASS: "#38bdf8",
        STATUS_REGRESSED: "#ef4444",
        STATUS_UNBASELINED: "#a1a1aa",
        STATUS_MISSING: "#52525b",
    }

    counts = report["counts"]
    verdict = "PASS" if report["passed"] else "FAIL"
    verdict_color = "#22c55e" if report["passed"] else "#ef4444"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="x17 MW Stack Proof Delta Chart">',
        "  <style>",
        "    text { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        "    .title { fill: #f4f4f5; font-size: 16px; font-weight: 700; }",
        "    .sub { fill: #a1a1aa; font-size: 11px; }",
        "    .hdr { fill: #d4d4d8; font-size: 11px; font-weight: 700; }",
        "    .lbl { fill: #e4e4e7; font-size: 11px; }",
        "    .num { fill: #d4d4d8; font-size: 11px; }",
        "  </style>",
        f'  <rect width="{width}" height="{height}" fill="#09090b" rx="8"/>',
        f'  <text x="20" y="30" class="title">x17 MW Stack Proof vs {_safe_xml_text(report["baseline_name"])}</text>',
        f'  <text x="{width - 20}" y="30" text-anchor="end" font-size="14" font-weight="700" fill="{verdict_color}">{_safe_xml_text(verdict)}</text>',
        f'  <text x="20" y="50" class="sub">{_safe_xml_text(counts[STATUS_IMPROVED])} improved · {_safe_xml_text(counts[STATUS_PASS])} pass · {_safe_xml_text(counts[STATUS_REGRESSED])} regressed · {_safe_xml_text(counts[STATUS_UNBASELINED])} unbaselined · {_safe_xml_text(counts[STATUS_MISSING])} missing</text>',
        '  <text x="20" y="72" class="hdr">METRIC</text>',
        '  <text x="370" y="72" text-anchor="end" class="hdr">CURRENT</text>',
        '  <text x="465" y="72" text-anchor="end" class="hdr">BASELINE</text>',
        f'  <text x="{cx:.0f}" y="72" text-anchor="middle" class="hdr">REGRESSED ◄  0%  ► IMPROVED</text>',
        '  <text x="940" y="72" text-anchor="end" class="hdr">DELTA / STATUS</text>',
        f'  <line x1="20" y1="78" x2="{width - 20}" y2="78" stroke="#27272a" stroke-width="1"/>',
        f'  <line x1="{cx:.1f}" y1="{header_h}" x2="{cx:.1f}" y2="{height - footer_h}" stroke="#3f3f46" stroke-width="1" stroke-dasharray="3,3"/>',
    ]

    for idx, r in enumerate(rows):
        y = header_h + idx * row_h
        if idx % 2 == 1:
            parts.append(f'  <rect x="16" y="{y + 1}" width="{width - 32}" height="{row_h - 2}" fill="#18181b" rx="3"/>')
        col = colors.get(r["status"], "#a1a1aa")
        label_txt = f"[{r['subsystem']}] {r['label']}"
        if len(label_txt) > 38:
            label_txt = label_txt[:35] + "..."
        cur_txt = _fmt_num(r["value"], r["unit"])
        base_txt = _fmt_num(r["baseline"], r["unit"])
        delta_txt = f"{_fmt_delta(r)} {r['status']}" if r["delta_pct"] is not None else r["status"]

        parts.append(f'  <text x="22" y="{y + 19}" class="lbl">{_safe_xml_text(label_txt)}</text>')
        parts.append(f'  <text x="370" y="{y + 19}" text-anchor="end" class="num">{_safe_xml_text(cur_txt)}</text>')
        parts.append(f'  <text x="465" y="{y + 19}" text-anchor="end" class="num">{_safe_xml_text(base_txt)}</text>')

        dp = r["delta_pct"]
        if dp is not None and math.isfinite(dp):
            signed_imp = -dp if r["direction"] == "lower" else dp
            mag = min(math.log1p(abs(signed_imp) / 100.0) / max_log_span, 1.0)
            bar_w = max(mag * half_bar, 2.0 if abs(signed_imp) > 0.0 else 0.0)
            bx = cx if signed_imp >= 0.0 else cx - bar_w
            parts.append(
                f'  <rect x="{bx:.2f}" y="{y + 8}" width="{bar_w:.2f}" height="14" fill="{col}" rx="2"/>'
            )
        else:
            parts.append(f'  <circle cx="{cx:.1f}" cy="{y + 15}" r="3" fill="{col}"/>')

        parts.append(
            f'  <text x="940" y="{y + 19}" text-anchor="end" font-size="10.5" font-weight="700" fill="{col}">'
            f'{_safe_xml_text(delta_txt)}</text>'
        )

    fy = height - 14
    parts.append(
        f'  <text x="20" y="{fy}" class="sub">log1p-scaled delta bar (clamped at 10x); exact ratio printed on right · source: {_safe_xml_text(report["source"])}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def render_plan(baseline_name: str, specs: dict[str, MetricSpec]) -> str:
    lines = [
        f"# x17 MW Stack Proof Plan (dry-run; baseline: {baseline_name})",
        "",
        "## Planned Hardware Command Sequence",
    ]
    for i, step in enumerate(DRY_RUN_COMMANDS, start=1):
        lines.append(f"  {i}. [{step['subsystem']}] {step['cmd']}  (expects: {step['marker']})")
    lines.extend(["", "## Tracked Metrics & Baseline Provenance"])
    for spec in specs.values():
        b = _fmt_num(spec.baseline, spec.unit)
        arrow = "lower" if spec.direction == "lower" else "higher"
        lines.append(f"  - {spec.key} ({spec.subsystem}, {arrow}): baseline={b}  [{spec.source}]")
    lines.append("")
    return "\n".join(lines)


def _write_text(path: Path, content: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"Cannot write output {path}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="x17 bare-metal MW stack proof runner & offline log analyzer")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--log", type=Path, help="Offline x17 serial/console log path")
    src.add_argument("--json-in", type=Path, help="Normalized metrics JSON input path")
    src.add_argument("--url", help="Live HTTP URL on x17 tether server (strict timeout, no redirects)")
    src.add_argument("--dry-run", "--print-plan", dest="dry_run", action="store_true",
                     help="Emit exact checks, baselines, and command sequence without touching hardware")
    p.add_argument("--baseline", type=Path, help="Optional JSON baseline override (strictly validated)")
    p.add_argument("--regression-pct", type=float, default=5.0, help="Default regression tolerance %% (default: 5.0)")
    p.add_argument("--improve-pct", type=float, default=5.0, help="Default improvement threshold %% (default: 5.0)")
    p.add_argument("--aggregation", choices=VALID_AGGREGATIONS, default=None,
                   help="Override per-metric aggregation (median or latest)")
    p.add_argument("--timeout", type=float, default=5.0,
                   help="HTTP timeout in seconds for --url (default: 5.0, max: 3600.0)")
    p.add_argument("--require-all", action="store_true", help="Exit non-zero if any tracked metric is MISSING")
    p.add_argument("--json-out", type=Path, help="Write strict normalized JSON report (schema v1)")
    p.add_argument("--md-out", type=Path, help="Write concise Markdown delta table vs baseline")
    p.add_argument("--svg-out", type=Path, help="Write self-contained valid XML SVG delta chart")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        regression_pct = validate_pct(args.regression_pct, field="--regression-pct")
        improve_pct = validate_pct(args.improve_pct, field="--improve-pct")
        timeout = validate_number(args.timeout, field="--timeout", allow_none=False)
        assert timeout is not None
        if timeout <= 0.0 or timeout > MAX_TIMEOUT_SECS:
            raise ValidationError(f"--timeout must be in (0, {MAX_TIMEOUT_SECS}]")
        baseline_name, specs, thresholds = load_baseline(args.baseline)

        if args.dry_run:
            if args.svg_out is not None:
                raise ValidationError("--svg-out is not supported with --dry-run (no metrics to chart)")
            plan_txt = render_plan(baseline_name, specs)
            sys.stdout.write(plan_txt)
            if args.json_out:
                plan_json = {
                    "schema_version": SCHEMA_VERSION,
                    "mode": "dry-run",
                    "baseline_name": baseline_name,
                    "commands": list(DRY_RUN_COMMANDS),
                    "metrics": [dataclasses.asdict(s) for s in specs.values()],
                }
                _write_text(args.json_out, json.dumps(plan_json, allow_nan=False, indent=2) + "\n")
            if args.md_out:
                _write_text(args.md_out, plan_txt)
            return 0

        if args.log is not None:
            try:
                raw = args.log.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise ValidationError(f"Cannot read --log {args.log}: {exc}") from exc
            parsed = parse_log_text(raw)
            source_desc = str(args.log)
        elif args.json_in is not None:
            parsed = parse_json_in(args.json_in)
            source_desc = str(args.json_in)
        elif args.url is not None:
            raw = fetch_url_text(args.url, timeout=timeout)
            parsed = parse_log_text(raw)
            source_desc = args.url
        else:
            raise ValidationError("Choose one input mode: --log, --json-in, --url, or --dry-run/--print-plan")

        report = evaluate(
            parsed,
            baseline_name=baseline_name,
            specs=specs,
            per_metric_thresholds=thresholds,
            regression_pct=regression_pct,
            improve_pct=improve_pct,
            aggregation_override=args.aggregation,
            require_all=bool(args.require_all),
            source_desc=source_desc,
        )

        if args.json_out:
            _write_text(args.json_out, json.dumps(report, allow_nan=False, indent=2) + "\n")
        md_text = render_markdown(report)
        if args.md_out:
            _write_text(args.md_out, md_text)
        if args.svg_out:
            _write_text(args.svg_out, render_svg(report))

        if not (args.json_out or args.md_out or args.svg_out):
            sys.stdout.write(md_text)
        else:
            c = report["counts"]
            verdict = "PASS" if report["passed"] else "FAIL"
            sys.stdout.write(
                f"{verdict}: {c[STATUS_IMPROVED]} improved, {c[STATUS_PASS]} pass, "
                f"{c[STATUS_REGRESSED]} regressed, {c[STATUS_UNBASELINED]} unbaselined, "
                f"{c[STATUS_MISSING]} missing, {len(report['correctness_failures'])} correctness failures\n"
            )
        return 0 if report["passed"] else 1
    except ValidationError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
