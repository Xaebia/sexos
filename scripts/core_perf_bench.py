#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""SexOS Core Performance Benchmark Harness & Regression Gate.

Factory benchmark runner and strict JSON regression gate covering non-browser
core crates (plus ``sex-js``) on ``origin/master``. Pure Python 3 standard
library (zero third-party Python dependencies).

Supports two real execution backends:
  1. Direct Cargo ``--locked --release`` test hooks (``--no-run --message-format=json``
     to locate compiled test binaries, followed by ``warmup`` + ``iters`` direct
     ``--exact [--ignored] --nocapture`` executions to gather real sample
     distributions: ``min``, ``mean``, ``p50`` median, and ``p99``).
  2. Ephemeral release micro-benchmark harnesses compiled in an isolated ``/tmp``
     crate via ``cargo build --release --offline`` against live repository
     crates (always cleaned up in ``try/finally``).

Suites:
  Cargo release-test hooks:
    - ``io-ring``   : ``sex-io-ring`` lock-free SPSC throughput & latency
    - ``speech``    : ``sex-speech`` Whisper 400-pt FFT Mel + lazy top-K decoder
    - ``image``     : ``sex-image`` ``fit_within``, GIF decode, ``view_into``, ``rotate_into``
    - ``font``      : ``sex-font`` ``ShaperFast``, ``GlyphAtlas``, DDA ``Raster``, ``stem_darken``
    - ``js``        : ``sex-js`` ``CodeCache`` hot paths + ``ShapeTable`` monomorphic IC
    - ``textedit``  : ``sex-textedit`` ignored velocity bench (SWAR find, highlight, wrap)
    - ``bobbin``    : ``sex-bobbin`` RDNA 3.5 linear-scan register allocator

  Ephemeral release micro-benches (against live ``origin/master`` crates):
    - ``archive``   : ``sex-archive`` Tar + TarZst build/extract & XZ CRC64 verify
    - ``splice``    : ``sex-splice`` timeline ripple edits & render planning
    - ``voice``     : ``sex-voice`` phoneme G2P + 24 kHz formant TTS synthesis
    - ``x9-offload``: ``sex-x9-offload`` cost routing + RRNS encode/reconstruct
    - ``http``      : ``sex-http`` HPACK encode/decode + HTTP/2 client framing
    - ``rtc``       : ``sex-rtc`` VP8 frame encoding + G.711 mu-law codec
    - ``torrent``   : ``sex-torrent`` BEP 3 bencode decode & canonical check

  Meta-suites:
    - ``fast``      : ``io-ring,image,font,speech`` (default)
    - ``micro``     : ``archive,splice,voice,x9-offload,http,rtc,torrent``
    - ``all``       : every concrete suite above
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Sequence

SCHEMA_VERSION = 1
TOOL_NAME = "core_perf_bench"
DEFAULT_SUITE = "fast"
DEFAULT_WARMUP = 1
DEFAULT_ITERS = 5
DEFAULT_MAX_REGRESSION_PCT = 15.0
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_METRICS_COUNT = 2048
MAX_SAMPLES_LEN = 10_000
MAX_WARMUP = 100
MAX_ITERS = 1_000

VALID_DIRECTIONS = frozenset({"lower_is_better", "higher_is_better"})


class BenchError(Exception):
    """Fail-closed validation, execution, or schema error (CLI exit code 2)."""


@dataclass(frozen=True)
class MetricDef:
    key: str
    crate: str
    unit: str
    direction: str  # "lower_is_better" | "higher_is_better"
    description: str


@dataclass(frozen=True)
class CargoHookSpec:
    id: str
    package: str
    target_kind: str  # "lib" | "test"
    target_name: str | None
    test_filter: str
    features: tuple[str, ...]
    all_features: bool
    ignored: bool
    parser_id: str
    metrics: tuple[MetricDef, ...]


@dataclass(frozen=True)
class MicroBenchSpec:
    suite: str
    crate: str
    cargo_dep: str
    metrics: tuple[MetricDef, ...]


# ---------------------------------------------------------------------------
# Strict number / JSON / schema validators
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise BenchError(f"Non-finite JSON constant rejected: {token!r}")


def _no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise BenchError(f"Duplicate JSON key rejected: {key!r}")
        obj[key] = val
    return obj


def _strict_json_loads(text: str, *, context: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_dup_object_pairs,
        )
    except BenchError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise BenchError(f"Corrupt JSON in {context}: {exc}") from exc


def _is_finite_positive_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0.0


def _parse_positive_float(raw: str, *, context: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise BenchError(f"Non-numeric value for {context}: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise BenchError(f"Invalid non-finite or non-positive value for {context}: {raw!r}")
    return val


def _validate_nonempty_str(val: Any, *, context: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise BenchError(f"{context} must be a non-empty string, got {val!r}")
    return val


def _validate_exact_int(val: Any, *, minimum: int, maximum: int | None, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise BenchError(f"{context} must be an integer, got {val!r}")
    if val < minimum:
        raise BenchError(f"{context} must be >= {minimum}, got {val}")
    if maximum is not None and val > maximum:
        raise BenchError(f"{context} must be <= {maximum}, got {val}")
    return val


def summarize_samples(raw_samples: Sequence[float], *, context: str = "samples") -> dict[str, Any]:
    if not raw_samples:
        raise BenchError(f"{context} cannot be empty")
    if len(raw_samples) > MAX_SAMPLES_LEN:
        raise BenchError(f"{context} exceeds max sample count {MAX_SAMPLES_LEN}")

    cleaned: list[float] = []
    for idx, val in enumerate(raw_samples):
        if not _is_finite_positive_number(val):
            raise BenchError(f"{context}[{idx}] must be finite and > 0, got {val!r}")
        cleaned.append(round(float(val), 4))

    ordered = sorted(cleaned)
    n = len(ordered)
    p99_idx = min(n - 1, (n * 99) // 100)
    v_min = ordered[0]
    v_mean = round(sum(ordered) / float(n), 4)
    v_p50 = round(float(statistics.median(ordered)), 4)
    v_p99 = ordered[p99_idx]

    # Ensure rounding never breaks quantile monotonicity.
    if v_p50 < v_min:
        v_p50 = v_min
    if v_p99 < v_p50:
        v_p99 = v_p50
    if v_mean < v_min:
        v_mean = v_min

    return {
        "iters": n,
        "min": v_min,
        "mean": v_mean,
        "p50": v_p50,
        "p99": v_p99,
        "samples": cleaned,
    }


def validate_report(payload: Any, *, label: str = "report") -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BenchError(f"Malformed {label}: top-level JSON must be an object")

    sv = payload.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        raise BenchError(
            f"Malformed {label}: unsupported schema_version (expected {SCHEMA_VERSION}, got {sv!r})"
        )

    tool = payload.get("tool")
    if tool != TOOL_NAME:
        raise BenchError(f"Malformed {label}: unexpected tool {tool!r} (expected {TOOL_NAME!r})")

    _validate_nonempty_str(payload.get("generated_utc"), context=f"{label}.generated_utc")

    suites = payload.get("suites")
    if not isinstance(suites, list) or not suites:
        raise BenchError(f"Malformed {label}: 'suites' must be a non-empty list")
    seen_suites: set[str] = set()
    for idx, s in enumerate(suites):
        s_name = _validate_nonempty_str(s, context=f"{label}.suites[{idx}]")
        if s_name in seen_suites:
            raise BenchError(f"Malformed {label}: duplicate suite {s_name!r} in 'suites'")
        seen_suites.add(s_name)

    for section in ("repo", "environment"):
        if section in payload and not isinstance(payload[section], dict):
            raise BenchError(
                f"Malformed {label}: '{section}' must be an object, got {type(payload[section]).__name__}"
            )
    if "environment" in payload:
        _validate_nonempty_str(
            payload["environment"].get("host_caveat"),
            context=f"{label}.environment.host_caveat",
        )

    benchmarks = payload.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise BenchError(f"Malformed {label}: 'benchmarks' must be a non-empty object")
    if len(benchmarks) > MAX_METRICS_COUNT:
        raise BenchError(f"Malformed {label}: too many benchmark entries ({len(benchmarks)})")

    bench_suites: set[str] = set()
    for key, entry in benchmarks.items():
        _validate_nonempty_str(key, context=f"{label}.benchmarks key")
        if not isinstance(entry, dict):
            raise BenchError(f"Malformed {label}: benchmark '{key}' must be an object")

        entry_suite = _validate_nonempty_str(
            entry.get("suite"), context=f"{label}.benchmarks['{key}'].suite"
        )
        bench_suites.add(entry_suite)
        _validate_nonempty_str(entry.get("crate"), context=f"{label}.benchmarks['{key}'].crate")
        _validate_nonempty_str(entry.get("unit"), context=f"{label}.benchmarks['{key}'].unit")
        _validate_nonempty_str(entry.get("source"), context=f"{label}.benchmarks['{key}'].source")

        direction = entry.get("direction")
        if direction not in VALID_DIRECTIONS:
            raise BenchError(
                f"Malformed {label}: benchmark '{key}'.direction must be one of {sorted(VALID_DIRECTIONS)}, got {direction!r}"
            )

        _validate_exact_int(
            entry.get("warmup"),
            minimum=0,
            maximum=MAX_WARMUP,
            context=f"{label}.benchmarks['{key}'].warmup",
        )
        iters = _validate_exact_int(
            entry.get("iters"),
            minimum=1,
            maximum=MAX_SAMPLES_LEN,
            context=f"{label}.benchmarks['{key}'].iters",
        )

        for stat in ("min", "mean", "p50", "p99"):
            val = entry.get(stat)
            if not _is_finite_positive_number(val):
                raise BenchError(
                    f"Malformed {label}: benchmark '{key}'.{stat} must be a finite positive number, got {val!r}"
                )

        v_min = float(entry["min"])
        v_mean = float(entry["mean"])
        v_p50 = float(entry["p50"])
        v_p99 = float(entry["p99"])
        if v_min > v_p50 or v_p50 > v_p99 or v_mean < v_min:
            raise BenchError(
                f"Malformed {label}: benchmark '{key}' violates quantile bounds "
                f"(min={v_min}, mean={v_mean}, p50={v_p50}, p99={v_p99})"
            )

        samples = entry.get("samples")
        if not isinstance(samples, list) or len(samples) != iters:
            raise BenchError(
                f"Malformed {label}: benchmark '{key}'.samples must be a list of length {iters}"
            )
        for s_idx, s_val in enumerate(samples):
            if not _is_finite_positive_number(s_val):
                raise BenchError(
                    f"Malformed {label}: benchmark '{key}'.samples[{s_idx}] must be finite and > 0, got {s_val!r}"
                )

        recomputed = summarize_samples(
            [float(x) for x in samples],
            context=f"{label}.benchmarks['{key}'].samples",
        )
        for stat in ("min", "mean", "p50", "p99"):
            reported = float(entry[stat])
            expected = float(recomputed[stat])
            if not math.isclose(reported, expected, rel_tol=1e-6, abs_tol=1e-4):
                raise BenchError(
                    f"Malformed {label}: benchmark '{key}'.{stat} ({reported}) "
                    f"does not match samples summary ({expected})"
                )

    if bench_suites != seen_suites:
        raise BenchError(
            f"Malformed {label}: 'suites' ({sorted(seen_suites)}) does not match "
            f"benchmark suites ({sorted(bench_suites)})"
        )

    return payload


def load_report(path: Path, *, label: str = "baseline") -> dict[str, Any]:
    if not path.is_file():
        raise BenchError(f"{label} path is not a regular file: '{path}'")
    try:
        with path.open("rb") as fh:
            raw = fh.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise BenchError(f"Unable to access or read {label} file '{path}': {exc}") from exc
    if not raw:
        raise BenchError(f"Malformed {label}: file '{path}' is empty")
    if len(raw) > MAX_JSON_BYTES:
        raise BenchError(
            f"Oversized {label} file '{path}': exceeds limit {MAX_JSON_BYTES} bytes"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchError(f"Unable to decode {label} file '{path}' as UTF-8: {exc}") from exc

    data = _strict_json_loads(text, context=f"{label} file '{path}'")
    return validate_report(data, label=label)


# ---------------------------------------------------------------------------
# Cargo release-test output parsers
# ---------------------------------------------------------------------------


def parse_io_ring_output(text: str) -> dict[str, float]:
    m = re.search(
        r"\[sex-io-ring\.bench\]\s+ops=\d+\s+batch=\d+\s+elapsed=[^\s]+ms\s+"
        r"throughput=(?P<throughput>[^\s]+)\s+Mops/s\s+latency=(?P<latency>[^\s]+)\s+ns/op",
        text,
    )
    if not m:
        raise BenchError("Missing [sex-io-ring.bench] marker in sex-io-ring test output")
    return {
        "io_ring.spsc_latency_ns": _parse_positive_float(
            m.group("latency"), context="io_ring.spsc_latency_ns"
        ),
        "io_ring.spsc_throughput_mops": _parse_positive_float(
            m.group("throughput"), context="io_ring.spsc_throughput_mops"
        ),
    }


def parse_speech_output(text: str) -> dict[str, float]:
    m = re.search(
        r"BENCH_RESULT\s+mel_10s_ms=(?P<mel10>[^\s]+)\s+\([^)]+\)\s+"
        r"mel_30s_ms=(?P<mel30>[^\s]+)\s+"
        r"decode_32x4_50k_ms=(?P<dec50k>[^\s]+)\s+\([^)]+\)\s+"
        r"decode_32x4_1k_ms=(?P<dec1k>[^\s]+)",
        text,
    )
    if not m:
        raise BenchError("Missing BENCH_RESULT line in sex-speech test output")
    return {
        "speech.mel_10s_ms": _parse_positive_float(m.group("mel10"), context="speech.mel_10s_ms"),
        "speech.mel_30s_ms": _parse_positive_float(m.group("mel30"), context="speech.mel_30s_ms"),
        "speech.decode_32x4_50k_ms": _parse_positive_float(
            m.group("dec50k"), context="speech.decode_32x4_50k_ms"
        ),
        "speech.decode_32x4_1k_ms": _parse_positive_float(
            m.group("dec1k"), context="speech.decode_32x4_1k_ms"
        ),
    }


def parse_image_hotpaths_output(text: str) -> dict[str, float]:
    m = re.search(
        r"\[image_perf\]\s+fit_within\s+\S+\s+opaque=(?P<opaque>[^\s]+)ms\s+"
        r"alpha=(?P<alpha>[^\s]+)ms\s+\|\s+\S+\s+opaque=\S+ms\s+\|\s+"
        r"gif noise 200x=\S+ms\s+\((?P<gif>[^\s]+)us/decode\)",
        text,
    )
    if not m:
        raise BenchError("Missing [image_perf] line in sex-image image_perf output")
    return {
        "image.fit_2k_opaque_ms": _parse_positive_float(
            m.group("opaque"), context="image.fit_2k_opaque_ms"
        ),
        "image.fit_2k_alpha_ms": _parse_positive_float(
            m.group("alpha"), context="image.fit_2k_alpha_ms"
        ),
        "image.gif_noise_decode_us": _parse_positive_float(
            m.group("gif"), context="image.gif_noise_decode_us"
        ),
    }


def _record_unique_metric(out: dict[str, float], key: str, value: float, *, source: str) -> None:
    if key in out:
        raise BenchError(f"Duplicate metric marker '{key}' in {source}")
    out[key] = value


def parse_image_view_output(text: str) -> dict[str, float]:
    label_to_key = {
        "view_into 4K->1080p pct=75 (zoom<1 pan)": "image.view_4k_pct75_us",
        "view_into 4K->1080p pct=100 (1:1 pan)": "image.view_4k_pct100_us",
        "view_into 4K->1080p pct=150 (zoom>1 pan)": "image.view_4k_pct150_us",
        "rotate_into 2048x1536 90deg": "image.rotate_2k_90deg_us",
        "rotate_into 2048x1536 270deg": "image.rotate_2k_270deg_us",
    }
    out: dict[str, float] = {}
    current_key: str | None = None
    for line in text.splitlines():
        hdr = re.match(r"^\s*\[BENCH\]\s+(.+?):\s*$", line)
        if hdr:
            current_key = label_to_key.get(hdr.group(1).strip())
            continue
        if current_key is not None:
            m = re.search(r"AFTER\s+min=[^\s]+us\s+p50=([^\s]+)us\s+p99=[^\s]+us", line)
            if m:
                _record_unique_metric(
                    out,
                    current_key,
                    _parse_positive_float(m.group(1), context=current_key),
                    source="sex-image view_perf output",
                )
                current_key = None
    missing = sorted(set(label_to_key.values()) - out.keys())
    if missing:
        raise BenchError(f"Missing metrics in sex-image view_perf output: {missing}")
    return out


def parse_font_shaper_atlas_output(text: str) -> dict[str, float]:
    patterns = {
        "font.shaper_fast_shape_us": r"\[BENCH\]\s+shaper_fast_shape:\s+([^\s]+)\s+us/para",
        "font.shaper_fast_wrap_us": r"\[BENCH\]\s+shaper_fast_wrap:\s+([^\s]+)\s+us/para",
        "font.glyph_atlas_hit_ns": r"\[BENCH\]\s+glyph_atlas_hit:\s+([^\s]+)\s+ns/lookup",
        "font.glyph_atlas_insert_ns": r"\[BENCH\]\s+glyph_atlas_get_or_insert:\s+([^\s]+)\s+ns/op",
    }
    out: dict[str, float] = {}
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if not m:
            raise BenchError(f"Missing '{key}' in sex-font shaper/atlas output")
        out[key] = _parse_positive_float(m.group(1), context=key)
    return out


def parse_font_raster_paired_output(text: str) -> dict[str, float]:
    patterns = {
        "font.raster_64_quads_us": (
            r"\[PAIRED\]\s+raster_64_quads_32x32:\s+BEFORE\s+[^\s]+\s+us\s+->\s+AFTER\s+([^\s]+)\s+us"
        ),
        "font.stem_darken_32x32_ns": (
            r"\[PAIRED\]\s+stem_darken_32x32:\s+BEFORE\s+[^\s]+\s+ns\s+->\s+AFTER\s+([^\s]+)\s+ns"
        ),
    }
    out: dict[str, float] = {}
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if not m:
            raise BenchError(f"Missing '{key}' in sex-font paired raster output")
        out[key] = _parse_positive_float(m.group(1), context=key)
    return out


def parse_js_code_cache_output(text: str) -> dict[str, float]:
    label_to_key = {
        "1_hot_lookups_512x5000": "js.code_cache_hot_lookups_us",
        "2_lru_insert_evict_2000_cap512": "js.code_cache_lru_evict_us",
        "3_seen_insert_evict_6096_plus_dups": "js.code_cache_seen_churn_us",
        "4_hex_key_partition_5000": "js.code_cache_hex_partition_us",
        "5_combined_session_mix": "js.code_cache_combined_us",
    }
    out: dict[str, float] = {}
    for m in re.finditer(
        r"\[bench\]\s+(?P<name>\S+)\s+min=\s*[^\s]+us\s+p50=\s*(?P<p50>[^\s]+)us\s+p99=\s*[^\s]+us",
        text,
    ):
        key = label_to_key.get(m.group("name"))
        if key:
            _record_unique_metric(
                out,
                key,
                _parse_positive_float(m.group("p50"), context=key),
                source="sex-js code_cache_perf output",
            )
    missing = sorted(set(label_to_key.values()) - out.keys())
    if missing:
        raise BenchError(f"Missing metrics in sex-js code_cache_perf output: {missing}")
    return out


def parse_js_shape_ic_output(text: str) -> dict[str, float]:
    m = re.search(r"shape_ic bench \([^)]+\):\s+mono_ic=([^\s]+)\s+ns/op", text)
    if not m:
        raise BenchError("Missing shape_ic bench line in sex-js output")
    return {
        "js.shape_ic_mono_ns": _parse_positive_float(m.group(1), context="js.shape_ic_mono_ns")
    }


def parse_textedit_velocity_output(text: str) -> dict[str, float]:
    label_to_key = {
        "find::next 4MiB mid (exact)": "textedit.find_next_4mib_mid_us",
        "find::all 4MiB (exact, ~22k hits)": "textedit.find_all_4mib_us",
        "highlight::line 10k Rust lines": "textedit.highlight_10k_lines_us",
        "Highlighter::visible 40L @5000/10k": "textedit.highlight_visible_40l_us",
        "RichEditor 200 cursor-nav keys (16KiB)": "textedit.rich_editor_200_nav_us",
        "wrap::rows 1000 lines (180B @ 80c)": "textedit.wrap_1000_lines_us",
    }
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(
            r"^\s*BENCH\s+(?P<label>.+?)\s+min=\s*[^\s]+\s+us\s+p50=\s*(?P<p50>[^\s]+)\s+us\s+p99=\s*[^\s]+\s+us\s*$",
            line,
        )
        if m:
            key = label_to_key.get(m.group("label").strip())
            if key:
                _record_unique_metric(
                    out,
                    key,
                    _parse_positive_float(m.group("p50"), context=key),
                    source="sex-textedit velocity output",
                )
    missing = sorted(set(label_to_key.values()) - out.keys())
    if missing:
        raise BenchError(f"Missing metrics in sex-textedit velocity output: {missing}")
    return out


def parse_bobbin_regalloc_output(text: str) -> dict[str, float]:
    m = re.search(
        r"MV15-RDNA35 debug bench \([^)]+\):\s+BEFORE=[^\s]+\s+us,\s+AFTER=([^\s]+)\s+us,",
        text,
    )
    if not m:
        raise BenchError("Missing MV15-RDNA35 debug bench line in sex-bobbin output")
    return {
        "bobbin.rdna35_regalloc_4096_us": _parse_positive_float(
            m.group(1), context="bobbin.rdna35_regalloc_4096_us"
        )
    }


PARSERS: dict[str, Callable[[str], dict[str, float]]] = {
    "io_ring": parse_io_ring_output,
    "speech": parse_speech_output,
    "image_hotpaths": parse_image_hotpaths_output,
    "image_view": parse_image_view_output,
    "font_shaper_atlas": parse_font_shaper_atlas_output,
    "font_raster_paired": parse_font_raster_paired_output,
    "js_code_cache": parse_js_code_cache_output,
    "js_shape_ic": parse_js_shape_ic_output,
    "textedit_velocity": parse_textedit_velocity_output,
    "bobbin_regalloc": parse_bobbin_regalloc_output,
}


# ---------------------------------------------------------------------------
# Suite & benchmark registry (100% grounded in origin/master targets)
# ---------------------------------------------------------------------------


CARGO_SUITE_HOOKS: dict[str, tuple[CargoHookSpec, ...]] = {
    "io-ring": (
        CargoHookSpec(
            id="io_ring_spsc",
            package="sex-io-ring",
            target_kind="lib",
            target_name=None,
            test_filter="tests::multithreaded_spsc_stress_and_throughput_benchmark",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="io_ring",
            metrics=(
                MetricDef(
                    key="io_ring.spsc_latency_ns",
                    crate="sex-io-ring",
                    unit="ns",
                    direction="lower_is_better",
                    description="1M-op SPSC AtomicRing latency (ns/op)",
                ),
                MetricDef(
                    key="io_ring.spsc_throughput_mops",
                    crate="sex-io-ring",
                    unit="Mops/s",
                    direction="higher_is_better",
                    description="1M-op SPSC AtomicRing throughput (Mops/s)",
                ),
            ),
        ),
    ),
    "speech": (
        CargoHookSpec(
            id="speech_release",
            package="sex-speech",
            target_kind="test",
            target_name="speech_perf",
            test_filter="speech_release_benchmarks",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="speech",
            metrics=(
                MetricDef(
                    key="speech.mel_10s_ms",
                    crate="sex-speech",
                    unit="ms",
                    direction="lower_is_better",
                    description="10s Whisper 400-pt FFT + sparse Mel spectrogram",
                ),
                MetricDef(
                    key="speech.mel_30s_ms",
                    crate="sex-speech",
                    unit="ms",
                    direction="lower_is_better",
                    description="30s Whisper 400-pt FFT + sparse Mel spectrogram",
                ),
                MetricDef(
                    key="speech.decode_32x4_50k_ms",
                    crate="sex-speech",
                    unit="ms",
                    direction="lower_is_better",
                    description="Whisper lazy top-K beam decoder (50,257 vocab, beam=4)",
                ),
                MetricDef(
                    key="speech.decode_32x4_1k_ms",
                    crate="sex-speech",
                    unit="ms",
                    direction="lower_is_better",
                    description="Whisper lazy top-K beam decoder (1,024 sparse vocab, beam=4)",
                ),
            ),
        ),
    ),
    "image": (
        CargoHookSpec(
            id="image_hotpaths",
            package="sex-image",
            target_kind="test",
            target_name="image_perf",
            test_filter="bench_image_hotpaths",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="image_hotpaths",
            metrics=(
                MetricDef(
                    key="image.fit_2k_opaque_ms",
                    crate="sex-image",
                    unit="ms",
                    direction="lower_is_better",
                    description="fit_within 2048x1536 -> 512x384 opaque RGBA",
                ),
                MetricDef(
                    key="image.fit_2k_alpha_ms",
                    crate="sex-image",
                    unit="ms",
                    direction="lower_is_better",
                    description="fit_within 2048x1536 -> 512x384 varied alpha",
                ),
                MetricDef(
                    key="image.gif_noise_decode_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="256-color noise GIF LZW decode",
                ),
            ),
        ),
        CargoHookSpec(
            id="image_view_rotate",
            package="sex-image",
            target_kind="test",
            target_name="view_perf",
            test_filter="bench_view_and_rotate",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="image_view",
            metrics=(
                MetricDef(
                    key="image.view_4k_pct75_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="view_into 4K->1080p zoom 75% pan",
                ),
                MetricDef(
                    key="image.view_4k_pct100_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="view_into 4K->1080p 1:1 pan",
                ),
                MetricDef(
                    key="image.view_4k_pct150_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="view_into 4K->1080p zoom 150% pan",
                ),
                MetricDef(
                    key="image.rotate_2k_90deg_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="cache-tiled rotate_into 2048x1536 90deg",
                ),
                MetricDef(
                    key="image.rotate_2k_270deg_us",
                    crate="sex-image",
                    unit="us",
                    direction="lower_is_better",
                    description="cache-tiled rotate_into 2048x1536 270deg",
                ),
            ),
        ),
    ),
    "font": (
        CargoHookSpec(
            id="font_shaper_atlas",
            package="sex-font",
            target_kind="test",
            target_name="font_perf",
            test_filter="bench_shaper_fast_and_glyph_atlas",
            features=(),
            all_features=True,
            ignored=False,
            parser_id="font_shaper_atlas",
            metrics=(
                MetricDef(
                    key="font.shaper_fast_shape_us",
                    crate="sex-font",
                    unit="us",
                    direction="lower_is_better",
                    description="ShaperFast::shape paragraph",
                ),
                MetricDef(
                    key="font.shaper_fast_wrap_us",
                    crate="sex-font",
                    unit="us",
                    direction="lower_is_better",
                    description="ShaperFast::wrap paragraph",
                ),
                MetricDef(
                    key="font.glyph_atlas_hit_ns",
                    crate="sex-font",
                    unit="ns",
                    direction="lower_is_better",
                    description="GlyphAtlas::get lookup hit",
                ),
                MetricDef(
                    key="font.glyph_atlas_insert_ns",
                    crate="sex-font",
                    unit="ns",
                    direction="lower_is_better",
                    description="GlyphAtlas::get_or_insert_with miss+pack",
                ),
            ),
        ),
        CargoHookSpec(
            id="font_raster_paired",
            package="sex-font",
            target_kind="test",
            target_name="font_perf",
            test_filter="bench_paired_raster_and_stem_darken_before_vs_after",
            features=(),
            all_features=True,
            ignored=False,
            parser_id="font_raster_paired",
            metrics=(
                MetricDef(
                    key="font.raster_64_quads_us",
                    crate="sex-font",
                    unit="us",
                    direction="lower_is_better",
                    description="DDA Raster 64 quadratic contours @ 32x32",
                ),
                MetricDef(
                    key="font.stem_darken_32x32_ns",
                    crate="sex-font",
                    unit="ns",
                    direction="lower_is_better",
                    description="Div-free stem_darken_coverage @ 32x32",
                ),
            ),
        ),
    ),
    "js": (
        CargoHookSpec(
            id="js_code_cache",
            package="sex-js",
            target_kind="test",
            target_name="code_cache_perf",
            test_filter="bench_code_cache_hot_paths",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="js_code_cache",
            metrics=(
                MetricDef(
                    key="js.code_cache_hot_lookups_us",
                    crate="sex-js",
                    unit="us",
                    direction="lower_is_better",
                    description="CodeCache 5000 hot lookups across 512 scripts",
                ),
                MetricDef(
                    key="js.code_cache_lru_evict_us",
                    crate="sex-js",
                    unit="us",
                    direction="lower_is_better",
                    description="CodeCache 2000 LRU inserts into 512-entry cap",
                ),
                MetricDef(
                    key="js.code_cache_seen_churn_us",
                    crate="sex-js",
                    unit="us",
                    direction="lower_is_better",
                    description="CodeCache seen table 6096 inserts + dups",
                ),
                MetricDef(
                    key="js.code_cache_hex_partition_us",
                    crate="sex-js",
                    unit="us",
                    direction="lower_is_better",
                    description="CodeCache 5000 key_name/key_from_name + partition",
                ),
                MetricDef(
                    key="js.code_cache_combined_us",
                    crate="sex-js",
                    unit="us",
                    direction="lower_is_better",
                    description="CodeCache combined session mix",
                ),
            ),
        ),
        CargoHookSpec(
            id="js_shape_ic",
            package="sex-js",
            target_kind="lib",
            target_name=None,
            test_filter="shape_ic::tests::benchmark_ic_hit_latency",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="js_shape_ic",
            metrics=(
                MetricDef(
                    key="js.shape_ic_mono_ns",
                    crate="sex-js",
                    unit="ns",
                    direction="lower_is_better",
                    description="PropertyIc monomorphic shape cache lookup",
                ),
            ),
        ),
    ),
    "textedit": (
        CargoHookSpec(
            id="textedit_velocity",
            package="sex-textedit",
            target_kind="lib",
            target_name=None,
            test_filter="tests::bench_mw13_textedit_velocity",
            features=(),
            all_features=False,
            ignored=True,
            parser_id="textedit_velocity",
            metrics=(
                MetricDef(
                    key="textedit.find_next_4mib_mid_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="SWAR find::next 4 MiB mid (exact)",
                ),
                MetricDef(
                    key="textedit.find_all_4mib_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="SWAR find::all 4 MiB (~22k hits)",
                ),
                MetricDef(
                    key="textedit.highlight_10k_lines_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="highlight::line 10,000 Rust lines",
                ),
                MetricDef(
                    key="textedit.highlight_visible_40l_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="Highlighter::visible 40 lines @ 5000/10k",
                ),
                MetricDef(
                    key="textedit.rich_editor_200_nav_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="RichEditor 200 cursor-nav keys (16 KiB)",
                ),
                MetricDef(
                    key="textedit.wrap_1000_lines_us",
                    crate="sex-textedit",
                    unit="us",
                    direction="lower_is_better",
                    description="wrap::rows 1000 lines (180B @ 80c)",
                ),
            ),
        ),
    ),
    "bobbin": (
        CargoHookSpec(
            id="bobbin_rdna35_regalloc",
            package="sex-bobbin",
            target_kind="test",
            target_name="rdna35_regalloc_perf",
            test_filter="debug_bench_4096_insts_256_active_regs",
            features=(),
            all_features=False,
            ignored=False,
            parser_id="bobbin_regalloc",
            metrics=(
                MetricDef(
                    key="bobbin.rdna35_regalloc_4096_us",
                    crate="sex-bobbin",
                    unit="us",
                    direction="lower_is_better",
                    description="RDNA 3.5 CSR+BinaryHeap+bitset linear scan (4096 insts)",
                ),
            ),
        ),
    ),
}

MICRO_SUITES: dict[str, MicroBenchSpec] = {
    "archive": MicroBenchSpec(
        suite="archive",
        crate="sex-archive",
        cargo_dep='sex-archive = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="archive.tar_build_extract_us",
                crate="sex-archive",
                unit="us",
                direction="lower_is_better",
                description="Build + extract 64 KiB Tar archive in memory",
            ),
            MetricDef(
                key="archive.tar_zst_roundtrip_us",
                crate="sex-archive",
                unit="us",
                direction="lower_is_better",
                description="Build + extract 64 KiB TarZst archive in memory",
            ),
            MetricDef(
                key="archive.xz_crc64_extract_us",
                crate="sex-archive",
                unit="us",
                direction="lower_is_better",
                description="Verify + decode .xz CRC64 stream (10x batch, us/batch)",
            ),
        ),
    ),
    "splice": MicroBenchSpec(
        suite="splice",
        crate="sex-splice",
        cargo_dep='sex-splice = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="splice.timeline_edit_chain_us",
                crate="sex-splice",
                unit="us",
                direction="lower_is_better",
                description="100 clips + 20 splits + ripple delete",
            ),
            MetricDef(
                key="splice.render_plan_200_clips_us",
                crate="sex-splice",
                unit="us",
                direction="lower_is_better",
                description="render::plan across 200 clips (10x batch, us/batch)",
            ),
        ),
    ),
    "voice": MicroBenchSpec(
        suite="voice",
        crate="sex-voice",
        cargo_dep='sex-voice = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="voice.phoneme_g2p_us",
                crate="sex-voice",
                unit="us",
                direction="lower_is_better",
                description="text_to_phonemes across 10 sentences",
            ),
            MetricDef(
                key="voice.tts_synthesize_24khz_us",
                crate="sex-voice",
                unit="us",
                direction="lower_is_better",
                description="TtsEngine 24 kHz formant PCM synthesis",
            ),
        ),
    ),
    "x9-offload": MicroBenchSpec(
        suite="x9-offload",
        crate="sex-x9-offload",
        cargo_dep='sex-x9-offload = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="x9_offload.scheduler_route_1000_us",
                crate="sex-x9-offload",
                unit="us",
                direction="lower_is_better",
                description="X9OffloadScheduler route 1000 workloads across 16 peers",
            ),
            MetricDef(
                key="x9_offload.rrns_encode_reconstruct_us",
                crate="sex-x9-offload",
                unit="us",
                direction="lower_is_better",
                description="RRNS FP64 plan + 100x encode/reconstruct",
            ),
        ),
    ),
    "http": MicroBenchSpec(
        suite="http",
        crate="sex-http",
        cargo_dep='sex-http = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="http.hpack_roundtrip_us",
                crate="sex-http",
                unit="us",
                direction="lower_is_better",
                description="HPACK encode + decode (100 header blocks)",
            ),
            MetricDef(
                key="http.h2_client_exchange_us",
                crate="sex-http",
                unit="us",
                direction="lower_is_better",
                description="HTTP/2 Client settings + 20 request/response frames",
            ),
        ),
    ),
    "rtc": MicroBenchSpec(
        suite="rtc",
        crate="sex-rtc",
        cargo_dep='sex-rtc = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="rtc.vp8_encode_320x240_us",
                crate="sex-rtc",
                unit="us",
                direction="lower_is_better",
                description="VP8 key + inter frame encode (320x240)",
            ),
            MetricDef(
                key="rtc.g711_ulaw_16k_us",
                crate="sex-rtc",
                unit="us",
                direction="lower_is_better",
                description="G.711 mu-law encode+decode (16,000 samples)",
            ),
        ),
    ),
    "torrent": MicroBenchSpec(
        suite="torrent",
        crate="sex-torrent",
        cargo_dep='sex-torrent = { path = __PATH__ }',
        metrics=(
            MetricDef(
                key="torrent.bencode_decode_us",
                crate="sex-torrent",
                unit="us",
                direction="lower_is_better",
                description="BEP 3 bencode decode + canonical check (100x nested dict)",
            ),
        ),
    ),
}

ALL_CONCRETE_SUITES: tuple[str, ...] = tuple(CARGO_SUITE_HOOKS.keys()) + tuple(MICRO_SUITES.keys())

META_SUITES: dict[str, tuple[str, ...]] = {
    "fast": ("io-ring", "image", "font", "speech"),
    "micro": tuple(MICRO_SUITES.keys()),
    "all": ALL_CONCRETE_SUITES,
}


def resolve_suites(specs: Sequence[str] | None) -> list[str]:
    if not specs:
        raw_items = [DEFAULT_SUITE]
    else:
        raw_items = []
        for item in specs:
            raw_items.extend(part.strip() for part in item.split(",") if part.strip())
    if not raw_items:
        raise BenchError("--suite must not be empty")

    resolved: list[str] = []
    seen: set[str] = set()
    for name in raw_items:
        if name in META_SUITES:
            expanded = META_SUITES[name]
        elif name in CARGO_SUITE_HOOKS or name in MICRO_SUITES:
            expanded = (name,)
        else:
            valid = ", ".join(list(META_SUITES.keys()) + list(ALL_CONCRETE_SUITES))
            raise BenchError(f"Unknown suite {name!r}; available: {valid}")
        for concrete in expanded:
            if concrete not in seen:
                seen.add(concrete)
                resolved.append(concrete)
    return resolved


def suite_metrics(suite_name: str) -> tuple[MetricDef, ...]:
    if suite_name in CARGO_SUITE_HOOKS:
        out: list[MetricDef] = []
        for hook in CARGO_SUITE_HOOKS[suite_name]:
            out.extend(hook.metrics)
        return tuple(out)
    if suite_name in MICRO_SUITES:
        return MICRO_SUITES[suite_name].metrics
    raise BenchError(f"Unknown concrete suite: {suite_name!r}")


# ---------------------------------------------------------------------------
# Ephemeral Rust micro-bench harness source generator
# ---------------------------------------------------------------------------


MICRO_PRELUDE_RS = r"""
use core::hint::black_box;
use std::time::Instant;

#[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
extern "C" {
    #[cfg(target_os = "macos")]
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

fn pin_high_qos() {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x21, 0);
    }
    let start = Instant::now();
    let mut acc: u64 = 0x9e37_79b9_7f4a_7c15;
    while start.elapsed().as_millis() < 40 {
        for _ in 0..4096 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        }
        black_box(acc);
    }
}

fn run_metric<F: FnMut() -> u64>(
    key: &str,
    warmup: usize,
    iters: usize,
    mut f: F,
    out: &mut Vec<(String, Vec<f64>)>,
) {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let checksum = f();
        let us = (t0.elapsed().as_nanos() as f64) / 1000.0;
        black_box(checksum);
        samples.push(us.max(0.001));
    }
    out.push((key.to_string(), samples));
}
"""


MICRO_MODULES_RS: dict[str, str] = {
    "archive": r"""
fn bench_archive(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_archive::{no_progress, Archive, ArchiveBuilder, Flow, OutputFormat};

    let mut payload = Vec::with_capacity(64 * 1024);
    for i in 0..(64 * 1024) {
        payload.push(b"SexOS deterministic archive payload 0123456789\n"[i % 47]);
    }
    const XZ_CRC64: &[u8] = &[
        0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00, 0x00, 0x04, 0xe6, 0xd6, 0xb4, 0x46, 0x02, 0x00, 0x21, 0x01,
        0x16, 0x00, 0x00, 0x00, 0x74, 0x2f, 0xe5, 0xa3, 0xe0, 0x00, 0xb3, 0x00, 0x33, 0x5d, 0x00, 0x2a,
        0x1a, 0x08, 0xa2, 0x03, 0x25, 0x66, 0xf1, 0x4b, 0x78, 0xc5, 0xa2, 0x05, 0xff, 0x2e, 0xe6, 0xd9,
        0xd2, 0x20, 0x1a, 0xad, 0x34, 0xf8, 0xe2, 0x1d, 0xe8, 0x41, 0x36, 0xfa, 0xdc, 0x06, 0x69, 0xbb,
        0x3c, 0xe4, 0x10, 0x34, 0x27, 0x09, 0xeb, 0xb3, 0x66, 0xe3, 0xed, 0x37, 0x6a, 0x28, 0x55, 0x61,
        0x80, 0x00, 0x00, 0x00, 0x7e, 0x7b, 0xf9, 0x52, 0xfa, 0xde, 0x52, 0x69, 0x00, 0x01, 0x4f, 0xb4,
        0x01, 0x00, 0x00, 0x00, 0xd5, 0xa5, 0xa0, 0x60, 0xb1, 0xc4, 0x67, 0xfb, 0x02, 0x00, 0x00, 0x00,
        0x00, 0x04, 0x59, 0x5a,
    ];

    run_metric("archive.tar_build_extract_us", warmup, iters, || {
        let mut buf = Vec::with_capacity(72 * 1024);
        let mut b = ArchiveBuilder::new(OutputFormat::Tar);
        b.add_file("data.bin", payload.len() as u64, 1_700_000_000, &payload[..]).unwrap();
        b.write(&mut buf, &mut |_| Flow::Continue).unwrap();
        let a = Archive::open(buf).unwrap();
        let mut extracted = Vec::with_capacity(payload.len());
        a.extract(0, &mut extracted, &mut no_progress).unwrap();
        assert_eq!(extracted.len(), payload.len());
        extracted.len() as u64
    }, out);

    run_metric("archive.tar_zst_roundtrip_us", warmup, iters, || {
        let mut buf = Vec::with_capacity(16 * 1024);
        let mut b = ArchiveBuilder::new(OutputFormat::TarZst);
        b.add_file("data.bin", payload.len() as u64, 1_700_000_000, &payload[..]).unwrap();
        b.write(&mut buf, &mut |_| Flow::Continue).unwrap();
        let a = Archive::open(buf).unwrap();
        let mut extracted = Vec::with_capacity(payload.len());
        a.extract(0, &mut extracted, &mut no_progress).unwrap();
        assert_eq!(extracted.len(), payload.len());
        extracted.len() as u64
    }, out);

    run_metric("archive.xz_crc64_extract_us", warmup, iters, || {
        let mut total = 0u64;
        for _ in 0..10 {
            let a = Archive::open(black_box(XZ_CRC64)).unwrap();
            let mut extracted = Vec::with_capacity(256);
            a.extract(0, &mut extracted, &mut no_progress).unwrap();
            total += extracted.len() as u64;
        }
        total
    }, out);
}
""",
    "splice": r"""
fn bench_splice(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_splice::{render, MediaKind, Op, Range, Timeline, TrackKind, SECOND};

    run_metric("splice.timeline_edit_chain_us", warmup, iters, || {
        let mut tl = Timeline::new(30, 1);
        let m = tl.add_media(MediaKind::Video, "/clips/interview.mp4", 600 * SECOND);
        let v = tl.add_track(TrackKind::Video, "V1");
        let a = tl.add_track(TrackKind::Audio, "A1");
        let mut clip_ids = Vec::with_capacity(100);
        for i in 0..100i64 {
            tl.apply(&Op::AddClip {
                track: v,
                media: m,
                at: i * 2 * SECOND,
                source: Range::new(i * 2 * SECOND, (i * 2 + 1) * SECOND),
            }).unwrap();
            let cid = tl.tracks[0].clips.last().unwrap().id;
            clip_ids.push(cid);
            tl.apply(&Op::AddClip {
                track: a,
                media: m,
                at: i * 2 * SECOND,
                source: Range::new(i * 2 * SECOND, (i * 2 + 1) * SECOND),
            }).unwrap();
        }
        for &cid in clip_ids.iter().take(20) {
            let at = tl.clip(cid).unwrap().1.at + SECOND / 2;
            tl.apply(&Op::Split { clip: cid, at }).unwrap();
        }
        tl.apply(&Op::RippleDelete { range: Range::new(10 * SECOND, 30 * SECOND) }).unwrap();
        tl.duration() as u64
    }, out);

    let mut base_tl = Timeline::new(30, 1);
    let m = base_tl.add_media(MediaKind::Video, "/clips/master.mp4", 1200 * SECOND);
    let v = base_tl.add_track(TrackKind::Video, "V1");
    let a = base_tl.add_track(TrackKind::Audio, "A1");
    for i in 0..100i64 {
        base_tl.apply(&Op::AddClip {
            track: v,
            media: m,
            at: i * 2 * SECOND,
            source: Range::new(i * 2 * SECOND, (i * 2 + 1) * SECOND),
        }).unwrap();
        base_tl.apply(&Op::AddClip {
            track: a,
            media: m,
            at: i * 2 * SECOND,
            source: Range::new(i * 2 * SECOND, (i * 2 + 1) * SECOND),
        }).unwrap();
    }

    run_metric("splice.render_plan_200_clips_us", warmup, iters, || {
        let mut pieces = 0u64;
        for _ in 0..10 {
            let p = render::plan(black_box(&base_tl));
            pieces += p.iter().map(|t| t.pieces.len() as u64).sum::<u64>();
        }
        pieces
    }, out);
}
""",
    "voice": r"""
fn bench_voice(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_voice::phoneme_g2p::text_to_phonemes;
    use sex_voice::tts_synthesizer::{TtsEngine, VoiceProfile};

    let sentences = [
        "SexOS speaks clearly in real time with deterministic formant synthesis.",
        "Kernel capabilities isolate every confined assistant without POSIX overhead.",
        "How fast can on-device synthesis convert technical prose into audio?",
        "Zero external dependencies keep the pipeline reproducible across hosts.",
        "Forty-two high-precision benchmarks guard every core regression!",
    ];

    run_metric("voice.phoneme_g2p_us", warmup, iters, || {
        let mut total = 0u64;
        for _ in 0..2 {
            for s in &sentences {
                total += text_to_phonemes(black_box(s)).len() as u64;
            }
        }
        total
    }, out);

    let eng = TtsEngine::new(VoiceProfile::warm_baritone());
    run_metric("voice.tts_synthesize_24khz_us", warmup, iters, || {
        let pcm = eng.synthesize_text(black_box(sentences[0]));
        pcm.len() as u64
    }, out);
}
""",
    "x9-offload": r"""
fn bench_x9_offload(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_x9_offload::{
        ComputeWorkload, LanPeerNode, LocalNodeProfile, OffloadPolicy, X9OffloadScheduler,
        CAP_RIGHT_ALL_COMPUTE,
    };
    use sex_x9_offload::rrns_offload::{encode_i128_all, reconstruct_with_recovery, RrnsOffloadPlan};

    let mut sched = X9OffloadScheduler::new(LocalNodeProfile::thin_client(), OffloadPolicy::PreferFastest);
    for id in 1..=16u64 {
        sched.graft_peer(LanPeerNode {
            node_id: id,
            rtt_us: 120 + (id as u32) * 35,
            free_vram_mb: if id % 2 == 0 { 8192 } else { 24576 },
            gpu_score: 1200 + (id as u32) * 150,
            cpu_cores_free: 16,
            queue_depth: (id as u32) % 4,
            authenticated: true,
            on_battery: id % 5 == 0,
            cap_rights_mask: CAP_RIGHT_ALL_COMPUTE,
        });
    }
    let workloads = [
        ComputeWorkload::ZebraLlmInference { vram_mb: 6144, tokens: 256 },
        ComputeWorkload::PolyamourPathTrace { vram_mb: 4096, samples: 64 },
        ComputeWorkload::SplicyVideoEncode { width: 3840, height: 2160 },
        ComputeWorkload::CargoBuildJob { crates_count: 16 },
    ];

    run_metric("x9_offload.scheduler_route_1000_us", warmup, iters, || {
        let mut acc = 0u64;
        for i in 0..1000usize {
            let tgt = sched.route(black_box(workloads[i % workloads.len()]));
            acc += match tgt {
                sex_x9_offload::ExecutionTarget::Local => 1,
                sex_x9_offload::ExecutionTarget::RemotePeer(id) => id,
            };
        }
        acc
    }, out);

    run_metric("x9_offload.rrns_encode_reconstruct_us", warmup, iters, || {
        let plan = RrnsOffloadPlan::for_mantissa(53, 128, 2).unwrap();
        let n_mods = plan.len();
        let mut residues = vec![0i8; n_mods];
        let mut opt_buf: Vec<Option<i8>> = vec![None; n_mods];
        let mut acc = 0u64;
        for i in 0..100i128 {
            let vals = [123_456_789i128 + i * 97];
            encode_i128_all(&plan, black_box(&vals), &mut residues).unwrap();
            for (dst, &r) in opt_buf.iter_mut().zip(residues.iter()) {
                *dst = Some(r);
            }
            let rec = reconstruct_with_recovery(&plan, &opt_buf).unwrap();
            acc = acc.wrapping_add(rec.achieved_bits as u64);
        }
        acc
    }, out);
}
""",
    "http": r"""
fn bench_http(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_http::h2::{self, hpack};

    let headers: &[(&[u8], &[u8])] = &[
        (b":method", b"GET"),
        (b":scheme", b"https"),
        (b":authority", b"cdn.example.test"),
        (b":path", b"/assets/bundle-v18.wasm"),
        (b"accept-encoding", b"gzip, deflate"),
        (b"user-agent", b"SexOS/1.0"),
        (b"x-request-id", b"req-9876543210"),
    ];
    run_metric("http.hpack_roundtrip_us", warmup, iters, || {
        let mut dec = hpack::Decoder::new(4096, 65536);
        let mut block = Vec::with_capacity(256);
        let mut total = 0u64;
        for _ in 0..100 {
            block.clear();
            hpack::encode(black_box(&mut block), black_box(headers));
            let decoded = dec.decode(black_box(&block)).unwrap();
            total += decoded.len() as u64;
        }
        total
    }, out);

    fn make_frame(kind: u8, flags: u8, stream: u32, payload: &[u8]) -> Vec<u8> {
        let len = payload.len();
        let mut v = Vec::with_capacity(9 + len);
        v.push((len >> 16) as u8);
        v.push((len >> 8) as u8);
        v.push(len as u8);
        v.push(kind);
        v.push(flags);
        v.extend_from_slice(&stream.to_be_bytes());
        v.extend_from_slice(payload);
        v
    }
    let srv_settings = make_frame(h2::SETTINGS, 0, 0, &[]);
    let mut resp_hdrs = Vec::new();
    hpack::encode(&mut resp_hdrs, &[(b":status", b"200"), (b"content-type", b"application/octet-stream")]);

    run_metric("http.h2_client_exchange_us", warmup, iters, || {
        let mut c = h2::Client::new();
        c.receive(&srv_settings).unwrap();
        let _ = c.output();
        let mut total = 0u64;
        for _ in 0..20 {
            let sid = c.request(b"GET", b"https", b"example.org", b"/index", &[(b"accept", b"*/*")], None).unwrap();
            total += c.output().len() as u64;
            let mut wire = make_frame(h2::HEADERS, 4, sid, &resp_hdrs);
            wire.extend_from_slice(&make_frame(h2::DATA, 1, sid, b"payload-bytes-123456"));
            c.receive(&wire).unwrap();
            while let Some(ev) = c.event() {
                if let h2::Event::End { stream } = ev {
                    total += stream as u64;
                }
            }
        }
        total
    }, out);
}
""",
    "rtc": r"""
fn bench_rtc(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_rtc::g711::{ulaw_decode, ulaw_encode};
    use sex_rtc::vp8::Encoder;

    let (w, h) = (320usize, 240usize);
    let mut f0 = vec![0xff20_4060u32; w * h];
    let mut f1 = f0.clone();
    for y in 20..60 {
        for x in 30..90 {
            f0[y * w + x] = 0xffff_ffff;
            f1[y * w + x + 6] = 0xffff_ffff;
        }
    }

    run_metric("rtc.vp8_encode_320x240_us", warmup, iters, || {
        let mut enc = Encoder::new(w, h);
        enc.request_keyframe();
        let k = enc.encode_argb(black_box(&f0), w, h);
        let d = enc.encode_argb(black_box(&f1), w, h);
        (k.data.len() + d.data.len()) as u64
    }, out);

    let pcm: Vec<i16> = (0..16_000).map(|i| ((i * 73) % 30_000 - 15_000) as i16).collect();
    run_metric("rtc.g711_ulaw_16k_us", warmup, iters, || {
        let mut acc = 0i64;
        for &s in black_box(&pcm) {
            let u = ulaw_encode(s);
            acc += ulaw_decode(u) as i64;
        }
        acc.unsigned_abs()
    }, out);
}
""",
    "torrent": r"""
fn bench_torrent(warmup: usize, iters: usize, out: &mut Vec<(String, Vec<f64>)>) {
    use sex_torrent::bencode::decode;

    let mut payload = Vec::from(b"d8:announce27:https://tracker.example/ann4:infod6:lengthi1048576e4:name12:sexos-v1.iso12:piece lengthi262144e6:pieces20:012345678901234567895:filesl".as_slice());
    for i in 0..32u32 {
        payload.extend_from_slice(format!("d6:lengthi{}e4:pathl4:file8:{:04}.bimee", 1024 + i, i).as_bytes());
    }
    payload.extend_from_slice(b"eee");

    run_metric("torrent.bencode_decode_us", warmup, iters, || {
        let mut acc = 0u64;
        for _ in 0..100 {
            let v = decode(black_box(&payload)).unwrap();
            if v.canonical() {
                acc += 1;
            }
        }
        acc
    }, out);
}
""",
}


# ---------------------------------------------------------------------------
# Environment / tool execution helpers
# ---------------------------------------------------------------------------


def detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise BenchError(f"--repo does not exist or is not a directory: {p}")
        return p
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return Path(out).resolve()
    except (OSError, subprocess.CalledProcessError):
        pass
    return Path(__file__).resolve().parents[1]


def git_info(repo: Path) -> dict[str, Any]:
    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "path": str(repo),
        "git_commit": _git("rev-parse", "--short=12", "HEAD") or "unknown",
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "git_dirty": bool(_git("status", "--porcelain")),
    }


def tool_version(binary: str) -> str:
    try:
        return subprocess.check_output(
            [binary, "--version"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BenchError(f"{binary} is not available on PATH: {exc}") from exc


def host_caveat() -> str:
    arch = platform.machine().lower() or "unknown"
    os_name = platform.system() or "unknown"
    return f"host-{arch} ({os_name}), not bare-metal SexOS"


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    label: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    except OSError as exc:
        raise BenchError(f"Failed invoking {label}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise BenchError(f"{label} failed (exit {proc.returncode}):\n{detail}")
    return proc


def _cargo_build_env(target_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    env["CARGO_INCREMENTAL"] = "0"
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    return env


def _build_cargo_hook_cmd(hook: CargoHookSpec, *, for_build_only: bool) -> list[str]:
    cmd = ["cargo", "test", "--locked", "--release", "-p", hook.package]
    if hook.all_features:
        cmd.append("--all-features")
    elif hook.features:
        cmd.extend(["--features", ",".join(hook.features)])
    if hook.target_kind == "lib":
        cmd.append("--lib")
    elif hook.target_kind == "test" and hook.target_name:
        cmd.extend(["--test", hook.target_name])
    if for_build_only:
        cmd.extend(["--no-run", "--message-format=json"])
    else:
        cmd.extend(["--", hook.test_filter, "--exact"])
        if hook.ignored:
            cmd.append("--ignored")
        cmd.append("--nocapture")
    return cmd


def _resolve_cargo_test_binary(
    hook: CargoHookSpec,
    *,
    repo: Path,
    target_dir: Path | None,
) -> Path:
    cmd = _build_cargo_hook_cmd(hook, for_build_only=True)
    proc = _run_subprocess(
        cmd,
        cwd=repo,
        label=f"cargo test --no-run ({hook.package})",
        env=_cargo_build_env(target_dir),
    )
    exe_path: Path | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = _strict_json_loads(line, context=f"cargo --message-format=json ({hook.package})")
        if not isinstance(msg, dict):
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        if not msg.get("profile", {}).get("test"):
            continue
        executable = msg.get("executable")
        if not isinstance(executable, str) or not executable:
            continue
        target = msg.get("target", {})
        kinds = target.get("kind", [])
        name = target.get("name")
        if hook.target_kind == "lib" and "lib" in kinds:
            exe_path = Path(executable)
        elif hook.target_kind == "test" and "test" in kinds and name == hook.target_name:
            exe_path = Path(executable)
    if exe_path is None or not exe_path.is_file():
        raise BenchError(f"Could not locate compiled release test binary for hook {hook.id}")
    return exe_path


def run_cargo_hook(
    suite_name: str,
    hook: CargoHookSpec,
    *,
    repo: Path,
    target_dir: Path | None,
    warmup: int,
    iters: int,
) -> dict[str, dict[str, Any]]:
    exe = _resolve_cargo_test_binary(hook, repo=repo, target_dir=target_dir)
    run_cmd = [str(exe), hook.test_filter, "--exact"]
    if hook.ignored:
        run_cmd.append("--ignored")
    run_cmd.append("--nocapture")

    parser = PARSERS[hook.parser_id]
    per_metric_samples: dict[str, list[float]] = {m.key: [] for m in hook.metrics}

    for step in range(warmup + iters):
        proc = _run_subprocess(
            run_cmd,
            cwd=repo,
            label=f"{hook.id} (run {step + 1}/{warmup + iters})",
        )
        combined = proc.stdout + "\n" + proc.stderr
        parsed = parser(combined)
        if step >= warmup:
            for m in hook.metrics:
                if m.key not in parsed:
                    raise BenchError(f"Parser '{hook.parser_id}' did not emit '{m.key}'")
                per_metric_samples[m.key].append(parsed[m.key])

    source = f"cargo_test:{hook.package}::{hook.test_filter}"
    out: dict[str, dict[str, Any]] = {}
    for m in hook.metrics:
        stats = summarize_samples(per_metric_samples[m.key], context=m.key)
        out[m.key] = {
            "suite": suite_name,
            "crate": m.crate,
            "unit": m.unit,
            "direction": m.direction,
            "warmup": warmup,
            **stats,
            "source": source,
        }
    return out


def _ephemeral_release_bin_path(effective_target: Path, bin_name: str) -> Path:
    build_target = os.environ.get("CARGO_BUILD_TARGET", "").strip()
    release_dir = (
        effective_target / build_target / "release"
        if build_target
        else effective_target / "release"
    )
    return release_dir / bin_name


def run_ephemeral_micro_suites(
    suite_names: Sequence[str],
    *,
    repo: Path,
    target_dir: Path | None,
    warmup: int,
    iters: int,
) -> dict[str, dict[str, Any]]:
    specs = [MICRO_SUITES[s] for s in suite_names]
    tmp_dir = Path(tempfile.mkdtemp(prefix="sexos-core-perf-"))
    prev_sigterm: Any = None
    can_install_sigterm = (
        hasattr(signal, "SIGTERM")
        and threading.current_thread() is threading.main_thread()
    )
    if can_install_sigterm:
        def _handle_sigterm(signum: int, frame: Any) -> None:  # noqa: ARG001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            signal.signal(
                signal.SIGTERM,
                prev_sigterm if prev_sigterm is not None else signal.SIG_DFL,
            )
            os.kill(os.getpid(), signal.SIGTERM)

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        crate_dir = tmp_dir / "harness"
        src_dir = crate_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)

        dep_lines = []
        for sp in specs:
            crate_path = repo / "crates" / sp.crate
            if not (crate_path / "Cargo.toml").is_file():
                raise BenchError(f"Missing crate manifest: {crate_path / 'Cargo.toml'}")
            dep_lines.append(sp.cargo_dep.replace("__PATH__", json.dumps(str(crate_path))))

        cargo_toml = (
            "[package]\n"
            'name = "sexos-core-perf-harness"\n'
            'version = "0.1.0"\n'
            'edition = "2021"\n\n'
            "[dependencies]\n"
            + "\n".join(dep_lines)
            + "\n\n[profile.release]\nopt-level = 3\ndebug = false\n"
        )
        (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")

        lockfile = repo / "Cargo.lock"
        if lockfile.is_file():
            shutil.copy2(lockfile, crate_dir / "Cargo.lock")

        modules_src = "\n".join(MICRO_MODULES_RS[s] for s in suite_names)
        calls_src = "\n".join(
            f"    bench_{s.replace('-', '_')}(warmup, iters, &mut results);"
            for s in suite_names
        )
        main_rs = (
            MICRO_PRELUDE_RS
            + "\n"
            + modules_src
            + "\nfn main() {\n"
            + "    let args: Vec<String> = std::env::args().collect();\n"
            + "    let warmup: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);\n"
            + "    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);\n"
            + "    pin_high_qos();\n"
            + "    let mut results: Vec<(String, Vec<f64>)> = Vec::new();\n"
            + calls_src
            + "\n"
            + '    println!("{{");\n'
            + '    for (idx, (k, samples)) in results.iter().enumerate() {\n'
            + '        let comma = if idx + 1 < results.len() { "," } else { "" };\n'
            + '        let vals: Vec<String> = samples.iter().map(|v| format!("{v:.4}")).collect();\n'
            + '        println!("  \\\"{k}\\\": [{}]{comma}", vals.join(", "));\n'
            + "    }\n"
            + '    println!("}}");\n'
            + "}\n"
        )
        (src_dir / "main.rs").write_text(main_rs, encoding="utf-8")

        effective_target = target_dir if target_dir is not None else (tmp_dir / "cargo_target")
        _run_subprocess(
            [
                "cargo",
                "build",
                "--release",
                "--offline",
                "--quiet",
                "--manifest-path",
                str(crate_dir / "Cargo.toml"),
                "--target-dir",
                str(effective_target),
            ],
            cwd=repo,
            label="cargo build (ephemeral core micro-bench harness)",
            env=_cargo_build_env(effective_target),
        )
        bin_name = "sexos-core-perf-harness.exe" if os.name == "nt" else "sexos-core-perf-harness"
        bin_path = _ephemeral_release_bin_path(effective_target, bin_name)
        if not bin_path.is_file():
            raise BenchError(f"Expected compiled micro-bench binary missing: {bin_path}")

        proc = _run_subprocess(
            [str(bin_path), str(warmup), str(iters)],
            cwd=repo,
            label="sexos-core-perf-harness",
        )
        parsed = _strict_json_loads(proc.stdout, context="micro-bench harness output")
        if not isinstance(parsed, dict):
            raise BenchError("Micro-bench harness JSON root must be an object")

        out: dict[str, dict[str, Any]] = {}
        for sp in specs:
            for m in sp.metrics:
                raw_list = parsed.get(m.key)
                if not isinstance(raw_list, list):
                    raise BenchError(f"Micro-bench output missing metric '{m.key}'")
                stats = summarize_samples(raw_list, context=m.key)
                out[m.key] = {
                    "suite": sp.suite,
                    "crate": m.crate,
                    "unit": m.unit,
                    "direction": m.direction,
                    "warmup": warmup,
                    **stats,
                    "source": f"ephemeral_release_micro:{sp.crate}",
                }
        return out
    finally:
        if can_install_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_suites(
    suites: Sequence[str],
    *,
    repo: Path,
    target_dir: Path | None,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    rustc_ver = tool_version("rustc")
    cargo_ver = tool_version("cargo")
    caveat = host_caveat()
    repo_meta = git_info(repo)

    benchmarks: dict[str, dict[str, Any]] = {}
    cargo_suites = [s for s in suites if s in CARGO_SUITE_HOOKS]
    micro_suites = [s for s in suites if s in MICRO_SUITES]

    for s in cargo_suites:
        for hook in CARGO_SUITE_HOOKS[s]:
            benchmarks.update(
                run_cargo_hook(
                    s,
                    hook,
                    repo=repo,
                    target_dir=target_dir,
                    warmup=warmup,
                    iters=iters,
                )
            )

    if micro_suites:
        benchmarks.update(
            run_ephemeral_micro_suites(
                micro_suites,
                repo=repo,
                target_dir=target_dir,
                warmup=warmup,
                iters=iters,
            )
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suites": list(suites),
        "repo": repo_meta,
        "environment": {
            "arch": platform.machine().lower() or "unknown",
            "os": platform.system() or "unknown",
            "rustc_version": rustc_ver,
            "cargo_version": cargo_ver,
            "host_caveat": caveat,
        },
        "benchmarks": benchmarks,
    }
    return validate_report(report, label="generated report")


# ---------------------------------------------------------------------------
# Comparison & regression gate
# ---------------------------------------------------------------------------


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
) -> dict[str, Any]:
    validate_report(baseline, label="baseline")
    validate_report(current, label="current")
    if isinstance(max_regression_pct, bool) or not isinstance(max_regression_pct, (int, float)):
        raise BenchError(f"--max-regression must be a number >= 0, got {max_regression_pct!r}")
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise BenchError(
            f"--max-regression must be finite and >= 0, got {max_regression_pct!r}"
        )

    b_map = baseline["benchmarks"]
    c_map = current["benchmarks"]
    b_keys = set(b_map.keys())
    c_keys = set(c_map.keys())

    missing_in_current = sorted(b_keys - c_keys)
    extra_in_current = sorted(c_keys - b_keys)
    if missing_in_current or extra_in_current:
        parts = []
        if missing_in_current:
            parts.append(f"missing in current: {missing_in_current}")
        if extra_in_current:
            parts.append(f"missing in baseline: {extra_in_current}")
        raise BenchError(f"Benchmark key mismatch on --compare ({'; '.join(parts)})")

    rows: list[dict[str, Any]] = []
    regressed: list[str] = []
    speedups: list[float] = []

    for key in sorted(b_keys):
        b = b_map[key]
        c = c_map[key]
        if b["unit"] != c["unit"]:
            raise BenchError(
                f"Unit mismatch for '{key}': baseline={b['unit']!r}, current={c['unit']!r}"
            )
        if b["direction"] != c["direction"]:
            raise BenchError(
                f"Direction mismatch for '{key}': baseline={b['direction']!r}, current={c['direction']!r}"
            )

        before_p50 = float(b["p50"])
        after_p50 = float(c["p50"])
        if before_p50 <= 0.0 or after_p50 <= 0.0 or not (
            math.isfinite(before_p50) and math.isfinite(after_p50)
        ):
            raise BenchError(
                f"Invalid non-positive or non-finite p50 for '{key}': before={before_p50}, after={after_p50}"
            )

        direction = b["direction"]
        delta_pct = ((after_p50 - before_p50) / before_p50) * 100.0
        if direction == "lower_is_better":
            regression_pct = delta_pct
            speedup = before_p50 / after_p50
        else:
            regression_pct = ((before_p50 - after_p50) / before_p50) * 100.0
            speedup = after_p50 / before_p50
        speedups.append(speedup)

        if regression_pct > float(max_regression_pct) + 1e-9:
            status = "REGRESSION"
            regressed.append(key)
        elif regression_pct <= -5.0:
            status = "FASTER"
        else:
            status = "OK"

        rows.append(
            {
                "key": key,
                "suite": c["suite"],
                "crate": c["crate"],
                "unit": c["unit"],
                "direction": direction,
                "before_p50": round(before_p50, 4),
                "after_p50": round(after_p50, 4),
                "before_p99": round(float(b["p99"]), 4),
                "after_p99": round(float(c["p99"]), 4),
                "delta_pct": round(delta_pct, 2),
                "regression_pct": round(regression_pct, 2),
                "speedup": round(speedup, 3),
                "status": status,
            }
        )

    geomean_speedup = math.exp(sum(math.log(s) for s in speedups) / float(len(speedups)))
    return {
        "passed": len(regressed) == 0,
        "max_regression_pct": float(max_regression_pct),
        "regressed_benchmarks": regressed,
        "geomean_speedup": round(geomean_speedup, 3),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------


def build_list_payload() -> dict[str, Any]:
    suites_out: dict[str, Any] = {}
    for name in ALL_CONCRETE_SUITES:
        if name in CARGO_SUITE_HOOKS:
            hooks = CARGO_SUITE_HOOKS[name]
            backend = "cargo_test_release"
            commands = [" ".join(_build_cargo_hook_cmd(h, for_build_only=False)) for h in hooks]
            metrics = [
                {
                    "key": m.key,
                    "crate": m.crate,
                    "unit": m.unit,
                    "direction": m.direction,
                    "description": m.description,
                }
                for h in hooks
                for m in h.metrics
            ]
        else:
            sp = MICRO_SUITES[name]
            backend = "ephemeral_release_micro"
            commands = [f"cargo build --release --offline (crate={sp.crate})"]
            metrics = [
                {
                    "key": m.key,
                    "crate": m.crate,
                    "unit": m.unit,
                    "direction": m.direction,
                    "description": m.description,
                }
                for m in sp.metrics
            ]
        suites_out[name] = {
            "backend": backend,
            "commands": commands,
            "metrics": metrics,
        }
    return {
        "default_suite": DEFAULT_SUITE,
        "meta_suites": {k: list(v) for k, v in META_SUITES.items()},
        "suites": suites_out,
    }


def build_dry_run_plan(
    suites: Sequence[str],
    *,
    repo: Path,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for name in suites:
        if name in CARGO_SUITE_HOOKS:
            for h in CARGO_SUITE_HOOKS[name]:
                steps.append(
                    {
                        "suite": name,
                        "backend": "cargo_test_release",
                        "package": h.package,
                        "build_cmd": " ".join(_build_cargo_hook_cmd(h, for_build_only=True)),
                        "run_cmd": " ".join(_build_cargo_hook_cmd(h, for_build_only=False)),
                        "metrics": [m.key for m in h.metrics],
                    }
                )
        else:
            sp = MICRO_SUITES[name]
            steps.append(
                {
                    "suite": name,
                    "backend": "ephemeral_release_micro",
                    "package": sp.crate,
                    "crate_manifest": str(repo / "crates" / sp.crate / "Cargo.toml"),
                    "build_cmd": "cargo build --release --offline --manifest-path <tmp>/Cargo.toml",
                    "metrics": [m.key for m in sp.metrics],
                }
            )
    return {
        "dry_run": True,
        "repo": str(repo),
        "suites": list(suites),
        "warmup": warmup,
        "iters": iters,
        "steps": steps,
    }


def format_list_text(payload: dict[str, Any]) -> str:
    lines = ["SexOS Core Performance Suites:"]
    for meta, members in payload["meta_suites"].items():
        lines.append(f"  meta  {meta:<12} -> {', '.join(members)}")
    lines.append("")
    for name, info in payload["suites"].items():
        lines.append(f"  {name:<12} [{info['backend']}]")
        for cmd in info["commands"]:
            lines.append(f"    cmd: {cmd}")
        for m in info["metrics"]:
            lines.append(
                f"    - {m['key']} ({m['unit']}, {m['direction']}): {m['description']}"
            )
    return "\n".join(lines)


def format_report_table(report: dict[str, Any]) -> str:
    env = report.get("environment", {})
    repo = report.get("repo", {})
    lines = [
        f"SexOS Core Perf Bench ({env.get('host_caveat', 'host')})",
        f"Repo: {repo.get('git_branch', '?')} @ {repo.get('git_commit', '?')} | Suites: {', '.join(report['suites'])}",
        "",
        "| Benchmark | Min | p50 (Median) | p99 | Unit | Iters |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for key in sorted(report["benchmarks"].keys()):
        m = report["benchmarks"][key]
        lines.append(
            f"| `{key}` | {m['min']:.4f} | {m['p50']:.4f} | {m['p99']:.4f} | {m['unit']} | {m['iters']} |"
        )
    return "\n".join(lines)


def format_comparison_table(comp: dict[str, Any]) -> str:
    lines = [
        f"SexOS Core Perf Regression Gate (max_regression <= {comp['max_regression_pct']:.1f}%)",
        "",
        "| Benchmark | Before (p50) | After (p50) | Delta | Speedup | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in comp["rows"]:
        sign = "+" if row["delta_pct"] > 0 else ""
        lines.append(
            f"| `{row['key']}` | {row['before_p50']:.4f} {row['unit']} | "
            f"{row['after_p50']:.4f} {row['unit']} | {sign}{row['delta_pct']:.2f}% | "
            f"{row['speedup']:.2f}x | {row['status']} |"
        )
    verdict = "PASS" if comp["passed"] else f"FAIL ({', '.join(comp['regressed_benchmarks'])})"
    lines.append("")
    lines.append(f"Geomean speedup: {comp['geomean_speedup']:.3f}x | Gate: {verdict}")
    return "\n".join(lines)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"Unable to write JSON output '{path}': {exc}") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="core_perf_bench.py",
        description="SexOS Core Performance Benchmark Harness & Regression Gate.",
    )
    p.add_argument("--list", action="store_true", help="List available suites and metrics, then exit.")
    p.add_argument(
        "--suite",
        action="append",
        default=None,
        help=f"Suite name or comma-separated list (default: {DEFAULT_SUITE}; see --list).",
    )
    p.add_argument(
        "--output",
        "--out",
        dest="output",
        default=None,
        help="Write strict JSON benchmark report to this path.",
    )
    p.add_argument(
        "--compare",
        default=None,
        help="Compare against baseline JSON; exits 1 on regression beyond --max-regression.",
    )
    p.add_argument(
        "--max-regression",
        "--max-regression-pct",
        dest="max_regression",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help=f"Maximum allowed regression percentage (default: {DEFAULT_MAX_REGRESSION_PCT}).",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Warmup iterations before timing (default: {DEFAULT_WARMUP}).",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=DEFAULT_ITERS,
        help=f"Measured iterations per benchmark (default: {DEFAULT_ITERS}).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved suites and exact commands without running Cargo or Rust.",
    )
    p.add_argument(
        "--input",
        "--from-json",
        dest="input_json",
        default=None,
        help="Validate and/or compare an existing JSON report instead of running benchmarks.",
    )
    p.add_argument(
        "--repo",
        default=None,
        help="Path to SexOS repository/worktree (default: auto-detected git root).",
    )
    p.add_argument(
        "--target-dir",
        default=None,
        help="Cargo target directory (defaults to CARGO_TARGET_DIR env if set).",
    )
    p.add_argument("--json", action="store_true", help="Print JSON output to stdout.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    try:
        if args.list:
            payload = build_list_payload()
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(format_list_text(payload))
            return 0

        warmup = _validate_exact_int(args.warmup, minimum=0, maximum=MAX_WARMUP, context="--warmup")
        iters = _validate_exact_int(args.iters, minimum=1, maximum=MAX_ITERS, context="--iters")

        if (
            isinstance(args.max_regression, bool)
            or not math.isfinite(args.max_regression)
            or args.max_regression < 0.0
        ):
            raise BenchError(
                f"--max-regression must be finite and >= 0, got {args.max_regression!r}"
            )

        suites = resolve_suites(args.suite)
        repo = detect_repo_root(args.repo)

        if args.dry_run:
            if args.output or args.compare:
                raise BenchError("--dry-run cannot be combined with --output or --compare")
            plan = build_dry_run_plan(suites, repo=repo, warmup=warmup, iters=iters)
            if args.json:
                print(json.dumps(plan, indent=2))
            else:
                print(f"Dry run (suites={', '.join(plan['suites'])}, warmup={warmup}, iters={iters}):")
                for step in plan["steps"]:
                    print(f"  [{step['suite']}] {step['build_cmd']}")
                    if "run_cmd" in step:
                        print(f"            {step['run_cmd']}")
                    print(f"            metrics={', '.join(step['metrics'])}")
            return 0

        baseline: dict[str, Any] | None = None
        if args.compare:
            baseline = load_report(Path(args.compare), label="baseline")

        if args.input_json:
            report = load_report(Path(args.input_json), label="input report")
        else:
            env_target = os.environ.get("CARGO_TARGET_DIR")
            target_dir = (
                Path(args.target_dir).expanduser().resolve()
                if args.target_dir
                else (Path(env_target).expanduser().resolve() if env_target else None)
            )
            report = run_suites(
                suites,
                repo=repo,
                target_dir=target_dir,
                warmup=warmup,
                iters=iters,
            )

        comparison: dict[str, Any] | None = None
        if baseline is not None:
            comparison = compare_reports(
                baseline=baseline,
                current=report,
                max_regression_pct=args.max_regression,
            )

        out_payload: dict[str, Any] = dict(report)
        if comparison is not None:
            out_payload["comparison"] = comparison

        if args.output:
            _write_json(Path(args.output), out_payload)

        if args.json:
            print(json.dumps(out_payload, indent=2))
        elif comparison is not None:
            print(format_comparison_table(comparison))
        else:
            print(format_report_table(report))

        if comparison is not None and not comparison["passed"]:
            return 1
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
