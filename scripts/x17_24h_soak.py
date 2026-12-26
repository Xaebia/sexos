#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""24-Hour Real-Hardware Alienware x17 R1 Stability Soak Harness.

Drives a live SexOS x17 R1 machine over Spindle `Tether` (`scripts/tether_host.py`),
`tether-bridge` (when available), and a Mac LAN HTTP server for up to 24+ hours
(with `--resume` support across restarts/disconnects and `--dry-run` / `--self-test`
for CI/offline verification).

Each round exercises:
1. GUI app lifecycle: open/interact/close (`jot`, `abacus`, `kaleidoscope`, `qupid`,
   `fortune`, `hum`) via `run` + Tether input (`type`/`keys`/`silk close`).
2. Web & LAN HTTP fetch: serves round-seeded payloads and HTML from the Mac LAN
   HTTP server, fetches onto x17 storage, verifies byte count, deletes scratch,
   retains hourly canaries, and checks `df`.
3. Audio & video playback: `beep` + `qupid --tone` + `qupid --benchmark-loop`.
4. Suspend / wake cycles (every `--sleep-every` rounds): triggers s2idle sleep and
   verifies clean wake + Tether reconnect.
5. Telemetry & zero-loss crash/leak enforcement:
   - `spawn swatch`: `SYS_STATS` `OP_ORGAN` capability/handle counts, `packed(0)`
     Denim compressed pages, `free_pages`, `heap_used`, `OP_RESTARTS`.
   - `crashes since <cursor>`: monotonic crash/fault/restart cursor across the
     24h run and across reboots (`boot_id` tracked).
   - `score power`: synchronized `_BST` + RAPL pkg energy + brightness/dGPU/Wi-Fi/EPP.
   - `SoakAnalyzer`: OLS regression slopes for both memory (`free_pages`) and
     capabilities/handles (`total_caps`), plus JSON + Markdown report generation.
"""
import argparse
import datetime
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path.home() / 'Projects/Sex/sexwork/tether'
sys.path.insert(0, str(ROOT / 'scripts/x17'))
sys.path.insert(0, str(ROOT / 'scripts'))
from run_checks import Tether, default_dir, default_host  # noqa: E402

SOAK_APPS = ('jot', 'abacus', 'kaleidoscope', 'qupid', 'fortune', 'hum')


def default_bridge():
    w = Path.home() / 'Projects/Sex/sexwork/bridge/tether-bridge'
    if w.exists():
        return w
    found = shutil.which('tether-bridge')
    return Path(found) if found else w


def mac_address(tether_dir, explicit=None):
    if explicit:
        return explicit
    try:
        peer = json.loads((Path(tether_dir) / 'state.json').read_text()).get('peer')
    except (OSError, ValueError):
        peer = None
    if peer and ':' not in peer:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((peer, 9))
                return sock.getsockname()[0]
        except OSError:
            pass
    try:
        import tether_host
        found = [a for a in tether_host.addresses() if ':' not in a]
        if found:
            return found[0]
    except Exception:
        pass
    return '127.0.0.1'


class SoakHTTPHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/soak/health':
            body = b'{"ok":true,"service":"x17-24h-soak"}\n'
            ctype = 'application/json'
        elif self.path.startswith('/soak/page.html'):
            body = (
                b'<!doctype html><html><head><title>SexOS 24h Soak</title></head>'
                b'<body><h1>SexOS x17 Soak Page</h1><p>Deterministic LAN test document.</p></body></html>\n'
            )
            ctype = 'text/html; charset=utf-8'
        elif m := re.match(r'^/soak/payload-(\d+)\.bin$', self.path):
            seed = int(m.group(1))
            body = deterministic_payload(seed)
            ctype = 'application/octet-stream'
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def deterministic_payload(round_num, size_bytes=65536):
    """Deterministic round-seeded binary payload for fetch verification."""
    block = hashlib.sha256(f'sexos-x17-soak-{round_num}'.encode()).digest()
    repeats = (size_bytes + len(block) - 1) // len(block)
    return (block * repeats)[:size_bytes]


class QuietHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True


def start_http_server(bind_host='0.0.0.0', port=8178):
    srv = QuietHTTPServer((bind_host, port), SoakHTTPHandler)
    actual_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, actual_port


class TetherBridgeClient:
    """Client for `tether-bridge call <method> <params_json>` when Tether v2 is running."""

    def __init__(self, bridge_bin=None, control_port=7179, caller='soak', dry=False):
        self.bridge_bin = Path(bridge_bin) if bridge_bin else default_bridge()
        self.control_port = control_port
        self.caller = caller
        self.dry = dry

    def call(self, method, params=None, timeout=30):
        if self.dry:
            return {'ok': True, 'dry': True, 'method': method, 'params': params or {}}
        if not self.bridge_bin.exists():
            return None
        cmd = [
            str(self.bridge_bin),
            'call',
            method,
            json.dumps(params or {}),
            '--control-port',
            str(self.control_port),
            '--caller',
            self.caller,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode != 0:
            return None
        try:
            return json.loads(r.stdout.strip())
        except ValueError:
            return {'ok': True, 'raw': r.stdout.strip()}

    def connected(self):
        st = self.call('status', timeout=5)
        if not st:
            return False
        if self.dry:
            return True
        return bool(st.get('connected') or st.get('result', {}).get('connected'))


def parse_kv(line):
    return {k: v for k, v in re.findall(r'(\w+)=([^\s]+)', line)}


def parse_swatch(text):
    """Extract memory, handle/capability, Denim, and restart counts from swatch output."""
    out = {}
    samples = re.findall(r'\[swatch\.sample\]\s+([^\n]+)', text)
    if samples:
        kv = parse_kv(samples[-1])
        for key in ('heap_used', 'heap_mapped', 'heap_blocks', 'heap_peak',
                    'free_frames', 'free_pages', 'rows', 'row_pages',
                    'denim_packed', 'denim_store'):
            if key in kv and kv[key].isdigit():
                out[key] = int(kv[key])
    handles = re.findall(r'\[swatch\.handles\]\s+([^\n]+)', text)
    if handles:
        kv = parse_kv(handles[-1])
        for key in ('domains', 'total_caps', 'denim_packed', 'denim_store'):
            if key in kv and kv[key].isdigit():
                out[key] = int(kv[key])
    restarts = re.findall(r'\[swatch\.restarts\]\s+([^\n]+)', text)
    if restarts:
        kv = parse_kv(restarts[-1])
        if 'total' in kv and kv['total'].isdigit():
            out['restarts'] = int(kv['total'])
        for k in ('checked', 'denied', 'errors', 'non_live'):
            if k in kv and kv[k].isdigit():
                out[k if k == 'non_live' else f'restarts_{k}'] = int(kv[k])
        out['service_restarts'] = {
            k: kv[k] for k in kv
            if k not in ('total', 'checked', 'denied', 'errors', 'non_live')
        }
    return out


def parse_crashes_since(text):
    """Parse `crashes since <seq>` output into cursor metadata and crash rows."""
    header = None
    m = re.search(
        r'crashes\.since\s+cursor=(\d+)\s+count=(\d+)\s+boot=(0x[0-9a-fA-F]+|\d+)\s+matched=(\d+)\s+last_seq=(\d+)',
        text,
    )
    if m:
        header = {
            'cursor': int(m.group(1)),
            'count': int(m.group(2)),
            'boot': m.group(3),
            'matched': int(m.group(4)),
            'last_seq': int(m.group(5)),
        }
    rows = []
    for line in text.splitlines():
        rm = re.match(
            r'^(?:remote>\s*)?crash\s+seq=(\d+)\s+kind=(\d+)\s+pd=(\d+)\s+uptime_s=(\d+)\s+earlier=(\d+)\s+msg=(.*)$',
            line.strip(),
        )
        if rm:
            rows.append({
                'seq': int(rm.group(1)),
                'kind': int(rm.group(2)),
                'pd': int(rm.group(3)),
                'uptime_s': int(rm.group(4)),
                'earlier': int(rm.group(5)),
                'msg': rm.group(6).strip(),
            })
    return header, rows


def parse_df_free_mib(text):
    """Extract free disk space in MiB from Spindle `df` output."""
    m = re.search(r'(\d+)\s+MiB\s+free', text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r'free(?:_mib)?=(\d+)', text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r'(\d+)\s+KiB\s+free', text, re.I)
    if m:
        return int(m.group(1)) // 1024
    return None


def parse_power_sample(text):
    """Extract `[score.power]` telemetry from `score power` output."""
    out = {}
    p = re.search(r'score power(?:\.video)?\s+mw=(\d+)\s+samples=(\d+)\s+remaining_mwh=(\d+)\s+on_battery=(\d)', text)
    if p:
        out['battery_mw'] = int(p.group(1)) if p.group(4) == '1' else None
        out['samples'] = int(p.group(2))
        out['remaining_mwh'] = int(p.group(3))
        out['on_battery'] = p.group(4) == '1'
    sp = re.search(r'\[score\.power(?:\.video)?\]\s+([^\n]+)', text)
    if sp:
        kv = parse_kv(sp.group(1))
        if 'idle_mw' in kv and kv['idle_mw'].isdigit() and out.get('on_battery', True):
            out['idle_mw'] = int(kv['idle_mw'])
        if 'rapl_mw' in kv and kv['rapl_mw'].isdigit():
            out['rapl_mw'] = int(kv['rapl_mw'])
        for k in ('bright', 'dgpu', 'wifi_ps', 'epp'):
            if k in kv:
                out[k] = kv[k]
    spw = re.search(r'\[score\.power\.wifi\]\s+([^\n]+)', text)
    if spw:
        kv = parse_kv(spw.group(1))
        if 'wifi_ps' in kv:
            out['wifi_ps'] = kv['wifi_ps']
    return out


def _ols(xs, ys, ts):
    n_pts = len(xs)
    if n_pts < 2:
        return 0.0, 0.0, 0.0
    mean_x = sum(xs) / n_pts
    mean_y = sum(ys) / n_pts
    mean_t = sum(ts) / n_pts
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_t = sum((t - mean_t) ** 2 for t in ts)
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    cov_ty = sum((t - mean_t) * (y - mean_y) for t, y in zip(ts, ys))
    var_y = sum((y - mean_y) ** 2 for y in ys)
    slope_round = cov_xy / var_x if var_x > 0 else 0.0
    slope_hour = cov_ty / var_t if var_t > 0 else 0.0
    r_sq = (cov_xy ** 2) / (var_x * var_y) if (var_x > 0 and var_y > 0) else 0.0
    return round(slope_round, 4), round(slope_hour, 4), round(r_sq, 4)


class SoakAnalyzer:
    """Memory, capability/handle, restart, and regression analyzer for 24h x17 soak."""

    def __init__(
        self,
        warmup=3,
        leak_pages=512,
        leak_handles=64,
        target_hours=24.0,
        baseline_pages=None,
        baseline_handles=None,
        cumulative_rounds=None,
    ):
        self.warmup = warmup
        self.leak_pages = leak_pages
        self.leak_handles = leak_handles
        self.target_hours = target_hours
        self.baseline_pages = baseline_pages
        self.baseline_handles = baseline_handles
        self.rounds = list(cumulative_rounds or [])

    def record_round(self, round_info):
        self.rounds.append(round_info)
        free_pages = round_info.get('free_pages')
        handles = round_info.get('total_caps')
        in_warmup = len(self.rounds) <= self.warmup and not round_info.get('resumed', False)

        if free_pages is not None:
            if self.baseline_pages is None:
                valid = [r['free_pages'] for r in self.rounds if r.get('free_pages') is not None]
                self.baseline_pages = max(valid) if in_warmup and valid else free_pages
            elif in_warmup and free_pages > self.baseline_pages:
                self.baseline_pages = free_pages

        if handles is not None:
            if self.baseline_handles is None:
                vals = [r['total_caps'] for r in self.rounds if r.get('total_caps') is not None]
                self.baseline_handles = max(vals) if in_warmup and vals else handles
            elif in_warmup and handles > self.baseline_handles:
                self.baseline_handles = handles

    def compute_ols_slope(self):
        valid_mem = [r for r in self.rounds if r.get('free_pages') is not None]
        if len(valid_mem) < 2:
            single_p = valid_mem[0]['free_pages'] if valid_mem else 0
            single_h = self.rounds[0].get('total_caps', 0) if self.rounds else 0
            return {
                'slope_per_round': 0.0,
                'slope_per_hour': 0.0,
                'r_squared': 0.0,
                'min_free_pages': single_p,
                'max_drop': 0,
                'handle_slope_per_round': 0.0,
                'handle_slope_per_hour': 0.0,
                'handle_r_squared': 0.0,
                'max_handles': single_h or 0,
                'max_handle_growth': 0,
            }

        data = valid_mem[self.warmup:] if len(valid_mem) >= self.warmup + 2 else valid_mem
        xs = [r['n'] for r in data]
        ys = [r['free_pages'] for r in data]
        ts = [r.get('elapsed_s', 0.0) / 3600.0 for r in data]
        slope_r, slope_h, r_sq = _ols(xs, ys, ts)

        all_pages = [r['free_pages'] for r in valid_mem]
        min_pages = min(all_pages)
        max_drop = (self.baseline_pages - min_pages) if self.baseline_pages is not None else 0

        h_data = [r for r in data if r.get('total_caps') is not None]
        if len(h_data) >= 2:
            h_xs = [r['n'] for r in h_data]
            h_ys = [r['total_caps'] for r in h_data]
            h_ts = [r.get('elapsed_s', 0.0) / 3600.0 for r in h_data]
            h_sr, h_sh, h_r2 = _ols(h_xs, h_ys, h_ts)
        else:
            h_sr, h_sh, h_r2 = 0.0, 0.0, 0.0

        all_handles = [r['total_caps'] for r in self.rounds if r.get('total_caps') is not None]
        max_handles = max(all_handles) if all_handles else 0
        max_h_growth = (max_handles - self.baseline_handles) if (self.baseline_handles is not None and all_handles) else 0

        return {
            'slope_per_round': slope_r,
            'slope_per_hour': slope_h,
            'r_squared': r_sq,
            'min_free_pages': min_pages,
            'max_drop': max(0, max_drop),
            'handle_slope_per_round': h_sr,
            'handle_slope_per_hour': h_sh,
            'handle_r_squared': h_r2,
            'max_handles': max_handles,
            'max_handle_growth': max(0, max_h_growth),
        }

    def check_round_health(self, round_info):
        n = round_info['n']
        if round_info.get('free_pages') is None:
            return False, f"round {n}: swatch failed to emit [swatch.sample] (telemetry miss)"
        if round_info.get('restarts', 0) > 0:
            return False, f"round {n}: detected {round_info['restarts']} service restart(s) via OP_RESTARTS"
        if round_info.get('non_live', 0) > 0:
            return False, f"round {n}: {round_info['non_live']} core service(s) non-live"
        if round_info.get('restarts_errors', 0) > 0:
            return False, f"round {n}: OP_RESTARTS peer_state returned {round_info['restarts_errors']} error(s)"
        if round_info.get('restarts_checked') is not None and round_info['restarts_checked'] < 3:
            return False, f"round {n}: OP_RESTARTS checked only {round_info['restarts_checked']} peer(s) (< 3)"
        if round_info.get('disk_free_mib') is not None and round_info['disk_free_mib'] < 64:
            return False, f"round {n}: low disk space ({round_info['disk_free_mib']} MiB free < 64 MiB)"

        post_warmup = len(self.rounds) > self.warmup or round_info.get('resumed', False)
        free_pages = round_info['free_pages']
        if post_warmup and self.baseline_pages is not None:
            drop = self.baseline_pages - free_pages
            if drop > self.leak_pages:
                return False, (
                    f"round {n}: free program memory {free_pages} pages dropped {drop} pages "
                    f"below baseline {self.baseline_pages} (limit {self.leak_pages})"
                )

        handles = round_info.get('total_caps')
        if post_warmup and handles is not None and self.baseline_handles is not None:
            growth = handles - self.baseline_handles
            if growth > self.leak_handles:
                return False, (
                    f"round {n}: held capabilities/handles {handles} grew by {growth} "
                    f"above baseline {self.baseline_handles} (limit {self.leak_handles})"
                )

        slope_info = self.compute_ols_slope()
        if len(self.rounds) >= self.warmup + 6:
            if slope_info['r_squared'] >= 0.75 and slope_info['slope_per_hour'] < -5.0:
                proj_drop = -slope_info['slope_per_hour'] * self.target_hours
                if proj_drop > self.leak_pages * 1.5:
                    return False, (
                        f"round {n}: steady linear memory leak detected via OLS regression: "
                        f"{slope_info['slope_per_hour']} pages/hr (R²={slope_info['r_squared']}), "
                        f"projected {self.target_hours}h drop {round(proj_drop)} > {self.leak_pages}"
                    )
            if slope_info['handle_r_squared'] >= 0.75 and slope_info['handle_slope_per_hour'] > 1.0:
                proj_growth = slope_info['handle_slope_per_hour'] * self.target_hours
                if proj_growth > self.leak_handles * 1.5:
                    return False, (
                        f"round {n}: steady linear capability/handle leak detected via OLS regression: "
                        f"+{slope_info['handle_slope_per_hour']} caps/hr (R²={slope_info['handle_r_squared']}), "
                        f"projected {self.target_hours}h growth {round(proj_growth)} > {self.leak_handles}"
                    )

        return True, None


def generate_summary_markdown(analyzer, ok, why, total_hours, elapsed_seconds, crash_events, power_samples, canaries):
    slope = analyzer.compute_ols_slope()
    total_rounds = len(analyzer.rounds)
    status = 'PASS — Zero leaks, panics, or silent service restarts detected.' if ok else f'FAILED — {why}'
    lines = [
        '# SexOS Alienware x17 R1 24-Hour Stability Soak Report',
        '',
        f'> **Status:** `{status}`',
        '',
        '## Telemetry & Leak Regression Summary',
        '',
        '| Metric | Value | Threshold / Limit |',
        '|---|---|---|',
        f"| **Status** | `{'PASS' if ok else 'FAIL'}` | `PASS` |",
        f'| **Duration** | `{round(elapsed_seconds / 3600.0, 2)} hrs` (`{round(elapsed_seconds, 1)} s`) | Target: `{total_hours} hrs` |',
        f'| **Completed Rounds** | `{total_rounds}` | Sustained |',
        f"| **Baseline Free Pages** | `{analyzer.baseline_pages or 'N/A'}` | Post-warmup reference |",
        f"| **Peak Memory Drop** | `{slope['max_drop']} pages` | Max: `{analyzer.leak_pages} pages` |",
        f"| **Memory OLS Slope** | `{slope['slope_per_hour']} pages/hr` (R²=`{slope['r_squared']}`) | Near zero |",
        f"| **Baseline Capabilities** | `{analyzer.baseline_handles if analyzer.baseline_handles is not None else 'N/A'}` | Post-warmup `OP_ORGAN` sum |",
        f"| **Peak Handle Growth** | `{slope['max_handle_growth']} caps` | Max: `{analyzer.leak_handles} caps` |",
        f"| **Handle OLS Slope** | `{slope['handle_slope_per_hour']} caps/hr` (R²=`{slope['handle_r_squared']}`) | Near zero |",
        f'| **Crash / Fault Records** | `{len(crash_events)}` | `0` |',
        f'| **Canaries Preserved** | `{len(canaries)}` | Hourly integrity |',
        '',
    ]
    if power_samples:
        bat_vals = [p['idle_mw'] for p in power_samples if p.get('idle_mw') is not None]
        rapl_vals = [p['rapl_mw'] for p in power_samples if p.get('rapl_mw') is not None]
        lines += [
            '## Power Samples',
            '',
            f'- Battery `_BST` mean: `{round(sum(bat_vals) / len(bat_vals)) if bat_vals else "N/A"} mW` ({len(bat_vals)} samples)',
            f'- RAPL pkg mean: `{round(sum(rapl_vals) / len(rapl_vals)) if rapl_vals else "N/A"} mW` ({len(rapl_vals)} samples)',
            '',
        ]
    if crash_events:
        lines += ['## Crash Records Observed', '']
        for c in crash_events:
            lines.append(f"- seq={c.get('seq')} kind={c.get('kind')} pd={c.get('pd')} earlier={c.get('earlier')} msg=`{c.get('msg', '')}`")
        lines.append('')
    lines += [
        '## Sampled Rounds',
        '',
        '| Round | Elapsed (min) | Free Pages | Caps | Denim Packed | Restarts | App | Power (mW) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    shown = []
    for i, r in enumerate(analyzer.rounds):
        if i < 5 or i >= total_rounds - 5 or i % 10 == 0:
            if not shown or shown[-1]['n'] != r['n']:
                shown.append(r)
    for r in shown:
        fp = r['free_pages'] if r.get('free_pages') is not None else 'MISS'
        lines.append(
            f"| {r['n']} | {round(r.get('elapsed_s', 0.0) / 60.0, 1)} | {fp} | "
            f"{r.get('total_caps', '—')} | {r.get('denim_packed', '—')} | {r.get('restarts', 0)} | "
            f"`{r.get('app', 'none')}` | {r.get('power_mw', '—')} |"
        )
    return '\n'.join(lines) + '\n'


def save_state(out_dir, analyzer, ok, why, total_hours, elapsed_seconds, boot_id, crash_cursor, crash_events, power_samples, canaries, completed):
    slope = analyzer.compute_ols_slope()
    report = {
        'ok': ok,
        'why': why,
        'completed': completed,
        'hours': total_hours,
        'elapsed_seconds': round(elapsed_seconds, 2),
        'total_rounds': len(analyzer.rounds),
        'baseline_pages': analyzer.baseline_pages,
        'baseline_handles': analyzer.baseline_handles,
        'ols': slope,
        'boot_id': boot_id,
        'crash_cursor': crash_cursor,
        'crash_events': crash_events,
        'power_samples': power_samples,
        'canaries': canaries,
        'rounds': analyzer.rounds,
    }
    (out_dir / 'soak-report.json').write_text(json.dumps(report, indent=2) + '\n')
    md = generate_summary_markdown(analyzer, ok, why, total_hours, elapsed_seconds, crash_events, power_samples, canaries)
    (out_dir / 'soak-report.md').write_text(md)
    return report, md


def dry_reply_for(cmd, round_num):
    if cmd.startswith('spawn swatch'):
        return 'Spawned swatch.\n'
    if cmd.startswith('crashes since'):
        return f'crashes.since cursor=0 count=0 boot=0xdeadbeef matched=0 last_seq=0\n'
    if cmd.startswith('score power'):
        return (
            'score power mw=9100 samples=6 remaining_mwh=58000 on_battery=1\n'
            '[score.power] idle_mw=9100 rapl_mw=3400 samples=6 bright=50 dgpu=off wifi_ps=cam epp=balanced\n'
        )
    if cmd == 'df':
        return 'Files: /data 42000 MiB free of 120000 MiB\n'
    if cmd.startswith('fetch '):
        sz = len(deterministic_payload(round_num))
        return f'Saved {sz} bytes in 12 ms (5333 KiB/s)\n'
    if cmd == 'silk windows':
        return 'frame=11 title=jot\n'
    if cmd.startswith('sleep'):
        return 'sleep: ok (3 s, awake=1)\n'
    return f'(dry-ok) {cmd}\n'


def run_soak(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_hours = (args.minutes / 60.0) if args.minutes is not None else args.hours
    target_seconds = total_hours * 3600.0

    resume_path = None
    if args.resume is not None:
        resume_path = (out_dir / 'soak-report.json') if args.resume == 'AUTO' else Path(args.resume)

    prior_elapsed = 0.0
    prior_rounds = []
    baseline_pages = None
    baseline_handles = None
    boot_id = None
    crash_cursor = 0
    crash_events = []
    power_samples = []
    canaries = {}

    if resume_path and resume_path.exists():
        loaded = json.loads(resume_path.read_text())
        prior_elapsed = loaded.get('elapsed_seconds', 0.0)
        prior_rounds = loaded.get('rounds', [])
        baseline_pages = loaded.get('baseline_pages')
        baseline_handles = loaded.get('baseline_handles')
        boot_id = loaded.get('boot_id')
        crash_cursor = loaded.get('crash_cursor', 0)
        crash_events = loaded.get('crash_events', [])
        power_samples = loaded.get('power_samples', [])
        canaries = loaded.get('canaries', {})

    analyzer = SoakAnalyzer(
        warmup=args.warmup,
        leak_pages=args.leak_pages,
        leak_handles=args.leak_handles,
        target_hours=total_hours,
        baseline_pages=baseline_pages,
        baseline_handles=baseline_handles,
        cumulative_rounds=prior_rounds,
    )

    tether = Tether(args.tether_host, args.tether_dir, dry=args.dry_run)
    bridge = TetherBridgeClient(args.bridge_bin, args.bridge_control_port, dry=args.dry_run)
    if not tether.connected():
        print('x17_24h_soak: tether is down (run `tether_host.py serve` and tether the x17)', file=sys.stderr)
        return 2

    srv, http_port = start_http_server('0.0.0.0' if not args.dry_run else '127.0.0.1', args.http_port)
    mac_ip = '127.0.0.1' if args.dry_run else mac_address(args.tether_dir, args.mac_ip)
    bridge_up = bridge.connected()

    def send(cmd, wait=6, round_num=1):
        if args.dry_run:
            return 0, dry_reply_for(cmd, round_num)
        return tether.run('send', cmd, '--wait', wait, timeout=wait + 60)

    start_mono = time.monotonic()
    ok = True
    why = ''
    round_num = len(prior_rounds)
    session_log_file = (out_dir / 'soak-replies.log').open('a')

    try:
        while True:
            elapsed = prior_elapsed + (time.monotonic() - start_mono)
            if elapsed >= target_seconds:
                break
            if args.max_rounds is not None and (round_num - len(prior_rounds)) >= args.max_rounds:
                break
            round_num += 1
            r_start = time.monotonic()
            app = SOAK_APPS[(round_num - 1) % len(SOAK_APPS)]

            # 1. GUI app open -> interact -> close
            log_pos = tether.log_size()
            if app == 'kaleidoscope':
                send(f'kaleidoscope http://{mac_ip}:{http_port}/soak/page.html', 6, round_num)
            elif app == 'qupid':
                send('run qupid --benchmark-loop 5', 6, round_num)
            else:
                send(f'run {app}', 6, round_num)
            if not args.dry_run:
                time.sleep(2)
                if bridge_up:
                    bridge.call('sysinfo', timeout=10)
                tether.run('type', f'soak-{round_num}', '--enter')
            wins = send('silk windows', 5, round_num)[1]
            frame = next((m.group(1) for ln in wins.splitlines() if app in ln.lower()
                          for m in [re.search(r'frame=(\d+)', ln)] if m), None)
            if frame:
                send(f'silk close {frame}', 5, round_num)

            # 2. LAN HTTP fetch + verify + cleanup / hourly canary
            payload = deterministic_payload(round_num)
            dest = f'/data/soak-fetch-{round_num}.bin'
            fetch_reply = send(f'fetch http://{mac_ip}:{http_port}/soak/payload-{round_num}.bin {dest}', 10, round_num)[1]
            fetch_ok = f'Saved {len(payload)} bytes' in fetch_reply or args.dry_run
            hour_bucket = int(elapsed // 3600) + 1
            canary_key = f'canary_h{hour_bucket}.bin'
            if canary_key not in canaries:
                canaries[canary_key] = hashlib.sha256(payload).hexdigest()
            else:
                send(f'rm {dest}', 4, round_num)

            # 3. Audio / video check
            if round_num % 2 == 1:
                send('beep 880 150 20', 4, round_num)
            else:
                send('run qupid --tone 440 48000', 5, round_num)

            # 4. Periodic suspend / wake check
            suspend_ok = True
            if args.sleep_every > 0 and round_num % args.sleep_every == 0:
                if bridge_up:
                    bridge.call('console', {'line': 'power'}, timeout=10)
                _, sleep_reply = send('sleep 3', 10, round_num)
                if not args.dry_run:
                    deadline = time.time() + 60
                    while not tether.connected() and time.time() < deadline:
                        time.sleep(1)
                suspend_ok = ('sleep: ok' in sleep_reply) and tether.connected()

            # 5. Swatch memory, OP_ORGAN handles, Denim packed pages, OP_RESTARTS
            send('spawn swatch', 4, round_num)
            if not args.dry_run:
                time.sleep(1.5)
                tail_text = tether.log_since(log_pos)
            else:
                tail_text = (
                    f'[swatch.restarts] total=0 checked=5 denied=1 errors=0 non_live=0 display=0 files=0 shell=0 bell=0 net=0 linen=denied\n'
                    f'[swatch.handles] domains=20 total_caps=140 denim_packed=0 denim_store=0\n'
                    f'[swatch.sample] heap_used=4000000 heap_mapped=8000000 heap_blocks=2000 '
                    f'heap_peak=4500000 free_frames=7000000 free_pages=600000 rows=18 row_pages=5000 denim_packed=0 denim_store=0\n'
                )
            sw = parse_swatch(tail_text)

            # 6. Cursor-based crash dump (`crashes since <seq>`)
            _, crash_reply = send(f'crashes since {crash_cursor}', 5, round_num)
            hdr, rows = parse_crashes_since(crash_reply)
            if hdr:
                if boot_id is not None and hdr['boot'] != boot_id:
                    _, full_reply = send('crashes since 0', 5, round_num)
                    hdr, rows = parse_crashes_since(full_reply)
                    ok = False
                    why = f"unexpected reboot/kernel panic between rounds (boot {boot_id} -> {hdr['boot']})"
                boot_id = hdr['boot']
                crash_cursor = max(crash_cursor, hdr['last_seq'])
            if rows:
                crash_events.extend(rows)
                if ok:
                    ok = False
                    why = f"kernel/service crash record(s) detected: {rows[0]}"

            # 7. Disk space check (`df`)
            _, df_reply = send('df', 4, round_num)
            disk_free_mib = parse_df_free_mib(df_reply)

            # 8. Periodic `score power`
            pwr_mw = None
            rapl_mw = None
            if args.power_every > 0 and round_num % args.power_every == 0:
                _, pwr_reply = send(f'score power {args.power_seconds}', args.power_seconds + 10, round_num)
                ps = parse_power_sample(pwr_reply)
                if ps:
                    power_samples.append(ps)
                    pwr_mw = ps.get('idle_mw') or ps.get('battery_mw')
                    rapl_mw = ps.get('rapl_mw')

            session_log_file.write(f'=== round {round_num} app={app} ===\n{tail_text}\n{crash_reply}\n')
            session_log_file.flush()

            round_info = {
                'n': round_num,
                'elapsed_s': round(prior_elapsed + (time.monotonic() - start_mono), 2),
                'round_s': round(time.monotonic() - r_start, 2),
                'app': app,
                'free_pages': sw.get('free_pages'),
                'heap_used': sw.get('heap_used'),
                'denim_packed': sw.get('denim_packed', 0),
                'total_caps': sw.get('total_caps'),
                'restarts': sw.get('restarts', 0),
                'restarts_checked': sw.get('restarts_checked'),
                'restarts_denied': sw.get('restarts_denied', 0),
                'restarts_errors': sw.get('restarts_errors', 0),
                'non_live': sw.get('non_live', 0),
                'disk_free_mib': disk_free_mib,
                'power_mw': pwr_mw,
                'rapl_mw': rapl_mw,
                'fetch_ok': fetch_ok,
                'suspend_ok': suspend_ok,
                'resumed': bool(prior_rounds and round_num == len(prior_rounds) + 1),
            }
            analyzer.record_round(round_info)
            if ok:
                healthy, reason = analyzer.check_round_health(round_info)
                if not healthy:
                    ok = False
                    why = reason
            if not fetch_ok and ok:
                ok = False
                why = f'round {round_num}: LAN HTTP fetch verification failed'
            if not suspend_ok and ok:
                ok = False
                why = f'round {round_num}: tether did not recover after suspend/wake'

            save_state(
                out_dir, analyzer, ok, why, total_hours,
                prior_elapsed + (time.monotonic() - start_mono),
                boot_id, crash_cursor, crash_events, power_samples, canaries, False,
            )
            if not ok:
                break
    finally:
        session_log_file.close()
        srv.shutdown()
        srv.server_close()

    total_elapsed = prior_elapsed + (time.monotonic() - start_mono)
    save_state(
        out_dir, analyzer, ok, why, total_hours, total_elapsed,
        boot_id, crash_cursor, crash_events, power_samples, canaries, ok,
    )
    print(f"[x17-24h-soak] ok={ok} rounds={len(analyzer.rounds)} elapsed_s={round(total_elapsed, 1)} report={out_dir / 'soak-report.md'}")
    return 0 if ok else 1


def self_test():
    """Deterministic offline self-test exercising HTTP server, parsers, SoakAnalyzer, resume, and reports."""
    import urllib.request
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'soak-out'
        ns = argparse.Namespace(
            hours=24.0, minutes=None, max_rounds=4, out=out, resume=None,
            dry_run=True, self_test=False, tether_host=default_host(),
            tether_dir=default_dir(), bridge_bin=default_bridge(),
            bridge_control_port=7179, mac_ip='127.0.0.1', http_port=0,
            leak_pages=512, leak_handles=64, warmup=2, sleep_every=2,
            power_every=2, power_seconds=1, video_file=None,
        )
        rc = run_soak(ns)
        assert rc == 0, f'dry soak failed with {rc}'
        rep = json.loads((out / 'soak-report.json').read_text())
        assert rep['ok'] is True and rep['total_rounds'] == 4
        assert (out / 'soak-report.md').exists()

        # Verify LAN HTTP server serves deterministic payload + HTML
        srv, port = start_http_server('127.0.0.1', 0)
        try:
            body = urllib.request.urlopen(f'http://127.0.0.1:{port}/soak/payload-7.bin', timeout=5).read()
            assert body == deterministic_payload(7)
            html = urllib.request.urlopen(f'http://127.0.0.1:{port}/soak/page.html', timeout=5).read()
            assert b'SexOS x17 Soak Page' in html
        finally:
            srv.shutdown()
            srv.server_close()

        # Verify resume continuity
        ns.resume = 'AUTO'
        ns.max_rounds = 2
        rc2 = run_soak(ns)
        assert rc2 == 0
        rep2 = json.loads((out / 'soak-report.json').read_text())
        assert rep2['total_rounds'] == 6
    print('[x17-24h-soak] self-test PASS')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hours', type=float, default=24.0, help='Total soak duration in hours (default 24)')
    p.add_argument('--minutes', type=float, default=None, help='Override duration in minutes')
    p.add_argument('--max-rounds', type=int, default=None, help='Stop after N additional rounds')
    p.add_argument('--out', type=Path, default=Path('x17-soak/latest'), help='Report output directory')
    p.add_argument('--resume', nargs='?', const='AUTO', default=None, help='Resume from prior soak-report.json')
    p.add_argument('--dry-run', action='store_true', help='Simulate Tether/Bridge replies without hardware')
    p.add_argument('--self-test', action='store_true', help='Run deterministic offline self-test suite')
    p.add_argument('--tether-host', type=Path, default=default_host())
    p.add_argument('--tether-dir', type=Path, default=default_dir())
    p.add_argument('--bridge-bin', type=Path, default=default_bridge())
    p.add_argument('--bridge-control-port', type=int, default=7179)
    p.add_argument('--mac-ip', default=None)
    p.add_argument('--http-port', type=int, default=8178)
    p.add_argument('--leak-pages', type=int, default=512)
    p.add_argument('--leak-handles', type=int, default=64)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--sleep-every', type=int, default=6)
    p.add_argument('--power-every', type=int, default=4)
    p.add_argument('--power-seconds', type=int, default=15)
    p.add_argument('--video-file', default=None)
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run_soak(a)


if __name__ == '__main__':
    sys.exit(main())
