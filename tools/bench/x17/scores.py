#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The x17 SexOS-vs-Linux scoreboard: turns run logs into numbers, numbers into the table
in docs/perf/SCOREBOARD.md, and a run against the last one into regression alerts.

  scores.py sexos LOG            the replies run_sexos.py saved  -> JSON on stdout
  scores.py linux LOG            x17_linux_bench.sh's log         -> JSON on stdout
  scores.py board --sexos S.json [--linux L.json] [--history docs/perf/x17/history.jsonl]
                  [--scoreboard docs/perf/SCOREBOARD.md] [--alerts OUT.md] [--record]

`board` rewrites only the part of SCOREBOARD.md between the x17 markers (the KVM CI
table above it belongs to bench_median.py). --record appends the SexOS run to the
history. A metric is a regression when it is more than its tolerance worse than the
median of the last 4 recorded runs; --alerts writes them, one owner each, for the
coordinator to pass to the owning threads. Exit 0 always unless the input is unreadable.
"""
import argparse, json, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BEGIN, END = '<!-- x17-scoreboard:begin -->', '<!-- x17-scoreboard:end -->'
# Firmware time above this indicates a manual Ventoy/BIOS boot-menu dwell, not OS boot.
BOOT_MENU_DWELL_MS = 30_000

# key, label, unit, better ('lower'/'higher'), tolerance (fraction), owner (thread), how
METRICS = [
    ('boot_ms', 'Power-on to desktop', 'ms', 'lower', .10, 'Quiet boot / kernel',
     'TSC at first desktop frame vs TSC-before-kernel + desktop session start (live Void/Artix)'),
    ('boot_os_ms', 'Boot, OS part (no firmware)', 'ms', 'lower', .10, 'Quiet boot / kernel',
     'kernel entry to first desktop frame vs kernel start to desktop session start'),
    ('launch_editor_ms', 'Editor launch to first frame', 'ms', 'lower', .15, 'Jot / Shell launch',
     'Jot `[jot.ready]` vs the live desktop\'s editor to its first window, median of 5'),
    ('null_syscall_ns', 'Null syscall', 'ns', 'lower', .15, 'Kernel',
     '`sweep sched` null_sys p50 vs `getppid` p50'),
    ('yield_ns', 'Yield', 'ns', 'lower', .15, 'Kernel scheduler', '`sweep sched` sys_yield p50 vs `sched_yield` p50'),
    ('ipc_roundtrip_ns', 'IPC round trip (other process)', 'ns', 'lower', .15, 'Kernel IPC',
     '`sweep ipc` pdx102 (call + reply to Files) p50 vs pipe ping-pong p50'),
    ('disk_read_mib_s', 'Big file read by a program, cold', 'MiB/s', 'higher', .10, 'Disk read speed',
     '`run zebra info @/data/zebra/model2.gguf` (std::fs::read, direct reads) vs buffered read of a same-size file after drop_caches'),
    ('disk_read_shared_mib_s', 'Big file read, Files shared-region path (64 KiB pieces)', 'MiB/s', 'higher', .10,
     'Disk read speed', '`sweep disk FILE` (old path, no direct reads); no Linux counterpart'),
    ('file_copy_mib_s', 'File copy throughput (Loom / sexfs batch)', 'MiB/s', 'higher', .10,
     'Disk read speed', 'Loom / `sweep copy` 64 MiB batched copy vs `cp` + `fsync`'),
    ('small_save_us', 'Small save (create, 4 KiB, rename, sync)', 'µs', 'lower', .20, 'Disk small saves',
     '`sweep save` median vs the same steps with fsync, median of 16'),
    ('compile_ms', 'Workspace compile time (sexbuild)', 'ms', 'lower', .15, 'Compile speed',
     '`sexbuild bench-compile` vs Linux `cargo build` / `make`'),
    ('wifi_mib_s', 'Wi-Fi download (same file, same AP)', 'MiB/s', 'higher', .20, 'Wi-Fi download speed',
     'Spindle `fetch` vs `curl`, both from the Mac on the LAN, written to disk'),
    ('frame_p50_ms', 'Desktop frame time p50', 'ms', 'lower', .20, 'Full-screen frame cost',
     'Display `[display.frame.meter]` p50; Linux: no like-for-like counter yet'),
    ('idle_pct', 'Cores idle at the desktop', '%', 'higher', .02, 'Kernel idle',
     '`SYS_STATS` idle cycles over 2 s vs /proc/stat over 2 s'),
    ('idle_power_mw', 'Idle power on battery', 'mW', 'lower', .10, 'Laptop power',
     'ACPI `_BST` rate vs `power_now`, mean of the newest minute, same brightness'),
    ('video_power_mw', 'Video playback power on battery', 'mW', 'lower', .10, 'Laptop power / Video',
     'Qupid `--benchmark-loop` vs `mpv --hwdec=no` / `ffplay` on battery (`_BST` vs `power_now`)'),
    ('rapl_idle_w', 'RAPL pkg watts (idle)', 'W', 'lower', .15, 'Laptop power',
     'Intel `MSR_PKG_ENERGY_STATUS` (`0x611`) vs `intel-rapl:0/energy_uj` over idle window'),
    ('rapl_video_w', 'RAPL pkg watts (video)', 'W', 'lower', .15, 'Laptop power / Video',
     'Intel `MSR_PKG_ENERGY_STATUS` (`0x611`) vs `intel-rapl:0/energy_uj` over video playback'),
    ('mem_used_mib', 'Memory in use at the desktop', 'MiB', 'lower', .10, 'Memory',
     'installed RAM minus free frames vs MemTotal minus MemAvailable'),
]
BY_KEY = {m[0]: m for m in METRICS}


def num(rx, text, group=1, last=True, cast=float):
    found = re.findall(rx, text, re.M)
    if not found:
        return None
    v = found[-1] if last else found[0]
    if isinstance(v, tuple):
        v = v[group - 1]
    try:
        return cast(v)
    except ValueError:
        return None


def parse_sexos(text):
    """Numbers from the Spindle replies run_sexos.py saved (one `remote> CMD` per section)."""
    out, extra = {}, {}
    boot = re.search(r'score boot firmware_ms=(\d+) kernel_to_desktop_ms=(\d+) desktop_ms=(\d+)', text)
    if boot:
        fw_ms = int(boot[1])
        extra['firmware_ms'] = fw_ms
        if fw_ms > BOOT_MENU_DWELL_MS:
            extra['boot_menu_dwell'] = True
        out['boot_os_ms'], out['boot_ms'] = int(boot[2]), int(boot[3])
    launches = [int(m) / 1000 for m in re.findall(r'score launch name=jot us=(\d+)', text)]
    if launches:
        out['launch_editor_ms'] = round(statistics.median(launches), 1)
        extra['launch_runs'] = len(launches)
    for key, label in (('null_syscall_ns', 'null_sys'), ('yield_ns', 'sys_yield'), ('ipc_roundtrip_ns', 'pdx102')):
        v = num(rf'^\s*{label}\s+p50=\s*\d+\s*\(\s*(\d+)ns\)', text)
        if v is not None:
            out[key] = v
    v = num(r'^\s*whole\s+\d+ KiB in\s+\d+ms ->\s+(\d+) KiB/s', text)
    if v is not None:
        out['disk_read_shared_mib_s'] = round(v / 1024, 1)
    # Zebra's own line: a program's std::fs::read of the whole model (direct reads).
    z = re.findall(r'\[zebra\] read \S+: (\d+) MiB in ([\d.]+) s', text)
    if z:
        mib, sec = int(z[-1][0]), float(z[-1][1])
        if sec > 0:
            out['disk_read_mib_s'] = round(mib / sec, 1)
    cp_kib = num(r'^\s*copy\s+\d+ KiB in\s+\d+ms ->\s+(\d+) KiB/s', text)
    if cp_kib is not None:
        out['file_copy_mib_s'] = round(cp_kib / 1024, 1)
    else:
        cp_b = re.findall(r'\[files\.copy\] bytes=(\d+) ms=(\d+)', text)
        if cp_b and int(cp_b[-1][1]) > 0:
            b, ms = map(int, cp_b[-1])
            out['file_copy_mib_s'] = round(b / (1 << 20) / (ms / 1000), 1)
    comp = num(r'\[sexbuild\.compile\] compile_ms=(\d+)', text)
    if comp is None:
        comp = num(r'score compile ms=(\d+)', text)
    if comp is not None:
        out['compile_ms'] = int(comp)
    v = num(r'^\s*save\s+(\d+) /\s+\d+', text)
    if v is not None:
        out['small_save_us'] = v
    m = re.findall(r'Saved (\d+) bytes in (\d+) ms', text)
    if m:
        b, ms = map(int, m[-1])
        out['wifi_mib_s'] = round(b / (1 << 20) / (ms / 1000), 2)
    v = num(r'\[display\.frame\.meter\][^\n]* p50=(\d+)', text)
    if v is not None:
        out['frame_p50_ms'] = v
    v = num(r'score idle pct_x10=(\d+)', text)
    if v is not None:
        out['idle_pct'] = v / 10
    p = re.search(r'score power mw=(\d+) samples=(\d+) remaining_mwh=\d+ on_battery=(\d)', text)
    if p and p[3] == '1':
        out['idle_power_mw'] = int(p[1])
    sp = re.search(r'\[score\.power\] ([^\n]+)', text)
    if sp:
        kv = dict(re.findall(r'(\w+)=([^\s]+)', sp[1]))
        if kv.get('rapl_mw', '').isdigit():
            out['rapl_idle_w'] = round(int(kv['rapl_mw']) / 1000, 2)
        for k in ('bright', 'dgpu', 'wifi_ps', 'epp'):
            if k in kv:
                extra[f'power_{k}'] = kv[k]
    spw = re.search(r'\[score\.power\.wifi\] ([^\n]+)', text)
    if spw:
        kv = dict(re.findall(r'(\w+)=([^\s]+)', spw[1]))
        if 'wifi_ps' in kv:
            extra['power_wifi_ps'] = kv['wifi_ps']
    pv = re.search(r'score power\.video mw=(\d+) samples=(\d+) remaining_mwh=\d+ on_battery=(\d)', text)
    if pv and pv[3] == '1':
        out['video_power_mw'] = int(pv[1])
    spv = re.search(r'\[score\.power\.video\] ([^\n]+)', text)
    if spv:
        kv = dict(re.findall(r'(\w+)=([^\s]+)', spv[1]))
        if kv.get('rapl_mw', '').isdigit():
            out['rapl_video_w'] = round(int(kv['rapl_mw']) / 1000, 2)
    free = num(r'score mem free_mib=(\d+)', text)
    if free is not None:
        extra['free_mib'] = free
    return {'os': 'sexos', 'metrics': out, 'extra': extra}


def parse_linux(text):
    out, extra = {}, {}
    total = num(r'\[boot\] total_ms=(\d+)', text)
    if total is not None:
        out['boot_ms'] = total
        fw = sum(num(rf'\[boot\] {p}_ms=(\d+)', text) or 0 for p in ('firmware', 'loader'))
        extra['firmware_ms'] = fw
        if fw > BOOT_MENU_DWELL_MS:
            extra['boot_menu_dwell'] = True
        out['boot_os_ms'] = total - fw
    v = num(r'\[launch\] name=editor median_ms_x10=(\d+)', text)
    if v is not None:
        out['launch_editor_ms'] = v / 10
    for key, name in (('null_syscall_ns', 'null_syscall'), ('yield_ns', 'yield'), ('ipc_roundtrip_ns', 'ipc_pipe')):
        v = num(rf'\[micro\] name={name} p50_cyc=\d+ p50_ns=(\d+)', text)
        if v is not None:
            out[key] = v
    for name in ('ipc_futex', 'ipc_unix'):
        v = num(rf'\[micro\] name={name} p50_cyc=\d+ p50_ns=(\d+)', text)
        if v is not None:
            extra[f'{name}_ns'] = v
    v = num(r'\[micro\] name=disk_read bytes=\d+ ms=\d+ mib_s_x10=(\d+)', text)
    if v is not None:
        out['disk_read_mib_s'] = v / 10
    v = num(r'\[micro\] name=file_copy bytes=\d+ ms=\d+ mib_s_x10=(\d+)', text)
    if v is not None:
        out['file_copy_mib_s'] = v / 10
    v = num(r'\[compile\] ms=(\d+)', text)
    if v is not None:
        out['compile_ms'] = int(v)
    v = num(r'\[micro\] name=small_save p50_us=(\d+)', text)
    if v is not None:
        out['small_save_us'] = v
    w = re.search(r'\[wifi\] bytes=(\d+) ms=(\d+)', text)
    if w and int(w[2]):
        out['wifi_mib_s'] = round(int(w[1]) / (1 << 20) / (int(w[2]) / 1000), 2)
    v = num(r'\[idle\] pct_x10=(\d+)', text)
    if v is not None:
        out['idle_pct'] = v / 10
    v = num(r'\[idle\] wakeups_per_s=(\d+)', text)
    if v is not None:
        extra['wakeups_per_s'] = v
    v = num(r'\[power\] mw=(\d+)', text)
    if v is not None:
        out['idle_power_mw'] = v
    v = num(r'\[power\][^\n]* rapl_mw=(\d+)', text)
    if v is not None:
        out['rapl_idle_w'] = round(v / 1000, 2)
    v = num(r'\[video_power\] mw=(\d+)', text)
    if v is not None:
        out['video_power_mw'] = v
    v = num(r'\[video_power\][^\n]* rapl_mw=(\d+)', text)
    if v is not None:
        out['rapl_video_w'] = round(v / 1000, 2)
    v = num(r'\[mem\] used_mib=(\d+)', text)
    if v is not None:
        out['mem_used_mib'] = v
    v = num(r'\[facts\] mem_total_kib=(\d+)', text)
    if v is not None:
        extra['mem_total_mib'] = v // 1024
    facts = {k: v for line in re.findall(r'^\[facts\] (.*)$', text, re.M) for k, v in re.findall(r'(\w+)=(\S+)', line)}
    return {'os': 'linux', 'metrics': out, 'extra': extra, 'facts': facts}


def fmt(v):
    if v is None:
        return '—'
    if isinstance(v, float) and not v.is_integer():
        return f'{v:,.2f}' if v < 10 else f'{v:,.1f}'
    return f'{int(v):,}'


def ratio(key, s, l):
    """How many times better SexOS is (>1 = SexOS ahead)."""
    if s in (None, 0) or l in (None, 0):
        return None
    return (l / s) if BY_KEY[key][3] == 'lower' else (s / l)


def _is_boot_menu_dwell(extra):
    if not isinstance(extra, dict):
        return False
    if extra.get('boot_menu_dwell') is True:
        return True
    fw = extra.get('firmware_ms')
    return isinstance(fw, (int, float)) and not isinstance(fw, bool) and fw > BOOT_MENU_DWELL_MS


def regressions(current, history, window=4, extra=None):
    """Metrics more than their tolerance worse than the median of the last `window` runs.

    When `extra` indicates a manual boot-menu dwell (`boot_menu_dwell=True` or
    `firmware_ms > BOOT_MENU_DWELL_MS`), `boot_ms` is excluded from alerting because
    it includes manual Ventoy/BIOS menu wait time; `boot_os_ms` remains gated at 10%.
    """
    skip_boot_ms = _is_boot_menu_dwell(extra)
    found = []
    for key, label, unit, better, tol, owner, _ in METRICS:
        if key == 'boot_ms' and skip_boot_ms:
            continue
        now = current.get(key)
        past = [
            h['metrics'][key]
            for h in history[-window:]
            if h.get('metrics', {}).get(key) is not None
            and not (key == 'boot_ms' and _is_boot_menu_dwell(h.get('extra')))
        ]
        if now is None or not past:
            continue
        base = statistics.median(past)
        if base == 0:
            continue
        worse = (now - base) / base if better == 'lower' else (base - now) / base
        if worse > tol:
            found.append({'key': key, 'label': label, 'unit': unit, 'now': now, 'base': base,
                          'worse_pct': round(worse * 100, 1), 'owner': owner})
    return found


def table(sexos, linux, when, image):
    s, l = sexos.get('metrics', {}), (linux or {}).get('metrics', {})
    lines = [BEGIN, '', '## Real hardware: Alienware x17 R1, SexOS vs Linux', '',
             f'Latest SexOS run: **{when}** on image `{image}`. '
             f'Linux baseline: {(linux or {}).get("when", "not run yet")} '
             f'({(linux or {}).get("facts", {}).get("distro", "?").replace("_", " ")}, kernel '
             f'{(linux or {}).get("facts", {}).get("kernel", "?")}). Same laptop, same AC/battery state, same Wi-Fi AP. '
             'Method and how to run: [X17_BENCH.md](X17_BENCH.md).', '',
             '| Metric | SexOS | Linux | SexOS vs Linux | Better | How |',
             '|--------|------:|------:|---------------:|--------|-----|']
    for key, label, unit, better, _, _, how in METRICS:
        r = ratio(key, s.get(key), l.get(key))
        verdict = '—' if r is None else (f'**{r:.2f}× ahead**' if r >= 1.005 else
                                         f'{1 / r:.2f}× behind' if r <= 0.995 else 'even')
        lines.append(f'| {label} ({unit}) | {fmt(s.get(key))} | {fmt(l.get(key))} | {verdict} | '
                     f'{"↓ lower" if better == "lower" else "↑ higher"} | {how} |')
    ahead = sum(1 for m in METRICS if (r := ratio(m[0], s.get(m[0]), l.get(m[0]))) and r >= 1.005)
    both = sum(1 for m in METRICS if s.get(m[0]) is not None and l.get(m[0]) is not None)
    lines += ['', f'SexOS ahead on {ahead} of {both} metrics measured on both. A dash means not measured yet.',
              '', 'Trend of every SexOS run: [x17/history.jsonl](x17/history.jsonl).', '', END]
    return '\n'.join(lines)


def splice(doc, block):
    if BEGIN in doc and END in doc:
        a, b = doc.index(BEGIN), doc.index(END) + len(END)
        return doc[:a] + block + doc[b:]
    return doc.rstrip('\n') + '\n\n' + block + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('sexos', 'linux'):
        q = sub.add_parser(name)
        q.add_argument('log', type=Path)
        q.add_argument('--when', default=None)
        q.add_argument('--image', default=None)
    b = sub.add_parser('board')
    b.add_argument('--sexos', type=Path, required=True)
    b.add_argument('--linux', type=Path, default=ROOT / 'docs/perf/x17/linux-baseline.json')
    b.add_argument('--history', type=Path, default=ROOT / 'docs/perf/x17/history.jsonl')
    b.add_argument('--scoreboard', type=Path, default=ROOT / 'docs/perf/SCOREBOARD.md')
    b.add_argument('--alerts', type=Path)
    b.add_argument('--record', action='store_true')
    a = p.parse_args(argv)
    if a.cmd in ('sexos', 'linux'):
        text = a.log.read_text(errors='replace')
        r = parse_sexos(text) if a.cmd == 'sexos' else parse_linux(text)
        r['when'], r['image'] = a.when, a.image
        print(json.dumps(r, indent=1))
        return 0
    sexos = json.loads(a.sexos.read_text())
    linux = json.loads(a.linux.read_text()) if a.linux and a.linux.exists() else None
    # SexOS memory in use needs the installed RAM: Linux's MemTotal on the same laptop.
    if 'mem_used_mib' not in sexos['metrics'] and linux and sexos.get('extra', {}).get('free_mib') is not None \
            and linux.get('extra', {}).get('mem_total_mib'):
        sexos['metrics']['mem_used_mib'] = linux['extra']['mem_total_mib'] - sexos['extra']['free_mib']
    history = [json.loads(x) for x in a.history.read_text().splitlines() if x.strip()] if a.history.exists() else []
    found = regressions(sexos['metrics'], history, extra=sexos.get('extra'))
    doc = a.scoreboard.read_text() if a.scoreboard.exists() else '# SexOS vs Linux Scoreboard\n'
    a.scoreboard.write_text(splice(doc, table(sexos, linux, sexos.get('when') or '?', sexos.get('image') or '?')))
    if a.record:
        a.history.parent.mkdir(parents=True, exist_ok=True)
        with a.history.open('a') as f:
            f.write(json.dumps({k: sexos.get(k) for k in ('when', 'image', 'metrics', 'extra')}) + '\n')
    if a.alerts:
        lines = [f'# x17 scoreboard regressions, {sexos.get("when")} ({sexos.get("image")})', '']
        if _is_boot_menu_dwell(sexos.get('extra')):
            fw = sexos.get('extra', {}).get('firmware_ms')
            lines += [
                f'> Note: `boot_ms` excluded from regression alerts due to boot-menu dwell '
                f'(firmware_ms={fw}). `boot_os_ms` remains gated at 10%.',
                '',
            ]
        lines += [f'- **{r["label"]}** {fmt(r["now"])} {r["unit"]} vs {fmt(r["base"])} (median of last runs), '
                  f'{r["worse_pct"]}% worse. Owner: {r["owner"]}.' for r in found] or ['None.']
        a.alerts.write_text('\n'.join(lines) + '\n')
    print(f'{len(found)} regression(s)' + ''.join(f'\n  {r["key"]}: {r["worse_pct"]}% worse ({r["owner"]})' for r in found))
    return 0


if __name__ == '__main__':
    sys.exit(main())
