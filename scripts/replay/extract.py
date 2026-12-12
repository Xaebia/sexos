#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""File hardware traces from a machine's log (docs/sdk/HARDWARE_REPLAY.md).

A driver service with tracing on sends `[trace.NAME] s=N e="..."` record lines
(crates/harness/src/trace.rs). This collects them from a Tether log, a
`hw save` report or any serial capture and writes one trace file per driver:

    python3 scripts/replay/extract.py LOG... --machine x17r1 [--label boot1] [--name wifi]
    python3 scripts/replay/extract.py LOG --list

Files land in hw-reports/traces/<machine>/<name>-<date>[-<label>].trace, where
NAME's underscores become dashes (trace.intel_display -> intel-display-...).
A lost line (a gap in s=) is an error: a trace with a hole would replay as a
different device. When a driver restarted (s=0 again) the newest whole session
is kept. Same reading rules as harness::replay::Trace::from_log.
"""
import argparse
import datetime
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LINE = re.compile(r"\[trace\.([a-z0-9_.]+)\] (.*)$")


class TraceError(Exception):
    pass


def collect(text):
    """{name: {"meta": {k: v}, "events": [str], "dropped": int}} from log text."""
    out, nxt = {}, {}
    for n, line in enumerate(text.splitlines(), 1):
        m = LINE.search(line)
        if not m:
            continue
        name, rest = m.group(1), m.group(2)
        t = out.setdefault(name, {"meta": {}, "events": [], "dropped": 0})
        if rest.startswith("end="):
            d = re.search(r"\bdropped=(\d+)", rest)
            t["dropped"] = int(d.group(1)) if d else 0
            continue
        s = re.match(r"s=(\d+) e=\"?(.*?)\"?$", rest)
        if not s:
            raise TraceError(f"line {n}: [trace.{name}] without s= and e=")
        seq = int(s.group(1))
        if seq == 0 and nxt.get(name, 0) != 0:
            t = out[name] = {"meta": {}, "events": [], "dropped": 0}
            nxt[name] = 0
        want = nxt.get(name, 0)
        if seq != want:
            raise TraceError(f"line {n}: trace.{name} s={seq} came after s={want - 1}; {seq - want} line(s) lost")
        nxt[name] = want + 1
        for ev in s.group(2).split(";"):
            if not ev:
                continue
            if ev.startswith("@ "):
                k, _, v = ev[2:].partition(" ")
                t["meta"][k] = v
            elif ev.startswith("d+ "):
                _, off, data = ev.split(" ")
                if not t["events"] or not t["events"][-1].startswith("d "):
                    raise TraceError(f"line {n}: d+ without the d it continues")
                _, start, have = t["events"][-1].split(" ")
                if int(start, 16) + len(have) // 2 != int(off, 16):
                    raise TraceError(f"line {n}: d+ at {off} does not continue d at {start}")
                t["events"][-1] = f"d {start} {have}{data}"
            else:
                t["events"].append(ev)
    return out


def render(t):
    lines = ["# harness-trace 1"]
    meta = dict(t["meta"])
    if t.get("dropped"):
        meta["dropped"] = str(t["dropped"])
    lines += [f"@ {k} {v}" for k, v in sorted(meta.items())]
    lines += t["events"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=pathlib.Path)
    ap.add_argument("--machine", help="hw-reports machine folder (x17r1, a14)")
    ap.add_argument("--name", action="append", help="only these drivers (repeatable)")
    ap.add_argument("--label", help="added to the file name (boot1, after-pr-1180)")
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "hw-reports" / "traces")
    ap.add_argument("--list", action="store_true", help="show the traces in the logs, write nothing")
    a = ap.parse_args(argv)
    text = "\n".join(p.read_text(errors="replace") for p in a.logs)
    try:
        traces = collect(text)
    except TraceError as e:
        print(f"[replay.extract] FAIL {e}", file=sys.stderr)
        return 1
    if a.name:
        traces = {k: v for k, v in traces.items() if k in a.name}
    if not traces:
        print("[replay.extract] no [trace.*] lines found", file=sys.stderr)
        return 1
    for name, t in sorted(traces.items()):
        reads = sum(1 for e in t["events"] if e[:2] in ("r ", "c "))
        print(f"[replay.extract] trace={name} events={len(t['events'])} reads={reads} dropped={t['dropped']} meta={len(t['meta'])}")
        if a.list:
            continue
        if not a.machine:
            print("[replay.extract] FAIL --machine is needed to file a trace", file=sys.stderr)
            return 2
        stem = f"{name.replace('_', '-').replace('.', '-')}-{a.date}" + (f"-{a.label}" if a.label else "")
        out = a.out_dir / a.machine / f"{stem}.trace"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(t))
        print(f"[replay.extract] wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
