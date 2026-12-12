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
A line shown twice (an echoed log) is taken once. A lost line (a gap in s=) is an error: a trace with a hole would replay as a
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


def unwrap(text):
    """Spindle's screen wraps long lines at a space and indents the rest; a
    trace line that does not end in its closing quote takes the indented lines
    after it back, joined with that space."""
    out = []
    for line in text.splitlines():
        if out and line.startswith("  ") and LINE.search(out[-1]) and not out[-1].rstrip().endswith('"'):
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return out


def collect(text, names=None):
    """{name: {"meta": {k: v}, "events": [str], "dropped": int}} from log text."""
    out, nxt, lines = {}, {}, {}
    for n, line in enumerate(unwrap(text), 1):
        m = LINE.search(line)
        if not m:
            continue
        name, rest = m.group(1), m.group(2)
        if names and name not in names:
            continue
        t = out.setdefault(name, {"meta": {}, "events": [], "dropped": 0})
        if rest.startswith("end="):
            d = re.search(r"\bdropped=(\d+)", rest)
            t["dropped"] = int(d.group(1)) if d else 0
            continue
        if not rest.rstrip().endswith('"'):
            # Cut or wrapped (a screen echo of the log): never a whole line.
            continue
        s = re.match(r"s=(\d+) e=\"?(.*?)\"?$", rest.rstrip())
        if not s:
            raise TraceError(f"line {n}: [trace.{name}] without s= and e=")
        seq = int(s.group(1))
        seen = lines.setdefault(name, [])
        # A log that shows the same lines twice (a `hw` query echoing the boot
        # log) repeats a line already taken: skip it.
        # Spindle cuts echoed lines at the screen width, so an echo of a line
        # already taken (s below the next one, not a restart at 0) is skipped.
        if 0 < seq < nxt.get(name, 0) or (seq == 0 and seen and seen[0] == rest):
            continue
        if seq == 0 and nxt.get(name, 0) != 0:
            t = out[name] = {"meta": {}, "events": [], "dropped": 0}
            nxt[name] = 0
            seen.clear()
        want = nxt.get(name, 0)
        if seq != want:
            raise TraceError(f"line {n}: trace.{name} s={seq} came after s={want - 1}; {seq - want} line(s) lost")
        nxt[name] = want + 1
        seen.append(rest)
        for ev in s.group(2).split(";"):
            ev = ev.strip()
            if not ev:
                continue
            if ev.startswith("@ "):
                k, _, v = ev[2:].partition(" ")
                t["meta"][k] = v
                continue
            w = ev.split()
            if w[0] in ("d", "d+"):
                # A wrapped hex blob comes back with a space in it.
                ev = f"{w[0]} {w[1]} {''.join(w[2:])}"
            elif w[0] != "m":
                ev = " ".join(w)
            if ev.startswith("d+ "):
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
        traces = collect(text, a.name)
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
