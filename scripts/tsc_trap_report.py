#!/usr/bin/env python3
"""Check the lab TSC-trap serial log against the host-computed oracle model.

A PASS means the log proves only that ring-3 RDTSC/RDTSCP went through the
CR4.TSD #GP handler, consumed the deterministic oracle sequence and that the
fixture's outputs/hash agree.  It is not a claim about RDRAND/RDSEED.
"""
from __future__ import annotations

import argparse
import re
import sys

BASE_DEFAULT = 0x5345585400001000
FNV_INIT = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


def fnv_u64(h: int, x: int) -> int:
    for b in x.to_bytes(8, "little"):
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


_REC = re.compile(r"\[recorder\.tsc\] ordinal=(\d+) instruction=(rdtsc|rdtscp) "
                  r"value=0x([0-9a-fA-F]+) rip=0x([0-9a-fA-F]+) journal_next=(\d+)")
_TSD = re.compile(r"\[recorder\.tsd\] enabled=1\b.*\boracle_base=0x([0-9a-fA-F]+)")
_CALL = re.compile(r"\[timeprobe\] call=(\d+) op=(rdtsc|rdtscp) value=0x([0-9a-fA-F]+)"
                   r"(?: aux=0x([0-9a-fA-F]+))?")
_DIGEST = re.compile(r"\[timeprobe\] digest=0x([0-9a-fA-F]+)")


def model(lines: list[str]) -> tuple[bool, list[str]]:
    """Return (pass, detail lines).  Pure function so host tests can call it."""
    errors: list[str] = []
    base = BASE_DEFAULT
    tsd_seen = False
    events: list[dict] = []
    calls: list[tuple[int, str, int, int | None]] = []
    digest: int | None = None
    complete = False
    for line in lines:
        m = _TSD.search(line)
        if m:
            tsd_seen = True
            base = int(m.group(1), 16)
        m = _REC.search(line)
        if m:
            events.append({"ordinal": int(m.group(1)), "op": m.group(2),
                           "value": int(m.group(3), 16), "rip": int(m.group(4), 16),
                           "journal_next": int(m.group(5))})
        m = _CALL.search(line)
        if m:
            calls.append((int(m.group(1)), m.group(2), int(m.group(3), 16),
                          int(m.group(4), 16) if m.group(4) else None))
        m = _DIGEST.search(line)
        if m:
            digest = int(m.group(1), 16)
        if "[timeprobe] complete" in line:
            complete = True

    if not tsd_seen:
        errors.append("no [recorder.tsd] enabled=1 line (feature not active)")
    if not events:
        errors.append("no [recorder.tsc] trap events")
    for i, e in enumerate(events):
        if i and e["ordinal"] != events[i - 1]["ordinal"] + 1:
            errors.append(f"non-contiguous trap ordinal at event {i}: {e['ordinal']}")
        want = (base + e["ordinal"]) & 0xFFFFFFFFFFFFFFFF
        if e["value"] != want:
            errors.append(f"trap ordinal {e['ordinal']}: value {e['value']:#x} != {want:#x}")
        if e["journal_next"] != e["ordinal"] + 1:
            errors.append(f"trap ordinal {e['ordinal']}: journal_next wrong")
        if e["op"] == "rdtsc" and e["value"] >> 32 != base >> 32:
            errors.append(f"trap ordinal {e['ordinal']}: oracle high dword mismatch")

    if [c[0] for c in calls if c[0] < 4] != [0, 1, 2, 3] or len(calls) != 4:
        errors.append("expected one timeprobe run with calls 0..3")
    if len({c[1] for c in calls}) and [c[1] for c in calls] != ["rdtsc", "rdtsc", "rdtscp", "rdtsc"]:
        errors.append(f"unexpected call ops {[c[1] for c in calls]}")
    if len(calls) == 4 and calls[2][3] != 0:
        errors.append(f"RDTSCP AUX is {calls[2][3]!r}, expected 0 (oracle does not trap AUX)")
    for call in calls[:4]:
        if not any(e["value"] == call[2] for e in events):
            errors.append(f"call {call[0]} printed {call[2]:#x} but no trap event matched")
    if len(calls) == 4 and digest is not None:
        h = FNV_INIT
        for call in calls[:4]:
            h = fnv_u64(h, call[2])
        if h != digest:
            errors.append(f"fixture digest {digest:#x} != host model {h:#x}")
    elif digest is None:
        errors.append("no [timeprobe] digest line")
    if not complete:
        errors.append("no [timeprobe] complete line")
    if not any("direct_entropy" in line and "trapped=0" in line for line in lines):
        errors.append("missing the explicit UNCOVERED direct-entropy line")

    details = (f"base={base:#x} trap_events={len(events)} calls={len(calls)} "
               f"last_ordinal={events[-1]['ordinal'] if events else '-'} "
               f"tsd={int(tsd_seen)} complete={int(complete)}")
    return (not errors), [details] + errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", nargs="?", help="serial log saved from the lab image")
    ap.add_argument("--self-test", action="store_true", help="ignore log; run the built-in model")
    args = ap.parse_args(argv)
    if args.self_test:
        base = BASE_DEFAULT
        t = [base + i for i in range(4)]
        h = FNV_INIT
        for x in t:
            h = fnv_u64(h, x)
        lines = [
            f"[recorder.tsd] enabled=1 cr4=0x0 oracle_base={base:#x}",
            *[f"[recorder.tsc] ordinal={i} instruction={'rdtscp' if i == 2 else 'rdtsc'} "
              f"value={t[i]:#x} rip=0x400000 journal_next={i + 1}" for i in range(4)],
            f"[timeprobe] call=0 op=rdtsc value={t[0]:#018x}",
            f"[timeprobe] call=1 op=rdtsc value={t[1]:#018x}",
            f"[timeprobe] call=2 op=rdtscp value={t[2]:#018x} aux=0x00000000",
            f"[timeprobe] call=3 op=rdtsc value={t[3]:#018x}",
            "[timeprobe] direct_entropy ok=1 value=0x1234 trapped=0 (UNCOVERED)",
            f"[timeprobe] digest={h:#018x}", "[timeprobe] complete",
        ]
        ok, detail = model(lines)
        print(("PASS " if ok else "FAIL ") + " | ".join(detail))
        return 0 if ok else 1
    if args.log is None:
        ap.error("log is required unless --self-test")
    with open(args.log, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    ok, detail = model(lines)
    print(("PASS " if ok else "FAIL ") + " | ".join(detail))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
