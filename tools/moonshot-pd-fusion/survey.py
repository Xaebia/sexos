#!/usr/bin/env python3
"""Moonshot #11 — PD-fusion candidate survey (host-side, stdlib only).

Reads the checked-out tree and answers three questions with numbers:

  1. What is the BOOT capability graph?        (crates/sex-pdx/src/boot_routes.rs)
  2. Which pairs have the largest *source* call surface?
                                                  (pdx_call*(SLOT_X, ...) sites)
  3. What did the four recorded x17 boots show?  (budgeted serial logs, if given)
     The logs are NOT a call census: most hot logs have a per-boot line budget.
     The survey separates *exact* (unbudgeted) evidence from *sampled* evidence.

Plus one derived prediction used by the fusion probe:
  the spindle->sexfiles 0x4B history load spends exactly
      1 OPEN_LOAD + 1 STAT + ceil(3085/4) READ + 1 CLOSE = 775
  synchronous round trips to move a 3,085 byte history across the boundary.

Usage:
  python3 tools/moonshot-pd-fusion/survey.py
  python3 tools/moonshot-pd-fusion/survey.py --log ../../sexwork/x17-logs-tmp/v525-boot.log \
      --log ../../sexwork/x17-logs-out/v533-boot.log --json /tmp/survey.json
  python3 tools/moonshot-pd-fusion/survey.py --snapshot tools/moonshot-pd-fusion/evidence-2026-12-18_19.json
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# BOOT route table
# --------------------------------------------------------------------------- #

SVC_NAMES = {}


def _split_args(text, start):
    """Return the comma separated top-level args of the call whose '(' is at start-1."""
    depth = 0
    args = []
    cur = []
    i = start
    in_str = False
    while i < len(text):
        c = text[i]
        if in_str:
            cur.append(c)
            if c == "\\":
                cur.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            if depth == 0:
                args.append("".join(cur).strip())
                return args, i + 1
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    raise ValueError("unterminated call")


def parse_routes(root):
    """Parse the five static Route arrays and the close() helper calls."""
    path = Path(root) / "crates/sex-pdx/src/boot_routes.rs"
    text = path.read_text()
    out = []
    for m in re.finditer(r"pub static (\w+): \[Route; (\d+)\] = \[(.*?)\];", text, re.S):
        array, declared, body = m.group(1), int(m.group(2)), m.group(3)
        entries = []
        i = 0
        while i < len(body):
            if body.startswith("route(", i):
                args, end = _split_args(body, i + len("route("))
                if len(args) != 5:
                    raise ValueError("route() arg count %d at %d: %r" % (len(args), i, args))
                to, _slot, name, target, flags = args
                tail_end = None
                nxt = re.search(r"\b(?:route|close)\(", body[end:])
                tail = body[end:end + nxt.start()] if nxt else body[end:]
                target = target.strip()
                ring = ".ring()" in tail
                needs_m = re.search(r"\.needs\(&\[(.*?)\]\)", tail, re.S)
                needs = [x.strip() for x in needs_m.group(1).split(",") if x.strip()] if needs_m else []
                if ring:
                    target = "InputRing"
                if target.startswith("Target::Domain("):
                    target = target[len("Target::Domain("):-1].strip()
                flagset = {f for f in ("OPT", "ALT", "QUIET", "FRESH") if re.search(r"\b%s\b" % f, flags)}
                entries.append(dict(array=array, caller=to.strip(), slot=_slot.strip(), name=name,
                                    target=target.strip(), flags=sorted(flagset), needs=needs,
                                    ring=ring))
                i = end
            elif body.startswith("close(", i):
                args, end = _split_args(body, i + len("close("))
                entries.append(dict(array=array, caller="Shell", slot=None, name="",
                                    target=args[1].strip(), flags=["QUIET", "FRESH"], needs=[],
                                    ring=False, close_index=int(args[0])))
                i = end
            else:
                i += 1
        if len(entries) != declared:
            raise AssertionError("%s: declared %d routes, parsed %d" % (array, declared, len(entries)))
        out.extend(entries)

    # Resolve close() slots from app_lifecycle.rs.
    al = (Path(root) / "crates/sex-pdx/src/app_lifecycle.rs").read_text()
    m = re.search(r"pub const CLOSE_SLOTS[^=]*=\s*\[([^\]]*)\]", al)
    close_slots = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
    for e in out:
        if "close_index" in e:
            e["slot"] = "CLOSE_SLOTS[%d]=%d" % (e["close_index"], close_slots[e["close_index"]])

    # Svc enum -> domain id
    m = re.search(r"pub enum Svc \{(.*?)\n\}", text, re.S)
    svc = {name: int(num) for name, num in re.findall(r"(\w+)\s*=\s*(\d+)", m.group(1))}
    for e in out:
        e["caller_id"] = svc.get(e["caller"], 0)
        e["target_id"] = svc.get(e["target"], 0) if not e["ring"] else 0
    return out, svc


# --------------------------------------------------------------------------- #
# Static call-site census
# --------------------------------------------------------------------------- #

# Direct pdx_call*(<first arg>, ...) first args that name a fixed target.
# The numbers are the fixed slot conventions in crates/sex-pdx/src/lib.rs:520+.
SLOT_CONST_TARGET = {
    "SLOT_STORAGE": "sexfiles",
    "SLOT_SEXT": "sext",
    "SLOT_INPUT": "sexinput",
    "SLOT_DISPLAY": "sexdisplay",
    "SLOT_SHELL": "silk-shell",
    "SLOT_SILKBAR": "silkbar",
    "SLOT_USB_HOST": "sexusb",
    "SLOT_SEXSTORE": "sexstore",
    "SLOT_QUIL": "quil",
    "SLOT_BELL": "sexbell",
    "SLOT_LINEN": "linen",
    "SLOT_SPINDLE": "spindle",
    "SLOT_BLOCK": "sexdrive",
    "SLOT_NET": "sexnet",
    "SLOT_USB_INPUT": "sexinput",
    "SLOT_SHELL_INPUT_READY": "sexinput",
    "SHELL_ROUTE_SLOT": "sexfiles",
    "NET_SLOT": "sexnet",
    "ROUTE_SLOT": "sexinput",
}
# Namespaces whose own slot constants point at a different service.
UNMAPPED_OK = {"SLOT", "slot", "route", "slot: u64", "0"}

CALL_RE = re.compile(r"pdx_call(?:_wait|_checked|_recv)?\s*\(\s*([^,()]+?)\s*,")


def _crate_of(path):
    p = path.parts
    if len(p) >= 2 and p[0] in ("servers", "apps", "crates"):
        return p[0] + "/" + p[1]
    return p[0] if p else "?"


def callsite_census(root):
    root = Path(root)
    files = []
    for sub in ("servers", "apps"):
        files += sorted((root / sub).rglob("*.rs"))
    by_pair = collections.Counter()
    by_target = collections.Counter()
    unknown = collections.Counter()
    total = 0
    for f in files:
        if "/tests/" in str(f) or f.name.endswith("_tests.rs"):
            continue
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        caller = _crate_of(f.relative_to(root))
        # Full-text scan: a call site's first argument is often on the next line
        # (e.g. servers/silkbar/src/main.rs:40-41).  (Comments are not stripped;
        # a call site inside a comment or a string would be counted too.  This is
        # a source metric, not a live count.)
        for m in CALL_RE.finditer(text):
            total += 1
            arg = m.group(1).strip()
            base = arg.split("::")[-1]
            tgt = SLOT_CONST_TARGET.get(base)
            if tgt is None:
                unknown[base] += 1
                continue
            by_pair[(caller, tgt)] += 1
            by_target[tgt] += 1
    return dict(total=total, by_pair=by_pair, by_target=by_target, unknown=unknown)


# --------------------------------------------------------------------------- #
# Boot-log evidence (budgeted: NOT a call census)
# --------------------------------------------------------------------------- #

LOG_FAMILIES = {
    "grant_lines": re.compile(r"^\[bootgraph\.cap\.grant"),
    "app_routes": re.compile(r"^\[boot\.app\.route\]"),
    "close_routes": re.compile(r"^\[boot\.app\.close\.route\]"),
    "defer_stash": re.compile(r"^\[sexfiles\.defer\.stash\] type=(\S+) caller=(\d+)"),
    "route_recv": re.compile(r"^\[sexfiles\.route\.recv\] type=(\S+) caller=(\d+)"),
    "diskfs_call": re.compile(r"^\[sexfiles\.diskfs\.call\] slot=\d+ opcode=(\S+)"),
    "nvme_submit": re.compile(r"^\[sexdrive\.nvme\.submit\.detail\]"),
    "silk_update": re.compile(r"^\[silk\.de\.update\.recv\]"),
    "render_budget": re.compile(r"^\[sexdisplay\.render\.budget\] drained=(\d+)"),
    "display_stats": re.compile(r"^\[display\.run\.stats\] (.*)$"),
    "history_recovered": re.compile(r"^\[files\.history\.recovered\] .*bytes=(\d+)"),
    "history_loaded": re.compile(r"^\[spindle\.history\.loaded\] entries=(\d+)"),
    "history_open": re.compile(r"^\[files\.history\.open\]"),
    "gate_ping": re.compile(r"^\[gate\.ping\] ok=(\d) bound=(\d)(?: unavailable=\d status=\S+)?(?: round_trip_ticks=(\d+))?"),
    "ipc_xcore": re.compile(r"^\[ipc\.xcore\]"),
    "boot_start": re.compile(r"^init: Found \d+ Limine modules"),
}


def parse_log(path):
    counters = collections.Counter()
    by_caller_type = collections.Counter()
    by_type = collections.Counter()
    diskfs_ops = collections.Counter()
    render_drained = 0
    render_budget_lines = 0
    display_stats = None
    history_bytes = None
    history_entries = None
    gate_ticks = []
    ips = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        for name, rx in LOG_FAMILIES.items():
            m = rx.match(line)
            if not m:
                continue
            counters[name] += 1
            if name == "defer_stash":
                by_caller_type[(m.group(2), m.group(1))] += 1
            elif name == "route_recv":
                by_type[(m.group(1), m.group(2))] += 1
            elif name == "diskfs_call":
                diskfs_ops[m.group(1)] += 1
            elif name == "render_budget":
                render_drained += int(m.group(1))
                render_budget_lines += 1
            elif name == "display_stats":
                display_stats = m.group(1)
            elif name == "history_recovered":
                history_bytes = int(m.group(1))
            elif name == "history_loaded":
                history_entries = int(m.group(1))
            elif name == "gate_ping" and m.group(3):
                gate_ticks.append(int(m.group(3)))
            elif name == "ipc_xcore":
                kv = dict(re.findall(r"(\w+)=(\d+)", line))
                ips.append(kv)
            break

    distinct_edges = set()
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("[bootgraph.cap.grant") and "ok=1" in line:
            m = re.search(r"to=(\d+) slot=(\S+) target=(\S+)", line)
            if m:
                distinct_edges.add(("grant", m.group(1), m.group(2), m.group(3)))
        m = re.match(r"\[boot\.app\.route\] target=(\d+) slot=(\d+) service=(\d+)", line)
        if m:
            distinct_edges.add(("app",) + m.groups())
        m = re.match(r"\[boot\.app\.close\.route\] holder=(\d+) target=(\d+) slot=(\d+)", line)
        if m:
            distinct_edges.add(("close",) + m.groups())
        m = re.search(r"\[slot\.net\.grant\.browser\.ok\] slot=(\d+) kaleido_pd=(\d+)", line)
        if m:
            distinct_edges.add(("net",) + m.groups())

    return dict(
        counters=dict(counters),
        defer_by_caller_type={"%s:%s" % k: v for k, v in sorted(by_caller_type.items())},
        route_recv_by_type={"%s:caller=%s" % k: v for k, v in sorted(by_type.items())},
        diskfs_ops=dict(diskfs_ops),
        render_drained_sum=render_drained,
        render_budget_lines=render_budget_lines,
        display_stats=display_stats,
        history_bytes=history_bytes,
        history_entries=history_entries,
        gate_ticks=gate_ticks,
        ipc_xcore_lines=ips,
        distinct_edges=sorted([list(e) for e in distinct_edges]),
        distinct_edge_count=len(distinct_edges),
    )


def history_prediction(history_bytes):
    """spindle_history client (apps/spindle/src/history_persistence.rs step_at):
    OPEN_LOAD, STAT, READ min(4, remaining) bytes per round trip, CLOSE.
    """
    reads = math.ceil(history_bytes / 4)
    return {"open_load": 1, "stat": 1, "read": reads, "close": 1,
            "total": 2 + reads + 1}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def build_report(root, logs):
    routes, svc = parse_routes(root)
    cen = callsite_census(root)
    report = {
        "baseline": "73acfafcb6a5dd554e1c59cd64e7dfa9647b241b",
        "route_definitions": len(routes),
        "route_arrays": dict(collections.Counter(r["array"] for r in routes)),
        "route_optional": sum("OPT" in r["flags"] for r in routes),
        "route_with_needs": sum(bool(r["needs"]) for r in routes),
        "route_ring": sum(r["ring"] for r in routes),
        "route_unique_domain_pairs": len({(r["caller"], r["target"]) for r in routes if not r["ring"]}),
        "callsite_total": cen["total"],
        "callsite_by_pair": {"%s -> %s" % k: v for k, v in cen["by_pair"].most_common()},
        "callsite_by_target": dict(cen["by_target"].most_common()),
        "callsite_unmapped": dict(cen["unknown"].most_common(12)),
        "logs": {},
    }
    for name, path in logs:
        le = parse_log(path)
        le["file"] = name
        hb = le["history_bytes"]
        if hb:
            le["history_prediction"] = history_prediction(hb)
        report["logs"][name] = le
    return report, routes, svc, cen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--log", action="append", default=[], help="boot log path (repeatable)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--snapshot", default=None, help="write a small distilled evidence json")
    a = ap.parse_args(argv)

    logs = [(Path(p).name, p) for p in a.log]
    rep, routes, svc, cen = build_report(a.root, logs)

    print("routes: %d definitions in %s" % (rep["route_definitions"], rep["route_arrays"]))
    print("        optional=%d needs=%d ring=%d distinct caller->target pairs=%d" % (
        rep["route_optional"], rep["route_with_needs"], rep["route_ring"],
        rep["route_unique_domain_pairs"]))
    print("callsites: %d pdx_call* sites in servers/+apps/ (direct fixed-slot first args)" % rep["callsite_total"])
    print("        by target:", rep["callsite_by_target"])
    print("        top pairs:")
    for k, v in list(rep["callsite_by_pair"].items())[:15]:
        print("          %4d  %s" % (v, k))
    for name, le in rep["logs"].items():
        print("log %s: edges=%d defer=%s route_recv=%s diskfs=%s silk_update=%s history=%s entries=%s" % (
            name, le["distinct_edge_count"], le["counters"].get("defer_stash"),
            le["counters"].get("route_recv"), le["counters"].get("diskfs_call"),
            le["counters"].get("silk_update"), le["history_bytes"], le["history_entries"]))
        if "history_prediction" in le:
            print("      history prediction:", le["history_prediction"])
        if le["gate_ticks"]:
            print("      gate.ping ticks:", le["gate_ticks"])

    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
        print("wrote", a.json)
    if a.snapshot:
        snap = {k: rep[k] for k in ("route_definitions", "route_arrays", "route_optional",
                                    "route_with_needs", "route_ring", "route_unique_domain_pairs",
                                    "callsite_total", "callsite_by_pair", "callsite_by_target")}
        snap["logs"] = rep["logs"]
        Path(a.snapshot).write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
        print("wrote", a.snapshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
