#!/usr/bin/env python3
"""W3/N1: classify the quiet-sleep wake source in sexnet's ``[sexnet.irq.wait]`` summaries.

Input is one or more x17 serial logs. The script picks the highest-``n`` summary
per file (the cumulative quiet-sleep probe) and checks its identities before it
prints a verdict. It does not prove an IRQ is from the NIC; sexnet owns only the
NIC and its quiet path calls ``device::irq_take`` for that slot.

Thresholds (pre-registered for the W3 probe):
  n >= 64 and irq_early > 0             -> IRQ_WAKES_SEEN
  n >= 64, irq_early == 0, timer*2 > n  -> NO_IRQ_TIMER_DOMINATED
  n >= 64, irq_early == 0, other*2 > n  -> NO_IRQ_EARLY_OTHER_DOMINATED
  n >= 64, irq_early == 0, otherwise    -> NO_IRQ_MIXED
  n < 64 or no summary                 -> INCONCLUSIVE
  broken identities                    -> INVALID
"""
import argparse
import re
import sys
from pathlib import Path

LINE = re.compile(r"\[sexnet\.irq\.wait\] phase=summary (.*)$")
FIELDS = (
    "n", "irq_early", "irq_late", "timer", "other", "sum", "min", "max",
    "bits_or", "last_bits", "quiet_ticks",
)


def parse_file(path):
    best = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        kv = dict(t.split("=", 1) for t in m.group(1).split() if "=" in t)
        try:
            rec = {k: int(kv[k]) for k in FIELDS}
        except (KeyError, ValueError):
            continue
        rec["why"] = kv.get("why", "?")
        if best is None or rec["n"] >= best["n"]:
            best = rec
    return best


def problems(rec):
    bad = []
    total = rec["irq_early"] + rec["irq_late"] + rec["timer"] + rec["other"]
    if rec["n"] != total:
        bad.append(f"n={rec['n']} != classified={total}")
    if rec["n"] <= 0:
        bad.append("n must be positive")
    if not (rec["min"] <= rec["max"]):
        bad.append("min > max")
    if rec["n"] and rec["sum"] < rec["n"] * rec["min"]:
        bad.append("sum < n*min")
    if rec["n"] and rec["sum"] > rec["n"] * rec["max"]:
        bad.append("sum > n*max")
    if rec["quiet_ticks"] <= 0:
        bad.append("quiet_ticks not positive")
    return bad


def decide(rec):
    bad = problems(rec)
    if bad:
        return "INVALID", bad
    if rec["n"] < 64:
        return "INCONCLUSIVE", ["n < 64"]
    if rec["irq_early"] > 0:
        return "IRQ_WAKES_SEEN", []
    if rec["timer"] * 2 > rec["n"]:
        return "NO_IRQ_TIMER_DOMINATED", []
    if rec["other"] * 2 > rec["n"]:
        return "NO_IRQ_EARLY_OTHER_DOMINATED", []
    return "NO_IRQ_MIXED", []


def show(name, rec):
    if rec is None:
        print(f"{name}: no [sexnet.irq.wait] summary")
        return "INCONCLUSIVE", None
    v, why = decide(rec)
    pct = lambda n: (100.0 * n / rec["n"]) if rec["n"] else 0.0
    print(
        f"{name}: why={rec['why']} n={rec['n']} irq_early={rec['irq_early']} "
        f"irq_late={rec['irq_late']} timer={rec['timer']} other={rec['other']} "
        f"ticks sum={rec['sum']} min={rec['min']} max={rec['max']} "
        f"class%=irq_early:{pct(rec['irq_early']):.1f} timer:{pct(rec['timer']):.1f} "
        f"other:{pct(rec['other']):.1f} -> {v}"
        + (f" ({'; '.join(why)})" if why else "")
    )
    return v, rec


def self_test():
    def rec(**kw):
        r = dict(n=64, irq_early=0, irq_late=0, timer=64, other=0, sum=640,
                 min=10, max=10, bits_or=0, last_bits=0, quiet_ticks=10, why="every64")
        r.update(kw)
        return r
    assert decide(rec())[0] == "NO_IRQ_TIMER_DOMINATED"
    assert decide(rec(irq_early=1, timer=63, sum=639, min=9, max=10))[0] == "IRQ_WAKES_SEEN"
    assert decide(rec(timer=0, other=64, sum=64, min=1, max=9))[0] == "NO_IRQ_EARLY_OTHER_DOMINATED"
    assert decide(rec(n=63, timer=63, sum=630))[0] == "INCONCLUSIVE"
    assert decide(rec(other=1, timer=63, sum=631, min=1, max=10))[0] == "NO_IRQ_TIMER_DOMINATED"
    assert decide(rec(irq_early=1, timer=63, sum=639, min=9, max=10))[0] == "IRQ_WAKES_SEEN"
    assert decide(rec(n=65, timer=65))[0] == "INVALID"
    assert decide(rec(n=64, sum=100, min=10, max=10))[0] == "INVALID"
    assert decide(rec(n=64, timer=32, other=32, sum=320, min=5, max=10))[0] == "NO_IRQ_MIXED"
    # Parser picks the highest-n independent summary and ignores malformed lines.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "boot.log"
        p.write_text(
            "[sexnet.irq.wait] phase=summary why=first n=2 irq_early=0 irq_late=0 timer=2 other=0 sum=20 min=10 max=10 bits_or=0 last_bits=0 quiet_ticks=10\n"
            "[sexnet.irq.wait] phase=summary why=every64 n=64 irq_early=3 irq_late=0 timer=61 other=0 sum=610 min=5 max=10 bits_or=1 last_bits=0 quiet_ticks=10\n"
            "garbage\n"
        )
        assert parse_file(p)["n"] == 64
    print("sexnet-irq-wait-report self-test: PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*", help="x17 serial log(s), one boot each")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.logs:
        ap.error("give at least one log (or --self-test)")
    verdicts = [show(str(p), parse_file(p))[0] for p in a.logs]
    if "IRQ_WAKES_SEEN" in verdicts:
        print("VERDICT IRQ_WAKES_SEEN")
        return 0
    if verdicts and all(v.startswith("NO_IRQ_") for v in verdicts):
        print("VERDICT NO_IRQ_WAKE_SEEN")
        return 0
    print("VERDICT " + ("INVALID" if "INVALID" in verdicts else "INCONCLUSIVE"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
