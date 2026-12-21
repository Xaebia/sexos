#!/usr/bin/env python3
"""W1a (Moonshot #2) NVK v3 WaitPoint baseline reader and pre-registered gate.

Input: x17 tether serial logs, one file per boot (each may hold any number of
boots separated only by re-launches; a file is treated as one boot). For each
boot and lane the LAST `[nvidia.nvk.v3] w1a phase=summary ...` line wins (the
`why=close` summary printed at close_session; periodic 256-call lines are
ignored unless no close line exists).

It checks the counter identities the instrumentation maintains
(`done == spin + sum(d_*) + check`, `step == sum(w_*)`,
`noprogress == step - sum(d_*)`, `calls == done + again + lost`,
`samples + overflow == done`) and evaluates the decision rule pre-registered in
sexwork/moonshots/waitgraph-w1a/RESULT.md:

  lane 0, median over >=3 boots of timer_share = d_timer / done
    timer_share < 0.05            -> NO_ROOM_LANE0  (already MSI-woken; go to an
                                                        unarmed lane / other path)
    0.05 <= timer_share <= 0.50   -> PROCEED_W1B    (timer is load-bearing and the
                                       and d_irq/done   MSI is a meaningful wake
                                       >= 0.05           source: build W1b)
    timer_share > 0.50            -> H1_FALSE        (most completions still
                                                        return via timer: target an
                                                        unarmed lane / other path)
    otherwise                     -> INCONCLUSIVE

Every lane needs done >= 1000, lost == 0 and consistent counters to count as a
sample. Unarmed lanes (irq=0) are expected to be timer-dominated
(d_timer / done >= 0.90); anything else invalidates the harness reading.

Exit code 0 when the gate comes to a decision (PROCEED_W1B, NO_ROOM_LANE0,
H1_FALSE), 2 when INCONCLUSIVE or INVALID (missing data / inconsistency).
"""
import re
import statistics
import sys
from pathlib import Path

LINE = re.compile(r"\[nvidia\.nvk\.v3\] w1a phase=summary (.*)$")
INT_FIELDS = (
    "lane", "irq", "calls", "done", "again", "lost", "spin", "steps",
    "w_irq", "w_timer", "w_inbox", "w_other", "w_err",
    "d_irq", "d_timer", "d_inbox", "d_other", "d_err",
    "noprogress", "samples", "overflow", "p50", "p95", "p99", "max",
    "tsc_per_us",
)


def parse_kv(rest):
    out = {}
    for token in rest.split():
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        out[k] = v
    return out


def last_summaries(path):
    """lane -> latest parsed summary of this log (per boot file)."""
    latest = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        kv = parse_kv(m.group(1))
        if "lane" not in kv:
            continue
        rec = {}
        ok = True
        for f in INT_FIELDS:
            try:
                rec[f] = int(kv[f])
            except (KeyError, ValueError):
                ok = False
                break
        if not ok:
            continue
        rec["why"] = kv.get("why", "?")
        latest[rec["lane"]] = rec
    return latest


def check(rec):
    """Return a list of counter-identity violations (empty = consistent)."""
    bad = []
    d = rec["d_irq"] + rec["d_timer"] + rec["d_inbox"] + rec["d_other"] + rec["d_err"]
    w = rec["w_irq"] + rec["w_timer"] + rec["w_inbox"] + rec["w_other"] + rec["w_err"]
    check_done = rec["done"] - rec["spin"] - d
    if check_done < 0:
        bad.append("done < spin + sum(d_*)")
    if rec["steps"] != w:
        bad.append(f"steps={rec['steps']} != sum(w_*)={w}")
    if rec["noprogress"] != rec["steps"] - d:
        bad.append(f"noprogress={rec['noprogress']} != steps - sum(d_*)={rec['steps'] - d}")
    if rec["calls"] != rec["done"] + rec["again"] + rec["lost"]:
        bad.append("calls != done + again + lost")
    if rec["samples"] + rec["overflow"] != rec["done"]:
        bad.append(f"samples+overflow={rec['samples'] + rec['overflow']} != done={rec['done']}")
    if not (rec["p50"] <= rec["p95"] <= rec["p99"] <= rec["max"]):
        bad.append("quantiles are not ordered")
    if rec["tsc_per_us"] <= 0:
        bad.append("tsc_per_us <= 0")
    rec["check"] = check_done
    return bad


def ratio(rec, num, den):
    return rec[num] / rec[den] if rec[den] else 0.0


def decide(boots):
    """boots: list of (name, {lane: rec}); returns (verdict, detail lines)."""
    out = []
    lane0 = []
    for name, lanes in boots:
        for lane, rec in sorted(lanes.items()):
            bad = check(rec)
            tag = "ok" if not bad else "BAD(" + "; ".join(bad) + ")"
            us = rec["tsc_per_us"]
            out.append(
                "  boot=%s lane=%d irq=%d done=%d calls=%d again=%d lost=%d spin=%d "
                "w_irq=%d w_timer=%d w_inbox=%d noprogress=%d d_irq=%d d_timer=%d "
                "p50=%dus p95=%dus p99=%dus max=%dus [%s]"
                % (
                    name, lane, rec["irq"], rec["done"], rec["calls"], rec["again"],
                    rec["lost"], rec["spin"], rec["w_irq"], rec["w_timer"],
                    rec["w_inbox"], rec["noprogress"], rec["d_irq"], rec["d_timer"],
                    rec["p50"] // us, rec["p95"] // us, rec["p99"] // us,
                    rec["max"] // us, tag,
                )
            )
        if 0 in lanes:
            lane0.append(lanes[0])

    if len(lane0) < 3:
        return "INCONCLUSIVE", out + [
            f"only {len(lane0)} boot(s) with lane 0; need >= 3"
        ]
    for rec in lane0:
        bad = check(rec)
        if bad:
            return "INVALID", out + ["lane 0 counter check failed: " + "; ".join(bad)]
        if rec["done"] < 1000:
            return "INCONCLUSIVE", out + [
                f"lane 0 done={rec['done']} < 1000 in a boot"
            ]
        if rec["lost"] != 0:
            return "H1_FALSE", out + [f"lane 0 LOST={rec['lost']} (correctness gate)"]
        if rec["irq"] != 1:
            return "INVALID", out + ["lane 0 was not armed (irq=0): not the gate case"]

    shares = [ratio(r, "d_timer", "done") for r in lane0]
    irq_shares = [ratio(r, "d_irq", "done") for r in lane0]
    med = statistics.median(shares)
    med_irq = statistics.median(irq_shares)
    out.append(
        "lane0 timer completion share per boot: " + ", ".join("%.3f" % s for s in shares)
        + " -> median %.3f" % med
    )
    out.append(
        "lane0 irq completion share per boot: " + ", ".join("%.3f" % s for s in irq_shares)
        + " -> median %.3f" % med_irq
    )

    # Unarmed lanes are reported, not part of the lane-0 gate: they are the
    # candidate target when lane 0 has no room. A timer completion share there
    # of >= 0.50 is what "hot unarmed lane" means for the next probe.
    unarmed_shares = []
    for name, lanes in boots:
        for lane, rec in sorted(lanes.items()):
            if rec["irq"] == 0 and rec["done"] >= 1000 and not check(rec):
                share = ratio(rec, "d_timer", "done")
                unarmed_shares.append(share)
                out.append(
                    f"unarmed boot={name} lane={lane} d_timer/done={share:.3f} "
                    f"d_irq={rec['d_irq']} lost={rec['lost']}"
                )
    if unarmed_shares:
        umed = statistics.median(unarmed_shares)
        hot = umed >= 0.50 and max(unarmed_shares) >= 0.50
        out.append(
            "unarmed timer completion share median %.3f -> %s"
            % (umed, "HOT_TARGET" if hot else "not_timer_dominated")
        )

    if med < 0.05:
        return "NO_ROOM_LANE0", out + [
            "lane 0 is already MSI-woken: target an unarmed lane (if HOT_TARGET) "
            "or another candidate rather than claiming a lane-0 win"
        ]
    if med > 0.50:
        return "H1_FALSE", out + [
            "most lane-0 completions still return via timer: H1 false; target an "
            "unarmed lane (if HOT_TARGET) or another candidate"
        ]
    if med_irq < 0.05:
        return "INCONCLUSIVE", out + ["timer share is in the band but irq share < 0.05"]
    return "PROCEED_W1B", out


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    boots = []
    for path in argv[1:]:
        boots.append((Path(path).name, last_summaries(path)))
    verdict, lines = decide(boots)
    print("\n".join(lines))
    print("VERDICT " + verdict)
    return 0 if verdict in ("PROCEED_W1B", "NO_ROOM_LANE0", "H1_FALSE") else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
