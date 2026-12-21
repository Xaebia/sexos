#!/usr/bin/env python3
"""W1a (Moonshot #2) NVK v3 WaitPoint baseline reader and pre-registered gate.

Input: x17 tether serial logs, one file per boot. For each boot and lane the LAST
`[nvidia.nvk.v3] w1a phase=summary ...` record wins (the `why=close` summary
printed at close_session; periodic 256-call records are ignored when a close one
is present).

Log shapes seen on x17 (v575): `hw save` cut each line at 255 columns (the tail
ends in `...`) and the tether console also wraps a logical line at its width;
the wrapped continuation lines are indented and carry no `[nvidia...]` prefix.
This reader reassembles those continuations. The tail fields
p95/p99/max/tsc_per_us may be missing because the saved line ended in `p95...`;
they are reported as unknown and the checks that need them are skipped. Every
count field must be present; the latency tail p50/p95/p99/max/tsc_per_us may be
absent or partial (v578 `p50=141...`, v579 `p50=...`) and is reported as unknown
(so the last, close summary still wins when its p50 was cut).

It checks the counter identities the instrumentation maintains
(`done == spin + sum(d_*) + check`, `steps == sum(w_*)`,
`noprogress == steps - sum(d_*)`, `calls == done + again + lost`,
`samples + overflow == done`) and evaluates the decision rule pre-registered in
sexwork/moonshots/waitgraph-w1a/RESULT.md:

  First, lane 0 must have reached the kernel wait:
    steps == 0 (spin == done) -> NO_KERNEL_WAIT (inconclusive: every completion
                                  came from the pre-sleep spin; the wake-source
                                  gate is NOT evaluable and must NOT be read as
                                  NO_ROOM_LANE0)
  then, lane 0, median over >= 3 boots of timer_share = d_timer / done
    timer_share < 0.05            -> NO_ROOM_LANE0  (already MSI-woken; go to an
                                                        unarmed lane / other path)
    timer_share < 0.05, irq ~ 0,  -> INBOX_DOMINATED (not a decision: the timer-
      inbox share >= 0.50            vs-irq premise of the gate is void; the early
                                       coalesced return dominates; gate not evaluable)
    0.05 <= timer_share <= 0.50   -> PROCEED_W1B    (timer is load-bearing and the
                                       and d_irq/done   MSI is a meaningful wake
                                       >= 0.05           source: build W1b)
    timer_share > 0.50            -> H1_FALSE        (most completions still
                                                        return via timer: target an
                                                        unarmed lane / other path)
    otherwise                     -> INCONCLUSIVE

  A lab unarmed-lane run (all lane-0 records irq=0; `nvk-v3-wait-unarmed`) is not
  the armed lane-0 gate.  Its timer share is reported directly:
    unarmed timer_share >= 0.50 -> UNARMED_LANE_HOT  (candidate for extending
                                                     IRQ ownership to this lane)
    else                       -> UNARMED_LANE_COLD

Every lane needs done >= 1000, lost == 0 and consistent counters to count as a
sample. Unarmed lanes (irq=0) are reported separately (d_timer/done >= 0.50 is
annotated HOT_TARGET); they are not part of the lane-0 gate.

A log that contains `[nvkpin] stopped step=wait_sweep` (v576: the sweep's Kick
returned lost) is reported as VERDICT SWEEP_ABORTED instead of being read as a
short sample.

Exit code 0 when the gate comes to a decision (PROCEED_W1B, NO_ROOM_LANE0,
H1_FALSE) or an unarmed-lane measurement (UNARMED_LANE_HOT, UNARMED_LANE_COLD);
2 for NO_KERNEL_WAIT, SWEEP_ABORTED, INBOX_DOMINATED, INCONCLUSIVE or INVALID.
"""
import statistics
import sys
from pathlib import Path

MARKER = "[nvidia.nvk.v3] w1a phase=summary "

# Every one of these must be present in a record the gate will use.
CORE_FIELDS = (
    "lane", "irq", "calls", "done", "again", "lost", "spin", "steps",
    "w_irq", "w_timer", "w_inbox", "w_other", "w_err",
    "d_irq", "d_timer", "d_inbox", "d_other", "d_err",
    "noprogress", "samples", "overflow",
)
# `hw save` truncates the line at 255 columns, e.g. `p50=141...` (v578) or
# `p50=...` with no number at all (v579): these may be absent/partial.
# Reported as unknown (None); a record missing one of these still parses, so
# the last (close) summary wins over an older periodic line.
TAIL_FIELDS = ("p50", "p95", "p99", "max", "tsc_per_us")


def parse_kv(rest):
    out = {}
    for token in rest.split():
        if "=" not in token:
            continue
        k, v = token.split("=", 1)
        out[k] = v
    return out


def as_int(token):
    """An int field, tolerating the `hw save` 255-column cut `141...`.

    v578 logs end a line at `p50=141...` (no space before the ellipsis), so the
    value carries the cut marker. Strip trailing dots, then parse; None if the
    value is not an integer (an absent or mid-number-truncated tail field).
    """
    if token is None:
        return None
    token = token.rstrip(".")
    try:
        return int(token)
    except ValueError:
        return None


def parse_summary_text(text):
    """Parse one reassembled summary record; None if a core field is missing."""
    kv = parse_kv(text)
    if "lane" not in kv:
        return None
    rec = {"why": kv.get("why", "?")}
    for f in CORE_FIELDS:
        value = as_int(kv.get(f))
        if value is None:
            return None
        rec[f] = value
    for f in TAIL_FIELDS:
        rec[f] = as_int(kv.get(f))  # None: truncated (`p95...`) or absent
    return rec


def iter_summaries(path):
    """Yield each summary record of a log, reassembling indented wrapped lines.

    The first line carries the `[nvidia.nvk.v3] w1a phase=summary ` marker; the
    following console-wrapped lines are indented and do not start a record.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\r")
        pos = line.find(MARKER)
        if pos < 0:
            i += 1
            continue
        text = line[pos + len(MARKER):].strip()
        j = i + 1
        while j < len(lines):
            nxt = lines[j].rstrip("\r")
            if nxt[:1] in (" ", "\t") and nxt.strip():
                text += " " + nxt.strip()
                j += 1
            else:
                break
        rec = parse_summary_text(text)
        if rec is not None:
            yield rec
        i = j


def last_summaries(path):
    """lane -> latest parsed summary of this boot log."""
    latest = {}
    for rec in iter_summaries(path):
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
    # Tail fields are optional (the 255-column `hw save` truncation ends at
    # `p95...`); check what is present.
    have = [rec[k] for k in ("p50", "p95", "p99", "max") if rec.get(k) is not None]
    if len(have) >= 2 and any(a > b for a, b in zip(have, have[1:])):
        bad.append("quantiles are not ordered")
    if rec.get("tsc_per_us") is not None and rec["tsc_per_us"] <= 0:
        bad.append("tsc_per_us <= 0")
    rec["check"] = check_done
    return bad


def ratio(rec, num, den):
    return rec[num] / rec[den] if rec[den] else 0.0


def fmt_cycles(rec, field):
    v = rec.get(field)
    if v is None:
        return "?"
    per = rec.get("tsc_per_us")
    return f"{v // per}us" if per else f"{v}cyc"


def decide(boots):
    """boots: list of (name, {lane: rec}); returns (verdict, detail lines)."""
    out = []
    lane0 = []
    for name, lanes in boots:
        for lane, rec in sorted(lanes.items()):
            bad = check(rec)
            tag = "ok" if not bad else "BAD(" + "; ".join(bad) + ")"
            out.append(
                "  boot=%s lane=%d irq=%d done=%d calls=%d again=%d lost=%d spin=%d "
                "steps=%d w_irq=%d w_timer=%d w_inbox=%d noprogress=%d d_irq=%d "
                "d_timer=%d d_inbox=%d nowake=%d p50=%s p95=%s p99=%s max=%s [%s]"
                % (
                    name, lane, rec["irq"], rec["done"], rec["calls"], rec["again"],
                    rec["lost"], rec["spin"], rec["steps"], rec["w_irq"],
                    rec["w_timer"], rec["w_inbox"], rec["noprogress"], rec["d_irq"],
                    rec["d_timer"], rec["d_inbox"], rec["check"],
                    fmt_cycles(rec, "p50"), fmt_cycles(rec, "p95"),
                    fmt_cycles(rec, "p99"), fmt_cycles(rec, "max"), tag,
                )
            )
        if 0 in lanes:
            lane0.append(lanes[0])

    # W1a-v6 lab "unarmed lane" attempt: the production build has ONE Service, and
    # the nvk-v3-wait-unarmed lab feature leaves its GPU vector masked (irq=0),
    # running the same clock.wait() timer-slice path diagnostic lanes 1-3 use.
    # This is not the armed lane-0 gate: report the timer share directly.
    if lane0 and all(r["irq"] == 0 for r in lane0) \
            and all(r["lost"] == 0 and r["done"] >= 1000 and not check(r) for r in lane0):
        ushares = [ratio(r, "d_timer", "done") for r in lane0]
        umed = statistics.median(ushares)
        out.append(
            "unarmed lane (irq=0) timer completion share per boot: "
            + ", ".join("%.3f" % s for s in ushares) + " -> median %.3f" % umed
        )
        if umed >= 0.50 and max(ushares) >= 0.50:
            return "UNARMED_LANE_HOT", out + [
                "unarmed (irq=0, clock.wait()) lane: most completions still end by "
                "the timer -> HOT_TARGET. A notification/IRQ-binding candidate "
                "exists only if IRQ ownership is extended beyond lane 0 "
                "(currently absent: program_channel arms only lane 0)."
            ]
        return "UNARMED_LANE_COLD", out + [
            "unarmed (irq=0, clock.wait()) lane: timer share below 0.50 -> not the "
            "hot unarmed-lane candidate"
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

    # The wake-source gate is only meaningful if a wait_step reached the kernel.
    # v575: spin == done == 1003, steps == 0 in all boots - every WAIT_DONE came
    # from the 4096-iteration pre-sleep spin. That is a workload falsifier
    # (INCONCLUSIVE), NOT a NO_ROOM_LANE0 result.
    if all(r["steps"] == 0 for r in lane0):
        return "NO_KERNEL_WAIT", out + [
            "lane 0: steps=0 (spin == done) in all boots: every WAIT_DONE came "
            "from the 4096-iteration pre-sleep spin and no wait_step reached the "
            "kernel. Wake-source gate NOT EVALUABLE; this must not be read as "
            "NO_ROOM_LANE0 (do not claim the timer is not load-bearing)."
        ]
    if any(r["steps"] == 0 for r in lane0):
        return "INCONCLUSIVE", out + [
            f"{sum(1 for r in lane0 if r['steps'] == 0)} of {len(lane0)} boots "
            "reached no kernel wait (steps=0): repeat with a workload that sleeps"
        ]
    if len(lane0) < 3:
        return "INCONCLUSIVE", out + [
            f"only {len(lane0)} boot(s) with lane 0; need >= 3"
        ]

    shares = [ratio(r, "d_timer", "done") for r in lane0]
    irq_shares = [ratio(r, "d_irq", "done") for r in lane0]
    inbox_shares = [ratio(r, "d_inbox", "done") for r in lane0]
    med = statistics.median(shares)
    med_irq = statistics.median(irq_shares)
    med_inbox = statistics.median(inbox_shares)
    out.append(
        "lane0 timer completion share per boot: " + ", ".join("%.3f" % s for s in shares)
        + " -> median %.3f" % med
    )
    out.append(
        "lane0 irq completion share per boot: " + ", ".join("%.3f" % s for s in irq_shares)
        + " -> median %.3f" % med_irq
    )
    out.append(
        "lane0 inbox completion share per boot: " + ", ".join("%.3f" % s for s in inbox_shares)
        + " -> median %.3f" % med_inbox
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
        # The pre-registered NO_ROOM_LANE0 branch presumes that the complement of
        # the timer wake is the GPU MSI ("already MSI-woken").  v578 (spin 0)
        # showed d_irq = 0 and d_inbox dominant instead: the wait_step returned
        # early at a coalesced wake (the request's own wake, consumed at the next
        # park -> WakeConsumed) and never slept to a device/timer wake.  That is
        # NOT a NO_ROOM_LANE0 result; the gate is not evaluable.
        if med_irq < 0.05 and med_inbox >= 0.50:
            return "INBOX_DOMINATED", out + [
                "timer share < 0.05 BUT irq completion share is also < 0.05 and inbox "
                "share >= 0.50: NOT the pre-registered NO_ROOM_LANE0 case (that "
                "branch presumes lane 0 is already MSI-woken; d_irq is ~0). The "
                "dominant d_inbox class is the coalesced early return of wait_step "
                "(pending wake left by the request message), not a sleep wake "
                "source. Gate NOT EVALUABLE; H1 (MSI is a meaningful wake source) "
                "is not supported: d_irq ~ 0."
            ]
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


def abort_line(path):
    """The [nvkpin] sweep-abort receipt of a log, if any (v576: reason=lost)."""
    for line in Path(path).read_text(errors="replace").splitlines():
        if "[nvkpin] stopped step=wait_sweep" in line:
            return line.strip()
    return None


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    aborts = [(Path(path).name, abort_line(path)) for path in argv[1:]]
    aborts = [(name, line) for name, line in aborts if line]
    if aborts:
        for name, line in aborts:
            print(f"  boot={name} {line}")
        print("VERDICT SWEEP_ABORTED")
        return 2
    boots = []
    for path in argv[1:]:
        boots.append((Path(path).name, last_summaries(path)))
    verdict, lines = decide(boots)
    print("\n".join(lines))
    print("VERDICT " + verdict)
    return 0 if verdict in ("PROCEED_W1B", "NO_ROOM_LANE0", "H1_FALSE",
                            "UNARMED_LANE_HOT", "UNARMED_LANE_COLD") else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
