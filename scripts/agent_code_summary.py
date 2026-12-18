"""Audit archived QuixBugs repairs and charge every request, including failures."""

import argparse
import hashlib
import json
from pathlib import Path

from agent_code_tests import REVISION, check, fixtures

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument(
    "--verify", type=Path, help="rerun every saved edit against this QuixBugs checkout"
)
parser.add_argument(
    "--per-million", type=float, nargs=3, metavar=("INPUT", "CACHED", "OUTPUT")
)
parser.add_argument(
    "--remaining", type=Path, help="Pool a fresh run with its disjoint extension"
)
args = parser.parse_args()
report = json.loads(args.report.read_text())
suite = report.get("suite", "development")
profiles = (
    ("vegavis", "tailor")
    if report.get("suite") == "development"
    else ("hermes", "vegavis", "tailor")
)
rows = report["rows"]
tasks = {r["task"] for r in rows}
expected = len(report["tasks"]) if suite in ("remaining", "counterexamples") else 6
if (
    len(tasks) != expected
    or len(rows) != len(profiles) * expected
    or report["quix"] != REVISION
):
    raise ValueError("Expected a complete pinned run")
suites = [suite]
if args.remaining:
    extra = json.loads(args.remaining.read_text())
    if suite != "fresh" or extra["suite"] != "remaining":
        parser.error("Combine the fresh run with the remaining run")
    for key in ("quix", "hermes", "model", "limit", "max_tokens"):
        assert report[key] == extra[key], key
    for path, digest in report["runtime"].items():
        if path not in {"scripts/agent_code_tests.py", "scripts/agent_code_bench.py"}:
            assert extra["runtime"][path] == digest, path
    assert set(extra["tasks"]).isdisjoint(tasks)
    assert len(extra["rows"]) == len(profiles) * len(extra["tasks"])
    rows = rows + extra["rows"]
    tasks.update(extra["tasks"])
    suites.append("remaining")
print("Tasks per profile", len(tasks))
if args.verify:
    if suite == "counterexamples":
        assert (
            hashlib.sha256(args.verify.read_bytes()).hexdigest()
            == report["holdout_sha256"]
        )
    cases = {
        n: (original, public, hidden)
        for selected in suites
        for n, original, public, hidden, _ in fixtures(args.verify, selected)
    }
    assert tasks == cases.keys()
    for row in rows:
        original, public, hidden = cases[row["task"]]
        source = row["source"]
        passed = False
        if source is not None:
            assert original != source
            writes = [event for event in row["events"] if event["tool"] == "write_file"]
            assert writes[-1]["sha256"] == hashlib.sha256(source.encode()).hexdigest()
            statuses = [check(source, row["task"], tests) for tests in (public, hidden)]
            assert [v == "PASS" for v in statuses] == [
                row[k] == "PASS" for k in ("public", "hidden")
            ]
            passed = statuses == ["PASS", "PASS"]
        assert passed == row["passed"], row["task"]
    print("Verified all outcomes against pinned source and tests")

print(
    "profile edits explicit_tests passed calls input cached output tokens/pass uncached+output/pass Zebra_s/pass wall_s/pass incl_verify_s/pass",
    "price/pass" if args.per_million else "",
)
for profile in profiles:
    group = [r for r in rows if r["profile"] == profile]
    assert len(group) == len(tasks) and {r["task"] for r in group} == tasks
    for r in group:
        assert len(r["calls"]) <= report["limit"]
        if not r["calls"]:
            assert profile != "hermes" and r["edited"]
            assert any(
                e["tool"] == "try_patch" and e["public"] == "PASS" for e in r["events"]
            )
    calls = [c for r in group for c in r["calls"]]
    edits, tests, passed = (
        sum(r[k] for r in group) for k in ("edited", "explicit_test", "passed")
    )
    prompt, cached, output, ms = (
        sum(c[k] for c in calls) for k in ("prompt", "cached", "completion", "ms")
    )
    price = ""
    if args.per_million:
        total = sum(
            p * n for p, n in zip(args.per_million, (prompt - cached, cached, output))
        )
        price = f"{total / 1e6 / passed:.8f}" if passed else "n/a"
    print(
        profile,
        edits,
        tests,
        passed,
        len(calls),
        prompt,
        cached,
        output,
        *(
            round(n / passed, 2) if passed else "n/a"
            for n in (
                prompt + output,
                prompt - cached + output,
                ms / 1000,
                sum(r["elapsed_ms"] for r in group) / 1000,
            )
        ),
        round(sum(r["verified_ms"] for r in group) / 1000 / passed, 3)
        if passed and "verified_ms" in group[0]
        else "n/a",
        price,
    )

if "suite" in report:
    print(
        "profile total_tokens total_verified_s local_trials local_passes verified_local blocked_duplicates"
    )
    for profile in profiles:
        group = [row for row in rows if row["profile"] == profile]
        events = [e for r in group for e in r["events"]]
        print(
            profile,
            sum(c["prompt"] + c["completion"] for r in group for c in r["calls"]),
            round(sum(r["verified_ms"] for r in group) / 1000, 3),
            sum(e["tool"] == "try_patch" for e in events),
            sum(not r["calls"] for r in group),
            sum(not r["calls"] and r["passed"] for r in group),
            sum(e["tool"] == "rejected_duplicate" for e in events),
        )
    raise SystemExit
print("profile failed_attempt_tokens repeated_write_calls repeated_write_call_tokens")
for profile in profiles:
    failed_tokens = repeats = repeated_tokens = 0
    for row in rows:
        if row["profile"] != profile:
            continue
        if not row["passed"]:
            failed_tokens += sum(c["prompt"] + c["completion"] for c in row["calls"])
        if not row["calls"]:
            continue
        writes = [e["sha256"] for e in row["events"] if e["tool"] == "write_file"]
        turns = [c for c in row["calls"] if "write_file" in c["tools"]]
        # Attribute whole turns only where every write maps to one observed file.
        if len(turns) != len(writes) or any(
            c["tools"].count("write_file") != 1 for c in turns
        ):
            print(
                "Unmatched write events, excluded from repeat totals:",
                profile,
                row["task"],
            )
            continue
        seen = set()
        for digest, call in zip(writes, turns):
            if digest in seen:
                repeats += 1
                repeated_tokens += call["prompt"] + call["completion"]
            seen.add(digest)
    print(profile, failed_tokens, repeats, repeated_tokens)
