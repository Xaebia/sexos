"""Recompute first-response costs, including failed attempts, from a benchmark report."""
import json
import statistics
import sys

with open(sys.argv[1]) as f:
    report = json.load(f)
profiles = ("hermes", "vegavis", "tailor", "quick")
questions = {r["question"] for r in report["rows"]}
assert questions and len(report["rows"]) == len(questions) * len(profiles)
print(report["model"], report["context"], report["hermes"])
print("profile  exact  prompt  cached  output  total_ms  median_ms  tokens/success  tool_turns")
for name in profiles:
    rows = [r for r in report["rows"] if r["profile"] == name]
    assert {r["question"] for r in rows} == questions and all(r["calls"] for r in rows)
    calls = [c for r in rows for c in r["calls"]]
    passed = sum(r["passed"] for r in rows)
    elapsed = [sum(c["ms"] for c in r["calls"]) for r in rows]
    prompt = sum(c["prompt"] for c in calls)
    output = sum(c["completion"] for c in calls)
    cached = sum(c["cached"] for c in calls) if all(c["cached"] is not None for c in calls) else "unknown"
    print(name, f"{passed}/{len(rows)}", prompt, cached, output, round(sum(elapsed), 2),
          round(statistics.median(elapsed), 2), (prompt+output)/passed if passed else "n/a",
          sum(c["finish"] == "tool_calls" for c in calls))
    if name == "hermes":
        baseline = prompt, sum(elapsed)
    elif name == "quick":
        print(f"Quick vs Hermes: {1-prompt/baseline[0]:.2%} fewer prompt tokens, "
              f"{1-sum(elapsed)/baseline[1]:.2%} less Zebra time")
