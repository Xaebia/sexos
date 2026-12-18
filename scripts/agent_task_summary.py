"""Resource cost per verified success. Charge all attempts including failures."""

import argparse
import json
from pathlib import Path

from agent_tasks import CASES, score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument(
    "--per-million",
    nargs=3,
    type=float,
    metavar=("INPUT", "CACHED", "OUTPUT"),
    help="optional prices in the same currency per million tokens",
)
args = parser.parse_args()
report = json.loads(args.report.read_text())
questions = {r["question"] for r in report["rows"]}
profiles = (
    ("vegavis", "tailor")
    if "hermes" not in {r["profile"] for r in report["rows"]}
    else ("hermes", "vegavis", "tailor")
)
assert questions == {q for q, _, _ in CASES} and len(report["rows"]) == len(
    profiles
) * len(questions)
print(
    "profile verified exact/6 terminal/9 grounded/9 calls prompt cached output tokens/pass uncached+output/pass Zebra_ms/pass",
    "tokens/grounded",
    "price/pass" if args.per_million else "",
)
for profile in profiles:
    rows = [r for r in report["rows"] if r["profile"] == profile]
    assert {r["question"] for r in rows} == questions and all(r["calls"] for r in rows)
    calls = [c for r in rows for c in r["calls"]]
    for row in rows:
        assert all(row[k] == v for k, v in score(row).items())
    passed = sum(r["passed"] for r in rows)
    strict = sum(r["passed"] for r in rows if "Return only" in r["question"])
    values = sum(r["terminal_value"] for r in rows)
    grounded = sum(r["correct_value"] for r in rows)
    prompt, cached, output, ms = [
        sum(c[k] for c in calls) for k in ("prompt", "cached", "completion", "ms")
    ]
    metrics = (prompt + output, prompt - cached + output, ms)
    price = ""
    if args.per_million:
        total = sum(
            rate * n
            for rate, n in zip(args.per_million, (prompt - cached, cached, output))
        )
        price = f"{total / 1e6 / passed:.8f}" if passed else "n/a"
    print(
        profile,
        passed,
        strict,
        values,
        grounded,
        len(calls),
        prompt,
        cached,
        output,
        *(round(m / passed, 2) if passed else "n/a" for m in metrics),
        round((prompt + output) / grounded, 2) if grounded else "n/a",
        price,
    )
