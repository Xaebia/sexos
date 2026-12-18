"""Exercise the native verifier script and compare the local acceptance gate."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from agent_repair import preview

ROOT = Path(__file__).resolve().parents[1]


def native_check(directory, source, spec, baseline=False):
    path = directory / "payload"
    mode = "baseline" if baseline else "candidate"
    path.write_text(f"{mode}\n{json.dumps(spec)}\n{source}")
    return subprocess.run(
        [sys.executable, "-I", "-S", ROOT / "apps/python/src/repair_check.py", path],
        check=False,
        timeout=5,
    ).returncode


def smoke():
    spec = {"function": "count", "examples": [[[4], 4]], "counterexamples": [[[7], 7]]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        assert native_check(path, "def count(x): return 4", spec, baseline=True) == 0
        assert native_check(path, "def count(x): return 4", spec) == 1
        assert native_check(path, "def count(x): return x", spec) == 0
        assert native_check(path, "import os\ndef count(x): return x", spec) == 2
        assert (
            native_check(
                path, "def count(x): return x", {**spec, "counterexamples": []}
            )
            == 2
        )
    print("Native Python verifier script passed five checks")


def compare(holdout):
    for row in json.loads(holdout.read_text()):
        name, source = row["function"], row["source"]
        flags = []
        for tests in (row["examples"], row["examples"] + row["counterexamples"]):
            try:
                patch = preview("tailor", source, name, tests)
            except ValueError as exc:
                if str(exc) != "No local candidate passed. No files changed.":
                    raise
                flags.append("no patch")
            else:
                from agent_code_tests import check

                flags.append(
                    "verified"
                    if check(patch, name, row["hidden"]) == "PASS"
                    else "false pass"
                )
        print(name, *flags, sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    smoke()
    if args.holdout:
        compare(args.holdout)
