"""Preview a local single-function Python repair without touching the source."""

import argparse
import difflib
import json
import os
import tempfile
from pathlib import Path

from agent_code_tests import check
from agent_repair_workspace import RepairWorkspace
from agent_transport import native


def preview(profile, source, function, cases):
    def run_tests(candidate):
        return check(candidate, function, cases)

    if run_tests(source) == "PASS":
        raise ValueError("The supplied examples already pass")
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            file = Path("solution.py")
            file.write_text(source)
            workspace = RepairWorkspace(file, run_tests, True)

            def no_model(_):
                raise ValueError("No local candidate passed. No files changed.")

            native(
                profile,
                f"Repair {function}",
                "offline",
                no_model,
                workspace.tool,
                file.name,
            )
            result = file.read_text()
            if source == result or run_tests(result) != "PASS":
                raise ValueError("Could not reproduce a passing edit")
            return result
        finally:
            os.chdir(start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("function")
    parser.add_argument(
        "cases", type=Path, help="one JSON pair [arguments, expected] per line"
    )
    parser.add_argument("--app", choices=["vegavis", "tailor"], default="vegavis")
    args = parser.parse_args()
    source = args.source.read_text()
    examples = [
        json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()
    ]
    if not examples or not args.function.isidentifier():
        parser.error("Supply a function name and at least one test")
    try:
        patch = preview(args.app, source, args.function, examples)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        "".join(
            difflib.unified_diff(
                source.splitlines(True),
                patch.splitlines(True),
                fromfile=str(args.source),
                tofile=str(args.source),
            )
        ),
        end="",
    )


if __name__ == "__main__":
    main()
