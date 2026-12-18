"""Offline harness checks. Scripted turns never contribute benchmark scores."""

import json
import os
import tempfile

from agent_code_bench import Attempt, check, native


def smoke(profile):
    source = "def double(x):\n    return x + x\n"
    a = Attempt(
        ("double", "def double(x): return x", [([2], 4)], [([3], 6)], "FAIL"),
        profile,
        "",
        "test",
    )
    actions = iter(
        [
            ("read_file", {"path": "solution.py"}),
            ("write_file", {"path": "solution.py", "content": source}),
            ("run_command", {"program": "tests"}),
        ]
    )

    def mock(body):
        item = next(actions, None)
        a.calls.append({})
        msg = {"role": "assistant", "content": "done"}
        if item:
            name, args = item
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "index": 0,
                        "id": str(len(a.calls)),
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        return {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if item else "stop",
                    "message": msg,
                }
            ]
        }

    native(profile, a.question, a.model, mock, a.tool)
    row = a.verify(0, None)
    assert row["passed"] and row["explicit_test"], row
    assert "allowed" in a.tool("write_file", {"path": "../other", "content": "x"})
    assert "allowed" in a.tool("run_command", {"program": "other"})
    print(profile, "ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for profile in ("vegavis", "tailor"):
            smoke(profile)
        assert check("import os", "f", [([], 0)]).startswith("FAIL")
