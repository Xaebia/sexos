"""Exercise both host adapters with real reads and a scripted model. No Zebra required."""
import json
from pathlib import Path
import subprocess
import tempfile

BIN = Path(__file__).resolve().parents[1]/"target/debug"
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "pointer.txt").write_text("details.txt")
    Path(tmp, "details.txt").write_text("color=ochre")
    for exe, prefix, suffix in [(BIN/"vegavis", ["--bench-loop"], []),
                                (BIN/"examples/bench_body", [], ["--loop"])]:
        def command(q):
            return [exe, *prefix, "test", q, *suffix]

        for question, needs_tools in [("Calculate 7*8", False), ("Sort these: 1,3,2", False),
                                      ("Read pointer.txt and edit its contents", True),
                                      ("Now do it again", True)]:
            body = json.loads(subprocess.check_output(command(question), input=b"", cwd=tmp, timeout=30))
            assert bool(body.get("tools")) == needs_tools, question
            if needs_tools:
                assert len(body["tools"]) > 1

        question = "Read pointer.txt, then read the file named there. Return only its color."
        call = dict(index=0, id="next", type="function",
                    function=dict(name="read_file", arguments=json.dumps(dict(path="details.txt"))))
        turns = [dict(delta=dict(role="assistant", tool_calls=[call]), finish_reason="tool_calls"),
                 dict(delta=dict(role="assistant", content="ochre"), finish_reason="stop")]
        data = "".join(json.dumps(dict(choices=[dict(index=0, **turn)])) + "\n" for turn in turns)
        result = subprocess.check_output(command(question), text=True, input=data, cwd=tmp, timeout=30)
        first, second, answer = result.splitlines()
        first, second = json.loads(first), json.loads(second)
        assert [t["function"]["name"] for t in first["tools"]] == ["read_file"]
        assert not second.get("tools")
        assert [m["content"] for m in second["messages"] if m["role"] == "tool"] == ["details.txt", "color=ochre"]
        assert answer == 'ANSWER "ochre"'
        print(exe.name, "passed")
