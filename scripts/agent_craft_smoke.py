"""Exercise one verified Soma craft through both request builders and live Zebra SSE."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parents[1] / "target/debug"
bundle = Path(sys.argv[1]).resolve()
base = "http://127.0.0.1:" + str(int(sys.argv[2])) + "/v1"
model = json.load(urlopen(base + "/models", timeout=10))["data"][0]
query = "/quick Reply with just the number 42."
with tempfile.TemporaryDirectory() as tmp:
    vegavis = json.loads(subprocess.check_output(
        [root/"vegavis", "--bench-body", model["id"], query, bundle], cwd=tmp))
    mount, = vegavis["crafts"]
    assert mount["id"] in model["crafts"]
    tailor = json.loads(subprocess.check_output(
        [root/"examples/bench_body", model["id"], query, mount["id"]], cwd=tmp))
    assert tailor["crafts"] == vegavis["crafts"] and tailor["messages"] == vegavis["messages"]
    for name, body in [("vegavis", vegavis), ("tailor", tailor)]:
        assert body["stream"] and not body.get("tools")
        body.update(max_tokens=16, temperature=0)
        req = Request(base+"/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        assert events.pop() == b"[DONE]"
        chunks = [json.loads(e) for e in events]
        assert all("error" not in c for c in chunks)
        assert chunks[-1]["usage"]["completion_tokens"] > 0
        print(name, mount["id"], chunks[-1]["usage"])
