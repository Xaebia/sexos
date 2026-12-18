"""Compare first-answer inference on one Zebra server. See docs/agent-runtime.md."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen, Request

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("What is 17 + 8? Reply with only the number.", "25"),
    ("Extract the value of port from port=8081,workers=4. Reply with only the value.", "8081"),
    ("Return only the file extension without a dot for src/main.rs", "rs"),
    ("Return only the larger integer: 71 or 19.", "71"),
    ("Reply with just the first word of this phrase: silver blue sky", "silver"),
    ("What is the length of the array [3,8,9,1]? Reply with only the number.", "4"),
]
parser = argparse.ArgumentParser()
parser.add_argument("hermes", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--port", type=int, default=18440)
args = parser.parse_args()
output = args.output.resolve()
hermes = args.hermes.resolve()
base = f"http://127.0.0.1:{args.port}"
info = json.load(urlopen(base + "/v1/models", timeout=10))["data"][0]
model = info["id"]
calls = []


def infer(body):
    # Keep the prompt and tools from each client. Hold generation controls constant.
    data = {k: body[k] for k in ("messages", "tools", "tool_choice", "crafts") if k in body}
    data.update(model=model, temperature=0, max_tokens=32, stream=False, seed=42)
    wire = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
    req = Request(base + "/v1/chat/completions", wire, {"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    usage = result["usage"]
    calls.append(dict(ms=round(1000*(time.monotonic()-start), 2), request_bytes=len(wire),
                      prompt=usage["prompt_tokens"], completion=usage["completion_tokens"],
                      cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                      finish=result["choices"][0]["finish_reason"]))
    return result


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, obj):
        raw = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_json({"object": "list", "data": [info]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("tools"):
            return self.send_error(400, "Expected Hermes with tools disabled")
        result = infer(body)
        if not body.get("stream"):
            return self.send_json(result)
        # Reframe the same measured response for clients requesting SSE.
        choice = result["choices"][0]
        choice["delta"] = choice.pop("message")
        result["object"] = "chat.completion.chunk"
        data = ("data: " + json.dumps(result) + "\n\ndata: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def native(app, question):
    exe = ROOT / "target/debug"
    cmd = [exe/"vegavis", "--bench-body"] if app == "vegavis" else [exe/"examples/bench_body"]
    return json.loads(subprocess.check_output([*cmd, model, question], timeout=30))


with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    os.environ.clear()
    os.environ.update(HOME=tmp, HERMES_HOME=tmp+"/.hermes", PATH=os.defpath)
    sys.path.insert(0, str(hermes))
    from run_agent import AIAgent
    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    agent = AIAgent(base_url=url, api_key="local", provider="custom", model=model,
                    enabled_toolsets=[], skip_context_files=True, skip_memory=True,
                    skip_background_review=True, quiet_mode=True, max_iterations=2, max_tokens=32)
    assert not agent.tools
    report = dict(hermes=subprocess.check_output(["git", "-C", hermes, "rev-parse", "HEAD"], text=True).strip(),
                  model=model, context=info["context_length"], rows=[])
    profiles = ["hermes", "vegavis", "tailor", "quick"]
    for i, (q, expected) in enumerate(CASES):
        for profile in profiles[i % 4:] + profiles[:i % 4]:
            calls.clear()
            if profile == "hermes":
                answer = agent.run_conversation(q, conversation_history=[])["final_response"]
            else:
                if profile == "quick":
                    body = native("vegavis", "/quick " + q)
                    other = native("tailor", "/quick " + q)
                    assert body["messages"] == other["messages"] and not body.get("tools") and not other.get("tools")
                else:
                    body = native(profile, q)
                answer = infer(body)["choices"][0]["message"]["content"]
            assert calls, "No Zebra response"
            passed = (answer or "").strip() == expected and calls[-1]["finish"] == "stop"
            row = dict(profile=profile, question=q, expected=expected, answer=answer, passed=passed, calls=list(calls))
            report["rows"].append(row)
            print(profile, i, passed, calls, flush=True)
    server.shutdown()
    output.write_text(json.dumps(report, indent=2) + "\n")
    subprocess.run([sys.executable, ROOT/"scripts/agent_bench_summary.py", output], check=True)
