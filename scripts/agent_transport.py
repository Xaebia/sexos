"""Local transport for the real host adapters and Hermes."""

import json
import subprocess
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
            self.send_json({"object": "list", "data": [self.server.info]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            result = self.server.infer(body)
        except ValueError as exc:
            return self.send_error(400, str(exc))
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


def native(profile, question, model, infer, tool=None, repair_path=None):
    exe = ROOT / "target/debug"
    cmd = (
        [exe / "vegavis", "--bench-loop", model, question]
        if profile == "vegavis"
        else [exe / "examples/bench_body", model, question, "--loop"]
    )
    if tool:
        cmd.append("--coding")
        if repair_path:
            cmd.append(repair_path)
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for line in proc.stdout:
                if line.startswith("TOOL ") and tool:
                    _, name, arguments = line.split(" ", 2)
                    answer = tool(name, json.loads(arguments))
                    if repair_path and name == "write_file" and answer == "PASS":
                        # No need for another completion or a duplicate test.
                        return "PASS"
                    print(
                        json.dumps(answer),
                        file=proc.stdin,
                        flush=True,
                    )
                    continue
                if line.startswith("ANSWER "):
                    return json.loads(line[7:])
                result = infer(json.loads(line))
                choice = result["choices"][0]
                choice["delta"] = choice.pop("message")
                print(json.dumps(result), file=proc.stdin, flush=True)
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
        raise RuntimeError(f"adapter exit {proc.returncode}")
