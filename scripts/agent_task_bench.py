"""Compare verified file tasks on one Zebra server. See docs/agent-runtime.md."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from agent_tasks import CASES, score
from agent_transport import Endpoint, native

parser = argparse.ArgumentParser()
parser.add_argument("hermes", type=Path, nargs="?")
parser.add_argument("output", type=Path)
parser.add_argument("--port", type=int, default=18440)
parser.add_argument(
    "--native-only", action="store_true", help="Run only the Rust regression suite"
)
args = parser.parse_args()
output = args.output.resolve()
if not args.native_only and not args.hermes:
    parser.error("Hermes checkout required unless --native-only is set")
hermes = args.hermes.resolve() if args.hermes else None
base = f"http://127.0.0.1:{args.port}"
info = json.load(urlopen(base + "/v1/models", timeout=10))["data"][0]
model = info["id"]
calls = []


def infer(body):
    if calls and calls[-1].get("invalid"):
        raise ValueError("invalid call")
    if len(calls) >= 5:
        raise ValueError("budget")
    tools = [t["function"]["name"] for t in body.get("tools", [])]
    if tools != ["read_file"] and (
        tools or not any(m["role"] == "tool" for m in body["messages"])
    ):
        raise ValueError("wrong tool set")
    requested = {}
    for msg in body["messages"]:
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            if fn["name"] == "read_file":
                requested[tc["id"]] = json.loads(fn["arguments"])["path"]
        if msg["role"] == "tool":
            path = requested.get(msg.get("tool_call_id"))
            if path in files and all(
                line in msg["content"] for line in files[path].splitlines()
            ):
                seen.add(path)
    # Keep the prompt and tools from each client. Hold generation controls constant.
    data = {
        k: body[k] for k in ("messages", "tools", "tool_choice", "crafts") if k in body
    }
    data.update(model=model, temperature=0, max_tokens=96, stream=False, seed=42)
    wire = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
    req = Request(
        base + "/v1/chat/completions", wire, {"Content-Type": "application/json"}
    )
    start = time.monotonic()
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    usage = result["usage"]
    calls.append(
        {
            "ms": round(1000 * (time.monotonic() - start), 2),
            "request_bytes": len(wire),
            "tools": tools,
            "history_reads": list(requested.values()),
            "prompt": usage["prompt_tokens"],
            "completion": usage["completion_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
            "finish": result["choices"][0]["finish_reason"],
        }
    )
    requests = []
    for i, tc in enumerate(result["choices"][0]["message"].get("tool_calls") or []):
        tc["index"] = i
        fn = tc["function"]
        params = json.loads(fn["arguments"])
        path = params.get("path") if isinstance(params, dict) else None
        if fn["name"] != "read_file" or not isinstance(path, str) or path not in files:
            calls[-1]["invalid"] = fn
            raise ValueError("invalid call")
        requests.append(path)
    calls[-1]["reads"] = requests
    return result


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp) / "workspace"
    work.mkdir()
    os.chdir(work)
    os.environ.clear()
    os.environ.update(
        HOME=tmp, HERMES_HOME=tmp + "/.hermes", PATH=os.defpath, TERMINAL_CWD=str(work)
    )
    revision = None
    if not args.native_only:
        revision = subprocess.check_output(
            ["git", "-C", hermes, "rev-parse", "HEAD"], text=True
        ).strip()
        sys.path.insert(0, str(hermes))
        from run_agent import AIAgent

        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        server.info, server.infer = info, infer
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
    report = {
        "hermes": revision,
        "model": model,
        "context": info["context_length"],
        "rows": [],
    }
    profiles = (
        ["vegavis", "tailor"] if args.native_only else ["hermes", "vegavis", "tailor"]
    )
    for i, (q, files, expected) in enumerate(CASES):
        for path, value in files.items():
            Path(path).write_text(value)
        j = i % len(profiles)
        for profile in profiles[j:] + profiles[:j]:
            calls.clear()
            seen = set()
            if profile == "hermes":
                agent = AIAgent(
                    base_url=url,
                    api_key="local",
                    provider="custom",
                    model=model,
                    enabled_toolsets=["file"],
                    skip_context_files=True,
                    skip_memory=True,
                    skip_background_review=True,
                    quiet_mode=True,
                    max_iterations=5,
                    max_tokens=96,
                )
                agent.tools = [
                    t for t in agent.tools if t["function"]["name"] == "read_file"
                ]
                agent.valid_tool_names = {"read_file"}
                assert agent.tools
            start = time.monotonic()
            try:
                answer = (
                    agent.run_conversation(q, conversation_history=[])["final_response"]
                    if profile == "hermes"
                    else native(profile, q, model, infer)
                )
            except ValueError as exc:
                answer = str(exc)
            elapsed = round(1000 * (time.monotonic() - start), 2)
            assert calls, "No Zebra response"
            row = {
                "profile": profile,
                "question": q,
                "expected": expected,
                "answer": answer,
                "verified_reads": sorted(seen),
                "elapsed_ms": elapsed,
                "calls": list(calls),
            }
            row.update(score(row))
            report["rows"].append(row)
            print(profile, i, row["passed"], seen, str(answer)[:100], calls, flush=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
        for path in files:
            Path(path).unlink()
    if not args.native_only:
        server.shutdown()
