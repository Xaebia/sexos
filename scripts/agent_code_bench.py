"""Single-pass, matched-tool QuixBugs benchmark on local Zebra (macOS)."""

import argparse
import hashlib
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

from agent_code_tests import REVISION, check, fixtures
from agent_repair_workspace import RepairWorkspace
from agent_transport import ROOT, Endpoint, native

LIMIT = 6
MAX_TOKENS = 384
TOOLS = [
    ("read_file", "Read the source file solution.py.", ["path"]),
    (
        "write_file",
        "Replace solution.py with complete corrected Python source. Runs public tests on save.",
        ["path", "content"],
    ),
    (
        "run_command",
        "Run public tests. The only permitted program is tests.",
        ["program"],
    ),
]
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": d,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": keys,
            },
        },
    }
    for n, d, keys in TOOLS
]
KEYS = {name: set(keys) for name, _, keys in TOOLS}


class Attempt(RepairWorkspace):
    def __init__(self, case, profile, base, model):
        self.name, self.original, self.public, self.hidden, self.before = case
        self.profile, self.base, self.model = profile, base, model
        self.path = Path("solution.py")
        self.path.write_text(self.original)
        self.calls = []
        super().__init__(
            self.path,
            lambda source: check(source, self.name, self.public),
            profile in ("vegavis", "tailor"),
        )
        self.question = (
            f"Fix the bug in {self.name} in solution.py. Public test: {self.before}. "
            "Call read_file first, then use write_file to save the entire corrected Python function. "
            "Keep the function name and arguments. No imports. Test with run_command program tests. "
            "Do not just describe the fix. Stop when tests pass."
        )

    def infer(self, body):
        if self.duplicates >= 2:
            raise ValueError("repeated failed patch")
        if len(self.calls) >= LIMIT:
            raise ValueError("budget")
        payload = {
            "model": self.model,
            "messages": body["messages"],
            "tools": SCHEMAS,
            "temperature": 0,
            "seed": 42,
            "stream": False,
            "max_tokens": MAX_TOKENS,
        }
        req = Request(
            self.base + "/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urlopen(req, timeout=180) as response:
            result = json.load(response)
        usage, choice = result["usage"], result["choices"][0]
        record = {
            "prompt": usage["prompt_tokens"],
            "completion": usage["completion_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
            "finish": choice["finish_reason"],
            "ms": round(1000 * (time.monotonic() - start), 2),
            "tools": [],
        }
        self.calls.append(record)
        for i, tc in enumerate(choice["message"].get("tool_calls") or []):
            tc["index"] = i
            fn = tc["function"]
            record["tools"].append(fn["name"])
            if fn["name"] not in KEYS:
                raise ValueError("unsupported tool")
            args = json.loads(fn["arguments"])
            if (
                not isinstance(args, dict)
                or set(args) != KEYS[fn["name"]]
                or not all(isinstance(v, str) for v in args.values())
            ):
                raise ValueError("invalid arguments")
            if (
                args.get("path", "solution.py") != "solution.py"
                or args.get("program", "tests") != "tests"
            ):
                raise ValueError("outside grant")
        return result

    def verify(self, elapsed, error):
        source = self.path.read_text()
        edited = source != self.original and any(
            e["tool"] == "write_file" for e in self.events
        )
        public = check(source, self.name, self.public) if edited else self.before
        hidden = check(source, self.name, self.hidden) if edited else "not edited"
        passed = edited and public == hidden == "PASS"
        assert self.calls or (edited and self.repair)
        return {
            "task": self.name,
            "profile": self.profile,
            "passed": passed,
            "edited": edited,
            "public": public,
            "hidden": hidden,
            "explicit_test": any(e["tool"] == "run_command" for e in self.events),
            "source": source if edited else None,
            "elapsed_ms": elapsed,
            "error": error,
            "events": self.events,
            "calls": self.calls,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hermes", type=Path)
    parser.add_argument("quix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18440)
    parser.add_argument(
        "--suite", choices=["development", "fresh", "remaining"], default="fresh"
    )
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    hermes, output = args.hermes.resolve(), args.output.resolve()
    excluded = []
    if args.holdout:
        cases = list(fixtures(args.holdout.resolve(), "counterexamples"))
        args.suite = "counterexamples"
    else:
        cases = list(fixtures(args.quix.resolve(), args.suite, excluded))
    base = f"http://127.0.0.1:{args.port}"
    info = json.load(urlopen(base + "/v1/models", timeout=10))["data"][0]
    report = {
        "hermes": subprocess.check_output(
            ["git", "-C", hermes, "rev-parse", "HEAD"], text=True
        ).strip(),
        "suite": args.suite,
        "tasks": [c[0] for c in cases],
        "excluded": excluded,
        "holdout_sha256": hashlib.sha256(args.holdout.read_bytes()).hexdigest()
        if args.holdout
        else None,
        "quix": REVISION,
        "model": info["id"],
        "limit": LIMIT,
        "max_tokens": MAX_TOKENS,
        "runtime": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in [
                "crates/sex-agent/src/lib.rs",
                "crates/sex-agent/src/repair.rs",
                "apps/vegavis/src/main.rs",
                "crates/tailor-core/examples/bench_body.rs",
                "scripts/agent_transport.py",
                "scripts/agent_code_bench.py",
                "scripts/agent_code_tests.py",
                "scripts/agent_repair_workspace.py",
                "crates/tailor-core/src/provider.rs",
                "apps/vegavis/src/app.rs",
            ]
        },
        "rows": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        os.environ.clear()
        os.environ.update(HOME=tmp, HERMES_HOME=tmp + "/.hermes", PATH=os.defpath)
        sys.path.insert(0, str(hermes))
        from run_agent import AIAgent
        from tools.registry import registry

        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        server.info = info
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        order = (
            ["hermes", "vegavis", "tailor"]
            if args.suite != "development"
            else ["vegavis", "tailor"]
        )
        for i, case in enumerate(cases):
            j = i % len(order)
            for profile in order[j:] + order[:j]:
                work = Path(tmp) / f"{i}-{profile}"
                work.mkdir()
                os.chdir(work)
                os.environ["TERMINAL_CWD"] = str(work)
                a = Attempt(case, profile, base, info["id"])
                server.infer = a.infer
                if profile == "hermes":
                    agent = AIAgent(
                        base_url=url,
                        api_key="local",
                        provider="custom",
                        model=info["id"],
                        enabled_toolsets=["file"],
                        skip_context_files=True,
                        skip_memory=True,
                        skip_background_review=True,
                        quiet_mode=True,
                        max_iterations=LIMIT,
                        max_tokens=MAX_TOKENS,
                    )
                    for schema in SCHEMAS:
                        name = schema["function"]["name"]

                        def handle(args, name=name, attempt=a):
                            return attempt.tool(name, args)

                        registry.register(
                            name=name,
                            toolset="file",
                            schema=schema["function"],
                            handler=handle,
                            override=True,
                        )
                        assert registry.get_entry(name).handler is handle
                    agent.tools = SCHEMAS
                    agent.valid_tool_names = set(KEYS)
                start = time.monotonic()
                error = None
                try:
                    if profile == "hermes":
                        agent.run_conversation(a.question, conversation_history=[])
                    else:
                        native(
                            profile,
                            a.question,
                            a.model,
                            a.infer,
                            a.tool,
                            repair_path="solution.py",
                        )
                except ValueError as exc:
                    error = str(exc)
                row = a.verify(round(1000 * (time.monotonic() - start), 2), error)
                row["verified_ms"] = round(1000 * (time.monotonic() - start), 2)
                report["rows"].append(row)
                output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    a.name,
                    profile,
                    row["passed"],
                    len(a.calls),
                    [e["tool"] for e in a.events],
                    error,
                    flush=True,
                )
        server.shutdown()


if __name__ == "__main__":
    main()
