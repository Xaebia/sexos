"""Temporary single-file tool host with a fixed test callback and no shell."""

import hashlib
import threading
from typing import ClassVar


class RepairWorkspace:
    """One private copy, one stable public test suite, one repair attempt."""

    grants: ClassVar[dict[str, set[str]]] = {
        "read_file": {"path"},
        "write_file": {"path", "content"},
        "run_command": {"program"},
    }

    def __init__(self, path, run_tests, repair):
        self.path = path
        self.original = path.read_text()
        self.run_tests = run_tests
        self.repair = repair
        self.lock = threading.Lock()
        self.events = []
        self.duplicates = 0
        self.cache = {}

    def tool(self, name, args):
        with self.lock:
            # This internal operation is never offered to the model.
            if name == "try_patch" and self.repair:
                if (
                    set(args) != {"path", "content"}
                    or args["path"] != self.path.name
                    or len(self.events) >= 30
                ):
                    return "outside grant"
                return self.test(name, args["content"])
            if (
                name not in self.grants
                or set(args) != self.grants[name]
                or not all(isinstance(v, str) for v in args.values())
            ):
                return "Invalid tool arguments"
            if (
                args.get("path", self.path.name) != self.path.name
                or args.get("program", "tests") != "tests"
            ):
                return "Only solution.py and the tests program are allowed"
            if len(self.events) >= 30:
                return "Tool budget exhausted"
            if self.repair and self.duplicates >= 2:
                return "Repeated failed patch budget exhausted"
            if name == "read_file":
                self.events.append({"tool": name})
                return self.path.read_text()
            if name == "write_file":
                if not 0 < len(args["content"]) <= 8192:
                    return "Invalid file length"
                candidate = args["content"]
                digest = hashlib.sha256(candidate.encode()).hexdigest()
                if (
                    self.repair
                    and digest in self.cache
                    and self.cache[digest] != "PASS"
                ):
                    self.duplicates += 1
                    self.events.append({"tool": "rejected_duplicate", "sha256": digest})
                    return (
                        "Already tested. Try a different patch. " + self.cache[digest]
                    )
                if (
                    self.repair
                    and digest in self.cache
                    and self.cache[digest] == "PASS"
                    and self.path.read_text() != self.original
                ):
                    return "Source changed"
                self.path.write_text(candidate)
            return self.test(name, self.path.read_text())

    def test(self, name, source):
        digest = hashlib.sha256(source.encode()).hexdigest()
        cached = self.repair and digest in self.cache
        if not cached:
            self.cache[digest] = self.run_tests(source)
        outcome = self.cache[digest]
        self.events.append(
            {"tool": name, "public": outcome, "sha256": digest, "cached": cached}
        )
        return outcome
