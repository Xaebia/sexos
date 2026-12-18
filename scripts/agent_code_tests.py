"""Run isolated QuixBugs function tests. Candidate output is compared in the parent."""

import json
import subprocess
import sys
from pathlib import Path

REVISION = "4257f44b0ff1181dedaedee6a447e133219fcebf"

# No host imports, arbitrary attributes or I/O in candidate functions. The OS
# sandbox and resource limits are independent of these language restrictions.
LIMITS = r"""
import os, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
os.execv(sys.argv[1], sys.argv[1:])
"""
CHILD = r"""
import ast, json, sys
source, name, inputs = json.load(sys.stdin)
tree = ast.parse(source)
assert all(isinstance(n, ast.FunctionDef) or isinstance(n, ast.Expr) and
           isinstance(n.value, ast.Constant) for n in tree.body)
for n in ast.walk(tree):
    assert not isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.Global,ast.Nonlocal))
    if isinstance(n, ast.Attribute):
        assert n.attr in ('append','extend','sort','index','count','bit_count','reverse','copy','pop')
    if isinstance(n, ast.Name):
        assert not n.id.startswith('_' * 2)
safe = {k:vars(__import__('builtins'))[k] for k in
        'list int str bool tuple range sorted min max zip sum reversed len isinstance enumerate abs divmod bin map filter all any set'.split()}
ns = {'__builtins__': safe}
exec(compile(tree, 'solution.py', 'exec'), ns)
for args in inputs:
    result = ns[name](*args)
    if name == 'flatten':
        result = list(result)
    print(json.dumps(result), flush=True)
"""


def check(source, name, tests):
    exe = str(Path(sys.executable).resolve())
    base = str(Path(sys.base_prefix).resolve())
    # A macOS framework's bin launcher needs a second exec. Start the
    # interpreter directly to keep the sandbox restricted to one executable.
    framework = Path(base) / "Resources/Python.app/Contents/MacOS/Python"
    if framework.is_file():
        exe = str(framework)
    policy = f'''(version 1)(deny default)
    (allow process-exec (literal "{exe}"))
    (allow file-read* (subpath "{base}") (subpath "/usr/lib") (subpath "/System")
        (subpath "/Library/Apple") (literal "/dev/null") (literal "/dev/urandom"))
    (allow file-read* (literal "/") (subpath "/private/preboot"))(allow sysctl-read)'''
    try:
        result = subprocess.run(
            [
                exe,
                "-ISB",
                "-c",
                LIMITS,
                "/usr/bin/sandbox-exec",
                "-p",
                policy,
                exe,
                "-I",
                "-S",
                "-B",
                "-c",
                CHILD,
            ],
            input=json.dumps([source, name, [a for a, _ in tests]]),
            text=True,
            capture_output=True,
            env={},
            cwd="/",
            timeout=4,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "FAIL timeout"
    if result.returncode:
        return (
            "FAIL "
            + (result.stderr.strip().splitlines() or ["time/resource limit"])[-1][:160]
        )
    lines = result.stdout.splitlines()
    if len(lines) != len(tests):
        return "FAIL missing output"
    for line, (args, expected) in zip(lines, tests):
        if json.loads(line) != expected:
            return f"FAIL {name}{args} expected {expected}, got {line}"[:250]
    return "PASS"


def fixtures(repo, suite="development", excluded=None):
    if suite == "counterexamples":
        for task in json.loads(Path(repo).read_text()):
            name, source = task["function"], task["source"]
            examples, counter, hidden = (
                task[k] for k in ("examples", "counterexamples", "hidden")
            )
            assert examples and counter and hidden
            public = examples + counter
            for cases in (public, hidden):
                assert check(task["reference"], name, cases) == "PASS", name
            before = check(source, name, examples)
            assert before != "PASS", name
            yield name, source, public, hidden, before
        return

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True)

    assert git("rev-parse", "HEAD").strip() == REVISION
    names = sorted(
        Path(p).stem
        for p in git(
            "ls-tree", "-r", "--name-only", REVISION, "json_testcases"
        ).splitlines()
        if p.endswith(".json")
    )
    if suite in ("fresh", "remaining"):
        names = names[6:]
    if suite == "remaining":
        # First fresh cohort and its exclusions are fixed by the archived draw.
        archive = Path(__file__).resolve().parents[1] / "docs/agent-repair-fresh.json"
        first = json.loads(archive.read_text())
        assert first["quix"] == REVISION and len(first["rows"]) == 18
        used = {row["task"] for row in first["rows"] + first["excluded"]}
        assert set(names[: len(used)]) == used
        names = names[len(used) :]
    count = 0
    for name in names:
        source = git("show", f"{REVISION}:python_programs/{name}.py")
        correct = git("show", f"{REVISION}:correct_python_programs/{name}.py")
        try:
            cases = [
                json.loads(s)
                for s in git(
                    "show", f"{REVISION}:json_testcases/{name}.json"
                ).splitlines()
                if s.strip()
            ]
            if len(cases) < 4:
                raise ValueError("too few examples")
            public, hidden = cases[:2], cases[2:]
            for tests in (public, hidden):
                result = check(correct, name, tests)
                if result != "PASS":
                    raise ValueError("reference: " + result)
            before = check(source, name, public)
            if before == "PASS":
                raise ValueError("original already passes visible cases")
        except ValueError as exc:
            if suite == "development":
                raise
            if excluded is not None:
                excluded.append({"task": name, "reason": str(exc)})
            continue
        yield name, source, public, hidden, before
        count += 1
        if count == 6 and suite != "remaining":
            return
    if suite != "remaining" or not count:
        raise RuntimeError("not enough compatible tasks")


if __name__ == "__main__":
    for name, _, public, hidden, before in fixtures(sys.argv[1]):
        print(name, len(public), len(hidden), before, flush=True)
