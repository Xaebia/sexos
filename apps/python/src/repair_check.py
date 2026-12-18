"""Fixed interpreter entry point for isolated repair tests."""
import ast
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf8") as payload:
    mode = payload.readline().strip()
    spec = json.loads(payload.readline())
    source = payload.read()

name = spec["function"]
primary = spec["examples"]
extra = spec["counterexamples"]
if not name.isidentifier() or not primary or not extra or len(primary) + len(extra) > 64:
    sys.exit(2)
if not all(isinstance(row, list) and len(row) == 2 and isinstance(row[0], list) for row in primary + extra):
    sys.exit(2)
try:
    tree = ast.parse(source)
    if not all(isinstance(n, ast.FunctionDef) or isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) for n in tree.body):
        sys.exit(2)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal)):
            sys.exit(2)
        if isinstance(node, ast.Attribute) and node.attr not in ("append", "extend", "sort", "count", "bit_count", "pop", "index"):
            sys.exit(2)
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            sys.exit(2)
    safe = {key: vars(__import__("builtins"))[key] for key in
            "list int bool str tuple range sorted min max sum len enumerate isinstance abs set zip reversed all any divmod bin".split()}
    for args, expected in (primary if mode == "baseline" else primary + extra):
        env = {"__builtins__": safe}
        exec(compile(tree, "candidate.py", "exec"), env)
        result = env[name](*args)
        if json.loads(json.dumps(result)) != expected:
            sys.exit(1)
except Exception:
    sys.exit(1)
