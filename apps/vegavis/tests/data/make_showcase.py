# SPDX-License-Identifier: GPL-3.0-only
"""Regenerates showcase.soma: a small bundle with a few crafts, five epochs, a rollback
in its journal and an experience log, for the Soma window's tests and screenshots.

Needs soma-contract from github.com/xirtus/soma:
    pip install -e <soma>/packages/soma-contract tomli_w blake3
    python apps/vegavis/tests/data/make_showcase.py

The payloads are stand-ins (zeros), not trained weights; the hashes, receipts, epochs
and journal are real contract documents that soma-core verifies.
"""
import json
import random
import shutil
from pathlib import Path

import tomli_w

import soma_contract as sc

root = Path(__file__).parent / "showcase.soma"
shutil.rmtree(root, ignore_errors=True)
(root / "epochs").mkdir(parents=True)
(root / "experience").mkdir()

base = {
    "model_id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "hash": sc.hash_bytes(b"stand-in for tree_hash(Llama-3.2-3B-Instruct-4bit)"),
    "quantization": "mlx-4bit",
}
env = {"runner": "evals 0.1.0", "os": "macos", "arch": "arm64", "tools": {"rustc": "1.91.0"}, "sandbox": {"kind": "sandbox-exec", "network": False}}
SUITES = {
    "soma-coding": {"id": "soma-coding", "version": "0.1.0", "hash": sc.hash_bytes(b"stand-in soma-coding"), "visibility": "public", "tasks": 48},
    "soma-coding-hidden": {"id": "soma-coding-hidden", "version": "2026-12", "hash": sc.hash_bytes(b"stand-in hidden"), "visibility": "hidden", "tasks": 32},
}

# name, description, router, mount, (suite, baseline pass, candidate pass, baseline general, candidate general, level)
CRAFTS = [
    ("rust-nostd", "no_std Rust: allocator-free idioms, panic handlers, linker errors",
     {"domains": ["rust"], "keywords": ["no_std", "panic_handler", "alloc", "linker"], "exclusive_group": "lang"}, "on_demand",
     [("soma-coding", 18, 22, 0.81, 0.81, "self"), ("soma-coding-hidden", 10, 13, 0.81, 0.80, "hub")]),
    ("concise", "Shorter answers: the patch first, one line of why",
     {"domains": [], "keywords": []}, "always",
     [("soma-coding", 22, 23, 0.81, 0.80, "self")]),
    ("python-typing", "Python type hints, mypy errors, dataclasses and pydantic models",
     {"domains": ["python"], "keywords": ["mypy", "typing", "pydantic", "dataclass"], "exclusive_group": "lang"}, "on_demand",
     [("soma-coding", 23, 25, 0.80, 0.80, "self")]),
    ("sexos-drivers", "SexOS drivers: PCI probing, MMIO registers, IRQ and DMA rings",
     {"domains": ["sexos", "kernel"], "keywords": ["pci", "mmio", "irq", "dma", "hwdb"]}, "on_demand",
     [("soma-coding", 25, 28, 0.80, 0.80, "self"), ("soma-coding-hidden", 13, 13, 0.80, 0.79, "self")]),
    ("html-forms", "Accessible HTML forms: labels, aria attributes, validation messages",
     {"domains": ["html"], "keywords": ["form", "aria", "label", "input"]}, "on_demand",
     [("soma-coding", 28, 30, 0.80, 0.795, "self")]),
]

def report(suite, passed, general, crafts):
    s = SUITES[suite]
    n = s["tasks"]
    return {
        "schema": "soma.eval_report/0.1",
        "suite": s,
        "target": {"model": "default", "base_hash": base["hash"], "crafts": crafts, "sampling": {"temperature": 0.0, "seed": 0, "max_tokens": 4096, "samples": 1}},
        "environment": env,
        "metrics": {"pass_rate": passed / n, "general_pass_rate": general},
        "tasks": [{"id": f"task-{i:03d}", "score": 1.0 if i < passed else 0.0, "kind": "compile", "failure": None if i < passed else "test_failed"} for i in range(n)],
        "started_at": "2026-12-05T17:01:00Z",
        "finished_at": "2026-12-05T17:24:00Z",
    }

refs, receipts = {}, {}
for i, (name, desc, router, mount, runs) in enumerate(CRAFTS):
    craft = root / "crafts" / f"{name}.craft"
    (craft / "adapters").mkdir(parents=True)
    (craft / "receipts").mkdir()
    (craft / "adapters" / "adapters.safetensors").write_bytes(bytes([i]) * 64)
    (craft / "adapters" / "adapter_config.json").write_text(json.dumps({"rank": 8, "alpha": 16.0}) + "\n")
    files = sc.build_craft_files(craft)
    for f in files:
        f["role"] = "weights" if f["path"].endswith(".safetensors") else "config"
    doc = {
        "schema": "soma.craft/0.1", "name": name, "version": "0.1.0", "kind": "lora", "description": desc,
        "license": "Apache-2.0", "created_at": f"2026-12-0{i + 1}T12:00:00Z", "base": base,
        "adapter": {"format": "mlx-lora", "rank": 8, "alpha": 16.0, "target_modules": ["q_proj", "v_proj"], "layers": "all", "fused": False},
        "files": files, "router": {k: v for k, v in router.items() if v},
        "provenance": {"author": "andreas", "method": "lora-sft", "data": "verified turns from the experience log", "tool": "fnords recover_lora"},
    }
    sc.validate(doc)
    (craft / "craft.toml").write_text(tomli_w.dumps(doc))
    h = sc.content_hash(doc)
    refs[name] = {"name": name, "version": "0.1.0", "hash": h, "mount": mount}
    receipts[name] = []
    for suite, b, c, bg, cg, level in runs:
        r = sc.build_receipt(
            subject={"kind": "craft", "name": name, "version": "0.1.0", "hash": h}, base=base,
            baseline_report=report(suite, b, bg, []), candidate_report=report(suite, c, cg, [h]),
            primary_metric="pass_rate", min_delta=0.02, max_regression=0.01,
            verifier_id="xmacbookm5" if level == "self" else "hub.soma.dev", level=level,
            issued_at=f"2026-12-0{i + 1}T13:00:00Z",
            reproduce={"command": "python -m evals.run --endpoint {endpoint} --out {out}"},
        )
        p = craft / "receipts" / f"{level}-{suite}.json"
        p.write_text(json.dumps(r, indent=2) + "\n")
        receipts[name].append({"hash": sc.content_hash(r), "path": str(p.relative_to(root)), "suite": f"{suite}@{SUITES[suite]['version']}", "level": level})

# epoch n: (created_at, reason, crafts, scores)
EPOCHS = [
    ("2026-12-01T09:00:00Z", "genesis: Llama 3.2 3B alone", [], {"pass_rate": 0.375, "general_pass_rate": 0.81}),
    ("2026-12-02T03:10:00Z", "mount rust-nostd 0.1.0", ["rust-nostd"], {"pass_rate": 0.458, "general_pass_rate": 0.81}),
    ("2026-12-03T03:12:00Z", "mount concise and python-typing", ["rust-nostd", "concise", "python-typing"], {"pass_rate": 0.521, "general_pass_rate": 0.80}),
    ("2026-12-04T03:09:00Z", "mount sexos-drivers 0.1.0", ["rust-nostd", "concise", "python-typing", "sexos-drivers"], {"pass_rate": 0.583, "general_pass_rate": 0.80}),
    ("2026-12-05T03:15:00Z", "mount html-forms 0.1.0", ["rust-nostd", "concise", "python-typing", "sexos-drivers", "html-forms"], {"pass_rate": 0.625, "general_pass_rate": 0.74}),
]
docs = []
for n, (at, reason, names, scores) in enumerate(EPOCHS):
    e = {"schema": "soma.epoch/0.1", "epoch": n}
    if n:
        e |= {"parent": n - 1, "parent_hash": sc.content_hash(docs[-1])}
    e |= {"created_at": at, "reason": reason, "spine": base}
    if names:
        e["crafts"] = sorted((refs[x] for x in names), key=lambda r: r["name"])
        e["receipts"] = [r for x in sorted(names) for r in receipts[x]]
    e["scores"] = scores
    sc.validate(e)
    (root / "epochs" / f"epoch_{n:04d}.toml").write_text(tomli_w.dumps(e))
    docs.append(e)

# Epoch 4 regressed general tasks, so the live pointer went back to 3.
journal = [{"ts": "2026-12-01T09:00:00Z", "action": "init", "to": 0}]
journal += [{"ts": EPOCHS[n][0].replace(":00Z", ":30Z"), "action": "promote", "to": n, "from": n - 1, "reason": EPOCHS[n][1]} for n in range(1, 5)]
journal.append({"ts": "2026-12-05T08:42:00Z", "action": "rollback", "to": 3, "from": 4, "reason": "general pass rate fell 6 points after html-forms"})
(root / "epochs" / "journal.jsonl").write_text("".join(sc.canonical_json(j).decode() + "\n" for j in journal))

m = {"schema": "soma.manifest/0.1", "bundle": "coder", "active_epoch": 3, "active_epoch_hash": sc.content_hash(docs[3]), "previous_epoch": 4, "updated_at": "2026-12-05T08:42:00Z"}
sc.validate(m)
(root / "manifest.toml").write_text(tomli_w.dumps(m))

# The experience log: chat turns, which crafts were mounted, and the verifier's verdict.
PROMPTS = [
    ("Fix this panic_handler in my no_std kernel", ["rust-nostd"], 0.7),
    ("Why does the linker say undefined symbol __rust_alloc", ["rust-nostd"], 0.6),
    ("Add mypy types to this dataclass", ["python-typing"], 0.75),
    ("Probe the PCI device and map its MMIO BAR on sexos", ["sexos-drivers"], 0.55),
    ("The irq handler never fires after dma setup", ["sexos-drivers"], 0.5),
    ("Make this signup form accessible with aria labels", ["html-forms"], 0.45),
    ("Summarise this changelog", [], 0.8),
    ("Rename these variables to snake_case", [], 0.85),
]
rng = random.Random(7)
by_day = {}
for k in range(64):
    day = 2 + k // 16
    epoch = min(day - 1, 4) if not (day == 5 and k % 16 >= 10) else 3
    live = set(EPOCHS[epoch][2])
    prompt, want, p = PROMPTS[rng.randrange(len(PROMPTS))]
    mounted = [x for x in want if x in live] + (["concise"] if "concise" in live else [])
    passed = rng.random() < (p if any(x in live for x in want) or not want else p - 0.25)
    ts = f"2026-12-0{day}T{9 + (k % 16) // 2:02d}:{(k * 7) % 60:02d}:00Z"
    tid = f"{k:032x}"
    turn = {"id": tid, "ts": ts, "kind": "turn", "session": f"chat-{k // 4:02d}", "epoch": epoch, "data": {"prompt": prompt, "tokens": 180 + (k * 37) % 400}}
    if mounted:
        turn["crafts"] = [refs[x]["hash"] for x in mounted]
    verdict = {"id": f"{k + 1000:032x}", "ts": ts.replace(":00Z", ":20Z"), "kind": "verdict", "session": turn["session"], "epoch": epoch, "ref": tid, "data": {"passed": passed, "verifier": "cargo test" if "rust" in prompt.lower() or "panic" in prompt else "evals"}}
    by_day.setdefault(ts[:10], []).extend([turn, verdict])
for day, recs in by_day.items():
    (root / "experience" / f"{day}.jsonl").write_text("".join(sc.canonical_json(r).decode() + "\n" for r in recs))

print("wrote", root)
