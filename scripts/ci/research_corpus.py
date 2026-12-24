#!/usr/bin/env python3
"""Curated, license-audited open research & training corpus registry.

Provides a zero-dependency CLI for validating, filtering, and exporting the
10-year research and open training corpus used by Soma/Zebra across four
foundational SexOS pillars:

- thermodynamics_dvfs
- storage_vram_ai
- vericoding_formal_proofs
- sasos_transactional_os

Usage:
  python3 scripts/ci/research_corpus.py --validate --json
  python3 scripts/ci/research_corpus.py --pillar vericoding_formal_proofs --markdown
  python3 scripts/ci/research_corpus.py --kind dataset --license-allowlist MIT,Apache-2.0,CC-BY-4.0
  python3 scripts/ci/research_corpus.py --from-json custom.json --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCHEMA_VERSION = 1

PILLARS: tuple[str, ...] = (
    "thermodynamics_dvfs",
    "storage_vram_ai",
    "vericoding_formal_proofs",
    "sasos_transactional_os",
)

KINDS: tuple[str, ...] = (
    "paper",
    "dataset",
    "repo",
)

DEFAULT_LICENSE_ALLOWLIST: tuple[str, ...] = (
    "MIT",
    "Apache-2.0",
    "CC-BY-4.0",
    "arXiv-perpetual",
)

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "pillar",
    "kind",
    "year",
    "license",
    "url",
    "summary",
    "target_consumers",
)

EMBEDDED_CORPUS: tuple[dict[str, Any], ...] = (
    # --- thermodynamics_dvfs ---
    {
        "id": "arxiv-2506.10876",
        "title": "Landauer Principle: A Comprehensive Review of Thermodynamics of Computation",
        "pillar": "thermodynamics_dvfs",
        "kind": "paper",
        "year": 2025,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/abs/2506.10876",
        "summary": "Review of physical lower bounds on irreversible bit erasure and energy-information tradeoffs informing SexOS thermal budgets.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["landauer", "thermodynamics", "energy-bounds"],
    },
    {
        "id": "arxiv-2507.02135",
        "title": "FUSE: Fine-Grained Unified Scheduling and Energy-Aware Mobile DVFS",
        "pillar": "thermodynamics_dvfs",
        "kind": "paper",
        "year": 2025,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/abs/2507.02135",
        "summary": "Unified task-level DVFS scheduling framework targeting mobile thermal envelopes and interactive frame-pacing stability.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["dvfs", "scheduling", "mobile"],
    },
    {
        "id": "paper-sparsedvfs-2026",
        "title": "SparseDVFS: Sparsity-Guided Dynamic Voltage and Frequency Scaling for Inference",
        "pillar": "thermodynamics_dvfs",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=SparseDVFS&searchtype=all",
        "summary": "Exploits dynamic activation and memory sparsity to scale core/memory clocks below peak without violating latency SLOs.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["dvfs", "sparsity", "inference"],
    },
    {
        "id": "dataset-dvfs-power-traces",
        "title": "Open DVFS & Thermal Telemetry Corpus Specification",
        "pillar": "thermodynamics_dvfs",
        "kind": "dataset",
        "year": 2026,
        "license": "CC-BY-4.0",
        "url": "https://creativecommons.org/licenses/by/4.0/",
        "summary": "Schema reference for CC-BY-4.0 licensed per-watt latency, residency, and DVFS transition traces.",
        "target_consumers": ["soma"],
        "tags": ["telemetry", "energy", "traces"],
    },
    # --- storage_vram_ai ---
    {
        "id": "paper-odp-disaggregated-quant-2026",
        "title": "Disaggregated Quantization and On-Demand Paging (ODP) for Memory-Constrained Inference",
        "pillar": "storage_vram_ai",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=disaggregated+quantization+ODP&searchtype=all",
        "summary": "Decouples weight precision tiers from hot VRAM residency to maximize effective context capacity on unified-memory machines.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["quantization", "vram", "paging"],
    },
    {
        "id": "paper-janus-2026",
        "title": "Janus: Dual-Path KV and Weight Tiering Across Host RAM and NVMe",
        "pillar": "storage_vram_ai",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=Janus+KV+cache+NVMe&searchtype=all",
        "summary": "Overlaps sequential NVMe prefetching with quantized KV-cache eviction to cut tail latency during long-context decode.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["kv-cache", "nvme", "tiering"],
    },
    {
        "id": "paper-lm-cxd-2026",
        "title": "LM-CXD: Cross-Layer Context Compression and Paged Decoding",
        "pillar": "storage_vram_ai",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=LM-CXD&searchtype=all",
        "summary": "Co-designs storage-layer compression blocks with attention paging to reduce host-to-accelerator bandwidth amplification.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["compression", "attention", "storage"],
    },
    {
        "id": "arxiv-2611.33148",
        "title": "CoT-Proxy: Distilling Verified Multi-Turn Engineering Trajectories via Reasoning Proxies",
        "pillar": "storage_vram_ai",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/abs/2611.33148",
        "summary": "Primary SexOS distillation blueprint for pairing concise reasoning summaries, tool traces, and verifier outcomes.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["cot-proxy", "distillation", "trajectories"],
    },
    {
        "id": "repo-ggml-llama-cpp",
        "title": "llama.cpp / ggml Quantized Tensor Runtime",
        "pillar": "storage_vram_ai",
        "kind": "repo",
        "year": 2025,
        "license": "MIT",
        "url": "https://github.com/ggml-org/llama.cpp",
        "summary": "Reference MIT-licensed quantized tensor layouts and mmap-friendly inference kernels for edge and workstation hardware.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["ggml", "quantization", "mmap"],
    },
    # --- vericoding_formal_proofs ---
    {
        "id": "paper-kverus-2026",
        "title": "KVerus: Formal Verification of OS Kernel Subsystems in Verus/Rust",
        "pillar": "vericoding_formal_proofs",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=KVerus+Verus+Rust&searchtype=all",
        "summary": "Applies linear ghost state and SMT-discharged Rust proofs to low-level kernel invariants and memory allocators.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["verus", "rust", "kernel-verification"],
    },
    {
        "id": "paper-vericoding-benchmarks-2025",
        "title": "Vericoding Benchmarks: Evaluating Formally Verified Code Generation",
        "pillar": "vericoding_formal_proofs",
        "kind": "paper",
        "year": 2025,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=Vericoding+benchmarks&searchtype=all",
        "summary": "Standardized tasks and checker harnesses measuring end-to-end spec-to-proof synthesis across Verus, Lean, and Dafny.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["vericoding", "benchmark", "smt"],
    },
    {
        "id": "paper-kapilot-harnessllm-2026",
        "title": "KaPilot / HarnessLLM: Automated Proof Harness Generation for Verified Systems",
        "pillar": "vericoding_formal_proofs",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=KaPilot+HarnessLLM&searchtype=all",
        "summary": "Automates invariant scaffolding, counterexample minimization, and iterative verifier repair loops for agentic coding.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["harness", "proof-repair", "vericoding"],
    },
    {
        "id": "paper-cuverflo-2026",
        "title": "CuVerFlo: Verified GPU and Accelerator Compute Pipelines",
        "pillar": "vericoding_formal_proofs",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=CuVerFlo&searchtype=all",
        "summary": "Combines symbolic bounds checking with kernel-level synchronization proofs for high-throughput compute graphs.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["gpu", "verification", "compute"],
    },
    {
        "id": "repo-verus-lang",
        "title": "Verus: Verification Tool for Rust Programs",
        "pillar": "vericoding_formal_proofs",
        "kind": "repo",
        "year": 2025,
        "license": "MIT",
        "url": "https://github.com/verus-lang/verus",
        "summary": "SMT-backed Rust verification toolchain underpinning linear-type and capability proofs for SexOS crates.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["verus", "rust", "z3"],
    },
    # --- sasos_transactional_os ---
    {
        "id": "paper-erim-2019",
        "title": "ERIM: Secure, Efficient In-process Isolation with Protection Keys (MPK)",
        "pillar": "sasos_transactional_os",
        "kind": "paper",
        "year": 2019,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/abs/1801.06822",
        "summary": "Low-overhead intra-address-space domain isolation using hardware protection keys for fast safe/unsafe partitioning.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["mpk", "isolation", "sasos"],
    },
    {
        "id": "paper-hodor-2019",
        "title": "Hodor: Intra-Process Isolation for High-Throughput Data Plane Libraries",
        "pillar": "sasos_transactional_os",
        "kind": "paper",
        "year": 2019,
        "license": "CC-BY-4.0",
        "url": "https://www.usenix.org/conference/atc19/presentation/hedayati-hodor",
        "summary": "Protected library model enabling zero-copy IPC and safe fast-path transitions without full context switches.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["ipc", "isolation", "data-plane"],
    },
    {
        "id": "paper-flexos-2022",
        "title": "FlexOS: Towards Flexible OS Isolation",
        "pillar": "sasos_transactional_os",
        "kind": "paper",
        "year": 2022,
        "license": "CC-BY-4.0",
        "url": "https://dl.acm.org/doi/10.1145/3503222.3507759",
        "summary": "Configurable unikernel/SASOS isolation boundaries allowing compile-time selection of PKU, EPT, or type safety.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["flexos", "unikernel", "isolation"],
    },
    {
        "id": "paper-cherios-2020",
        "title": "CheriOS: Designing an Untrusted Single-Address-Space Capability Operating System",
        "pillar": "sasos_transactional_os",
        "kind": "paper",
        "year": 2020,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/abs/2003.01493",
        "summary": "Hardware-capability SASOS blueprint combining fine-grained spatial safety with microkernel-like compartmentalization.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["cheri", "capability", "sasos"],
    },
    {
        "id": "paper-agentsos-aegis-2026",
        "title": "AgentsOS / Aegis OS: Capability-Scoped Transactional Runtime for Autonomous Agents",
        "pillar": "sasos_transactional_os",
        "kind": "paper",
        "year": 2026,
        "license": "arXiv-perpetual",
        "url": "https://arxiv.org/search/?query=AgentsOS+Aegis+OS&searchtype=all",
        "summary": "Transactional syscall, rollback, and least-privilege capability semantics tailored for multi-agent OS workloads.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["agents", "transactions", "capabilities"],
    },
    {
        "id": "repo-apache-arrow-corpus",
        "title": "Apache Arrow Columnar Format for Zero-Copy Corpus Shards",
        "pillar": "sasos_transactional_os",
        "kind": "repo",
        "year": 2025,
        "license": "Apache-2.0",
        "url": "https://github.com/apache/arrow",
        "summary": "Apache-2.0 zero-copy IPC and columnar storage specification for transactional corpus and telemetry ingestion.",
        "target_consumers": ["soma", "zebra"],
        "tags": ["arrow", "zero-copy", "ipc"],
    },
)


class _ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that exits with status 1 (not 2) on usage errors."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _parse_allowlist(raw: str) -> tuple[str, ...]:
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError("license allowlist must contain at least one license")
    return items


def _is_valid_https_url(value: str) -> bool:
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return False
    try:
        parsed = urlparse(value)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return False
    return parsed.scheme == "https" and bool(hostname)


def validate_corpus(
    entries: Any,
    license_allowlist: tuple[str, ...] = DEFAULT_LICENSE_ALLOWLIST,
    *,
    enforce_allowlist: bool = True,
) -> list[str]:
    """Validate corpus entries and return a list of human-readable error strings."""
    errors: list[str] = []
    if not isinstance(entries, list):
        return [f"corpus root must be a JSON array, got {type(entries).__name__}"]

    allow = set(license_allowlist)
    seen_ids: set[str] = set()

    for idx, entry in enumerate(entries):
        prefix = f"entry[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: expected object, got {type(entry).__name__}")
            continue

        for field in REQUIRED_FIELDS:
            if field not in entry:
                errors.append(f"{prefix}: missing required field '{field}'")

        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            errors.append(f"{prefix}: 'id' must be a non-empty string")
        else:
            if entry_id in seen_ids:
                errors.append(f"{prefix}: duplicate id '{entry_id}'")
            else:
                seen_ids.add(entry_id)
            prefix = f"entry[{idx}:{entry_id}]"

        for str_field in ("title", "summary"):
            val = entry.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: '{str_field}' must be a non-empty string")

        pillar = entry.get("pillar")
        if pillar not in PILLARS:
            errors.append(
                f"{prefix}: invalid pillar {pillar!r} (expected one of {', '.join(PILLARS)})"
            )

        kind = entry.get("kind")
        if kind not in KINDS:
            errors.append(
                f"{prefix}: invalid kind {kind!r} (expected one of {', '.join(KINDS)})"
            )

        year = entry.get("year")
        if isinstance(year, bool) or not isinstance(year, int) or not (1960 <= year <= 2035):
            errors.append(f"{prefix}: 'year' must be an integer between 1960 and 2035")

        lic = entry.get("license")
        if not isinstance(lic, str) or not lic.strip():
            errors.append(f"{prefix}: 'license' must be a non-empty string")
        elif enforce_allowlist and lic not in allow:
            errors.append(
                f"{prefix}: license {lic!r} is not in allowlist ({', '.join(sorted(allow))})"
            )

        url = entry.get("url")
        if not isinstance(url, str) or not _is_valid_https_url(url):
            errors.append(f"{prefix}: 'url' must be a valid https:// URL, got {url!r}")

        consumers = entry.get("target_consumers")
        if (
            not isinstance(consumers, list)
            or not consumers
            or not all(isinstance(c, str) and c.strip() for c in consumers)
        ):
            errors.append(f"{prefix}: 'target_consumers' must be a non-empty list of strings")

        if "tags" in entry:
            tags = entry["tags"]
            if not isinstance(tags, list) or not all(
                isinstance(t, str) and t.strip() for t in tags
            ):
                errors.append(f"{prefix}: 'tags' must be a list of non-empty strings")

    return errors


def filter_corpus(
    entries: list[dict[str, Any]],
    *,
    pillar: str | None = None,
    kind: str | None = None,
    license_allowlist: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Filter entries by pillar, kind, and license allowlist."""
    allow = set(license_allowlist) if license_allowlist is not None else None
    result: list[dict[str, Any]] = []
    for entry in entries:
        if pillar is not None and entry.get("pillar") != pillar:
            continue
        if kind is not None and entry.get("kind") != kind:
            continue
        if allow is not None and entry.get("license") not in allow:
            continue
        result.append(entry)
    return result


def load_corpus(from_json: str | None) -> Any:
    """Load corpus entries from a JSON file or return the embedded registry."""
    if from_json is None:
        return [dict(item) for item in EMBEDDED_CORPUS]
    path = Path(from_json)
    text = path.read_text(encoding="utf-8")
    return json.loads(text)


def _md_escape(value: object) -> str:
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def _md_code(value: object) -> str:
    return _md_escape(value).replace("`", "\\`")


def render_markdown(entries: list[dict[str, Any]]) -> str:
    """Render corpus entries as a stable Markdown table."""
    lines = [
        "# SexOS Research & Open Training Corpus Registry",
        "",
        f"Total entries: {len(entries)}",
        "",
        "| ID | Year | Pillar | Kind | License | Title | URL |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        lines.append(
            f"| `{_md_code(e['id'])}` | {_md_escape(e['year'])} | `{_md_code(e['pillar'])}` "
            f"| `{_md_code(e['kind'])}` | `{_md_code(e['license'])}` "
            f"| {_md_escape(e['title'])} | {_md_escape(e['url'])} |"
        )
    return "\n".join(lines) + "\n"


def render_text(entries: list[dict[str, Any]]) -> str:
    """Render corpus entries as concise plain text."""
    lines = [f"{len(entries)} entries"]
    for e in entries:
        lines.append(
            f"  {e['id']:<34} [{e['pillar']}] ({e['kind']}, {e['license']}, {e['year']}) {e['title']}"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> _ArgumentParser:
    parser = _ArgumentParser(
        prog="research_corpus.py",
        description="Validate, filter, and export the SexOS open research & training corpus registry.",
    )
    parser.add_argument(
        "--pillar",
        choices=PILLARS,
        help="Filter entries to a single research pillar.",
    )
    parser.add_argument(
        "--kind",
        choices=KINDS,
        help="Filter entries to a single artifact kind (paper, dataset, repo).",
    )
    parser.add_argument(
        "--license-allowlist",
        default=",".join(DEFAULT_LICENSE_ALLOWLIST),
        help="Comma-separated list of permitted SPDX/open licenses.",
    )
    parser.add_argument(
        "--from-json",
        default=None,
        help="Load corpus entries from a custom JSON array instead of the built-in registry.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate schema, license allowlist, unique IDs, and https:// URLs.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    output_group.add_argument(
        "--markdown",
        action="store_true",
        help="Emit Markdown table output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        allowlist = _parse_allowlist(args.license_allowlist)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        raw_entries = load_corpus(args.from_json)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: failed to load corpus: {exc}", file=sys.stderr)
        return 1

    if args.validate or args.from_json is not None:
        errors = validate_corpus(
            raw_entries,
            license_allowlist=allowlist,
            enforce_allowlist=args.validate,
        )
        if errors:
            if args.json:
                print(
                    json.dumps(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "valid": False,
                            "errors": errors,
                            "count": 0,
                            "entries": [],
                        },
                        indent=2,
                    )
                )
            else:
                for err in errors:
                    print(f"validation error: {err}", file=sys.stderr)
            return 1

    if not isinstance(raw_entries, list):
        print(
            f"error: corpus root must be a JSON array, got {type(raw_entries).__name__}",
            file=sys.stderr,
        )
        return 1

    entries = filter_corpus(
        raw_entries,
        pillar=args.pillar,
        kind=args.kind,
        license_allowlist=allowlist,
    )

    if args.json:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pillars": list(PILLARS),
            "license_allowlist": list(allowlist),
            "count": len(entries),
            "entries": entries,
        }
        if args.validate:
            payload["valid"] = True
            payload["errors"] = []
        print(json.dumps(payload, indent=2))
    elif args.markdown:
        sys.stdout.write(render_markdown(entries))
    else:
        sys.stdout.write(render_text(entries))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
