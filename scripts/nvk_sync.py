#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unified Mesa NVK static-archive resolver for SexOS builds.

Reconciles the divergent env vars used by:
- ``apps/crossdress-vk/build.rs`` (``SEXOS_NVK_LIB_DIR``)
- ``apps/rays-house-rq/build.rs`` (``NVK_LIB_DIR``)

Resolution priority (first configured source wins; never silently falls
through a broken explicit env var):
1. ``SEXOS_NVK_LIB_DIR``
2. ``NVK_LIB_DIR``
3. ``<repo>/vendor/nvk-lib-*`` (sorted lexicographically descending)

Required archive files (present in both ``ports/mesa/bundle_nvk.sh`` and
``.github/workflows/mesa-nvk.yml``):
- ``libvulkan_nouveau.a`` (must be non-empty)
- ``libvulkan_nouveau.undefined.txt``

With ``--strict``, also requires the full CI branch manifest:
- ``nvk_platform.rs``
- ``SHA256SUMS``

If ``SHA256SUMS`` is present, every listed file's SHA-256 digest is verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]

CORE_FILES: tuple[str, ...] = (
    "libvulkan_nouveau.a",
    "libvulkan_nouveau.undefined.txt",
)
MANIFEST_FILES: tuple[str, ...] = (
    "nvk_platform.rs",
    "SHA256SUMS",
)
ENV_PRIORITY: tuple[str, ...] = ("SEXOS_NVK_LIB_DIR", "NVK_LIB_DIR")

ACTIONABLE_HINT = (
    "Set SEXOS_NVK_LIB_DIR (or NVK_LIB_DIR) to a checkout of branch "
    "vendor/nvk-lib-<commit> from .github/workflows/mesa-nvk.yml, or build "
    "one locally with ports/mesa/bundle_nvk.sh."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


def _verify_sha256sums(directory: Path) -> tuple[bool, set[str], list[str]]:
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file():
        return False, set(), []
    base = directory.resolve()
    errors: list[str] = []
    verified_names: set[str] = set()
    checked = 0
    for lineno, raw in enumerate(
        manifest.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            errors.append(f"SHA256SUMS:{lineno}: malformed line {raw!r}")
            continue
        expected, name = parts[0].lower(), parts[1].lstrip("*").strip()
        if not _SHA256_RE.fullmatch(expected):
            errors.append(f"SHA256SUMS:{lineno}: invalid sha256 digest {expected!r}")
            continue
        rel_path = Path(name)
        if not name or "\x00" in name or rel_path.is_absolute() or ".." in rel_path.parts:
            errors.append(f"SHA256SUMS:{lineno}: unsafe path {name!r}")
            continue
        candidate = directory / rel_path
        target = candidate.resolve()
        if not target.is_relative_to(base):
            errors.append(f"SHA256SUMS:{lineno}: path escapes archive directory: {name!r}")
            continue
        if not target.is_file():
            errors.append(f"SHA256SUMS:{lineno}: missing file {name}")
            continue
        actual = _sha256_file(target)
        checked += 1
        if actual != expected:
            errors.append(
                f"SHA256SUMS:{lineno}: checksum mismatch for {name} "
                f"(expected {expected}, got {actual})"
            )
            continue
        verified_names.add(target.relative_to(base).as_posix())
    if checked == 0 and not errors:
        errors.append("SHA256SUMS: contains no checksum entries")
    return (not errors and checked > 0), verified_names, errors


def validate_archive_dir(directory: Path, *, strict: bool = False) -> dict:
    """Validate an NVK archive directory and return a status dictionary."""
    resolved = directory.expanduser().resolve()
    required = CORE_FILES + MANIFEST_FILES if strict else CORE_FILES
    errors: list[str] = []
    present: list[str] = []
    missing: list[str] = []

    if not resolved.exists():
        errors.append(f"directory does not exist: {resolved}")
        missing = list(required)
        return {
            "ok": False,
            "path": str(resolved),
            "files": present,
            "missing": missing,
            "sha256_verified": False,
            "strict": strict,
            "errors": errors,
        }
    if not resolved.is_dir():
        errors.append(f"path is not a directory: {resolved}")
        missing = list(required)
        return {
            "ok": False,
            "path": str(resolved),
            "files": present,
            "missing": missing,
            "sha256_verified": False,
            "strict": strict,
            "errors": errors,
        }

    for name in required:
        fp = resolved / name
        if not fp.is_file():
            missing.append(name)
            errors.append(f"missing required archive file: {name}")
        elif name == "libvulkan_nouveau.a" and fp.stat().st_size == 0:
            errors.append("libvulkan_nouveau.a is empty (0 bytes)")
        else:
            present.append(name)

    for name in MANIFEST_FILES:
        if name not in required and (resolved / name).is_file():
            present.append(name)

    sha256_verified = False
    if (resolved / "SHA256SUMS").is_file():
        sha256_ok, verified_names, sum_errors = _verify_sha256sums(resolved)
        errors.extend(sum_errors)
        uncovered = sorted(
            name for name in required if name != "SHA256SUMS" and name not in verified_names
        )
        if uncovered:
            errors.append(
                "SHA256SUMS does not cover required file(s): " + ", ".join(uncovered)
            )
        sha256_verified = sha256_ok and not uncovered

    return {
        "ok": not errors,
        "path": str(resolved),
        "files": sorted(set(present)),
        "missing": missing,
        "sha256_verified": sha256_verified,
        "strict": strict,
        "errors": errors,
    }


def resolve_nvk(
    *,
    env: Mapping[str, str] | None = None,
    root: Path | None = None,
    strict: bool = False,
) -> dict:
    """Resolve and validate the NVK archive directory in priority order."""
    environ = os.environ if env is None else env
    repo = REPO_ROOT if root is None else Path(root).resolve()

    for var in ENV_PRIORITY:
        raw = environ.get(var, "").strip()
        if raw:
            result = validate_archive_dir(Path(raw), strict=strict)
            result["source"] = f"env:{var}"
            result["exports"] = (
                {
                    "NVK_LIB_DIR": result["path"],
                    "SEXOS_NVK_LIB_DIR": result["path"],
                }
                if result["ok"]
                else {}
            )
            if not result["ok"]:
                result["hint"] = ACTIONABLE_HINT
            return result

    vendor_dir = repo / "vendor"
    candidates = sorted(
        (p for p in vendor_dir.glob("nvk-lib-*") if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    ) if vendor_dir.is_dir() else []

    if candidates:
        fallback_result: dict | None = None
        for cand in candidates:
            res = validate_archive_dir(cand, strict=strict)
            res["source"] = f"vendor:{cand.name}"
            res["exports"] = (
                {
                    "NVK_LIB_DIR": res["path"],
                    "SEXOS_NVK_LIB_DIR": res["path"],
                }
                if res["ok"]
                else {}
            )
            if res["ok"]:
                return res
            if fallback_result is None:
                fallback_result = res
        assert fallback_result is not None
        fallback_result["errors"].append(
            f"no valid vendor/nvk-lib-* directory among: "
            + ", ".join(c.name for c in candidates)
        )
        fallback_result["hint"] = ACTIONABLE_HINT
        return fallback_result

    return {
        "ok": False,
        "source": "none",
        "path": None,
        "files": [],
        "missing": list(CORE_FILES + MANIFEST_FILES if strict else CORE_FILES),
        "sha256_verified": False,
        "strict": strict,
        "exports": {},
        "errors": [
            "no NVK archive directory found in SEXOS_NVK_LIB_DIR, "
            "NVK_LIB_DIR, or vendor/nvk-lib-*"
        ],
        "hint": ACTIONABLE_HINT,
    }


def format_env_exports(result: dict) -> str:
    """Render POSIX shell export lines for both NVK env var names."""
    exports = result["exports"]
    return "\n".join(
        f"export {name}={shlex.quote(exports[name])}"
        for name in ("NVK_LIB_DIR", "SEXOS_NVK_LIB_DIR")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nvk_sync.py",
        description=(
            "Resolve and validate the Mesa NVK static archive directory "
            "(priority: SEXOS_NVK_LIB_DIR -> NVK_LIB_DIR -> vendor/nvk-lib-*)."
        ),
        epilog=ACTIONABLE_HINT,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate archive completeness and print a status line (default).",
    )
    mode.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON resolution and validation output.",
    )
    mode.add_argument(
        "--env",
        action="store_true",
        help="Print shell exports for both NVK_LIB_DIR and SEXOS_NVK_LIB_DIR.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also require nvk_platform.rs and SHA256SUMS (full CI branch layout).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Override repository root when scanning vendor/nvk-lib-*.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = resolve_nvk(root=args.root, strict=args.strict)

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1

    if not result["ok"]:
        print(
            f"nvk_sync: ERROR ({result['source']}): " + "; ".join(result["errors"]),
            file=sys.stderr,
        )
        print(f"nvk_sync: {ACTIONABLE_HINT}", file=sys.stderr)
        return 1

    if args.env:
        print(format_env_exports(result))
        return 0

    sha = "sha256=ok" if result["sha256_verified"] else "sha256=unchecked"
    print(f"nvk_sync: OK ({result['source']}) {result['path']} [{sha}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
