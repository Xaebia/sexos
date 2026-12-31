#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Path-scoped QEMU gate planner and deterministic sexbuild Merkle cache key generator.

Maps changed repository paths to the minimal required set of SexOS CI QEMU gates,
computes a canonical `sexbuild` SHA-256 Merkle cache key (matching the domain
separators and balanced binary tree layout in `crates/sex-build/src/cache.rs`),
and enforces fail-safe full-suite fallback whenever kernel, ABI, workflow,
lockfile, toolchain, build-system, or unknown/unclassified paths change.

Zero external dependencies (Python 3 standard library only).

Examples:
  python3 scripts/ci_scoped_gates.py --files apps/gossip/src/main.rs --explain
  python3 scripts/ci_scoped_gates.py --base-ref origin/master --json
  python3 scripts/ci_scoped_gates.py --files servers/sex-media-srv/src/main.rs crates/sex-js/src/lib.rs --json --explain
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Iterable, Sequence

SCHEMA_VERSION = 1

# Canonical domain separators matching `crates/sex-build/src/cache.rs`.
MERKLE_EMPTY_DOMAIN = b"SEXBUILD-MERKLE-EMPTY-V1\0"
MERKLE_LEAF_DOMAIN = b"SEXBUILD-MERKLE-LEAF-V1\0"
MERKLE_NODE_DOMAIN = b"SEXBUILD-MERKLE-NODE-V1\0"
CI_CACHE_KEY_DOMAIN = b"SEXBUILD-CI-CACHE-KEY-V1\0"
VIRTUAL_FILE_DOMAIN = b"SEXBUILD-CI-VIRTUAL-PATH-V1\0"

# Unscoped QEMU gate jobs in `.github/workflows/ci.yml` that always run on code
# changes (deliberately excluded from `scripts/ci_paths.conf` per
# `scripts/ci/gate_programs.py`).
ALWAYS_RUN_QEMU_GATES: tuple[str, ...] = (
    "crash",
    "editions",
    "leaks",
    "wild-linker",
)

# Default scoped QEMU gate jobs in `.github/workflows/ci.yml` / `scripts/ci_paths.conf`
# (used if `--conf` is absent; overridden dynamically by parsing `ci_paths.conf`).
DEFAULT_SCOPED_QEMU_GATES: tuple[str, ...] = (
    "boot",
    "crossdress-linux",
    "denim-double",
    "desktop",
    "devices",
    "documents-pictures",
    "editor",
    "input-payload-proof",
    "js-jit",
    "latency",
    "media",
    "places",
    "productivity",
    "profiles",
    "programs",
    "reading",
    "recording",
    "terminal-editor",
    "truth",
    "web",
)

# Heavy toolchain / self-host jobs defined with plain input globs in `ci_paths.conf`.
DEFAULT_TOOLCHAIN_GATES: tuple[str, ...] = (
    "llvm-sexos",
    "native-cargo",
    "native-rustc",
    "wild-linker",
)

# Build-identity anchor files hashed into the deterministic `sexbuild` Merkle cache key.
ANCHOR_FILES: tuple[str, ...] = (
    "Cargo.lock",
    "rust-toolchain.toml",
    "sexos_build_spec.toml",
    "spec/abi_inputs.d",
    "x86_64-sex.json",
    "x86_64-sex-app.json",
    "x86_64-sex-std.json",
    "x86_64-sex-std-so.json",
    "aarch64-sex.json",
)

# ---------------------------------------------------------------------------
# Fail-safe full-suite fallback rules (evaluated FIRST, highest priority)
# ---------------------------------------------------------------------------

KERNEL_FALLBACK_PATTERNS: tuple[str, ...] = (
    "kernel",
    "kernel/**",
    "kernel-arm64",
    "kernel-arm64/**",
    "crates/sex-kernel-rules",
    "crates/sex-kernel-rules/**",
    "crates/sex-arch-aarch64",
    "crates/sex-arch-aarch64/**",
    "limine.cfg",
    "limine-bios.sys",
    "BOOT*.EFI",
    "build_initrd",
    "build_initrd/**",
    "build_payload.sh",
    "servers/sexinit",
    "servers/sexinit/**",
)

ABI_FALLBACK_PATTERNS: tuple[str, ...] = (
    "spec",
    "spec/**",
    "sexos_contract.toml",
    "crates/sex-pdx",
    "crates/sex-pdx/**",
    "crates/sex-crt",
    "crates/sex-crt/**",
    "crates/sex-libc",
    "crates/sex-libc/**",
    "crates/sex-std",
    "crates/sex-std/**",
    "crates/sex-app",
    "crates/sex-app/**",
    "crates/sex-program-rules",
    "crates/sex-program-rules/**",
    "crates/sex-init",
    "crates/sex-init/**",
    "crates/sex-io-ring",
    "crates/sex-io-ring/**",
    "crates/sex-config",
    "crates/sex-config/**",
    "crates/sex-net-config",
    "crates/sex-net-config/**",
    "crates/sex-trust-config",
    "crates/sex-trust-config/**",
    "crates/sex-object-model",
    "crates/sex-object-model/**",
    "relibc",
    "relibc/**",
    "sex-rt",
    "sex-rt/**",
    "sdk",
    "sdk/**",
)

WORKFLOW_FALLBACK_PATTERNS: tuple[str, ...] = (
    ".github",
    ".github/**",
    "Makefile",
    "Dockerfile",
    "sexos_build_spec.toml",
    "scripts/ci",
    "scripts/ci/**",
    "scripts/ci_paths.sh",
    "scripts/ci_paths.conf",
    "scripts/ci_scope.sh",
    "scripts/ci_scoped_gates.py",
    "scripts/entrypoint_build.sh",
    "scripts/master_runtime_gate.sh",
    "scripts/update_abi_hashes.sh",
    "scripts/sex_std_source.py",
    "scripts/install_program.py",
    "scripts/key_bytes.py",
    "tools/sexbuild",
    "tools/sexbuild/**",
    "crates/sex-build",
    "crates/sex-build/**",
    "crates/sex-build-gpu",
    "crates/sex-build-gpu/**",
)

LOCKFILE_TOOLCHAIN_FALLBACK_PATTERNS: tuple[str, ...] = (
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo",
    ".cargo/**",
    "x86_64-sex*.json",
    "aarch64-sex.json",
    "patches/rust-std",
    "patches/rust-std/**",
    "vendor",
    "vendor/**",
)

# ---------------------------------------------------------------------------
# Organ-scoped QEMU gate mappings (for userland servers & domain crates)
# ---------------------------------------------------------------------------
# Each entry maps `(organ_id, path_patterns, required_scoped_gates)`.
# Note: Any file pinned in `spec/abi_inputs.d/*.sha256` is intercepted by the ABI
# fallback check BEFORE organ rules are evaluated.

ORGAN_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "organ:display-gpu",
        (
            "servers/sexdisplay/**",
            "servers/sexgpu-nv/**",
            "crates/sex-gpu-*/**",
            "crates/sex-kms/**",
            "crates/sex-gl/**",
            "crates/sex-3d/**",
            "crates/sex-scene-gpu/**",
            "crates/sex-graphics/**",
            "crates/sex-canvas/**",
            "crates/sex-satin/**",
            "crates/sex-multipass/**",
            "purple-scanout/**",
        ),
        ("boot", "desktop", "documents-pictures", "latency", "recording", "truth"),
    ),
    (
        "organ:desktop-shell",
        (
            "servers/silk-shell/**",
            "servers/silkbar/**",
            "servers/ui/**",
            "servers/tuxedo/**",
            "crates/silk-client/**",
            "crates/silkbar-model/**",
            "crates/sex-theme/**",
            "crates/sex-icons/**",
            "crates/sex-font/**",
            "crates/sex-ime/**",
            "crates/sex-egui/**",
            "crates/sex-shape/**",
            "crates/sex-l10n/**",
            "crates/spindle-panes/**",
            "crates/spindle-shell/**",
            "crates/filigree-core/**",
            "crates/tailor-core/**",
        ),
        ("boot", "desktop", "latency", "terminal-editor", "truth"),
    ),
    (
        "organ:input",
        (
            "servers/sexinput/**",
            "crates/sex-keymap/**",
            "crates/sex-hid-*/**",
        ),
        ("boot", "desktop", "devices", "input-payload-proof", "latency", "truth"),
    ),
    (
        "organ:network",
        (
            "servers/sexnet/**",
            "servers/sex-comms/**",
            "servers/sex-debrid/**",
            "servers/sex-edge/**",
            "crates/sex-net/**",
            "crates/sex-tls/**",
            "crates/sex-http/**",
            "crates/sex-fetch/**",
            "crates/sex-wifi/**",
            "crates/sex-wifi-rtw/**",
            "crates/sex-wg/**",
            "crates/sex-ntp/**",
            "crates/sex-ssh/**",
            "crates/sex-dtls/**",
            "crates/sex-ice/**",
            "crates/sex-rtc/**",
            "crates/sex-rtp/**",
            "crates/sex-sdp/**",
            "crates/sex-srtp/**",
            "crates/sex-bt/**",
            "crates/sex-torrent/**",
            "crates/sex-comms/**",
            "crates/sex-debrid/**",
            "crates/sex-edge/**",
            "crates/sex-mesh/**",
            "crates/sex-kdeconnect/**",
            "crates/sex-rfb/**",
            "crates/sexgate-core/**",
            "crates/tether-proto/**",
            "crates/loom-*/**",
        ),
        ("boot", "devices", "places", "reading", "truth", "web"),
    ),
    (
        "organ:web-js",
        (
            "crates/sex-web/**",
            "crates/sex-html/**",
            "crates/sex-js/**",
            "crates/sex-wasm/**",
            "crates/sex-webaudio/**",
            "crates/sex-cobrowse/**",
            "crates/sex-shields/**",
            "crates/sex-extensions/**",
            "crates/sex-xml/**",
            "crates/sex-feed/**",
            "crates/voyeur/**",
        ),
        ("desktop", "js-jit", "reading", "truth", "web"),
    ),
    (
        "organ:storage-fs",
        (
            "servers/sexfiles/**",
            "servers/sexstore/**",
            "servers/sexshop/**",
            "servers/sex-vault/**",
            "crates/sexfs/**",
            "crates/sex-disk/**",
            "crates/sex-diskimage/**",
            "crates/sex-volumes/**",
            "crates/sex-pkg/**",
            "crates/sex-archive/**",
            "crates/sex-vault/**",
            "crates/sex-crypt/**",
            "crates/leeloo-*/**",
            "tools/sexfs-fsck/**",
            "tools/sexpkg/**",
        ),
        ("boot", "devices", "profiles", "programs", "truth"),
    ),
    (
        "organ:devices-hw",
        (
            "servers/sexusb/**",
            "servers/sexacpi/**",
            "servers/sexuvc/**",
            "servers/saddle/**",
            "crates/sex-uvc/**",
            "crates/sex-hwdb/**",
            "crates/sex-hotplug/**",
            "crates/sex-hotswap/**",
            "crates/sex-iommu/**",
            "crates/sex-pcipm/**",
            "crates/sex-amd-pm/**",
            "crates/sex-thunderbolt/**",
            "crates/sex-laptop/**",
            "crates/sex-i2c-dw/**",
            "crates/sex-imsm/**",
            "crates/sex-vmd/**",
            "crates/sex-rt721/**",
            "crates/sex-hda-realtek/**",
            "crates/sex-sof/**",
            "crates/sex-idle/**",
            "crates/sex-time/**",
            "crates/corset-core/**",
        ),
        ("boot", "devices", "profiles", "truth"),
    ),
    (
        "organ:media-audio",
        (
            "servers/sex-media-srv/**",
            "servers/sexbell/**",
            "crates/sex-media/**",
            "crates/sex-media-srv/**",
            "crates/sex-codecs/**",
            "crates/sex-image/**",
            "crates/sex-color/**",
            "crates/sex-splice/**",
            "crates/sex-youtube/**",
            "crates/sex-kodi/**",
            "crates/sex-episodes/**",
            "crates/sex-voice/**",
            "crates/sex-speech/**",
            "crates/moan-*/**",
            "crates/cabaret-*/**",
            "crates/gaze-*/**",
            "crates/serenade-core/**",
        ),
        ("documents-pictures", "media", "programs", "recording", "truth"),
    ),
    (
        "organ:editor-text",
        (
            "servers/quil/**",
            "crates/quil-core/**",
            "crates/quil-ui/**",
            "crates/vellum-edit/**",
            "crates/sex-textedit/**",
            "crates/sex-spell/**",
            "crates/sex-vt/**",
        ),
        ("editor", "productivity", "terminal-editor", "truth"),
    ),
    (
        "organ:productivity-docs",
        (
            "crates/batik-core/**",
            "crates/burlesque-core/**",
            "crates/sex-office/**",
            "crates/sex-calendar/**",
            "crates/sex-ebook/**",
            "crates/sex-print/**",
            "crates/sex-mail/**",
            "crates/sex-dav/**",
            "crates/sex-vcard/**",
            "crates/sex-map/**",
            "crates/sex-organize/**",
        ),
        ("documents-pictures", "places", "productivity", "reading", "truth"),
    ),
    (
        "organ:virtualization",
        (
            "crates/drag-vmm/**",
            "crates/sex-crossdress/**",
            "tools/crossdress-linux/**",
        ),
        ("crossdress-linux", "devices", "truth"),
    ),
    (
        "organ:denim-memory",
        (
            "servers/denim/**",
            "crates/denim/**",
            "crates/sexc-pool/**",
        ),
        ("boot", "denim-double", "profiles", "truth"),
    ),
    (
        "organ:agent-ops",
        (
            "servers/sex-agent/**",
            "crates/sex-agent/**",
            "crates/sex-acp/**",
            "crates/sex-ops/**",
            "crates/aftercare-core/**",
            "crates/chastity-core/**",
            "crates/climax-core/**",
            "crates/polyamour-*/**",
            "crates/shuttle/**",
        ),
        ("desktop", "programs", "truth"),
    ),
)

# Standalone scripts/tests that do not alter QEMU runtime images when modified.
SELFHOST_SCRIPT_PATTERNS: tuple[str, ...] = (
    "scripts/selfbuild/**",
    "scripts/selfhost_rustc_gate.sh",
    "patches/rustc-sexos/**",
    "patches/cargo-sexos/**",
    "patches/llvm-sexos/**",
    "tools/selfbuild/**",
)

UNIT_TEST_ONLY_PATTERNS: tuple[str, ...] = (
    "scripts/tests/test_ci_scoped_gates.py",
    "scripts/tests/test_ci_paths.py",
    "scripts/tests/test_ci_scope.py",
    "scripts/tests/test_selfbuild_llvm.py",
)


@dataclass(frozen=True)
class CiPathsConf:
    """Parsed view of `scripts/ci_paths.conf`."""

    plain_jobs: dict[str, tuple[str, ...]]
    signed_jobs: dict[str, tuple[tuple[str, str], ...]]


@dataclass(frozen=True)
class PathDecision:
    """Per-path classification trace used in JSON output and `--explain`."""

    path: str
    classification: str
    reason: str
    gates: tuple[str, ...]
    toolchain_gates: tuple[str, ...]
    forces_full_fallback: bool = False


@dataclass(frozen=True)
class GatePlan:
    """Complete path-scoped CI gate execution plan and Merkle cache key."""

    event: str
    scope: str
    full_fallback: bool
    fallback_reasons: tuple[dict[str, str], ...]
    changed_files: tuple[str, ...]
    matched_organs: tuple[str, ...]
    required_gates: tuple[str, ...]
    scoped_qemu_gates: tuple[str, ...]
    always_run_qemu_gates: tuple[str, ...]
    toolchain_gates: tuple[str, ...]
    skipped_gates: tuple[str, ...]
    skip_csv: str
    merkle_cache_key: str
    merkle_digest: str
    anchor_merkle_root: str
    changes_merkle_root: str
    path_decisions: tuple[PathDecision, ...]

    def to_dict(self, include_explain: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "event": self.event,
            "scope": self.scope,
            "full_fallback": self.full_fallback,
            "fallback_reasons": list(self.fallback_reasons),
            "changed_files": list(self.changed_files),
            "matched_organs": list(self.matched_organs),
            "required_gates": list(self.required_gates),
            "scoped_qemu_gates": list(self.scoped_qemu_gates),
            "always_run_qemu_gates": list(self.always_run_qemu_gates),
            "toolchain_gates": list(self.toolchain_gates),
            "skipped_gates": list(self.skipped_gates),
            "skip_csv": self.skip_csv,
            "merkle_cache_key": self.merkle_cache_key,
            "merkle_digest": self.merkle_digest,
            "anchor_merkle_root": self.anchor_merkle_root,
            "changes_merkle_root": self.changes_merkle_root,
            "path_decisions": [
                {
                    "path": d.path,
                    "classification": d.classification,
                    "reason": d.reason,
                    "gates": list(d.gates),
                    "toolchain_gates": list(d.toolchain_gates),
                    "forces_full_fallback": d.forces_full_fallback,
                }
                for d in self.path_decisions
            ],
        }
        if include_explain:
            payload["explain_lines"] = format_explanation(self).splitlines()
        return payload


# ---------------------------------------------------------------------------
# Glob & path utilities
# ---------------------------------------------------------------------------


def normalize_path(raw: str) -> str:
    """Normalize a repository-relative path to canonical POSIX form."""
    text = raw.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    while "//" in text:
        text = text.replace("//", "/")
    if text != "/" and text.endswith("/"):
        text = text.rstrip("/")
    return text


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX path against a glob pattern (`*` crosses `/` like bash `[[ == ]]`)."""
    # Normalize `**/` to `*` because fnmatch `*` already crosses `/`.
    normalized_pat = pattern.replace("/**/", "/*").replace("/**", "/*")
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        if path == prefix or path.startswith(prefix + "/") or fnmatch.fnmatchcase(path, prefix):
            return True
    return fnmatch.fnmatchcase(path, normalized_pat)


def matches_any(path: str, patterns: Iterable[str]) -> str | None:
    """Return the first matching pattern for `path`, or `None`."""
    for pat in patterns:
        if glob_match(path, pat):
            return pat
    return None


# ---------------------------------------------------------------------------
# Canonical `sexbuild` SHA-256 Merkle tree (mirrors `crates/sex-build/src/cache.rs`)
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _len_prefixed(data: bytes) -> bytes:
    return struct.pack("<Q", len(data)) + data


def compute_merkle_root(entries: Sequence[tuple[str, bytes]]) -> bytes:
    """Compute canonical balanced binary SHA-256 Merkle root.

    Matches `sex_build::cache::compute_merkle_root`:
    - Empty input -> `SHA-256(b"SEXBUILD-MERKLE-EMPTY-V1\\0")`.
    - Entries sorted deterministically by `(path, content_digest)`.
    - Leaf hash = `SHA-256(b"SEXBUILD-MERKLE-LEAF-V1\\0" || u64_le(len(path)) || path || digest)`.
    - Internal node = `SHA-256(b"SEXBUILD-MERKLE-NODE-V1\\0" || left || right)`,
      duplicating the last node on odd-sized levels.
    """
    if not entries:
        return _sha256_bytes(MERKLE_EMPTY_DOMAIN)

    sorted_entries = sorted(entries, key=lambda item: (item[0], item[1]))
    level: list[bytes] = []
    for path, content_digest in sorted_entries:
        if len(content_digest) != 32:
            raise ValueError(f"Merkle leaf digest for {path!r} must be 32 bytes")
        h = hashlib.sha256()
        h.update(MERKLE_LEAF_DOMAIN)
        h.update(_len_prefixed(path.encode("utf-8")))
        h.update(content_digest)
        level.append(h.digest())

    while len(level) > 1:
        nxt: list[bytes] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            h = hashlib.sha256()
            h.update(MERKLE_NODE_DOMAIN)
            h.update(left)
            h.update(right)
            nxt.append(h.digest())
        level = nxt

    return level[0]


def hash_repo_file(repo_root: Path, rel_path: str) -> bytes:
    """Return content SHA-256 for an existing file, or deterministic virtual digest if absent."""
    full_path = repo_root / rel_path
    if full_path.is_file():
        h = hashlib.sha256()
        with full_path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                h.update(chunk)
        return h.digest()
    h = hashlib.sha256()
    h.update(VIRTUAL_FILE_DOMAIN)
    h.update(_len_prefixed(rel_path.encode("utf-8")))
    return h.digest()


def compute_sexbuild_cache_key(
    repo_root: Path,
    changed_files: Sequence[str],
    scope: str,
    required_gates: Sequence[str],
) -> tuple[str, str, str, str]:
    """Compute `(cache_key, full_digest_hex, anchor_root_hex, changes_root_hex)`."""
    anchor_entries: list[tuple[str, bytes]] = []
    for rel in ANCHOR_FILES:
        target = repo_root / rel
        if target.is_file():
            anchor_entries.append((rel, hash_repo_file(repo_root, rel)))
        elif target.is_dir():
            for shard in sorted(target.iterdir()):
                if shard.is_file() and shard.name.endswith(".sha256"):
                    shard_rel = shard.relative_to(repo_root).as_posix()
                    anchor_entries.append((shard_rel, hash_repo_file(repo_root, shard_rel)))
    anchor_root = compute_merkle_root(anchor_entries)

    change_entries = [(rel, hash_repo_file(repo_root, rel)) for rel in sorted(set(changed_files))]
    changes_root = compute_merkle_root(change_entries)

    h = hashlib.sha256()
    h.update(CI_CACHE_KEY_DOMAIN)
    h.update(anchor_root)
    h.update(changes_root)
    h.update(_len_prefixed(scope.encode("utf-8")))
    gates_joined = ",".join(sorted(set(required_gates))).encode("utf-8")
    h.update(_len_prefixed(gates_joined))
    digest_hex = h.hexdigest()

    cache_key = f"sexbuild-v1-{scope}-{digest_hex[:16]}"
    return cache_key, digest_hex, anchor_root.hex(), changes_root.hex()


# ---------------------------------------------------------------------------
# Repository metadata loaders (`ci_paths.conf`, `spec/abi_inputs.d`, git)
# ---------------------------------------------------------------------------


def load_ci_paths_conf(conf_path: Path) -> CiPathsConf:
    """Parse `scripts/ci_paths.conf` into plain-pattern jobs and signed (+/-) jobs."""
    plain: dict[str, list[str]] = {}
    signed: dict[str, list[tuple[str, str]]] = {}

    if not conf_path.is_file():
        return CiPathsConf(
            plain_jobs={j: () for j in DEFAULT_TOOLCHAIN_GATES},
            signed_jobs={j: () for j in DEFAULT_SCOPED_QEMU_GATES},
        )

    for raw_line in conf_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        job, pattern = parts[0], parts[1].strip()
        if pattern.startswith(("+", "-")):
            signed.setdefault(job, []).append((pattern[0], pattern[1:]))
        else:
            plain.setdefault(job, []).append(pattern)

    return CiPathsConf(
        plain_jobs={k: tuple(v) for k, v in plain.items()},
        signed_jobs={k: tuple(v) for k, v in signed.items()},
    )


def load_abi_input_paths(repo_root: Path) -> frozenset[str]:
    """Read exact ABI input paths from `spec/abi_inputs.d/*.sha256` (or legacy `spec/abi_inputs.sha256`)."""
    paths: set[str] = set()
    abi_dir = repo_root / "spec/abi_inputs.d"
    if abi_dir.is_dir():
        for shard in sorted(abi_dir.iterdir()):
            if not shard.is_file() or not shard.name.endswith(".sha256"):
                continue
            for line in shard.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2:
                    paths.add(normalize_path(parts[1]))
        return frozenset(paths)
    abi_file = repo_root / "spec/abi_inputs.sha256"
    if not abi_file.is_file():
        return frozenset()
    for line in abi_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            paths.add(normalize_path(parts[1]))
    return frozenset(paths)


def is_doc_referenced_by_code(repo_root: Path, rel_path: str) -> bool:
    """Mirror `scripts/ci_scope.sh`: a doc named by non-doc code counts as code."""
    if not (repo_root / ".git").exists():
        return False
    basename = Path(rel_path).name
    if not basename:
        return False
    proc = subprocess.run(
        ["git", "grep", "-q", "-F", "-e", basename, "--", ".", ":!docs", ":!*.md", ":!scripts/tests"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def git_changed_files(repo_root: Path, base_ref: str, head_ref: str = "HEAD") -> list[str] | None:
    """Return changed file paths from `git diff --no-renames --name-only base_ref head_ref`.

    Returns `None` when git fails (triggering fail-safe full fallback).
    """
    proc = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", base_ref, head_ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [normalize_path(line) for line in proc.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Core Gate Planner
# ---------------------------------------------------------------------------


def _eval_plain_toolchain_jobs(path: str, conf: CiPathsConf) -> tuple[str, ...]:
    matched: list[str] = []
    for job, patterns in sorted(conf.plain_jobs.items()):
        if any(glob_match(path, pat) for pat in patterns):
            matched.append(job)
    return tuple(matched)


def _eval_signed_app_jobs(path: str, conf: CiPathsConf) -> tuple[str, ...]:
    """Evaluate `scripts/ci_paths.conf` +/- rules for an `apps/` path."""
    matched: list[str] = []
    for job, rules in sorted(conf.signed_jobs.items()):
        decision = "+"
        for sign, pat in rules:
            if glob_match(path, pat):
                decision = sign
                break
        if decision == "+":
            matched.append(job)
    return tuple(matched)


def _is_pure_doc_path(path: str) -> bool:
    return path.startswith("docs/") or path.endswith(".md")


def _app_name_from_path(path: str) -> str | None:
    m = re.match(r"^apps/([^/]+)(?:/.*)?$", path)
    return m.group(1) if m else None


def plan_gates(
    changed_files: Sequence[str] | None,
    *,
    repo_root: Path,
    conf_path: Path | None = None,
    event: str = "pull_request",
) -> GatePlan:
    """Plan minimal required QEMU gates and compute deterministic Merkle cache key."""
    conf = load_ci_paths_conf(conf_path or (repo_root / "scripts/ci_paths.conf"))
    all_scoped_gates = tuple(sorted(conf.signed_jobs.keys() or DEFAULT_SCOPED_QEMU_GATES))
    all_toolchain_gates = tuple(sorted(conf.plain_jobs.keys() or DEFAULT_TOOLCHAIN_GATES))
    abi_pinned_paths = load_abi_input_paths(repo_root)

    # Normalize & deduplicate inputs.
    norm_files: tuple[str, ...] = (
        tuple(sorted({normalize_path(p) for p in changed_files if p and normalize_path(p)}))
        if changed_files is not None
        else ()
    )

    fallback_reasons: list[dict[str, str]] = []
    decisions: list[PathDecision] = []
    scoped_needed: set[str] = set()
    toolchain_needed: set[str] = set()
    matched_organs: set[str] = set()
    has_code_change = False

    # 1. Event-level fail-safe (mirrors `ci_scope.sh` / `ci_paths.sh`).
    if event not in ("pull_request", "merge_group"):
        fallback_reasons.append(
            {
                "path": "*",
                "category": "event",
                "reason": f"event '{event}' always requires the full gate suite",
            }
        )

    # 2. Unreadable or empty diff -> fail-safe full fallback.
    if changed_files is None:
        fallback_reasons.append(
            {
                "path": "*",
                "category": "diff_unreadable",
                "reason": "git diff failed or base ref is unreadable; enforcing full-suite fallback",
            }
        )
    elif not norm_files:
        fallback_reasons.append(
            {
                "path": "*",
                "category": "empty_diff",
                "reason": "no changed paths supplied; enforcing fail-safe full-suite fallback",
            }
        )

    # 3. Classify each changed path in strict priority order:
    #    (a) Kernel / ABI / Workflow / Lockfile-Toolchain fallback (highest priority)
    #    (b) Pure docs / ledger (unless referenced by code -> fallback)
    #    (c) Selfbuild / unit-test-only scripts (no QEMU image change unless toolchain triggered)
    #    (d) `apps/<name>` via `scripts/ci_paths.conf` +/- launch graph
    #    (e) Userland organs (`servers/*`, domain `crates/*`, scoped `tools/*`)
    #    (f) Unknown / unclassified path -> fail-safe full fallback!
    for path in norm_files:
        tc_hits = _eval_plain_toolchain_jobs(path, conf)
        toolchain_needed.update(tc_hits)

        # (a) Fail-safe fallback checks (highest precedence!)
        pat = matches_any(path, KERNEL_FALLBACK_PATTERNS)
        if pat is not None:
            abi_note = " (also pinned in spec/abi_inputs.d)" if path in abi_pinned_paths else ""
            reason = f"matches kernel/boot-critical pattern '{pat}'{abi_note}"
            fallback_reasons.append({"path": path, "category": "kernel", "reason": reason})
            decisions.append(
                PathDecision(
                    path=path,
                    classification="fallback:kernel",
                    reason=reason,
                    gates=all_scoped_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=True,
                )
            )
            has_code_change = True
            continue

        if path in abi_pinned_paths:
            reason = "listed in spec/abi_inputs.d (pinned ABI input)"
            fallback_reasons.append({"path": path, "category": "abi", "reason": reason})
            decisions.append(
                PathDecision(
                    path=path,
                    classification="fallback:abi",
                    reason=reason,
                    gates=all_scoped_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=True,
                )
            )
            has_code_change = True
            continue

        pat = matches_any(path, ABI_FALLBACK_PATTERNS)
        if pat is not None:
            reason = f"matches shared ABI/runtime pattern '{pat}'"
            fallback_reasons.append({"path": path, "category": "abi", "reason": reason})
            decisions.append(
                PathDecision(
                    path=path,
                    classification="fallback:abi",
                    reason=reason,
                    gates=all_scoped_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=True,
                )
            )
            has_code_change = True
            continue

        pat = matches_any(path, WORKFLOW_FALLBACK_PATTERNS)
        if pat is not None:
            reason = f"matches CI workflow/build-orchestration pattern '{pat}'"
            fallback_reasons.append({"path": path, "category": "workflow", "reason": reason})
            decisions.append(
                PathDecision(
                    path=path,
                    classification="fallback:workflow",
                    reason=reason,
                    gates=all_scoped_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=True,
                )
            )
            has_code_change = True
            continue

        pat = matches_any(path, LOCKFILE_TOOLCHAIN_FALLBACK_PATTERNS)
        if pat is not None:
            reason = f"matches lockfile/toolchain/target-spec pattern '{pat}'"
            fallback_reasons.append({"path": path, "category": "lockfile", "reason": reason})
            decisions.append(
                PathDecision(
                    path=path,
                    classification="fallback:lockfile",
                    reason=reason,
                    gates=all_scoped_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=True,
                )
            )
            has_code_change = True
            continue

        # (b) Documentation / ledger paths
        if _is_pure_doc_path(path):
            if is_doc_referenced_by_code(repo_root, path):
                reason = "documentation file is referenced by non-doc code (include_str!/fixture)"
                fallback_reasons.append({"path": path, "category": "code_referenced_doc", "reason": reason})
                decisions.append(
                    PathDecision(
                        path=path,
                        classification="fallback:code_referenced_doc",
                        reason=reason,
                        gates=all_scoped_gates,
                        toolchain_gates=tc_hits,
                        forces_full_fallback=True,
                    )
                )
                has_code_change = True
            else:
                decisions.append(
                    PathDecision(
                        path=path,
                        classification="docs",
                        reason="documentation-only path not referenced by code",
                        gates=(),
                        toolchain_gates=tc_hits,
                        forces_full_fallback=False,
                    )
                )
            continue

        # (c) Self-host toolchain / CI unit-test scripts (scoped cleanly)
        pat = matches_any(path, UNIT_TEST_ONLY_PATTERNS)
        if pat is not None:
            has_code_change = True
            matched_organs.add("organ:ci-host-tests")
            decisions.append(
                PathDecision(
                    path=path,
                    classification="ci:unit-test",
                    reason=f"host CI unit test '{pat}' (no guest image impact)",
                    gates=(),
                    toolchain_gates=tc_hits,
                    forces_full_fallback=False,
                )
            )
            continue

        pat = matches_any(path, SELFHOST_SCRIPT_PATTERNS)
        if pat is not None:
            has_code_change = True
            matched_organs.add("organ:selfbuild-toolchain")
            decisions.append(
                PathDecision(
                    path=path,
                    classification="toolchain:selfbuild",
                    reason=f"self-build toolchain input matching '{pat}'",
                    gates=(),
                    toolchain_gates=tc_hits,
                    forces_full_fallback=False,
                )
            )
            continue

        # (d) App changes (`apps/<name>/**` or bare `apps/<name>`)
        app_name = _app_name_from_path(path)
        if app_name is not None:
            has_code_change = True
            app_gates = _eval_signed_app_jobs(path, conf)
            scoped_needed.update(app_gates)
            matched_organs.add(f"app:{app_name}")
            decisions.append(
                PathDecision(
                    path=path,
                    classification=f"app:{app_name}",
                    reason=f"app '{app_name}' mapped via ci_paths.conf ({len(app_gates)} scoped gate(s))",
                    gates=app_gates,
                    toolchain_gates=tc_hits,
                    forces_full_fallback=False,
                )
            )
            continue

        # (e) Organ-scoped server / domain-crate / tool paths
        organ_matched = False
        for organ_id, patterns, organ_gates in ORGAN_RULES:
            matched_pat = matches_any(path, patterns)
            if matched_pat is not None:
                has_code_change = True
                valid_organ_gates = tuple(g for g in organ_gates if g in all_scoped_gates)
                scoped_needed.update(valid_organ_gates)
                matched_organs.add(organ_id)
                decisions.append(
                    PathDecision(
                        path=path,
                        classification=organ_id,
                        reason=f"matches {organ_id} pattern '{matched_pat}'",
                        gates=valid_organ_gates,
                        toolchain_gates=tc_hits,
                        forces_full_fallback=False,
                    )
                )
                organ_matched = True
                break
        if organ_matched:
            continue

        # (f) Unknown / unclassified path -> fail-safe full-suite fallback!
        has_code_change = True
        reason = "unclassified path not covered by any narrow app/organ/docs rule; enforcing full-suite fallback"
        fallback_reasons.append({"path": path, "category": "unknown", "reason": reason})
        decisions.append(
            PathDecision(
                path=path,
                classification="fallback:unknown",
                reason=reason,
                gates=all_scoped_gates,
                toolchain_gates=tc_hits,
                forces_full_fallback=True,
            )
        )

    # Assemble final gate sets.
    full_fallback = len(fallback_reasons) > 0
    if full_fallback:
        scope = "full"
        final_scoped = set(all_scoped_gates)
        final_always = set(ALWAYS_RUN_QEMU_GATES)
        final_toolchain = set(all_toolchain_gates) if event not in ("pull_request", "merge_group") else set(toolchain_needed)
    elif not has_code_change:
        scope = "docs"
        final_scoped = set()
        final_always = set()
        final_toolchain = set(toolchain_needed)
    else:
        scope = "scoped"
        final_scoped = set(scoped_needed)
        final_always = set(ALWAYS_RUN_QEMU_GATES)
        final_toolchain = set(toolchain_needed)

    required_gates = tuple(sorted(final_always | final_scoped | final_toolchain))
    all_known_gates = set(all_scoped_gates) | set(ALWAYS_RUN_QEMU_GATES) | set(all_toolchain_gates)
    skipped_gates = tuple(sorted(all_known_gates - set(required_gates)))
    skip_csv = "," + ",".join(skipped_gates) + "," if skipped_gates else ","

    cache_key, merkle_digest, anchor_root, changes_root = compute_sexbuild_cache_key(
        repo_root=repo_root,
        changed_files=norm_files,
        scope=scope,
        required_gates=required_gates,
    )

    return GatePlan(
        event=event,
        scope=scope,
        full_fallback=full_fallback,
        fallback_reasons=tuple(fallback_reasons),
        changed_files=norm_files,
        matched_organs=tuple(sorted(matched_organs)),
        required_gates=required_gates,
        scoped_qemu_gates=tuple(sorted(final_scoped)),
        always_run_qemu_gates=tuple(sorted(final_always)),
        toolchain_gates=tuple(sorted(final_toolchain)),
        skipped_gates=skipped_gates,
        skip_csv=skip_csv,
        merkle_cache_key=cache_key,
        merkle_digest=merkle_digest,
        anchor_merkle_root=anchor_root,
        changes_merkle_root=changes_root,
        path_decisions=tuple(decisions),
    )


# ---------------------------------------------------------------------------
# Output formatters & CLI entrypoint
# ---------------------------------------------------------------------------


def format_summary(plan: GatePlan) -> str:
    lines = [
        f"scope={plan.scope}",
        f"full_fallback={'true' if plan.full_fallback else 'false'}",
        f"required_gates={','.join(plan.required_gates)}",
        f"skipped_gates={','.join(plan.skipped_gates)}",
        f"skip_csv={plan.skip_csv}",
        f"merkle_cache_key={plan.merkle_cache_key}",
    ]
    return "\n".join(lines)


def format_explanation(plan: GatePlan) -> str:
    lines = [
        f"SexOS Path-Scoped QEMU Gate Plan (event={plan.event})",
        f"  Scope:             {plan.scope}",
        f"  Full fallback:     {'YES' if plan.full_fallback else 'no'}",
        f"  Changed files:     {len(plan.changed_files)}",
        f"  Matched organs:    {', '.join(plan.matched_organs) if plan.matched_organs else '(none)'}",
        f"  Required gates ({len(plan.required_gates)}): {', '.join(plan.required_gates) if plan.required_gates else '(none)'}",
        f"  Skipped gates ({len(plan.skipped_gates)}):  {', '.join(plan.skipped_gates) if plan.skipped_gates else '(none)'}",
        f"  Skip CSV:          {plan.skip_csv}",
        f"  Merkle cache key:  {plan.merkle_cache_key}",
        f"  Merkle digest:     {plan.merkle_digest}",
        f"    Anchor root:     {plan.anchor_merkle_root}",
        f"    Changes root:    {plan.changes_merkle_root}",
    ]
    if plan.fallback_reasons:
        lines.append("  Fallback triggers:")
        for item in plan.fallback_reasons:
            lines.append(f"    - [{item['category']}] {item['path']}: {item['reason']}")
    if plan.path_decisions:
        lines.append("  Path classifications:")
        for d in plan.path_decisions:
            gates_str = ", ".join(d.gates) if d.gates else "(none)"
            tc_str = f" + toolchain[{', '.join(d.toolchain_gates)}]" if d.toolchain_gates else ""
            lines.append(
                f"    - {d.path} -> {d.classification} | gates=[{gates_str}]{tc_str} ({d.reason})"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan minimal required SexOS QEMU CI gates and deterministic sexbuild Merkle cache key."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        action="extend",
        default=None,
        help="Explicit list of changed repository-relative file paths (bypasses git diff).",
    )
    parser.add_argument(
        "--base-ref",
        default="HEAD^1",
        help="Git base ref to diff against when --files is omitted (default: HEAD^1).",
    )
    parser.add_argument(
        "--head-ref",
        default="HEAD",
        help="Git head ref to diff against --base-ref (default: HEAD).",
    )
    parser.add_argument(
        "--event",
        default="pull_request",
        help="CI event name (pull_request, merge_group, push, schedule, workflow_dispatch).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: inferred from script location).",
    )
    parser.add_argument(
        "--conf",
        type=Path,
        default=None,
        help="Path to ci_paths.conf (default: <repo-root>/scripts/ci_paths.conf).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print detailed per-path classification, fallback reasons, and Merkle breakdown.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    conf_path = args.conf.resolve() if args.conf is not None else None

    if args.files is not None:
        changed: Sequence[str] | None = args.files
    else:
        changed = git_changed_files(repo_root, args.base_ref, args.head_ref)

    plan = plan_gates(
        changed,
        repo_root=repo_root,
        conf_path=conf_path,
        event=args.event,
    )

    if args.as_json:
        print(json.dumps(plan.to_dict(include_explain=args.explain), indent=2, sort_keys=True))
    elif args.explain:
        print(format_explanation(plan))
    else:
        print(format_summary(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
