#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Integrity and negative-path tests for sharded `spec/abi_inputs.d/*.sha256`."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "scripts/entrypoint_build.sh"
DRIVER_RS = ROOT / "tools/sexbuild/src/driver.rs"
SHARDS_DIR = ROOT / "spec/abi_inputs.d"
LEGACY_MANIFEST = ROOT / "spec/abi_inputs.sha256"
LINE_RE = re.compile(r"^[0-9a-f]{64}  ([^ \t\r\n]+)$")


def _parse_shell_abi_inputs() -> list[str]:
    text = ENTRYPOINT.read_text(encoding="utf-8")
    match = re.search(r"^ABI_INPUTS=\(\n(.*?)\n\)", text, re.S | re.M)
    if not match:
        raise AssertionError("ABI_INPUTS=( block not found in scripts/entrypoint_build.sh")
    return match.group(1).split()


def _parse_rust_abi_inputs() -> list[str]:
    text = DRIVER_RS.read_text(encoding="utf-8")
    match = re.search(r"pub const ABI_INPUTS: &\[&str\] = &\[\n(.*?)\n\];", text, re.S)
    if not match:
        raise AssertionError("ABI_INPUTS const not found in tools/sexbuild/src/driver.rs")
    return re.findall(r'"([^"]+)"', match.group(1))


def _extract_shell_verify_snippet() -> str:
    text = ENTRYPOINT.read_text(encoding="utf-8")
    start = text.index('ABI_DIR="$ROOT_DIR/spec/abi_inputs.d"')
    end = text.index('\nSNAP_DIR=".sexos_snapshot"', start)
    return text[start:end]


class TestAbiInputShards(unittest.TestCase):
    def test_monolithic_manifest_removed(self) -> None:
        self.assertFalse(LEGACY_MANIFEST.exists(), "spec/abi_inputs.sha256 must be removed")

    def test_shell_and_rust_abi_inputs_match_without_collisions(self) -> None:
        shell_inputs = _parse_shell_abi_inputs()
        rust_inputs = _parse_rust_abi_inputs()
        self.assertEqual(rust_inputs, shell_inputs)
        self.assertEqual(len(shell_inputs), len(set(shell_inputs)), "duplicate ABI_INPUTS entry")
        flat_names = [p.replace("/", "__") + ".sha256" for p in shell_inputs]
        self.assertEqual(len(flat_names), len(set(flat_names)), "shard filename collision")
        self.assertTrue((SHARDS_DIR / "README.md").is_file(), "spec/abi_inputs.d/README.md missing")

    def test_all_shards_match_live_files_and_no_stale_shards(self) -> None:
        inputs = _parse_shell_abi_inputs()
        expected_map = {p.replace("/", "__") + ".sha256": p for p in inputs}
        shards = sorted(p for p in SHARDS_DIR.iterdir() if p.name.endswith(".sha256"))
        shard_names = [p.name for p in shards]
        self.assertEqual(set(shard_names), set(expected_map.keys()))

        for shard in shards:
            self.assertTrue(shard.is_file(), f"non-file shard: {shard}")
            raw = shard.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte in {shard.name}")
            text = raw.decode("utf-8")
            lines = text.splitlines()
            self.assertEqual(len(lines), 1, f"expected 1 line in {shard.name}, got {len(lines)}")
            self.assertTrue(text.endswith("\n"), f"missing trailing newline in {shard.name}")
            match = LINE_RE.match(lines[0])
            self.assertIsNotNone(match, f"malformed line in {shard.name}: {lines[0]!r}")
            digest, rel = lines[0].split("  ", 1)
            self.assertEqual(rel, expected_map[shard.name])
            actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, actual, f"digest mismatch for {rel}")

    def test_shell_verifier_accepts_live_repo_and_rejects_bad_shards(self) -> None:
        snippet = _extract_shell_verify_snippet()
        bash = shutil.which("bash") or "/bin/bash"
        inputs = _parse_shell_abi_inputs()
        arr_body = "\n".join(f"  {p}" for p in inputs)
        driver = (
            "set -euo pipefail\n"
            f'ROOT_DIR="{ROOT}"\n'
            'cd "$ROOT_DIR"\n'
            'fail() { echo "[FAIL] $1" >&2; exit 1; }\n'
            f"ABI_INPUTS=(\n{arr_body}\n)\n"
            f"{snippet}\n"
        )
        ok = subprocess.run([bash, "-c", driver], capture_output=True, text=True, check=False)
        self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "crates/a/lib.rs"
            target.parent.mkdir(parents=True)
            target.write_text("pub fn x() {}\n", encoding="utf-8")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            shard_dir = root / "spec/abi_inputs.d"
            shard_dir.mkdir(parents=True)
            good_shard = shard_dir / "crates__a__lib.rs.sha256"
            good_shard.write_text(f"{digest}  crates/a/lib.rs\n", encoding="utf-8")
            (shard_dir / "README.md").write_text("ignored\n", encoding="utf-8")

            def run_case() -> subprocess.CompletedProcess[str]:
                script = (
                    "set -euo pipefail\n"
                    f'ROOT_DIR="{root}"\n'
                    'cd "$ROOT_DIR"\n'
                    'fail() { echo "[FAIL] $1" >&2; exit 1; }\n'
                    "ABI_INPUTS=(\n  crates/a/lib.rs\n)\n"
                    f"{snippet}\n"
                )
                return subprocess.run([bash, "-c", script], capture_output=True, text=True, check=False)

            res = run_case()
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            # Missing trailing newline
            good_shard.write_text(f"{digest}  crates/a/lib.rs", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)

            # Empty shard
            good_shard.write_text("", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)

            # Extra blank line
            good_shard.write_text(f"{digest}  crates/a/lib.rs\n\n", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)

            # Filename/path mismatch
            good_shard.write_text(f"{digest}  crates/a/other.rs\n", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)

            # Digest mismatch
            good_shard.write_text("0" * 64 + "  crates/a/lib.rs\n", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)

            # Extra stale shard
            good_shard.write_text(f"{digest}  crates/a/lib.rs\n", encoding="utf-8")
            stale = shard_dir / "crates__a__stale.rs.sha256"
            stale.write_text(f"{digest}  crates/a/stale.rs\n", encoding="utf-8")
            self.assertNotEqual(run_case().returncode, 0)
            stale.unlink()

            # Missing shard
            good_shard.unlink()
            self.assertNotEqual(run_case().returncode, 0)

            # Missing directory
            shutil.rmtree(shard_dir)
            self.assertNotEqual(run_case().returncode, 0)

            # Verify Bash 3.2 compatibility when /bin/bash exists
            if Path("/bin/bash").is_file():
                shard_dir.mkdir(parents=True)
                good_shard.write_text(f"{digest}  crates/a/lib.rs\n", encoding="utf-8")
                b32_script = (
                    "set -euo pipefail\n"
                    f'ROOT_DIR="{root}"\n'
                    'cd "$ROOT_DIR"\n'
                    'fail() { echo "[FAIL] $1" >&2; exit 1; }\n'
                    "ABI_INPUTS=(\n  crates/a/lib.rs\n)\n"
                    f"{snippet}\n"
                )
                b32 = subprocess.run(["/bin/bash", "-c", b32_script], capture_output=True, text=True, check=False)
                self.assertEqual(b32.returncode, 0, b32.stderr + b32.stdout)

    def test_update_abi_hashes_fails_on_missing_input(self) -> None:
        bash = shutil.which("bash") or "/bin/bash"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir(parents=True)
            shutil.copy2(ROOT / "scripts/update_abi_hashes.sh", scripts_dir / "update_abi_hashes.sh")
            (scripts_dir / "entrypoint_build.sh").write_text(
                "ABI_INPUTS=(\n  crates/present.rs\n  crates/missing.rs\n)\n",
                encoding="utf-8",
            )
            present = root / "crates/present.rs"
            present.parent.mkdir(parents=True)
            present.write_text("pub fn ok() {}\n", encoding="utf-8")

            res = subprocess.run(
                [bash, str(scripts_dir / "update_abi_hashes.sh")],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertFalse((root / "spec/abi_inputs.d/crates__present.rs.sha256").exists())

            # Creating the missing file allows regeneration to succeed and write both shards.
            (root / "crates/missing.rs").write_text("pub fn now_here() {}\n", encoding="utf-8")
            ok = subprocess.run(
                [bash, str(scripts_dir / "update_abi_hashes.sh")],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertTrue((root / "spec/abi_inputs.d/crates__present.rs.sha256").is_file())
            self.assertTrue((root / "spec/abi_inputs.d/crates__missing.rs.sha256").is_file())


if __name__ == "__main__":
    unittest.main()
