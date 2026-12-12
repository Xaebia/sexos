"""Unit tests for the self-hosted sexbuild CI runner provisioning kit.

Validates:
- `tools/ci/selfhosted-runner/setup_runner.sh` syntax (`bash -n`), `--dry-run`,
  `--json`, platform/label/cache flags, and error handling.
- `tools/ci/selfhosted-runner/sexos-runner.service` systemd unit structure,
  resource limits (`MemoryMax`, `CPUQuota`), and `/tmp/sexos-job-*` cleanup.
- `tools/ci/selfhosted-runner/docker-compose.yml` YAML structure, Ubuntu 26.04
  KVM configuration, Merkle CoW cache volume, and ephemeral `/tmp` isolation.
- Live and dry-run cache-GC logic (LRU eviction by mtime, protected metadata
  preservation, and stale `sexos-job-*` reaping).
"""
from __future__ import annotations

import configparser
import json
import os
import shlex
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT_DIR = ROOT / "tools" / "ci" / "selfhosted-runner"
SETUP_SCRIPT = KIT_DIR / "setup_runner.sh"
SERVICE_FILE = KIT_DIR / "sexos-runner.service"
COMPOSE_FILE = KIT_DIR / "docker-compose.yml"
DOCKERFILE = KIT_DIR / "Dockerfile"
README_FILE = KIT_DIR / "README.md"


def parse_yaml(source: str) -> dict:
    """Parse YAML using PyYAML if installed, else Ruby Psych (standard in SexOS CI)."""
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(source)
        assert isinstance(data, dict), "expected top-level YAML mapping"
        return data
    except ModuleNotFoundError:
        parsed = subprocess.run(
            [
                "ruby",
                "-rjson",
                "-rpsych",
                "-e",
                "STDOUT.write(JSON.generate(Psych.safe_load(STDIN.read, aliases: true)))",
            ],
            input=source,
            text=True,
            capture_output=True,
            check=True,
            timeout=15,
        )
        data = json.loads(parsed.stdout)
        assert isinstance(data, dict), "expected top-level YAML mapping"
        return data


def parse_systemd_unit(text: str) -> dict[str, list[tuple[str, str]]]:
    """Parse a systemd unit file preserving repeated directives (e.g. Environment=)."""
    sections: dict[str, list[tuple[str, str]]] = {}
    current: str | None = None
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, [])
            continue
        if current is None:
            raise AssertionError(f"directive outside section at line {lineno}: {raw}")
        if "=" not in line:
            raise AssertionError(f"malformed systemd line {lineno}: {raw}")
        key, val = line.split("=", 1)
        sections[current].append((key.strip(), val.strip()))
    return sections


class TestSelfHostedRunnerKit(unittest.TestCase):
    def run_setup(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SETUP_SCRIPT), *args],
            text=True,
            capture_output=True,
            check=check,
            timeout=30,
        )

    def test_kit_files_exist_and_script_is_executable(self) -> None:
        for path in (SETUP_SCRIPT, SERVICE_FILE, COMPOSE_FILE, DOCKERFILE, README_FILE):
            self.assertTrue(path.is_file(), f"missing expected kit file: {path}")
        self.assertTrue(os.access(SETUP_SCRIPT, os.X_OK), "setup_runner.sh must be executable")
        readme = README_FILE.read_text()
        for token in (
            "setup_runner.sh",
            "sexos-runner.service",
            "docker-compose.yml",
            "--dry-run",
            "--json",
            "--max-cache-gib",
            "ubuntu-26.04",
            "sexos-fast",
        ):
            self.assertIn(token, readme)

    def test_bash_syntax_valid(self) -> None:
        res = subprocess.run(
            ["bash", "-n", str(SETUP_SCRIPT)],
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, f"bash -n failed: {res.stderr}")

    def test_dry_run_json_linux_defaults_and_no_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "uncreated-cache"
            runner_dir = Path(tmp) / "uncreated-runner"
            res = self.run_setup(
                "--platform",
                "linux",
                "--cache-dir",
                str(cache_dir),
                "--runner-dir",
                str(runner_dir),
                "--max-cache-gib",
                "48",
                "--dry-run",
                "--json",
            )
            data = json.loads(res.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["mode"], "setup")
            self.assertTrue(data["dry_run"])
            self.assertFalse(data["gc_only"])
            self.assertEqual(data["platform"], "linux")
            self.assertIn("ubuntu-26.04", data["labels"])
            self.assertIn("sexos-fast", data["labels"])
            self.assertEqual(data["cache"]["root_dir"], str(cache_dir))
            self.assertEqual(data["cache"]["sexbuild_dir"], str(cache_dir / "sexbuild"))
            self.assertEqual(data["cache"]["sccache_dir"], str(cache_dir / "sccache"))
            self.assertEqual(data["cache"]["cargo_home"], str(cache_dir / "cargo-home"))
            self.assertEqual(data["cache"]["max_cache_gib"], 48)
            self.assertEqual(data["cache"]["max_cache_bytes"], 48 * 1024**3)
            self.assertEqual(data["ephemeral_isolation"]["rustc_wrapper"], "sccache")
            self.assertIn("sexos-job-*", data["ephemeral_isolation"]["cargo_target_dir_pattern"])
            self.assertIn("configure_systemd_service", data["steps"])
            # Dry-run must never create directories on disk.
            self.assertFalse(cache_dir.exists())
            self.assertFalse(runner_dir.exists())

    def test_dry_run_json_macos_and_custom_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "mac-cache"
            res = self.run_setup(
                "--platform",
                "macos",
                "--labels",
                "self-hosted,macos,ubuntu-26.04,sexos-fast,custom-tag",
                "--cache-dir",
                str(cache_dir),
                "--max-cache-gib",
                "20",
                "--dry-run",
                "--json",
            )
            data = json.loads(res.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["platform"], "macos")
            self.assertEqual(data["cache"]["restore_mode"], "cow-reflink")
            self.assertEqual(data["cache"]["filesystem"], "apfs")
            self.assertEqual(
                data["labels"],
                ["self-hosted", "macos", "ubuntu-26.04", "sexos-fast", "custom-tag"],
            )
            self.assertIn("configure_launchd_agent", data["steps"])
            self.assertFalse(cache_dir.exists())

    def test_dry_run_human_output_and_help(self) -> None:
        res = self.run_setup("--platform", "linux", "--dry-run")
        self.assertIn("dry-run", res.stdout)
        self.assertIn("ubuntu-26.04", res.stdout)
        self.assertIn("sexos-fast", res.stdout)
        self.assertIn("sexos-job-*", res.stdout)

        help_res = self.run_setup("--help")
        self.assertIn("--max-cache-gib", help_res.stdout)
        self.assertIn("--dry-run", help_res.stdout)

    def test_invalid_arguments_fail_cleanly(self) -> None:
        bad_cases = [
            ("--platform", "solaris", "--dry-run", "--json"),
            ("--max-cache-gib", "0", "--dry-run", "--json"),
            ("--max-cache-gib", "notanint", "--dry-run", "--json"),
            ("--unknown-flag", "--json"),
        ]
        for args in bad_cases:
            with self.subTest(args=args):
                res = self.run_setup(*args, check=False)
                self.assertNotEqual(res.returncode, 0)
                err = json.loads(res.stderr)
                self.assertFalse(err["ok"])
                self.assertTrue(err["error"])

    def test_systemd_service_validity(self) -> None:
        text = SERVICE_FILE.read_text()
        # Validate INI syntax via stdlib configparser (strict=False allows repeated systemd keys).
        parser = configparser.ConfigParser(strict=False, interpolation=None)
        parser.read_string(text)
        for section in ("Unit", "Service", "Install"):
            self.assertTrue(parser.has_section(section), f"missing [{section}] section")

        sections = parse_systemd_unit(text)
        svc = sections["Service"]
        svc_map: dict[str, list[str]] = {}
        for k, v in svc:
            svc_map.setdefault(k, []).append(v)

        self.assertIn("MemoryMax", svc_map)
        self.assertRegex(svc_map["MemoryMax"][0], r"^\d+[KMGT]$")
        self.assertIn("CPUQuota", svc_map)
        self.assertRegex(svc_map["CPUQuota"][0], r"^\d+%$")
        self.assertIn("ExecStart", svc_map)
        self.assertIn("kvm", svc_map.get("SupplementaryGroups", [""])[0])

        envs = "\n".join(svc_map.get("Environment", []))
        self.assertIn("SEXBUILD_CACHE_DIR=", envs)
        self.assertIn("SCCACHE_DIR=", envs)
        self.assertIn("RUSTC_WRAPPER=sccache", envs)

        # Ensure /tmp/sexos-job-* cleanup exists in lifecycle hooks and is valid shell.
        pre_post = svc_map.get("ExecStartPre", []) + svc_map.get("ExecStopPost", [])
        self.assertTrue(
            any("/tmp/sexos-job-*" in cmd for cmd in pre_post),
            "systemd service must clean up /tmp/sexos-job-*",
        )
        self.assertTrue(
            any("--gc-only" in cmd for cmd in svc_map.get("ExecStopPost", [])),
            "systemd service must trigger cache GC on ExecStopPost",
        )
        for cmd in pre_post:
            cleaned = cmd.lstrip("-+@!")
            tokens = shlex.split(cleaned)
            if len(tokens) >= 3 and tokens[0].endswith("/sh") and tokens[1] == "-c":
                syntax = subprocess.run(
                    ["bash", "-n"],
                    input=tokens[2],
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertEqual(syntax.returncode, 0, f"invalid shell in {cmd}: {syntax.stderr}")

    def test_docker_compose_yaml_validity_and_kvm_config(self) -> None:
        compose = parse_yaml(COMPOSE_FILE.read_text())
        self.assertIn("services", compose)
        self.assertIn("sexos-runner", compose["services"])
        self.assertIn("volumes", compose)
        self.assertIn("sexbuild_cache", compose["volumes"])

        svc = compose["services"]["sexos-runner"]
        self.assertIn("ubuntu-26.04", svc.get("image", ""))
        self.assertIn("/dev/kvm:/dev/kvm", svc.get("devices", []))

        env = svc.get("environment", {})
        self.assertIsInstance(env, dict)
        self.assertEqual(env.get("SEXBUILD_CACHE_DIR"), "/var/cache/sexos-ci/sexbuild")
        self.assertEqual(env.get("SCCACHE_DIR"), "/var/cache/sexos-ci/sccache")
        self.assertEqual(env.get("RUSTC_WRAPPER"), "sccache")
        self.assertIn("ubuntu-26.04", env.get("RUNNER_LABELS", ""))
        self.assertIn("sexos-fast", env.get("RUNNER_LABELS", ""))

        volumes = svc.get("volumes", [])
        has_cache_mount = any(
            isinstance(v, str) and v.endswith(":/var/cache/sexos-ci") for v in volumes
        )
        has_tmpfs_tmp = any(
            isinstance(v, dict) and v.get("type") == "tmpfs" and v.get("target") == "/tmp"
            for v in volumes
        )
        self.assertTrue(has_cache_mount, "docker-compose.yml must mount /var/cache/sexos-ci")
        self.assertTrue(has_tmpfs_tmp, "docker-compose.yml must mount tmpfs on /tmp")

        limits = svc.get("deploy", {}).get("resources", {}).get("limits", {})
        self.assertIn("cpus", limits)
        self.assertIn("memory", limits)

        dockerfile_text = DOCKERFILE.read_text()
        self.assertIn("FROM ubuntu:26.04", dockerfile_text)
        self.assertIn("qemu-system-x86", dockerfile_text)
        self.assertIn("sccache", dockerfile_text)

    def test_cache_gc_dry_run_live_eviction_and_stale_job_reaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            sexbuild_dir = cache_dir / "sexbuild"
            sccache_dir = cache_dir / "sccache"
            runner_dir = root / "runner"
            job_tmp_root = root / "tmp"
            for d in (sexbuild_dir / "objects", sccache_dir / "ab", runner_dir, job_tmp_root):
                d.mkdir(parents=True, exist_ok=True)

            # Protected metadata file must never be evicted even if very old.
            telemetry = sexbuild_dir / "telemetry.txt"
            telemetry.write_text("lookups=10\nhits=9\nrestore_mode=cow-reflink\n")
            os.utime(telemetry, (1_000, 1_000))

            # Create 4 cache artifacts (1000 bytes each = 4000 bytes total) with ordered mtimes.
            now = int(time.time())
            oldest = sexbuild_dir / "objects" / "blob-oldest.o"
            older = sccache_dir / "ab" / "blob-older.o"
            newer = sexbuild_dir / "objects" / "blob-newer.o"
            newest = sccache_dir / "ab" / "blob-newest.o"
            for idx, path in enumerate((oldest, older, newer, newest)):
                path.write_bytes(b"x" * 1000)
                t = now - (4000 - idx * 1000)
                os.utime(path, (t, t))

            # Create one stale job dir (2 hours old), one active job dir, and one fresh job dir.
            stale_job = job_tmp_root / "sexos-job-stale-1"
            active_job = job_tmp_root / "sexos-job-active-2"
            fresh_job = job_tmp_root / "sexos-job-fresh-3"
            for d in (stale_job, active_job, fresh_job):
                (d / "target").mkdir(parents=True)
                (d / "target" / "artifact").write_bytes(b"a" * 64)
            old_ts = now - 7200
            os.utime(stale_job, (old_ts, old_ts))
            os.utime(active_job, (old_ts, old_ts))
            (runner_dir / ".active-job-dir").write_text(f"{active_job}\n")

            # Quota: 3000 bytes -> 80% target watermark = 2400 bytes.
            # With 4000 bytes present, oldest + older (2000 bytes) must be evicted -> 2000 <= 2400.
            dry = self.run_setup(
                "--gc-only",
                "--platform",
                "linux",
                "--cache-dir",
                str(cache_dir),
                "--runner-dir",
                str(runner_dir),
                "--job-tmp-root",
                str(job_tmp_root),
                "--max-cache-bytes",
                "3000",
                "--dry-run",
                "--json",
            )
            dry_json = json.loads(dry.stdout)
            self.assertTrue(dry_json["ok"])
            self.assertEqual(dry_json["mode"], "gc")
            self.assertTrue(dry_json["dry_run"])
            self.assertTrue(dry_json["gc"]["triggered"])
            self.assertEqual(dry_json["gc"]["before_bytes"], 4000)
            self.assertEqual(dry_json["gc"]["evicted_files"], 2)
            self.assertEqual(dry_json["gc"]["evicted_bytes"], 2000)
            self.assertEqual(dry_json["gc"]["after_bytes"], 2000)
            self.assertEqual(dry_json["gc"]["stale_job_dirs_removed"], 1)
            # Dry-run must leave every file and directory untouched.
            for p in (oldest, older, newer, newest, telemetry, stale_job, active_job, fresh_job):
                self.assertTrue(p.exists(), f"dry-run unexpectedly deleted {p}")

            # Live GC run performs the exact same eviction on disk.
            live = self.run_setup(
                "--gc-only",
                "--platform",
                "linux",
                "--cache-dir",
                str(cache_dir),
                "--runner-dir",
                str(runner_dir),
                "--job-tmp-root",
                str(job_tmp_root),
                "--max-cache-bytes",
                "3000",
                "--json",
            )
            live_json = json.loads(live.stdout)
            self.assertTrue(live_json["ok"])
            self.assertFalse(live_json["dry_run"])
            self.assertTrue(live_json["gc"]["triggered"])
            self.assertEqual(live_json["gc"]["evicted_files"], 2)
            self.assertEqual(live_json["gc"]["after_bytes"], 2000)
            self.assertEqual(live_json["gc"]["stale_job_dirs_removed"], 1)

            self.assertFalse(oldest.exists())
            self.assertFalse(older.exists())
            self.assertTrue(newer.exists())
            self.assertTrue(newest.exists())
            self.assertTrue(telemetry.exists(), "telemetry.txt must be protected from GC")
            self.assertFalse(stale_job.exists(), "stale job dir should be reaped")
            self.assertTrue(active_job.exists(), "active job dir must not be reaped")
            self.assertTrue(fresh_job.exists(), "fresh job dir must not be reaped")

            # Second run under quota must be a clean no-op.
            noop = self.run_setup(
                "--gc-only",
                "--platform",
                "linux",
                "--cache-dir",
                str(cache_dir),
                "--runner-dir",
                str(runner_dir),
                "--job-tmp-root",
                str(job_tmp_root),
                "--max-cache-bytes",
                "3000",
                "--json",
            )
            noop_json = json.loads(noop.stdout)
            self.assertFalse(noop_json["gc"]["triggered"])
            self.assertEqual(noop_json["gc"]["evicted_files"], 0)
            self.assertEqual(noop_json["gc"]["before_bytes"], 2000)
            self.assertEqual(noop_json["gc"]["after_bytes"], 2000)
            self.assertEqual(noop_json["gc"]["stale_job_dirs_removed"], 0)


if __name__ == "__main__":
    unittest.main()
