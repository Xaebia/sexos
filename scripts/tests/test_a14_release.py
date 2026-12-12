# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/a14_release.py (unattended AMD TUF A14 Strix Halo HIL deployer)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "a14_release.py"


def load_module():
    spec = importlib.util.spec_from_file_location("a14_release", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


a14 = load_module()


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def time(self) -> float:
        return self.now

    def sleep(self, secs: float) -> None:
        self.now += secs


class FakeHttpServer:
    def __init__(self, ota_dir: Path, port: int) -> None:
        self.ota_dir = ota_dir
        self.port = port
        self.served_files = sorted(p.name for p in ota_dir.iterdir() if p.is_file())
        self.shutdown_called = False

    def shutdown(self) -> None:
        self.shutdown_called = True


class A14ReleaseCliTests(unittest.TestCase):
    def test_parse_args_defaults_and_amd_flag(self) -> None:
        cfg = a14.parse_args(["--run", "2026121101", "--version", "42", "--amd"])
        self.assertEqual(cfg.run_id, "2026121101")
        self.assertEqual(cfg.version, 42)
        self.assertEqual(cfg.host, a14.DEFAULT_HOST)
        self.assertEqual(cfg.port, a14.DEFAULT_PORT)
        self.assertTrue(cfg.amd)
        self.assertEqual(cfg.amd_pack, "AMDGPU.PAK")
        self.assertFalse(cfg.dry_run)

    def test_parse_args_custom_host_port_dry_run(self) -> None:
        cfg = a14.parse_args([
            "--run", "999",
            "--version", "7",
            "--host", "10.0.0.5",
            "--port", "9001",
            "--dry-run",
            "--no-programs",
        ])
        self.assertEqual(cfg.host, "10.0.0.5")
        self.assertEqual(cfg.port, 9001)
        self.assertTrue(cfg.dry_run)
        self.assertTrue(cfg.no_programs)
        self.assertFalse(cfg.amd)

    def test_parse_args_rejects_nvidia_and_invalid_values(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                a14.parse_args(["--run", "123", "--version", "1", "--nvidia"])
            with self.assertRaises(SystemExit):
                a14.parse_args(["--run", "123", "--version", "0"])
            with self.assertRaises(SystemExit):
                a14.parse_args(["--run", "123", "--version", "1", "--port", "70000"])
            with self.assertRaises(SystemExit):
                a14.parse_args(["--run", "   ", "--version", "1"])
            with self.assertRaises(SystemExit):
                a14.parse_args(["--run", "123", "--version", "1", "--amd-pack", "../evil.pak"])

    def test_resolved_logs_dir_prefers_logs_a14_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tether_dir = Path(tmp)
            (tether_dir / "logs").mkdir()
            cfg = a14.ReleaseConfig(run_id="1", version=1, tether_dir=tether_dir)
            self.assertEqual(cfg.resolved_logs_dir(), tether_dir / "logs")

            (tether_dir / "logs-a14").mkdir()
            self.assertEqual(cfg.resolved_logs_dir(), tether_dir / "logs-a14")

            custom = tether_dir / "custom-logs"
            cfg_override = a14.ReleaseConfig(
                run_id="1", version=1, tether_dir=tether_dir, logs_dir=custom
            )
            self.assertEqual(cfg_override.resolved_logs_dir(), custom)


class A14ReleasePlanAndDryRunTests(unittest.TestCase):
    def test_plan_without_amd(self) -> None:
        cfg = a14.ReleaseConfig(run_id="555", version=12, host="192.168.1.50", port=8794)
        plan = a14.build_release_plan(cfg)
        self.assertEqual(plan.target, "asus-tuf-a14-strix-halo")
        self.assertEqual(plan.artifact_members, ("iso_root/boot.img", "iso_root/programs"))
        self.assertIsNone(plan.amd_pack_name)
        self.assertIsNone(plan.amd_pack_url)
        self.assertTrue(plan.requires_http_server)
        self.assertEqual(plan.tether_commands, ("update http://192.168.1.50:8794/", "restart"))

    def test_plan_with_amd_includes_firmware_pack_and_commands(self) -> None:
        cfg = a14.ReleaseConfig(run_id="555", version=12, host="192.168.1.50", port=8794, amd=True)
        plan = a14.build_release_plan(cfg)
        self.assertEqual(
            plan.artifact_members,
            ("iso_root/boot.img", "iso_root/programs", "iso_root/firmware/AMDGPU.PAK"),
        )
        self.assertEqual(plan.amd_pack_name, "AMDGPU.PAK")
        self.assertEqual(plan.amd_pack_url, "http://192.168.1.50:8794/AMDGPU.PAK")
        self.assertEqual(
            plan.tether_commands,
            (
                "update http://192.168.1.50:8794/",
                "restart",
                "fetch http://192.168.1.50:8794/AMDGPU.PAK /AMDGPU.PAK",
                "firmware amd /AMDGPU.PAK",
                "boot once amd",
                "restart",
            ),
        )

    def test_plan_skip_update_without_amd_needs_no_http_server(self) -> None:
        cfg = a14.ReleaseConfig(run_id="555", version=12, skip_update=True, amd=False)
        plan = a14.build_release_plan(cfg)
        self.assertFalse(plan.requires_http_server)
        self.assertEqual(plan.tether_commands, ())

    def test_dry_run_executes_zero_side_effects_and_emits_plan(self) -> None:
        called: list[str] = []

        def fail_call(*_a, **_kw):
            called.append("unexpected")
            raise AssertionError("side-effect function must not be called in --dry-run")

        buf = io.StringIO()
        cfg = a14.ReleaseConfig(
            run_id="777", version=19, host="192.168.1.200", port=8794, amd=True, dry_run=True
        )
        runner = a14.A14ReleaseRunner(
            cfg,
            sh_fn=fail_call,
            tether_fn=fail_call,
            bridge_fn=fail_call,
            state_fn=fail_call,
            server_factory=fail_call,
            out=buf,
        )
        outcome = runner.run()
        self.assertTrue(outcome.ok)
        self.assertTrue(outcome.dry_run)
        self.assertEqual(called, [])
        rendered = buf.getvalue()
        self.assertIn("DRY-RUN plan for asus-tuf-a14-strix-halo", rendered)
        self.assertIn("AMDGPU.PAK", rendered)
        self.assertIn("firmware amd /AMDGPU.PAK", rendered)
        self.assertIn("boot once amd", rendered)

    def test_main_dry_run_json_cli_end_to_end(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOL_PATH),
                "--run", "123456",
                "--version", "88",
                "--host", "192.168.1.44",
                "--port", "8795",
                "--amd",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["target"], "asus-tuf-a14-strix-halo")
        self.assertEqual(payload["version"], 88)
        self.assertEqual(payload["plan"]["amd_pack_name"], "AMDGPU.PAK")
        self.assertIn("firmware amd /AMDGPU.PAK", payload["plan"]["tether_commands"])


class A14ReleaseExecutionTests(unittest.TestCase):
    def _make_fake_sh(self, work_dir: Path, *, include_amd_pack: bool = True, programs: dict[str, bytes] | None = None):
        commands: list[tuple[str, ...]] = []
        progs = programs if programs is not None else {"spindle": b"ELF-spindle", "kaleidoscope": b"ELF-kal"}

        def fake_sh(*cmd: str, **_kw):
            commands.append(cmd)
            if cmd[:3] == ("gh", "run", "download"):
                (work_dir / "image.tar.zst").write_bytes(b"fake-zst")
                return ""
            if cmd[0] == "tar":
                (work_dir / "iso_root/programs").mkdir(parents=True, exist_ok=True)
                (work_dir / "iso_root/boot.img").write_bytes(b"BOOTIMG")
                for name, data in progs.items():
                    (work_dir / "iso_root/programs" / name).write_bytes(data)
                if include_amd_pack:
                    (work_dir / "iso_root/firmware").mkdir(parents=True, exist_ok=True)
                    (work_dir / "iso_root/firmware/AMDGPU.PAK").write_bytes(b"SEXAMDFW-strix-halo")
                return ""
            if cmd[0] == "cargo":
                ota_dir = Path(cmd[-1])
                (ota_dir / "sexos-update.txt").write_text("version=42\nsha256=abc\n", encoding="utf-8")
                (ota_dir / "sexos-update.sig").write_bytes(b"SIG")
                return ""
            raise AssertionError(f"unexpected shell command: {cmd}")

        return fake_sh, commands

    def test_full_ota_bridge_sync_and_amd_receipt_success(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            work_dir = Path(outer) / "work"
            work_dir.mkdir()
            fake_bridge_bin = Path(outer) / "tether-bridge"
            fake_bridge_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            clock = FakeClock()
            log_buf = ["booted\n"]
            session = ["session-1.log"]
            tether_cmds: list[tuple[str, ...]] = []
            bridge_calls: list[tuple[str, dict]] = []
            servers: list[FakeHttpServer] = []

            fake_sh, sh_cmds = self._make_fake_sh(work_dir, include_amd_pack=True)

            def fake_tether(*args: str, **_kw):
                tether_cmds.append(args)
                cmd = args[1] if len(args) > 1 else ""
                if cmd.startswith("update "):
                    log_buf[0] += "Version 42 is in system slot B\n"
                elif cmd == "restart" and session[0] == "session-1.log" and "boot once amd" not in [c[1] for c in tether_cmds if len(c) > 1]:
                    log_buf[0] += "[files.update.healthy] slot=B trial=None version=42 ok\n"
                elif cmd.startswith("fetch "):
                    log_buf[0] += "Saved 1048576 bytes to /AMDGPU.PAK\n"
                elif cmd.startswith("firmware amd"):
                    log_buf[0] += "Firmware copied to /EFI/SEXOS/AMDGPU.PAK\n"
                elif cmd == "boot once amd":
                    log_buf[0] += 'The next start runs "SexOS with AMD Radeon GPU"\n'
                elif cmd == "restart":
                    # Simulate tether session rollover to a new log file!
                    session[0] = "session-2.log"
                    log_buf[0] = (
                        "[boot] starting SexOS with AMD Radeon GPU\n"
                        "[psp.census] mp0=14.0.1 strix_halo kind=AmdGpu\n"
                        "[smu.version] pmfw=14.0.1 ok\n"
                        "[amdgpu.gfx.ready] gfx1151 ring_fence=ok\n"
                    )
                return subprocess.CompletedProcess(args, 0, "", "")

            def fake_bridge(method: str, params: dict, **_kw):
                bridge_calls.append((method, params))
                if method == "status":
                    return {"ok": True, "result": {"connected": True}}
                if method == "fs_write":
                    return {"ok": True}
                raise AssertionError(method)

            def fake_server(ota_dir: Path, port: int):
                srv = FakeHttpServer(ota_dir, port)
                servers.append(srv)
                return srv

            cfg = a14.ReleaseConfig(
                run_id="9001",
                version=42,
                host="192.168.1.177",
                port=8794,
                amd=True,
                bridge_path=fake_bridge_bin,
            )
            out_buf = io.StringIO()
            runner = a14.A14ReleaseRunner(
                cfg,
                sh_fn=fake_sh,
                tether_fn=fake_tether,
                bridge_fn=fake_bridge,
                state_fn=lambda: {"connected": True},
                log_text_fn=lambda: log_buf[0],
                session_name_fn=lambda: session[0],
                sleep_fn=clock.sleep,
                time_fn=clock.time,
                server_factory=fake_server,
                mkdtemp_fn=lambda: work_dir,
                out=out_buf,
            )
            outcome = runner.run()
            self.assertTrue(outcome.ok, outcome.error)
            self.assertTrue(outcome.ota_updated)
            self.assertEqual(outcome.transport, "tether-bridge")
            self.assertEqual(outcome.programs_written, ["kaleidoscope", "spindle"])
            self.assertEqual(outcome.programs_failed, [])
            self.assertIsNotNone(outcome.amd_receipt)
            assert outcome.amd_receipt is not None
            self.assertTrue(outcome.amd_receipt.ok)
            self.assertIn("amdgpu.gfx.ready", outcome.amd_receipt.matched_line)
            self.assertEqual(len(outcome.amd_receipt.receipt_lines), 3)

            # Verify HTTP server served signed image + AMDGPU.PAK and was shut down cleanly.
            self.assertEqual(len(servers), 1)
            self.assertIn("AMDGPU.PAK", servers[0].served_files)
            self.assertIn("sexos-boot.img", servers[0].served_files)
            self.assertTrue(servers[0].shutdown_called)

            # Verify temp work directory cleaned up.
            self.assertFalse(work_dir.exists())

            # Verify exact gh/tar/cargo invocations.
            self.assertEqual(sh_cmds[0][:4], ("gh", "run", "download", "9001"))
            self.assertIn("iso_root/firmware/AMDGPU.PAK", sh_cmds[1])
            self.assertEqual(sh_cmds[2][0], "cargo")

            # Verify bridge wrote both programs to /bin.
            written_paths = [p["path"] for m, p in bridge_calls if m == "fs_write"]
            self.assertEqual(written_paths, ["/bin/kaleidoscope", "/bin/spindle"])

    def test_disconnected_tether_fails_fast_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            work_dir = Path(outer) / "work"
            work_dir.mkdir()
            fake_sh, _ = self._make_fake_sh(work_dir, include_amd_pack=False)
            servers: list[FakeHttpServer] = []

            cfg = a14.ReleaseConfig(run_id="9002", version=10)
            runner = a14.A14ReleaseRunner(
                cfg,
                sh_fn=fake_sh,
                state_fn=lambda: {"connected": False},
                server_factory=lambda ota, port: (servers.append(FakeHttpServer(ota, port)) or servers[-1]),
                mkdtemp_fn=lambda: work_dir,
                out=io.StringIO(),
            )
            outcome = runner.run()
            self.assertFalse(outcome.ok)
            self.assertIn("not on the Spindle tether", outcome.error)
            self.assertTrue(servers[0].shutdown_called)
            self.assertFalse(work_dir.exists())

    def test_push_file_fallback_and_oversized_binary_failure(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            work_dir = Path(outer) / "work"
            work_dir.mkdir()
            # One small program + one program exceeding PUSHFILE_MAX (simulated via mock stat)
            fake_sh, _ = self._make_fake_sh(
                work_dir,
                include_amd_pack=False,
                programs={"small_app": b"ok", "huge_app": b"big"},
            )
            pushed: list[tuple[str, ...]] = []

            def fake_tether(*args: str, **_kw):
                pushed.append(args)
                return subprocess.CompletedProcess(args, 0, "ok", "")

            orig_stat = Path.stat

            def patched_stat(self_path: Path, *a, **kw):
                st = orig_stat(self_path, *a, **kw)
                if self_path.name == "huge_app":
                    return mock.MagicMock(st_size=a14.PUSHFILE_MAX + 1, st_mode=st.st_mode)
                return st

            cfg = a14.ReleaseConfig(
                run_id="9003",
                version=11,
                skip_update=True,
                bridge_path=Path(outer) / "missing-bridge",
            )
            with mock.patch.object(Path, "stat", patched_stat):
                runner = a14.A14ReleaseRunner(
                    cfg,
                    sh_fn=fake_sh,
                    tether_fn=fake_tether,
                    mkdtemp_fn=lambda: work_dir,
                    out=io.StringIO(),
                )
                outcome = runner.run()

            self.assertFalse(outcome.ok)
            self.assertEqual(outcome.transport, "spindle-push-file")
            self.assertEqual(outcome.programs_written, ["small_app"])
            self.assertEqual(outcome.programs_failed, ["huge_app"])
            self.assertIn("huge_app", outcome.error)
            self.assertEqual(len(pushed), 1)
            self.assertEqual(pushed[0][0], "push-file")
            self.assertFalse(work_dir.exists())

    def test_amd_receipt_failure_line_causes_nonzero_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            work_dir = Path(outer) / "work"
            work_dir.mkdir()
            fake_sh, _ = self._make_fake_sh(work_dir, include_amd_pack=True)
            clock = FakeClock()
            log_buf = [""]
            session = ["s1.log"]

            def fake_tether(*args: str, **_kw):
                cmd = args[1] if len(args) > 1 else ""
                if cmd.startswith("fetch "):
                    log_buf[0] += "Saved 4096 bytes\n"
                elif cmd.startswith("firmware amd"):
                    log_buf[0] += "Firmware copied to /EFI/SEXOS/AMDGPU.PAK\n"
                elif cmd == "boot once amd":
                    log_buf[0] += "The next start runs SexOS with AMD Radeon GPU\n"
                elif cmd == "restart":
                    session[0] = "s2.log"
                    log_buf[0] = "[psp.err] ring create timeout\n[amdgpu.psp.failed] status=0xdead\n"
                return subprocess.CompletedProcess(args, 0, "", "")

            cfg = a14.ReleaseConfig(
                run_id="9004",
                version=12,
                skip_update=True,
                no_programs=True,
                amd=True,
            )
            runner = a14.A14ReleaseRunner(
                cfg,
                sh_fn=fake_sh,
                tether_fn=fake_tether,
                log_text_fn=lambda: log_buf[0],
                session_name_fn=lambda: session[0],
                sleep_fn=clock.sleep,
                time_fn=clock.time,
                server_factory=lambda ota, port: FakeHttpServer(ota, port),
                mkdtemp_fn=lambda: work_dir,
                out=io.StringIO(),
            )
            outcome = runner.run()
            self.assertFalse(outcome.ok)
            self.assertIsNotNone(outcome.amd_receipt)
            assert outcome.amd_receipt is not None
            self.assertFalse(outcome.amd_receipt.ok)
            self.assertIn("amdgpu.psp.failed", outcome.amd_receipt.matched_line)
            self.assertIn("Radeon bring-up reported failure", outcome.error)
            self.assertFalse(work_dir.exists())


if __name__ == "__main__":
    unittest.main()
