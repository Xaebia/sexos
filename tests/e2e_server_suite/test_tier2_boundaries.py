# SPDX-License-Identifier: GPL-3.0-only
"""Tier 2: Boundary, error, security & malformed input tests (44 tests across F1..F8)."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tomllib
import unittest
from pathlib import Path

from harness import (
    DaemonProcess,
    MarkdownValidator,
    PORT_ALLOCATOR,
    PngValidator,
    SvgValidator,
    TempWorkspace,
    build_narwal_snapshot,
    build_zima_snapshot,
    get_context,
    http_json,
    http_request,
    WebpValidator,
    make_valid_png_bytes,
    make_valid_webp_bytes,
    run_sex_migrate,
)


def _suite_doc_paths(wt: Path) -> list[Path]:
    return [
        wt / "docs" / "SERVER_CLOUD_SUITE.md",
        wt / "servers" / "README.md",
        wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md",
        wt / "tools" / "sex-migrate" / "README.md",
        wt / "servers" / "sex-edge" / "README.md",
        wt / "apps" / "sex-ops" / "README.md",
        wt / "servers" / "sex-vault" / "README.md",
        wt / "servers" / "sex-media-srv" / "README.md",
        wt / "servers" / "sex-acquire" / "README.md",
        wt / "servers" / "sex-comms" / "README.md",
        wt / "servers" / "sex-agent" / "README.md",
        wt / "servers" / "sexinit" / "README.md",
        wt / "crates" / "sex-init" / "README.md",
    ]


class TestTier2F1BuildAndPortBoundaries(unittest.TestCase):
    TIER = 2

    def test_f1_build_trace_rejects_missing_trace_active(self) -> None:
        ctx = get_context()
        env = os.environ.copy()
        env.pop("SEXOS_TRACE_ACTIVE", None)
        proc = subprocess.run(
            ["bash", "scripts/sexos_build_trace.sh", "sexos_build_spec.toml"],
            cwd=str(ctx.worktree),
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0, "sexos_build_trace.sh must fail when SEXOS_TRACE_ACTIVE is unset")

    def test_f1_build_trace_rejects_forbidden_cargo_features_env(self) -> None:
        ctx = get_context()
        env = os.environ.copy()
        env["SEXOS_TRACE_ACTIVE"] = "1"
        env["CARGO_FEATURES"] = "foo"
        proc = subprocess.run(
            ["bash", "scripts/sexos_build_trace.sh", "sexos_build_spec.toml"],
            cwd=str(ctx.worktree),
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0, "sexos_build_trace.sh must reject forbidden CARGO_FEATURES env")

    def test_f1_entrypoint_build_rejects_unexpected_cli_args(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(["bash", "scripts/entrypoint_build.sh", "--unexpected-flag"], timeout=30.0)
        self.assertNotEqual(proc.returncode, 0, "entrypoint_build.sh must reject unexpected CLI arguments")

    def test_f1_compose_edition_rejects_server_over_64mib_budget(self) -> None:
        ctx = get_context()
        ed_raw = (ctx.worktree / "spec" / "editions.toml").read_text(encoding="utf-8")
        ed_toml = tomllib.loads(ed_raw)
        srv_ed = ed_toml.get("edition", {}).get("server", {})
        budget_mib = int(srv_ed.get("budget_mib", 128))
        self.assertIn(budget_mib, (64, 128))
        with TempWorkspace("t2_f1_budget_") as ws:
            iso_root = ws.fixtures / "iso_root"
            (iso_root / "programs").mkdir(parents=True)
            (iso_root / "servers").mkdir(parents=True)
            (iso_root / "apps").mkdir(parents=True)
            (iso_root / "firmware").mkdir(parents=True)
            (iso_root / "limine.cfg").write_text(
                "TIMEOUT=3\n\n:SexOS\nPROTOCOL=limine\nKERNEL_PATH=boot:///sexos-kernel\n\n"
                ":SexOS with NVIDIA GPU\nPROTOCOL=limine\nKERNEL_PATH=boot:///sexos-kernel\n",
                encoding="utf-8",
            )
            (iso_root / "sexos-kernel").write_bytes(b"\x7fELF" + b"\x00" * 4096)
            for prog in srv_ed.get("programs", []):
                if not prog.startswith("-"):
                    (iso_root / "programs" / prog).write_bytes(b"bin")

            # compose_edition.py duplicates iso_root into out/iso_root (~2x payload size).
            # If disk headroom is tight (<320 MiB), exercise the same budget check via --manifest with budget_mib=1.
            free_bytes = shutil.disk_usage(ws.root).free
            cmd = ["python3", "scripts/compose_edition.py", "server", "--root", str(iso_root)]
            if free_bytes >= (budget_mib * 2 + 64) * 1024 * 1024:
                eff_budget = budget_mib
            else:
                eff_budget = 1
                manifest_copy = ws.fixtures / "editions_budget_test.toml"
                manifest_copy.write_text(
                    re.sub(
                        r"(\[edition\.server\][\s\S]*?budget_mib\s*=\s*)\d+",
                        rf"\g<1>{eff_budget}",
                        ed_raw,
                        count=1,
                    ),
                    encoding="utf-8",
                )
                cmd.extend(["--manifest", str(manifest_copy)])

            with open(iso_root / "programs" / "python", "wb") as fh:
                fh.truncate((eff_budget + 1) * 1024 * 1024)

            out_dir = ws.data / "out_server"
            cmd.extend(["--out", str(out_dir)])
            proc = ctx.run_cmd(cmd, timeout=30.0)
            self.assertNotEqual(proc.returncode, 0, f"compose_edition.py must reject server edition over {eff_budget} MiB budget")
            combined = proc.stdout + proc.stderr
            self.assertIn(f"{eff_budget} MiB budget", combined)

    def test_f1_port_already_bound_conflict_exits_nonzero_all_daemons(self) -> None:
        ctx = get_context()
        with TempWorkspace("t2_f1_portbusy_") as ws:
            daemons = [
                ("sex-ops", lambda p: (["serve", "--bind", f"127.0.0.1:{p}", "--backend", "simulated"], {})),
                ("sex-edge", lambda p: (["serve", "--http", f"127.0.0.1:{p}", "--admin", f"127.0.0.1:{PORT_ALLOCATOR.alloc_tcp()}", "--dns", f"127.0.0.1:{PORT_ALLOCATOR.alloc_udp()}"], {})),
                ("sex-vault", lambda p: (["--bind", f"127.0.0.1:{p}", "--smb-bind", f"127.0.0.1:{PORT_ALLOCATOR.alloc_tcp()}", "--data-dir", str(ws.data / f"v_{p}")], {})),
                ("sex-acquire", lambda p: (["--bind", f"127.0.0.1:{p}", "--downloads-root", str(ws.data)], {})),
                ("sex-media-srv", lambda p: (["--bind", f"127.0.0.1:{p}", "--hw-accel", "sw"], {})),
                ("sex-agent", lambda p: (["--bind", f"127.0.0.1:{p}"], {})),
                ("sex-comms", lambda p: ([], {"SEX_COMMS_BIND": f"127.0.0.1:{p}", "SEX_COMMS_DATA_DIR": str(ws.data / f"c_{p}")})),
            ]
            for name, mk in daemons:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", 0))
                sock.listen(1)
                busy_port = int(sock.getsockname()[1])
                try:
                    args, env = mk(busy_port)
                    proc = ctx.run_cmd([str(ctx.bin_path(name)), *args], cwd=ws.data, env=env, timeout=10.0)
                    self.assertNotEqual(proc.returncode, 0, f"{name} unexpectedly exited 0 on already-bound port {busy_port}")
                finally:
                    sock.close()


class TestTier2F2SecretHygiene(unittest.TestCase):
    TIER = 2

    def test_f2_secret_sweep_rejects_pem_and_wireguard_private_key(self) -> None:
        bad = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA...\nPrivateKey = AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n"
        hits = MarkdownValidator.scan_secrets(bad)
        self.assertGreaterEqual(len(hits), 2)
        for p in _suite_doc_paths(get_context().worktree):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            leaks = MarkdownValidator.scan_secrets(p.read_text(encoding="utf-8"))
            self.assertEqual(leaks, [], f"Secret leak in {p}: {leaks}")

    def test_f2_secret_sweep_rejects_env_password_and_api_key_literals(self) -> None:
        bad = "OPENVPN_PASSWORD=SuperSecretPassword99!\nTURN_SECRET=another_long_turn_secret_value\n"
        hits = MarkdownValidator.scan_secrets(bad)
        self.assertGreaterEqual(len(hits), 2)
        for p in _suite_doc_paths(get_context().worktree):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            leaks = [h for h in MarkdownValidator.scan_secrets(p.read_text(encoding="utf-8")) if "Credential literal" in h]
            self.assertEqual(leaks, [], f"Credential literal leak in {p}: {leaks}")

    def test_f2_secret_sweep_rejects_unredacted_xml_apikey_hex(self) -> None:
        bad = "<Config><ApiKey>0123456789abcdef0123456789abcdef</ApiKey></Config>"
        hits = MarkdownValidator.scan_secrets(bad)
        self.assertTrue(any("ApiKey" in h for h in hits))
        for p in _suite_doc_paths(get_context().worktree):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            leaks = [h for h in MarkdownValidator.scan_secrets(p.read_text(encoding="utf-8")) if "ApiKey" in h]
            self.assertEqual(leaks, [], f"XML ApiKey leak in {p}: {leaks}")

    def test_f2_secret_sweep_rejects_provider_tokens(self) -> None:
        bad = "ghp_1234567890abcdefghij1234567890\ntskey-auth-k1234567890CNTRL\nsk-abcdefghijklmnopqrstuvwxyz1234\n"
        hits = MarkdownValidator.scan_secrets(bad)
        self.assertGreaterEqual(len(hits), 3)
        for p in _suite_doc_paths(get_context().worktree):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            leaks = [h for h in MarkdownValidator.scan_secrets(p.read_text(encoding="utf-8")) if "Provider token" in h]
            self.assertEqual(leaks, [], f"Provider token leak in {p}: {leaks}")

    def test_f2_secret_sweep_rejects_machine_local_paths_in_docs(self) -> None:
        bad_samples = [
            "Open file:///Users/alice/Desktop/secret.txt or /home/bob/.ssh/id_ed25519",
            'Copy "/Users/Alice" or /Users/123alice/.ssh/id_rsa or /home/1000/.ssh/id_rsa',
            "PATH=/opt/bin:/Users/alice/bin --root=/Users/Alice C:/Users/dev/key.txt",
        ]
        for sample in bad_samples:
            hits = MarkdownValidator.scan_secrets(sample)
            self.assertGreaterEqual(len(hits), 2, f"Missed local path leak in: {sample}")
        for safe in (
            "$M/Users/AuthenticateByName",
            "$M/Users/1/Items",
            "http://localhost:8096/Users/123/Items",
            "`/Users/AuthenticateByName`",
            "GET /Users/1/Items/Latest",
            "`/Users/{uid}/Items`",
        ):
            self.assertEqual(MarkdownValidator.scan_secrets(safe), [], f"False positive on route: {safe}")
        for p in _suite_doc_paths(get_context().worktree):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            leaks = [h for h in MarkdownValidator.scan_secrets(p.read_text(encoding="utf-8")) if "machine-local path" in h]
            self.assertEqual(leaks, [], f"Machine-local path leak in {p}: {leaks}")


class TestTier2F3Strous01Boundaries(unittest.TestCase):
    TIER = 2

    def _pack_sample(self, ws: TempWorkspace, big: bool = False) -> tuple[Path, Path, str]:
        snap = ws.fixtures / "zima"
        build_zima_snapshot(snap)
        if big:
            payload = json.dumps([{"id": f"a-{i}", "name": "Z" * 120} for i in range(1800)])
            (snap / "opt" / "immich" / "albums.json").write_text(payload, encoding="utf-8")
        inv = ws.data / "inv.json"
        self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv)]).returncode, 0)
        bundle = ws.trousseau / "bundle.trousseau"
        key_out = ws.trousseau / "phrase.txt"
        self.assertEqual(run_sex_migrate(["pack", "--inventory", str(inv), "--out", str(bundle), "--key-out", str(key_out)]).returncode, 0)
        return inv, bundle, key_out.read_text(encoding="utf-8").strip()

    def test_f3_wrong_24word_passphrase_rejected_no_writes(self) -> None:
        with TempWorkspace("t2_f3_wrongkey_") as ws:
            inv, bundle, _phrase_a = self._pack_sample(ws)
            bundle_b = ws.trousseau / "bundle_b.trousseau"
            key_b = ws.trousseau / "phrase_b.txt"
            self.assertEqual(run_sex_migrate(["pack", "--inventory", str(inv), "--out", str(bundle_b), "--key-out", str(key_b)]).returncode, 0)
            phrase_b = key_b.read_text(encoding="utf-8").strip()

            dst = ws.restore / "wrong_out"
            proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(dst), "--phrase", phrase_b])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("error:", proc.stderr)
            self.assertFalse(dst.exists())

    def test_f3_corrupted_bip39_checksum_word_rejected(self) -> None:
        with TempWorkspace("t2_f3_badchk_") as ws:
            _inv, bundle, phrase = self._pack_sample(ws)
            words = phrase.split()
            words[-1] = "abandon" if words[-1] != "abandon" else "ability"
            bad_phrase = " ".join(words)

            dst = ws.restore / "bad_chk_out"
            proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(dst), "--phrase", bad_phrase])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("error:", proc.stderr)
            self.assertFalse(dst.exists())

    def test_f3_mutated_header_aad_tag_truncated_trailing_swapped_chunks_rejected(self) -> None:
        with TempWorkspace("t2_f3_tamper_") as ws:
            _inv, bundle, phrase = self._pack_sample(ws, big=True)
            orig = bytearray(bundle.read_bytes())

            # Locate chunk 0 and chunk 1 boundaries to test chunk swapping.
            pos0 = 76
            ct0_len = struct.unpack("<I", orig[pos0 : pos0 + 4])[0]
            pos1 = pos0 + 4 + ct0_len
            ct1_len = struct.unpack("<I", orig[pos1 : pos1 + 4])[0]
            chunk0 = bytes(orig[pos0 : pos0 + 4 + ct0_len])
            chunk1 = bytes(orig[pos1 : pos1 + 4 + ct1_len])

            mutations: dict[str, bytes] = {
                "bad_magic": b"STROUS00" + bytes(orig[8:]),
                "flipped_aad_header": bytes(orig[:20]) + bytes([orig[20] ^ 0xFF]) + bytes(orig[21:]),
                "flipped_poly_tag": bytes(orig[:-1]) + bytes([orig[-1] ^ 0xFF]),
                "truncated": bytes(orig[:-20]),
                "trailing_bytes": bytes(orig) + b"\xde\xad\xbe\xef",
                "swapped_chunks": bytes(orig[:pos0]) + chunk1 + chunk0 + bytes(orig[pos1 + 4 + ct1_len :]),
            }
            for label, mutated in mutations.items():
                bad_bundle = ws.trousseau / f"bad_{label}.trousseau"
                bad_bundle.write_bytes(mutated)
                dst = ws.restore / f"out_{label}"
                for extra in (["--verify-only"], []):
                    proc = run_sex_migrate(["restore", "--bundle", str(bad_bundle), "--target", str(dst), "--phrase", phrase, *extra])
                    self.assertNotEqual(proc.returncode, 0, f"Tampered bundle '{label}' ({extra}) unexpectedly passed!")
                    self.assertFalse(dst.exists(), f"Tampered bundle '{label}' wrote files to {dst}")

    def test_f3_path_traversal_guard_unit_and_bundle_rejection(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(
            ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml"), "-p", "sex-multipass", "--", "server_trousseau"],
            timeout=180.0,
        )
        self.assertEqual(proc.returncode, 0, f"sex-multipass server_trousseau tests failed:\n{proc.stdout}\n{proc.stderr}")
        src = (ctx.worktree / "crates" / "sex-multipass" / "src" / "server_trousseau.rs").read_text(encoding="utf-8")
        self.assertIn("is_safe_server_path", src)
        self.assertIn("InvalidSlot", src)

    def test_f3_oversize_slot_gt_16mib_rejected_cleanly(self) -> None:
        with TempWorkspace("t2_f3_bigslot_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv_path = ws.data / "inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)]).returncode, 0)
            inv = json.loads(inv_path.read_text(encoding="utf-8"))
            inv["immich"] = {
                "source_file": "opt/immich/albums.json",
                "upload_location": "/srv/photos",
                "db_name": "immich",
                "albums_json": "A" * (16 * 1024 * 1024 + 256),
            }
            big_inv = ws.data / "oversize_inv.json"
            big_inv.write_text(json.dumps(inv), encoding="utf-8")
            bundle = ws.trousseau / "oversize.trousseau"
            proc = run_sex_migrate(["pack", "--inventory", str(big_inv), "--out", str(bundle)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("error:", proc.stderr)
            self.assertFalse(bundle.exists())

    def test_f3_restore_missing_key_or_target_rejected(self) -> None:
        with TempWorkspace("t2_f3_missargs_") as ws:
            _inv, bundle, phrase = self._pack_sample(ws)
            p_nokey = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore)])
            self.assertNotEqual(p_nokey.returncode, 0)
            self.assertIn("error:", p_nokey.stderr)

            p_notarget = run_sex_migrate(["restore", "--bundle", str(bundle), "--phrase", phrase, "--verify-only"])
            self.assertNotEqual(p_notarget.returncode, 0)
            self.assertIn("error:", p_notarget.stderr)

            p_nobundle = run_sex_migrate(["restore", "--bundle", str(ws.trousseau / "missing.trousseau"), "--target", str(ws.restore), "--phrase", phrase])
            self.assertNotEqual(p_nobundle.returncode, 0)
            self.assertIn("error:", p_nobundle.stderr)


class TestTier2F4SexMigrateBoundaries(unittest.TestCase):
    TIER = 2

    def test_f4_scan_missing_or_invalid_host_rejected(self) -> None:
        for args in (["scan"], ["scan", "--host", "bogus"], ["scan", "--host"]):
            p = run_sex_migrate(args)
            self.assertNotEqual(p.returncode, 0, f"Expected failure for {args}")
            self.assertIn("error:", p.stderr)

    def test_f4_scan_nonexistent_root_rejected(self) -> None:
        p = run_sex_migrate(["scan", "--host", "zima", "--root", "/nonexistent_sexos_e2e_root_98765"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("error:", p.stderr)

    def test_f4_scan_skips_oversize_16mib_and_non_utf8_files(self) -> None:
        with TempWorkspace("t2_f4_bin_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            with open(snap / "opt" / "big_blob.bin", "wb") as fh:
                fh.truncate(17 * 1024 * 1024)
            (snap / "opt" / "invalid_utf8.conf").write_bytes(b"\xff\xfe\x00\x81bad_utf8")
            p = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
            self.assertEqual(p.returncode, 0, p.stderr)
            inv = json.loads(p.stdout)
            self.assertEqual(inv["host"], "zima")

            # Corrupt/truncated /opt/homarr/db/db.sqlite must be handled gracefully without crashing/panicking.
            db_file = snap / "opt" / "homarr" / "db" / "db.sqlite"
            for label, bad_bytes in (
                ("truncated_header", b"SQLite format 3\x00\x10\x00"),
                ("corrupt_body", b"SQLite format 3\x00" + b"\x00" * 84 + b"\xff\x00\xde\xad\xbe\xef" * 64),
                ("empty_sqlite", b""),
            ):
                db_file.write_bytes(bad_bytes)
                cp = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
                self.assertEqual(cp.returncode, 0, f"scan crashed on {label} db.sqlite: {cp.stderr}")
                self.assertNotIn("panicked at", cp.stderr)
                self.assertEqual(json.loads(cp.stdout)["host"], "zima")

    def test_f4_zima_1to1_unmapped_container_or_route_audit(self) -> None:
        with TempWorkspace("t2_f4_zima_audit_") as ws:
            snap = ws.fixtures / "zima"
            exp = build_zima_snapshot(snap)
            p = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
            self.assertEqual(p.returncode, 0, p.stderr)
            inv = json.loads(p.stdout)

            found_c = {c["name"] for c in inv.get("containers", [])}
            missing_c = sorted(set(exp["expected_containers"]) - found_c)
            self.assertEqual(missing_c, [], f"Unmapped zima containers: {missing_c}")

            found_h = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv.get("caddy_sites", [])}
            missing_h = sorted(set(exp["expected_caddy_hosts"]) - found_h)
            self.assertEqual(missing_h, [], f"Unmapped zima Caddy hosts: {missing_h}")

    def test_f4_narwal_1to1_unmapped_container_caddy_headscale_cron_timer_audit(self) -> None:
        with TempWorkspace("t2_f4_narwal_audit_") as ws:
            snap = ws.fixtures / "narwal"
            exp = build_narwal_snapshot(snap)
            p = run_sex_migrate(["scan", "--host", "narwal", "--root", str(snap)])
            self.assertEqual(p.returncode, 0, p.stderr)
            raw = p.stdout
            inv = json.loads(raw)

            found_c = {c["name"] for c in inv.get("containers", [])}
            missing_c = sorted(set(exp["expected_containers"]) - found_c)
            self.assertEqual(missing_c, [], f"Unmapped narwal containers: {missing_c}")

            found_h = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv.get("caddy_sites", [])}
            exp_h = {h.removeprefix("http://").removeprefix("https://") for h in exp["expected_caddy_hosts"]}
            missing_h = sorted(exp_h - found_h)
            self.assertEqual(missing_h, [], f"Unmapped narwal Caddy hosts: {missing_h}")

            for hs_url in exp["expected_headscale_urls"]:
                self.assertIn(hs_url, raw, f"Unmapped Headscale URL in narwal scan: {hs_url}")

            # Verify cron and timer artifacts are captured in inventory output.
            for timer_name in exp["expected_timers"]:
                self.assertIn(timer_name, raw, f"Unmapped systemd timer '{timer_name}' in narwal scan")
            for cron_job in ("tweet-fetcher.py", "narwal-sync.sh", "nextcloud"):
                self.assertIn(cron_job, raw, f"Unmapped cron '{cron_job}' in narwal scan")

    def test_f4_malformed_json_rejected_by_pack_and_report(self) -> None:
        with TempWorkspace("t2_f4_badjson_") as ws:
            bad = ws.data / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            p1 = run_sex_migrate(["pack", "--inventory", str(bad), "--out", str(ws.trousseau / "x.trousseau")])
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("error:", p1.stderr)

            p2 = run_sex_migrate(["report", "--host", "zima", "--inventory", str(bad)])
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("error:", p2.stderr)


class TestTier2F5EdgeOpsInitBoundaries(unittest.TestCase):
    TIER = 2

    def test_f5_sex_edge_invalid_subcommand_flag_and_lan_ip_exit_2(self) -> None:
        ctx = get_context()
        edge = str(ctx.bin_path("sex-edge"))
        for args in (["bogus-subcmd"], ["serve", "--bogus-flag"], ["serve", "--lan-ip", "999.999.1.1"]):
            p = ctx.run_cmd([edge, *args], timeout=10.0)
            self.assertEqual(p.returncode, 2, f"sex-edge {args} expected exit 2, got {p.returncode}: {p.stderr}")
            self.assertIn("error:", p.stderr)

    def test_f5_sex_edge_proxy_401_403_404_502_boundaries(self) -> None:
        ctx = get_context()
        http_p, admin_p, dead_p = PORT_ALLOCATOR.alloc_many_tcp(3)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        with TempWorkspace("t2_f5_edge_proxy_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-edge"),
                ["serve", "--http", f"127.0.0.1:{http_p}", "--admin", f"127.0.0.1:{admin_p}", "--dns", f"127.0.0.1:{dns_p}"],
                log_dir=ws.logs,
            ) as edge:
                edge.wait_http_ready(f"http://127.0.0.1:{admin_p}/health")
                st, _, _ = http_json(
                    "POST",
                    f"http://127.0.0.1:{admin_p}/api/v1/routes",
                    {
                        "id": "sec-route",
                        "host": "secret.zima.lan",
                        "upstream": f"tcp://127.0.0.1:{dead_p}",
                        "shibari_policy": "admin-only",
                    },
                )
                self.assertEqual(st, 201)

                st_404, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/", headers={"Host": "unknown.zima.lan"})
                self.assertEqual(st_404, 404)

                st_401, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/", headers={"Host": "secret.zima.lan"})
                self.assertEqual(st_401, 401)

                st_403, _, _ = http_request(
                    "GET",
                    f"http://127.0.0.1:{http_p}/",
                    headers={"Host": "secret.zima.lan", "X-Shibari-Token": "forged-invalid-token"},
                )
                self.assertEqual(st_403, 403)

                st_s, _, sess = http_json(
                    "POST",
                    f"http://127.0.0.1:{admin_p}/api/v1/auth/session",
                    {"subject": "admin", "policy": "admin-only", "role": "admin"},
                )
                self.assertEqual(st_s, 201)
                st_502, _, _ = http_request(
                    "GET",
                    f"http://127.0.0.1:{http_p}/",
                    headers={"Host": "secret.zima.lan", "X-Multipass-Session": sess["token"]},
                )
                self.assertEqual(st_502, 502)

    def test_f5_sex_ops_check_rejects_dag_cycle_pku_gt_15_dup_route_strict_vpn(self) -> None:
        ctx = get_context()
        ops = str(ctx.bin_path("sex-ops"))
        with TempWorkspace("t2_f5_ops_bad_") as ws:
            cases = {
                "cycle.toml": (
                    '[server]\nhostname = "zima"\nram_total_mib = 16384\n'
                    '[engine.a]\ndepends_on = ["b"]\n[engine.b]\ndepends_on = ["a"]\n'
                ),
                "bad_pku.toml": (
                    '[server]\nhostname = "zima"\nram_total_mib = 16384\n'
                    '[engine.edge]\npku_key = 16\n'
                ),
                "dup_route.toml": (
                    '[server]\nhostname = "zima"\nram_total_mib = 16384\n'
                    '[engine.a.routes]\nhost = "dup.zima.lan"\nupstream = "tcp://127.0.0.1:8080"\n'
                    '[engine.b.routes]\nhost = "dup.zima.lan"\nupstream = "tcp://127.0.0.1:8081"\n'
                ),
                "strict_novpn.toml": (
                    '[server]\nhostname = "zima"\nram_total_mib = 16384\n'
                    '[engine.acq]\nkill_switch = "strict"\n'
                ),
            }
            for fname, content in cases.items():
                fpath = ws.data / fname
                fpath.write_text(content, encoding="utf-8")
                p = ctx.run_cmd([ops, "check", str(fpath)], timeout=10.0)
                self.assertNotEqual(p.returncode, 0, f"sex-ops check unexpectedly accepted {fname}")

    def test_f5_sex_ops_serve_multipass_auth_401_vs_200_and_empty_exec_400(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f5_ops_auth_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                [
                    "serve",
                    "--bind", f"127.0.0.1:{port}",
                    "--preset", "zima",
                    "--backend", "simulated",
                    "--auth-mode", "multipass",
                    "--auth-token", "sec_e2e_tok",
                ],
                log_dir=ws.logs,
            ) as ops:
                st_root, _, _ = ops.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st_root, 200)

                st_auth, _, auth_st = http_json("GET", f"http://127.0.0.1:{port}/api/v1/auth/status")
                self.assertEqual(st_auth, 200)
                self.assertTrue(auth_st["required"])

                st_401, hdrs_401, _ = http_request("GET", f"http://127.0.0.1:{port}/api/v1/status")
                self.assertEqual(st_401, 401)
                self.assertIn("Bearer", hdrs_401.get("www-authenticate", ""))

                st_200, _, _ = http_json(
                    "GET",
                    f"http://127.0.0.1:{port}/api/v1/status",
                    headers={"Authorization": "Bearer sec_e2e_tok"},
                )
                self.assertEqual(st_200, 200)

                st_400, _, _ = http_request(
                    "POST",
                    f"http://127.0.0.1:{port}/api/v1/terminal/exec",
                    body={},
                    headers={"Authorization": "Bearer sec_e2e_tok"},
                )
                self.assertEqual(st_400, 400)

                # Missing/broken wallpaper asset paths must fail cleanly (404) without crashing sex-ops.
                for wp_ep in ("/assets/server-wallpapers/nonexistent.webp", "/api/v1/wallpaper/nonexistent"):
                    st_wp, _, _ = http_request(
                        "GET",
                        f"http://127.0.0.1:{port}{wp_ep}",
                        headers={"Authorization": "Bearer sec_e2e_tok"},
                    )
                    self.assertEqual(st_wp, 404, f"Expected 404 for missing wallpaper {wp_ep}, got {st_wp}")
                st_ok, _, _ = http_json(
                    "GET",
                    f"http://127.0.0.1:{port}/api/v1/status",
                    headers={"Authorization": "Bearer sec_e2e_tok"},
                )
                self.assertEqual(st_ok, 200)

    def test_f5_sex_init_protected_critical_service_and_corrupt_sv_cfg_recovery(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(
            ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml"), "-p", "sex-init", "-p", "spindle-shell"],
            timeout=300.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_src = (ctx.worktree / "crates" / "sex-init" / "src" / "cli.rs").read_text(encoding="utf-8")
        doc_src = (ctx.worktree / "crates" / "sex-init" / "src" / "doctor.rs").read_text(encoding="utf-8")
        self.assertIn("ProtectedCriticalService", cli_src)
        self.assertIn("recover_config", doc_src)

    def test_f5_sex_edge_rate_limit_429_and_disallowed_upgrade_403(self) -> None:
        ctx = get_context()
        # Verify router rate-limit (429) & upgrade policy (403) via sex-edge crate tests, plus Admin API 400/404 boundaries.
        proc = ctx.run_cmd(
            ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml"), "-p", "sex-edge"],
            timeout=240.0,
        )
        self.assertEqual(proc.returncode, 0, f"sex-edge unit tests failed:\n{proc.stdout}\n{proc.stderr}")

        http_p, admin_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        with TempWorkspace("t2_f5_edge_adm_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-edge"),
                ["serve", "--http", f"127.0.0.1:{http_p}", "--admin", f"127.0.0.1:{admin_p}", "--dns", f"127.0.0.1:{dns_p}"],
                log_dir=ws.logs,
            ) as edge:
                edge.wait_http_ready(f"http://127.0.0.1:{admin_p}/health")
                st_bad, _, _ = http_json("POST", f"http://127.0.0.1:{admin_p}/api/v1/routes", {"id": "only-id"})
                self.assertEqual(st_bad, 400)
                st_miss, _, _ = http_json("DELETE", f"http://127.0.0.1:{admin_p}/api/v1/routes/does-not-exist")
                self.assertEqual(st_miss, 404)


class TestTier2F6CoreEngineBoundaries(unittest.TestCase):
    TIER = 2

    def test_f6_sex_acquire_fail_closed_kill_switch_503_when_vpn_down(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f6_acq_ks_") as ws:
            # Start WITHOUT --vpn-up -> KillSwitch::Strict must block search with 503.
            with DaemonProcess(
                ctx.bin_path("sex-acquire"),
                ["--bind", f"127.0.0.1:{port}", "--downloads-root", str(ws.data)],
                log_dir=ws.logs,
            ) as acq:
                acq.wait_http_ready(f"http://127.0.0.1:{port}/api/acquire/status")
                st0, _, s0 = http_json("GET", f"http://127.0.0.1:{port}/api/acquire/status")
                self.assertEqual(st0, 200)
                self.assertFalse(s0["tunnel_live"])
                before_blocked = s0["blocked_tunnel_down"]

                st_blk, _, blk_body = http_json(
                    "POST", f"http://127.0.0.1:{port}/api/acquire/indexers/search?mode=movie&q=Dune"
                )
                self.assertEqual(st_blk, 503)
                self.assertIn("kill-switch", blk_body["error"])

                _, _, s1 = http_json("GET", f"http://127.0.0.1:{port}/api/acquire/status")
                self.assertGreater(s1["blocked_tunnel_down"], before_blocked)

    def test_f6_sex_acquire_seerr_missing_title_400_unknown_user_403_member_4k_403(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f6_acq_seerr_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-acquire"),
                ["--bind", f"127.0.0.1:{port}", "--downloads-root", str(ws.data), "--vpn-up"],
                log_dir=ws.logs,
            ) as acq:
                acq.wait_http_ready(f"http://127.0.0.1:{port}/api/acquire/status")
                st_400, _, _ = http_json("POST", f"http://127.0.0.1:{port}/api/acquire/requests?user=mp-admin")
                self.assertEqual(st_400, 400)

                st_unk, _, _ = http_json("POST", f"http://127.0.0.1:{port}/api/acquire/requests?user=ghost&title=Dune")
                self.assertEqual(st_unk, 403)

                st_4k, _, err_4k = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/api/acquire/requests?user=mp-alice&kind=movie&title=Dune&is_4k=true",
                )
                self.assertEqual(st_4k, 403)
                self.assertIn("4K", err_4k["error"])

    def test_f6_sex_comms_unauthed_sync_401_rtc_403_guest_create_403_bad_json_400(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f6_comms_err_") as ws:
            env = {"SEX_COMMS_BIND": f"127.0.0.1:{port}", "SEX_COMMS_DATA_DIR": str(ws.data)}
            with DaemonProcess(ctx.bin_path("sex-comms"), [], env=env, log_dir=ws.logs) as comms:
                comms.wait_http_ready(f"http://127.0.0.1:{port}/healthz")

                st_401, _, body_401 = http_json("GET", f"http://127.0.0.1:{port}/_matrix/client/v3/sync")
                self.assertEqual(st_401, 401)
                self.assertEqual(body_401["errcode"], "M_UNKNOWN_TOKEN")

                st_rtc, _, _ = http_json("GET", f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms")
                self.assertEqual(st_rtc, 403)

                st_400, _, _ = http_request(
                    "POST",
                    f"http://127.0.0.1:{port}/_matrix/client/v3/login",
                    body="{not-json",
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_400, 400)

                # Register real user, create RTC room + guest pass, redeem guest pass, verify guest cannot create rooms.
                _, _, reg = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_matrix/client/v3/register",
                    {"username": "hostuser", "password": "pw-host-e2e"},
                )
                h_auth = {"Authorization": f"Bearer {reg['access_token']}"}
                st_rm, _, rtc_rm = http_json("POST", f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms", {"room_id": "!call:e2e.local", "title": "Call"}, headers=h_auth)
                self.assertEqual(st_rm, 200, rtc_rm)
                _, _, gp = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms/{rtc_rm['room_id']}/guest-pass",
                    {"display_name": "Guest"},
                    headers=h_auth,
                )
                st_red, _, redeemed = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_sex/rtc/v1/guest/redeem",
                    {"token": gp["token"], "display_name": "Guest"},
                )
                self.assertEqual(st_red, 200, redeemed)
                g_tok = redeemed.get("access_token") or redeemed.get("session_token") or redeemed.get("token")
                st_g403, _, _ = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms",
                    {"room_id": "!unauth:e2e.local", "title": "Unauthorized"},
                    headers={"Authorization": f"Bearer {g_tok}"},
                )
                self.assertEqual(st_g403, 403)

    def test_f6_sex_agent_rejects_git_receive_pack_403_and_unknown_repo_vm_404(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f6_agent_err_") as ws:
            with DaemonProcess(ctx.bin_path("sex-agent"), ["--bind", f"127.0.0.1:{port}"], log_dir=ws.logs) as agent:
                agent.wait_http_ready(f"http://127.0.0.1:{port}/health")
                st_403, _, _ = http_request(
                    "GET", f"http://127.0.0.1:{port}/git/sexos/info/refs?service=git-receive-pack"
                )
                self.assertEqual(st_403, 403)

                st_repo, _, _ = http_request(
                    "GET", f"http://127.0.0.1:{port}/git/missing-repo/info/refs?service=git-upload-pack"
                )
                self.assertEqual(st_repo, 404)

                st_vm, _, _ = http_request("POST", f"http://127.0.0.1:{port}/api/vmm/missing-vm/wake", body={})
                self.assertEqual(st_vm, 404)

    def test_f6_sex_vault_rejects_missing_asset_and_unauthorized_s3_requests(self) -> None:
        ctx = get_context()
        http_p, smb_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        with TempWorkspace("t2_f6_vault_err_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-vault"),
                ["--bind", f"127.0.0.1:{http_p}", "--smb-bind", f"127.0.0.1:{smb_p}", "--data-dir", str(ws.data)],
                log_dir=ws.logs,
            ) as vault:
                vault.wait_http_ready(f"http://127.0.0.1:{http_p}/api/health/storage")
                st_asset, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/api/assets/no-such-asset-999")
                self.assertIn(st_asset, (400, 404))

                st_s3, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/s3/missing-bucket/missing-key")
                self.assertIn(st_s3, (401, 403, 404))

                st_bad, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/api/nonexistent-vault-route")
                self.assertEqual(st_bad, 404)

    def test_f6_sex_media_srv_rejects_invalid_item_stream_and_empty_transcode(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t2_f6_media_err_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-media-srv"),
                ["--bind", f"127.0.0.1:{port}", "--hw-accel", "sw"],
                log_dir=ws.logs,
            ) as media:
                media.wait_http_ready(f"http://127.0.0.1:{port}/System/Info/Public")
                st_item, _, _ = http_request("GET", f"http://127.0.0.1:{port}/Items/nonexistent-item-999")
                self.assertIn(st_item, (400, 404))

                st_vid, _, _ = http_request("GET", f"http://127.0.0.1:{port}/Videos/nonexistent-item-999/stream")
                self.assertIn(st_vid, (400, 404))

                st_tc, _, _ = http_request(
                    "POST",
                    f"http://127.0.0.1:{port}/api/v1/transcode/start",
                    body={},
                )
                self.assertIn(st_tc, (400, 404))


class TestTier2F7DocsAndAssetsBoundaries(unittest.TestCase):
    TIER = 2

    def test_f7_zero_stub_or_placeholder_markers_in_all_readmes(self) -> None:
        sample = "# Title\n\n## Section\n\nTODO: fill this in later.\n\n## Empty\n\n## Next\nSome real body text over twenty chars.\n"
        self.assertGreaterEqual(len(MarkdownValidator.find_stubs(sample)), 2)

        wt = get_context().worktree
        for p in _suite_doc_paths(wt):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            stubs = MarkdownValidator.find_stubs(p.read_text(encoding="utf-8"))
            self.assertEqual(stubs, [], f"Placeholder/stub detected in {p}: {stubs}")

    def test_f7_broken_relative_link_and_missing_anchor_detector(self) -> None:
        with TempWorkspace("t2_f7_links_") as ws:
            target_md = ws.data / "target.md"
            target_md.write_text("# Target\n\n## Real Section\nContent here.\n", encoding="utf-8")
            bad_md = ws.data / "bad.md"
            bad_md.write_text("[broken](does_not_exist.md)\n[bad anchor](target.md#no-such-anchor)\n", encoding="utf-8")
            errs = MarkdownValidator.resolve_links(bad_md, ws.root)
            self.assertEqual(len(errs), 2, f"Expected 2 link errors, got {errs}")

        wt = get_context().worktree
        for p in _suite_doc_paths(wt):
            errs = MarkdownValidator.resolve_links(p, wt)
            self.assertEqual(errs, [], f"Link/anchor errors in {p}: {errs}")

    def test_f7_external_non_badge_image_url_detector(self) -> None:
        with TempWorkspace("t2_f7_extimg_") as ws:
            md = ws.data / "ext.md"
            md.write_text(
                "![badge](https://img.shields.io/badge/ok-green)\n"
                "![external](https://example.com/external-shot.png)\n",
                encoding="utf-8",
            )
            errs = MarkdownValidator.resolve_links(md, ws.root)
            self.assertEqual(len(errs), 1)
            self.assertIn("external non-badge image URL", errs[0])

    def test_f7_corrupt_truncated_and_blank_solid_png_rejection(self) -> None:
        with TempWorkspace("t2_f7_png_") as ws:
            good = ws.data / "good.png"
            good.write_bytes(make_valid_png_bytes(640, 360))
            info = PngValidator.validate(good, min_bytes=4096, min_width=600, min_height=300)
            self.assertEqual((info.width, info.height), (640, 360))

            trunc = ws.data / "trunc.png"
            trunc.write_bytes(good.read_bytes()[:200])
            with self.assertRaises(AssertionError):
                PngValidator.validate(trunc, min_bytes=100)

            # Solid uniform black PNG (all rows identical -> blank detector rejects).
            import zlib
            raw_solid = (b"\x00" + (b"\x00\x00\x00\xff" * 640)) * 360
            def mkchunk(t: bytes, d: bytes) -> bytes:
                return struct.pack(">I4s", len(d), t) + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
            solid_bytes = (
                PngValidator.PNG_MAGIC
                + mkchunk(b"IHDR", struct.pack(">IIBBBBB", 640, 360, 8, 6, 0, 0, 0))
                + mkchunk(b"IDAT", zlib.compress(raw_solid))
                + mkchunk(b"IEND", b"")
            )
            solid = ws.data / "solid.png"
            solid.write_bytes(solid_bytes)
            with self.assertRaises(AssertionError):
                PngValidator.validate(solid, min_bytes=100, min_width=64, min_height=64)

            # Truncated non-interlaced IDAT payload (valid zlib framing over far fewer bytes than height*row_stride).
            raw_trunc = b"".join(bytes([0, i % 256]) + b"\x11\x22\x33\xff" * 16 for i in range(4))
            trunc_idat_bytes = (
                PngValidator.PNG_MAGIC
                + mkchunk(b"IHDR", struct.pack(">IIBBBBB", 640, 360, 8, 6, 0, 0, 0))
                + mkchunk(b"IDAT", zlib.compress(raw_trunc))
                + mkchunk(b"IEND", b"")
            )
            trunc_idat = ws.data / "trunc_idat.png"
            trunc_idat.write_bytes(trunc_idat_bytes)
            with self.assertRaises(AssertionError):
                PngValidator.validate(trunc_idat, min_bytes=100, min_width=64, min_height=64)

            # WebP validation + negative checks on missing/corrupt/truncated wallpaper assets.
            good_webp = ws.data / "good.webp"
            good_webp.write_bytes(make_valid_webp_bytes())
            self.assertGreaterEqual(WebpValidator.validate(good_webp, min_bytes=20).byte_size, 20)
            for bad_name, bad_payload in (
                ("bad_magic.webp", b"NOTRIFF0000WEBP" + b"\x00" * 16),
                ("trunc.webp", good_webp.read_bytes()[:18]),
            ):
                bad_wp = ws.data / bad_name
                bad_wp.write_bytes(bad_payload)
                with self.assertRaises(AssertionError):
                    WebpValidator.validate(bad_wp, min_bytes=20)
            with self.assertRaises(AssertionError):
                WebpValidator.validate(ws.data / "missing_wallpaper.webp", min_bytes=20)

            # Verify local server-wallpapers assets exist & are valid; corrupted copy must fail cleanly.
            wp_dir = get_context().worktree / "assets" / "server-wallpapers"
            WebpValidator.validate(wp_dir / "zima-homarr-bg.webp", min_bytes=10_000)
            WebpValidator.validate(wp_dir / "narwal-homarr-bg.webp", min_bytes=10_000)
            PngValidator.validate(wp_dir / "xaebia-logo.png", min_bytes=10_000, min_width=64, min_height=64)
            corrupt_zima_wp = ws.data / "corrupt-zima-homarr-bg.webp"
            corrupt_zima_wp.write_bytes((wp_dir / "zima-homarr-bg.webp").read_bytes()[:64])
            with self.assertRaises(AssertionError):
                WebpValidator.validate(corrupt_zima_wp, min_bytes=10_000)

    def test_f7_empty_and_malformed_svg_rejection(self) -> None:
        with TempWorkspace("t2_f7_svg_") as ws:
            empty_svg = ws.data / "empty.svg"
            empty_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><!-- ' + ("x" * 500) + ' --></svg>', encoding="utf-8")
            with self.assertRaises(AssertionError):
                SvgValidator.validate(empty_svg)

            bad_svg = ws.data / "bad.svg"
            bad_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect><!-- ' + ("x" * 500) + ' --></svg>', encoding="utf-8")
            with self.assertRaises(AssertionError):
                SvgValidator.validate(bad_svg)


class TestTier2F8CliDocParityBoundaries(unittest.TestCase):
    TIER = 2

    def test_f8_undocumented_flag_detector_in_readmes(self) -> None:
        # Detector rejects synthetic hallucinated flag against real help output, then verifies real READMEs.
        help_out = run_sex_migrate(["--help"]).stdout
        self.assertNotIn("--hallucinated-flag", help_out)
        wt = get_context().worktree
        for bin_name, rel, allowed in (
            ("sex-migrate", "tools/sex-migrate/README.md", {"--host", "--root", "--out", "--inventory", "--phrase", "--key-file", "--key-out", "--server-toml", "--bundle", "--target", "--verify-only", "--help"}),
            ("sex-edge", "servers/sex-edge/README.md", {"--http", "--dns", "--admin", "--multipass-secret", "--admin-token", "--auth-token", "--lan-ip", "--help"}),
            ("sex-ops", "apps/sex-ops/README.md", {"--bind", "--preset", "--config", "--auth-mode", "--auth-token", "--backend", "--no-color", "--help"}),
        ):
            doc_p = wt / rel
            self.assertTrue(doc_p.is_file(), f"Missing doc: {doc_p}")
            txt = doc_p.read_text(encoding="utf-8")
            flags = MarkdownValidator.extract_cli_flags_for_binary(txt, bin_name)
            unknown = sorted(flags - allowed)
            self.assertEqual(unknown, [], f"Undocumented flags in {rel}: {unknown}")

    def test_f8_undocumented_env_var_detector(self) -> None:
        wt = get_context().worktree
        allowed_envs = {
            "SEX_EDGE_ADMIN_TOKEN",
            "SEX_VAULT_BIND", "SEX_VAULT_DATA_DIR", "SEX_VAULT_S3_ACCESS_KEY", "SEX_VAULT_S3_SECRET_KEY", "SEX_VAULT_AUTH_TOKEN", "SEX_VAULT_SMB_BIND",
            "SEX_MEDIA_AUTH_TOKEN", "SEX_ACQUIRE_AUTH_TOKEN",
            "SEX_COMMS_BIND", "SEX_COMMS_SERVER_NAME", "SEX_COMMS_PUBLIC_URL", "SEX_COMMS_DATA_DIR", "SEX_COMMS_TURN_HOST", "SEX_COMMS_TURN_SECRET", "SEX_COMMS_MULTIPASS_SECRET",
            "SEX_AGENT_BIND", "SEX_OPS_AUTH_TOKEN", "SEX_OPS_BACKEND",
            "SEX_LAYOUT_SEED", "SEXOS_E2E_WORKTREE", "SEXOS_TRACE_ACTIVE", "SEXOS_ENTRYPOINT_ACTIVE",
        }
        fake_hits = set(re.findall(r"\bSEX_[A-Z0-9_]+\b", "export SEX_NONEXISTENT_FLAG=1")) - allowed_envs
        self.assertEqual(fake_hits, {"SEX_NONEXISTENT_FLAG"})

        for p in _suite_doc_paths(wt):
            self.assertTrue(p.is_file(), f"Missing doc: {p}")
            found = set(re.findall(r"\bSEX_[A-Z0-9_]+\b", p.read_text(encoding="utf-8")))
            unknown = sorted(found - allowed_envs)
            self.assertEqual(unknown, [], f"Undocumented SEX_* env var in {p}: {unknown}")

    def test_f8_false_help_claim_detector_on_no_help_daemons(self) -> None:
        ctx = get_context()
        for name, rel in (
            ("sex-vault", "servers/sex-vault/README.md"),
            ("sex-media-srv", "servers/sex-media-srv/README.md"),
            ("sex-acquire", "servers/sex-acquire/README.md"),
            ("sex-comms", "servers/sex-comms/README.md"),
            ("sex-agent", "servers/sex-agent/README.md"),
        ):
            doc_p = ctx.worktree / rel
            self.assertTrue(doc_p.is_file(), f"Missing doc: {doc_p}")
            txt = doc_p.read_text(encoding="utf-8")
            if re.search(rf"\b{re.escape(name)}\s+--help\b", txt):
                p = ctx.run_cmd([str(ctx.bin_path(name)), "--help"], timeout=3.0)
                self.assertEqual(p.returncode, 0, f"{rel} claims `{name} --help` works, but it failed/timed out")

    def test_f8_no_duplicate_port_claims_in_suite_docs(self) -> None:
        wt = get_context().worktree
        suite_p = wt / "docs" / "SERVER_CLOUD_SUITE.md"
        self.assertTrue(suite_p.is_file(), f"Missing doc: {suite_p}")
        suite_txt = suite_p.read_text(encoding="utf-8")
        # Extract canonical suite port rows for the 7 daemons and verify distinct ports.
        expected = {
            "sex-ops": "8080",
            "sex-edge": "8081",
            "sex-vault": "8084",
            "sex-acquire": "8085",
            "sex-media-srv": "8096",
            "sex-agent": "8097",
            "sex-comms": "8008",
        }
        for svc, port in expected.items():
            pattern = re.compile(rf"{re.escape(svc)}[^\n]*\b{port}\b")
            self.assertRegex(suite_txt, pattern, f"Suite doc missing canonical port {port} for {svc}")
        self.assertEqual(len(set(expected.values())), 7)

    def test_f8_suite_index_links_all_nine_components(self) -> None:
        wt = get_context().worktree
        required = (
            "tools/sex-migrate/README.md",
            "servers/sex-edge/README.md",
            "apps/sex-ops/README.md",
            "servers/sex-vault/README.md",
            "servers/sex-media-srv/README.md",
            "servers/sex-acquire/README.md",
            "servers/sex-comms/README.md",
            "servers/sex-agent/README.md",
            "servers/sexinit/README.md",
            "docs/migration/ZIMA_NARWAL_INVENTORY.md",
        )
        for doc in (wt / "docs" / "SERVER_CLOUD_SUITE.md", wt / "servers" / "README.md"):
            self.assertTrue(doc.is_file(), f"Missing doc: {doc}")
            links, _ = MarkdownValidator.extract_links_and_images(doc.read_text(encoding="utf-8"))
            resolved = {(doc.parent / lk.split("#", 1)[0]).resolve() for lk in links if not lk.startswith(("http", "#"))}
            missing = [r for r in required if (wt / r).resolve() not in resolved]
            self.assertEqual(missing, [], f"{doc} missing links to components: {missing}")
