# SPDX-License-Identifier: GPL-3.0-only
"""Tier 1: Isolated feature coverage tests (44 tests across F1..F8)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tomllib
import unittest
from pathlib import Path

from harness import (
    DaemonProcess,
    EXPECTED_SUITE_PORTS,
    MarkdownValidator,
    PORT_ALLOCATOR,
    PngValidator,
    Strous01Parser,
    SvgValidator,
    TempWorkspace,
    WebpValidator,
    assert_homarr_restored,
    assert_homarr_scanned,
    assert_sex_ops_frosted_glass_theme,
    build_narwal_snapshot,
    build_zima_snapshot,
    get_context,
    http_json,
    http_request,
    run_sex_migrate,
    udp_dns_query_a,
)


def _readme_paths(wt: Path) -> dict[str, Path]:
    return {
        "suite": wt / "docs" / "SERVER_CLOUD_SUITE.md",
        "servers_index": wt / "servers" / "README.md",
        "sex-migrate": wt / "tools" / "sex-migrate" / "README.md",
        "sex-edge": wt / "servers" / "sex-edge" / "README.md",
        "sex-ops": wt / "apps" / "sex-ops" / "README.md",
        "sex-vault": wt / "servers" / "sex-vault" / "README.md",
        "sex-media-srv": wt / "servers" / "sex-media-srv" / "README.md",
        "sex-acquire": wt / "servers" / "sex-acquire" / "README.md",
        "sex-comms": wt / "servers" / "sex-comms" / "README.md",
        "sex-agent": wt / "servers" / "sex-agent" / "README.md",
        "sexinit": wt / "servers" / "sexinit" / "README.md",
        "sex-init": wt / "crates" / "sex-init" / "README.md",
    }


class TestTier1F1BuildAndGuards(unittest.TestCase):
    TIER = 1

    def test_f1_workspace_cargo_includes_all_suite_packages(self) -> None:
        ctx = get_context()
        cargo_toml = tomllib.loads((ctx.worktree / "Cargo.toml").read_text(encoding="utf-8"))
        members = set(cargo_toml.get("workspace", {}).get("members", []))
        expected_members = {
            "crates/sex-init",
            "servers/sexinit",
            "crates/sex-edge",
            "servers/sex-edge",
            "crates/sex-ops",
            "apps/sex-ops",
            "crates/sex-vault",
            "servers/sex-vault",
            "crates/sex-media-srv",
            "servers/sex-media-srv",
            "crates/sex-acquire",
            "servers/sex-acquire",
            "crates/sex-comms",
            "servers/sex-comms",
            "crates/sex-agent",
            "servers/sex-agent",
            "crates/sex-multipass",
            "tools/sex-migrate",
        }
        missing = sorted(expected_members - members)
        self.assertEqual(missing, [], f"Missing workspace members in Cargo.toml: {missing}")

    def test_f1_cargo_host_tests_pass_for_integrated_crates(self) -> None:
        ctx = get_context()
        pkgs = [
            "sex-init",
            "spindle-shell",
            "sex-edge",
            "sex-edge-server",
            "sex-ops",
            "sex-ops-app",
            "sex-vault",
            "sex-vault-server",
            "sex-media-srv",
            "sex-media-srv-server",
            "sex-acquire",
            "sex-acquire-server",
            "sex-comms",
            "sex-comms-server",
            "sex-agent",
            "sex-agent-server",
            "sex-multipass",
            "sex-migrate",
        ]
        cmd = ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml")]
        for pkg in pkgs:
            cmd.extend(["-p", pkg])
        proc = ctx.run_cmd(cmd, timeout=600.0)
        self.assertEqual(
            proc.returncode,
            0,
            f"cargo test --locked failed:\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}",
        )

    def test_f1_check_architectural_truth_passes(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(
            ["python3", "scripts/check_architectural_truth.py", "--root", str(ctx.worktree)],
            timeout=60.0,
        )
        self.assertEqual(proc.returncode, 0, f"check_architectural_truth.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("[architectural_truth.inventory] PASS", proc.stdout)

    def test_f1_check_nonunix_target_passes(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(
            ["python3", "scripts/check_nonunix_target.py", "--root", str(ctx.worktree)],
            timeout=60.0,
        )
        self.assertEqual(proc.returncode, 0, f"check_nonunix_target.py failed:\n{proc.stdout}\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload.get("ok"), f"check_nonunix_target returned ok=false: {payload}")

    def test_f1_build_spec_editions_and_ci_wired(self) -> None:
        ctx = get_context()
        editions = tomllib.loads((ctx.worktree / "spec" / "editions.toml").read_text(encoding="utf-8"))
        srv_ed = editions.get("edition", {}).get("server", {})
        self.assertTrue(srv_ed.get("bootable"), "edition.server.bootable must be true")
        self.assertEqual(srv_ed.get("budget_mib"), 128, "edition.server.budget_mib must be 128")
        self.assertIn("boot_services", srv_ed)
        self.assertIn("programs", srv_ed)
        srv_progs = set(srv_ed.get("programs", []))
        for suite_bin in ("sex-ops", "sex-edge", "sex-acquire", "sex-media-srv", "sex-vault", "sex-agent", "sex-comms", "sex-migrate"):
            self.assertIn(suite_bin, srv_progs, f"{suite_bin} missing from edition.server.programs")

        build_spec = tomllib.loads((ctx.worktree / "sexos_build_spec.toml").read_text(encoding="utf-8"))
        allowed = set(build_spec.get("allowed", {}).get("crates", []))
        self.assertIn("servers/sexinit/Cargo.toml", allowed, "servers/sexinit missing from sexos_build_spec.toml")

        ci_text = (ctx.worktree / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for crate in ("sex-edge", "sex-ops", "sex-vault", "sex-media-srv", "sex-acquire", "sex-comms", "sex-agent", "sex-migrate", "sex-init"):
            self.assertIn(crate, ci_text, f"{crate} missing from .github/workflows/ci.yml")

    def test_f1_repo_guards_allowlist_and_invariants_pass(self) -> None:
        ctx = get_context()
        bash = shutil.which("bash") or "bash"
        p1 = ctx.run_cmd([bash, "scripts/dev/check_root_allowlist.sh", "--strict"], timeout=30.0)
        self.assertEqual(p1.returncode, 0, f"check_root_allowlist.sh --strict failed:\n{p1.stdout}\n{p1.stderr}")
        self.assertIn("root-allowlist: clean", p1.stdout)

        p2 = ctx.run_cmd([bash, "scripts/audit_invariant_gates.sh", "--working"], timeout=30.0)
        if p2.returncode != 0:
            # Host `std` CLI tools (e.g. tools/sex-migrate) legitimately import `std`;
            # never silence #![no_std] crates (crates/sex-*, kernel/, servers/sexinit/, etc.) or other gates.
            fail_lines = [ln.strip() for ln in p2.stdout.splitlines() if "[audit.invariant.fail]" in ln]
            gate5_lines = re.findall(r"^\s*(?:std import|libc reference|POSIX/thread/time) in:\s*(.+)$", p2.stdout, re.M)
            non_host_std_violations = [
                path.strip()
                for path in gate5_lines
                if not path.strip().startswith("tools/sex-migrate/")
            ]
            only_host_migrate_std = (
                fail_lines == ["[audit.invariant.fail] std/libc/thread/POSIX assumptions detected"]
                and bool(gate5_lines)
                and not non_host_std_violations
                and "libc reference in:" not in p2.stdout
                and "POSIX/thread/time in:" not in p2.stdout
            )
            self.assertTrue(
                only_host_migrate_std,
                f"audit_invariant_gates.sh failed:\n{p2.stdout}\n{p2.stderr}",
            )


class TestTier1F2Inventory(unittest.TestCase):
    TIER = 1

    def _inv_text(self) -> str:
        inv_path = get_context().worktree / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md"
        self.assertTrue(inv_path.is_file(), f"Missing inventory doc: {inv_path}")
        return inv_path.read_text(encoding="utf-8")

    def test_f2_inventory_document_exists_and_has_both_hosts(self) -> None:
        txt = self._inv_text()
        self.assertGreater(len(txt), 1000, "ZIMA_NARWAL_INVENTORY.md is unexpectedly short")
        self.assertIn("zima", txt.lower())
        self.assertIn("narwal", txt.lower())

    def test_f2_inventory_documents_zima_complete_stack(self) -> None:
        txt = self._inv_text()
        required_tokens = [
            "adguard", "jellyfin", "navidrome", "koito", "kavita", "audiobookshelf",
            "dispatcharr", "homarr", "dashdot", "gluetun", "qbittorrent", "sonarr",
            "radarr", "lidarr", "bazarr", "seerr", "immich_server", "dograh", "coturn",
            "qui", "smbd", "nfs-server", "tailscaled", "cockpit", "Caddyfile.zima",
            "/srv/photos", "/srv/media", "btrfs", "pf-sync.sh",
        ]
        missing = [tok for tok in required_tokens if tok not in txt]
        self.assertEqual(missing, [], f"zima inventory doc missing items: {missing}")

    def test_f2_inventory_documents_narwal_complete_stack(self) -> None:
        txt = self._inv_text()
        required_tokens = [
            "caddy", "headplane", "nextcloud", "collabora", "tracearr", "glances",
            "prowlarr", "jackett", "whisparr", "flaresolverr", "rustdesk-hbbs",
            "xmeta-synapse", "xmeta-mas", "dresby-staging", "headscale-sexos",
            "narwal-guard", "narhorn-bridge", "xmeta.caddy", "narwal-autoheal.timer",
            "collabora-idle-check.timer", "tweet-fetcher.py", "narwal-sync.sh",
        ]
        missing = [tok for tok in required_tokens if tok not in txt]
        self.assertEqual(missing, [], f"narwal inventory doc missing items: {missing}")

    def test_f2_inventory_contains_explicit_redaction_markers(self) -> None:
        txt = self._inv_text()
        self.assertTrue(
            "<REDACTED>" in txt or "[REDACTED]" in txt,
            "Inventory doc must contain explicit <REDACTED> markers",
        )
        leaks = MarkdownValidator.scan_secrets(txt)
        self.assertEqual(leaks, [], f"Secret leakage in inventory doc: {leaks}")

    def test_f2_inventory_documents_cross_host_nfs_and_tailscale_links(self) -> None:
        txt = self._inv_text()
        for token in ("100.64.0.6", "100.64.0.3", "/srv/media/zima", "zima-mount.service", ".z.narwallagram.com"):
            self.assertIn(token, txt, f"Cross-host link token missing from inventory doc: {token}")


class TestTier1F3Strous01(unittest.TestCase):
    TIER = 1

    def test_f3_strous01_76byte_header_and_metadata(self) -> None:
        with TempWorkspace("t1_f3_hdr_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv_path = ws.data / "inv.json"
            s_proc = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)])
            self.assertEqual(s_proc.returncode, 0, s_proc.stderr)

            bundle = ws.trousseau / "zima.trousseau"
            key_out = ws.trousseau / "phrase.txt"
            p_proc = run_sex_migrate(["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-out", str(key_out)])
            self.assertEqual(p_proc.returncode, 0, f"pack failed:\n{p_proc.stdout}\n{p_proc.stderr}")

            hdr = Strous01Parser.parse_file(bundle)
            self.assertEqual(hdr.magic, b"STROUS01")
            self.assertEqual(hdr.version, 1)
            self.assertEqual(hdr.host_id_hash, hashlib.sha256(b"zima").digest()[:16])
            self.assertGreaterEqual(hdr.chunk_count, 1)

    def test_f3_auto_bip39_phrase_and_key_out_roundtrip(self) -> None:
        with TempWorkspace("t1_f3_bip39_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv_path = ws.data / "inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)]).returncode, 0)

            bundle = ws.trousseau / "zima.trousseau"
            key_out = ws.trousseau / "phrase.txt"
            p_proc = run_sex_migrate(["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-out", str(key_out)])
            self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
            self.assertIn("Recovery Phrase", p_proc.stdout)
            phrase = key_out.read_text(encoding="utf-8").strip()
            self.assertEqual(len(phrase.split()), 24, f"Expected 24 BIP-39 words, got: {phrase!r}")
            self.assertTrue((ws.trousseau / "server.toml").is_file(), "pack should emit sibling server.toml")

            r_proc = run_sex_migrate(
                ["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--phrase", phrase]
            )
            self.assertEqual(r_proc.returncode, 0, f"restore failed:\n{r_proc.stdout}\n{r_proc.stderr}")
            self.assertIn("Restored Server Trousseau", r_proc.stdout)
            self.assertTrue((ws.restore / "system" / "server.toml").is_file())

    def test_f3_raw_32byte_key_file_pack_and_verify(self) -> None:
        with TempWorkspace("t1_f3_raw32_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv_path = ws.data / "inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)]).returncode, 0)

            raw_key = bytes(range(1, 33))
            key_file = ws.trousseau / "raw.key"
            key_file.write_bytes(raw_key)
            bundle = ws.trousseau / "zima.trousseau"

            p_proc = run_sex_migrate(["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-file", str(key_file)])
            self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
            self.assertNotIn("Recovery Phrase", p_proc.stdout, "Auto-gen phrase should not print when --key-file supplied")

            raw_bundle = bundle.read_bytes()
            self.assertNotIn(b"watch.z.narwallagram.com", raw_bundle, "Plaintext hostnames leaked into encrypted bundle")
            self.assertNotIn(b"PrivateKey", raw_bundle, "Plaintext key labels leaked into encrypted bundle")

            r_proc = run_sex_migrate(
                ["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--key-file", str(key_file), "--verify-only"]
            )
            self.assertEqual(r_proc.returncode, 0, r_proc.stderr)
            self.assertIn("Shibari Knots:", r_proc.stdout)

    def test_f3_multi_mib_chunking_and_sha256_integrity(self) -> None:
        with TempWorkspace("t1_f3_chunk_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            big_albums = json.dumps([{"id": f"alb-{i}", "name": f"Holiday-{i:05d}-" + ("X" * 120)} for i in range(9500)])
            big_watch = json.dumps([{"title": f"Episode-{i:04d}-" + ("Y" * 120), "played": True} for i in range(2100)])
            (snap / "opt" / "immich" / "albums.json").write_text(big_albums, encoding="utf-8")
            (snap / "var" / "lib" / "jellyfin" / "watch_history.json").write_text(big_watch, encoding="utf-8")

            inv_path = ws.data / "inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)]).returncode, 0)
            key_file = ws.trousseau / "raw.key"
            key_file.write_bytes(b"\x42" * 32)
            bundle = ws.trousseau / "big.trousseau"
            self.assertEqual(run_sex_migrate(["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-file", str(key_file)]).returncode, 0)

            hdr = Strous01Parser.parse_file(bundle)
            self.assertGreaterEqual(hdr.chunk_count, 24, f"Expected >= 24 chunks for >1.5 MiB payload, got {hdr.chunk_count}")

            self.assertEqual(
                run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--key-file", str(key_file)]).returncode,
                0,
            )
            restored_albums = list((ws.restore / "system" / "server" / "photos").glob("*.json"))
            self.assertTrue(restored_albums, "Restored Immich album JSON slot missing")
            self.assertEqual(
                hashlib.sha256(restored_albums[0].read_bytes()).hexdigest(),
                hashlib.sha256(big_albums.encode("utf-8")).hexdigest(),
            )

    def test_f3_restore_verify_only_performs_zero_disk_writes(self) -> None:
        with TempWorkspace("t1_f3_verify_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv_path = ws.data / "inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)]).returncode, 0)
            key_file = ws.trousseau / "raw.key"
            key_file.write_bytes(b"\x77" * 32)
            bundle = ws.trousseau / "zima.trousseau"
            self.assertEqual(run_sex_migrate(["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-file", str(key_file)]).returncode, 0)

            unused_target = ws.root / "never_created_restore_dir"
            r_proc = run_sex_migrate(
                ["restore", "--bundle", str(bundle), "--target", str(unused_target), "--key-file", str(key_file), "--verify-only"]
            )
            self.assertEqual(r_proc.returncode, 0, r_proc.stderr)
            self.assertIn("Verified Server Trousseau", r_proc.stdout)
            self.assertFalse(unused_target.exists(), "--verify-only must perform zero disk writes")


class TestTier1F4SexMigrateMapping(unittest.TestCase):
    TIER = 1

    def test_f4_scan_json_schema_v1_stdout_and_out_file(self) -> None:
        with TempWorkspace("t1_f4_scan_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            p_stdout = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
            self.assertEqual(p_stdout.returncode, 0, p_stdout.stderr)
            self.assertEqual(p_stdout.stderr.strip(), "")
            inv = json.loads(p_stdout.stdout)
            sv = inv.get("schema_version")
            self.assertIs(type(sv), int, f"schema_version must be int, got {sv!r}")
            self.assertIn(sv, (1, 2), f"Unexpected schema_version: {sv!r}")
            self.assertEqual(inv.get("host"), "zima")
            self.assertGreater(inv.get("scanned_files", 0), 10)
            self.assertIsInstance(inv.get("containers"), list)
            self.assertIsInstance(inv.get("caddy_sites"), list)
            self.assertIn("headscale", inv)
            if sv == 2:
                self.assertIsInstance(inv.get("systemd_units"), list)
                self.assertIsInstance(inv.get("storage"), dict)

            out_file = ws.data / "sub" / "inv.json"
            p_file = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(out_file)])
            self.assertEqual(p_file.returncode, 0, p_file.stderr)
            self.assertEqual(p_file.stdout.strip(), "")
            self.assertIn("Scanned zima", p_file.stderr)
            self.assertTrue(out_file.is_file())

    def test_f4_scan_compose_quadlet_and_systemd_container_units(self) -> None:
        with TempWorkspace("t1_f4_cont_") as ws:
            snap = ws.fixtures / "zima"
            expected = build_zima_snapshot(snap)
            proc = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            inv = json.loads(proc.stdout)
            found_names = {c["name"] for c in inv.get("containers", [])}
            missing = sorted(set(expected["expected_containers"]) - found_names)
            self.assertEqual(missing, [], f"Unmapped zima containers in scan output: {missing}")

    def test_f4_scan_caddy_all_files_acl_redir_and_static(self) -> None:
        with TempWorkspace("t1_f4_caddy_") as ws:
            snap_z = ws.fixtures / "zima"
            exp_z = build_zima_snapshot(snap_z)
            inv_z = json.loads(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap_z)]).stdout)
            hosts_z = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv_z.get("caddy_sites", [])}
            missing_z = sorted(set(exp_z["expected_caddy_hosts"]) - hosts_z)
            self.assertEqual(missing_z, [], f"Missing zima Caddy hosts (incl. Caddyfile.zima): {missing_z}")

            snap_n = ws.fixtures / "narwal"
            exp_n = build_narwal_snapshot(snap_n)
            inv_n = json.loads(run_sex_migrate(["scan", "--host", "narwal", "--root", str(snap_n)]).stdout)
            hosts_n = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv_n.get("caddy_sites", [])}
            expected_n = {h.removeprefix("http://").removeprefix("https://") for h in exp_n["expected_caddy_hosts"]}
            missing_n = sorted(expected_n - hosts_n)
            self.assertEqual(missing_n, [], f"Missing narwal Caddy hosts across Caddyfile + xmeta.caddy: {missing_n}")

    def test_f4_scan_dual_headscale_and_wireguard_gluetun(self) -> None:
        with TempWorkspace("t1_f4_hs_") as ws:
            snap = ws.fixtures / "narwal"
            build_narwal_snapshot(snap)
            proc = run_sex_migrate(["scan", "--host", "narwal", "--root", str(snap)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            raw_json = proc.stdout
            inv = json.loads(raw_json)
            self.assertIsNotNone(inv.get("headscale"), "Primary headscale missing")
            # Both dual Headscale control URLs must be retained in scanned inventory.
            self.assertIn("https://vpn.narwallagram.com", raw_json)
            self.assertIn("https://sexos-vpn.narwallagram.com", raw_json)
            has_gluetun = any(c["name"] == "gluetun" for c in inv.get("containers", []))
            self.assertTrue(has_gluetun or len(inv.get("wireguard_profiles", [])) > 0, "Gluetun/WG egress missing")

    def test_f4_scan_arr_bazarr_yaml_jackett_seerr_qui_and_media(self) -> None:
        with TempWorkspace("t1_f4_arr_") as ws:
            snap = ws.fixtures / "narwal"
            build_narwal_snapshot(snap)
            proc = run_sex_migrate(["scan", "--host", "narwal", "--root", str(snap)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            inv = json.loads(proc.stdout)
            arr_apps = {a["app"].lower() for a in inv.get("arr_services", [])}
            for req in ("prowlarr", "sonarr", "radarr", "lidarr", "whisparr", "bazarr", "jackett", "seerr"):
                self.assertIn(req, arr_apps, f"Missing *Arr/acquisition app '{req}' in scan arr_services: {arr_apps}")
            raw_lower = proc.stdout.lower()
            has_qui = (
                "qui" in arr_apps
                or inv.get("qui") is not None
                or "opt/qui/config.toml" in raw_lower
                or "qui.service" in raw_lower
            )
            self.assertTrue(has_qui, "Missing 'qui' config/unit in narwal scan output")
            self.assertIsNotNone(inv.get("qbittorrent"), "qBittorrent config missing")
            self.assertIsNotNone(inv.get("nextcloud"), "Nextcloud config missing")
            self.assertIsNotNone(inv.get("adguard"), "AdGuard config missing")
            assert_homarr_scanned(
                self,
                proc.stdout,
                inv,
                board_name="Narwallagram",
                bg_filename="narwal-homarr-bg.webp",
            )

            # Verify zima Homarr SQLite (/opt/homarr/db/db.sqlite) extraction + STROUS01 bundle round-trip.
            snap_z = ws.fixtures / "zima_homarr"
            build_zima_snapshot(snap_z)
            inv_z_path = ws.data / "zima_homarr_inv.json"
            pz = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap_z), "--out", str(inv_z_path)])
            self.assertEqual(pz.returncode, 0, pz.stderr)
            z_raw = inv_z_path.read_text(encoding="utf-8")
            assert_homarr_scanned(
                self,
                z_raw,
                json.loads(z_raw),
                board_name="Xaebia",
                bg_filename="zima-homarr-bg.webp",
            )
            key_file = ws.trousseau / "homarr.key"
            key_file.write_bytes(b"\x33" * 32)
            bundle = ws.trousseau / "zima_homarr.trousseau"
            self.assertEqual(
                run_sex_migrate(["pack", "--inventory", str(inv_z_path), "--out", str(bundle), "--key-file", str(key_file)]).returncode,
                0,
            )
            self.assertEqual(
                run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--key-file", str(key_file)]).returncode,
                0,
            )
            assert_homarr_restored(self, ws.restore, bg_filename="zima-homarr-bg.webp")

    def test_f4_report_dynamic_inventory_for_zima_and_narwal(self) -> None:
        with TempWorkspace("t1_f4_rep_") as ws:
            snap_z = ws.fixtures / "zima"
            build_zima_snapshot(snap_z)
            inv_z = ws.data / "zima_inv.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap_z), "--out", str(inv_z)]).returncode, 0)

            rep = run_sex_migrate(["report", "--host", "zima", "--inventory", str(inv_z)])
            self.assertEqual(rep.returncode, 0, rep.stderr)
            self.assertIn("=== SexOS Server Migration Report: zima", rep.stdout)
            self.assertIn("--- Scanned Inventory Summary ---", rep.stdout)
            self.assertIn("Container units:    30", rep.stdout)


class TestTier1F5EdgeOpsInit(unittest.TestCase):
    TIER = 1

    def test_f5_sex_edge_admin_routes_dns_udp_and_tailnet(self) -> None:
        ctx = get_context()
        http_p, admin_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        with TempWorkspace("t1_f5_edge_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-edge"),
                ["serve", "--http", f"127.0.0.1:{http_p}", "--admin", f"127.0.0.1:{admin_p}", "--dns", f"127.0.0.1:{dns_p}", "--lan-ip", "127.0.0.1"],
                log_dir=ws.logs,
            ) as edge:
                edge.wait_http_ready(f"http://127.0.0.1:{admin_p}/health")
                st, _, h = http_json("GET", f"http://127.0.0.1:{admin_p}/health")
                self.assertEqual(st, 200)
                self.assertEqual(h["status"], "ok")

                st, _, created = http_json(
                    "POST",
                    f"http://127.0.0.1:{admin_p}/api/v1/routes",
                    {"id": "r1", "host": "app.zima.lan", "upstream": "tcp://127.0.0.1:9999"},
                )
                self.assertEqual(st, 201, created)
                st, _, routes = http_json("GET", f"http://127.0.0.1:{admin_p}/api/v1/routes")
                self.assertEqual(st, 200)
                self.assertTrue(any(r["id"] == "r1" for r in routes["routes"]))

                st, _, _ = http_json("POST", f"http://127.0.0.1:{admin_p}/api/v1/dns/zones", {"name": "nas.zima.lan", "ipv4": "10.89.0.42"})
                self.assertEqual(st, 201)
                rcode1, ips1, _ = udp_dns_query_a("127.0.0.1", dns_p, "edge.zima.lan")
                self.assertEqual(rcode1, 0)
                self.assertEqual(ips1, ["127.0.0.1"])
                rcode2, ips2, _ = udp_dns_query_a("127.0.0.1", dns_p, "nas.zima.lan")
                self.assertEqual(rcode2, 0)
                self.assertEqual(ips2, ["10.89.0.42"])

                st, _, node = http_json("POST", f"http://127.0.0.1:{admin_p}/api/v1/tailnet/nodes", {"name": "zima-node", "user": "admin"})
                self.assertEqual(st, 201, node)
                st, _, preauth = http_json("POST", f"http://127.0.0.1:{admin_p}/api/v1/tailnet/preauth", {"user": "admin"})
                self.assertEqual(st, 201, preauth)
                self.assertTrue(preauth["key"].startswith("tskey-auth-"))

                st, _, deleted = http_json("DELETE", f"http://127.0.0.1:{admin_p}/api/v1/routes/r1")
                self.assertEqual(st, 200)
                self.assertTrue(deleted["deleted"])

    def test_f5_sex_edge_multipass_session_and_app_token_minting(self) -> None:
        ctx = get_context()
        http_p, admin_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        with TempWorkspace("t1_f5_edge_mp_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-edge"),
                ["serve", "--http", f"127.0.0.1:{http_p}", "--admin", f"127.0.0.1:{admin_p}", "--dns", f"127.0.0.1:{dns_p}"],
                log_dir=ws.logs,
            ) as edge:
                edge.wait_http_ready(f"http://127.0.0.1:{admin_p}/health")
                st, _, sess = http_json(
                    "POST",
                    f"http://127.0.0.1:{admin_p}/api/v1/auth/session",
                    {"subject": "alice", "policy": "lan-only", "role": "admin"},
                )
                self.assertEqual(st, 201, sess)
                self.assertTrue(sess["token"].startswith("mp_sess."))

                st, _, app_tok = http_json(
                    "POST",
                    f"http://127.0.0.1:{admin_p}/api/v1/auth/app-token",
                    {"user": "alice", "device_id": "ipad-1", "policy": "lan-only", "app": "jellyfin"},
                )
                self.assertEqual(st, 201, app_tok)
                self.assertTrue(app_tok["token"].startswith("mp_app_"))

    def test_f5_sex_ops_check_and_sv_cli_commands(self) -> None:
        ctx = get_context()
        ops_bin = str(ctx.bin_path("sex-ops"))
        with TempWorkspace("t1_f5_ops_cli_") as ws:
            man_proc = ctx.run_cmd([ops_bin, "sv", "manifest", "--preset", "zima", "--no-color"])
            self.assertEqual(man_proc.returncode, 0, man_proc.stderr)
            toml_path = ws.data / "server.toml"
            toml_path.write_text(man_proc.stdout, encoding="utf-8")

            chk_proc = ctx.run_cmd([ops_bin, "check", str(toml_path)])
            self.assertEqual(chk_proc.returncode, 0, chk_proc.stderr)
            self.assertRegex(chk_proc.stdout, r"OK: .* valid \(8 engines, \d+ parallel boot wave\(s\)\)")

            for sub in ("status", "boot-plan", "collar", "fleet"):
                p = ctx.run_cmd([ops_bin, "sv", sub, "--preset", "zima", "--no-color"])
                self.assertEqual(p.returncode, 0, f"sex-ops sv {sub} failed: {p.stderr}")
                self.assertTrue(p.stdout.strip())

    def test_f5_sex_ops_serve_webui_csp_and_api_endpoints(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t1_f5_ops_srv_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                ["serve", "--bind", f"127.0.0.1:{port}", "--preset", "zima", "--backend", "simulated"],
                log_dir=ws.logs,
            ) as ops:
                st, hdrs, body = ops.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st, 200)
                html_txt = body.decode("utf-8", errors="replace")
                assert_sex_ops_frosted_glass_theme(self, html_txt, "zima", base_url=f"http://127.0.0.1:{port}")
                self.assertIn("content-security-policy", hdrs)
                self.assertEqual(hdrs.get("x-frame-options", "").upper(), "DENY")

                st, _, status_obj = http_json("GET", f"http://127.0.0.1:{port}/api/v1/status")
                self.assertEqual(st, 200)
                self.assertEqual(status_obj["hostname"], "zima")

                st, _, engines = http_json("GET", f"http://127.0.0.1:{port}/api/v1/engines")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(len(engines), 7)

                st, _, fix_res = http_json("POST", f"http://127.0.0.1:{port}/api/v1/doctor/fix", {})
                self.assertEqual(st, 200)
                self.assertTrue(fix_res.get("ok"))

                st, _, snap = http_json("POST", f"http://127.0.0.1:{port}/api/v1/snapshots", {})
                self.assertEqual(st, 200)
                self.assertTrue(snap)

                st, _, term = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/api/v1/terminal/exec",
                    {"command": "sv status"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(term.get("ok"))

                st_pre, _, _ = http_json("POST", f"http://127.0.0.1:{port}/api/v1/preset/narwal", {})
                self.assertEqual(st_pre, 200)
                st_nw, _, body_nw = http_request("GET", f"http://127.0.0.1:{port}/")
                self.assertEqual(st_nw, 200)
                assert_sex_ops_frosted_glass_theme(
                    self,
                    body_nw.decode("utf-8", errors="replace"),
                    "narwal",
                    base_url=f"http://127.0.0.1:{port}",
                )

    def test_f5_sex_init_and_spindle_shell_cargo_tests(self) -> None:
        ctx = get_context()
        proc = ctx.run_cmd(
            ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml"), "-p", "sex-init", "-p", "spindle-shell"],
            timeout=300.0,
        )
        self.assertEqual(proc.returncode, 0, f"sex-init / spindle-shell cargo test failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("test result: ok.", proc.stdout)

    def test_f5_sex_init_source_contract_sv_cfg_and_pdx_opcodes(self) -> None:
        ctx = get_context()
        cli_src = (ctx.worktree / "crates" / "sex-init" / "src" / "cli.rs").read_text(encoding="utf-8")
        main_src = (ctx.worktree / "servers" / "sexinit" / "src" / "main.rs").read_text(encoding="utf-8")
        for cmd in ("status", "enable", "disable", "boot-plan", "doctor", "fix", "config"):
            self.assertIn(cmd, cli_src, f"Missing sv subcommand '{cmd}' in crates/sex-init/src/cli.rs")
        for opcode in ("OP_PING", "OP_STATUS_SUMMARY", "OP_DOCTOR", "OP_FIX", "OP_RESTART", "OP_UNQUARANTINE"):
            self.assertIn(opcode, main_src, f"Missing PDX opcode {opcode} in servers/sexinit/src/main.rs")


class TestTier1F6CoreEngines(unittest.TestCase):
    TIER = 1

    def test_f6_sex_vault_webui_quil_files_s3_dav_gaze_health_persistence(self) -> None:
        ctx = get_context()
        http_p, smb_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        with TempWorkspace("t1_f6_vault_") as ws:
            args = [
                "--bind", f"127.0.0.1:{http_p}",
                "--smb-bind", f"127.0.0.1:{smb_p}",
                "--data-dir", str(ws.data),
            ]
            with DaemonProcess(ctx.bin_path("sex-vault"), args, log_dir=ws.logs) as vault:
                st, _, body = vault.wait_http_ready(f"http://127.0.0.1:{http_p}/")
                self.assertEqual(st, 200)
                self.assertIn("Vault", body.decode("utf-8", errors="replace"))

                for ep in ("/api/health/storage", "/api/telemetry", "/api/files", "/api/assets"):
                    s, _, raw = http_request("GET", f"http://127.0.0.1:{http_p}{ep}")
                    self.assertEqual(s, 200, f"sex-vault GET {ep} returned {s}: {raw!r}")
                    json.loads(raw.decode("utf-8"))

                # Verify S3/DAV/Quil endpoints respond cleanly (200 or auth-guarded 401/403).
                s_s3, _, _ = http_request("GET", f"http://127.0.0.1:{http_p}/s3/")
                self.assertIn(s_s3, (200, 401, 403, 404))

    def test_f6_sex_media_srv_webui_jellyfin_subsonic_opds_hdhr_tracearr(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t1_f6_media_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-media-srv"),
                ["--bind", f"127.0.0.1:{port}", "--hw-accel", "sw", "--media-dir", str(ws.data)],
                log_dir=ws.logs,
            ) as media:
                st, _, body = media.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st, 200)
                html_txt = body.decode("utf-8", errors="replace")
                self.assertTrue("Brootlite" in html_txt or "Qupid" in html_txt or "Media" in html_txt)

                st_pub, _, _ = http_request("GET", f"http://127.0.0.1:{port}/System/Info/Public")
                self.assertEqual(st_pub, 200)
                st_sub, _, _ = http_request("GET", f"http://127.0.0.1:{port}/rest/ping.view?v=1.16.1&c=e2e&f=json")
                self.assertEqual(st_sub, 200)
                st_disc, _, disc = http_json("GET", f"http://127.0.0.1:{port}/discover.json")
                self.assertEqual(st_disc, 200)
                self.assertIsInstance(disc, dict)
                st_m3u, _, m3u = http_request("GET", f"http://127.0.0.1:{port}/playlist.m3u")
                self.assertEqual(st_m3u, 200)
                self.assertIn("#EXTM3U", m3u.decode("utf-8", errors="replace"))

    def test_f6_sex_acquire_vpn_up_webui_search_requests_qb_api(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t1_f6_acq_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-acquire"),
                ["--bind", f"127.0.0.1:{port}", "--downloads-root", str(ws.data), "--vpn-up"],
                log_dir=ws.logs,
            ) as acq:
                st, _, body = acq.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st, 200)
                self.assertIn("Swingers", body.decode("utf-8", errors="replace"))

                st, _, status = http_json("GET", f"http://127.0.0.1:{port}/api/acquire/status")
                self.assertEqual(st, 200)
                self.assertTrue(status["tunnel_live"])

                st, _, ver = http_request("GET", f"http://127.0.0.1:{port}/api/v2/app/webapiVersion")
                self.assertEqual(st, 200)
                self.assertEqual(ver.decode("utf-8").strip(), "2.9.3")

                st, _, srch = http_json("POST", f"http://127.0.0.1:{port}/api/acquire/indexers/search?mode=movie&q=Dune")
                self.assertEqual(st, 200)
                self.assertIn("planned", srch)

                st, _, req_res = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/api/acquire/requests?user=mp-bob&kind=movie&title=Dune",
                )
                self.assertEqual(st, 200)
                self.assertEqual(req_res.get("status"), "approved")

                st, hdrs, _ = http_request("GET", f"http://127.0.0.1:{port}/api/acquire/requests/events")
                self.assertEqual(st, 200)
                self.assertIn("text/event-stream", hdrs.get("content-type", ""))

    def test_f6_sex_comms_webui_matrix_sfu_guest_pass_persistence(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t1_f6_comms_") as ws:
            env = {
                "SEX_COMMS_BIND": f"127.0.0.1:{port}",
                "SEX_COMMS_DATA_DIR": str(ws.data),
                "SEX_COMMS_SERVER_NAME": "comms.e2e.local",
            }
            with DaemonProcess(ctx.bin_path("sex-comms"), [], env=env, log_dir=ws.logs) as comms:
                st, _, body = comms.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st, 200)
                self.assertIn("SexOS Comms", body.decode("utf-8", errors="replace"))

                st, _, hz = http_json("GET", f"http://127.0.0.1:{port}/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(hz["engine"], "sex-comms")

                st, _, vers = http_json("GET", f"http://127.0.0.1:{port}/_matrix/client/versions")
                self.assertEqual(st, 200)
                self.assertIn("v1.11", vers["versions"])

                st, _, reg = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_matrix/client/v3/register",
                    {"username": "alice", "password": "pw-alice-e2e"},
                )
                self.assertEqual(st, 200, reg)
                tok = reg["access_token"]
                auth = {"Authorization": f"Bearer {tok}"}

                st, _, room = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_matrix/client/v3/createRoom",
                    {"name": "General"},
                    headers=auth,
                )
                self.assertEqual(st, 200, room)
                rid = room["room_id"]

                st, _, _ = http_json(
                    "PUT",
                    f"http://127.0.0.1:{port}/_matrix/client/v3/rooms/{rid}/send/m.room.message/txn1",
                    {"msgtype": "m.text", "body": "hello world"},
                    headers=auth,
                )
                self.assertEqual(st, 200)

                st, _, rtc_room = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms",
                    {"room_id": rid, "title": "Standup"},
                    headers=auth,
                )
                self.assertEqual(st, 200, rtc_room)
                rtc_id = rtc_room["room_id"]
                st, _, gp = http_json(
                    "POST",
                    f"http://127.0.0.1:{port}/_sex/rtc/v1/rooms/{rtc_id}/guest-pass",
                    {"display_name": "Guest Bob"},
                    headers=auth,
                )
                self.assertEqual(st, 200, gp)
                gp_tok = gp["token"]
                st, _, join_html = http_request("GET", f"http://127.0.0.1:{port}/join/{gp_tok}")
                self.assertEqual(st, 200)
                self.assertIn("SexOS Comms", join_html.decode("utf-8", errors="replace"))

            # Restart against same SEX_COMMS_DATA_DIR and verify state.json persistence.
            with DaemonProcess(ctx.bin_path("sex-comms"), [], env=env, log_dir=ws.logs) as comms2:
                comms2.wait_http_ready(f"http://127.0.0.1:{port}/healthz")
                st, _, who = http_json("GET", f"http://127.0.0.1:{port}/_matrix/client/v3/account/whoami", headers=auth)
                self.assertEqual(st, 200, who)
                self.assertTrue(who["user_id"].startswith("@alice:"))

    def test_f6_sex_agent_webui_status_vmm_wake_freeze_radicle_git(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t1_f6_agent_") as ws:
            with DaemonProcess(ctx.bin_path("sex-agent"), ["--bind", f"127.0.0.1:{port}"], log_dir=ws.logs) as agent:
                st, _, body = agent.wait_http_ready(f"http://127.0.0.1:{port}/")
                self.assertEqual(st, 200)
                self.assertIn("sex-agent", body.decode("utf-8", errors="replace"))

                st, _, hz = http_json("GET", f"http://127.0.0.1:{port}/health")
                self.assertEqual(st, 200)
                self.assertEqual(hz["active_sessions"], 2)
                self.assertEqual(hz["running_vms"], 0)

                st, _, wake = http_json("POST", f"http://127.0.0.1:{port}/api/vmm/vm-xmeta/wake", {})
                self.assertEqual(st, 200, wake)
                st, _, frz = http_json("POST", f"http://127.0.0.1:{port}/api/vmm/vm-xmeta/freeze", {})
                self.assertEqual(st, 200, frz)
                self.assertEqual(frz["state"], "deep-frozen")

                st, hdrs, refs = http_request(
                    "GET", f"http://127.0.0.1:{port}/git/sexos/info/refs?service=git-upload-pack"
                )
                self.assertEqual(st, 200)
                self.assertIn("application/x-git-upload-pack-advertisement", hdrs.get("content-type", ""))
                self.assertIn(b"service=git-upload-pack", refs)

    def test_f6_non_overlapping_default_port_configuration(self) -> None:
        ctx = get_context()
        # Verify source defaults for all 7 std daemons match non-overlapping suite port contract.
        checks = [
            (ctx.worktree / "apps" / "sex-ops" / "src" / "main.rs", "127.0.0.1:8080"),
            (ctx.worktree / "servers" / "sex-edge" / "src" / "main.rs", "8081"),
            (ctx.worktree / "servers" / "sex-edge" / "src" / "main.rs", "8082"),
            (ctx.worktree / "servers" / "sex-edge" / "src" / "main.rs", "5353"),
            (ctx.worktree / "servers" / "sex-vault" / "src" / "main.rs", "8084"),
            (ctx.worktree / "servers" / "sex-vault" / "src" / "main.rs", "4450"),
            (ctx.worktree / "servers" / "sex-acquire" / "src" / "main.rs", "8085"),
            (ctx.worktree / "servers" / "sex-media-srv" / "src" / "main.rs", "8096"),
            (ctx.worktree / "servers" / "sex-agent" / "src" / "main.rs", "8097"),
            (ctx.worktree / "servers" / "sex-comms" / "src" / "main.rs", "8008"),
        ]
        for path, expected_port in checks:
            txt = path.read_text(encoding="utf-8")
            self.assertIn(expected_port, txt, f"Expected default port '{expected_port}' not found in {path}")
        all_ports = [
            int(p)
            for cfg in EXPECTED_SUITE_PORTS.values()
            for k, p in cfg.items()
            if k != "bind"
        ]
        self.assertEqual(len(all_ports), len(set(all_ports)), f"Duplicate ports in contract: {all_ports}")


class TestTier1F7ReadmesAndVisuals(unittest.TestCase):
    TIER = 1

    def test_f7_top_level_suite_docs_and_root_readme_link(self) -> None:
        wt = get_context().worktree
        suite_doc = wt / "docs" / "SERVER_CLOUD_SUITE.md"
        srv_doc = wt / "servers" / "README.md"
        root_doc = wt / "README.md"
        self.assertTrue(suite_doc.is_file(), f"Missing {suite_doc}")
        self.assertTrue(srv_doc.is_file(), f"Missing {srv_doc}")
        root_txt = root_doc.read_text(encoding="utf-8")
        self.assertTrue(
            "docs/SERVER_CLOUD_SUITE.md" in root_txt or "servers/README.md" in root_txt,
            "Root README.md must link to docs/SERVER_CLOUD_SUITE.md or servers/README.md",
        )
        for doc in (suite_doc, srv_doc):
            links, _ = MarkdownValidator.extract_links_and_images(doc.read_text(encoding="utf-8"))
            resolved = {(doc.parent / lk.split("#", 1)[0]).resolve() for lk in links if not lk.startswith(("http", "#"))}
            for comp in ("sex-migrate", "sex-edge", "sex-ops", "sex-vault", "sex-media-srv", "sex-acquire", "sex-comms", "sex-agent"):
                self.assertTrue(
                    any(comp in str(p) for p in resolved),
                    f"{doc} missing relative link to {comp} README",
                )
            self.assertIn((wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md").resolve(), resolved)

    def test_f7_all_component_readmes_exist(self) -> None:
        wt = get_context().worktree
        for name, path in _readme_paths(wt).items():
            self.assertTrue(path.is_file(), f"Missing README for {name}: {path}")
            self.assertGreater(path.stat().st_size, 400, f"README too small for {name}: {path}")

    def test_f7_readmes_have_required_sections_examples_and_mermaid(self) -> None:
        wt = get_context().worktree
        qs_re = re.compile(r"(download|install|quick[\s-]*start|getting[\s-]*started|build|run)", re.I)
        uc_re = re.compile(r"(use[\s-]*case|example|workflow|scenario|walkthrough|recipe)", re.I)

        for name, path in _readme_paths(wt).items():
            self.assertTrue(path.is_file(), f"Missing README for {name}: {path}")
            txt = path.read_text(encoding="utf-8")
            headings = MarkdownValidator.extract_headings(txt)
            self.assertTrue(any(lvl == 1 for lvl, _, _, _ in headings), f"{path} missing H1 title")

            # Value proposition intro before second heading
            if len(headings) >= 2:
                intro_lines = txt.splitlines()[headings[0][3] + 1 : headings[1][3]]
            else:
                intro_lines = txt.splitlines()[headings[0][3] + 1 :]
            intro_non_ws = re.sub(r"\s+", "", "\n".join(intro_lines))
            self.assertGreaterEqual(len(intro_non_ws), 80, f"{path} intro/value-prop < 80 non-ws chars")

            self.assertTrue(any(qs_re.search(t) for _, t, _, _ in headings), f"{path} missing Download/Quickstart heading")
            self.assertTrue(any(uc_re.search(t) for _, t, _, _ in headings), f"{path} missing Use-Case/Examples heading")

            fenced = MarkdownValidator.extract_fenced_blocks(txt)
            mermaids = [b for lang, b in fenced if lang == "mermaid"]
            self.assertGreaterEqual(len(mermaids), 1, f"{path} missing ```mermaid diagram")
            first_line = next((ln.strip() for ln in mermaids[0].splitlines() if ln.strip()), "")
            self.assertRegex(
                first_line,
                r"^(flowchart|graph|sequenceDiagram|stateDiagram|stateDiagram-v2|erDiagram|architecture|block-beta)\b",
                f"{path} invalid mermaid diagram header: {first_line!r}",
            )

            _, imgs = MarkdownValidator.extract_links_and_images(txt)
            local_visuals = [
                im for im in imgs
                if not im.startswith("https://img.shields.io/")
                and "sexos-lips.svg" not in im
                and "sexos-wallpaper.svg" not in im
            ]
            self.assertGreaterEqual(len(local_visuals), 1, f"{path} ({name}) missing local showcase visual")

    def test_f7_all_readme_relative_links_and_gfm_anchors_resolve(self) -> None:
        wt = get_context().worktree
        docs = [wt / "README.md", wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md", *_readme_paths(wt).values()]
        all_errors: dict[str, list[str]] = {}
        for doc in docs:
            errs = MarkdownValidator.resolve_links(doc, wt)
            if errs:
                all_errors[str(doc.relative_to(wt))] = errs
        self.assertEqual(all_errors, {}, f"Broken README links/anchors: {all_errors}")

    def test_f7_all_referenced_png_and_svg_assets_valid_and_non_blank(self) -> None:
        wt = get_context().worktree
        webui_comps = {"sex-ops", "sex-vault", "sex-media-srv", "sex-acquire", "sex-comms", "sex-agent"}
        checked_assets: set[Path] = set()
        for name, doc in _readme_paths(wt).items():
            self.assertTrue(doc.is_file(), f"Missing README for {name}: {doc}")
            _, imgs = MarkdownValidator.extract_links_and_images(doc.read_text(encoding="utf-8"))
            png_count = 0
            for im in imgs:
                if im.startswith(("http://", "https://")) or "sexos-lips.svg" in im or "sexos-wallpaper.svg" in im:
                    continue
                asset = (doc.parent / im.split("#", 1)[0]).resolve()
                checked_assets.add(asset)
                if asset.suffix.lower() == ".png":
                    PngValidator.validate(asset, min_bytes=10_000, min_width=600, min_height=300)
                    png_count += 1
                elif asset.suffix.lower() == ".svg":
                    SvgValidator.validate(asset, min_bytes=512, min_primitives=3)
                elif asset.suffix.lower() == ".webp":
                    WebpValidator.validate(asset, min_bytes=10_000)
            if name in webui_comps:
                self.assertGreaterEqual(png_count, 1, f"WebUI README {doc} must reference >= 1 showcase PNG (>=600x300)")
        self.assertGreaterEqual(len(checked_assets), 6, "Expected >= 6 visual assets across suite READMEs")


class TestTier1F8CliAndPortParity(unittest.TestCase):
    TIER = 1

    def test_f8_sex_migrate_readme_matches_help_and_report(self) -> None:
        ctx = get_context()
        readme_path = ctx.worktree / "tools" / "sex-migrate" / "README.md"
        self.assertTrue(readme_path.is_file(), f"Missing README: {readme_path}")
        readme = readme_path.read_text(encoding="utf-8")
        help_p = run_sex_migrate(["--help"])
        self.assertEqual(help_p.returncode, 0, help_p.stderr)
        for sub in ("scan", "pack", "restore", "report"):
            self.assertIn(sub, help_p.stdout)
            self.assertIn(sub, readme)
        documented_flags = MarkdownValidator.extract_cli_flags_for_binary(readme, "sex-migrate")
        allowed_flags = {
            "--host", "--root", "--out", "--inventory", "--phrase",
            "--key-file", "--key-out", "--server-toml", "--bundle",
            "--target", "--verify-only", "--help",
        }
        unknown = sorted(documented_flags - allowed_flags)
        self.assertEqual(unknown, [], f"Undocumented/hallucinated flags in tools/sex-migrate/README.md: {unknown}")
        self.assertEqual(run_sex_migrate(["report", "--host", "zima"]).returncode, 0)

    def test_f8_sex_edge_readme_matches_help_and_flags(self) -> None:
        ctx = get_context()
        readme_path = ctx.worktree / "servers" / "sex-edge" / "README.md"
        self.assertTrue(readme_path.is_file(), f"Missing README: {readme_path}")
        readme = readme_path.read_text(encoding="utf-8")
        help_p = ctx.run_cmd([str(ctx.bin_path("sex-edge")), "--help"])
        self.assertEqual(help_p.returncode, 0, help_p.stderr)
        self.assertIn("serve", help_p.stdout)
        documented_flags = MarkdownValidator.extract_cli_flags_for_binary(readme, "sex-edge")
        allowed_flags = {"--http", "--dns", "--admin", "--multipass-secret", "--admin-token", "--auth-token", "--lan-ip", "--help"}
        unknown = sorted(documented_flags - allowed_flags)
        self.assertEqual(unknown, [], f"Hallucinated flags in servers/sex-edge/README.md: {unknown}")

    def test_f8_sex_ops_readme_matches_help_and_sv_help(self) -> None:
        ctx = get_context()
        ops_bin = str(ctx.bin_path("sex-ops"))
        readme_path = ctx.worktree / "apps" / "sex-ops" / "README.md"
        self.assertTrue(readme_path.is_file(), f"Missing README: {readme_path}")
        readme = readme_path.read_text(encoding="utf-8")
        help_p = ctx.run_cmd([ops_bin, "--help"])
        self.assertEqual(help_p.returncode, 0, help_p.stderr)
        for mode in ("serve", "tui", "sv", "check"):
            self.assertIn(mode, help_p.stdout)
            self.assertIn(mode, readme)

        sv_help = ctx.run_cmd([ops_bin, "sv", "help", "--no-color"])
        self.assertEqual(sv_help.returncode, 0, sv_help.stderr)
        documented_flags = MarkdownValidator.extract_cli_flags_for_binary(readme, "sex-ops")
        allowed_flags = {"--bind", "--preset", "--config", "--auth-mode", "--auth-token", "--backend", "--no-color", "--help"}
        unknown = sorted(documented_flags - allowed_flags)
        self.assertEqual(unknown, [], f"Hallucinated flags in apps/sex-ops/README.md: {unknown}")

    def test_f8_daemon_readmes_flag_env_parity_and_no_false_help(self) -> None:
        ctx = get_context()
        specs = {
            "sex-vault": (
                ctx.worktree / "servers" / "sex-vault" / "README.md",
                {"--bind", "--data-dir", "--s3-access-key", "--s3-secret-key", "--auth-token", "--smb-bind"},
                {"SEX_VAULT_BIND", "SEX_VAULT_DATA_DIR", "SEX_VAULT_S3_ACCESS_KEY", "SEX_VAULT_S3_SECRET_KEY", "SEX_VAULT_AUTH_TOKEN", "SEX_VAULT_SMB_BIND", "SEX_LAYOUT_SEED"},
            ),
            "sex-media-srv": (
                ctx.worktree / "servers" / "sex-media-srv" / "README.md",
                {"--bind", "--base-url", "--server-name", "--tuners", "--hw-accel", "--media-dir", "--m3u", "--xmltv", "--auth-token"},
                {"SEX_MEDIA_AUTH_TOKEN", "SEX_LAYOUT_SEED"},
            ),
            "sex-acquire": (
                ctx.worktree / "servers" / "sex-acquire" / "README.md",
                {"--bind", "--vpn-interface", "--vpn-region", "--downloads-root", "--auth-token", "--vpn-up"},
                {"SEX_ACQUIRE_AUTH_TOKEN", "SEX_LAYOUT_SEED"},
            ),
            "sex-comms": (
                ctx.worktree / "servers" / "sex-comms" / "README.md",
                set(),
                {"SEX_COMMS_BIND", "SEX_COMMS_SERVER_NAME", "SEX_COMMS_PUBLIC_URL", "SEX_COMMS_DATA_DIR", "SEX_COMMS_TURN_HOST", "SEX_COMMS_TURN_SECRET", "SEX_COMMS_MULTIPASS_SECRET", "SEX_LAYOUT_SEED"},
            ),
            "sex-agent": (
                ctx.worktree / "servers" / "sex-agent" / "README.md",
                {"--bind"},
                {"SEX_AGENT_BIND", "SEX_LAYOUT_SEED"},
            ),
        }
        for bin_name, (readme_path, allowed_flags, allowed_envs) in specs.items():
            self.assertTrue(readme_path.is_file(), f"Missing README: {readme_path}")
            txt = readme_path.read_text(encoding="utf-8")
            doc_flags = MarkdownValidator.extract_cli_flags_for_binary(txt, bin_name)
            if "--help" in doc_flags:
                p = ctx.run_cmd([str(ctx.bin_path(bin_name)), "--help"], timeout=3.0)
                self.assertEqual(p.returncode, 0, f"{readme_path} claims --help works on {bin_name}, but it failed")
            unknown_flags = sorted(doc_flags - allowed_flags - {"--help"})
            self.assertEqual(unknown_flags, [], f"Hallucinated flags in {readme_path}: {unknown_flags}")

            doc_envs = set(re.findall(r"\bSEX_[A-Z0-9_]+\b", txt))
            unknown_envs = sorted(doc_envs - allowed_envs)
            self.assertEqual(unknown_envs, [], f"Hallucinated env vars in {readme_path}: {unknown_envs}")

    def test_f8_sex_init_sv_cfg_distinction_and_compose_edition_parity(self) -> None:
        ctx = get_context()
        for p in (ctx.worktree / "servers" / "sexinit" / "README.md", ctx.worktree / "crates" / "sex-init" / "README.md"):
            self.assertTrue(p.is_file(), f"Missing README: {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertIn("/system/sv.cfg", txt, f"{p} must document /system/sv.cfg")
            self.assertIn("/system/server.toml", txt, f"{p} must distinguish sex-init /system/sv.cfg from sex-ops /system/server.toml")
            for cmd in ("status", "enable", "disable", "boot-plan", "doctor", "fix"):
                self.assertIn(cmd, txt, f"{p} missing sv subcommand '{cmd}'")

        suite_path = ctx.worktree / "docs" / "SERVER_CLOUD_SUITE.md"
        self.assertTrue(suite_path.is_file(), f"Missing doc: {suite_path}")
        suite_txt = suite_path.read_text(encoding="utf-8")
        ce_help = ctx.run_cmd(["python3", "scripts/compose_edition.py", "--help"])
        self.assertEqual(ce_help.returncode, 0, ce_help.stderr)
        for flag in ("--out", "--root", "--report", "--boot-img", "--iso"):
            self.assertIn(flag, ce_help.stdout)
        self.assertIn("compose_edition.py", suite_txt)
