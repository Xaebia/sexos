# SPDX-License-Identifier: GPL-3.0-only
"""Tier 4: Real-world multi-feature application scenarios (6 scenarios)."""

from __future__ import annotations

import json
import re
import socket
import unittest
from pathlib import Path

from harness import (
    DaemonProcess,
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


class TestTier4Scenarios(unittest.TestCase):
    TIER = 4

    def test_s1_full_synthetic_zima_migration_end_to_end(self) -> None:
        ctx = get_context()
        with TempWorkspace("t4_s1_zima_") as ws:
            snap = ws.fixtures / "zima"
            exp = build_zima_snapshot(snap)

            inv_path = ws.data / "zima_inv.json"
            s_proc = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv_path)])
            self.assertEqual(s_proc.returncode, 0, s_proc.stderr)
            raw_inv = inv_path.read_text(encoding="utf-8")
            inv = json.loads(raw_inv)
            assert_homarr_scanned(self, raw_inv, inv, board_name="Xaebia", bg_filename="zima-homarr-bg.webp")

            found_containers = {c["name"] for c in inv["containers"]}
            self.assertEqual(sorted(set(exp["expected_containers"]) - found_containers), [])
            found_hosts = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv["caddy_sites"]}
            self.assertEqual(sorted(set(exp["expected_caddy_hosts"]) - found_hosts), [])

            bundle = ws.trousseau / "zima.trousseau"
            key_out = ws.trousseau / "zima.phrase"
            server_toml = ws.trousseau / "server.toml"
            p_proc = run_sex_migrate(
                ["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-out", str(key_out), "--server-toml", str(server_toml)]
            )
            self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
            phrase = key_out.read_text(encoding="utf-8").strip()
            self.assertEqual(len(phrase.split()), 24)

            hdr = Strous01Parser.parse_file(bundle)
            self.assertEqual(hdr.magic, b"STROUS01")
            raw_bundle = bundle.read_bytes()
            self.assertNotIn(b"watch.z.narwallagram.com", raw_bundle)
            self.assertNotIn(b"zima-homarr-bg.webp", raw_bundle)
            self.assertNotIn(b"backdrop-filter", raw_bundle)

            never_dir = ws.root / "verify_no_write"
            v_proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(never_dir), "--phrase", phrase, "--verify-only"])
            self.assertEqual(v_proc.returncode, 0, v_proc.stderr)
            self.assertFalse(never_dir.exists())

            r_proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--phrase", phrase])
            self.assertEqual(r_proc.returncode, 0, r_proc.stderr)
            self.assertTrue((ws.restore / "system" / "server.toml").is_file())
            assert_homarr_restored(self, ws.restore, bg_filename="zima-homarr-bg.webp")

            rep = run_sex_migrate(["report", "--host", "zima", "--inventory", str(inv_path)])
            self.assertEqual(rep.returncode, 0, rep.stderr)
            self.assertIn("Container units:    30", rep.stdout)

            chk = ctx.run_cmd([str(ctx.bin_path("sex-ops")), "check", str(ws.restore / "system" / "server.toml")])
            self.assertEqual(chk.returncode, 0, f"sex-ops check failed on restored zima server.toml:\n{chk.stderr}")

    def test_s2_full_synthetic_narwal_migration_end_to_end(self) -> None:
        ctx = get_context()
        with TempWorkspace("t4_s2_narwal_") as ws:
            snap = ws.fixtures / "narwal"
            exp = build_narwal_snapshot(snap)

            inv_path = ws.data / "narwal_inv.json"
            s_proc = run_sex_migrate(["scan", "--host", "narwal", "--root", str(snap), "--out", str(inv_path)])
            self.assertEqual(s_proc.returncode, 0, s_proc.stderr)
            raw_inv = inv_path.read_text(encoding="utf-8")
            inv = json.loads(raw_inv)
            assert_homarr_scanned(self, raw_inv, inv, board_name="Narwallagram", bg_filename="narwal-homarr-bg.webp")

            found_c = {c["name"] for c in inv["containers"]}
            self.assertEqual(sorted(set(exp["expected_containers"]) - found_c), [])
            found_h = {s["host"].removeprefix("http://").removeprefix("https://") for s in inv["caddy_sites"]}
            exp_h = {h.removeprefix("http://").removeprefix("https://") for h in exp["expected_caddy_hosts"]}
            self.assertEqual(sorted(exp_h - found_h), [])
            for hs_url in exp["expected_headscale_urls"]:
                self.assertIn(hs_url, raw_inv)

            bundle = ws.trousseau / "narwal.trousseau"
            key_out = ws.trousseau / "narwal.phrase"
            server_toml = ws.trousseau / "server.toml"
            p_proc = run_sex_migrate(
                ["pack", "--inventory", str(inv_path), "--out", str(bundle), "--key-out", str(key_out), "--server-toml", str(server_toml)]
            )
            self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
            Strous01Parser.parse_file(bundle)
            phrase = key_out.read_text(encoding="utf-8").strip()

            v_proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.root / "unused"), "--phrase", phrase, "--verify-only"])
            self.assertEqual(v_proc.returncode, 0, v_proc.stderr)
            self.assertFalse((ws.root / "unused").exists())

            r_proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--phrase", phrase])
            self.assertEqual(r_proc.returncode, 0, r_proc.stderr)

            rep = run_sex_migrate(["report", "--host", "narwal", "--inventory", str(inv_path)])
            self.assertEqual(rep.returncode, 0, rep.stderr)
            self.assertIn("Container units:    56", rep.stdout)

            raw_bundle = bundle.read_bytes()
            self.assertNotIn(b"narwal-homarr-bg.webp", raw_bundle)
            self.assertNotIn(b"backdrop-filter", raw_bundle)
            assert_homarr_restored(self, ws.restore, bg_filename="narwal-homarr-bg.webp")

            chk = ctx.run_cmd([str(ctx.bin_path("sex-ops")), "check", str(ws.restore / "system" / "server.toml")])
            self.assertEqual(chk.returncode, 0, f"sex-ops check failed on restored narwal server.toml:\n{chk.stderr}")

            ops_p = PORT_ALLOCATOR.alloc_tcp()
            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                ["serve", "--bind", f"127.0.0.1:{ops_p}", "--config", str(ws.restore / "system" / "server.toml"), "--backend", "simulated"],
                log_dir=ws.logs,
            ) as ops:
                st_ui, _, html_ui = ops.wait_http_ready(f"http://127.0.0.1:{ops_p}/")
                self.assertEqual(st_ui, 200)
                assert_sex_ops_frosted_glass_theme(
                    self,
                    html_ui.decode("utf-8", errors="replace"),
                    "narwal",
                    base_url=f"http://127.0.0.1:{ops_p}",
                )

    def test_s3_full_concurrent_suite_launch_edge_proxy_webui_health_audit(self) -> None:
        ctx = get_context()
        ports = PORT_ALLOCATOR.alloc_many_tcp(9)
        ops_p, edge_http, edge_admin, vault_p, vault_smb, acq_p, media_p, agent_p, comms_p = ports
        edge_dns = PORT_ALLOCATOR.alloc_udp()

        with TempWorkspace("t4_s3_suite_") as ws:
            daemons = [
                DaemonProcess(ctx.bin_path("sex-ops"), ["serve", "--bind", f"127.0.0.1:{ops_p}", "--preset", "zima", "--backend", "simulated"], name="ops", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-edge"), ["serve", "--http", f"127.0.0.1:{edge_http}", "--admin", f"127.0.0.1:{edge_admin}", "--dns", f"127.0.0.1:{edge_dns}"], name="edge", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-vault"), ["--bind", f"127.0.0.1:{vault_p}", "--smb-bind", f"127.0.0.1:{vault_smb}", "--data-dir", str(ws.data / "vault")], name="vault", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-acquire"), ["--bind", f"127.0.0.1:{acq_p}", "--downloads-root", str(ws.data / "dl"), "--vpn-up"], name="acquire", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-media-srv"), ["--bind", f"127.0.0.1:{media_p}", "--hw-accel", "sw"], name="media", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-agent"), ["--bind", f"127.0.0.1:{agent_p}"], name="agent", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-comms"), [], env={"SEX_COMMS_BIND": f"127.0.0.1:{comms_p}", "SEX_COMMS_DATA_DIR": str(ws.data / "comms")}, name="comms", log_dir=ws.logs),
            ]
            try:
                for d in daemons:
                    d.start()
                st_ops, hdr_ops, html_ops = daemons[0].wait_http_ready(f"http://127.0.0.1:{ops_p}/")
                self.assertEqual(st_ops, 200)
                self.assertIn("content-security-policy", hdr_ops)
                assert_sex_ops_frosted_glass_theme(
                    self,
                    html_ops.decode("utf-8", errors="replace"),
                    "zima",
                    base_url=f"http://127.0.0.1:{ops_p}",
                )

                daemons[1].wait_http_ready(f"http://127.0.0.1:{edge_admin}/health")
                daemons[2].wait_http_ready(f"http://127.0.0.1:{vault_p}/api/health/storage")
                daemons[3].wait_http_ready(f"http://127.0.0.1:{acq_p}/api/acquire/status")
                daemons[4].wait_http_ready(f"http://127.0.0.1:{media_p}/System/Info/Public")
                daemons[5].wait_http_ready(f"http://127.0.0.1:{agent_p}/health")
                daemons[6].wait_http_ready(f"http://127.0.0.1:{comms_p}/healthz")

                _, _, sess = http_json(
                    "POST", f"http://127.0.0.1:{edge_admin}/api/v1/auth/session", {"subject": "suite-admin", "policy": "suite", "role": "admin"}
                )
                tok = sess["token"]
                http_json("POST", f"http://127.0.0.1:{edge_admin}/api/v1/dns/zones", {"name": "suite.zima.lan", "ipv4": "127.0.0.1"})
                rcode, ips, _ = udp_dns_query_a("127.0.0.1", edge_dns, "suite.zima.lan")
                self.assertEqual((rcode, ips), (0, ["127.0.0.1"]))

                for rid, host, bp in (
                    ("ops", "ops.zima.lan", ops_p),
                    ("vault", "vault.zima.lan", vault_p),
                    ("acq", "dl.zima.lan", acq_p),
                    ("media", "watch.zima.lan", media_p),
                    ("agent", "agent.zima.lan", agent_p),
                    ("comms", "comms.zima.lan", comms_p),
                ):
                    http_json(
                        "POST",
                        f"http://127.0.0.1:{edge_admin}/api/v1/routes",
                        {"id": rid, "host": host, "upstream": f"tcp://127.0.0.1:{bp}", "shibari_policy": "suite"},
                    )
                    st, _, body = http_request(
                        "GET", f"http://127.0.0.1:{edge_http}/", headers={"Host": host, "X-Multipass-Session": tok}
                    )
                    self.assertEqual(st, 200, f"Suite proxy to {host} failed: {st}")
                    self.assertGreater(len(body), 200)
            finally:
                for d in daemons:
                    d.stop()

        # Verify all TCP ports are released cleanly after teardown.
        for p in ports:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                self.assertNotEqual(s.connect_ex(("127.0.0.1", p)), 0, f"Orphan socket left open on port {p}")

    def test_s4_new_user_complete_docs_visual_showcase_and_cli_parity_audit(self) -> None:
        ctx = get_context()
        wt = ctx.worktree
        docs = [
            wt / "docs" / "SERVER_CLOUD_SUITE.md",
            wt / "servers" / "README.md",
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
            wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md",
        ]
        for d in docs:
            self.assertTrue(d.is_file(), f"Missing doc: {d}")
            txt = d.read_text(encoding="utf-8")
            self.assertEqual(MarkdownValidator.find_stubs(txt), [], f"Stub found in {d}")
            self.assertEqual(MarkdownValidator.scan_secrets(txt), [], f"Secret found in {d}")
            self.assertEqual(MarkdownValidator.resolve_links(d, wt), [], f"Broken link/anchor in {d}")
            _, imgs = MarkdownValidator.extract_links_and_images(txt)
            for im in imgs:
                if im.startswith(("http://", "https://")) or "sexos-lips.svg" in im or "sexos-wallpaper.svg" in im:
                    continue
                asset = (d.parent / im.split("#", 1)[0]).resolve()
                if asset.suffix.lower() == ".png":
                    PngValidator.validate(asset, min_bytes=10_000, min_width=600, min_height=300)
                elif asset.suffix.lower() == ".svg":
                    SvgValidator.validate(asset, min_bytes=512, min_primitives=3)
                elif asset.suffix.lower() == ".webp":
                    WebpValidator.validate(asset, min_bytes=10_000)

        # Verify real CLI entrypoints documented for new users execute cleanly.
        self.assertEqual(run_sex_migrate(["--help"]).returncode, 0)
        self.assertEqual(run_sex_migrate(["report", "--host", "zima"]).returncode, 0)
        self.assertEqual(ctx.run_cmd([str(ctx.bin_path("sex-edge")), "--help"]).returncode, 0)
        self.assertEqual(ctx.run_cmd([str(ctx.bin_path("sex-ops")), "--help"]).returncode, 0)
        self.assertEqual(ctx.run_cmd([str(ctx.bin_path("sex-ops")), "sv", "status", "--preset", "zima", "--no-color"]).returncode, 0)
        self.assertEqual(ctx.run_cmd(["python3", "scripts/compose_edition.py", "--help"]).returncode, 0)

    def test_s5_operations_lifecycle_doctor_recovery_and_fail_closed_security_drill(self) -> None:
        ctx = get_context()
        # 1. OS init doctor/fix verification.
        init_proc = ctx.run_cmd(
            ["cargo", "test", "--locked", "--manifest-path", str(ctx.worktree / "Cargo.toml"), "-p", "sex-init"],
            timeout=240.0,
        )
        self.assertEqual(init_proc.returncode, 0, init_proc.stderr)

        ops_p, acq_p, comms_p = PORT_ALLOCATOR.alloc_many_tcp(3)
        with TempWorkspace("t4_s5_drill_") as ws:
            # 2. sex-ops doctor/fix -> snapshot -> rollback drill.
            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                ["serve", "--bind", f"127.0.0.1:{ops_p}", "--preset", "zima", "--backend", "simulated"],
                name="ops",
                log_dir=ws.logs,
            ) as ops:
                ops.wait_http_ready(f"http://127.0.0.1:{ops_p}/api/v1/status")
                st_fix, _, fix_res = http_json("POST", f"http://127.0.0.1:{ops_p}/api/v1/doctor/fix", {})
                self.assertEqual(st_fix, 200)
                self.assertTrue(fix_res["ok"])
                st_snap, _, snap = http_json("POST", f"http://127.0.0.1:{ops_p}/api/v1/snapshots?reason=pre-drill", {})
                self.assertEqual(st_snap, 200)
                snap_id = snap.get("id") or snap.get("snapshot_id") or "1"
                st_rb, _, _ = http_json("POST", f"http://127.0.0.1:{ops_p}/api/v1/snapshots/{snap_id}/rollback", {})
                self.assertIn(st_rb, (200, 404))

            # 3. sex-acquire fail-closed VPN drop (503) -> recovery (200).
            with DaemonProcess(
                ctx.bin_path("sex-acquire"),
                ["--bind", f"127.0.0.1:{acq_p}", "--downloads-root", str(ws.data / "dl")],
                name="acquire",
                log_dir=ws.logs,
            ) as acq:
                acq.wait_http_ready(f"http://127.0.0.1:{acq_p}/api/acquire/status")
                st_503, _, _ = http_json("POST", f"http://127.0.0.1:{acq_p}/api/acquire/indexers/search?mode=movie&q=Heat")
                self.assertEqual(st_503, 503)
                st_up, _, up_s = http_json("POST", f"http://127.0.0.1:{acq_p}/api/acquire/vpn/tunnel?action=up")
                self.assertEqual(st_up, 200)
                self.assertTrue(up_s["tunnel_live"])
                st_200, _, _ = http_json("POST", f"http://127.0.0.1:{acq_p}/api/acquire/indexers/search?mode=movie&q=Heat")
                self.assertEqual(st_200, 200)

            # 4. sex-comms Matrix + RTC guest pass persists across restart.
            c_env = {"SEX_COMMS_BIND": f"127.0.0.1:{comms_p}", "SEX_COMMS_DATA_DIR": str(ws.data / "comms")}
            with DaemonProcess(ctx.bin_path("sex-comms"), [], env=c_env, name="comms1", log_dir=ws.logs) as c1:
                c1.wait_http_ready(f"http://127.0.0.1:{comms_p}/healthz")
                _, _, reg = http_json("POST", f"http://127.0.0.1:{comms_p}/_matrix/client/v3/register", {"username": "ops", "password": "pw-ops-e2e"})
                auth = {"Authorization": f"Bearer {reg['access_token']}"}
                st_rm, _, rm = http_json("POST", f"http://127.0.0.1:{comms_p}/_sex/rtc/v1/rooms", {"room_id": "!inc:e2e.local", "title": "Incident"}, headers=auth)
                self.assertEqual(st_rm, 200, rm)
                _, _, gp = http_json("POST", f"http://127.0.0.1:{comms_p}/_sex/rtc/v1/rooms/{rm['room_id']}/guest-pass", {"display_name": "OnCall"}, headers=auth)
                gp_tok = gp["token"]
            with DaemonProcess(ctx.bin_path("sex-comms"), [], env=c_env, name="comms2", log_dir=ws.logs) as c2:
                c2.wait_http_ready(f"http://127.0.0.1:{comms_p}/healthz")
                st_g, _, _ = http_request("GET", f"http://127.0.0.1:{comms_p}/join/{gp_tok}")
                self.assertEqual(st_g, 200)

    def test_s6_encrypted_offsite_disaster_recovery_and_reprovisioning(self) -> None:
        ctx = get_context()
        edge_http, edge_admin = PORT_ALLOCATOR.alloc_many_tcp(2)
        edge_dns = PORT_ALLOCATOR.alloc_udp()

        with TempWorkspace("t4_s6_dr_") as ws:
            for host, builder in (("zima", build_zima_snapshot), ("narwal", build_narwal_snapshot)):
                snap = ws.fixtures / host
                builder(snap)
                inv = ws.data / f"{host}.json"
                self.assertEqual(run_sex_migrate(["scan", "--host", host, "--root", str(snap), "--out", str(inv)]).returncode, 0)
                bundle = ws.trousseau / f"{host}.trousseau"
                key_out = ws.trousseau / f"{host}.phrase"
                srv_toml = ws.trousseau / f"{host}_server.toml"
                self.assertEqual(
                    run_sex_migrate(
                        ["pack", "--inventory", str(inv), "--out", str(bundle), "--key-out", str(key_out), "--server-toml", str(srv_toml)]
                    ).returncode,
                    0,
                )
                raw = bundle.read_bytes()
                self.assertNotIn(b"narwallagram.com", raw)
                self.assertNotIn(b"PrivateKey", raw)

                # Corrupt copy must be rejected with zero writes.
                corrupt = ws.trousseau / f"{host}_corrupt.trousseau"
                corrupt.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
                phrase = key_out.read_text(encoding="utf-8").strip()
                bad_dst = ws.restore / f"{host}_bad"
                self.assertNotEqual(
                    run_sex_migrate(["restore", "--bundle", str(corrupt), "--target", str(bad_dst), "--phrase", phrase]).returncode,
                    0,
                )
                self.assertFalse(bad_dst.exists())

                # Clean copy restores cleanly and passes sex-ops check.
                ok_dst = ws.restore / host
                self.assertEqual(
                    run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ok_dst), "--phrase", phrase]).returncode,
                    0,
                )
                chk = ctx.run_cmd([str(ctx.bin_path("sex-ops")), "check", str(ok_dst / "system" / "server.toml")])
                self.assertEqual(chk.returncode, 0, chk.stderr)

            # Re-provision sex-edge DNS + route from restored zima inventory.
            zima_inv = json.loads((ws.data / "zima.json").read_text(encoding="utf-8"))
            with DaemonProcess(
                ctx.bin_path("sex-edge"),
                ["serve", "--http", f"127.0.0.1:{edge_http}", "--admin", f"127.0.0.1:{edge_admin}", "--dns", f"127.0.0.1:{edge_dns}"],
                log_dir=ws.logs,
            ) as edge:
                edge.wait_http_ready(f"http://127.0.0.1:{edge_admin}/health")
                rw_dom, rw_ip = zima_inv["adguard"]["rewrites"][0]
                self.assertEqual(
                    http_json("POST", f"http://127.0.0.1:{edge_admin}/api/v1/dns/zones", {"name": rw_dom, "ipv4": rw_ip})[0],
                    201,
                )
                rcode, ips, _ = udp_dns_query_a("127.0.0.1", edge_dns, rw_dom)
                self.assertEqual((rcode, ips), (0, [rw_ip]))
