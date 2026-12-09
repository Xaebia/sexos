# SPDX-License-Identifier: GPL-3.0-only
"""Tier 3: Pairwise cross-feature integration tests (10 tests)."""

from __future__ import annotations

import http.server
import json
import re
import threading
import unittest
from pathlib import Path

from harness import (
    DaemonProcess,
    EXPECTED_SUITE_PORTS,
    MarkdownValidator,
    PORT_ALLOCATOR,
    TempWorkspace,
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


class _EchoHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        fwd_host = self.headers.get("X-Forwarded-Host", "")
        body = f"<html><head><title>Echo</title></head><body>host={fwd_host}</body></html>".encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


class TestTier3Combinations(unittest.TestCase):
    TIER = 3

    def test_c1_sex_migrate_server_toml_into_sex_ops_check_and_serve(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t3_c1_") as ws:
            snap = ws.fixtures / "zima"
            build_zima_snapshot(snap)
            inv = ws.data / "zima.json"
            self.assertEqual(run_sex_migrate(["scan", "--host", "zima", "--root", str(snap), "--out", str(inv)]).returncode, 0)

            inv_raw = inv.read_text(encoding="utf-8")
            assert_homarr_scanned(
                self,
                inv_raw,
                json.loads(inv_raw),
                board_name="Xaebia",
                bg_filename="zima-homarr-bg.webp",
            )

            server_toml = ws.trousseau / "server.toml"
            bundle = ws.trousseau / "zima.trousseau"
            key_out = ws.trousseau / "zima.phrase"
            p_pack = run_sex_migrate(
                ["pack", "--inventory", str(inv), "--out", str(bundle), "--key-out", str(key_out), "--server-toml", str(server_toml)]
            )
            self.assertEqual(p_pack.returncode, 0, p_pack.stderr)
            self.assertTrue(server_toml.is_file())
            raw_bundle = bundle.read_bytes()
            self.assertNotIn(b"zima-homarr-bg.webp", raw_bundle)
            self.assertNotIn(b"backdrop-filter", raw_bundle)

            phrase = key_out.read_text(encoding="utf-8").strip()
            r_proc = run_sex_migrate(["restore", "--bundle", str(bundle), "--target", str(ws.restore), "--phrase", phrase])
            self.assertEqual(r_proc.returncode, 0, r_proc.stderr)
            assert_homarr_restored(self, ws.restore, bg_filename="zima-homarr-bg.webp")

            chk = ctx.run_cmd([str(ctx.bin_path("sex-ops")), "check", str(server_toml)], timeout=15.0)
            self.assertEqual(
                chk.returncode,
                0,
                f"sex-ops check rejected sex-migrate pack's server.toml:\n{chk.stderr}\n---\n{server_toml.read_text()[:1200]}",
            )
            self.assertIn("OK:", chk.stdout)

            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                ["serve", "--bind", f"127.0.0.1:{port}", "--config", str(server_toml), "--backend", "simulated"],
                log_dir=ws.logs,
            ) as ops:
                ops.wait_http_ready(f"http://127.0.0.1:{port}/api/v1/status")
                st_ui, _, html_ui = http_request("GET", f"http://127.0.0.1:{port}/")
                self.assertEqual(st_ui, 200)
                assert_sex_ops_frosted_glass_theme(
                    self,
                    html_ui.decode("utf-8", errors="replace"),
                    "zima",
                    base_url=f"http://127.0.0.1:{port}",
                )
                st, _, status_obj = http_json("GET", f"http://127.0.0.1:{port}/api/v1/status")
                self.assertEqual(st, 200)
                self.assertEqual(status_obj["hostname"], "zima")

    def test_c2_sex_migrate_caddy_and_adguard_into_sex_edge_admin_and_live_proxy_dns(self) -> None:
        ctx = get_context()
        http_p, admin_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EchoHandler)
        backend_port = int(srv.server_address[1])
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with TempWorkspace("t3_c2_") as ws:
                snap = ws.fixtures / "zima"
                build_zima_snapshot(snap)
                inv_proc = run_sex_migrate(["scan", "--host", "zima", "--root", str(snap)])
                self.assertEqual(inv_proc.returncode, 0, inv_proc.stderr)
                inv = json.loads(inv_proc.stdout)
                self.assertGreater(len(inv["caddy_sites"]), 0)
                self.assertIsNotNone(inv["adguard"])
                first_host = inv["caddy_sites"][0]["host"].removeprefix("http://").removeprefix("https://")
                rw_domain, rw_ip = inv["adguard"]["rewrites"][0]

                with DaemonProcess(
                    ctx.bin_path("sex-edge"),
                    ["serve", "--http", f"127.0.0.1:{http_p}", "--admin", f"127.0.0.1:{admin_p}", "--dns", f"127.0.0.1:{dns_p}"],
                    log_dir=ws.logs,
                ) as edge:
                    edge.wait_http_ready(f"http://127.0.0.1:{admin_p}/health")
                    st_r, _, _ = http_json(
                        "POST",
                        f"http://127.0.0.1:{admin_p}/api/v1/routes",
                        {"id": "mig-0", "host": first_host, "upstream": f"tcp://127.0.0.1:{backend_port}"},
                    )
                    self.assertEqual(st_r, 201)
                    st_d, _, _ = http_json(
                        "POST",
                        f"http://127.0.0.1:{admin_p}/api/v1/dns/zones",
                        {"name": rw_domain, "ipv4": rw_ip},
                    )
                    self.assertEqual(st_d, 201)

                    rcode, ips, _ = udp_dns_query_a("127.0.0.1", dns_p, rw_domain)
                    self.assertEqual(rcode, 0)
                    self.assertEqual(ips, [rw_ip])

                    st_p, _, body = http_request("GET", f"http://127.0.0.1:{http_p}/", headers={"Host": first_host})
                    self.assertEqual(st_p, 200)
                    self.assertIn(f"host={first_host}", body.decode("utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_c3_sex_edge_shibari_multipass_proxying_all_backend_engines(self) -> None:
        ctx = get_context()
        ports = PORT_ALLOCATOR.alloc_many_tcp(9)
        edge_http, edge_admin, ops_p, vault_p, vault_smb, media_p, acq_p, comms_p, agent_p = ports
        dns_p = PORT_ALLOCATOR.alloc_udp()

        with TempWorkspace("t3_c3_") as ws:
            daemons = [
                DaemonProcess(ctx.bin_path("sex-edge"), ["serve", "--http", f"127.0.0.1:{edge_http}", "--admin", f"127.0.0.1:{edge_admin}", "--dns", f"127.0.0.1:{dns_p}"], name="edge", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-ops"), ["serve", "--bind", f"127.0.0.1:{ops_p}", "--preset", "zima", "--backend", "simulated"], name="ops", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-vault"), ["--bind", f"127.0.0.1:{vault_p}", "--smb-bind", f"127.0.0.1:{vault_smb}", "--data-dir", str(ws.data / "vault")], name="vault", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-media-srv"), ["--bind", f"127.0.0.1:{media_p}", "--hw-accel", "sw"], name="media", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-acquire"), ["--bind", f"127.0.0.1:{acq_p}", "--downloads-root", str(ws.data / "dl"), "--vpn-up"], name="acquire", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-comms"), [], env={"SEX_COMMS_BIND": f"127.0.0.1:{comms_p}", "SEX_COMMS_DATA_DIR": str(ws.data / "comms")}, name="comms", log_dir=ws.logs),
                DaemonProcess(ctx.bin_path("sex-agent"), ["--bind", f"127.0.0.1:{agent_p}"], name="agent", log_dir=ws.logs),
            ]
            try:
                for d in daemons:
                    d.start()
                daemons[0].wait_http_ready(f"http://127.0.0.1:{edge_admin}/health")
                daemons[1].wait_http_ready(f"http://127.0.0.1:{ops_p}/api/v1/status")
                daemons[2].wait_http_ready(f"http://127.0.0.1:{vault_p}/api/health/storage")
                daemons[3].wait_http_ready(f"http://127.0.0.1:{media_p}/System/Info/Public")
                daemons[4].wait_http_ready(f"http://127.0.0.1:{acq_p}/api/acquire/status")
                daemons[5].wait_http_ready(f"http://127.0.0.1:{comms_p}/healthz")
                daemons[6].wait_http_ready(f"http://127.0.0.1:{agent_p}/health")

                _, _, sess = http_json(
                    "POST",
                    f"http://127.0.0.1:{edge_admin}/api/v1/auth/session",
                    {"subject": "ops-user", "policy": "lan-only", "role": "admin"},
                )
                tok = sess["token"]

                backends = [
                    ("ops", "ops.zima.lan", ops_p, "/"),
                    ("vault", "vault.zima.lan", vault_p, "/"),
                    ("media", "watch.zima.lan", media_p, "/"),
                    ("acquire", "dl.zima.lan", acq_p, "/"),
                    ("comms", "comms.zima.lan", comms_p, "/"),
                    ("agent", "agent.zima.lan", agent_p, "/"),
                ]
                for rid, host, bp, path in backends:
                    st_reg, _, _ = http_json(
                        "POST",
                        f"http://127.0.0.1:{edge_admin}/api/v1/routes",
                        {"id": rid, "host": host, "upstream": f"tcp://127.0.0.1:{bp}", "shibari_policy": "lan-only"},
                    )
                    self.assertEqual(st_reg, 201)

                    st_unauth, _, _ = http_request("GET", f"http://127.0.0.1:{edge_http}{path}", headers={"Host": host})
                    self.assertEqual(st_unauth, 401, f"Expected 401 on {host} without Shibari token")

                    st_ok, hdrs, body = http_request(
                        "GET",
                        f"http://127.0.0.1:{edge_http}{path}",
                        headers={"Host": host, "X-Multipass-Session": tok},
                    )
                    self.assertEqual(st_ok, 200, f"Proxied GET {host} failed: {st_ok}")
                    self.assertIn("<html", body.decode("utf-8", errors="replace").lower())
                    self.assertIn("strict-transport-security", hdrs)
            finally:
                for d in daemons:
                    d.stop()

    def test_c4_sex_acquire_to_sex_media_srv_library_handoff(self) -> None:
        ctx = get_context()
        acq_p, media_p = PORT_ALLOCATOR.alloc_many_tcp(2)
        with TempWorkspace("t3_c4_") as ws:
            shared_media = ws.data / "media"
            (shared_media / "movies").mkdir(parents=True)
            (shared_media / "movies" / "Example.mkv").write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 512)

            with (
                DaemonProcess(ctx.bin_path("sex-acquire"), ["--bind", f"127.0.0.1:{acq_p}", "--downloads-root", str(shared_media), "--vpn-up"], name="acq", log_dir=ws.logs) as acq,
                DaemonProcess(ctx.bin_path("sex-media-srv"), ["--bind", f"127.0.0.1:{media_p}", "--hw-accel", "sw", "--media-dir", str(shared_media)], name="media", log_dir=ws.logs) as media,
            ):
                acq.wait_http_ready(f"http://127.0.0.1:{acq_p}/api/acquire/status")
                media.wait_http_ready(f"http://127.0.0.1:{media_p}/System/Info/Public")

                st_r, _, req_obj = http_json(
                    "POST", f"http://127.0.0.1:{acq_p}/api/acquire/requests?user=mp-bob&kind=movie&title=Example"
                )
                self.assertEqual(st_r, 200)
                self.assertEqual(req_obj["status"], "approved")

                st_lib, _, _ = http_request("GET", f"http://127.0.0.1:{media_p}/api/libraries")
                self.assertEqual(st_lib, 200)
                st_disc, _, disc = http_json("GET", f"http://127.0.0.1:{media_p}/discover.json")
                self.assertEqual(st_disc, 200)
                self.assertIn("FriendlyName", disc)

    def test_c5_sex_ops_manifest_routes_and_collar_coherence_across_all_ports(self) -> None:
        ctx = get_context()
        port = PORT_ALLOCATOR.alloc_tcp()
        with TempWorkspace("t3_c5_") as ws:
            with DaemonProcess(
                ctx.bin_path("sex-ops"),
                ["serve", "--bind", f"127.0.0.1:{port}", "--preset", "zima", "--backend", "simulated"],
                log_dir=ws.logs,
            ) as ops:
                ops.wait_http_ready(f"http://127.0.0.1:{port}/api/v1/status")
                st_r, _, routes = http_json("GET", f"http://127.0.0.1:{port}/api/v1/routes")
                self.assertEqual(st_r, 200)
                self.assertGreater(len(routes), 0)

                st_c, _, collar = http_json("GET", f"http://127.0.0.1:{port}/api/v1/collar")
                self.assertEqual(st_c, 200)
                self.assertIsInstance(collar, (dict, list))

                st_m, _, manifest_raw = http_request("GET", f"http://127.0.0.1:{port}/api/v1/manifest")
                self.assertEqual(st_m, 200)
                manifest_txt = manifest_raw.decode("utf-8")
                self.assertIn("[server]", manifest_txt)
                self.assertIn("[engine.", manifest_txt)

    def test_c6_sex_comms_matrix_sso_sfu_guest_pass_with_sex_edge_proxy_and_turn(self) -> None:
        ctx = get_context()
        edge_http, edge_admin, comms_p = PORT_ALLOCATOR.alloc_many_tcp(3)
        dns_p = PORT_ALLOCATOR.alloc_udp()
        with TempWorkspace("t3_c6_") as ws:
            comms_env = {
                "SEX_COMMS_BIND": f"127.0.0.1:{comms_p}",
                "SEX_COMMS_DATA_DIR": str(ws.data / "comms"),
                "SEX_COMMS_TURN_HOST": "edge.zima.lan",
                "SEX_COMMS_PUBLIC_URL": f"http://127.0.0.1:{edge_http}",
            }
            with (
                DaemonProcess(ctx.bin_path("sex-edge"), ["serve", "--http", f"127.0.0.1:{edge_http}", "--admin", f"127.0.0.1:{edge_admin}", "--dns", f"127.0.0.1:{dns_p}"], name="edge", log_dir=ws.logs) as edge,
                DaemonProcess(ctx.bin_path("sex-comms"), [], env=comms_env, name="comms", log_dir=ws.logs) as comms,
            ):
                edge.wait_http_ready(f"http://127.0.0.1:{edge_admin}/health")
                comms.wait_http_ready(f"http://127.0.0.1:{comms_p}/healthz")
                http_json(
                    "POST",
                    f"http://127.0.0.1:{edge_admin}/api/v1/routes",
                    {"id": "comms-rt", "host": "matrix.zima.lan", "upstream": f"tcp://127.0.0.1:{comms_p}"},
                )

                st_sso, _, sso = http_json(
                    "POST",
                    f"http://127.0.0.1:{edge_http}/_sex/multipass/v1/sso-token",
                    {"localpart": "bob", "display_name": "Bob"},
                    headers={"Host": "matrix.zima.lan"},
                )
                self.assertEqual(st_sso, 200, sso)

                st_reg, _, reg = http_json(
                    "POST",
                    f"http://127.0.0.1:{edge_http}/_matrix/client/v3/register",
                    {"username": "carol", "password": "pw-carol-e2e"},
                    headers={"Host": "matrix.zima.lan"},
                )
                self.assertEqual(st_reg, 200, reg)
                auth = {"Host": "matrix.zima.lan", "Authorization": f"Bearer {reg['access_token']}"}

                st_ice, _, ice = http_json("GET", f"http://127.0.0.1:{edge_http}/_sex/rtc/v1/ice-credentials", headers=auth)
                self.assertEqual(st_ice, 200, ice)
                self.assertIn("edge.zima.lan", json.dumps(ice))

                st_rm, _, rm = http_json("POST", f"http://127.0.0.1:{edge_http}/_sex/rtc/v1/rooms", {"room_id": "!sync:zima.lan", "title": "Sync"}, headers=auth)
                self.assertEqual(st_rm, 200, rm)
                _, _, gp = http_json(
                    "POST",
                    f"http://127.0.0.1:{edge_http}/_sex/rtc/v1/rooms/{rm['room_id']}/guest-pass",
                    {"display_name": "Visitor"},
                    headers=auth,
                )
                st_j, _, _ = http_request("GET", f"http://127.0.0.1:{edge_http}/join/{gp['token']}", headers={"Host": "matrix.zima.lan"})
                self.assertEqual(st_j, 200)

    def test_c7_sex_vault_and_sex_agent_combined_with_sex_ops_fleet_telemetry(self) -> None:
        ctx = get_context()
        ops_p, vault_p, vault_smb, agent_p = PORT_ALLOCATOR.alloc_many_tcp(4)
        with TempWorkspace("t3_c7_") as ws:
            with (
                DaemonProcess(ctx.bin_path("sex-ops"), ["serve", "--bind", f"127.0.0.1:{ops_p}", "--preset", "zima", "--backend", "simulated"], name="ops", log_dir=ws.logs) as ops,
                DaemonProcess(ctx.bin_path("sex-vault"), ["--bind", f"127.0.0.1:{vault_p}", "--smb-bind", f"127.0.0.1:{vault_smb}", "--data-dir", str(ws.data / "vault")], name="vault", log_dir=ws.logs) as vault,
                DaemonProcess(ctx.bin_path("sex-agent"), ["--bind", f"127.0.0.1:{agent_p}"], name="agent", log_dir=ws.logs) as agent,
            ):
                ops.wait_http_ready(f"http://127.0.0.1:{ops_p}/api/v1/status")
                vault.wait_http_ready(f"http://127.0.0.1:{vault_p}/api/health/storage")
                agent.wait_http_ready(f"http://127.0.0.1:{agent_p}/health")

                st_vt, _, v_tel = http_json("GET", f"http://127.0.0.1:{vault_p}/api/telemetry")
                self.assertEqual(st_vt, 200)
                self.assertIsInstance(v_tel, dict)

                st_ar, _, repos = http_json("GET", f"http://127.0.0.1:{agent_p}/api/radicle/repos")
                self.assertEqual(st_ar, 200)
                self.assertTrue(any("sexos" in json.dumps(r) for r in (repos if isinstance(repos, list) else [repos])))

                st_fl, _, fleet = http_json("GET", f"http://127.0.0.1:{ops_p}/api/v1/fleet")
                self.assertEqual(st_fl, 200)
                self.assertIsInstance(fleet, dict)

    def test_c8_top_level_to_component_readmes_and_inventory_link_graph_reachability(self) -> None:
        wt = get_context().worktree
        root_md = wt / "README.md"
        visited: set[Path] = set()
        queue = [root_md.resolve()]
        while queue:
            cur = queue.pop(0)
            if cur in visited or not cur.is_file() or cur.suffix.lower() != ".md":
                continue
            visited.add(cur)
            links, _ = MarkdownValidator.extract_links_and_images(cur.read_text(encoding="utf-8"))
            for lk in links:
                if lk.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                tgt = (cur.parent / lk.split("#", 1)[0]).resolve()
                if str(tgt).startswith(str(wt.resolve())) and tgt.is_file() and tgt.suffix.lower() == ".md":
                    if tgt not in visited:
                        queue.append(tgt)

        required_targets = {
            wt / "docs" / "SERVER_CLOUD_SUITE.md",
            wt / "servers" / "README.md",
            wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md",
            wt / "docs" / "INIT_RUNIT_ARCHITECTURE.md",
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
        }
        unreachable = sorted(str(p.relative_to(wt)) for p in required_targets if p.resolve() not in visited)
        self.assertEqual(unreachable, [], f"Docs unreachable from root README.md link graph: {unreachable}")

    def test_c9_suite_port_table_matches_live_seven_daemon_contracts(self) -> None:
        wt = get_context().worktree
        suite_path = wt / "docs" / "SERVER_CLOUD_SUITE.md"
        self.assertTrue(suite_path.is_file(), f"Missing doc: {suite_path}")
        suite_txt = suite_path.read_text(encoding="utf-8")
        for svc, ports in EXPECTED_SUITE_PORTS.items():
            for k, port in ports.items():
                if k == "bind":
                    continue
                self.assertIn(str(port), suite_txt, f"Suite README missing port {port} for {svc}")
                self.assertRegex(suite_txt, re.compile(rf"{re.escape(svc)}[^\n]*\b{port}\b"))

    def test_c10_inventory_doc_vs_synthetic_fixture_vs_sex_migrate_scan_report_parity(self) -> None:
        wt = get_context().worktree
        inv_path = wt / "docs" / "migration" / "ZIMA_NARWAL_INVENTORY.md"
        self.assertTrue(inv_path.is_file(), f"Missing inventory doc: {inv_path}")
        inv_doc = inv_path.read_text(encoding="utf-8")
        with TempWorkspace("t3_c10_") as ws:
            for host, builder in (("zima", build_zima_snapshot), ("narwal", build_narwal_snapshot)):
                snap = ws.fixtures / host
                exp = builder(snap)
                inv_file = ws.data / f"{host}.json"
                self.assertEqual(run_sex_migrate(["scan", "--host", host, "--root", str(snap), "--out", str(inv_file)]).returncode, 0)
                inv = json.loads(inv_file.read_text(encoding="utf-8"))
                rep = run_sex_migrate(["report", "--host", host, "--inventory", str(inv_file)])
                self.assertEqual(rep.returncode, 0)
                self.assertIn(f"Container units:    {len(exp['expected_containers'])}", rep.stdout)
                for cname in exp["expected_containers"]:
                    self.assertIn(cname, inv_doc, f"Container {cname} missing from ZIMA_NARWAL_INVENTORY.md")
                    self.assertTrue(any(c["name"] == cname for c in inv["containers"]))
