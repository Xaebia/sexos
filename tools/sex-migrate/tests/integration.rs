// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end integration tests for `sex-migrate` (`zima` & `narwal` mock scans,
//! round-trip pack -> seal -> restore, tamper detection, and CLI subprocess execution).

use leeloo_trousseau::Key as TrousseauKey;
use sex_migrate::packer::{format_phrase, pack_inventory, parse_phrase, restore_bundle};
use sex_migrate::report::render_report;
use sex_migrate::scanner::scan_host;
use sex_migrate::HostProfile;
use std::fs;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, content).unwrap();
}

fn populate_mock_zima(root: &Path) {
    write_file(
        root,
        "compose/docker-compose.yml",
        r#"
services:
  jellyfin:
    image: jellyfin/jellyfin:latest
    ports:
      - "8096:8096"
    volumes:
      - "/mnt/media:/media:ro"
    environment:
      - TZ=Europe/Zurich
  immich-server:
    image: ghcr.io/immich-app/immich-server:release
    ports:
      - "2283:2283"
"#,
    );
    write_file(
        root,
        "quadlets/prowlarr.container",
        r#"
[Container]
ContainerName=prowlarr
Image=lscr.io/linuxserver/prowlarr:latest
PublishPort=9696:9696
Volume=/srv/prowlarr:/config
Environment=PUID=1000
"#,
    );
    write_file(
        root,
        "qbittorrent/qBittorrent.conf",
        r#"
[Preferences]
WebUI\Port=8080
Downloads\SavePath=/mnt/downloads
Session\Interface=wg0
"#,
    );
    write_file(
        root,
        "arr/sonarr/config.xml",
        "<Config><Port>8989</Port><ApiKey>sonarr-secret-key-123</ApiKey><InstanceName>Sonarr-Zima</InstanceName></Config>",
    );
    write_file(
        root,
        "arr/radarr/config.xml",
        "<Config><Port>7878</Port><ApiKey>radarr-secret-key-456</ApiKey><InstanceName>Radarr-Zima</InstanceName></Config>",
    );
    write_file(
        root,
        "arr/prowlarr/config.xml",
        "<Config><Port>9696</Port><ApiKey>prowlarr-secret-key-789</ApiKey><InstanceName>Prowlarr-Zima</InstanceName></Config>",
    );
    write_file(
        root,
        "jellyfin/config/system.xml",
        "<ServerConfiguration><ServerName>Zima Cinema</ServerName></ServerConfiguration>",
    );
    write_file(
        root,
        "jellyfin/config/network.xml",
        "<NetworkConfiguration><PublishedServerUriBySubnet>https://watch.zima.local</PublishedServerUriBySubnet></NetworkConfiguration>",
    );
    write_file(
        root,
        "jellyfin/data/watch_history.json",
        r#"{"watched":[{"title":"Dune","progress":100},{"title":"Blade Runner 2049","progress":85}]}"#,
    );
    write_file(
        root,
        "navidrome/navidrome.toml",
        r#"
MusicFolder = "/mnt/music"
Port = 4533
BaseUrl = "/music"
ListenBrainz.Enabled = true
"#,
    );
    write_file(
        root,
        "immich/.env",
        "UPLOAD_LOCATION=/mnt/photos\nDB_DATABASE_NAME=immich\n",
    );
    write_file(
        root,
        "immich/albums.json",
        r#"{"albums":[{"id":"alb-1","name":"Alps 2026","assets":412}]}"#,
    );
    write_file(
        root,
        "nextcloud/config/config.php",
        r#"<?php
$CONFIG = array (
  'trusted_domains' =>
  array (
    0 => 'cloud.zima.local',
    1 => 'zima.tailnet.internal',
  ),
  'datadirectory' => '/mnt/nextcloud/data',
  'overwrite.cli.url' => 'https://cloud.zima.local',
);
"#,
    );
    write_file(
        root,
        "wireguard/ch-zurich.conf",
        "[Interface]\nPrivateKey = CH_ZURICH_PRIV_KEY\nAddress = 10.64.0.2/32\n[Peer]\nEndpoint = ch-zrh.vpn.example:51820\n",
    );
    write_file(
        root,
        "wireguard/nl-amsterdam.conf",
        "[Interface]\nPrivateKey = NL_AMS_PRIV_KEY\nAddress = 10.64.0.3/32\n[Peer]\nEndpoint = nl-ams.vpn.example:51820\n",
    );
    write_file(
        root,
        "s3/minio.json",
        r#"{"access_key":"AKIAZIMA","secret_key":"SECRETZIMAS3"}"#,
    );
    write_file(
        root,
        "dav/personal.json",
        r#"{"user":"andreas","caldav":"/calendars/andreas","password":"dav-secret-pw"}"#,
    );
    write_file(
        root,
        "iptv/provider.json",
        r#"{"m3u":"https://iptv.example/list.m3u","epg":"https://iptv.example/epg.xml"}"#,
    );
    write_file(root, "radicle/zima.key", "radicle-ed25519-secret-node-key");
}

fn populate_mock_narwal(root: &Path) {
    write_file(
        root,
        "caddy/Caddyfile",
        r#"
{
  email ops@narwal.local
}
watch.narwal.local {
  reverse_proxy 100.64.0.2:8096
}
photos.narwal.local {
  reverse_proxy 100.64.0.2:2283
}
"#,
    );
    write_file(
        root,
        "adguard/AdGuardHome.yaml",
        r#"
http:
  address: 0.0.0.0:3000
dns:
  port: 53
  upstream_dns:
    - https://dns.quad9.net/dns-query
    - tls://1.1.1.1
  rewrites:
    - domain: zima.local
      answer: 100.64.0.2
filters:
  - enabled: true
  - enabled: true
"#,
    );
    write_file(
        root,
        "headscale/config.yaml",
        r#"
server_url: https://hs.narwal.local
base_domain: tailnet.internal
prefixes:
  v4: 100.64.0.0/10
  v6: fd7a:115c:a1e0::/48
"#,
    );
    write_file(
        root,
        "headscale/acl.json",
        r#"{"acls":[{"action":"accept","src":["andreas"],"dst":["*:*"]}]}"#,
    );
    write_file(root, "headscale/noise_private.key", "privkey:narwal-noise-secret");
    write_file(root, "headscale/preauth.txt", "hskey-bootstrap-1\nhskey-bootstrap-2\n");
    write_file(
        root,
        "wireguard/ch-zurich.conf",
        "[Interface]\nPrivateKey = NARWAL_CH_KEY\nAddress = 10.65.0.2/32\n[Peer]\nEndpoint = ch-zrh.vpn.example:51820\n",
    );
    write_file(
        root,
        "wireguard/nl-amsterdam.conf",
        "[Interface]\nPrivateKey = NARWAL_NL_KEY\nAddress = 10.65.0.3/32\n[Peer]\nEndpoint = nl-ams.vpn.example:51820\n",
    );
    write_file(root, "acme/letsencrypt.json", r#"{"email":"ops@narwal.local","uri":"https://acme-v02"}"#);
    write_file(root, "tls/wildcard.pem", "-----BEGIN CERTIFICATE-----\nMIIB...\n-----END CERTIFICATE-----\n");
}

#[test]
fn scan_mock_zima_host_and_round_trip_pack_seal_restore() {
    let src = TempDir::new().unwrap();
    populate_mock_zima(src.path());

    let inv = scan_host(HostProfile::Zima, src.path()).expect("scan zima");
    assert_eq!(inv.host, HostProfile::Zima);
    assert_eq!(inv.containers.len(), 3); // 2 compose + 1 quadlet
    assert_eq!(inv.arr_services.len(), 3);
    assert_eq!(inv.wireguard_profiles.len(), 2);
    assert_eq!(inv.qbittorrent.as_ref().unwrap().webui_port, Some(8080));
    assert_eq!(inv.qbittorrent.as_ref().unwrap().bind_interface.as_deref(), Some("wg0"));
    assert_eq!(inv.jellyfin.as_ref().unwrap().server_name.as_deref(), Some("Zima Cinema"));
    assert!(inv.jellyfin.as_ref().unwrap().watch_history_json.is_some());
    assert_eq!(inv.navidrome.as_ref().unwrap().port, Some(4533));
    assert!(inv.navidrome.as_ref().unwrap().scrobble_enabled);
    assert_eq!(inv.immich.as_ref().unwrap().upload_location.as_deref(), Some("/mnt/photos"));
    assert!(inv.immich.as_ref().unwrap().albums_json.is_some());
    assert_eq!(inv.nextcloud.as_ref().unwrap().trusted_domains.len(), 2);
    assert_eq!(inv.s3_credentials.len(), 1);
    assert_eq!(inv.dav_accounts.len(), 1);
    assert_eq!(inv.iptv_credentials.len(), 1);
    assert_eq!(inv.radicle_identities.len(), 1);

    let key = TrousseauKey::from_bytes([0xA5; 32]);
    let phrase = format_phrase(&key);
    let packed = pack_inventory(&inv, &key, [0x11; 16], 1_800_000_000).expect("pack zima");
    assert!(packed.server_toml.contains("host = \"zima\""));
    assert!(packed.server_toml.contains("media_video = true"));
    assert!(packed.server_toml.contains("photos = true"));
    assert!(packed.server_toml.contains("ch-zurich"));
    assert!(packed.server_toml.contains("nl-amsterdam"));
    // Secrets must not appear in plaintext inside sealed bundle.
    assert!(!packed.bundle_bytes.windows(18).any(|w| w == b"CH_ZURICH_PRIV_KEY"));
    assert!(!packed.bundle_bytes.windows(12).any(|w| w == b"SECRETZIMAS3"));

    // Restore on a fresh target using only the 24-word BIP-39 phrase.
    let recovered_key = parse_phrase(&phrase).expect("parse phrase");
    let dst = TempDir::new().unwrap();
    let (_, report) =
        restore_bundle(&packed.bundle_bytes, &recovered_key, dst.path(), false).expect("restore zima");
    assert_eq!(report.host_name, "zima");
    assert_eq!(report.total_slots, packed.slot_count);
    assert!(report.shibari_knots_verified >= 9);

    assert!(dst.path().join("system/server.toml").exists());
    assert!(dst.path().join("system/server/wg/ch-zurich.conf").exists());
    assert!(dst.path().join("system/server/wg/nl-amsterdam.conf").exists());
    assert!(dst.path().join("system/server/arr/sonarr.json").exists());
    assert!(dst.path().join("system/server/photos/immich_albums.json").exists());
    assert!(dst.path().join("system/server/media/jellyfin_watch_scrobble.json").exists());
    assert!(dst.path().join("system/server/radicle/zima.key").exists());
}

#[test]
fn scan_mock_narwal_host_and_round_trip_pack_seal_restore() {
    let src = TempDir::new().unwrap();
    populate_mock_narwal(src.path());

    let inv = scan_host(HostProfile::Narwal, src.path()).expect("scan narwal");
    assert_eq!(inv.host, HostProfile::Narwal);
    assert_eq!(inv.caddy_sites.len(), 2);
    assert_eq!(inv.caddy_sites[0].tls_email.as_deref(), Some("ops@narwal.local"));
    let ag = inv.adguard.as_ref().unwrap();
    assert_eq!(ag.dns_port, Some(53));
    assert_eq!(ag.http_port, Some(3000));
    assert_eq!(ag.upstreams.len(), 2);
    assert_eq!(ag.rewrites, vec![("zima.local".into(), "100.64.0.2".into())]);
    assert_eq!(ag.filter_count, 2);

    let hs = inv.headscale.as_ref().unwrap();
    assert_eq!(hs.base_domain.as_deref(), Some("tailnet.internal"));
    assert_eq!(hs.ip_prefixes.len(), 2);
    assert!(hs.acl_json.is_some());
    assert!(hs.node_key_pem.is_some());
    assert_eq!(hs.preauth_keys.len(), 2);
    assert_eq!(inv.wireguard_profiles.len(), 2);
    assert_eq!(inv.acme_accounts.len(), 1);
    assert_eq!(inv.tls_certs.len(), 1);

    let key = TrousseauKey::from_bytes([0x5A; 32]);
    let packed = pack_inventory(&inv, &key, [0x22; 16], 1_800_000_500).expect("pack narwal");
    assert!(packed.server_toml.contains("host = \"narwal\""));
    assert!(packed.server_toml.contains("ingress = true"));
    assert!(packed.server_toml.contains("dns = true"));
    assert!(packed.server_toml.contains("headscale = true"));

    let dst = TempDir::new().unwrap();
    let (_, report) = restore_bundle(&packed.bundle_bytes, &key, dst.path(), false).expect("restore narwal");
    assert_eq!(report.host_name, "narwal");
    assert!(dst.path().join("system/server.toml").exists());
    assert!(dst.path().join("system/server/headscale/acl.json").exists());
    assert!(dst.path().join("system/server/headscale/narwal.key").exists());
    assert!(dst.path().join("system/server/acme/letsencrypt.json").exists());
    assert!(dst.path().join("system/server/engines/dns_adguard.toml").exists());
}

#[test]
fn tampered_bundle_and_wrong_key_fail_restore_cleanly() {
    let src = TempDir::new().unwrap();
    populate_mock_narwal(src.path());
    let inv = scan_host(HostProfile::Narwal, src.path()).unwrap();

    let key = TrousseauKey::from_bytes([0x33; 32]);
    let wrong = TrousseauKey::from_bytes([0x44; 32]);
    let packed = pack_inventory(&inv, &key, [0x77; 16], 1_800_000_999).unwrap();

    let dst = TempDir::new().unwrap();
    assert!(restore_bundle(&packed.bundle_bytes, &wrong, dst.path(), false).is_err());
    assert!(!dst.path().join("system/server.toml").exists());

    let mut tampered = packed.bundle_bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    assert!(restore_bundle(&tampered, &key, dst.path(), false).is_err());
    assert!(!dst.path().join("system/server.toml").exists());
}

#[test]
fn report_shows_ram_savings_for_zima_and_narwal() {
    let zima_rep = render_report(HostProfile::Zima, None);
    assert!(zima_rep.contains("zima"));
    assert!(zima_rep.contains("Saved"));
    assert!(zima_rep.contains("Immich"));

    let src = TempDir::new().unwrap();
    populate_mock_narwal(src.path());
    let inv = scan_host(HostProfile::Narwal, src.path()).unwrap();
    let narwal_rep = render_report(HostProfile::Narwal, Some(&inv));
    assert!(narwal_rep.contains("narwal"));
    assert!(narwal_rep.contains("Headscale"));
    assert!(narwal_rep.contains("Scanned Inventory Summary"));
}

#[test]
fn cli_end_to_end_scan_pack_restore_report() {
    let bin = env!("CARGO_BIN_EXE_sex-migrate");
    let work = TempDir::new().unwrap();
    let mock_root = work.path().join("mock-zima");
    populate_mock_zima(&mock_root);

    let inv_path = work.path().join("zima.inv.json");
    let bundle_path = work.path().join("zima.trousseau");
    let key_path = work.path().join("zima.phrase");
    let restore_dir = work.path().join("restored");

    // 1. scan
    let st = Command::new(bin)
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            mock_root.to_str().unwrap(),
            "--out",
            inv_path.to_str().unwrap(),
        ])
        .status()
        .expect("run scan");
    assert!(st.success());
    assert!(inv_path.exists());

    // 2. pack
    let st = Command::new(bin)
        .args([
            "pack",
            "--inventory",
            inv_path.to_str().unwrap(),
            "--out",
            bundle_path.to_str().unwrap(),
            "--key-out",
            key_path.to_str().unwrap(),
        ])
        .status()
        .expect("run pack");
    assert!(st.success());
    assert!(bundle_path.exists());
    assert!(key_path.exists());

    // 3. restore --verify-only
    let st = Command::new(bin)
        .args([
            "restore",
            "--bundle",
            bundle_path.to_str().unwrap(),
            "--target",
            restore_dir.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
            "--verify-only",
        ])
        .status()
        .expect("run verify-only");
    assert!(st.success());
    assert!(!restore_dir.join("system/server.toml").exists());

    // 4. restore
    let st = Command::new(bin)
        .args([
            "restore",
            "--bundle",
            bundle_path.to_str().unwrap(),
            "--target",
            restore_dir.to_str().unwrap(),
            "--key-file",
            key_path.to_str().unwrap(),
        ])
        .status()
        .expect("run restore");
    assert!(st.success());
    assert!(restore_dir.join("system/server.toml").exists());
    assert!(restore_dir.join("system/server/wg/ch-zurich.conf").exists());

    // 5. report
    let out = Command::new(bin)
        .args(["report", "--host", "zima", "--inventory", inv_path.to_str().unwrap()])
        .output()
        .expect("run report");
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("SexOS Server Migration Report: zima"));
    assert!(stdout.contains("Scanned Inventory Summary"));
}
