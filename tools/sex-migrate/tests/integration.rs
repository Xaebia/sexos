// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end integration tests for `sex-migrate` (`zima` & `narwal` mock/snapshot scans,
//! pure-Rust SQLite Homarr extraction, round-trip pack -> seal -> restore, tamper detection,
//! redaction hygiene, and CLI subprocess execution).

use leeloo_trousseau::Key as TrousseauKey;
use sex_migrate::packer::{format_phrase, pack_inventory, parse_phrase, restore_bundle};
use sex_migrate::report::render_report;
use sex_migrate::scanner::{scan_host, scan_snapshot};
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

fn write_bytes(root: &Path, rel: &str, bytes: &[u8]) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, bytes).unwrap();
}

// Minimal pure-Rust SQLite3 builder for Homarr `db.sqlite` test fixtures
fn push_varint(out: &mut Vec<u8>, v: u64) {
    if v <= 0x7f {
        out.push(v as u8);
        return;
    }
    let mut bytes = Vec::new();
    let mut n = v;
    while n > 0 {
        bytes.push((n & 0x7f) as u8);
        n >>= 7;
    }
    bytes.reverse();
    for (i, b) in bytes.iter().enumerate() {
        if i + 1 < bytes.len() {
            out.push(b | 0x80);
        } else {
            out.push(*b);
        }
    }
}

enum ColVal<'a> {
    Text(&'a str),
    Int(i64),
    Blob(&'a [u8]),
}

fn encode_sqlite_record(cols: &[ColVal<'_>]) -> Vec<u8> {
    let mut hdr = Vec::new();
    let mut body = Vec::new();
    for c in cols {
        match c {
            ColVal::Text(s) => {
                push_varint(&mut hdr, (s.len() as u64) * 2 + 13);
                body.extend_from_slice(s.as_bytes());
            }
            ColVal::Int(0) => push_varint(&mut hdr, 8),
            ColVal::Int(1) => push_varint(&mut hdr, 9),
            ColVal::Int(v) => {
                push_varint(&mut hdr, 6);
                body.extend_from_slice(&v.to_be_bytes());
            }
            ColVal::Blob(b) => {
                push_varint(&mut hdr, (b.len() as u64) * 2 + 12);
                body.extend_from_slice(b);
            }
        }
    }
    let hdr_len = if hdr.len() + 1 <= 0x7f {
        hdr.len() + 1
    } else {
        hdr.len() + 2
    };
    let mut out = Vec::new();
    push_varint(&mut out, hdr_len as u64);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&body);
    out
}

fn build_leaf_page_inline(page: &mut [u8], hdr_off: usize, cells: &[(i64, Vec<u8>)]) {
    let mut cursor = page.len();
    let mut ptrs = Vec::with_capacity(cells.len());
    for (rowid, payload) in cells {
        let mut cell = Vec::new();
        push_varint(&mut cell, payload.len() as u64);
        push_varint(&mut cell, *rowid as u64);
        cell.extend_from_slice(payload);
        cursor -= cell.len();
        page[cursor..cursor + cell.len()].copy_from_slice(&cell);
        ptrs.push(cursor as u16);
    }
    page[hdr_off] = 0x0d;
    page[hdr_off + 3..hdr_off + 5].copy_from_slice(&(cells.len() as u16).to_be_bytes());
    page[hdr_off + 5..hdr_off + 7].copy_from_slice(&(cursor as u16).to_be_bytes());
    for (i, ptr) in ptrs.iter().enumerate() {
        let off = hdr_off + 8 + i * 2;
        page[off..off + 2].copy_from_slice(&ptr.to_be_bytes());
    }
}

fn build_homarr_sqlite_fixture(board_name: &str, css: &str, media_id: &str, media_name: &str, img_bytes: &[u8]) -> Vec<u8> {
    let ps = 4096usize;
    // Page 1: sqlite_schema, Page 2: board, Page 3: media (+ overflow pages 4..)
    let payload_media = encode_sqlite_record(&[
        ColVal::Text(media_id),
        ColVal::Text(media_name),
        ColVal::Blob(img_bytes),
        ColVal::Text("image/webp"),
        ColVal::Int(img_bytes.len() as i64),
    ]);
    let u = ps;
    let x = u - 35;
    let m = ((u - 12) * 32 / 255) - 23;
    let p = payload_media.len();
    let overflow_pages = if p > x {
        let k = m + ((p - m) % (u - 4));
        let inline_len = if k <= x { k } else { m };
        (p - inline_len).div_ceil(u - 4)
    } else {
        0
    };
    let mut db = vec![0u8; ps * (3 + overflow_pages)];
    db[0..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
    db[18] = 1;
    db[19] = 1;

    let s_board = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("board"),
        ColVal::Text("board"),
        ColVal::Int(2),
        ColVal::Text("CREATE TABLE board (id text, name text, page_title text, background_image_url text, custom_css text)"),
    ]);
    let s_media = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("media"),
        ColVal::Text("media"),
        ColVal::Int(3),
        ColVal::Text("CREATE TABLE media (id text, name text, content blob, content_type text, size integer)"),
    ]);
    build_leaf_page_inline(&mut db[0..ps], 100, &[(1, s_board), (2, s_media)]);

    let bg_url = format!("/api/user-medias/{media_id}");
    let row_board = encode_sqlite_record(&[
        ColVal::Text("board-1"),
        ColVal::Text(board_name),
        ColVal::Text(board_name),
        ColVal::Text(&bg_url),
        ColVal::Text(css),
    ]);
    build_leaf_page_inline(&mut db[ps..ps * 2], 0, &[(1, row_board)]);

    if p <= x {
        build_leaf_page_inline(&mut db[ps * 2..ps * 3], 0, &[(1, payload_media)]);
    } else {
        let k = m + ((p - m) % (u - 4));
        let inline_len = if k <= x { k } else { m };
        let mut cell = Vec::new();
        push_varint(&mut cell, p as u64);
        push_varint(&mut cell, 1);
        cell.extend_from_slice(&payload_media[..inline_len]);
        cell.extend_from_slice(&4u32.to_be_bytes());
        let page3 = &mut db[ps * 2..ps * 3];
        let c_start = ps - cell.len();
        page3[c_start..ps].copy_from_slice(&cell);
        page3[0] = 0x0d;
        page3[3..5].copy_from_slice(&1u16.to_be_bytes());
        page3[5..7].copy_from_slice(&(c_start as u16).to_be_bytes());
        page3[8..10].copy_from_slice(&(c_start as u16).to_be_bytes());

        let mut off = inline_len;
        for idx in 0..overflow_pages {
            let page_no = 4 + idx as u32;
            let next = if idx + 1 < overflow_pages { page_no + 1 } else { 0 };
            let start = (page_no as usize - 1) * ps;
            db[start..start + 4].copy_from_slice(&next.to_be_bytes());
            let chunk = (p - off).min(u - 4);
            db[start + 4..start + 4 + chunk].copy_from_slice(&payload_media[off..off + chunk]);
            off += chunk;
        }
    }
    db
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
    assert!(packed.server_toml.contains("hostname = \"zima\""));
    assert!(packed.server_toml.contains("profile = \"nas\""));
    assert!(packed.server_toml.contains("[engine.sex-media-srv]"));
    assert!(packed.server_toml.contains("[engine.sex-vault]"));
    assert!(packed.server_toml.contains("vpn_egress = \"ch-zurich\""));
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
    assert!(packed.server_toml.contains("hostname = \"narwal\""));
    assert!(packed.server_toml.contains("profile = \"vps\""));
    assert!(packed.server_toml.contains("[engine.sex-edge]"));
    assert!(packed.server_toml.contains("watch.narwal.local"));
    assert!(packed.server_toml.contains("photos.narwal.local"));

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
fn comprehensive_live_like_zima_and_narwal_snapshots_cover_all_formats_homarr_and_redaction() {
    // 1. Zima live-like snapshot tree (quadlet, container-*.service, Caddyfile.zima, Bazarr YAML,
    //    Seerr JSON, Gluetun + pf-sync, qBittorrent dedup, Jellyfin config/config/*.xml, Radicle keys/radicle,
    //    fstab/exports/smb.conf, sexos-runner@, Homarr Xaebia db.sqlite with overflow image blob)
    let zima_dir = TempDir::new().unwrap();
    let zr = zima_dir.path();
    write_file(
        zr,
        "etc/containers/systemd/adguard.container",
        "[Container]\nContainerName=adguard\nImage=docker.io/adguard/adguardhome:latest\nNetwork=headscale-net\nIP=10.89.0.52\nPublishPort=3000:80\n",
    );
    write_file(
        zr,
        "etc/systemd/system/container-navidrome.service",
        "[Service]\nExecStart=/usr/bin/podman run -d --name navidrome --network headscale-net -p 4533:4533\t-e ND_MUSICFOLDER=/music\t-e ND_PORT=4533\t-e ND_LISTENBRAINZ_ENABLED=true\t-e ND_LISTENBRAINZ_TOKEN=nd_tok_secret\tdocker.io/deluan/navidrome:latest\n",
    );
    write_file(
        zr,
        "etc/systemd/system/qui.service",
        "[Service]\nWorkingDirectory=/opt/qui\nExecStart=/opt/qui/qui serve --config-dir /opt/qui\n",
    );
    write_file(
        zr,
        "etc/systemd/system/radicle-node.service",
        "[Service]\nEnvironment=\"RAD_PASSPHRASE=rad-pass-secret\"\nExecStart=/root/.radicle/bin/radicle-node --listen 0.0.0.0:8776\n",
    );
    write_file(
        zr,
        "etc/caddy/Caddyfile.zima",
        "http://home.z.narwallagram.com {\n  reverse_proxy localhost:7575\n}\nhttp://watch.z.narwallagram.com {\n  reverse_proxy localhost:8097\n}\n",
    );
    write_file(
        zr,
        "etc/caddy/Caddyfile.zima.bak.20260607",
        "http://stale.z.narwallagram.com {\n  reverse_proxy localhost:9999\n}\n",
    );
    write_file(
        zr,
        "opt/media/bazarr/config/config.yaml",
        "auth:\n  apikey: bazarr-secret-key\ngeneral:\n  port: 6767\n  instance_name: Bazarr\n",
    );
    write_file(
        zr,
        "opt/media/seerr/settings.json",
        r#"{"main":{"apiKey":"seerr-secret-key","applicationTitle":"Seerr"}}"#,
    );
    write_file(
        zr,
        "opt/media/.env",
        "VPN_SERVICE_PROVIDER=private internet access\nVPN_TYPE=openvpn\nOPENVPN_PASSWORD=pia-secret-pw\nSERVER_REGIONS=CA Montreal\nVPN_PORT_FORWARDING=on\nHTTP_CONTROL_SERVER_ADDRESS=:8000\n",
    );
    write_file(zr, "opt/media/gluetun/piaportforward.json", r#"{"port":31922,"token":"pf-tok"}"#);
    write_file(zr, "opt/media/pf-sync.sh", "#!/bin/sh\necho sync\n");
    write_file(
        zr,
        "opt/media/qbittorrent/qBittorrent/qBittorrent.conf",
        "[Preferences]\nDownloads\\SavePath=/data/downloads/\nWebUI\\Port=8081\nWebUI\\Password_PBKDF2=qb-secret\n",
    );
    write_file(
        zr,
        "opt/media/qbittorrent/qBittorrent/config/qBittorrent.conf",
        "[Network]\nCookies=stub-only\n",
    );
    write_file(
        zr,
        "var/lib/jellyfin/config/config/system.xml",
        "<ServerConfiguration><ServerName>watch.narwallagram</ServerName></ServerConfiguration>",
    );
    write_file(
        zr,
        "var/lib/jellyfin/config/config/encoding.xml",
        "<EncodingOptions><HardwareAccelerationType>qsv</HardwareAccelerationType></EncodingOptions>",
    );
    write_file(zr, "opt/jellyfin-proxy/proxy.py", "# jellyfin proxy :8097\n");
    write_file(zr, "opt/TVPass.m3u", "#EXTM3U\n#EXTINF:-1,Test\nhttps://tvpass.org/live/test\n");
    write_file(zr, "srv/media/radicle/.radicle/keys/radicle", "-----BEGIN OPENSSH PRIVATE KEY-----\nSECRET\n");
    write_file(zr, "opt/qui/config.toml", "host = \"localhost\"\nport = 7476\nsessionSecret = \"qui-secret\"\n");
    write_file(zr, "etc/fstab", "/dev/sdc /srv/media btrfs defaults 0 0\n");
    write_file(zr, "etc/exports", "/srv/media 100.64.0.3(rw,sync,no_subtree_check,no_root_squash)\n");
    write_file(zr, "etc/samba/smb.conf", "[global]\nworkgroup = WORKGROUP\n");
    write_file(zr, "etc/cron.d/pf", "*/2 * * * * /opt/media/pf-sync.sh\n");

    let zima_img: Vec<u8> = (0..6000).map(|i| ((i * 29 + 3) % 251) as u8).collect();
    let zima_css = ".glass { backdrop-filter: blur(18px) saturate(140%); }";
    let zima_db = build_homarr_sqlite_fixture("Xaebia", zima_css, "be95ixfl21nvy90dubyxizsa", "homearr.webp", &zima_img);
    write_bytes(zr, "opt/homarr/db/db.sqlite", &zima_db);

    let inv_z = scan_snapshot(HostProfile::Zima, zr, true).expect("scan zima snapshot");
    assert!(inv_z.containers.iter().any(|c| c.name == "adguard"));
    assert!(inv_z.containers.iter().any(|c| c.name == "navidrome"));
    assert_eq!(inv_z.navidrome.as_ref().unwrap().port, Some(4533));
    assert_eq!(inv_z.caddy_sites.len(), 2); // backup skipped!
    assert_eq!(inv_z.qbittorrent.as_ref().unwrap().webui_port, Some(8081));
    assert_eq!(inv_z.arr_services.len(), 2); // bazarr + seerr
    assert_eq!(inv_z.jellyfin.as_ref().unwrap().hw_accel.as_deref(), Some("qsv"));
    assert!(!inv_z.iptv_credentials.is_empty());
    assert!(!inv_z.radicle_identities.is_empty());
    assert_eq!(inv_z.homarr_boards.len(), 1);
    assert_eq!(inv_z.homarr_boards[0].name, "Xaebia");
    assert_eq!(inv_z.homarr_media.len(), 1);
    assert_eq!(inv_z.storage.btrfs_mounts.len(), 1);

    let key = TrousseauKey::from_bytes([0x99; 32]);
    let packed_z = pack_inventory(&inv_z, &key, [0x44; 16], 1_800_001_000).expect("pack zima snapshot");
    let dst_z = TempDir::new().unwrap();
    let (_, rep_z) = restore_bundle(&packed_z.bundle_bytes, &key, dst_z.path(), false).expect("restore zima snapshot");
    assert!(rep_z.total_slots >= 15);
    assert_eq!(
        fs::read(dst_z.path().join("system/server/homarr/Xaebia.css")).unwrap(),
        zima_css.as_bytes()
    );
    assert_eq!(
        fs::read(dst_z.path().join("system/server/homarr/media/be95ixfl21nvy90dubyxizsa_homearr.webp")).unwrap(),
        zima_img
    );

    // 2. Narwal live-like snapshot tree (dual Headscale, Headplane, Jackett, Whisparr, Caddy @blocked + import + :8448,
    //    Caddy cert bundles ignoring .lock, RustDesk, XMeta, Collabora, guard.nft, timers, drift diagnostics)
    let narwal_dir = TempDir::new().unwrap();
    let nr = narwal_dir.path();
    write_file(
        nr,
        "opt/compose/media/compose.yaml",
        "services:\n  gluetun:\n    image: qmcgaw/gluetun:latest\n    cap_add:\n      - NET_ADMIN\n    devices:\n      - /dev/net/tun:/dev/net/tun\n    volumes:\n      - /opt/compose/media/gluetun:/gluetun\n  whisparr:\n    image: ghcr.io/hotio/whisparr:v3\n    mem_limit: 512m\n    ports:\n      - \"${WHISPARR_PORT}:6969\"\n",
    );
    write_file(
        nr,
        "opt/compose/media/.env",
        "WHISPARR_PORT=6969\nVPN_SERVICE_PROVIDER=private internet access\nOPENVPN_PASSWORD=pia-narwal-pw\nSERVER_REGIONS=CA Toronto\n",
    );
    write_file(nr, "opt/media/vpn-widget.py", "# vpn widget\n");
    write_file(nr, "opt/compose/media/jackett/Jackett/ServerConfig.json", r#"{"Port":9117,"APIKey":"jackett-secret"}"#);
    write_file(nr, "opt/compose/media/whisparr/config.xml", "<Config><Port>6969</Port><ApiKey>whisparr-secret</ApiKey></Config>");
    write_file(
        nr,
        "etc/headscale/config.yaml",
        "server_url: https://vpn.narwallagram.com\nlisten_addr: 0.0.0.0:8080\nderp:\n  server:\n    enabled: true\n    region_id: 999\n    stun_listen_addr: \"0.0.0.0:3478\"\ndns:\n  base_domain: net.narwallagram.com\n  split:\n    narwallagram.com: [100.64.0.3]\n  extra_records:\n    - name: home.narwallagram.com\n      value: 100.64.0.3\n",
    );
    write_file(nr, "etc/headscale/acl.hujson", "{\"acls\":[{\"action\":\"accept\",\"src\":[\"*\"],\"dst\":[\"*:*\"]}]}");
    write_file(nr, "var/lib/headscale/noise_private.key", "priv-noise-primary");
    write_file(nr, "var/lib/headscale/derp_server_private.key", "priv-derp-primary");
    write_file(
        nr,
        "etc/headscale-sexos/config.yaml",
        "server_url: https://sexos-vpn.narwallagram.com\nlisten_addr: 10.89.0.1:8088\ndns:\n  base_domain: sexos-net.narwallagram.com\n",
    );
    write_file(nr, "var/lib/headscale-sexos/noise.key", "priv-noise-sexos");
    write_file(nr, "etc/headplane/config.yaml", "server:\n  cookie_secret: hp-secret\nheadscale:\n  api_key: hskey-deadbeef1234\nintegration:\n  agent:\n    pre_authkey: \"rawPreAuthNoHskey_9911\"\n");
    write_file(
        nr,
        "root/dograh/podman-compose.yaml",
        "services:\n  api:\n    image: dograh-api:latest\n    environment:\n      - REDIS_URL=redis://:secretpw@redis:6379/0\n      - DATABASE_URL=postgres://dograh:dbsecret@postgres:5432/dograh\n      - MINIO_ACCESS_KEY=minioaccesssecret\n      - POSTHOG_KEY=phc_posthogsecret\n      - AUTH=dograhauthsecret\n      - PAT=dograhpatsecret\n",
    );
    write_file(nr, "opt/xmeta/coturn/turnserver.conf", "listening-port=3478\nstatic-auth-secret=turnsecretpw\nuser=alice:turnUserPw_9911\nuser = bob:turnSpacePw_9911\n");
    write_file(nr, "opt/rustdesk/.config/rustdesk/RustDesk.toml", "relay-server = \"rd.narwallagram.com\"\nkey = \"rdtomlsecret\"\n");
    write_file(nr, "opt/media/pf-sync.sh", "#!/bin/sh\nQB_PASS=pfsyncsecret\n");
    write_file(nr, "opt/TVPass.m3u", "#EXTM3U\nhttps://iptvuser:iptvpass@tvpass.org/live/1?token=iptvtoksecret\n");
    write_file(
        nr,
        "etc/caddy/Caddyfile",
        "{\n  servers {\n    protocols h1 h2\n  }\n}\nhome.narwallagram.com {\n  @blocked not remote_ip 100.64.0.0/10\n  handle @blocked {\n    respond 403\n  }\n  reverse_proxy homarr-proxy:61210\n}\nrequests.z.narwallagram.com {\n  reverse_proxy 172.39.0.7:5055\n}\nimport /config/xmeta.caddy\n",
    );
    write_file(
        nr,
        "etc/caddy/config/xmeta.caddy",
        "matrix.xirtus.com, matrix.xirtus.com:8448 {\n  reverse_proxy /_matrix/* xmeta-synapse:8008\n}\n",
    );
    write_file(nr, "var/lib/caddy/caddy/certificates/acme-v02/home.narwallagram.com/home.narwallagram.com.crt", "CERT-DATA");
    write_file(nr, "var/lib/caddy/caddy/certificates/acme-v02/home.narwallagram.com/home.narwallagram.com.key", "KEY-SECRET-DATA");
    write_file(nr, "var/lib/caddy/caddy/locks/cert.lock", "LOCK");
    write_file(nr, "opt/rustdesk/compose.yaml", "services:\n  hbbs:\n    image: rustdesk/rustdesk-server:latest\n    ports:\n      - \"21115:21115\"\n");
    write_file(nr, "opt/rustdesk/id_ed25519", "rustdesk-priv-secret");
    write_file(nr, "opt/rustdesk/id_ed25519.pub", "rustdesk-pub-ok");
    write_file(nr, "opt/xmeta/deploy/narwal/docker-compose.yml", "services:\n  xmeta-synapse:\n    image: matrixdotorg/synapse:latest\n  xmeta-private-passage:\n    image: xmeta/private-passage:latest\n    environment:\n      - PASSPORT_CHECK_URL=https://passport.xirtus.com/check\n");
    write_file(nr, "opt/xmeta/runtime/mas/config.yaml", "secrets:\n  encryption: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n");
    write_file(nr, "etc/systemd/system/container-collabora.service", "[Service]\nExecStart=/usr/bin/podman run -d --name collabora -e aliasgroup1=https://cloud.narwallagram.com:443 -e password=collaborasecret -e extra_params=\"--o:admin_console.password=collabAdminPw_9911 --o:ssl.enable=false\" docker.io/collabora/code:latest\n");
    write_file(nr, "etc/systemd/system/narwal-autoheal.timer", "[Timer]\nOnUnitActiveSec=5min\n");
    write_file(nr, "etc/narwal/guard.nft", "table inet narwal_guard {\n}\n");
    write_file(nr, "etc/fstab", "100.64.0.6:/srv/media /srv/media/zima nfs soft,nfsvers=3 0 0\n");
    write_file(nr, "etc/cron.d/nextcloud", "*/1 * * * * root podman exec nextcloud php -f /var/www/html/cron.php\n*/10 * * * * API_KEY=cronEnvKey_9911 /usr/local/bin/sync\n0 1 * * * JAVA_OPTS=\"-Dadmin.password=cronQuotedJavaPw_9911 -Xmx1g\" /usr/bin/java -jar a.jar\n0 2 * * * JAVA_OPTS=-Dadmin.password=cronUnquotedJavaPw_9911 /usr/bin/java -jar b.jar\n0 3 * * * /usr/bin/curl -H \"Authorization: Bearer cronBearer_9911\" https://example.com\n");

    let mut inv_n = scan_snapshot(HostProfile::Narwal, nr, true).expect("scan narwal snapshot");
    assert_eq!(inv_n.headscales.len(), 2);
    assert_eq!(inv_n.headscales[0].derp_region_id, Some(999));
    assert_eq!(inv_n.headscales[0].stun_port, Some(3478));
    assert_eq!(inv_n.headscales[0].extra_records.len(), 1);
    assert!(inv_n.arr_services.iter().any(|a| a.app == "jackett"));
    assert!(inv_n.arr_services.iter().any(|a| a.app == "whisparr"));
    assert!(inv_n.rustdesk.is_some());
    assert!(inv_n.xmeta.is_some());
    assert!(inv_n.xmeta.as_ref().unwrap().coturn_conf.is_some());
    assert!(inv_n.collabora.is_some());
    assert!(inv_n.firewall.is_some());
    assert!(inv_n.diagnostics.iter().any(|d| d.contains("/opt/compose/media")));
    assert!(inv_n.diagnostics.iter().any(|d| d.contains("nfsvers=3")));
    assert!(inv_n.diagnostics.iter().any(|d| d.contains("requests.z.narwallagram.com")));

    let packed_n = pack_inventory(&inv_n, &key, [0x77; 16], 1_800_002_000).expect("pack narwal snapshot");
    assert!(packed_n.server_toml.contains("[engine.sex-comms]"));
    assert!(packed_n.server_toml.contains("enabled = true"));
    assert!(packed_n.server_toml.contains("matrix.xirtus.com:8448"));

    let dst_n = TempDir::new().unwrap();
    let (_, rep_n) = restore_bundle(&packed_n.bundle_bytes, &key, dst_n.path(), false).expect("restore narwal snapshot");
    assert!(rep_n.total_slots >= 20);
    assert!(dst_n.path().join("system/server/headscale/headscale-sexos.inst.json").exists());
    assert!(dst_n.path().join("system/server/rustdesk/rustdesk_relay.json").exists());
    assert!(dst_n.path().join("system/server/comms/xmeta_matrix.json").exists());

    // Redaction check: zero raw secrets remain after redact_secrets()
    inv_n.redact_secrets();
    let redacted_json = serde_json::to_string_pretty(&inv_n).unwrap();
    assert!(!redacted_json.contains("pia-narwal-pw"));
    assert!(!redacted_json.contains("jackett-secret"));
    assert!(!redacted_json.contains("whisparr-secret"));
    assert!(!redacted_json.contains("priv-noise-primary"));
    assert!(!redacted_json.contains("rustdesk-priv-secret"));
    assert!(!redacted_json.contains("0123456789abcdef0123456789abcdef"));
    assert!(redacted_json.contains("https://passport.xirtus.com/check"));
    assert!(!redacted_json.contains("hp-secret"));
    assert!(!redacted_json.contains("hskey-"));
    assert!(!redacted_json.contains("secretpw"));
    assert!(!redacted_json.contains("dbsecret"));
    assert!(!redacted_json.contains("minioaccesssecret"));
    assert!(!redacted_json.contains("phc_posthogsecret"));
    assert!(!redacted_json.contains("dograhauthsecret"));
    assert!(!redacted_json.contains("dograhpatsecret"));
    assert!(!redacted_json.contains("turnsecretpw"));
    assert!(!redacted_json.contains("turnUserPw_9911"));
    assert!(!redacted_json.contains("turnSpacePw_9911"));
    assert!(!redacted_json.contains("rawPreAuthNoHskey_9911"));
    assert!(!redacted_json.contains("cronEnvKey_9911"));
    assert!(!redacted_json.contains("cronQuotedJavaPw_9911"));
    assert!(!redacted_json.contains("cronUnquotedJavaPw_9911"));
    assert!(!redacted_json.contains("cronBearer_9911"));
    assert!(redacted_json.contains("-Xmx1g"));
    assert!(!redacted_json.contains("collabAdminPw_9911"));
    assert!(redacted_json.contains("--o:ssl.enable=false"));
    assert!(!redacted_json.contains("rdtomlsecret"));
    assert!(!redacted_json.contains("collaborasecret"));
    assert!(!redacted_json.contains("pfsyncsecret"));
    assert!(!redacted_json.contains("iptvpass"));
    assert!(!redacted_json.contains("iptvtoksecret"));
    assert!(redacted_json.contains("<REDACTED>"));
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
    let bundle_path = work.path().join("out/zima.trousseau");
    let key_path = work.path().join("keys/nested/zima.phrase");
    let toml_path = work.path().join("cfg/nested/server.toml");
    let restore_dir = work.path().join("restored");

    // 1. scan
    let st = Command::new(bin)
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            mock_root.to_str().unwrap(),
            "--redact",
            "--out",
            inv_path.to_str().unwrap(),
        ])
        .status()
        .expect("run scan");
    assert!(st.success());
    assert!(inv_path.exists());
    let inv_text = fs::read_to_string(&inv_path).unwrap();
    assert!(!inv_text.contains("sonarr-secret-key-123"));

    // 2. pack (including nested non-existent parent dirs for --out, --key-out, --server-toml)
    let st = Command::new(bin)
        .args([
            "pack",
            "--inventory",
            inv_path.to_str().unwrap(),
            "--out",
            bundle_path.to_str().unwrap(),
            "--key-out",
            key_path.to_str().unwrap(),
            "--server-toml",
            toml_path.to_str().unwrap(),
        ])
        .status()
        .expect("run pack");
    assert!(st.success());
    assert!(bundle_path.exists());
    assert!(key_path.exists());
    assert!(toml_path.exists());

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

#[test]
fn cli_binary_32_byte_raw_key_file_pack_and_restore() {
    let bin = env!("CARGO_BIN_EXE_sex-migrate");
    let work = TempDir::new().unwrap();
    let mock_root = work.path().join("mock-zima");
    populate_mock_zima(&mock_root);

    let inv_path = work.path().join("zima.inv.json");
    let bundle_path = work.path().join("zima.trousseau");
    let raw_key_path = work.path().join("raw.key");
    let wrong_key_path = work.path().join("wrong.key");
    let toml_path = work.path().join("server.toml");
    let restore_dir = work.path().join("restored");

    // Non-UTF-8 32-byte key (0xFF, 0x80, 0x00, ...)
    let mut raw_key = [0u8; 32];
    for (idx, b) in raw_key.iter_mut().enumerate() {
        *b = (0xFFusize.wrapping_sub(idx * 7)) as u8;
    }
    raw_key[0] = 0xFF;
    raw_key[1] = 0x80;
    fs::write(&raw_key_path, raw_key).unwrap();
    fs::write(&wrong_key_path, [0xFEu8; 32]).unwrap();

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

    let st = Command::new(bin)
        .args([
            "pack",
            "--inventory",
            inv_path.to_str().unwrap(),
            "--out",
            bundle_path.to_str().unwrap(),
            "--key-file",
            raw_key_path.to_str().unwrap(),
            "--server-toml",
            toml_path.to_str().unwrap(),
        ])
        .status()
        .expect("run pack with binary 32-byte key-file");
    assert!(st.success());

    let st = Command::new(bin)
        .args([
            "restore",
            "--bundle",
            bundle_path.to_str().unwrap(),
            "--target",
            restore_dir.to_str().unwrap(),
            "--key-file",
            raw_key_path.to_str().unwrap(),
            "--verify-only",
        ])
        .status()
        .expect("run verify-only with binary 32-byte key-file");
    assert!(st.success());

    let st = Command::new(bin)
        .args([
            "restore",
            "--bundle",
            bundle_path.to_str().unwrap(),
            "--target",
            restore_dir.to_str().unwrap(),
            "--key-file",
            wrong_key_path.to_str().unwrap(),
            "--verify-only",
        ])
        .status()
        .expect("run verify-only with wrong binary 32-byte key-file");
    assert!(!st.success());

    let st = Command::new(bin)
        .args([
            "restore",
            "--bundle",
            bundle_path.to_str().unwrap(),
            "--target",
            restore_dir.to_str().unwrap(),
            "--key-file",
            raw_key_path.to_str().unwrap(),
        ])
        .status()
        .expect("run restore with binary 32-byte key-file");
    assert!(st.success());
    assert!(restore_dir.join("system/server.toml").exists());
    assert!(restore_dir.join("system/server/wg/ch-zurich.conf").exists());
}

fn build_plural_homarr_sqlite_fixture(
    board_name: &str,
    css: &str,
    media_id: &str,
    media_name: &str,
    img_bytes: &[u8],
) -> Vec<u8> {
    let ps = 4096usize;
    let payload_media = encode_sqlite_record(&[
        ColVal::Text(media_id),
        ColVal::Text(media_name),
        ColVal::Blob(img_bytes),
        ColVal::Text("image/webp"),
        ColVal::Int(img_bytes.len() as i64),
    ]);
    let mut db = vec![0u8; ps * 5];
    db[0..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
    db[18] = 1;
    db[19] = 1;

    let s_boards = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("boards"),
        ColVal::Text("boards"),
        ColVal::Int(2),
        ColVal::Text("CREATE TABLE boards (id text, name text, page_title text, background_image_url text, custom_css text)"),
    ]);
    let s_medias = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("medias"),
        ColVal::Text("medias"),
        ColVal::Int(3),
        ColVal::Text("CREATE TABLE medias (id text, name text, content blob, content_type text, size integer)"),
    ]);
    let s_apps = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("apps"),
        ColVal::Text("apps"),
        ColVal::Int(4),
        ColVal::Text("CREATE TABLE apps (id text, name text, description text, icon_url text, href text)"),
    ]);
    let s_items = encode_sqlite_record(&[
        ColVal::Text("table"),
        ColVal::Text("items"),
        ColVal::Text("items"),
        ColVal::Int(5),
        ColVal::Text("CREATE TABLE items (id text, board_id text, kind text, options text)"),
    ]);
    build_leaf_page_inline(
        &mut db[0..ps],
        100,
        &[(1, s_boards), (2, s_medias), (3, s_apps), (4, s_items)],
    );

    let bg_url = format!("/api/user-medias/{media_id}");
    let row_board = encode_sqlite_record(&[
        ColVal::Text("board-plural-1"),
        ColVal::Text(board_name),
        ColVal::Text(board_name),
        ColVal::Text(&bg_url),
        ColVal::Text(css),
    ]);
    build_leaf_page_inline(&mut db[ps..ps * 2], 0, &[(1, row_board)]);
    build_leaf_page_inline(&mut db[ps * 2..ps * 3], 0, &[(1, payload_media)]);

    let row_app = encode_sqlite_record(&[
        ColVal::Text("app-1"),
        ColVal::Text("Jellyfin"),
        ColVal::Text("Media"),
        ColVal::Text("/icons/jellyfin.png"),
        ColVal::Text("https://watch.z.narwallagram.com"),
    ]);
    build_leaf_page_inline(&mut db[ps * 3..ps * 4], 0, &[(1, row_app)]);

    let row_item = encode_sqlite_record(&[
        ColVal::Text("item-1"),
        ColVal::Text("board-plural-1"),
        ColVal::Text("clock"),
        ColVal::Text("{\"is24Hour\":true}"),
    ]);
    build_leaf_page_inline(&mut db[ps * 4..ps * 5], 0, &[(1, row_item)]);
    db
}

#[test]
fn scan_supports_plural_homarr_tables_and_records_source_file() {
    let dir = TempDir::new().unwrap();
    let db = build_plural_homarr_sqlite_fixture(
        "Narwallagram",
        ".glass { backdrop-filter: blur(18px); }",
        "media-plural-1",
        "bg.webp",
        b"RIFFxxxxWEBP",
    );
    write_bytes(dir.path(), "opt/homarr/db/db.sqlite", &db);

    let inv = scan_host(HostProfile::Narwal, dir.path()).expect("scan plural homarr db");
    assert_eq!(inv.homarr_boards.len(), 1);
    assert_eq!(inv.homarr_boards[0].name, "Narwallagram");
    assert_eq!(
        inv.homarr_boards[0].source_file.as_deref(),
        Some("opt/homarr/db/db.sqlite")
    );
    assert_eq!(inv.homarr_boards[0].apps.len(), 1);
    assert_eq!(inv.homarr_boards[0].apps[0].name, "Jellyfin");
    assert_eq!(inv.homarr_boards[0].items.len(), 1);
    assert_eq!(inv.homarr_media.len(), 1);
    assert_eq!(inv.homarr_media[0].name, "bg.webp");
}

#[test]
fn cli_refuses_writing_secrets_inside_git_repo_and_worktree() {
    let bin = env!("CARGO_BIN_EXE_sex-migrate");
    let work = TempDir::new().unwrap();
    let mock_root = work.path().join("mock-zima");
    populate_mock_zima(&mock_root);

    let safe_tmp = work.path().join("safe_out");
    fs::create_dir_all(&safe_tmp).unwrap();
    let safe_inv = safe_tmp.join("zima.inv.json");
    let safe_bundle = safe_tmp.join("zima.trousseau");
    let safe_key = safe_tmp.join("zima.phrase");
    let safe_toml = safe_tmp.join("server.toml");

    // Prepare valid safe inventory + bundle outside any .git repo
    assert!(Command::new(bin)
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            mock_root.to_str().unwrap(),
            "--out",
            safe_inv.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args([
            "pack",
            "--inventory",
            safe_inv.to_str().unwrap(),
            "--out",
            safe_bundle.to_str().unwrap(),
            "--key-out",
            safe_key.to_str().unwrap(),
            "--server-toml",
            safe_toml.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());

    // Fake public repo + git worktree (.git regular file)
    let pub_repo = work.path().join("public-sexos");
    fs::create_dir_all(pub_repo.join(".git/worktrees/wt1")).unwrap();
    fs::write(
        pub_repo.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://github.com/Xaebia/sexos.git\n",
    )
    .unwrap();
    fs::write(pub_repo.join(".git/worktrees/wt1/commondir"), "../..\n").unwrap();

    let wt_dir = work.path().join("wt-checkout");
    fs::create_dir_all(&wt_dir).unwrap();
    fs::write(
        wt_dir.join(".git"),
        format!("gitdir: {}\n", pub_repo.join(".git/worktrees/wt1").display()),
    )
    .unwrap();

    for repo_dir in [&pub_repo, &wt_dir] {
        // 1. Unredacted scan --out inside repo must fail without creating file
        let out_unredacted = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "scan",
                "--host",
                "zima",
                "--root",
                mock_root.to_str().unwrap(),
                "--out",
                "./inv.json",
            ])
            .output()
            .unwrap();
        assert!(!out_unredacted.status.success());
        let stderr = String::from_utf8_lossy(&out_unredacted.stderr);
        assert!(stderr.contains("sexosdotfiles"), "stderr={stderr}");
        assert!(stderr.contains("STROUS01"), "stderr={stderr}");
        assert!(!repo_dir.join("inv.json").exists());

        // 2. Redacted scan --redact --out inside repo succeeds
        let out_redacted = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "scan",
                "--host",
                "zima",
                "--root",
                mock_root.to_str().unwrap(),
                "--redact",
                "--out",
                "./inv.redacted.json",
            ])
            .output()
            .unwrap();
        assert!(out_redacted.status.success());
        assert!(repo_dir.join("inv.redacted.json").exists());

        // 3. pack --out inside repo fails without creating bundle or server.toml
        let out_pack = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "pack",
                "--inventory",
                safe_inv.to_str().unwrap(),
                "--out",
                "./zima.trousseau",
            ])
            .output()
            .unwrap();
        assert!(!out_pack.status.success());
        assert!(!repo_dir.join("zima.trousseau").exists());
        assert!(!repo_dir.join("server.toml").exists());

        // 4. Atomic pre-flight: pack --out <safe> --key-out ./zima.key fails without creating either
        let safe_partial_bundle = safe_tmp.join("atomic_check.trousseau");
        let _ = fs::remove_file(&safe_partial_bundle);
        let out_pack_key = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "pack",
                "--inventory",
                safe_inv.to_str().unwrap(),
                "--out",
                safe_partial_bundle.to_str().unwrap(),
                "--server-toml",
                safe_tmp.join("atomic_server.toml").to_str().unwrap(),
                "--key-out",
                "./zima.key",
            ])
            .output()
            .unwrap();
        assert!(!out_pack_key.status.success());
        assert!(!safe_partial_bundle.exists());
        assert!(!repo_dir.join("zima.key").exists());

        // 5. restore --target inside repo fails without --verify-only
        let out_restore = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "restore",
                "--bundle",
                safe_bundle.to_str().unwrap(),
                "--target",
                "./restored",
                "--key-file",
                safe_key.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(!out_restore.status.success());
        assert!(!repo_dir.join("restored").exists());

        // 6. restore --verify-only inside repo succeeds without writing
        let out_verify = Command::new(bin)
            .current_dir(repo_dir)
            .args([
                "restore",
                "--bundle",
                safe_bundle.to_str().unwrap(),
                "--target",
                "./unused",
                "--key-file",
                safe_key.to_str().unwrap(),
                "--verify-only",
            ])
            .output()
            .unwrap();
        assert!(out_verify.status.success());
        assert!(!repo_dir.join("unused").exists());
    }

    // 7. Private sexosdotfiles repo allows pack --out & --key-out
    let dotfiles = work.path().join("sexosdotfiles");
    fs::create_dir_all(dotfiles.join(".git")).unwrap();
    fs::write(
        dotfiles.join(".git/config"),
        "[remote \"origin\"]\n\turl = git@github.com:Xaebia/sexosdotfiles.git\n",
    )
    .unwrap();
    let out_dotfiles = Command::new(bin)
        .current_dir(&dotfiles)
        .args([
            "pack",
            "--inventory",
            safe_inv.to_str().unwrap(),
            "--out",
            "./zima.trousseau",
            "--key-out",
            "./zima.key",
        ])
        .output()
        .unwrap();
    assert!(
        out_dotfiles.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out_dotfiles.stderr)
    );
    assert!(dotfiles.join("zima.trousseau").exists());
    assert!(dotfiles.join("server.toml").exists());
    assert!(dotfiles.join("zima.key").exists());
}

#[test]
fn cli_refuses_tmpdir_bypass_and_symlink_dotdot_traversal_inside_git_repo() {
    let bin = env!("CARGO_BIN_EXE_sex-migrate");
    let work = TempDir::new().unwrap();
    let mock_root = work.path().join("mock-zima");
    populate_mock_zima(&mock_root);

    let pub_repo = work.path().join("public-sexos");
    let repo_sub = pub_repo.join("sub");
    fs::create_dir_all(pub_repo.join(".git")).unwrap();
    fs::create_dir_all(&repo_sub).unwrap();
    fs::write(
        pub_repo.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://github.com/Xaebia/sexos.git\n",
    )
    .unwrap();

    // 1. TMPDIR=. inside git repo must NOT bypass guard_repo_output()
    let out_dot = Command::new(bin)
        .current_dir(&pub_repo)
        .env("TMPDIR", ".")
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            mock_root.to_str().unwrap(),
            "--out",
            "./leaked_tmpdir_dot.inv.json",
        ])
        .output()
        .unwrap();
    assert!(
        !out_dot.status.success(),
        "TMPDIR=. unexpectedly exited 0: stdout={}",
        String::from_utf8_lossy(&out_dot.stdout)
    );
    assert!(!pub_repo.join("leaked_tmpdir_dot.inv.json").exists());

    // 2. TMPDIR=<repo>/sub inside git repo must NOT bypass guard_repo_output()
    let out_sub = Command::new(bin)
        .current_dir(&pub_repo)
        .env("TMPDIR", &repo_sub)
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            mock_root.to_str().unwrap(),
            "--out",
            repo_sub.join("leaked_tmpdir_sub.inv.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !out_sub.status.success(),
        "TMPDIR=<repo>/sub unexpectedly exited 0: stdout={}",
        String::from_utf8_lossy(&out_sub.stdout)
    );
    assert!(!repo_sub.join("leaked_tmpdir_sub.inv.json").exists());

    // 3. Symlink to <repo>/sub followed by `/../leaked.inv.json` must resolve symlink BEFORE `..`
    #[cfg(unix)]
    {
        let escape_link = work.path().join("escape_link");
        std::os::unix::fs::symlink(&repo_sub, &escape_link).unwrap();
        let traversal_out = escape_link.join("../leaked.inv.json");
        let out_sym = Command::new(bin)
            .args([
                "scan",
                "--host",
                "zima",
                "--root",
                mock_root.to_str().unwrap(),
                "--out",
                traversal_out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !out_sym.status.success(),
            "symlink + `..` traversal unexpectedly exited 0: stderr={}",
            String::from_utf8_lossy(&out_sym.stderr)
        );
        assert!(!pub_repo.join("leaked.inv.json").exists());
    }
}

#[test]
fn tier5_redact_blocks_wg_psk_systemd_multikv_oauth_query_quoted_auth_and_storage() {
    let tmp = TempDir::new().unwrap();
    write_file(
        tmp.path(),
        "etc/wireguard/wg0.conf",
        "[Interface]\nPrivateKey = WG_PRIV_1\n[Peer]\nPresharedKey = WG_PSK_2\n",
    );
    write_file(
        tmp.path(),
        "etc/systemd/system/app.service",
        "[Service]\nExecStart=/usr/bin/app --mode=prod -e DB_PASS=SD_DB_3 -e PAT=SD_PAT_4 -e AUTH=SD_AUTH_5 -e ENCRYPTION=SD_ENC_6\n",
    );
    write_file(
        tmp.path(),
        "etc/cron.d/sync",
        "*/5 * * * * root curl \"https://api.example.com/hook?access_token=CRON_AT_7&client_secret=CRON_CS_8\"\n",
    );
    write_file(
        tmp.path(),
        "opt/sys-monitor/proxy.py",
        "HEADERS = {\"Authorization\": \"Basic QWRtaW46U2VjcmV0QnlwYXNzOQ==\"}\nH2 = \"Authorization: Bearer \\\"QUOTED_BEARER_9\\\"\"\n",
    );
    write_file(
        tmp.path(),
        "etc/fstab",
        "//nas/share /mnt/cifs cifs username=alice,password=FSTAB_PW_10 0 0\n",
    );
    write_file(
        tmp.path(),
        "etc/samba/smb.conf",
        "[global]\nldap password = SMB_PW_11\n",
    );

    let mut inv = scan_host(HostProfile::Narwal, tmp.path()).unwrap();
    inv.redact_secrets();
    let json = serde_json::to_string(&inv).unwrap();
    for secret in [
        "WG_PRIV_1",
        "WG_PSK_2",
        "SD_DB_3",
        "SD_PAT_4",
        "SD_AUTH_5",
        "SD_ENC_6",
        "CRON_AT_7",
        "CRON_CS_8",
        "QWRtaW46U2VjcmV0QnlwYXNzOQ==",
        "QUOTED_BEARER_9",
        "FSTAB_PW_10",
        "SMB_PW_11",
    ] {
        assert!(
            !json.contains(secret),
            "secret leaked after redact_secrets(): {secret}"
        );
    }
}

#[test]
fn tier5_caddyfile_import_cycle_and_edges_do_not_crash_or_truncate() {
    let tmp = TempDir::new().unwrap();
    write_file(
        tmp.path(),
        "etc/caddy/Caddyfile",
        "import /\nimport /config/a.caddy\nempty.example.com {}\nfrag.example.com {\n  redir https://example.com/#section 302\n}\ninline.example.com { respond \"ok\" 200 }\n",
    );
    write_file(
        tmp.path(),
        "etc/caddy/config/a.caddy",
        "import /config/b.caddy\n",
    );
    write_file(
        tmp.path(),
        "etc/caddy/config/b.caddy",
        "import /config/a.caddy\n",
    );
    write_file(
        tmp.path(),
        "etc/a_first.conf",
        "not_a_caddyfile {\n  reverse_proxy 127.0.0.1:9\n}\n",
    );

    let inv = scan_host(HostProfile::Narwal, tmp.path()).expect("caddy import cycle must not crash");
    let frag = inv
        .caddy_sites
        .iter()
        .find(|s| s.host == "frag.example.com")
        .unwrap();
    assert_eq!(frag.upstreams, vec!["https://example.com/#section"]);
    assert!(inv.caddy_sites.iter().any(|s| s.host == "inline.example.com"));
    assert!(inv.caddy_sites.iter().any(|s| s.host == "empty.example.com"));
    assert!(!inv.caddy_sites.iter().any(|s| s.host == "not_a_caddyfile"));
}

#[test]
fn tier5_sqlite_absurd_varint_payload_len_returns_err_without_oom_abort() {
    let ps = 4096usize;
    let mut db = vec![0u8; ps * 2];
    db[0..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
    db[18] = 1;
    db[19] = 1;
    let cell_off = 200usize;
    // 9-byte varint for i64::MAX (0x7FFF_FFFF_FFFF_FFFF)
    let mut cell = vec![0xBF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
    cell.resize(610, 0);
    db[cell_off..cell_off + cell.len()].copy_from_slice(&cell);
    db[100] = 0x0d;
    db[103..105].copy_from_slice(&1u16.to_be_bytes());
    db[108..110].copy_from_slice(&(cell_off as u16).to_be_bytes());

    let res = sex_migrate::sqlite::SqliteDb::from_bytes(db);
    assert!(
        res.is_err(),
        "corrupt i64::MAX payload_len must return Err, not abort on OOM"
    );
}

#[test]
fn tier5_systemd_environment_and_fstab_mixed_tab_parsing() {
    let tmp = TempDir::new().unwrap();
    write_file(
        tmp.path(),
        "etc/sysconfig/app",
        "FROM_FILE_KEY=file_val_123\n",
    );
    write_file(
        tmp.path(),
        "etc/systemd/system/container-myapp.service",
        "[Service]\nEnvironment=UNIT_SECRET=unit_secret_val\nEnvironmentFile=-/etc/sysconfig/app\nExecStart=/usr/bin/podman run --name myapp -e UNIT_SECRET -e INLINE=ok ghcr.io/example/app:1\n",
    );
    write_file(
        tmp.path(),
        "etc/fstab",
        "/dev/sdc /srv/media btrfs\tdefaults 0 0\n",
    );

    let inv = scan_host(HostProfile::Zima, tmp.path()).unwrap();
    let app = inv
        .containers
        .iter()
        .find(|c| c.name == "myapp")
        .expect("myapp container");
    assert_eq!(app.env.get("INLINE").map(String::as_str), Some("ok"));
    assert_eq!(
        app.env.get("UNIT_SECRET").map(String::as_str),
        Some("unit_secret_val")
    );
    assert_eq!(
        app.env.get("FROM_FILE_KEY").map(String::as_str),
        Some("file_val_123")
    );
    assert_eq!(
        app.env.get("ENVIRONMENT_FILE").map(String::as_str),
        Some("/etc/sysconfig/app")
    );
    assert_eq!(inv.storage.btrfs_mounts.len(), 1);
}

#[test]
fn tier5_cli_eq_flag_and_hardlink_guard() {
    let bin = env!("CARGO_BIN_EXE_sex-migrate");
    let work = TempDir::new().unwrap();
    let mock_root = work.path().join("mock-zima");
    populate_mock_zima(&mock_root);

    let inv_path = work.path().join("zima.inv.json");
    let st = Command::new(bin)
        .args([
            "scan",
            "--host=zima",
            &format!("--root={}", mock_root.display()),
            &format!("--out={}", inv_path.display()),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "--flag=value scan must succeed");
    assert!(inv_path.exists());

    // Hardlink outside repo pointing to tracked file inside repo must be blocked by guard_repo_output.
    #[cfg(unix)]
    {
        let repo = work.path().join("repo");
        fs::create_dir_all(repo.join(".git")).unwrap();
        let tracked = repo.join("tracked.txt");
        fs::write(&tracked, "ORIG_TRACKED").unwrap();
        let hardlink = work.path().join("outside_hardlink.trousseau");
        fs::hard_link(&tracked, &hardlink).unwrap();

        let out_hl = Command::new(bin)
            .args([
                "pack",
                &format!("--inventory={}", inv_path.display()),
                &format!("--out={}", hardlink.display()),
            ])
            .output()
            .unwrap();
        assert!(
            !out_hl.status.success(),
            "hardlinked target must be rejected by guard_repo_output"
        );
        assert_eq!(fs::read_to_string(&tracked).unwrap(), "ORIG_TRACKED");
    }
}
