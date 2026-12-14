// SPDX-License-Identifier: GPL-3.0-only
//! Recursive config scanner for legacy Linux hosts (`zima` and `narwal`).

use crate::{
    AdGuardConfig, ArrServiceConfig, CaddySite, ContainerService, HeadscaleInventory, HostProfile,
    ImmichConfig, JellyfinConfig, MigrationInventory, NamedArtifact, NavidromeConfig,
    NextcloudConfig, QBittorrentConfig, WireGuardProfile,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Walk `root` deterministically and parse all recognized legacy server configs.
pub fn scan_host(host: HostProfile, root: &Path) -> Result<MigrationInventory, String> {
    if !root.exists() {
        return Err(format!("scan root {} does not exist", root.display()));
    }
    let mut inv = MigrationInventory::empty(host, root.display().to_string());
    let mut files = Vec::new();
    collect_files(root, &mut files)?;
    files.sort();
    inv.scanned_files = files.len();

    for path in files {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let lower_rel = rel.to_ascii_lowercase();
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let lower_name = file_name.to_ascii_lowercase();

        // Skip huge binary files (> 16 MiB) during config scanning.
        if let Ok(meta) = fs::metadata(&path) {
            if meta.len() > 16 * 1024 * 1024 {
                continue;
            }
        }

        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };

        // 1. Docker / Podman Compose
        if matches!(
            lower_name.as_str(),
            "docker-compose.yml" | "docker-compose.yaml" | "compose.yml" | "compose.yaml"
        ) {
            inv.containers.extend(parse_compose(&content, &rel));
            continue;
        }

        // 2. Podman Quadlets (*.container)
        if lower_name.ends_with(".container") {
            if let Some(svc) = parse_quadlet(&content, &rel, &file_name) {
                inv.containers.push(svc);
            }
            continue;
        }

        // 3. Caddyfile
        if lower_name == "caddyfile" || lower_name.ends_with(".caddy") {
            inv.caddy_sites.extend(parse_caddyfile(&content, &rel));
            continue;
        }

        // 4. AdGuardHome.yaml
        if lower_name == "adguardhome.yaml" || lower_name == "adguardhome.yml" {
            inv.adguard = Some(parse_adguard(&content, &rel));
            continue;
        }

        // 5. Headscale configs / ACLs / keys
        if lower_rel.contains("headscale") {
            let hs = inv.headscale.get_or_insert_with(|| HeadscaleInventory {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name == "config.yaml" || lower_name == "config.yml" {
                parse_headscale_yaml(&content, hs);
                hs.source_file = rel.clone();
            } else if lower_name == "acl.json" || lower_name == "policy.hujson" || lower_name == "acl.hujson" {
                hs.acl_json = Some(content);
            } else if lower_name.contains("noise") || lower_name.ends_with(".key") {
                hs.node_key_pem = Some(content);
            } else if lower_name.contains("preauth") {
                for line in content.lines() {
                    let t = line.trim();
                    if !t.is_empty() && !t.starts_with('#') {
                        hs.preauth_keys.push(t.to_string());
                    }
                }
            }
            continue;
        }

        // 6. qBittorrent.conf
        if lower_name == "qbittorrent.conf" {
            inv.qbittorrent = Some(parse_qbittorrent(&content, &rel));
            continue;
        }

        // 7. *Arr config.xml
        if lower_name == "config.xml" {
            if let Some(app) = detect_arr_app(&lower_rel) {
                inv.arr_services.push(parse_arr_xml(app, &content, &rel));
                continue;
            }
        }

        // 8. Jellyfin
        if lower_rel.contains("jellyfin") {
            let jf = inv.jellyfin.get_or_insert_with(|| JellyfinConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name == "system.xml" {
                jf.server_name = extract_xml_tag(&content, "ServerName");
                jf.source_file = rel.clone();
            } else if lower_name == "network.xml" {
                jf.published_url = extract_xml_tag(&content, "PublishedServerUriBySubnet")
                    .or_else(|| extract_xml_tag(&content, "BaseUrl"));
            } else if lower_name.contains("watch") || lower_name.contains("scrobble") {
                jf.watch_history_json = Some(content);
            }
            continue;
        }

        // 9. Navidrome
        if lower_name == "navidrome.toml" || (lower_rel.contains("navidrome") && lower_name.ends_with(".toml")) {
            inv.navidrome = Some(parse_navidrome(&content, &rel));
            continue;
        }

        // 10. Immich
        if lower_rel.contains("immich") {
            let im = inv.immich.get_or_insert_with(|| ImmichConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name == ".env" || lower_name == "immich.env" {
                for (k, v) in parse_env_lines(&content) {
                    match k.as_str() {
                        "UPLOAD_LOCATION" => im.upload_location = Some(v),
                        "DB_DATABASE_NAME" => im.db_name = Some(v),
                        _ => {}
                    }
                }
                im.source_file = rel.clone();
            } else if lower_name.contains("album") && lower_name.ends_with(".json") {
                im.albums_json = Some(content);
            }
            continue;
        }

        // 11. Nextcloud
        if lower_rel.contains("nextcloud") && lower_name == "config.php" {
            inv.nextcloud = Some(parse_nextcloud_php(&content, &rel));
            continue;
        }

        // 12. WireGuard egress configs (e.g. ch-zurich.conf, nl-amsterdam.conf)
        if (lower_rel.contains("wireguard") || lower_rel.contains("/wg/") || lower_rel.starts_with("wg/"))
            && lower_name.ends_with(".conf")
        {
            inv.wireguard_profiles.push(parse_wireguard(&content, &rel, &file_name));
            continue;
        }

        // 13. Auxiliary typed server artifacts (ACME, TLS, S3, DAV, IPTV, Radicle)
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| file_name.clone());
        if lower_rel.starts_with("acme/") || lower_rel.contains("/acme/") {
            inv.acme_accounts.push(NamedArtifact { name: stem, source_file: rel, content });
        } else if lower_rel.starts_with("tls/") || lower_rel.contains("/tls/") {
            inv.tls_certs.push(NamedArtifact { name: file_name, source_file: rel, content });
        } else if lower_rel.starts_with("s3/") || lower_rel.contains("/s3/") {
            inv.s3_credentials.push(NamedArtifact { name: stem, source_file: rel, content });
        } else if lower_rel.starts_with("dav/") || lower_rel.contains("/dav/") {
            inv.dav_accounts.push(NamedArtifact { name: stem, source_file: rel, content });
        } else if lower_rel.starts_with("iptv/") || lower_rel.contains("/iptv/") {
            inv.iptv_credentials.push(NamedArtifact { name: stem, source_file: rel, content });
        } else if lower_rel.starts_with("radicle/") || lower_rel.contains("/radicle/") {
            inv.radicle_identities.push(NamedArtifact { name: stem, source_file: rel, content });
        }
    }

    Ok(inv)
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

/// Lightweight line-oriented Docker/Podman Compose parser (no external YAML dep required).
pub fn parse_compose(content: &str, source_file: &str) -> Vec<ContainerService> {
    let mut services = Vec::new();
    let mut in_services = false;
    let mut current: Option<ContainerService> = None;
    let mut section = "";

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw_line.len() - raw_line.trim_start().len();

        if indent == 0 {
            if let Some(svc) = current.take() {
                services.push(svc);
            }
            in_services = trimmed == "services:";
            section = "";
            continue;
        }
        if !in_services {
            continue;
        }

        if indent == 2 && trimmed.ends_with(':') {
            if let Some(svc) = current.take() {
                services.push(svc);
            }
            let name = trimmed.trim_end_matches(':').trim().to_string();
            current = Some(ContainerService {
                name,
                source_file: source_file.into(),
                source_kind: "compose".into(),
                ..Default::default()
            });
            section = "";
            continue;
        }

        let Some(svc) = current.as_mut() else { continue };
        if indent == 4 {
            if let Some(rest) = trimmed.strip_prefix("image:") {
                svc.image = unquote(rest.trim());
                section = "";
            } else if trimmed == "ports:" {
                section = "ports";
            } else if trimmed == "volumes:" {
                section = "volumes";
            } else if trimmed == "environment:" {
                section = "environment";
            } else {
                section = "";
            }
        } else if indent >= 6 {
            let item = trimmed.strip_prefix("- ").map(str::trim);
            match section {
                "ports" => {
                    if let Some(p) = item {
                        svc.ports.push(unquote(p));
                    }
                }
                "volumes" => {
                    if let Some(v) = item {
                        svc.volumes.push(unquote(v));
                    }
                }
                "environment" => {
                    if let Some(kv) = item {
                        if let Some((k, v)) = kv.split_once('=') {
                            svc.env.insert(unquote(k.trim()), unquote(v.trim()));
                        }
                    } else if let Some((k, v)) = trimmed.split_once(':') {
                        svc.env.insert(unquote(k.trim()), unquote(v.trim()));
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(svc) = current.take() {
        services.push(svc);
    }
    services
}

/// Parse a Podman systemd quadlet `.container` unit file.
pub fn parse_quadlet(content: &str, source_file: &str, file_name: &str) -> Option<ContainerService> {
    let mut svc = ContainerService {
        name: file_name.trim_end_matches(".container").to_string(),
        source_file: source_file.into(),
        source_kind: "quadlet".into(),
        ..Default::default()
    };
    let mut in_container = false;
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with(';') {
            continue;
        }
        if t.starts_with('[') && t.ends_with(']') {
            in_container = t.eq_ignore_ascii_case("[Container]");
            continue;
        }
        if !in_container {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let v = unquote(v.trim());
            match k.trim() {
                "ContainerName" => svc.name = v,
                "Image" => svc.image = v,
                "PublishPort" => svc.ports.push(v),
                "Volume" => svc.volumes.push(v),
                "Environment" => {
                    if let Some((ek, ev)) = v.split_once('=') {
                        svc.env.insert(ek.trim().into(), ev.trim().into());
                    }
                }
                _ => {}
            }
        }
    }
    if svc.image.is_empty() {
        None
    } else {
        Some(svc)
    }
}

/// Parse a Caddyfile into reverse-proxy site blocks.
pub fn parse_caddyfile(content: &str, source_file: &str) -> Vec<CaddySite> {
    let mut sites = Vec::new();
    let mut global_email: Option<String> = None;
    let mut current: Option<CaddySite> = None;
    let mut in_global = false;
    let mut depth = 0i32;

    for raw in content.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if depth == 0 && line == "{" {
            in_global = true;
            depth = 1;
            continue;
        }
        if in_global {
            if let Some(rest) = line.strip_prefix("email ") {
                global_email = Some(rest.trim().to_string());
            }
            if line.contains('}') {
                in_global = false;
                depth = 0;
            }
            continue;
        }
        if depth == 0 && line.ends_with('{') {
            let host = line.trim_end_matches('{').trim().to_string();
            current = Some(CaddySite {
                host,
                upstreams: Vec::new(),
                tls_email: global_email.clone(),
                source_file: source_file.into(),
            });
            depth = 1;
            continue;
        }
        if let Some(site) = current.as_mut() {
            if let Some(rest) = line.strip_prefix("reverse_proxy ") {
                for tok in rest.split_whitespace() {
                    if !tok.starts_with('{') && !tok.starts_with('/') && !tok.starts_with('@') {
                        site.upstreams.push(tok.to_string());
                    }
                }
            } else if let Some(rest) = line.strip_prefix("tls ") {
                let first = rest.split_whitespace().next().unwrap_or("");
                if first.contains('@') {
                    site.tls_email = Some(first.to_string());
                }
            }
            let opens = line.chars().filter(|&c| c == '{').count() as i32;
            let closes = line.chars().filter(|&c| c == '}').count() as i32;
            depth += opens - closes;
            if depth <= 0 {
                depth = 0;
                if let Some(done) = current.take() {
                    sites.push(done);
                }
            }
        }
    }
    sites
}

/// Parse AdGuardHome.yaml for ports, upstream DNS, rewrites, and filter count.
pub fn parse_adguard(content: &str, source_file: &str) -> AdGuardConfig {
    let mut cfg = AdGuardConfig {
        source_file: source_file.into(),
        raw_yaml: content.into(),
        ..Default::default()
    };
    let mut section = "";
    let mut pending_domain: Option<String> = None;

    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if indent == 0 && trimmed.ends_with(':') {
            section = trimmed.trim_end_matches(':');
            pending_domain = None;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("port:") {
            if let Ok(p) = rest.trim().parse::<u16>() {
                if section == "dns" {
                    cfg.dns_port = Some(p);
                } else if section == "http" {
                    cfg.http_port = Some(p);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("address:") {
            if section == "http" {
                if let Some((_, p)) = rest.trim().rsplit_once(':') {
                    if let Ok(port) = p.trim().parse::<u16>() {
                        cfg.http_port = Some(port);
                    }
                }
            }
        } else if trimmed == "upstream_dns:" {
            section = "upstream_dns";
        } else if trimmed == "rewrites:" {
            section = "rewrites";
        } else if section == "upstream_dns" && trimmed.starts_with("- ") {
            cfg.upstreams.push(unquote(trimmed.trim_start_matches("- ").trim()));
        } else if section == "filters" && trimmed.starts_with("- enabled:") {
            cfg.filter_count += 1;
        } else if section == "rewrites" {
            if let Some(d) = trimmed.strip_prefix("- domain:") {
                pending_domain = Some(unquote(d.trim()));
            } else if let Some(a) = trimmed.strip_prefix("answer:") {
                if let Some(dom) = pending_domain.take() {
                    cfg.rewrites.push((dom, unquote(a.trim())));
                }
            }
        }
    }
    cfg
}

fn parse_headscale_yaml(content: &str, hs: &mut HeadscaleInventory) {
    let mut in_prefixes = false;
    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(v) = trimmed.strip_prefix("server_url:") {
            hs.server_url = Some(unquote(v.trim()));
            in_prefixes = false;
        } else if let Some(v) = trimmed.strip_prefix("base_domain:") {
            hs.base_domain = Some(unquote(v.trim()));
            in_prefixes = false;
        } else if trimmed == "prefixes:" {
            in_prefixes = true;
        } else if in_prefixes {
            if let Some(v) = trimmed.strip_prefix("v4:") {
                hs.ip_prefixes.push(unquote(v.trim()));
            } else if let Some(v) = trimmed.strip_prefix("v6:") {
                hs.ip_prefixes.push(unquote(v.trim()));
            } else if !raw.starts_with(' ') {
                in_prefixes = false;
            }
        }
    }
}

pub fn parse_qbittorrent(content: &str, source_file: &str) -> QBittorrentConfig {
    let mut cfg = QBittorrentConfig {
        source_file: source_file.into(),
        raw_conf: content.into(),
        ..Default::default()
    };
    for line in content.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once('=') {
            let k = k.trim();
            let v = unquote(v.trim());
            match k {
                "WebUI\\Port" => cfg.webui_port = v.parse().ok(),
                "Downloads\\SavePath" | "Session\\DefaultSavePath" => cfg.save_path = Some(v),
                "Session\\Interface" | "Connection\\Interface" => cfg.bind_interface = Some(v),
                _ => {}
            }
        }
    }
    cfg
}

fn detect_arr_app(lower_rel: &str) -> Option<&'static str> {
    for app in ["sonarr", "radarr", "prowlarr", "lidarr", "readarr", "whisparr", "bazarr"] {
        if lower_rel.contains(app) {
            return Some(app);
        }
    }
    None
}

pub fn parse_arr_xml(app: &str, content: &str, source_file: &str) -> ArrServiceConfig {
    ArrServiceConfig {
        app: app.into(),
        source_file: source_file.into(),
        api_key: extract_xml_tag(content, "ApiKey"),
        port: extract_xml_tag(content, "Port").and_then(|s| s.parse().ok()),
        url_base: extract_xml_tag(content, "UrlBase"),
        instance_name: extract_xml_tag(content, "InstanceName"),
    }
}

pub fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    let val = xml[start..end].trim();
    if val.is_empty() { None } else { Some(val.to_string()) }
}

pub fn parse_navidrome(content: &str, source_file: &str) -> NavidromeConfig {
    let mut cfg = NavidromeConfig {
        source_file: source_file.into(),
        ..Default::default()
    };
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let k = k.trim();
            let v = unquote(v.trim());
            match k {
                "MusicFolder" => cfg.music_folder = Some(v),
                "Port" => cfg.port = v.parse().ok(),
                "BaseUrl" => cfg.base_url = Some(v),
                "LastFM.Enabled" | "ListenBrainz.Enabled" => {
                    if v.eq_ignore_ascii_case("true") {
                        cfg.scrobble_enabled = true;
                    }
                }
                _ => {}
            }
        }
    }
    cfg
}

fn parse_env_lines(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            map.insert(k.trim().to_string(), unquote(v.trim()));
        }
    }
    map
}

pub fn parse_nextcloud_php(content: &str, source_file: &str) -> NextcloudConfig {
    let mut cfg = NextcloudConfig {
        source_file: source_file.into(),
        ..Default::default()
    };
    let mut in_trusted = false;
    for line in content.lines() {
        let t = line.trim();
        if t.contains("'trusted_domains'") {
            in_trusted = true;
            continue;
        }
        if in_trusted {
            if t.starts_with("),") || t == ");" || t.starts_with("],") {
                in_trusted = false;
            } else if let Some((_, rhs)) = t.split_once("=>") {
                let dom = unquote(rhs.trim().trim_end_matches(','));
                if !dom.is_empty() {
                    cfg.trusted_domains.push(dom);
                }
            }
        } else if t.contains("'datadirectory'") {
            if let Some((_, rhs)) = t.split_once("=>") {
                cfg.data_directory = Some(unquote(rhs.trim().trim_end_matches(',')));
            }
        } else if t.contains("'overwrite.cli.url'") {
            if let Some((_, rhs)) = t.split_once("=>") {
                cfg.overwrite_url = Some(unquote(rhs.trim().trim_end_matches(',')));
            }
        }
    }
    cfg
}

pub fn parse_wireguard(content: &str, source_file: &str, file_name: &str) -> WireGuardProfile {
    let mut prof = WireGuardProfile {
        name: file_name.trim_end_matches(".conf").to_string(),
        source_file: source_file.into(),
        raw_conf: content.into(),
        ..Default::default()
    };
    for line in content.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once('=') {
            match k.trim() {
                "Address" => prof.address = Some(v.trim().into()),
                "Endpoint" => prof.endpoint = Some(v.trim().into()),
                _ => {}
            }
        }
    }
    prof
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}
