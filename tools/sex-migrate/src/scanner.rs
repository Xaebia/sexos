// SPDX-License-Identifier: GPL-3.0-only
//! Recursive config scanner, live read-only SSH collector, snapshot loader,
//! and Homarr SQLite extractor for `zima` and `narwal`.

use crate::sqlite::SqliteDb;
use crate::{
    AdGuardConfig, AgentWorkloadRecord, ArrServiceConfig, CaddySite, CollaboraConfig,
    ContainerService, CronJobRecord, GluetunConfig, HeadscaleInventory, HomarrAppRecord,
    HomarrBoardExport, HomarrIntegrationRecord, HomarrItemRecord, HomarrMediaBlob,
    HomarrSearchEngineRecord, HostProfile, ImmichConfig, JellyfinConfig, MediaExtraApp,
    MigrationInventory, NamedArtifact, NavidromeConfig, NextcloudConfig, QBittorrentConfig,
    RustDeskConfig, StaticSiteRecord, SystemdUnitRecord, WireGuardProfile, XMetaConfig,
};
use serde::{Deserialize, Serialize};
use sex_multipass::b64;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CollectedFile {
    rel_path: String,
    content: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CollectedContainer {
    name: String,
    image: String,
    #[serde(default)]
    state: String,
    #[serde(default)]
    pod: String,
    #[serde(default)]
    ports: Vec<String>,
    #[serde(default)]
    mounts: Vec<String>,
    #[serde(default)]
    networks: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CollectedSystemdState {
    unit: String,
    #[serde(default)]
    active: String,
    #[serde(default)]
    sub: String,
    #[serde(default)]
    enabled: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CollectedHomarrMedia {
    id: String,
    name: String,
    content_type: String,
    size: u64,
    data_base64: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CollectedHomarr {
    #[serde(default)]
    boards: Vec<HomarrBoardExport>,
    #[serde(default)]
    media: Vec<CollectedHomarrMedia>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct HostSnapshot {
    host: String,
    #[serde(default)]
    containers: Vec<CollectedContainer>,
    #[serde(default)]
    systemd_states: Vec<CollectedSystemdState>,
    #[serde(default)]
    crontabs: Vec<CronJobRecord>,
    #[serde(default)]
    homarr: Option<CollectedHomarr>,
    #[serde(default)]
    files: Vec<CollectedFile>,
}

/// Walk `root` deterministically and parse all recognized legacy server configs
/// (including systemd `container-*.service`, quadlets, Caddy, Headscale, *Arr,
/// Gluetun, RustDesk, XMeta, Homarr `db.sqlite`, storage, firewall, and cron).
pub fn scan_host(host: HostProfile, root: &Path) -> Result<MigrationInventory, String> {
    scan_host_with_options(host, root, true)
}

pub fn scan_host_with_options(
    host: HostProfile,
    root: &Path,
    include_homarr_media: bool,
) -> Result<MigrationInventory, String> {
    if !root.exists() {
        return Err(format!("scan root {} does not exist", root.display()));
    }
    let mut inv = MigrationInventory::empty(host, root.display().to_string());
    let mut files = Vec::new();
    collect_files(root, &mut files)?;
    files.sort();
    inv.scanned_files = files.len();

    let mut env_by_dir: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut file_entries: Vec<(String, PathBuf)> = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if file_name.eq_ignore_ascii_case(".env") {
            if let Ok(content) = fs::read_to_string(&path) {
                let dir = Path::new(&rel)
                    .parent()
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_default();
                env_by_dir.insert(dir, parse_env_lines(&content));
            }
        }
        file_entries.push((rel, path));
    }

    let mut text_cache: BTreeMap<String, String> = BTreeMap::new();
    for (rel, path) in &file_entries {
        if let Ok(meta) = fs::metadata(path) {
            if meta.len() > 16 * 1024 * 1024 {
                continue;
            }
        }
        let lower_rel = rel.to_ascii_lowercase();
        let lower_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        if lower_rel.contains("homarr") && lower_name == "db.sqlite" {
            let before = inv.homarr_boards.len();
            if let Err(e) = extract_homarr_sqlite_path(path, &mut inv, include_homarr_media) {
                inv.diagnostics.push(format!(
                    "warning: skipped unreadable Homarr sqlite {rel}: {e}"
                ));
            } else {
                for b in &mut inv.homarr_boards[before..] {
                    b.source_file = Some(rel.clone());
                }
            }
            continue;
        }
        if lower_name.ends_with(".lock")
            || lower_name.ends_with(".sqlite")
            || lower_name.ends_with(".sqlite3")
            || lower_name.ends_with(".db")
            || lower_name.ends_with(".rdb")
        {
            continue;
        }
        if let Ok(content) = fs::read_to_string(path) {
            text_cache.insert(rel.clone(), content);
        }
    }

    process_collected_texts(host, &text_cache, &env_by_dir, &mut inv);
    finalize_inventory(&mut inv);
    Ok(inv)
}

/// Strictly read-only live SSH collector (`ssh -o BatchMode=yes`).
/// Wraps remote execution in `python3 -` so `fish` login shells work cleanly
/// and automatically jumps via `narwal` when targeting `zima` unless overridden.
pub fn scan_ssh(
    host: HostProfile,
    target: Option<&str>,
    jump: Option<&str>,
    include_homarr_media: bool,
    save_snapshot: Option<&Path>,
) -> Result<MigrationInventory, String> {
    let default_target = host.as_str();
    let ssh_target = target.unwrap_or(default_target);
    let effective_jump = match jump {
        Some(j) if !j.is_empty() => Some(j),
        _ if host == HostProfile::Zima && ssh_target == "zima" => Some("narwal"),
        _ => None,
    };

    let mut cmd = Command::new("ssh");
    cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]);
    if let Some(j) = effective_jump {
        cmd.args(["-J", j]);
    }
    cmd.arg(ssh_target);
    cmd.arg("python3 -");
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn ssh to {ssh_target}: {e}"))?;
    let script = build_readonly_ssh_python_script(host.as_str(), include_homarr_media);
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(script.as_bytes())
            .map_err(|e| format!("write ssh collector script: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait ssh collector: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ssh read-only scan of {ssh_target} failed ({}): {}",
            output.status,
            stderr.trim()
        ));
    }

    let snap: HostSnapshot = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("parse ssh collector JSON from {ssh_target}: {e}"))?;

    if let Some(snap_dir) = save_snapshot {
        write_snapshot_dir(snap_dir, &snap)?;
    }

    let scan_label = if let Some(j) = effective_jump {
        format!("ssh://{j}->{ssh_target}")
    } else {
        format!("ssh://{ssh_target}")
    };
    inventory_from_snapshot(host, &scan_label, snap, include_homarr_media)
}

/// Scan a previously saved snapshot directory (either `snapshot.json` or `files/` tree).
pub fn scan_snapshot(
    host: HostProfile,
    snapshot_dir: &Path,
    include_homarr_media: bool,
) -> Result<MigrationInventory, String> {
    if !snapshot_dir.exists() {
        return Err(format!(
            "snapshot directory {} does not exist",
            snapshot_dir.display()
        ));
    }
    let snap_json = snapshot_dir.join("snapshot.json");
    if snap_json.is_file() {
        let raw = fs::read_to_string(&snap_json)
            .map_err(|e| format!("read {}: {e}", snap_json.display()))?;
        let snap: HostSnapshot = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", snap_json.display()))?;
        let mut inv = inventory_from_snapshot(
            host,
            &snapshot_dir.display().to_string(),
            snap,
            include_homarr_media,
        )?;
        // Also check if snapshot_dir/files contains extra files (e.g. db.sqlite) not in snapshot.json
        let files_dir = snapshot_dir.join("files");
        if files_dir.is_dir() && inv.homarr_boards.is_empty() {
            let extra = scan_host_with_options(host, &files_dir, include_homarr_media)?;
            if !extra.homarr_boards.is_empty() {
                inv.homarr_boards = extra.homarr_boards;
            }
            if include_homarr_media && inv.homarr_media.is_empty() {
                inv.homarr_media = extra.homarr_media;
            }
        }
        return Ok(inv);
    }

    let files_dir = snapshot_dir.join("files");
    if files_dir.is_dir() {
        return scan_host_with_options(host, &files_dir, include_homarr_media);
    }
    scan_host_with_options(host, snapshot_dir, include_homarr_media)
}

fn write_snapshot_dir(dir: &Path, snap: &HostSnapshot) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let json = serde_json::to_string_pretty(snap).map_err(|e| e.to_string())?;
    fs::write(dir.join("snapshot.json"), json)
        .map_err(|e| format!("write snapshot.json: {e}"))?;
    let files_root = dir.join("files");
    for f in &snap.files {
        let rel = f.rel_path.trim_start_matches('/');
        if rel.is_empty() || rel.contains("..") {
            continue;
        }
        let dest = files_root.join(rel);
        if let Some(parent) = dest.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&dest, &f.content);
    }
    if let Some(hm) = &snap.homarr {
        let media_dir = dir.join("homarr_media");
        let _ = fs::create_dir_all(&media_dir);
        for m in &hm.media {
            if let Some(bytes) = b64::decode(&m.data_base64) {
                let safe_id: String = m
                    .id
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
                    .collect::<String>()
                    .replace("..", "_");
                let safe_name: String = m
                    .name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
                    .collect::<String>()
                    .replace("..", "_");
                let _ = fs::write(media_dir.join(format!("{}_{}", safe_id, safe_name)), bytes);
            }
        }
    }
    Ok(())
}

fn inventory_from_snapshot(
    host: HostProfile,
    scan_label: &str,
    snap: HostSnapshot,
    include_homarr_media: bool,
) -> Result<MigrationInventory, String> {
    let mut inv = MigrationInventory::empty(host, scan_label);
    inv.scanned_files = snap.files.len();
    inv.cron_jobs = snap.crontabs;

    let mut env_by_dir: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut text_cache: BTreeMap<String, String> = BTreeMap::new();
    for f in snap.files {
        let rel = f.rel_path.trim_start_matches('/').replace('\\', "/");
        if Path::new(&rel)
            .file_name()
            .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(".env"))
        {
            let dir = Path::new(&rel)
                .parent()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            env_by_dir.insert(dir, parse_env_lines(&f.content));
        }
        text_cache.insert(rel, f.content);
    }

    process_collected_texts(host, &text_cache, &env_by_dir, &mut inv);

    // Merge live Podman ps runtime inspection (preserving compose/unit provenance + adding pods/states)
    let mut live_by_name: BTreeMap<String, CollectedContainer> = BTreeMap::new();
    for c in snap.containers {
        live_by_name.insert(c.name.clone(), c);
    }
    for svc in &mut inv.containers {
        if let Some(live) = live_by_name.remove(&svc.name) {
            if svc.image.is_empty() {
                svc.image = live.image;
            }
            if !live.state.is_empty() {
                svc.state = Some(live.state);
            }
            if !live.pod.is_empty() {
                svc.pod = Some(live.pod);
            }
            if svc.ports.is_empty() {
                svc.ports = live.ports;
            }
            if svc.volumes.is_empty() {
                svc.volumes = live.mounts;
            }
            for net in live.networks {
                if !svc.networks.contains(&net) {
                    svc.networks.push(net);
                }
            }
        }
    }
    for (_, live) in live_by_name {
        inv.containers.push(ContainerService {
            name: live.name,
            source_file: "podman-ps".into(),
            source_kind: "podman".into(),
            image: live.image,
            ports: live.ports,
            volumes: live.mounts,
            env: BTreeMap::new(),
            network_mode: None,
            networks: live.networks,
            devices: Vec::new(),
            cap_add: Vec::new(),
            mem_limit: None,
            pod: if live.pod.is_empty() { None } else { Some(live.pod) },
            state: if live.state.is_empty() { None } else { Some(live.state) },
        });
    }

    // Merge live systemd states
    let state_map: BTreeMap<String, CollectedSystemdState> = snap
        .systemd_states
        .into_iter()
        .map(|s| (s.unit.clone(), s))
        .collect();
    for u in &mut inv.systemd_units {
        if let Some(st) = state_map.get(&u.name) {
            u.state = Some(format!("{} ({})", st.active, st.sub));
            if !st.enabled.is_empty() {
                u.enabled = Some(st.enabled.clone());
            }
        }
    }

    if let Some(hm) = snap.homarr {
        inv.homarr_boards = hm.boards;
        for b in &mut inv.homarr_boards {
            if b.source_file.is_none() {
                b.source_file = Some("opt/homarr/db/db.sqlite".into());
            }
        }
        if include_homarr_media {
            inv.homarr_media = hm
                .media
                .into_iter()
                .map(|m| HomarrMediaBlob {
                    id: m.id,
                    name: m.name,
                    content_type: m.content_type,
                    size: m.size,
                    data_base64: m.data_base64,
                })
                .collect();
        }
    }

    finalize_inventory(&mut inv);
    Ok(inv)
}

fn process_collected_texts(
    host: HostProfile,
    text_cache: &BTreeMap<String, String>,
    env_by_dir: &BTreeMap<String, BTreeMap<String, String>>,
    inv: &mut MigrationInventory,
) {
    let mut caddy_tls_grouped: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut caddy_acme_grouped: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut headscale_map: BTreeMap<String, HeadscaleInventory> = BTreeMap::new();
    let mut headplane_yaml: Option<String> = None;
    let mut qb_candidates: Vec<QBittorrentConfig> = Vec::new();
    let mut gluetun_builder: Option<GluetunConfig> = None;
    let mut rustdesk_builder: Option<RustDeskConfig> = None;
    let mut xmeta_builder: Option<XMetaConfig> = None;

    for (rel, content) in text_cache {
        let lower_rel = rel.to_ascii_lowercase();
        let file_name = Path::new(rel)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let lower_name = file_name.to_ascii_lowercase();
        let dir_rel = Path::new(rel)
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();

        // Skip backups, staging candidates, and test copies everywhere
        if lower_name.contains(".bak")
            || lower_name.contains(".backup")
            || lower_name.contains(".before-")
            || lower_name.ends_with(".test")
            || lower_name.contains("-candidate")
        {
            continue;
        }

        // 1. Docker / Podman Compose
        if matches!(
            lower_name.as_str(),
            "docker-compose.yml"
                | "docker-compose.yaml"
                | "compose.yml"
                | "compose.yaml"
                | "podman-compose.yaml"
                | "podman-compose.yml"
        ) {
            let env_ctx = env_by_dir.get(&dir_rel);
            let svcs = parse_compose_with_env(content, rel, env_ctx);
            if lower_rel.contains("rustdesk") {
                let rd = rustdesk_builder.get_or_insert_with(|| RustDeskConfig {
                    source_file: rel.clone(),
                    ..Default::default()
                });
                rd.api_compose = Some(content.clone());
                for s in &svcs {
                    rd.ports.extend(s.ports.clone());
                }
            } else if lower_rel.contains("xmeta") {
                let xm = xmeta_builder.get_or_insert_with(|| XMetaConfig {
                    source_file: rel.clone(),
                    ..Default::default()
                });
                xm.services.extend(svcs.iter().map(|s| s.name.clone()));
            } else if lower_rel.contains("dograh") {
                inv.agents.push(AgentWorkloadRecord {
                    name: "dograh".into(),
                    source_file: rel.clone(),
                    kind: "compose-agent".into(),
                    ports: svcs.iter().flat_map(|s| s.ports.clone()).collect(),
                    env_vars: BTreeMap::new(),
                    content: content.clone(),
                });
            } else if lower_rel.contains("dispatcharr") {
                inv.media_extras.push(MediaExtraApp {
                    name: "dispatcharr-compose".into(),
                    source_file: rel.clone(),
                    kind: "iptv".into(),
                    port: Some(9191),
                    config_content: content.clone(),
                });
            }
            inv.containers.extend(svcs);
            continue;
        }

        // 2. Podman Quadlets (*.container)
        if lower_name.ends_with(".container") {
            if let Some(svc) = parse_quadlet(content, rel, &file_name) {
                inv.containers.push(svc);
            }
            continue;
        }

        // 3. Systemd units (*.service, *.timer, *.mount, *.automount)
        if lower_name.ends_with(".service")
            || lower_name.ends_with(".timer")
            || lower_name.ends_with(".mount")
            || lower_name.ends_with(".automount")
        {
            if let Some(unit) = parse_systemd_unit(content, rel, &file_name) {
                if lower_name.starts_with("container-") && lower_name.ends_with(".service") {
                    if let Some(svc) =
                        parse_systemd_container_unit_with_cache(content, rel, &file_name, text_cache)
                    {
                        if svc.name == "navidrome" || svc.env.keys().any(|k| k.starts_with("ND_")) {
                            let nd = synthesize_navidrome_from_env(&svc.env, rel);
                            inv.navidrome = Some(nd);
                        }
                        if svc.name == "collabora" {
                            inv.collabora = Some(CollaboraConfig {
                                source_file: rel.clone(),
                                alias_group: svc.env.get("aliasgroup1").cloned(),
                                extra_params: svc.env.get("extra_params").cloned(),
                                raw_unit: content.clone(),
                            });
                        }
                        inv.containers.push(svc);
                    }
                }
                inv.systemd_units.push(unit);
                continue;
            }
        }

        // 4. Caddyfiles (Caddyfile, Caddyfile.zima, *.caddy)
        if lower_name == "caddyfile"
            || lower_name.starts_with("caddyfile.")
            || lower_name.ends_with(".caddy")
        {
            // Avoid double counting if imported by a primary Caddyfile: resolve imports inline when main Caddyfile is parsed,
            // OR parse standalone if not imported. Here we track all and deduplicate by host+source or let import expand cleanly.
            let parsed = parse_caddyfile_with_imports(content, rel, text_cache);
            for site in parsed {
                if site.kind == "static" {
                    if let Some(root_dir) = &site.root_dir {
                        if !inv
                            .static_sites
                            .iter()
                            .any(|s| s.host == site.host && s.source_file == site.source_file)
                        {
                            inv.static_sites.push(StaticSiteRecord {
                                host: site.host.clone(),
                                root_dir: root_dir.clone(),
                                source_file: site.source_file.clone(),
                            });
                        }
                    }
                }
                if !inv.caddy_sites.iter().any(|s| s.host == site.host && s.source_file == site.source_file) {
                    inv.caddy_sites.push(site);
                }
            }
            continue;
        }

        // 4b. Caddy ACME / TLS / PKI (must run BEFORE substring service/agent matches like `narhorn`, `headscale`, `xmeta`)
        let stem = Path::new(rel)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| file_name.clone());
        if lower_rel.contains("/caddy/certificates/") || lower_rel.contains("/pki/") {
            let domain = Path::new(rel)
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| stem.clone());
            caddy_tls_grouped
                .entry(domain)
                .or_default()
                .push((rel.clone(), content.clone()));
            continue;
        }
        if lower_rel.contains("/caddy/acme/") {
            let domain = Path::new(rel)
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| stem.clone());
            caddy_acme_grouped
                .entry(domain)
                .or_default()
                .push((rel.clone(), content.clone()));
            continue;
        }

        // 5. AdGuardHome.yaml
        if lower_name == "adguardhome.yaml" || lower_name == "adguardhome.yml" {
            inv.adguard = Some(parse_adguard(content, rel));
            continue;
        }

        // 6. Headplane config
        if lower_rel.contains("headplane") && (lower_name == "config.yaml" || lower_name == "config.yml") {
            headplane_yaml = Some(content.clone());
            inv.ops_tools.push(NamedArtifact {
                name: "headplane".into(),
                source_file: rel.clone(),
                content: content.clone(),
            });
            continue;
        }

        // 7. Dual Headscale instances (/etc/headscale vs /etc/headscale-sexos)
        if lower_rel.contains("headscale") && !lower_rel.contains("headplane") {
            let inst_key = if lower_rel.contains("headscale-sexos") {
                "headscale-sexos".to_string()
            } else {
                "headscale".to_string()
            };
            let hs = headscale_map.entry(inst_key.clone()).or_insert_with(|| HeadscaleInventory {
                source_file: rel.clone(),
                instance_name: inst_key,
                ..Default::default()
            });
            if lower_name == "config.yaml" || lower_name == "config.yml" {
                parse_headscale_yaml(content, hs);
                hs.source_file = rel.clone();
            } else if lower_name == "acl.json" || lower_name == "policy.hujson" || lower_name == "acl.hujson" {
                hs.acl_json = Some(content.clone());
            } else if lower_name.contains("derp") && lower_name.ends_with(".key") {
                hs.derp_key_pem = Some(content.clone());
            } else if lower_name.contains("noise") || lower_name.ends_with(".key") {
                hs.node_key_pem = Some(content.clone());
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

        // 8. qBittorrent.conf (collect candidates; disambiguate main vs nested stub)
        if lower_name == "qbittorrent.conf" {
            qb_candidates.push(parse_qbittorrent(content, rel));
            continue;
        }

        // 9. *Arr config.xml + Bazarr config.yaml + Jackett ServerConfig.json + Seerr settings.json
        if lower_name == "config.xml" {
            if let Some(app) = detect_arr_app(&lower_rel) {
                inv.arr_services.push(parse_arr_xml(app, content, rel));
                continue;
            }
        }
        if lower_rel.contains("bazarr") && (lower_name == "config.yaml" || lower_name == "config.yml") {
            inv.arr_services.push(parse_bazarr_yaml(content, rel));
            continue;
        }
        if lower_rel.contains("jackett") && lower_name == "serverconfig.json" {
            inv.arr_services.push(parse_jackett_json(content, rel));
            continue;
        }
        if lower_rel.contains("seerr") && lower_name == "settings.json" {
            inv.arr_services.push(parse_seerr_json(content, rel));
            continue;
        }

        // 10. Qui & Gluetun & PIA port forward / vpn-widget / pf-sync
        if lower_rel.contains("qui") && lower_name == "config.toml" {
            inv.qui = Some(NamedArtifact {
                name: "qui".into(),
                source_file: rel.clone(),
                content: content.clone(),
            });
            continue;
        }
        if (lower_rel.contains("/media/") || lower_rel.starts_with("media/") || lower_rel.contains("compose/media"))
            && lower_name == ".env"
        {
            let env_map = parse_env_lines(content);
            if env_map.contains_key("VPN_SERVICE_PROVIDER") || env_map.contains_key("OPENVPN_USER") {
                let glu = gluetun_builder.get_or_insert_with(|| GluetunConfig {
                    source_file: rel.clone(),
                    ..Default::default()
                });
                glu.source_file = rel.clone();
                glu.vpn_provider = env_map.get("VPN_SERVICE_PROVIDER").cloned();
                glu.vpn_type = env_map.get("VPN_TYPE").cloned();
                glu.server_regions = env_map.get("SERVER_REGIONS").cloned();
                glu.port_forwarding = env_map
                    .get("VPN_PORT_FORWARDING")
                    .is_some_and(|v| v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"));
                if let Some(addr) = env_map.get("HTTP_CONTROL_SERVER_ADDRESS") {
                    if let Some((_, p)) = addr.rsplit_once(':') {
                        glu.control_port = p.parse().ok();
                    }
                }
                glu.env_vars = env_map;
                continue;
            }
        }
        if lower_rel.contains("gluetun") && lower_name == "piaportforward.json" {
            let glu = gluetun_builder.get_or_insert_with(|| GluetunConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            glu.pf_json = Some(content.clone());
            continue;
        }
        if lower_rel.contains("gluetun") && lower_name == "dedicated_ip_token" {
            let glu = gluetun_builder.get_or_insert_with(|| GluetunConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            glu.dedicated_ip_token = Some(content.trim().to_string());
            continue;
        }
        if lower_name == "vpn-widget.py" {
            let glu = gluetun_builder.get_or_insert_with(|| GluetunConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            glu.vpn_widget_py = Some(content.clone());
            continue;
        }
        if lower_name == "pf-sync.sh" {
            let glu = gluetun_builder.get_or_insert_with(|| GluetunConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            glu.pf_sync_sh = Some(content.clone());
            continue;
        }

        // 11. Jellyfin (avoid colliding with jellyfin-proxy!)
        if lower_rel.contains("jellyfin-proxy") && lower_name == "proxy.py" {
            inv.media_extras.push(MediaExtraApp {
                name: "jellyfin-proxy".into(),
                source_file: rel.clone(),
                kind: "proxy".into(),
                port: Some(8097),
                config_content: content.clone(),
            });
            continue;
        }
        if lower_rel.contains("navidrome-proxy") && lower_name == "proxy.py" {
            inv.media_extras.push(MediaExtraApp {
                name: "navidrome-proxy".into(),
                source_file: rel.clone(),
                kind: "proxy".into(),
                port: Some(4534),
                config_content: content.clone(),
            });
            continue;
        }
        if lower_rel.contains("jellyfin") && !lower_rel.contains("jellyfin-proxy") {
            if matches!(
                lower_name.as_str(),
                "system.xml" | "network.xml" | "encoding.xml" | "branding.xml"
            ) || lower_name.contains("watch")
                || lower_name.contains("scrobble")
            {
                let jf = inv.jellyfin.get_or_insert_with(|| JellyfinConfig {
                    source_file: rel.clone(),
                    ..Default::default()
                });
                if lower_name == "system.xml" {
                    jf.server_name = extract_xml_tag(content, "ServerName");
                    jf.source_file = rel.clone();
                } else if lower_name == "network.xml" {
                    jf.published_url = extract_xml_tag(content, "PublishedServerUriBySubnet")
                        .or_else(|| extract_xml_tag(content, "BaseUrl"))
                        .or_else(|| {
                            extract_xml_tag(content, "InternalHttpPort")
                                .map(|p| format!("http://127.0.0.1:{p}"))
                        });
                } else if lower_name == "encoding.xml" {
                    jf.hw_accel = extract_xml_tag(content, "HardwareAccelerationType");
                } else if lower_name == "branding.xml" {
                    jf.custom_css = extract_xml_tag(content, "CustomCss");
                } else {
                    jf.watch_history_json = Some(content.clone());
                }
                continue;
            }
        }

        // 12. Navidrome TOML
        if lower_name == "navidrome.toml"
            || (lower_rel.contains("navidrome") && lower_name.ends_with(".toml"))
        {
            inv.navidrome = Some(parse_navidrome(content, rel));
            continue;
        }

        // 13. Kavita / Dispatcharr / TVPass.m3u
        if lower_rel.contains("kavita") && lower_name == "appsettings.json" {
            inv.media_extras.push(MediaExtraApp {
                name: "kavita".into(),
                source_file: rel.clone(),
                kind: "books".into(),
                port: Some(5000),
                config_content: content.clone(),
            });
            continue;
        }
        if lower_name == "tvpass.m3u" {
            inv.iptv_credentials.push(NamedArtifact {
                name: "tvpass".into(),
                source_file: rel.clone(),
                content: content.clone(),
            });
            inv.media_extras.push(MediaExtraApp {
                name: "tvpass-m3u".into(),
                source_file: rel.clone(),
                kind: "iptv".into(),
                port: None,
                config_content: content.clone(),
            });
            continue;
        }
        if lower_rel.contains("dispatcharr") && (lower_name == "nginx-default.conf" || lower_name == "uwsgi.ini") {
            inv.media_extras.push(MediaExtraApp {
                name: format!("dispatcharr-{file_name}"),
                source_file: rel.clone(),
                kind: "iptv".into(),
                port: Some(9191),
                config_content: content.clone(),
            });
            continue;
        }

        // 14. Immich
        if lower_rel.contains("immich") {
            let im = inv.immich.get_or_insert_with(|| ImmichConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name == ".env" || lower_name == "immich.env" {
                for (k, v) in parse_env_lines(content) {
                    match k.as_str() {
                        "UPLOAD_LOCATION" => im.upload_location = Some(v),
                        "DB_DATABASE_NAME" => im.db_name = Some(v),
                        _ => {}
                    }
                }
                im.source_file = rel.clone();
            } else if lower_name.contains("album") && lower_name.ends_with(".json") {
                im.albums_json = Some(content.clone());
            }
            continue;
        }

        // 15. Nextcloud
        if lower_rel.contains("nextcloud") && lower_name == "config.php" {
            inv.nextcloud = Some(parse_nextcloud_php(content, rel));
            continue;
        }

        // 16. RustDesk
        if lower_rel.contains("rustdesk") {
            let rd = rustdesk_builder.get_or_insert_with(|| RustDeskConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name == "id_ed25519" {
                rd.priv_key = Some(content.clone());
            } else if lower_name == "id_ed25519.pub" {
                rd.pub_key = Some(content.clone());
            } else if lower_name == "rustdesk.toml" {
                rd.raw_toml = Some(content.clone());
            }
            continue;
        }

        // 17. XMetaspace + Matrix Synapse + MAS + Coturn
        if lower_rel.contains("xmeta") {
            let xm = xmeta_builder.get_or_insert_with(|| XMetaConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            if lower_name.starts_with("homeserver.yaml") {
                xm.synapse_yaml = Some(content.clone());
            } else if lower_rel.contains("/mas/") && (lower_name == "config.yaml" || lower_name == "config.yml") {
                xm.mas_config = Some(content.clone());
            } else if lower_rel.contains("/mas/keys/") || lower_name.ends_with(".pem") || lower_name.ends_with(".key") {
                xm.mas_keys.push(NamedArtifact {
                    name: file_name.clone(),
                    source_file: rel.clone(),
                    content: content.clone(),
                });
            } else if lower_name == ".env" {
                xm.env_content = Some(content.clone());
            } else if lower_name == "turnserver.conf" {
                xm.coturn_conf = Some(content.clone());
            }
            continue;
        }
        if lower_name == "turnserver.conf" {
            let xm = xmeta_builder.get_or_insert_with(|| XMetaConfig {
                source_file: rel.clone(),
                ..Default::default()
            });
            xm.coturn_conf = Some(content.clone());
            continue;
        }

        // 18. WireGuard egress configs
        if (lower_rel.contains("wireguard") || lower_rel.contains("/wg/") || lower_rel.starts_with("wg/"))
            && lower_name.ends_with(".conf")
        {
            inv.wireguard_profiles.push(parse_wireguard(content, rel, &file_name));
            continue;
        }

        // 19. Storage (/etc/fstab, /etc/exports, /etc/samba/smb.conf)
        if lower_rel.ends_with("etc/fstab") || lower_rel == "fstab" {
            inv.storage.raw_fstab = Some(content.clone());
            for line in content.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                inv.storage.fstab_entries.push(t.to_string());
                if t.split_whitespace().nth(2) == Some("btrfs") {
                    inv.storage.btrfs_mounts.push(t.to_string());
                }
            }
            continue;
        }
        if lower_rel.ends_with("etc/exports") || lower_rel == "exports" {
            inv.storage.raw_exports = Some(content.clone());
            for line in content.lines() {
                let t = line.trim();
                if !t.is_empty() && !t.starts_with('#') {
                    inv.storage.nfs_exports.push(t.to_string());
                }
            }
            continue;
        }
        if lower_rel.ends_with("smb.conf") {
            inv.storage.smb_conf = Some(content.clone());
            continue;
        }

        // 20. Firewall (/etc/narwal/guard.nft)
        if lower_name == "guard.nft" || lower_name.ends_with(".nft") {
            inv.firewall = Some(NamedArtifact {
                name: file_name.clone(),
                source_file: rel.clone(),
                content: content.clone(),
            });
            continue;
        }

        // 21. Cron (/etc/cron.d/*, /var/spool/cron/crontabs/*, or crontab)
        if lower_rel.contains("cron.d/")
            || lower_rel.contains("crontabs/")
            || lower_name == "crontab"
        {
            inv.cron_jobs.extend(parse_crontab(content, rel));
            continue;
        }

        // 22. Ops tools & Agent workloads
        if lower_rel.contains("sys-monitor") && lower_name == "proxy.py" {
            inv.ops_tools.push(NamedArtifact {
                name: "glances-proxy".into(),
                source_file: rel.clone(),
                content: content.clone(),
            });
            continue;
        }
        if lower_rel.contains("narhorn")
            || lower_rel.contains("sexos-runner")
            || lower_rel.contains("dresby")
            || matches!(
                lower_name.as_str(),
                "tweet-fetcher.py" | "cf-proxy.py" | "iss-proxy.py" | "network-feed.py" | "x.env"
            )
        {
            let env_vars = if lower_name.ends_with(".env") {
                parse_env_lines(content)
            } else {
                BTreeMap::new()
            };
            inv.agents.push(AgentWorkloadRecord {
                name: file_name.clone(),
                source_file: rel.clone(),
                kind: if lower_rel.contains("narhorn") {
                    "narhorn".into()
                } else if lower_rel.contains("sexos-runner") {
                    "ci-runner".into()
                } else if lower_rel.contains("dresby") {
                    "dresby-staging".into()
                } else {
                    "poller".into()
                },
                ports: Vec::new(),
                env_vars,
                content: content.clone(),
            });
            continue;
        }

        // 24. Legacy auxiliary paths (acme/, tls/, s3/, dav/, iptv/, radicle/)
        if lower_rel.starts_with("acme/") || lower_rel.contains("/acme/") {
            inv.acme_accounts.push(NamedArtifact {
                name: stem,
                source_file: rel.clone(),
                content: content.clone(),
            });
        } else if lower_rel.starts_with("tls/") || lower_rel.contains("/tls/") {
            inv.tls_certs.push(NamedArtifact {
                name: file_name,
                source_file: rel.clone(),
                content: content.clone(),
            });
        } else if lower_rel.starts_with("s3/") || lower_rel.contains("/s3/") {
            inv.s3_credentials.push(NamedArtifact {
                name: stem,
                source_file: rel.clone(),
                content: content.clone(),
            });
        } else if lower_rel.starts_with("dav/") || lower_rel.contains("/dav/") {
            inv.dav_accounts.push(NamedArtifact {
                name: stem,
                source_file: rel.clone(),
                content: content.clone(),
            });
        } else if lower_rel.starts_with("iptv/") || lower_rel.contains("/iptv/") {
            inv.iptv_credentials.push(NamedArtifact {
                name: stem,
                source_file: rel.clone(),
                content: content.clone(),
            });
        } else if lower_rel.starts_with("radicle/")
            || lower_rel.contains("/radicle/")
            || lower_rel.contains(".radicle/")
        {
            let name = if lower_name == "radicle" || lower_rel.ends_with("keys/radicle") {
                format!("{}_radicle_key", host.as_str())
            } else {
                stem
            };
            inv.radicle_identities.push(NamedArtifact {
                name,
                source_file: rel.clone(),
                content: content.clone(),
            });
        }
    }

    // Group Caddy ACME/TLS entries per domain
    for (domain, files) in caddy_acme_grouped {
        let joined = serde_json::to_string_pretty(&files).unwrap_or_default();
        inv.acme_accounts.push(NamedArtifact {
            name: domain,
            source_file: files.first().map(|f| f.0.clone()).unwrap_or_default(),
            content: joined,
        });
    }
    for (domain, files) in caddy_tls_grouped {
        let joined = serde_json::to_string_pretty(&files).unwrap_or_default();
        inv.tls_certs.push(NamedArtifact {
            name: format!("{domain}.bundle"),
            source_file: files.first().map(|f| f.0.clone()).unwrap_or_default(),
            content: joined,
        });
    }

    // Finalize dual Headscale + Headplane
    for (_, mut hs) in headscale_map {
        if hs.instance_name == "headscale" {
            if let Some(ref hp) = headplane_yaml {
                hs.headplane_yaml = Some(hp.clone());
            }
        }
        inv.headscales.push(hs);
    }
    inv.headscales.sort_by(|a, b| a.instance_name.cmp(&b.instance_name));
    inv.headscale = inv.headscales.first().cloned();

    // Pick best qBittorrent.conf (prefer real [Preferences] / SavePath over nested config/ stub)
    if !qb_candidates.is_empty() {
        qb_candidates.sort_by_key(|q| {
            let mut score = 0i32;
            if q.save_path.is_some() {
                score += 10;
            }
            if q.raw_conf.contains("[Preferences]") {
                score += 5;
            }
            if !q.source_file.to_ascii_lowercase().contains("config/qbittorrent.conf") {
                score += 3;
            }
            if q.source_file.to_ascii_lowercase().contains("compose/media") {
                score += 2;
            }
            -score
        });
        inv.qbittorrent = qb_candidates.into_iter().next();
    }

    inv.gluetun = gluetun_builder;
    inv.rustdesk = rustdesk_builder;
    inv.xmeta = xmeta_builder;
}

fn container_kind_rank(kind: &str) -> u8 {
    match kind {
        "quadlet" => 0,
        "systemd" => 1,
        "compose" => 2,
        "podman" => 3,
        _ => 4,
    }
}

fn merge_container_fields(dst: &mut ContainerService, src: ContainerService) {
    if dst.image.is_empty() && !src.image.is_empty() {
        dst.image = src.image;
    }
    for p in src.ports {
        if !dst.ports.contains(&p) {
            dst.ports.push(p);
        }
    }
    for v in src.volumes {
        if !dst.volumes.contains(&v) {
            dst.volumes.push(v);
        }
    }
    for (k, v) in src.env {
        dst.env.entry(k).or_insert(v);
    }
    for n in src.networks {
        if !dst.networks.contains(&n) {
            dst.networks.push(n);
        }
    }
    for d in src.devices {
        if !dst.devices.contains(&d) {
            dst.devices.push(d);
        }
    }
    for cap in src.cap_add {
        if !dst.cap_add.contains(&cap) {
            dst.cap_add.push(cap);
        }
    }
    if dst.network_mode.is_none() {
        dst.network_mode = src.network_mode;
    }
    if dst.mem_limit.is_none() {
        dst.mem_limit = src.mem_limit;
    }
    if dst.pod.is_none() {
        dst.pod = src.pod;
    }
    if dst.state.is_none() {
        dst.state = src.state;
    }
}

fn finalize_inventory(inv: &mut MigrationInventory) {
    // Deduplicate containers by name, preferring quadlet/systemd provenance and merging missing fields.
    let mut deduped: Vec<ContainerService> = Vec::with_capacity(inv.containers.len());
    let mut index_by_name: BTreeMap<String, usize> = BTreeMap::new();
    for c in std::mem::take(&mut inv.containers) {
        if let Some(&idx) = index_by_name.get(&c.name) {
            let existing = &mut deduped[idx];
            if container_kind_rank(&c.source_kind) < container_kind_rank(&existing.source_kind) {
                let old = std::mem::replace(existing, c);
                merge_container_fields(existing, old);
            } else {
                merge_container_fields(existing, c);
            }
        } else {
            index_by_name.insert(c.name.clone(), deduped.len());
            deduped.push(c);
        }
    }
    inv.containers = deduped;

    // Sort and deduplicate diagnostics
    let has_opt_media = inv.containers.iter().any(|c| c.source_file.contains("opt/media"))
        || inv
            .gluetun
            .as_ref()
            .is_some_and(|g| g.source_file.contains("opt/media") || g.vpn_widget_py.is_some())
        || inv
            .systemd_units
            .iter()
            .any(|u| u.name == "podman-compose-media.service" && u.working_dir.as_deref() == Some("/opt/media"));
    let has_compose_media = inv
        .containers
        .iter()
        .any(|c| c.source_file.contains("compose/media") || c.volumes.iter().any(|v| v.contains("/opt/compose/media")));
    if inv.host == HostProfile::Narwal && has_opt_media && has_compose_media {
        inv.diagnostics.push(
            "drift: /opt/media (podman-compose-media.service / vpn-widget.py) vs /opt/compose/media (live pod_media mounts)"
                .into(),
        );
    }

    let has_sshfs_zima_mount = inv
        .systemd_units
        .iter()
        .any(|u| u.name == "zima-mount.service")
        || inv
            .ops_tools
            .iter()
            .any(|o| o.source_file.contains("zima-mount"));
    let has_nfsv3_fstab = inv
        .storage
        .fstab_entries
        .iter()
        .any(|l| l.contains("/srv/media/zima") && l.contains("nfsvers=3"));
    if inv.host == HostProfile::Narwal && (has_sshfs_zima_mount || has_nfsv3_fstab) {
        if has_nfsv3_fstab {
            inv.diagnostics.push(
                "drift: /srv/media/zima mount uses nfsvers=3 in fstab/autoheal vs nfsvers=4.2 in nfs-health-check.sh vs SSHFS in zima-mount.sh"
                    .into(),
            );
        }
    }

    for u in &inv.systemd_units {
        if u.name == "container-dispatcharr.service"
            && u.state.as_deref().is_some_and(|s| s.contains("failed"))
        {
            inv.diagnostics.push(
                "drift: container-dispatcharr.service is failed on narwal while tv.narwallagram.com proxies to 10.89.0.1:9191 (running on zima:9191)"
                    .into(),
            );
        }
    }

    for site in &inv.caddy_sites {
        if inv.host == HostProfile::Narwal
            && site.host.eq_ignore_ascii_case("requests.z.narwallagram.com")
            && site.upstreams.iter().any(|u| u.contains("172.39.0.7"))
        {
            let msg = "drift: requests.z.narwallagram.com forwards to local 172.39.0.7:5055 instead of zima 100.64.0.6:5055".to_string();
            if !inv.diagnostics.contains(&msg) {
                inv.diagnostics.push(msg);
            }
        }
    }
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

/// Extract Homarr `board`, `app`, `item`, `search_engine`, `integration`, and `media` blobs
/// from a local `db.sqlite` file using the pure-Rust read-only SQLite3 reader (`crate::sqlite`).
pub fn extract_homarr_sqlite_path(
    db_path: &Path,
    inv: &mut MigrationInventory,
    include_media: bool,
) -> Result<(), String> {
    let db = SqliteDb::open(db_path)?;
    extract_homarr_from_db(&db, inv, include_media)
}

fn read_first_matching_table(
    db: &SqliteDb,
    candidates: &[&str],
) -> Result<Option<Vec<crate::sqlite::SqliteTableRow>>, String> {
    for name in candidates {
        if db.has_table(name) {
            return db.read_table(name).map(Some);
        }
    }
    Ok(None)
}

pub fn extract_homarr_from_db(
    db: &SqliteDb,
    inv: &mut MigrationInventory,
    include_media: bool,
) -> Result<(), String> {
    let Some(board_rows) = read_first_matching_table(db, &["board", "boards"])? else {
        return Ok(());
    };
    let app_rows = read_first_matching_table(db, &["app", "apps"])?.unwrap_or_default();
    let item_rows = read_first_matching_table(db, &["item", "items"])?.unwrap_or_default();
    let se_rows =
        read_first_matching_table(db, &["search_engine", "search_engines"])?.unwrap_or_default();
    let int_rows =
        read_first_matching_table(db, &["integration", "integrations"])?.unwrap_or_default();

    let apps: Vec<HomarrAppRecord> = app_rows
        .iter()
        .map(|r| HomarrAppRecord {
            id: r.get_text("id").unwrap_or_default(),
            name: r.get_text("name").unwrap_or_default(),
            description: r.get_text("description"),
            icon_url: r.get_text("icon_url"),
            href: r.get_text("href"),
            ping_url: r.get_text("ping_url"),
        })
        .collect();

    let search_engines: Vec<HomarrSearchEngineRecord> = se_rows
        .iter()
        .map(|r| HomarrSearchEngineRecord {
            id: r.get_text("id").unwrap_or_default(),
            name: r.get_text("name").unwrap_or_default(),
            short: r.get_text("short").unwrap_or_default(),
            icon_url: r.get_text("icon_url"),
            url_template: r.get_text("url_template"),
            kind: r.get_text("type").unwrap_or_default(),
        })
        .collect();

    let integrations: Vec<HomarrIntegrationRecord> = int_rows
        .iter()
        .map(|r| HomarrIntegrationRecord {
            id: r.get_text("id").unwrap_or_default(),
            name: r.get_text("name").unwrap_or_default(),
            url: r.get_text("url").unwrap_or_default(),
            kind: r.get_text("kind").unwrap_or_default(),
            app_id: r.get_text("app_id"),
        })
        .collect();

    for br in board_rows {
        let board_id = br.get_text("id").unwrap_or_default();
        let items: Vec<HomarrItemRecord> = item_rows
            .iter()
            .filter(|ir| ir.get_text("board_id").as_deref() == Some(board_id.as_str()))
            .map(|ir| HomarrItemRecord {
                id: ir.get_text("id").unwrap_or_default(),
                board_id: board_id.clone(),
                kind: ir.get_text("kind").unwrap_or_default(),
                options: ir.get_text("options"),
                advanced_options: ir.get_text("advanced_options"),
            })
            .collect();

        inv.homarr_boards.push(HomarrBoardExport {
            id: board_id,
            name: br.get_text("name").unwrap_or_default(),
            source_file: Some("opt/homarr/db/db.sqlite".into()),
            page_title: br.get_text("page_title"),
            logo_image_url: br.get_text("logo_image_url"),
            favicon_image_url: br.get_text("favicon_image_url"),
            background_image_url: br.get_text("background_image_url"),
            background_image_attachment: br.get_text("background_image_attachment"),
            background_image_repeat: br.get_text("background_image_repeat"),
            background_image_size: br.get_text("background_image_size"),
            primary_color: br.get_text("primary_color"),
            secondary_color: br.get_text("secondary_color"),
            opacity: br.get_int("opacity"),
            item_radius: br.get_text("item_radius"),
            icon_color: br.get_text("icon_color"),
            custom_css: br.get_text("custom_css"),
            apps: apps.clone(),
            items,
            search_engines: search_engines.clone(),
            integrations: integrations.clone(),
        });
    }

    if include_media {
        if let Some(media_rows) = read_first_matching_table(db, &["media", "medias"])? {
            for mr in media_rows {
                let blob = mr.get_blob("content").unwrap_or(&[]);
                let size = mr
                    .get_int("size")
                    .map(|s| s.max(0) as u64)
                    .unwrap_or(blob.len() as u64);
                inv.homarr_media.push(HomarrMediaBlob {
                    id: mr.get_text("id").unwrap_or_default(),
                    name: mr.get_text("name").unwrap_or_else(|| "media.bin".into()),
                    content_type: mr
                        .get_text("content_type")
                        .unwrap_or_else(|| "application/octet-stream".into()),
                    size,
                    data_base64: encode_standard_base64(blob),
                });
            }
        }
    }

    Ok(())
}

fn encode_standard_base64(data: &[u8]) -> String {
    const STD_ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(STD_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(STD_ALPHABET[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(STD_ALPHABET[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(STD_ALPHABET[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Lightweight line-oriented Docker/Podman Compose parser (no external YAML dep required).
pub fn parse_compose(content: &str, source_file: &str) -> Vec<ContainerService> {
    parse_compose_with_env(content, source_file, None)
}

pub fn parse_compose_with_env(
    content: &str,
    source_file: &str,
    env_ctx: Option<&BTreeMap<String, String>>,
) -> Vec<ContainerService> {
    let mut services = Vec::new();
    let mut in_services = false;
    let mut svc_indent: Option<usize> = None;
    let mut prop_indent: Option<usize> = None;
    let mut current: Option<ContainerService> = None;
    let mut section = "";
    let mut multiline_command = false;

    let interp = |raw: &str| -> String { interpolate_env(raw, env_ctx) };

    for raw_line in content.lines() {
        let clean_line = strip_yaml_comment(raw_line);
        let trimmed = clean_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = clean_line.len() - clean_line.trim_start().len();

        if indent == 0 {
            if let Some(svc) = current.take() {
                services.push(svc);
            }
            in_services = trimmed == "services:";
            svc_indent = None;
            prop_indent = None;
            section = "";
            multiline_command = false;
            continue;
        }
        if !in_services {
            continue;
        }

        if svc_indent.is_none() {
            svc_indent = Some(indent);
        }
        if Some(indent) == svc_indent && trimmed.ends_with(':') {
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
            prop_indent = None;
            section = "";
            multiline_command = false;
            continue;
        }

        let Some(svc) = current.as_mut() else {
            continue;
        };
        if prop_indent.is_none() && indent > svc_indent.unwrap_or(0) {
            prop_indent = Some(indent);
        }

        if Some(indent) == prop_indent {
            multiline_command = false;
            if let Some(rest) = trimmed.strip_prefix("image:") {
                svc.image = interp(&unquote(rest.trim()));
                section = "";
            } else if let Some(rest) = trimmed.strip_prefix("container_name:") {
                let cname = interp(&unquote(rest.trim()));
                if !cname.is_empty() {
                    svc.name = cname;
                }
                section = "";
            } else if let Some(rest) = trimmed.strip_prefix("network_mode:") {
                svc.network_mode = Some(interp(&unquote(rest.trim())));
                section = "";
            } else if let Some(rest) = trimmed.strip_prefix("mem_limit:") {
                svc.mem_limit = Some(interp(&unquote(rest.trim())));
                section = "";
            } else if let Some(rest) = trimmed.strip_prefix("env_file:") {
                let rest = rest.trim();
                if rest.is_empty() {
                    section = "env_file";
                } else {
                    svc.env.insert("ENV_FILE".into(), interp(&unquote(rest)));
                    section = "";
                }
            } else if let Some(rest) = trimmed.strip_prefix("command:") {
                let r = rest.trim();
                if r.starts_with('>') || r.starts_with('|') || r.is_empty() {
                    multiline_command = true;
                    section = "command";
                } else {
                    section = "";
                }
            } else if trimmed == "ports:" {
                section = "ports";
            } else if trimmed == "volumes:" {
                section = "volumes";
            } else if trimmed == "environment:" {
                section = "environment";
            } else if trimmed == "networks:" {
                section = "networks";
            } else if trimmed == "devices:" {
                section = "devices";
            } else if trimmed == "cap_add:" {
                section = "cap_add";
            } else {
                section = "";
            }
        } else if indent > prop_indent.unwrap_or(0) {
            if multiline_command && section == "command" {
                continue;
            }
            let item = trimmed.strip_prefix("- ").map(str::trim);
            match section {
                "ports" => {
                    if let Some(p) = item {
                        svc.ports.push(interp(&unquote(p)));
                    }
                }
                "volumes" => {
                    if let Some(v) = item {
                        svc.volumes.push(interp(&unquote(v)));
                    }
                }
                "devices" => {
                    if let Some(d) = item {
                        svc.devices.push(interp(&unquote(d)));
                    }
                }
                "cap_add" => {
                    if let Some(c) = item {
                        svc.cap_add.push(interp(&unquote(c)));
                    }
                }
                "env_file" => {
                    if let Some(ef) = item {
                        svc.env.insert("ENV_FILE".into(), interp(&unquote(ef)));
                    }
                }
                "networks" => {
                    if let Some(n) = item {
                        svc.networks.push(interp(&unquote(n)));
                    } else if trimmed.ends_with(':') {
                        svc.networks
                            .push(trimmed.trim_end_matches(':').trim().to_string());
                    } else if let Some((k, v)) = trimmed.split_once(':') {
                        if k.trim() == "ipv4_address" {
                            svc.env.insert("STATIC_IP".into(), interp(&unquote(v.trim())));
                        }
                    }
                }
                "environment" => {
                    if let Some(kv) = item {
                        if let Some((k, v)) = kv.split_once('=') {
                            svc.env
                                .insert(unquote(k.trim()), interp(&unquote(v.trim())));
                        }
                    } else if let Some((k, v)) = trimmed.split_once(':') {
                        svc.env
                            .insert(unquote(k.trim()), interp(&unquote(v.trim())));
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

fn interpolate_env(raw: &str, env_ctx: Option<&BTreeMap<String, String>>) -> String {
    let Some(ctx) = env_ctx else {
        return raw.to_string();
    };
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        if let Some(end) = after.find('}') {
            let expr = &after[..end];
            let (var, default) = if let Some((v, d)) = expr.split_once(":-") {
                (v.trim(), Some(d))
            } else {
                (expr.trim(), None)
            };
            if let Some(val) = ctx.get(var) {
                out.push_str(val);
            } else if let Some(d) = default {
                out.push_str(d);
            } else {
                out.push_str("${");
                out.push_str(expr);
                out.push('}');
            }
            rest = &after[end + 1..];
        } else {
            out.push_str("${");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    for (i, ch) in line.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '#' => {
                if i == 0 || line[..i].ends_with(' ') || line[..i].ends_with('\t') {
                    return &line[..i];
                }
            }
            _ => {}
        }
    }
    line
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
                "Network" => svc.networks.push(v),
                "IP" => {
                    svc.env.insert("STATIC_IP".into(), v);
                }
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

/// Parse a `podman-generate-systemd` `container-*.service` unit file
/// (supports `\` line continuations, tab-separated, and space-separated `ExecStart=`).
pub fn parse_systemd_container_unit(
    content: &str,
    source_file: &str,
    file_name: &str,
) -> Option<ContainerService> {
    let empty = BTreeMap::new();
    parse_systemd_container_unit_with_cache(content, source_file, file_name, &empty)
}

pub fn parse_systemd_container_unit_with_cache(
    content: &str,
    source_file: &str,
    file_name: &str,
    text_cache: &BTreeMap<String, String>,
) -> Option<ContainerService> {
    let joined = join_systemd_continuations(content);
    let mut parsed_tokens: Option<(Vec<String>, usize)> = None;
    let mut unit_env: BTreeMap<String, String> = BTreeMap::new();
    let mut env_files: Vec<String> = Vec::new();
    let mut in_service = false;

    for line in joined.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with(';') {
            continue;
        }
        if t.starts_with('[') && t.ends_with(']') {
            in_service = t.eq_ignore_ascii_case("[Service]");
            continue;
        }
        if in_service {
            if let Some(rest) = t.strip_prefix("Environment=") {
                for tok in shell_split(rest.trim()) {
                    if let Some((ek, ev)) = tok.split_once('=') {
                        unit_env.insert(ek.trim().to_string(), unquote(ev));
                    }
                }
            } else if let Some(rest) = t.strip_prefix("EnvironmentFile=") {
                for tok in shell_split(rest.trim()) {
                    let clean_path = tok.trim_start_matches('-').trim();
                    if !clean_path.is_empty() {
                        env_files.push(clean_path.to_string());
                        let rel_key = clean_path.trim_start_matches('/');
                        if let Some(file_content) = text_cache.get(rel_key) {
                            for (ek, ev) in parse_env_lines(file_content) {
                                unit_env.insert(ek, ev);
                            }
                        }
                    }
                }
            }
        }
        if let Some(rest) = t.strip_prefix("ExecStart=") {
            if parsed_tokens.is_none() {
                let tokens = shell_split(rest.trim());
                if let Some(podman_pos) = tokens.iter().position(|tok| {
                    tok.trim_start_matches('-')
                        .rsplit('/')
                        .next()
                        == Some("podman")
                }) {
                    if let Some(rel_run) =
                        tokens[podman_pos + 1..].iter().position(|tok| tok == "run")
                    {
                        parsed_tokens = Some((tokens, podman_pos + 1 + rel_run));
                    }
                }
            }
        }
    }
    let (tokens, run_pos) = parsed_tokens?;
    let args = &tokens[run_pos + 1..];

    let default_name = file_name
        .strip_prefix("container-")
        .unwrap_or(file_name)
        .strip_suffix(".service")
        .unwrap_or(file_name)
        .to_string();

    let mut svc = ContainerService {
        name: default_name,
        source_file: source_file.into(),
        source_kind: "systemd".into(),
        ..Default::default()
    };
    for (k, v) in &unit_env {
        svc.env.insert(k.clone(), v.clone());
    }
    if !env_files.is_empty() {
        svc.env.insert("ENVIRONMENT_FILE".into(), env_files.join(","));
    }

    let value_flags = [
        "--cidfile",
        "--conmon-pidfile",
        "--sdnotify",
        "--cgroups",
        "--cgroupns",
        "--log-driver",
        "--log-opt",
        "--restart",
        "--name",
        "--network",
        "--net",
        "-p",
        "--publish",
        "-v",
        "--volume",
        "--mount",
        "--tmpfs",
        "-e",
        "--env",
        "--env-file",
        "--device",
        "--cap-add",
        "--cap-drop",
        "-m",
        "--memory",
        "--memory-swap",
        "--memory-reservation",
        "--shm-size",
        "--stop-timeout",
        "--stop-signal",
        "--timeout",
        "--pull",
        "--security-opt",
        "--group-add",
        "--add-host",
        "--label",
        "--label-file",
        "--annotation",
        "--pids-limit",
        "--cpu-shares",
        "--cpus",
        "--cpuset-cpus",
        "--blkio-weight",
        "--ulimit",
        "--tz",
        "--health-cmd",
        "--health-interval",
        "--health-retries",
        "--health-timeout",
        "--health-start-period",
        "--health-on-failure",
        "--ip",
        "--ip6",
        "--mac-address",
        "--dns",
        "--dns-search",
        "--dns-opt",
        "--pid",
        "--ipc",
        "--uts",
        "--userns",
        "--uidmap",
        "--gidmap",
        "--subuidname",
        "--subgidname",
        "--sysctl",
        "--secret",
        "--pod",
        "--pod-id-file",
        "--platform",
        "--arch",
        "--os",
        "--variant",
        "-u",
        "--user",
        "-w",
        "--workdir",
        "--entrypoint",
        "--hostname",
        "-h",
    ];

    let mut i = 0usize;
    while i < args.len() {
        let tok = &args[i];
        if let Some((flag, val)) = tok.split_once('=') {
            match flag {
                "--name" => svc.name = val.to_string(),
                "--network" | "--net" => svc.networks.push(val.to_string()),
                "-p" | "--publish" => svc.ports.push(val.to_string()),
                "-v" | "--volume" => svc.volumes.push(val.to_string()),
                "--device" => svc.devices.push(val.to_string()),
                "--cap-add" => svc.cap_add.push(val.to_string()),
                "-m" | "--memory" => svc.mem_limit = Some(val.to_string()),
                "--pod" => svc.pod = Some(val.to_string()),
                "-e" | "--env" => {
                    if let Some((ek, ev)) = val.split_once('=') {
                        svc.env.insert(ek.to_string(), unquote(ev));
                    } else if let Some(ev) = unit_env.get(val) {
                        svc.env.insert(val.to_string(), ev.clone());
                    }
                }
                "--env-file" => {
                    let rel_key = val.trim_start_matches('/');
                    if let Some(fc) = text_cache.get(rel_key) {
                        for (ek, ev) in parse_env_lines(fc) {
                            svc.env.insert(ek, ev);
                        }
                    }
                }
                _ => {}
            }
            i += 1;
            continue;
        }
        if value_flags.contains(&tok.as_str()) {
            let next = args.get(i + 1).cloned().unwrap_or_default();
            match tok.as_str() {
                "--name" => svc.name = next,
                "--network" | "--net" => svc.networks.push(next),
                "-p" | "--publish" => svc.ports.push(next),
                "-v" | "--volume" => svc.volumes.push(next),
                "--device" => svc.devices.push(next),
                "--cap-add" => svc.cap_add.push(next),
                "-m" | "--memory" => svc.mem_limit = Some(next),
                "--pod" => svc.pod = Some(next),
                "-e" | "--env" => {
                    if let Some((ek, ev)) = next.split_once('=') {
                        svc.env.insert(ek.to_string(), unquote(ev));
                    } else if let Some(ev) = unit_env.get(&next) {
                        svc.env.insert(next, ev.clone());
                    }
                }
                "--env-file" => {
                    let rel_key = next.trim_start_matches('/');
                    if let Some(fc) = text_cache.get(rel_key) {
                        for (ek, ev) in parse_env_lines(fc) {
                            svc.env.insert(ek, ev);
                        }
                    }
                }
                _ => {}
            }
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        // First non-flag token is the image name!
        svc.image = tok.clone();
        break;
    }

    if svc.image.is_empty() {
        None
    } else {
        Some(svc)
    }
}

pub fn parse_systemd_unit(content: &str, source_file: &str, file_name: &str) -> Option<SystemdUnitRecord> {
    let lower = file_name.to_ascii_lowercase();
    let kind = if lower.ends_with(".timer") {
        "timer"
    } else if lower.ends_with(".automount") {
        "automount"
    } else if lower.ends_with(".mount") {
        "mount"
    } else if lower.ends_with(".service") {
        "service"
    } else {
        return None;
    };

    let joined = join_systemd_continuations(content);
    let mut exec_start = None;
    let mut on_calendar = None;
    let mut working_dir = None;
    for line in joined.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("ExecStart=") {
            exec_start = Some(v.trim().to_string());
        } else if let Some(v) = t.strip_prefix("OnCalendar=") {
            on_calendar = Some(v.trim().to_string());
        } else if let Some(v) = t.strip_prefix("OnUnitActiveSec=") {
            if on_calendar.is_none() {
                on_calendar = Some(format!("every:{}", v.trim()));
            }
        } else if let Some(v) = t.strip_prefix("WorkingDirectory=") {
            working_dir = Some(v.trim().to_string());
        }
    }

    Some(SystemdUnitRecord {
        name: file_name.to_string(),
        source_file: source_file.into(),
        kind: kind.into(),
        state: None,
        enabled: None,
        exec_start,
        on_calendar,
        working_dir,
        raw_unit: content.into(),
    })
}

fn join_systemd_continuations(content: &str) -> String {
    let mut out = String::with_capacity(content.len());
    let mut continuing = false;
    for raw in content.lines() {
        let line = raw.trim_end_matches('\r');
        if continuing {
            out.push(' ');
            let part = line.trim_start();
            if let Some(stripped) = part.strip_suffix('\\') {
                out.push_str(stripped);
                continuing = true;
            } else {
                out.push_str(part);
                out.push('\n');
                continuing = false;
            }
        } else if let Some(stripped) = line.strip_suffix('\\') {
            out.push_str(stripped);
            continuing = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn shell_split(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut in_token = false;

    for ch in s.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            in_token = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == '\\' && q == '"' {
                escaped = true;
            } else if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            in_token = true;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                in_token = true;
            }
            '"' | '\'' => {
                quote = Some(ch);
                in_token = true;
            }
            c if c.is_whitespace() => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            c => {
                cur.push(c);
                in_token = true;
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

fn synthesize_navidrome_from_env(env: &BTreeMap<String, String>, source_file: &str) -> NavidromeConfig {
    let lb_enabled = env
        .get("ND_LISTENBRAINZ_ENABLED")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let lb_token = env
        .get("ND_LISTENBRAINZ_TOKEN")
        .cloned()
        .filter(|s| !s.is_empty());
    NavidromeConfig {
        source_file: source_file.into(),
        music_folder: env.get("ND_MUSICFOLDER").cloned(),
        port: env.get("ND_PORT").and_then(|p| p.parse().ok()),
        base_url: env.get("ND_BASEURL").cloned().filter(|s| !s.is_empty()),
        scrobble_enabled: lb_enabled || lb_token.is_some(),
        listenbrainz_url: env.get("ND_LISTENBRAINZ_BASEURL").cloned(),
        listenbrainz_token: lb_token,
    }
}

/// Parse a Caddyfile into reverse-proxy, redirect, and static file site blocks,
/// supporting nested global `{ servers { ... } }` blocks, multi-label headers,
/// `@blocked` tailnet ACLs, `redir`, `file_server`, nested `reverse_proxy { ... }`,
/// and `import` resolution.
pub fn parse_caddyfile(content: &str, source_file: &str) -> Vec<CaddySite> {
    let empty = BTreeMap::new();
    parse_caddyfile_with_imports(content, source_file, &empty)
}

pub fn parse_caddyfile_with_imports(
    content: &str,
    source_file: &str,
    text_cache: &BTreeMap<String, String>,
) -> Vec<CaddySite> {
    let mut visited = BTreeSet::new();
    parse_caddyfile_recursive(content, source_file, text_cache, &mut visited, 0)
}

fn parse_caddyfile_recursive(
    content: &str,
    source_file: &str,
    text_cache: &BTreeMap<String, String>,
    visited: &mut BTreeSet<String>,
    recursion_depth: usize,
) -> Vec<CaddySite> {
    if recursion_depth > 16 || !visited.insert(source_file.to_string()) {
        return Vec::new();
    }
    let mut sites = Vec::new();
    let mut global_email: Option<String> = None;
    let mut active_sites: Vec<CaddySite> = Vec::new();
    let mut in_global = false;
    let mut depth = 0i32;
    let mut rp_block_depth: Option<i32> = None;

    for raw in content.lines() {
        let line = strip_caddy_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if depth == 0 && (line == "{" || line.starts_with('{')) {
            if let Some(email_idx) = line.find("email ") {
                let rest = line[email_idx + 6..]
                    .split(|c: char| c.is_whitespace() || c == '}')
                    .next()
                    .unwrap_or("");
                if !rest.is_empty() {
                    global_email = Some(rest.to_string());
                }
            }
            let opens = line.chars().filter(|&c| c == '{').count() as i32;
            let closes = line.chars().filter(|&c| c == '}').count() as i32;
            depth = opens - closes;
            if depth > 0 {
                in_global = true;
            } else {
                depth = 0;
                in_global = false;
            }
            continue;
        }
        if in_global {
            if let Some(rest) = line.strip_prefix("email ") {
                global_email = Some(rest.trim().to_string());
            }
            let opens = line.chars().filter(|&c| c == '{').count() as i32;
            let closes = line.chars().filter(|&c| c == '}').count() as i32;
            depth += opens - closes;
            if depth <= 0 {
                in_global = false;
                depth = 0;
            }
            continue;
        }

        let mut line_to_parse = line;
        if depth == 0 {
            if let Some(imp) = line.strip_prefix("import ") {
                let imp_target = imp
                    .trim()
                    .trim_matches(|c| matches!(c, '"' | '\''))
                    .trim_start_matches('/');
                if let Some((imp_path, imp_content)) =
                    resolve_caddy_import(imp_target, source_file, text_cache)
                {
                    sites.extend(parse_caddyfile_recursive(
                        imp_content,
                        imp_path,
                        text_cache,
                        visited,
                        recursion_depth + 1,
                    ));
                }
                continue;
            }
            if let Some(brace_idx) = line.find('{') {
                let header = line[..brace_idx].trim();
                let labels: Vec<String> = header
                    .split(',')
                    .flat_map(|part| part.split_whitespace())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                active_sites = labels
                    .into_iter()
                    .map(|host| CaddySite {
                        host,
                        upstreams: Vec::new(),
                        tls_email: global_email.clone(),
                        source_file: source_file.into(),
                        access_gate: "public".into(),
                        kind: "proxy".into(),
                        root_dir: None,
                    })
                    .collect();
                depth = 1;
                rp_block_depth = None;
                let after_brace = line[brace_idx + 1..].trim();
                if after_brace.is_empty() {
                    continue;
                }
                if after_brace == "}" {
                    depth = 0;
                    sites.append(&mut active_sites);
                    continue;
                }
                line_to_parse = after_brace;
                // Adjust depth so counting opens/closes on `after_brace` includes the opening `{` already counted:
                depth = 1;
            }
        }

        if !active_sites.is_empty() {
            let opens = line_to_parse.chars().filter(|&c| c == '{').count() as i32;
            let closes = line_to_parse.chars().filter(|&c| c == '}').count() as i32;
            let inner = line_to_parse.trim_end_matches('}').trim();

            if inner.starts_with("@blocked")
                && (inner.contains("remote_ip") || inner.contains("100.64.0.0"))
            {
                for s in &mut active_sites {
                    s.access_gate = "tailnet".into();
                }
            } else if inner == "reverse_proxy {" || inner.starts_with("reverse_proxy ") {
                let rest = inner.strip_prefix("reverse_proxy").unwrap_or("").trim();
                let mut found = Vec::new();
                for tok in rest.split_whitespace() {
                    if tok.starts_with('{') {
                        break;
                    }
                    if !tok.starts_with('/') && !tok.starts_with('@') {
                        found.push(tok.to_string());
                    }
                }
                for s in &mut active_sites {
                    s.upstreams.extend(found.clone());
                }
                if opens > closes {
                    rp_block_depth = Some(depth + opens - closes);
                }
            } else if rp_block_depth.is_some() && inner.starts_with("to ") {
                let rest = inner.strip_prefix("to ").unwrap_or("");
                let found: Vec<String> = rest
                    .split_whitespace()
                    .filter(|t| !t.starts_with('{') && !t.starts_with('}'))
                    .map(str::to_string)
                    .collect();
                for s in &mut active_sites {
                    s.upstreams.extend(found.clone());
                }
            } else if let Some(rest) = inner.strip_prefix("redir ") {
                let target = rest
                    .split_whitespace()
                    .find(|t| !t.starts_with('@') && *t != "/" && t.parse::<u16>().is_err())
                    .map(str::to_string);
                for s in &mut active_sites {
                    if s.upstreams.is_empty() && s.kind == "proxy" {
                        s.kind = "redirect".into();
                    }
                    if let Some(ref t) = target {
                        if s.upstreams.is_empty() {
                            s.upstreams.push(t.clone());
                        }
                    }
                }
            } else if let Some(rest) = inner.strip_prefix("root ") {
                let dir = rest.split_whitespace().last().unwrap_or("").to_string();
                if !dir.is_empty() {
                    for s in &mut active_sites {
                        if s.root_dir.is_none() {
                            s.root_dir = Some(dir.clone());
                        }
                    }
                }
            } else if inner == "file_server" || inner.starts_with("file_server ") {
                for s in &mut active_sites {
                    if s.upstreams.is_empty() {
                        s.kind = "static".into();
                    }
                }
            } else if inner.starts_with("respond ") {
                for s in &mut active_sites {
                    if s.upstreams.is_empty() && s.kind == "proxy" && !inner.contains("403") {
                        s.kind = "respond".into();
                    }
                }
            } else if let Some(rest) = inner.strip_prefix("tls ") {
                let first = rest.split_whitespace().next().unwrap_or("");
                if first.contains('@') {
                    for s in &mut active_sites {
                        s.tls_email = Some(first.to_string());
                    }
                }
            }

            depth += opens - closes;
            if let Some(rpd) = rp_block_depth {
                if depth < rpd {
                    rp_block_depth = None;
                }
            }
            if depth <= 0 {
                depth = 0;
                rp_block_depth = None;
                sites.append(&mut active_sites);
            }
        }
    }
    visited.remove(source_file);
    sites
}

fn strip_caddy_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (i, ch) in line.char_indices() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            let prev_is_ws = i == 0 || line[..i].chars().next_back().is_some_and(char::is_whitespace);
            if prev_is_ws {
                return &line[..i];
            }
        }
    }
    line
}

fn resolve_caddy_import<'a>(
    imp_target: &str,
    source_file: &str,
    text_cache: &'a BTreeMap<String, String>,
) -> Option<(&'a str, &'a str)> {
    let clean = imp_target
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\''))
        .trim_start_matches('/');
    if clean.is_empty() || clean.contains('*') {
        return None;
    }
    let imp_name = Path::new(clean)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    if imp_name.is_empty() || imp_name == "." || imp_name == ".." {
        return None;
    }
    let suffix = format!("/{clean}");
    for (k, v) in text_cache {
        if k == source_file {
            continue;
        }
        if k == clean || k.ends_with(&suffix) {
            return Some((k.as_str(), v.as_str()));
        }
    }
    for (k, v) in text_cache {
        if k == source_file {
            continue;
        }
        let k_name = Path::new(k)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if k_name == imp_name {
            return Some((k.as_str(), v.as_str()));
        }
    }
    None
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
            cfg.upstreams
                .push(unquote(trimmed.trim_start_matches("- ").trim()));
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
    let mut section = "";
    let mut in_derp_server = false;
    let mut in_split = false;
    let mut in_extra = false;
    let mut current_split_dom: Option<String> = None;
    let mut pending_extra_name: Option<String> = None;

    for raw in content.lines() {
        let clean = strip_yaml_comment(raw);
        let trimmed = clean.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = clean.len() - clean.trim_start().len();
        if indent == 0 {
            in_derp_server = false;
            in_split = false;
            in_extra = false;
            current_split_dom = None;
            pending_extra_name = None;
            if trimmed.ends_with(':') {
                section = trimmed.trim_end_matches(':');
            } else {
                section = "";
            }
        }

        if let Some(v) = trimmed.strip_prefix("server_url:") {
            hs.server_url = Some(unquote(v.trim()));
        } else if let Some(v) = trimmed.strip_prefix("listen_addr:") {
            if hs.listen_addr.is_none() {
                hs.listen_addr = Some(unquote(v.trim()));
            }
        } else if let Some(v) = trimmed.strip_prefix("base_domain:") {
            hs.base_domain = Some(unquote(v.trim()));
        } else if trimmed == "prefixes:" {
            section = "prefixes";
        } else if section == "prefixes" {
            if let Some(v) = trimmed.strip_prefix("v4:") {
                let p = unquote(v.trim());
                if !hs.ip_prefixes.contains(&p) {
                    hs.ip_prefixes.push(p);
                }
            } else if let Some(v) = trimmed.strip_prefix("v6:") {
                let p = unquote(v.trim());
                if !hs.ip_prefixes.contains(&p) {
                    hs.ip_prefixes.push(p);
                }
            }
        } else if section == "derp" {
            if trimmed == "server:" {
                in_derp_server = true;
            } else if in_derp_server {
                if let Some(v) = trimmed.strip_prefix("region_id:") {
                    hs.derp_region_id = v.trim().parse().ok();
                } else if let Some(v) = trimmed.strip_prefix("stun_listen_addr:") {
                    let s = unquote(v.trim());
                    if let Some((_, p)) = s.rsplit_once(':') {
                        hs.stun_port = p.parse().ok();
                    }
                } else if indent <= 2 && trimmed.ends_with(':') {
                    in_derp_server = false;
                }
            }
        } else if section == "dns" {
            if trimmed == "split:" {
                in_split = true;
                in_extra = false;
            } else if trimmed == "extra_records:" {
                in_extra = true;
                in_split = false;
            } else if in_split {
                if indent <= 4 && trimmed.ends_with(':') {
                    in_split = false;
                } else if let Some((k, v)) = trimmed.split_once(':') {
                    let k = unquote(k.trim());
                    let v = v.trim();
                    if v.starts_with('[') && v.ends_with(']') {
                        let ips: Vec<String> = v[1..v.len() - 1]
                            .split(',')
                            .map(|s| unquote(s.trim()))
                            .filter(|s| !s.is_empty())
                            .collect();
                        hs.split_dns.insert(k, ips);
                        current_split_dom = None;
                    } else if v.is_empty() {
                        current_split_dom = Some(k);
                    }
                } else if let Some(ip) = trimmed.strip_prefix("- ") {
                    if let Some(ref dom) = current_split_dom {
                        hs.split_dns
                            .entry(dom.clone())
                            .or_default()
                            .push(unquote(ip.trim()));
                    }
                }
            } else if in_extra {
                if indent <= 4 && trimmed.ends_with(':') && !trimmed.starts_with('-') {
                    in_extra = false;
                } else if let Some(n) = trimmed.strip_prefix("- name:") {
                    pending_extra_name = Some(unquote(n.trim()));
                } else if let Some(v) = trimmed.strip_prefix("value:") {
                    if let Some(name) = pending_extra_name.take() {
                        hs.extra_records.push((name, unquote(v.trim())));
                    }
                }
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

pub fn parse_bazarr_yaml(content: &str, source_file: &str) -> ArrServiceConfig {
    let mut cfg = ArrServiceConfig {
        app: "bazarr".into(),
        source_file: source_file.into(),
        port: Some(6767),
        instance_name: Some("Bazarr".into()),
        ..Default::default()
    };
    let mut section = "";
    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if indent == 0 && trimmed.ends_with(':') {
            section = trimmed.trim_end_matches(':');
            continue;
        }
        if section == "auth" {
            if let Some(v) = trimmed.strip_prefix("apikey:") {
                let key = unquote(v.trim());
                if !key.is_empty() && key != "null" {
                    cfg.api_key = Some(key);
                }
            }
        } else if section == "general" {
            if let Some(v) = trimmed.strip_prefix("port:") {
                if let Ok(p) = v.trim().parse() {
                    cfg.port = Some(p);
                }
            } else if let Some(v) = trimmed.strip_prefix("base_url:") {
                let u = unquote(v.trim());
                if !u.is_empty() {
                    cfg.url_base = Some(u);
                }
            } else if let Some(v) = trimmed.strip_prefix("instance_name:") {
                let name = unquote(v.trim());
                if !name.is_empty() {
                    cfg.instance_name = Some(name);
                }
            }
        }
    }
    cfg
}

pub fn parse_jackett_json(content: &str, source_file: &str) -> ArrServiceConfig {
    let val: serde_json::Value = serde_json::from_str(content).unwrap_or_default();
    ArrServiceConfig {
        app: "jackett".into(),
        source_file: source_file.into(),
        api_key: val.get("APIKey").and_then(|v| v.as_str()).map(str::to_string),
        port: val
            .get("Port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16)
            .or(Some(9117)),
        url_base: val
            .get("BasePathOverride")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        instance_name: Some("Jackett".into()),
    }
}

pub fn parse_seerr_json(content: &str, source_file: &str) -> ArrServiceConfig {
    let val: serde_json::Value = serde_json::from_str(content).unwrap_or_default();
    let main = val.get("main");
    ArrServiceConfig {
        app: "seerr".into(),
        source_file: source_file.into(),
        api_key: main
            .and_then(|m| m.get("apiKey"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        port: Some(5055),
        url_base: None,
        instance_name: main
            .and_then(|m| m.get("applicationTitle"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or_else(|| Some("Seerr".into())),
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

pub fn parse_crontab(content: &str, source: &str) -> Vec<CronJobRecord> {
    let mut jobs = Vec::new();
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() >= 2 && parts[0].starts_with('@') {
            jobs.push(CronJobRecord {
                source: source.into(),
                schedule: parts[0].into(),
                command: parts[1..].join(" "),
            });
        } else if parts.len() >= 6 {
            jobs.push(CronJobRecord {
                source: source.into(),
                schedule: parts[0..5].join(" "),
                command: parts[5..].join(" "),
            });
        }
    }
    jobs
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

fn build_readonly_ssh_python_script(host: &str, include_homarr_media: bool) -> String {
    let inc_media = if include_homarr_media { "True" } else { "False" };
    format!(
        r###"import base64, glob, json, os, sqlite3, subprocess

HOST = {host:?}
INCLUDE_MEDIA = {inc_media}

def run_cmd(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10)
        return p.stdout if p.returncode == 0 else ""
    except Exception:
        return ""

containers = []
raw_ps = run_cmd(["podman", "ps", "-a", "--format", "json"])
if raw_ps.strip():
    try:
        for item in json.loads(raw_ps):
            names = item.get("Names") or []
            name = names[0] if isinstance(names, list) and names else str(item.get("Name") or "")
            ports = []
            for p in (item.get("Ports") or []):
                if isinstance(p, dict):
                    hp = p.get("host_port")
                    cp = p.get("container_port")
                    proto = p.get("protocol", "tcp")
                    if hp and cp:
                        ports.append(f"{{hp}}:{{cp}}/{{proto}}")
            mounts = []
            for m in (item.get("Mounts") or []):
                if isinstance(m, str):
                    mounts.append(m)
                elif isinstance(m, dict):
                    src = m.get("Source", "")
                    dst = m.get("Destination", "")
                    if src or dst:
                        mounts.append(f"{{src}}:{{dst}}")
            nets = list((item.get("Networks") or [])) if isinstance(item.get("Networks"), list) else []
            containers.append({{
                "name": name,
                "image": str(item.get("Image") or ""),
                "state": str(item.get("State") or ""),
                "pod": str(item.get("PodName") or item.get("Pod") or ""),
                "ports": ports,
                "mounts": mounts,
                "networks": nets,
            }})
    except Exception:
        pass

systemd_states = []
unit_enabled = {{}}
raw_uf = run_cmd(["systemctl", "list-unit-files", "--all", "--output=json"])
if raw_uf.strip():
    try:
        for u in json.loads(raw_uf):
            unit_enabled[u.get("unit_file", "")] = u.get("state", "")
    except Exception:
        pass
raw_units = run_cmd(["systemctl", "list-units", "--all", "--output=json"])
if raw_units.strip():
    try:
        for u in json.loads(raw_units):
            uname = u.get("unit", "")
            systemd_states.append({{
                "unit": uname,
                "active": u.get("active", ""),
                "sub": u.get("sub", ""),
                "enabled": unit_enabled.get(uname, ""),
            }})
    except Exception:
        pass

crontabs = []
raw_cron = run_cmd(["crontab", "-l"])
for line in raw_cron.splitlines():
    t = line.strip()
    if not t or t.startswith("#"):
        continue
    parts = t.split()
    if len(parts) >= 2 and parts[0].startswith("@"):
        crontabs.append({{"source": "root-crontab", "schedule": parts[0], "command": " ".join(parts[1:])}})
    elif len(parts) >= 6:
        crontabs.append({{"source": "root-crontab", "schedule": " ".join(parts[:5]), "command": " ".join(parts[5:])}})

patterns = [
    "/etc/containers/systemd/*.container",
    "/etc/systemd/system/*.service",
    "/etc/systemd/system/*.timer",
    "/etc/systemd/system/*.mount",
    "/etc/systemd/system/*.automount",
    "/lib/systemd/system/headscale.service",
    "/etc/caddy/Caddyfile",
    "/etc/caddy/Caddyfile.*",
    "/etc/caddy/config/*.caddy",
    "/opt/caddy-zima/Caddyfile",
    "/opt/caddy-zima/data/caddy/pki/**/*",
    "/opt/caddy-zima/data/caddy/acme/**/*",
    "/opt/caddy-zima/data/caddy/certificates/**/*",
    "/var/lib/caddy/*theme.*",
    "/var/lib/caddy/caddy/acme/**/*",
    "/var/lib/caddy/caddy/certificates/**/*",
    "/var/lib/caddy/.local/share/caddy/pki/**/*",
    "/etc/headscale/*",
    "/etc/headscale-sexos/*",
    "/etc/headplane/config.yaml",
    "/var/lib/headscale/noise_private.key",
    "/var/lib/headscale/derp_server_private.key",
    "/var/lib/headscale-sexos/noise.key",
    "/opt/adguard/conf/AdGuardHome.yaml",
    "/opt/compose/media/compose.yaml",
    "/opt/compose/media/.env",
    "/opt/compose/media/gluetun/piaportforward.json",
    "/opt/compose/media/jackett/Jackett/ServerConfig.json",
    "/opt/compose/media/bazarr/config/config.yaml",
    "/opt/compose/media/seerr/settings.json",
    "/opt/compose/media/qbittorrent/qBittorrent/qBittorrent.conf",
    "/opt/compose/media/*/config.xml",
    "/opt/media/compose.yaml",
    "/opt/media/.env",
    "/opt/media/vpn-widget.py",
    "/opt/media/pf-sync.sh",
    "/opt/media/gluetun/piaportforward.json",
    "/opt/media/gluetun/dedicated_ip_token",
    "/opt/media/bazarr/config/config.yaml",
    "/opt/media/seerr/settings.json",
    "/opt/media/qbittorrent/qBittorrent/qBittorrent.conf",
    "/opt/media/*/config.xml",
    "/opt/qui/config.toml",
    "/opt/immich/compose.yaml",
    "/opt/immich/.env",
    "/var/lib/containers/storage/volumes/nextcloud_html/_data/config/config.php",
    "/opt/rustdesk/compose.yaml",
    "/opt/rustdesk/id_ed25519",
    "/opt/rustdesk/id_ed25519.pub",
    "/opt/rustdesk/.config/rustdesk/RustDesk.toml",
    "/opt/xmeta/deploy/narwal/docker-compose.yml",
    "/opt/xmeta/deploy/narwal/.env",
    "/opt/xmeta/deploy/narwal/synapse/homeserver.yaml*",
    "/opt/xmeta/runtime/mas/config.yaml",
    "/opt/xmeta/runtime/mas/keys/*",
    "/opt/dresby/repo/infra/container-hardening/podman-pods/*.yaml",
    "/opt/dresby/shared/staging/ofelia/config.ini",
    "/opt/dispatcharr/docker-compose.yml",
    "/opt/dispatcharr/nginx-default.conf",
    "/opt/dispatcharr/uwsgi.ini",
    "/opt/TVPass.m3u",
    "/var/lib/jellyfin/config/config/*.xml",
    "/var/lib/jellyfin/config/*.xml",
    "/opt/jellyfin-proxy/proxy.py",
    "/opt/navidrome-proxy/proxy.py",
    "/opt/sys-monitor/proxy.py",
    "/var/lib/kavita/config/appsettings.json",
    "/srv/media/radicle/.radicle/config.json",
    "/srv/media/radicle/.radicle/keys/radicle",
    "/etc/narwal/guard.nft",
    "/etc/fstab",
    "/etc/exports",
    "/etc/samba/smb.conf",
    "/etc/cron.d/*",
    "/etc/sexos-runner/runner.env",
    "/etc/narhorn/bridge.env",
    "/etc/narwal/x.env",
    "/opt/tweet-fetcher.py",
    "/opt/cf-proxy.py",
    "/opt/iss-proxy.py",
    "/opt/network-feed.py",
    "/root/dograh/podman-compose.yaml",
    "/root/dograh/nginx-proxy/default.conf",
]

seen_paths = set()
files = []
for pat in patterns:
    for path in sorted(glob.glob(pat, recursive=True)):
        if path in seen_paths or ".wants/" in path:
            continue
        if os.path.islink(path) and os.path.realpath(path) == "/dev/null":
            continue
        if not os.path.isfile(path):
            continue
        lower = path.lower()
        if ".bak" in lower or lower.endswith(".lock") or lower.endswith(".sqlite") or lower.endswith(".db"):
            continue
        seen_paths.add(path)
        try:
            if os.path.getsize(path) > 4 * 1024 * 1024:
                continue
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                files.append({{"rel_path": path.lstrip("/"), "content": f.read()}})
        except Exception:
            pass

homarr = None
db_path = "/opt/homarr/db/db.sqlite"
if os.path.isfile(db_path):
    try:
        conn = sqlite3.connect(f"file:{{db_path}}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        tables = {{r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}}
        def pick_tbl(*names):
            for n in names:
                if n in tables:
                    return n
            return None
        def rows_for(tbl, sql_cols):
            if not tbl:
                return []
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({{tbl}})").fetchall()]
            sel = [c for c in sql_cols if c in cols]
            if not sel:
                return []
            return [dict(r) for r in conn.execute(f"SELECT {{', '.join(sel)}} FROM {{tbl}}").fetchall()]

        apps = rows_for(pick_tbl("app", "apps"), ["id", "name", "description", "icon_url", "href", "ping_url"])
        items_all = rows_for(pick_tbl("item", "items"), ["id", "board_id", "kind", "options", "advanced_options"])
        search_engines = []
        for d in rows_for(pick_tbl("search_engine", "search_engines"), ["id", "name", "short", "icon_url", "url_template", "type"]):
            d["kind"] = d.pop("type", "")
            search_engines.append(d)
        integrations = rows_for(pick_tbl("integration", "integrations"), ["id", "name", "url", "kind", "app_id"])
        boards = []
        board_cols = [
            "id", "name", "page_title", "logo_image_url", "favicon_image_url", "background_image_url",
            "background_image_attachment", "background_image_repeat", "background_image_size",
            "primary_color", "secondary_color", "opacity", "item_radius", "icon_color", "custom_css",
        ]
        for bd in rows_for(pick_tbl("board", "boards"), board_cols):
            bd["source_file"] = "opt/homarr/db/db.sqlite"
            bd["apps"] = apps
            bd["items"] = [it for it in items_all if it.get("board_id") == bd.get("id")]
            bd["search_engines"] = search_engines
            bd["integrations"] = integrations
            boards.append(bd)
        media = []
        media_tbl = pick_tbl("media", "medias")
        if INCLUDE_MEDIA and media_tbl:
            for m in rows_for(media_tbl, ["id", "name", "content_type", "size", "content"]):
                raw = m.get("content") or b""
                media.append({{
                    "id": m.get("id", ""),
                    "name": m.get("name", "media.bin"),
                    "content_type": m.get("content_type") or "application/octet-stream",
                    "size": int(m["size"] if m.get("size") is not None else len(raw)),
                    "data_base64": base64.b64encode(raw).decode("ascii"),
                }})
        homarr = {{"boards": boards, "media": media}}
        conn.close()
    except Exception:
        pass

print(json.dumps({{
    "host": HOST,
    "containers": containers,
    "systemd_states": systemd_states,
    "crontabs": crontabs,
    "homarr": homarr,
    "files": files,
}}))
"###
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_systemd_container_service_continuations_tabs_and_nd_env() {
        let nav_unit = r#"[Unit]
Description=Podman container-navidrome.service
[Service]
Environment=PODMAN_SYSTEMD_UNIT=%n
Type=notify
ExecStart=/usr/bin/podman run --cidfile=%t/%n.ctr-id --cgroups=no-conmon --sdnotify=conmon --replace -d --name navidrome --network headscale-net -p 4533:4533	-e ND_DATAFOLDER=/data	-e ND_MUSICFOLDER=/music	-e ND_PORT=4533	-e ND_BASEURL=""	-e ND_LISTENBRAINZ_ENABLED=true	-e ND_LISTENBRAINZ_BASEURL=http://koito:4110/apis/listenbrainz	-e ND_LISTENBRAINZ_TOKEN=lb-secret-tok	-v /var/lib/navidrome/data:/data:Z	-v /srv/media/music:/music:Z	docker.io/deluan/navidrome:latest
"#;
        let svc = parse_systemd_container_unit(nav_unit, "etc/systemd/system/container-navidrome.service", "container-navidrome.service")
            .expect("navidrome unit");
        assert_eq!(svc.name, "navidrome");
        assert_eq!(svc.image, "docker.io/deluan/navidrome:latest");
        assert_eq!(svc.ports, vec!["4533:4533"]);
        assert_eq!(svc.networks, vec!["headscale-net"]);
        assert_eq!(svc.env.get("ND_PORT").map(String::as_str), Some("4533"));
        let nd = synthesize_navidrome_from_env(&svc.env, &svc.source_file);
        assert_eq!(nd.port, Some(4533));
        assert_eq!(nd.music_folder.as_deref(), Some("/music"));
        assert!(nd.scrobble_enabled);

        let caddy_unit = r#"[Service]
ExecStart=/usr/bin/podman run \
  --name caddy \
  --network headscale-net \
  --network xmeta \
  -p 80:80 \
  -p 443:443/tcp \
  -v /etc/caddy/Caddyfile:/etc/caddy/Caddyfile:ro,Z \
  docker.io/library/caddy:latest
"#;
        let c = parse_systemd_container_unit(caddy_unit, "etc/systemd/system/container-caddy.service", "container-caddy.service")
            .expect("caddy unit");
        assert_eq!(c.name, "caddy");
        assert_eq!(c.networks, vec!["headscale-net", "xmeta"]);
        assert_eq!(c.ports, vec!["80:80", "443:443/tcp"]);
        assert_eq!(c.image, "docker.io/library/caddy:latest");
    }

    #[test]
    fn parses_caddy_global_nested_acl_import_redir_static_and_multilabel() {
        let mut cache = BTreeMap::new();
        cache.insert(
            "etc/caddy/config/xmeta.caddy".into(),
            r#"
matrix.xirtus.com, matrix.xirtus.com:8448 {
  reverse_proxy /_matrix/* xmeta-synapse:8008
}
"#
            .into(),
        );
        let main = r#"
{
  servers {
    protocols h1 h2
  }
  email ops@narwallagram.com
}
home.narwallagram.com {
  @blocked not remote_ip 100.64.0.0/10 127.0.0.0/8 10.89.0.0/16
  handle @blocked {
    respond 403
  }
  reverse_proxy homarr-proxy:61210
}
office.narwallagram.com {
  redir https://cloud.narwallagram.com 301
}
kawai.narwallagram.com {
  root * /data/airi
  file_server
}
import /config/xmeta.caddy
"#;
        let sites = parse_caddyfile_with_imports(main, "etc/caddy/Caddyfile", &cache);
        assert_eq!(sites.len(), 5);
        assert_eq!(sites[0].host, "home.narwallagram.com");
        assert_eq!(sites[0].access_gate, "tailnet");
        assert_eq!(sites[0].tls_email.as_deref(), Some("ops@narwallagram.com"));
        assert_eq!(sites[1].host, "office.narwallagram.com");
        assert_eq!(sites[1].kind, "redirect");
        assert_eq!(sites[2].host, "kawai.narwallagram.com");
        assert_eq!(sites[2].kind, "static");
        assert_eq!(sites[2].root_dir.as_deref(), Some("/data/airi"));
        assert_eq!(sites[3].host, "matrix.xirtus.com");
        assert_eq!(sites[4].host, "matrix.xirtus.com:8448");
        assert_eq!(sites[4].upstreams, vec!["xmeta-synapse:8008"]);
    }

    #[test]
    fn parses_systemd_podman_tab_run_and_expanded_value_flags() {
        let tab_unit = "[Service]\nExecStart=/usr/bin/podman\trun --name tabrun -p 9001:9001 ghcr.io/example/tabrun:1.0\n";
        let svc = parse_systemd_container_unit(
            tab_unit,
            "etc/systemd/system/container-tabrun.service",
            "container-tabrun.service",
        )
        .expect("tab-separated podman run must parse");
        assert_eq!(svc.name, "tabrun");
        assert_eq!(svc.image, "ghcr.io/example/tabrun:1.0");
        assert_eq!(svc.ports, vec!["9001:9001"]);

        let flags_unit = "[Service]\nExecStart=/usr/bin/podman run --name shmapp --shm-size 1g --stop-timeout 10 --mount type=bind,src=/a,dst=/b --ulimit nofile=1024:2048 --tz UTC --health-interval 30s -e FOO=bar ghcr.io/example/shmapp:2.0\n";
        let svc2 = parse_systemd_container_unit(
            flags_unit,
            "etc/systemd/system/container-shmapp.service",
            "container-shmapp.service",
        )
        .expect("expanded podman value flags must parse");
        assert_eq!(svc2.name, "shmapp");
        assert_eq!(svc2.image, "ghcr.io/example/shmapp:2.0");
        assert_eq!(svc2.env.get("FOO").map(String::as_str), Some("bar"));
    }

    #[test]
    fn parses_caddy_reverse_proxy_to_block_and_deduplicates_static_sites() {
        let mut cache = BTreeMap::new();
        cache.insert(
            "etc/caddy/Caddyfile".into(),
            "import /config/sub.caddy\n".into(),
        );
        cache.insert(
            "etc/caddy/config/sub.caddy".into(),
            "static.example.com {\n  root * /data/static\n  file_server\n}\nrp.example.com {\n  reverse_proxy {\n    to 127.0.0.1:7002\n  }\n}\n".into(),
        );
        let mut inv = MigrationInventory::empty(HostProfile::Narwal, "/mock");
        process_collected_texts(HostProfile::Narwal, &cache, &BTreeMap::new(), &mut inv);
        assert_eq!(inv.static_sites.len(), 1);
        assert_eq!(inv.static_sites[0].host, "static.example.com");
        let rp = inv.caddy_sites.iter().find(|s| s.host == "rp.example.com").expect("rp site");
        assert_eq!(rp.upstreams, vec!["127.0.0.1:7002"]);
    }

    #[test]
    fn caddy_narhorn_cert_bundle_not_misclassified_as_agent() {
        let mut cache = BTreeMap::new();
        cache.insert(
            "var/lib/caddy/caddy/certificates/acme-v02/narhorn.narwallagram.com/narhorn.narwallagram.com.crt".into(),
            "CERT".into(),
        );
        cache.insert(
            "var/lib/caddy/caddy/certificates/acme-v02/narhorn.narwallagram.com/narhorn.narwallagram.com.key".into(),
            "KEY".into(),
        );
        cache.insert(
            "var/lib/caddy/caddy/certificates/acme-v02/narhorn.narwallagram.com/narhorn.narwallagram.com.json".into(),
            "{}".into(),
        );
        let mut inv = MigrationInventory::empty(HostProfile::Narwal, "/mock");
        process_collected_texts(HostProfile::Narwal, &cache, &BTreeMap::new(), &mut inv);
        assert_eq!(inv.tls_certs.len(), 1);
        assert_eq!(inv.tls_certs[0].name, "narhorn.narwallagram.com.bundle");
        assert!(inv.agents.is_empty());
    }

    #[test]
    fn standard_base64_matches_padded_rfc4648_and_decodes_via_b64() {
        let sample = vec![0xfb, 0xff, 0x00, 0x01, 0x02];
        let enc = encode_standard_base64(&sample);
        assert_eq!(enc, "+/8AAQI=");
        assert_eq!(b64::decode(&enc).unwrap(), sample);
    }

    #[test]
    fn finalize_inventory_deduplicates_containers_preferring_systemd_provenance() {
        let mut inv = MigrationInventory::empty(HostProfile::Zima, "/mock");
        inv.containers.push(ContainerService {
            name: "dispatcharr".into(),
            source_file: "opt/dispatcharr/docker-compose.yml".into(),
            source_kind: "compose".into(),
            image: "ghcr.io/dispatcharr/dispatcharr:latest".into(),
            ports: vec!["9191:9191".into()],
            volumes: vec!["/opt/dispatcharr/data:/data".into()],
            ..Default::default()
        });
        inv.containers.push(ContainerService {
            name: "dispatcharr".into(),
            source_file: "etc/systemd/system/container-dispatcharr.service".into(),
            source_kind: "systemd".into(),
            image: String::new(),
            ports: vec!["9191:9191".into(), "9192:9192".into()],
            ..Default::default()
        });
        finalize_inventory(&mut inv);
        assert_eq!(inv.containers.len(), 1);
        let c = &inv.containers[0];
        assert_eq!(c.source_kind, "systemd");
        assert_eq!(c.source_file, "etc/systemd/system/container-dispatcharr.service");
        assert_eq!(c.image, "ghcr.io/dispatcharr/dispatcharr:latest");
        assert_eq!(c.ports, vec!["9191:9191", "9192:9192"]);
        assert_eq!(c.volumes, vec!["/opt/dispatcharr/data:/data"]);
    }

    #[test]
    fn parses_user_crontabs_directory_entries() {
        let mut cache = BTreeMap::new();
        cache.insert(
            "var/spool/cron/crontabs/root".into(),
            "*/5 * * * * /usr/local/bin/tweet-fetcher.py\n@reboot /opt/media/pf-sync.sh\n".into(),
        );
        let mut inv = MigrationInventory::empty(HostProfile::Narwal, "/mock");
        process_collected_texts(HostProfile::Narwal, &cache, &BTreeMap::new(), &mut inv);
        assert_eq!(inv.cron_jobs.len(), 2);
        assert_eq!(inv.cron_jobs[0].source, "var/spool/cron/crontabs/root");
        assert!(inv.cron_jobs[0].command.contains("tweet-fetcher.py"));
        assert_eq!(inv.cron_jobs[1].schedule, "@reboot");
    }

    #[test]
    fn scan_skips_corrupt_and_empty_homarr_sqlite_with_diagnostic() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let db_dir = root.join("opt/homarr/db");
        fs::create_dir_all(&db_dir).unwrap();
        fs::create_dir_all(root.join("etc")).unwrap();
        fs::write(db_dir.join("db.sqlite"), b"SQLite format 3\0truncated").unwrap();
        fs::write(root.join("etc/hostname"), "zima\n").unwrap();

        let inv = scan_host_with_options(HostProfile::Zima, root, true)
            .expect("corrupt db.sqlite must not abort scan");
        assert!(inv.homarr_boards.is_empty());
        assert!(
            inv.diagnostics
                .iter()
                .any(|d| d.contains("skipped unreadable Homarr sqlite") && d.contains("db.sqlite")),
            "expected diagnostic warning, got: {:?}",
            inv.diagnostics
        );

        // Also test 0-byte empty db.sqlite
        fs::write(db_dir.join("db.sqlite"), b"").unwrap();
        let inv2 = scan_host_with_options(HostProfile::Zima, root, true)
            .expect("empty db.sqlite must not abort scan");
        assert!(inv2
            .diagnostics
            .iter()
            .any(|d| d.contains("skipped unreadable Homarr sqlite")));
    }
}
