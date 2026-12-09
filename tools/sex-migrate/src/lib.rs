// SPDX-License-Identifier: GPL-3.0-only
//! `sex-migrate`: SexOS Server migration toolkit for `zima` and `narwal`.
//!
//! Scans legacy Linux container stacks (Podman/Docker compose, quadlets, systemd
//! `container-*.service` units, timers, Caddy, AdGuardHome, dual Headscale + Headplane,
//! qBittorrent/Qui, *Arr suite + Bazarr/Jackett/Seerr/Whisparr, Gluetun PIA VPN,
//! Jellyfin, Navidrome, Kavita, Audiobookshelf, Koito, Dispatcharr/IPTV, Tracearr,
//! Immich, Nextcloud + Collabora, RustDesk, XMetaspace/Matrix/MAS, Homarr `db.sqlite`
//! boards/CSS/media blobs, storage/fstab/exports/Samba, nftables firewall, crons,
//! Radicle, and agent workloads), packs them 1:1 into a Leeloo Multipass Server Trousseau
//! (`STROUS01`), emits a `sex-ops check`-valid `/system/server.toml`, restores & verifies
//! bundles, and prints dynamic parity & RAM savings reports.

pub mod packer;
pub mod report;
pub mod scanner;
pub mod sqlite;

use serde::{Deserialize, Serialize};
use sex_multipass::server_trousseau::ServerRole;
use std::collections::BTreeMap;

/// Target migration host profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostProfile {
    Zima,
    Narwal,
}

impl HostProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zima" => Ok(Self::Zima),
            "narwal" => Ok(Self::Narwal),
            other => Err(format!("unknown host profile {other:?} (expected 'zima' or 'narwal')")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zima => "zima",
            Self::Narwal => "narwal",
        }
    }

    pub fn default_role(self) -> ServerRole {
        match self {
            Self::Zima => ServerRole::PrimaryMediaNas,
            Self::Narwal => ServerRole::EdgeGateway,
        }
    }

    pub fn default_tailnet_fqdn(self) -> &'static str {
        match self {
            Self::Zima => "zima.net.narwallagram.com",
            Self::Narwal => "narwal.net.narwallagram.com",
        }
    }
}

/// Discovered Podman/Docker compose service, systemd quadlet, or `container-*.service`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerService {
    pub name: String,
    pub source_file: String,
    pub source_kind: String, // "compose", "quadlet", "systemd", "podman"
    pub image: String,
    pub ports: Vec<String>,
    pub volumes: Vec<String>,
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub network_mode: Option<String>,
    #[serde(default)]
    pub networks: Vec<String>,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default)]
    pub cap_add: Vec<String>,
    #[serde(default)]
    pub mem_limit: Option<String>,
    #[serde(default)]
    pub pod: Option<String>,
    #[serde(default)]
    pub state: Option<String>,
}

/// Discovered Caddyfile reverse proxy, redirect, or static file site.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaddySite {
    pub host: String,
    pub upstreams: Vec<String>,
    pub tls_email: Option<String>,
    pub source_file: String,
    #[serde(default)]
    pub access_gate: String, // "public" or "tailnet"
    #[serde(default)]
    pub kind: String, // "proxy", "redirect", "static", "respond"
    #[serde(default)]
    pub root_dir: Option<String>,
}

/// Discovered AdGuardHome DNS settings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdGuardConfig {
    pub source_file: String,
    pub http_port: Option<u16>,
    pub dns_port: Option<u16>,
    pub upstreams: Vec<String>,
    pub rewrites: Vec<(String, String)>,
    pub filter_count: usize,
    pub raw_yaml: String,
}

/// Discovered Headscale instance configuration, ACLs, DERP/DNS, and keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadscaleInventory {
    pub source_file: String,
    pub server_url: Option<String>,
    pub base_domain: Option<String>,
    pub ip_prefixes: Vec<String>,
    pub acl_json: Option<String>,
    pub node_key_pem: Option<String>,
    pub preauth_keys: Vec<String>,
    #[serde(default)]
    pub instance_name: String,
    #[serde(default)]
    pub listen_addr: Option<String>,
    #[serde(default)]
    pub derp_region_id: Option<u32>,
    #[serde(default)]
    pub stun_port: Option<u16>,
    #[serde(default)]
    pub split_dns: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub extra_records: Vec<(String, String)>,
    #[serde(default)]
    pub derp_key_pem: Option<String>,
    #[serde(default)]
    pub headplane_yaml: Option<String>,
}

/// Discovered qBittorrent configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QBittorrentConfig {
    pub source_file: String,
    pub webui_port: Option<u16>,
    pub save_path: Option<String>,
    pub bind_interface: Option<String>,
    pub raw_conf: String,
}

/// Discovered *Arr service (`sonarr`, `radarr`, `prowlarr`, `lidarr`, `readarr`, `whisparr`, `bazarr`, `jackett`, `seerr`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrServiceConfig {
    pub app: String,
    pub source_file: String,
    pub api_key: Option<String>,
    pub port: Option<u16>,
    pub url_base: Option<String>,
    pub instance_name: Option<String>,
}

/// Discovered Jellyfin media server configuration & watch history.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JellyfinConfig {
    pub source_file: String,
    pub server_name: Option<String>,
    pub published_url: Option<String>,
    pub watch_history_json: Option<String>,
    #[serde(default)]
    pub hw_accel: Option<String>,
    #[serde(default)]
    pub custom_css: Option<String>,
}

/// Discovered Navidrome music server configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavidromeConfig {
    pub source_file: String,
    pub music_folder: Option<String>,
    pub port: Option<u16>,
    pub base_url: Option<String>,
    pub scrobble_enabled: bool,
    #[serde(default)]
    pub listenbrainz_url: Option<String>,
    #[serde(default)]
    pub listenbrainz_token: Option<String>,
}

/// Discovered Immich photo server configuration & album metadata index.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImmichConfig {
    pub source_file: String,
    pub upload_location: Option<String>,
    pub db_name: Option<String>,
    pub albums_json: Option<String>,
}

/// Discovered Nextcloud / DAV configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NextcloudConfig {
    pub source_file: String,
    pub trusted_domains: Vec<String>,
    pub data_directory: Option<String>,
    pub overwrite_url: Option<String>,
}

/// Discovered WireGuard VPN egress profile (e.g. `ch-zurich`, `nl-amsterdam`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireGuardProfile {
    pub name: String,
    pub source_file: String,
    pub address: Option<String>,
    pub endpoint: Option<String>,
    pub raw_conf: String,
}

/// Extra discovered secret/config files (ACME, TLS, S3, DAV, IPTV, Radicle, Qui, Firewall, Ops).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedArtifact {
    pub name: String,
    pub source_file: String,
    pub content: String,
}

/// Discovered systemd `.service`, `.timer`, `.mount`, or `.automount` unit.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemdUnitRecord {
    pub name: String,
    pub source_file: String,
    pub kind: String, // "service", "timer", "mount", "automount"
    pub state: Option<String>,
    pub enabled: Option<String>,
    pub exec_start: Option<String>,
    pub on_calendar: Option<String>,
    pub working_dir: Option<String>,
    pub raw_unit: String,
}

/// Discovered cron entry (`crontab` or `/etc/cron.d/*`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronJobRecord {
    pub source: String,
    pub schedule: String,
    pub command: String,
}

/// Discovered Gluetun VPN + PIA port-forwarding + `vpn-widget.py` + `pf-sync.sh` state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GluetunConfig {
    pub source_file: String,
    pub vpn_provider: Option<String>,
    pub vpn_type: Option<String>,
    pub server_regions: Option<String>,
    pub port_forwarding: bool,
    pub control_port: Option<u16>,
    pub pf_json: Option<String>,
    pub vpn_widget_py: Option<String>,
    pub pf_sync_sh: Option<String>,
    pub dedicated_ip_token: Option<String>,
    pub env_vars: BTreeMap<String, String>,
}

/// Discovered RustDesk relay (`hbbs`/`hbbr`/`rustdesk-api`) configuration & keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustDeskConfig {
    pub source_file: String,
    pub ports: Vec<String>,
    pub pub_key: Option<String>,
    pub priv_key: Option<String>,
    pub api_compose: Option<String>,
    pub raw_toml: Option<String>,
}

/// Discovered XMetaspace + Matrix Synapse + MAS + Coturn stack.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XMetaConfig {
    pub source_file: String,
    pub synapse_yaml: Option<String>,
    pub mas_config: Option<String>,
    pub mas_keys: Vec<NamedArtifact>,
    pub services: Vec<String>,
    pub coturn_conf: Option<String>,
    pub env_content: Option<String>,
}

/// Discovered Collabora CODE server configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollaboraConfig {
    pub source_file: String,
    pub alias_group: Option<String>,
    pub extra_params: Option<String>,
    pub raw_unit: String,
}

/// Extra media/reader applications (Kavita, Audiobookshelf, Koito, Dispatcharr, Tracearr, proxies).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaExtraApp {
    pub name: String,
    pub source_file: String,
    pub kind: String,
    pub port: Option<u16>,
    pub config_content: String,
}

/// Extracted Homarr `app` table row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrAppRecord {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub icon_url: Option<String>,
    pub href: Option<String>,
    pub ping_url: Option<String>,
}

/// Extracted Homarr `item` table row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrItemRecord {
    pub id: String,
    pub board_id: String,
    pub kind: String,
    pub options: Option<String>,
    pub advanced_options: Option<String>,
}

/// Extracted Homarr `search_engine` table row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrSearchEngineRecord {
    pub id: String,
    pub name: String,
    pub short: String,
    pub icon_url: Option<String>,
    pub url_template: Option<String>,
    pub kind: String,
}

/// Extracted Homarr `integration` table row (secrets stripped/never copied from `integrationSecret`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrIntegrationRecord {
    pub id: String,
    pub name: String,
    pub url: String,
    pub kind: String,
    pub app_id: Option<String>,
}

/// Extracted Homarr `board` metadata, frosted-glass `custom_css`, apps, items, and search engines.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrBoardExport {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    pub page_title: Option<String>,
    pub logo_image_url: Option<String>,
    pub favicon_image_url: Option<String>,
    pub background_image_url: Option<String>,
    pub background_image_attachment: Option<String>,
    pub background_image_repeat: Option<String>,
    pub background_image_size: Option<String>,
    pub primary_color: Option<String>,
    pub secondary_color: Option<String>,
    pub opacity: Option<i64>,
    pub item_radius: Option<String>,
    pub icon_color: Option<String>,
    pub custom_css: Option<String>,
    #[serde(default)]
    pub apps: Vec<HomarrAppRecord>,
    #[serde(default)]
    pub items: Vec<HomarrItemRecord>,
    #[serde(default)]
    pub search_engines: Vec<HomarrSearchEngineRecord>,
    #[serde(default)]
    pub integrations: Vec<HomarrIntegrationRecord>,
}

/// Extracted Homarr `media` binary image blob (wallpaper / logo) stored base64-encoded in JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomarrMediaBlob {
    pub id: String,
    pub name: String,
    pub content_type: String,
    pub size: u64,
    pub data_base64: String,
}

/// Host storage topology (`/etc/fstab`, `/etc/exports`, `/etc/samba/smb.conf`, Btrfs mounts).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageInventory {
    pub fstab_entries: Vec<String>,
    pub nfs_exports: Vec<String>,
    pub smb_conf: Option<String>,
    pub btrfs_mounts: Vec<String>,
    pub raw_fstab: Option<String>,
    pub raw_exports: Option<String>,
}

/// Agent / automation workload (Narhorn, Dresby staging, Dograh, pollers, `sexos-runner@`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentWorkloadRecord {
    pub name: String,
    pub source_file: String,
    pub kind: String,
    pub ports: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub content: String,
}

/// Static site served via Caddy `file_server`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticSiteRecord {
    pub host: String,
    pub root_dir: String,
    pub source_file: String,
}

/// Complete structured inventory emitted by `sex-migrate scan`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationInventory {
    pub schema_version: u16,
    pub host: HostProfile,
    pub scan_root: String,
    pub scanned_files: usize,
    pub containers: Vec<ContainerService>,
    pub caddy_sites: Vec<CaddySite>,
    pub adguard: Option<AdGuardConfig>,
    pub headscale: Option<HeadscaleInventory>,
    pub qbittorrent: Option<QBittorrentConfig>,
    pub arr_services: Vec<ArrServiceConfig>,
    pub jellyfin: Option<JellyfinConfig>,
    pub navidrome: Option<NavidromeConfig>,
    pub immich: Option<ImmichConfig>,
    pub nextcloud: Option<NextcloudConfig>,
    pub wireguard_profiles: Vec<WireGuardProfile>,
    pub acme_accounts: Vec<NamedArtifact>,
    pub tls_certs: Vec<NamedArtifact>,
    pub s3_credentials: Vec<NamedArtifact>,
    pub dav_accounts: Vec<NamedArtifact>,
    pub iptv_credentials: Vec<NamedArtifact>,
    pub radicle_identities: Vec<NamedArtifact>,
    #[serde(default)]
    pub systemd_units: Vec<SystemdUnitRecord>,
    #[serde(default)]
    pub cron_jobs: Vec<CronJobRecord>,
    #[serde(default)]
    pub headscales: Vec<HeadscaleInventory>,
    #[serde(default)]
    pub gluetun: Option<GluetunConfig>,
    #[serde(default)]
    pub qui: Option<NamedArtifact>,
    #[serde(default)]
    pub rustdesk: Option<RustDeskConfig>,
    #[serde(default)]
    pub xmeta: Option<XMetaConfig>,
    #[serde(default)]
    pub collabora: Option<CollaboraConfig>,
    #[serde(default)]
    pub media_extras: Vec<MediaExtraApp>,
    #[serde(default)]
    pub homarr_boards: Vec<HomarrBoardExport>,
    #[serde(default)]
    pub homarr_media: Vec<HomarrMediaBlob>,
    #[serde(default)]
    pub ops_tools: Vec<NamedArtifact>,
    #[serde(default)]
    pub storage: StorageInventory,
    #[serde(default)]
    pub firewall: Option<NamedArtifact>,
    #[serde(default)]
    pub agents: Vec<AgentWorkloadRecord>,
    #[serde(default)]
    pub static_sites: Vec<StaticSiteRecord>,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

impl MigrationInventory {
    pub fn empty(host: HostProfile, scan_root: impl Into<String>) -> Self {
        Self {
            schema_version: 2,
            host,
            scan_root: scan_root.into(),
            scanned_files: 0,
            containers: Vec::new(),
            caddy_sites: Vec::new(),
            adguard: None,
            headscale: None,
            qbittorrent: None,
            arr_services: Vec::new(),
            jellyfin: None,
            navidrome: None,
            immich: None,
            nextcloud: None,
            wireguard_profiles: Vec::new(),
            acme_accounts: Vec::new(),
            tls_certs: Vec::new(),
            s3_credentials: Vec::new(),
            dav_accounts: Vec::new(),
            iptv_credentials: Vec::new(),
            radicle_identities: Vec::new(),
            systemd_units: Vec::new(),
            cron_jobs: Vec::new(),
            headscales: Vec::new(),
            gluetun: None,
            qui: None,
            rustdesk: None,
            xmeta: None,
            collabora: None,
            media_extras: Vec::new(),
            homarr_boards: Vec::new(),
            homarr_media: Vec::new(),
            ops_tools: Vec::new(),
            storage: StorageInventory::default(),
            firewall: None,
            agents: Vec::new(),
            static_sites: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    /// Redact all sensitive secrets (`<REDACTED>`) in-place so the inventory JSON
    /// can be safely archived, logged, or committed to migration docs.
    pub fn redact_secrets(&mut self) {
        let mask_env = |map: &mut BTreeMap<String, String>| {
            for (k, v) in map.iter_mut() {
                if is_sensitive_key(k) {
                    *v = "<REDACTED>".into();
                } else {
                    *v = redact_inline_kv_tokens(v);
                }
            }
        };
        for c in &mut self.containers {
            mask_env(&mut c.env);
        }
        for hs in &mut self.headscales {
            if hs.node_key_pem.is_some() {
                hs.node_key_pem = Some("<REDACTED>".into());
            }
            if hs.derp_key_pem.is_some() {
                hs.derp_key_pem = Some("<REDACTED>".into());
            }
            for pk in &mut hs.preauth_keys {
                *pk = "<REDACTED>".into();
            }
            if let Some(ref mut hp) = hs.headplane_yaml {
                *hp = redact_text_lines(hp);
            }
        }
        self.headscale = self.headscales.first().cloned();
        if let Some(ref mut qb) = self.qbittorrent {
            qb.raw_conf = redact_text_lines(&qb.raw_conf);
        }
        if let Some(ref mut ag) = self.adguard {
            ag.raw_yaml = redact_text_lines(&ag.raw_yaml);
        }
        for arr in &mut self.arr_services {
            if arr.api_key.is_some() {
                arr.api_key = Some("<REDACTED>".into());
            }
        }
        if let Some(ref mut jf) = self.jellyfin {
            if let Some(ref mut u) = jf.published_url {
                *u = redact_url_credentials(u);
            }
        }
        if let Some(ref mut nd) = self.navidrome {
            if nd.listenbrainz_token.is_some() {
                nd.listenbrainz_token = Some("<REDACTED>".into());
            }
        }
        for wg in &mut self.wireguard_profiles {
            wg.raw_conf = redact_text_lines(&wg.raw_conf);
        }
        for art in self
            .acme_accounts
            .iter_mut()
            .chain(self.tls_certs.iter_mut())
            .chain(self.s3_credentials.iter_mut())
            .chain(self.dav_accounts.iter_mut())
            .chain(self.radicle_identities.iter_mut())
        {
            art.content = "<REDACTED>".into();
        }
        for art in &mut self.iptv_credentials {
            art.content = redact_text_lines(&art.content);
        }
        if let Some(ref mut qui) = self.qui {
            qui.content = redact_text_lines(&qui.content);
        }
        if let Some(ref mut glu) = self.gluetun {
            mask_env(&mut glu.env_vars);
            if glu.pf_json.is_some() {
                glu.pf_json = Some("<REDACTED>".into());
            }
            if glu.dedicated_ip_token.is_some() {
                glu.dedicated_ip_token = Some("<REDACTED>".into());
            }
            if let Some(ref mut w) = glu.vpn_widget_py {
                *w = redact_text_lines(w);
            }
            if let Some(ref mut s) = glu.pf_sync_sh {
                *s = redact_text_lines(s);
            }
        }
        if let Some(ref mut rd) = self.rustdesk {
            if rd.priv_key.is_some() {
                rd.priv_key = Some("<REDACTED>".into());
            }
            if let Some(ref mut ac) = rd.api_compose {
                *ac = redact_text_lines(ac);
            }
            if let Some(ref mut rt) = rd.raw_toml {
                *rt = redact_text_lines(rt);
            }
        }
        if let Some(ref mut xm) = self.xmeta {
            for k in &mut xm.mas_keys {
                k.content = "<REDACTED>".into();
            }
            if let Some(ref mut env) = xm.env_content {
                *env = redact_text_lines(env);
            }
            if let Some(ref mut syn) = xm.synapse_yaml {
                *syn = redact_text_lines(syn);
            }
            if let Some(ref mut mas) = xm.mas_config {
                *mas = redact_text_lines(mas);
            }
            if let Some(ref mut tc) = xm.coturn_conf {
                *tc = redact_coturn_conf(tc);
            }
        }
        if let Some(ref mut co) = self.collabora {
            co.raw_unit = redact_text_lines(&co.raw_unit);
            if let Some(ref mut ep) = co.extra_params {
                *ep = ep
                    .lines()
                    .map(redact_inline_kv_tokens)
                    .collect::<Vec<_>>()
                    .join("\n");
            }
        }
        for art in &mut self.ops_tools {
            art.content = redact_text_lines(&art.content);
        }
        for u in &mut self.systemd_units {
            u.raw_unit = redact_text_lines(&u.raw_unit);
            if let Some(ref mut es) = u.exec_start {
                *es = redact_inline_kv_tokens(es);
            }
        }
        for cj in &mut self.cron_jobs {
            cj.command = redact_inline_kv_tokens(&cj.command);
        }
        for a in &mut self.agents {
            mask_env(&mut a.env_vars);
            a.content = redact_text_lines(&a.content);
        }
        for m in &mut self.media_extras {
            m.config_content = redact_text_lines(&m.config_content);
        }
        if let Some(ref mut fstab) = self.storage.raw_fstab {
            *fstab = redact_text_lines(fstab);
        }
        for entry in &mut self.storage.fstab_entries {
            *entry = redact_inline_kv_tokens(entry);
        }
        for mount in &mut self.storage.btrfs_mounts {
            *mount = redact_inline_kv_tokens(mount);
        }
        if let Some(ref mut exports) = self.storage.raw_exports {
            *exports = redact_text_lines(exports);
        }
        for exp in &mut self.storage.nfs_exports {
            *exp = redact_inline_kv_tokens(exp);
        }
        if let Some(ref mut smb) = self.storage.smb_conf {
            *smb = redact_text_lines(smb);
        }
        for site in &mut self.caddy_sites {
            for up in &mut site.upstreams {
                *up = redact_url_credentials(up);
            }
        }
        if let Some(ref mut fw) = self.firewall {
            fw.content = redact_text_lines(&fw.content);
        }
    }
}

fn is_sensitive_key(raw_key: &str) -> bool {
    let trimmed = raw_key
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim()
        .trim_start_matches('-')
        .trim()
        .trim_start_matches("export ")
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'));
    let ku = trimmed.to_ascii_uppercase();
    if ku.ends_with("PUB_KEY") || ku.ends_with("PUBLIC_KEY") || ku == "PUBKEY" {
        return false;
    }
    ku.contains("PASSWORD")
        || ku.contains("PASSWD")
        || ku.contains("PASSPHRASE")
        || ku.contains("PASSCODE")
        || ku.contains("PASSKEY")
        || ku.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|seg| seg == "PASS")
        || ku.contains("SECRET")
        || ku.contains("TOKEN")
        || ku.contains("APIKEY")
        || ku.contains("API_KEY")
        || ku.contains("ACCESS_KEY")
        || ku.contains("PRIVATEKEY")
        || ku.contains("PRIVATE_KEY")
        || ku.contains("PRESHAREDKEY")
        || ku.contains("SHAREDKEY")
        || ku.contains("PRIVKEY")
        || ku.contains("MASTERKEY")
        || ku.contains("SIGNINGKEY")
        || ku.contains("SIGNING_KEY")
        || ku.contains("COOKIEKEY")
        || ku.contains("WEBHOOKKEY")
        || ku.contains("APPKEY")
        || ku.contains("CLIENTKEY")
        || ku.contains("ENCRYPTION_KEY")
        || ku.contains("ENCRYPTIONKEY")
        || ku == "ENCRYPTION"
        || ku.ends_with("_ENCRYPTION")
        || ku.ends_with(".ENCRYPTION")
        || ku.ends_with("-ENCRYPTION")
        || ku.contains("AUTHKEY")
        || ku.contains("AUTH_KEY")
        || ku.contains("CADDYPATH")
        || ku == "KEY"
        || ku.ends_with("_KEY")
        || ku.ends_with(".KEY")
        || ku.ends_with("-KEY")
        || ku == "PAT"
        || ku.ends_with("_PAT")
        || ku.starts_with("PAT_")
        || ku == "AUTH"
        || ku.ends_with("_AUTH")
        || ku.starts_with("AUTH_")
        || ku == "BEARER"
        || ku.ends_with("_BEARER")
}

fn redact_auth_schemes(input: &str, require_auth_header_for_basic: bool) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        let prev_is_word = input[..i]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if !prev_is_word {
            let kw_len = if lower[i..].starts_with("bearer") {
                Some((6usize, false))
            } else if lower[i..].starts_with("basic") {
                Some((5usize, true))
            } else {
                None
            };
            if let Some((len, is_basic)) = kw_len {
                let after_kw = &input[i + len..];
                let ws_len = after_kw
                    .bytes()
                    .take_while(|b| *b == b' ' || *b == b'\t')
                    .count();
                if ws_len > 0 {
                    let allow = if is_basic && require_auth_header_for_basic {
                        let trimmed_ws = input[..i]
                            .trim_end_matches(|c: char| matches!(c, ' ' | '\t' | '"' | '\'' | '`'));
                        let before_sep = trimmed_ws
                            .strip_suffix(':')
                            .or_else(|| trimmed_ws.strip_suffix('='))
                            .map(|s| {
                                s.trim_end_matches(|c: char| {
                                    matches!(c, ' ' | '\t' | '"' | '\'' | '`')
                                })
                            });
                        before_sep.is_some_and(|s| s.to_ascii_lowercase().ends_with("authorization"))
                    } else {
                        true
                    };
                    if allow {
                        let mut tok_start = i + len + ws_len;
                        let after_ws = &input[tok_start..];
                        let escaped_quote = if after_ws.starts_with("\\\"") {
                            Some("\\\"")
                        } else if after_ws.starts_with("\\'") {
                            Some("\\'")
                        } else if after_ws.starts_with('"') {
                            Some("\"")
                        } else if after_ws.starts_with('\'') {
                            Some("'")
                        } else {
                            None
                        };
                        if let Some(q) = escaped_quote {
                            tok_start += q.len();
                        }
                        let tok_slice = &input[tok_start..];
                        if tok_slice.starts_with("<REDACTED>") {
                            out.push_str(&input[i..tok_start + "<REDACTED>".len()]);
                            i = tok_start + "<REDACTED>".len();
                            continue;
                        }
                        let mut tok_end_rel = tok_slice
                            .find(|c: char| {
                                c.is_whitespace()
                                    || matches!(c, '"' | '\'' | '`' | ';' | ',' | ')' | '>')
                            })
                            .unwrap_or(tok_slice.len());
                        if let Some(bs_rel) = tok_slice[..tok_end_rel].find("\\\"") {
                            tok_end_rel = bs_rel;
                        } else if let Some(bs_rel) = tok_slice[..tok_end_rel].find("\\'") {
                            tok_end_rel = bs_rel;
                        }
                        let tok = &tok_slice[..tok_end_rel];
                        if !tok.is_empty() && !tok.contains("${") {
                            out.push_str(&input[i..tok_start]);
                            out.push_str("<REDACTED>");
                            i = tok_start + tok_end_rel;
                            continue;
                        }
                    }
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_inline_kv_tokens_inner(input: &str, require_auth_header_for_basic: bool) -> String {
    let pre_url = redact_url_credentials(input);
    let pre = redact_auth_schemes(&pre_url, require_auth_header_for_basic);
    let mut out = String::with_capacity(pre.len());
    let mut i = 0usize;
    while i < pre.len() {
        let ch = pre[i..].chars().next().unwrap();
        if ch.is_whitespace() || ch == ';' || ch == ',' {
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        let mut quote: Option<char> = None;
        while i < pre.len() {
            let c = pre[i..].chars().next().unwrap();
            if let Some(q) = quote {
                i += c.len_utf8();
                if c == q {
                    quote = None;
                }
                continue;
            }
            if c.is_whitespace() || c == ';' || c == ',' {
                break;
            }
            if c == '=' || c == ':' {
                i += c.len_utf8();
                if let Some(next_c) = pre[i..].chars().next() {
                    if next_c == '"' || next_c == '\'' {
                        quote = Some(next_c);
                        i += next_c.len_utf8();
                    }
                }
                continue;
            }
            i += c.len_utf8();
        }
        let tok = &pre[start..i];
        out.push_str(&redact_single_kv_token(tok));
    }
    out
}

fn redact_inline_kv_tokens(input: &str) -> String {
    redact_inline_kv_tokens_inner(input, false)
}

fn redact_single_kv_token(tok: &str) -> String {
    if let Some(eq_idx) = tok.find('=') {
        let raw_key = &tok[..eq_idx];
        let raw_val = &tok[eq_idx + 1..];
        let key_is_url_like =
            raw_key.contains("://") || raw_key.contains('?') || raw_key.contains('&');
        if !key_is_url_like && is_sensitive_key(raw_key) {
            let trimmed_val = raw_val.trim_matches(|c| matches!(c, '"' | '\'' | '`'));
            if trimmed_val.is_empty()
                || trimmed_val.contains("${")
                || trimmed_val == "<REDACTED>"
            {
                return tok.to_string();
            }
            if raw_val.starts_with('"') && raw_val.ends_with('"') && raw_val.len() >= 2 {
                return format!("{raw_key}=\"<REDACTED>\"");
            }
            if raw_val.starts_with('\'') && raw_val.ends_with('\'') && raw_val.len() >= 2 {
                return format!("{raw_key}='<REDACTED>'");
            }
            if raw_key.starts_with('"') && raw_val.ends_with('"') {
                return format!("{raw_key}=<REDACTED>\"");
            }
            if raw_key.starts_with('\'') && raw_val.ends_with('\'') {
                return format!("{raw_key}=<REDACTED>'");
            }
            return format!("{raw_key}=<REDACTED>");
        }
        if !key_is_url_like && !raw_val.is_empty() {
            if (raw_val.starts_with('"') && raw_val.ends_with('"') && raw_val.len() >= 2)
                || (raw_val.starts_with('\'') && raw_val.ends_with('\'') && raw_val.len() >= 2)
            {
                let q = &raw_val[..1];
                let inner = &raw_val[1..raw_val.len() - 1];
                let redacted_inner = redact_inline_kv_tokens(inner);
                return format!("{raw_key}={q}{redacted_inner}{q}");
            }
            if (raw_key.starts_with('"') && raw_val.ends_with('"'))
                || (raw_key.starts_with('\'') && raw_val.ends_with('\''))
            {
                let q = &raw_key[..1];
                let inner = &raw_val[..raw_val.len() - 1];
                if inner.contains('=') || inner.contains(':') {
                    let redacted_inner = redact_inline_kv_tokens(inner);
                    return format!("{raw_key}={redacted_inner}{q}");
                }
            }
            let is_single_url =
                raw_val.contains("://") && !raw_val.chars().any(char::is_whitespace);
            if !is_single_url && (raw_val.contains('=') || raw_val.contains(':')) {
                let redacted_val = redact_inline_kv_tokens(raw_val);
                return format!("{raw_key}={redacted_val}");
            }
        }
        return tok.to_string();
    }

    if !tok.contains("://") {
        let bytes = tok.as_bytes();
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b':' {
                let raw_key = &tok[..idx];
                let raw_val = &tok[idx + 1..];
                if is_sensitive_key(raw_key) {
                    let trimmed_val = raw_val.trim_matches(|c| matches!(c, '"' | '\'' | '`'));
                    if trimmed_val.is_empty()
                        || trimmed_val.contains("${")
                        || trimmed_val == "<REDACTED>"
                    {
                        return tok.to_string();
                    }
                    return format!("{raw_key}:<REDACTED>");
                }
                if !raw_val.is_empty() {
                    if (raw_val.starts_with('"') && raw_val.ends_with('"') && raw_val.len() >= 2)
                        || (raw_val.starts_with('\'')
                            && raw_val.ends_with('\'')
                            && raw_val.len() >= 2)
                    {
                        let q = &raw_val[..1];
                        let inner = &raw_val[1..raw_val.len() - 1];
                        let redacted_inner = redact_inline_kv_tokens(inner);
                        return format!("{raw_key}:{q}{redacted_inner}{q}");
                    }
                    let is_single_url =
                        raw_val.contains("://") && !raw_val.chars().any(char::is_whitespace);
                    if !is_single_url && (raw_val.contains('=') || raw_val.contains(':')) {
                        let redacted_val = redact_inline_kv_tokens(raw_val);
                        return format!("{raw_key}:{redacted_val}");
                    }
                }
            }
        }
    }

    tok.to_string()
}

fn redact_coturn_conf(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        if line.trim().is_empty() {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let trimmed = line.trim_start();
        let lower = trimmed.to_ascii_lowercase();
        if lower
            .strip_prefix("user")
            .is_some_and(|rest| rest.trim_start().starts_with('='))
        {
            if let Some(eq_idx) = line.find('=') {
                let val = &line[eq_idx + 1..];
                if let Some(colon_rel) = val.find(':') {
                    out.push_str(&line[..=eq_idx]);
                    out.push_str(&val[..colon_rel]);
                    out.push_str(":<REDACTED>\n");
                    continue;
                }
            }
        }
        let redacted_line = redact_text_lines(line);
        out.push_str(&redacted_line);
    }
    out
}

fn redact_url_credentials(input: &str) -> String {
    // 1. Redact userinfo in `scheme://userinfo@host`
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(scheme_idx) = rest.find("://") {
        let after_scheme_start = scheme_idx + 3;
        out.push_str(&rest[..after_scheme_start]);
        let after = &rest[after_scheme_start..];
        let auth_end = after
            .find(|c: char| matches!(c, '/' | '?' | '#' | '\'' | '"' | ')' | '>' | ',') || c.is_whitespace())
            .unwrap_or(after.len());
        let authority = &after[..auth_end];
        if let Some(at_idx) = authority.rfind('@') {
            let userinfo = &authority[..at_idx];
            let host = &authority[at_idx + 1..];
            if !userinfo.is_empty() && !userinfo.contains("${") && userinfo != "<REDACTED>" {
                out.push_str("<REDACTED>@");
                out.push_str(host);
            } else {
                out.push_str(authority);
            }
        } else {
            out.push_str(authority);
        }
        rest = &after[auth_end..];
    }
    out.push_str(rest);

    // 2. Redact sensitive URL query parameters (`?token=...`, `&password=...`, etc.)
    let mut q_out = String::with_capacity(out.len());
    let lower = out.to_ascii_lowercase();
    let bytes = out.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        let ch = bytes[idx];
        if (ch == b'?' || ch == b'&') && idx + 1 < bytes.len() {
            let after_q = &lower[idx + 1..];
            let eq_rel = after_q.find('=').filter(|&pos| {
                let name = &after_q[..pos];
                !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            });
            let is_sensitive_param = eq_rel.is_some_and(|pos| {
                let name = &after_q[..pos];
                is_sensitive_key(name)
                    || name == "signature"
                    || name.ends_with("_signature")
                    || name.ends_with("-signature")
                    || name == "sig"
            });
            if is_sensitive_param {
                let param_len = eq_rel.unwrap() + 1;
                let val_start = idx + 1 + param_len;
                q_out.push_str(&out[idx..val_start]);
                let val_end = out[val_start..]
                    .find(|c: char| matches!(c, '&' | '#' | '\'' | '"' | ')' | '>' | ',') || c.is_whitespace())
                    .map(|rel| val_start + rel)
                    .unwrap_or(out.len());
                let val = &out[val_start..val_end];
                if !val.is_empty() && !val.contains("${") && val != "<REDACTED>" {
                    q_out.push_str("<REDACTED>");
                } else {
                    q_out.push_str(val);
                }
                idx = val_end;
                continue;
            }
        }
        let c = out[idx..].chars().next().unwrap();
        q_out.push(c);
        idx += c.len_utf8();
    }

    // 3. Redact inline Headscale API keys (`hskey-...`)
    let mut final_out = String::with_capacity(q_out.len());
    let mut rem = q_out.as_str();
    while let Some(pos) = rem.find("hskey-") {
        final_out.push_str(&rem[..pos]);
        let after = &rem[pos + "hskey-".len()..];
        let tok_len = after
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
            .unwrap_or(after.len());
        final_out.push_str("<REDACTED>");
        rem = &after[tok_len..];
    }
    final_out.push_str(rem);
    final_out
}

fn find_first_kv_delimiter(line: &str) -> Option<(usize, char)> {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'=' {
            return Some((i, '='));
        }
        if b == b':' {
            if bytes.get(i + 1..i + 3) == Some(b"//") {
                continue;
            }
            return Some((i, ':'));
        }
    }
    None
}

fn redact_text_lines(text: &str) -> String {
    if text.contains("-----BEGIN ") && text.contains("PRIVATE KEY") {
        return "<REDACTED_PRIVATE_KEY>".into();
    }
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        let delim = find_first_kv_delimiter(line);
        let key_sensitive = delim.is_some_and(|(idx, _)| is_sensitive_key(&line[..idx]));
        let marker_sensitive = lower.contains("password")
            || lower.contains("secret")
            || lower.contains("token")
            || lower.contains("apikey")
            || lower.contains("api_key")
            || lower.contains("access_key")
            || lower.contains("privatekey")
            || lower.contains("private_key")
            || lower.contains("presharedkey")
            || lower.contains("sharedkey")
            || lower.contains("privkey")
            || lower.contains("masterkey")
            || lower.contains("signingkey")
            || lower.contains("cookiekey")
            || lower.contains("webhookkey")
            || lower.contains("appkey")
            || lower.contains("clientkey")
            || lower.contains("passphrase")
            || lower.contains("cookie_secret")
            || lower.contains("gemini_key")
            || lower.contains("caddypath")
            || lower.contains("authkey")
            || lower.contains("auth_key")
            || lower.contains("pre_authkey")
            || lower.contains("preauthkey")
            || lower.contains("hskey-")
            || lower.contains("static-auth-secret");
        if key_sensitive || marker_sensitive {
            if let Some((idx, ch)) = delim {
                let after = line[idx + 1..].trim();
                if ch == ':' && (after.is_empty() || after.starts_with('#')) {
                    out.push_str(line);
                } else {
                    out.push_str(&line[..idx]);
                    if ch == '=' {
                        out.push_str("=<REDACTED>");
                    } else {
                        out.push_str(": <REDACTED>");
                    }
                }
            } else {
                out.push_str("<REDACTED>");
            }
        } else {
            out.push_str(&redact_inline_kv_tokens_inner(line, true));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_secrets_masks_extra_params_pre_authkey_cron_and_coturn_user_while_preserving_nonsecrets() {
        let mut inv = MigrationInventory::empty(HostProfile::Narwal, "/mock");
        let mut env = BTreeMap::new();
        env.insert(
            "extra_params".into(),
            "--o:admin_console.password=collabAdminPw_9911 --o:ssl.enable=false --o:ssl.termination=true".into(),
        );
        env.insert("DISPATCHARR_ENV".into(), "aio".into());
        env.insert(
            "CELERY_BROKER_URL".into(),
            "redis://localhost:6379/0".into(),
        );
        inv.containers.push(ContainerService {
            name: "collabora".into(),
            source_file: "etc/systemd/system/container-collabora.service".into(),
            source_kind: "systemd".into(),
            env,
            ..Default::default()
        });
        inv.collabora = Some(CollaboraConfig {
            source_file: "etc/systemd/system/container-collabora.service".into(),
            alias_group: None,
            extra_params: Some(
                "--o:admin_console.password=collabAdminPw_9911 --o:ssl.enable=false".into(),
            ),
            raw_unit: "[Service]\nExecStart=/usr/bin/podman run collabora\n".into(),
        });
        inv.headscales.push(HeadscaleInventory {
            instance_name: "headscale".into(),
            source_file: "etc/headscale/config.yaml".into(),
            headplane_yaml: Some(
                "server:\n  cookie_secret: hp-secret\nintegration:\n  agent:\n    pre_authkey: \"rawPreAuthNoHskey_9911\"\n"
                    .into(),
            ),
            ..Default::default()
        });
        inv.cron_jobs.push(CronJobRecord {
            source: "etc/cron.d/testjob".into(),
            schedule: "*/10 * * * *".into(),
            command: "API_KEY=cronEnvKey_9911 /usr/local/bin/sync".into(),
        });
        inv.xmeta = Some(XMetaConfig {
            source_file: "opt/xmeta/coturn/turnserver.conf".into(),
            coturn_conf: Some(
                "listening-port=3478\nstatic-auth-secret=turnSecret_9911\nuser=alice:turnUserPw_9911\n"
                    .into(),
            ),
            ..Default::default()
        });

        inv.redact_secrets();

        let collab_env = &inv.containers[0].env;
        let ep = collab_env.get("extra_params").unwrap();
        assert!(!ep.contains("collabAdminPw_9911"));
        assert!(ep.contains("--o:admin_console.password=<REDACTED>"));
        assert!(ep.contains("--o:ssl.enable=false"));
        assert!(ep.contains("--o:ssl.termination=true"));
        assert_eq!(collab_env.get("DISPATCHARR_ENV").unwrap(), "aio");
        assert_eq!(
            collab_env.get("CELERY_BROKER_URL").unwrap(),
            "redis://localhost:6379/0"
        );

        let collab_cfg_ep = inv.collabora.as_ref().unwrap().extra_params.as_deref().unwrap();
        assert!(!collab_cfg_ep.contains("collabAdminPw_9911"));
        assert!(collab_cfg_ep.contains("--o:ssl.enable=false"));

        let hp = inv.headscales[0].headplane_yaml.as_deref().unwrap();
        assert!(!hp.contains("rawPreAuthNoHskey_9911"));
        assert!(!hp.contains("hp-secret"));

        let cmd = &inv.cron_jobs[0].command;
        assert!(!cmd.contains("cronEnvKey_9911"));
        assert_eq!(cmd, "API_KEY=<REDACTED> /usr/local/bin/sync");

        let tc = inv.xmeta.as_ref().unwrap().coturn_conf.as_deref().unwrap();
        assert!(!tc.contains("turnSecret_9911"));
        assert!(!tc.contains("turnUserPw_9911"));
        assert!(tc.contains("user=alice:<REDACTED>"));
        assert!(tc.contains("listening-port=3478"));
    }

    #[test]
    fn redact_secrets_fixes_mas_encryption_nested_cron_auth_coturn_spaces_and_passport_url() {
        let mut inv = MigrationInventory::empty(HostProfile::Narwal, "/mock");
        let mut env = BTreeMap::new();
        env.insert(
            "PASSPORT_CHECK_URL".into(),
            "https://passport.xirtus.com/check".into(),
        );
        env.insert("DB_PASS".into(), "dbPass_9911".into());
        env.insert("TURN_PASS".into(), "turnPass_9911".into());
        env.insert("PASS".into(), "barePass_9911".into());
        inv.containers.push(ContainerService {
            name: "xmeta-private-passage".into(),
            source_file: "opt/xmeta/deploy/narwal/docker-compose.yml".into(),
            source_kind: "compose".into(),
            env,
            ..Default::default()
        });
        inv.xmeta = Some(XMetaConfig {
            source_file: "opt/xmeta/deploy/narwal/docker-compose.yml".into(),
            mas_config: Some(
                "secrets:\n  encryption: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n  keys:\n    - kid: k1\n      key_file: /data/k1.pem\n"
                    .into(),
            ),
            coturn_conf: Some(
                "listening-port=3478\nuser = bob:turnSpacePw_9911\nUSER=carol:turnUpperPw_9911\n"
                    .into(),
            ),
            ..Default::default()
        });
        inv.cron_jobs.push(CronJobRecord {
            source: "etc/cron.d/jobs".into(),
            schedule: "0 1 * * *".into(),
            command: "JAVA_OPTS=\"-Dadmin.password=cronQuotedJavaPw_9911 -Xmx1g\" /usr/bin/java -jar a.jar".into(),
        });
        inv.cron_jobs.push(CronJobRecord {
            source: "etc/cron.d/jobs".into(),
            schedule: "0 2 * * *".into(),
            command: "JAVA_OPTS=-Dadmin.password=cronUnquotedJavaPw_9911 /usr/bin/java -jar b.jar".into(),
        });
        inv.cron_jobs.push(CronJobRecord {
            source: "etc/cron.d/jobs".into(),
            schedule: "0 3 * * *".into(),
            command: "/usr/bin/curl -H \"Authorization: Bearer cronBearer_9911\" -H \"Proxy-Authorization: Basic dXNlcjpwYXNz\" https://example.com".into(),
        });

        inv.redact_secrets();

        let p_env = &inv.containers[0].env;
        assert_eq!(
            p_env.get("PASSPORT_CHECK_URL").unwrap(),
            "https://passport.xirtus.com/check"
        );
        assert_eq!(p_env.get("DB_PASS").unwrap(), "<REDACTED>");
        assert_eq!(p_env.get("TURN_PASS").unwrap(), "<REDACTED>");
        assert_eq!(p_env.get("PASS").unwrap(), "<REDACTED>");

        let mas = inv.xmeta.as_ref().unwrap().mas_config.as_deref().unwrap();
        assert!(!mas.contains("0123456789abcdef"));
        assert!(mas.contains("secrets:\n"));
        assert!(mas.contains("  encryption: <REDACTED>\n"));

        let tc = inv.xmeta.as_ref().unwrap().coturn_conf.as_deref().unwrap();
        assert!(!tc.contains("turnSpacePw_9911"));
        assert!(!tc.contains("turnUpperPw_9911"));
        assert!(tc.contains("user = bob:<REDACTED>"));
        assert!(tc.contains("USER=carol:<REDACTED>"));

        let c0 = &inv.cron_jobs[0].command;
        assert!(!c0.contains("cronQuotedJavaPw_9911"));
        assert_eq!(
            c0,
            "JAVA_OPTS=\"-Dadmin.password=<REDACTED> -Xmx1g\" /usr/bin/java -jar a.jar"
        );
        let c1 = &inv.cron_jobs[1].command;
        assert!(!c1.contains("cronUnquotedJavaPw_9911"));
        assert_eq!(
            c1,
            "JAVA_OPTS=-Dadmin.password=<REDACTED> /usr/bin/java -jar b.jar"
        );
        let c2 = &inv.cron_jobs[2].command;
        assert!(!c2.contains("cronBearer_9911"));
        assert!(!c2.contains("dXNlcjpwYXNz"));
        assert_eq!(
            c2,
            "/usr/bin/curl -H \"Authorization: Bearer <REDACTED>\" -H \"Proxy-Authorization: Basic <REDACTED>\" https://example.com"
        );
    }
}
