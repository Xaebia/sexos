// SPDX-License-Identifier: GPL-3.0-only
//! `sex-migrate`: SexOS Server migration toolkit for `zima` and `narwal`.
//!
//! Scans legacy Linux container stacks (Podman/Docker compose & quadlets, Caddy,
//! AdGuardHome, Headscale, qBittorrent, *Arr suite, Jellyfin, Navidrome, Immich,
//! Nextcloud, WireGuard egress, ACME/TLS, S3, DAV, IPTV, Radicle), packs them into
//! a Leeloo Multipass Server Trousseau (`STROUS01`), generates a ready-to-boot
//! `/system/server.toml`, restores & verifies bundles, and prints RAM/parity reports.

pub mod packer;
pub mod report;
pub mod scanner;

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
            Self::Zima => "zima.tailnet.internal",
            Self::Narwal => "narwal.tailnet.internal",
        }
    }
}

/// Discovered Podman/Docker compose service or systemd quadlet unit.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerService {
    pub name: String,
    pub source_file: String,
    pub source_kind: String, // "compose" or "quadlet"
    pub image: String,
    pub ports: Vec<String>,
    pub volumes: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// Discovered Caddyfile reverse proxy site.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaddySite {
    pub host: String,
    pub upstreams: Vec<String>,
    pub tls_email: Option<String>,
    pub source_file: String,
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

/// Discovered Headscale configuration, ACLs, and keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadscaleInventory {
    pub source_file: String,
    pub server_url: Option<String>,
    pub base_domain: Option<String>,
    pub ip_prefixes: Vec<String>,
    pub acl_json: Option<String>,
    pub node_key_pem: Option<String>,
    pub preauth_keys: Vec<String>,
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

/// Discovered *Arr service (`sonarr`, `radarr`, `prowlarr`, `lidarr`, `readarr`, `bazarr`).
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
}

/// Discovered Navidrome music server configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavidromeConfig {
    pub source_file: String,
    pub music_folder: Option<String>,
    pub port: Option<u16>,
    pub base_url: Option<String>,
    pub scrobble_enabled: bool,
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

/// Extra discovered secret/config files (ACME, TLS, S3, DAV, IPTV, Radicle).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedArtifact {
    pub name: String,
    pub source_file: String,
    pub content: String,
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
}

impl MigrationInventory {
    pub fn empty(host: HostProfile, scan_root: impl Into<String>) -> Self {
        Self {
            schema_version: 1,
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
        }
    }
}
