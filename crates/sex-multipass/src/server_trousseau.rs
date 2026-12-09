// SPDX-License-Identifier: GPL-3.0-only
//! Server Trousseau & Multipass Server Identity.
//!
//! Lifts desktop Leeloo Trousseau's 64 KiB single-shot bundle limit into a chunked,
//! multi-MiB end-to-end encrypted bundle format (`STROUS01`) keyed by the owner's
//! 256-bit Leeloo Multipass / Trousseau key (24-word BIP-39 recovery phrase).
//!
//! Each chunk is independently authenticated with XChaCha20-Poly1305, binding the
//! fixed bundle header, chunk index, and final-chunk marker as associated data so
//! truncation, reordering, or header tampering are cryptographically rejected.
//!
//! Secret slots can be loaded directly into a RAM-only [`shibari::Keeper`] on boot so
//! SexOS server engines hold opaque [`shibari::Knot`] handles rather than raw key bytes.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use hmac::{Hmac, Mac};
use leeloo_trousseau::Key as TrousseauKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shibari::{Keeper, Knot, Owner};
use zeroize::Zeroize;

/// Magic header for SexOS chunked Server Trousseau bundles.
pub const SERVER_TROUSSEAU_MAGIC: &[u8; 8] = b"STROUS01";
/// Current binary format version.
pub const FORMAT_VERSION: u16 = 1;
/// Fixed header size in bytes:
/// magic(8) + version(2) + flags(2) + key_id(8) + created(8)
/// + host_id_hash(16) + nonce_prefix(16) + chunk_size(4)
/// + chunk_count(4) + total_plaintext_len(8) = 76 bytes.
pub const HEADER_LEN: usize = 76;
/// Poly1305 authentication tag length.
pub const TAG_LEN: usize = 16;
/// Default AEAD chunk plaintext size (64 KiB).
pub const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;
/// Minimum allowed AEAD chunk plaintext size (4 KiB).
pub const MIN_CHUNK_SIZE: usize = 4 * 1024;
/// Maximum allowed AEAD chunk plaintext size (1 MiB).
pub const MAX_CHUNK_SIZE: usize = 1024 * 1024;
/// Maximum total sealed server bundle size (64 MiB — lifts desktop's 64 KiB cap).
pub const MAX_SERVER_BUNDLE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of typed slots in a Server Trousseau.
pub const MAX_SERVER_SLOTS: usize = 1024;
/// Maximum size of a single slot payload (16 MiB, e.g. Immich/Watch metadata indexes).
pub const MAX_SLOT_BYTES: usize = 16 * 1024 * 1024;

/// Slot flag: slot contains secret material (keys, tokens, credentials).
pub const SLOT_FLAG_SECRET: u16 = 1 << 0;
/// Slot flag: on SexOS Server boot, secret should be tied into Shibari RAM-only Keeper.
pub const SLOT_FLAG_SHIBARI_ONLY: u16 = 1 << 1;

type HmacSha256 = Hmac<Sha256>;

fn hkdf_sha256(key: &[u8; 32], info: &[u8]) -> [u8; 32] {
    let mut ext = <HmacSha256 as Mac>::new_from_slice(&[0u8; 32]).expect("hmac key");
    ext.update(key);
    let prk = ext.finalize().into_bytes();
    let mut exp = <HmacSha256 as Mac>::new_from_slice(&prk).expect("hmac prk");
    exp.update(info);
    exp.update(&[1]);
    exp.finalize().into_bytes().into()
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let d = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Derive the Server Trousseau AEAD sealing key (domain-separated from desktop trousseau).
pub fn derive_server_seal_key(key: &TrousseauKey) -> [u8; 32] {
    hkdf_sha256(key.bytes(), b"sexos server trousseau v1 seal")
}

/// Derive the Passport access token for Server Trousseau cloud sync.
pub fn derive_server_access_token(key: &TrousseauKey) -> [u8; 32] {
    hkdf_sha256(key.bytes(), b"sexos server trousseau v1 passport access")
}

/// Derive a deterministic 16-byte server identity fingerprint bound to the owner's key + host name.
pub fn derive_server_fingerprint(key: &TrousseauKey, host_name: &str) -> [u8; 16] {
    let mut ik = hkdf_sha256(key.bytes(), b"sexos server trousseau v1 identity");
    let mut mac = <HmacSha256 as Mac>::new_from_slice(&ik).expect("hmac key");
    mac.update(b"host:");
    mac.update(host_name.as_bytes());
    let digest = mac.finalize().into_bytes();
    ik.zeroize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

/// Hash a host name into the 16-byte header host identifier.
pub fn host_id_hash(host_name: &str) -> [u8; 16] {
    let d = sha256_bytes(host_name.as_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

/// Operational role of a SexOS Server host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServerRole {
    /// Primary NAS, media, photo, and cloud host (e.g. `zima`).
    PrimaryMediaNas,
    /// Edge gateway, DNS, ingress, Headscale, and VPN egress host (e.g. `narwal`).
    EdgeGateway,
    /// Single-node all-in-one server.
    AllInOne,
    /// Custom server profile.
    Custom,
}

impl ServerRole {
    pub fn as_str(self) -> &'static str {
        match self {
            ServerRole::PrimaryMediaNas => "primary_media_nas",
            ServerRole::EdgeGateway => "edge_gateway",
            ServerRole::AllInOne => "all_in_one",
            ServerRole::Custom => "custom",
        }
    }
}

/// Multipass Server Identity binding a server host to the owner's Leeloo Multipass key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerIdentity {
    pub host_name: String,
    pub tailnet_fqdn: String,
    pub owner_key_id: [u8; 8],
    pub server_fingerprint: [u8; 16],
    pub role: ServerRole,
    pub created_at: u64,
}

impl ServerIdentity {
    pub fn derive(
        key: &TrousseauKey,
        host_name: &str,
        tailnet_fqdn: &str,
        role: ServerRole,
        created_at: u64,
    ) -> Self {
        Self {
            host_name: host_name.into(),
            tailnet_fqdn: tailnet_fqdn.into(),
            owner_key_id: key.id(),
            server_fingerprint: derive_server_fingerprint(key, host_name),
            role,
            created_at,
        }
    }

    pub fn fingerprint_hex(&self) -> String {
        hex_encode(&self.server_fingerprint)
    }

    pub fn key_id_hex(&self) -> String {
        hex_encode(&self.owner_key_id)
    }
}

/// Typed server secret and configuration slot kinds stored inside a Server Trousseau.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u16)]
pub enum ServerSlotKind {
    /// Primary boot configuration (`/system/server.toml`).
    ServerConfig = 1,
    /// ACME account key & registration metadata.
    AcmeAccount = 2,
    /// TLS certificate chain or private key.
    TlsCert = 3,
    /// Headscale/Tailnet node private key.
    HeadscaleNodeKey = 4,
    /// Headscale pre-authentication keys.
    HeadscalePreauthKey = 5,
    /// Headscale/Tailnet ACL policy document.
    HeadscaleAcl = 6,
    /// WireGuard VPN egress configuration (e.g. `ch-zurich`, `nl-amsterdam`).
    WireGuardEgress = 7,
    /// S3-compatible object storage access/secret keys.
    S3Credentials = 8,
    /// DAV / CalDAV / CardDAV account credentials.
    DavAccount = 9,
    /// *Arr / Torznab / Prowlarr indexer API keys.
    ArrIndexerKey = 10,
    /// IPTV M3U / EPG URLs and credentials.
    IptvCredentials = 11,
    /// Radicle node cryptographic identity.
    RadicleIdentity = 12,
    /// Watch & scrobble history metadata index (Jellyfin/Trakt/ListenBrainz).
    WatchScrobbleIndex = 13,
    /// Immich / Gaze photo album & asset metadata index.
    ImmichAlbumIndex = 14,
    /// Native SexOS server engine manifest (ingress, dns, torrent, cloud, etc.).
    EngineManifest = 15,
    /// Container unit definition (compose service, quadlet, or `container-*.service`).
    ContainerUnit = 16,
    /// Systemd service, timer, mount, or automount unit.
    SystemdUnit = 17,
    /// Scheduled cron job entry (`crontab` or `/etc/cron.d/*`).
    CronJob = 18,
    /// Host storage topology (Btrfs pools, `/etc/fstab`, `/etc/exports`, `/etc/samba/smb.conf`).
    StorageTopology = 19,
    /// Host firewall ruleset and port ACL policy (e.g. `/etc/narwal/guard.nft`).
    FirewallPolicy = 20,
    /// Multi-instance Headscale + Headplane configuration, DERP/STUN, split DNS & extra records.
    HeadscaleInstance = 21,
    /// Gluetun VPN gateway config, PIA port-forwarding state, `vpn-widget.py` & `pf-sync.sh`.
    GluetunVpn = 22,
    /// RustDesk relay (`hbbs`/`hbbr`/`rustdesk-api`) config and Ed25519 identity keypair.
    RustDeskRelay = 23,
    /// Matrix Synapse, MAS, Passport, Realtime, World, Private-Passage & Coturn stack.
    MatrixXMeta = 24,
    /// Nextcloud + Collabora CODE cloud office config and cron integration.
    CloudOffice = 25,
    /// Media & reader apps (Kavita, Audiobookshelf, Koito, Navidrome, Dispatcharr, Tracearr, proxies).
    MediaReaderStack = 26,
    /// Torrent control plane (`qui` `config.toml` & qBittorrent config).
    TorrentControl = 27,
    /// Homarr board metadata, custom frosted-glass CSS, apps, items, search engines & integrations.
    HomarrBoard = 28,
    /// Homarr uploaded wallpaper/logo media blob extracted from `db.sqlite`.
    HomarrMedia = 29,
    /// Ops & fleet telemetry tools (Dashdot, Glances, Headplane, Cockpit).
    OpsTelemetry = 30,
    /// Agent/automation workloads (Narhorn, Dresby, Dograh, pollers, `sexos-runner@`).
    AgentWorkload = 31,
    /// Static web site / asset bundle served by edge proxy (`kawai`, `data`, `play`).
    StaticSite = 32,
}

impl ServerSlotKind {
    pub fn from_tag(tag: u16) -> Option<Self> {
        match tag {
            1 => Some(Self::ServerConfig),
            2 => Some(Self::AcmeAccount),
            3 => Some(Self::TlsCert),
            4 => Some(Self::HeadscaleNodeKey),
            5 => Some(Self::HeadscalePreauthKey),
            6 => Some(Self::HeadscaleAcl),
            7 => Some(Self::WireGuardEgress),
            8 => Some(Self::S3Credentials),
            9 => Some(Self::DavAccount),
            10 => Some(Self::ArrIndexerKey),
            11 => Some(Self::IptvCredentials),
            12 => Some(Self::RadicleIdentity),
            13 => Some(Self::WatchScrobbleIndex),
            14 => Some(Self::ImmichAlbumIndex),
            15 => Some(Self::EngineManifest),
            16 => Some(Self::ContainerUnit),
            17 => Some(Self::SystemdUnit),
            18 => Some(Self::CronJob),
            19 => Some(Self::StorageTopology),
            20 => Some(Self::FirewallPolicy),
            21 => Some(Self::HeadscaleInstance),
            22 => Some(Self::GluetunVpn),
            23 => Some(Self::RustDeskRelay),
            24 => Some(Self::MatrixXMeta),
            25 => Some(Self::CloudOffice),
            26 => Some(Self::MediaReaderStack),
            27 => Some(Self::TorrentControl),
            28 => Some(Self::HomarrBoard),
            29 => Some(Self::HomarrMedia),
            30 => Some(Self::OpsTelemetry),
            31 => Some(Self::AgentWorkload),
            32 => Some(Self::StaticSite),
            _ => None,
        }
    }

    pub fn tag(self) -> u16 {
        self as u16
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ServerConfig => "server_config",
            Self::AcmeAccount => "acme_account",
            Self::TlsCert => "tls_cert",
            Self::HeadscaleNodeKey => "headscale_node_key",
            Self::HeadscalePreauthKey => "headscale_preauth_key",
            Self::HeadscaleAcl => "headscale_acl",
            Self::WireGuardEgress => "wireguard_egress",
            Self::S3Credentials => "s3_credentials",
            Self::DavAccount => "dav_account",
            Self::ArrIndexerKey => "arr_indexer_key",
            Self::IptvCredentials => "iptv_credentials",
            Self::RadicleIdentity => "radicle_identity",
            Self::WatchScrobbleIndex => "watch_scrobble_index",
            Self::ImmichAlbumIndex => "immich_album_index",
            Self::EngineManifest => "engine_manifest",
            Self::ContainerUnit => "container_unit",
            Self::SystemdUnit => "systemd_unit",
            Self::CronJob => "cron_job",
            Self::StorageTopology => "storage_topology",
            Self::FirewallPolicy => "firewall_policy",
            Self::HeadscaleInstance => "headscale_instance",
            Self::GluetunVpn => "gluetun_vpn",
            Self::RustDeskRelay => "rustdesk_relay",
            Self::MatrixXMeta => "matrix_xmeta",
            Self::CloudOffice => "cloud_office",
            Self::MediaReaderStack => "media_reader_stack",
            Self::TorrentControl => "torrent_control",
            Self::HomarrBoard => "homarr_board",
            Self::HomarrMedia => "homarr_media",
            Self::OpsTelemetry => "ops_telemetry",
            Self::AgentWorkload => "agent_workload",
            Self::StaticSite => "static_site",
        }
    }

    /// Whether this slot kind holds sensitive secret material by default.
    pub fn is_secret_by_default(self) -> bool {
        matches!(
            self,
            Self::AcmeAccount
                | Self::TlsCert
                | Self::HeadscaleNodeKey
                | Self::HeadscalePreauthKey
                | Self::WireGuardEgress
                | Self::S3Credentials
                | Self::DavAccount
                | Self::ArrIndexerKey
                | Self::IptvCredentials
                | Self::RadicleIdentity
                | Self::ContainerUnit
                | Self::HeadscaleInstance
                | Self::GluetunVpn
                | Self::RustDeskRelay
                | Self::MatrixXMeta
                | Self::CloudOffice
                | Self::MediaReaderStack
                | Self::TorrentControl
                | Self::AgentWorkload
        )
    }

    /// Whether this slot should be loaded into Shibari's RAM-only Keeper on boot.
    pub fn is_shibari_by_default(self) -> bool {
        matches!(
            self,
            Self::AcmeAccount
                | Self::HeadscaleNodeKey
                | Self::HeadscalePreauthKey
                | Self::WireGuardEgress
                | Self::S3Credentials
                | Self::DavAccount
                | Self::ArrIndexerKey
                | Self::IptvCredentials
                | Self::RadicleIdentity
                | Self::ContainerUnit
                | Self::HeadscaleInstance
                | Self::GluetunVpn
                | Self::RustDeskRelay
                | Self::MatrixXMeta
                | Self::CloudOffice
                | Self::MediaReaderStack
                | Self::TorrentControl
                | Self::AgentWorkload
        )
    }

    /// Canonical SexOS Server target path for a slot of this kind with the given logical name.
    pub fn default_target_path(self, name: &str) -> String {
        let mut safe = sanitize_segment(name);
        if safe.len() > 180 {
            safe.truncate(180);
            if safe == "." || safe == ".." {
                safe = "item".into();
            }
        }
        match self {
            Self::ServerConfig => "/system/server.toml".into(),
            Self::AcmeAccount => format!("/system/server/acme/{safe}.json"),
            Self::TlsCert => format!("/system/server/tls/{safe}"),
            Self::HeadscaleNodeKey => format!("/system/server/headscale/{safe}.key"),
            Self::HeadscalePreauthKey => format!("/system/server/headscale/{safe}.preauth.json"),
            Self::HeadscaleAcl => "/system/server/headscale/acl.json".into(),
            Self::WireGuardEgress => format!("/system/server/wg/{safe}.conf"),
            Self::S3Credentials => format!("/system/server/s3/{safe}.json"),
            Self::DavAccount => format!("/system/server/dav/{safe}.json"),
            Self::ArrIndexerKey => format!("/system/server/arr/{safe}.json"),
            Self::IptvCredentials => format!("/system/server/iptv/{safe}.json"),
            Self::RadicleIdentity => format!("/system/server/radicle/{safe}.key"),
            Self::WatchScrobbleIndex => format!("/system/server/media/{safe}.json"),
            Self::ImmichAlbumIndex => format!("/system/server/photos/{safe}.json"),
            Self::EngineManifest => format!("/system/server/engines/{safe}.toml"),
            Self::ContainerUnit => format!("/system/server/containers/{safe}.json"),
            Self::SystemdUnit => format!("/system/server/systemd/{safe}.json"),
            Self::CronJob => format!("/system/server/cron/{safe}.json"),
            Self::StorageTopology => format!("/system/server/storage/{safe}.json"),
            Self::FirewallPolicy => format!("/system/server/firewall/{safe}.json"),
            Self::HeadscaleInstance => format!("/system/server/headscale/{safe}.inst.json"),
            Self::GluetunVpn => format!("/system/server/vpn/{safe}.json"),
            Self::RustDeskRelay => format!("/system/server/rustdesk/{safe}.json"),
            Self::MatrixXMeta => format!("/system/server/comms/{safe}.json"),
            Self::CloudOffice => format!("/system/server/cloud/{safe}.json"),
            Self::MediaReaderStack => format!("/system/server/media_apps/{safe}.json"),
            Self::TorrentControl => format!("/system/server/torrent/{safe}.json"),
            Self::HomarrBoard => format!("/system/server/homarr/{safe}.json"),
            Self::HomarrMedia => format!("/system/server/homarr/media/{safe}"),
            Self::OpsTelemetry => format!("/system/server/ops/{safe}.json"),
            Self::AgentWorkload => format!("/system/server/agents/{safe}.json"),
            Self::StaticSite => format!("/system/server/sites/{safe}.json"),
        }
    }
}

fn sanitize_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out == "." || out == ".." {
        "item".into()
    } else {
        out
    }
}

/// Validates that a slot restore target path stays strictly within `/system/server.toml`
/// or `/system/server/...` with no traversal segments, empty segments, or NUL bytes.
pub fn is_safe_server_path(path: &str) -> bool {
    if path == "/system/server.toml" {
        return true;
    }
    let Some(rest) = path.strip_prefix("/system/server/") else {
        return false;
    };
    if rest.is_empty() || path.len() > 240 || path.contains('\0') {
        return false;
    }
    rest.split('/').all(|seg| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    })
}

/// One typed slot inside a Server Trousseau. Secret payloads are zeroized on drop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerSlot {
    pub kind: ServerSlotKind,
    pub name: String,
    pub target_path: String,
    pub flags: u16,
    pub data: Vec<u8>,
}

impl Drop for ServerSlot {
    fn drop(&mut self) {
        if self.flags & SLOT_FLAG_SECRET != 0 {
            self.data.zeroize();
        }
    }
}

impl ServerSlot {
    pub fn new(kind: ServerSlotKind, name: impl Into<String>, data: Vec<u8>) -> Self {
        let name = name.into();
        let target_path = kind.default_target_path(&name);
        let mut flags = 0u16;
        if kind.is_secret_by_default() {
            flags |= SLOT_FLAG_SECRET;
        }
        if kind.is_shibari_by_default() {
            flags |= SLOT_FLAG_SHIBARI_ONLY;
        }
        Self { kind, name, target_path, flags, data }
    }

    pub fn with_target_path(mut self, path: impl Into<String>) -> Self {
        self.target_path = path.into();
        self
    }

    pub fn with_secret_flags(mut self, secret: bool, shibari_only: bool) -> Self {
        self.flags = 0;
        if secret {
            self.flags |= SLOT_FLAG_SECRET;
        }
        if shibari_only {
            self.flags |= SLOT_FLAG_SHIBARI_ONLY;
        }
        self
    }

    pub fn is_secret(&self) -> bool {
        self.flags & SLOT_FLAG_SECRET != 0
    }

    pub fn is_shibari_only(&self) -> bool {
        self.flags & SLOT_FLAG_SHIBARI_ONLY != 0
    }

    pub fn sha256_hex(&self) -> String {
        hex_encode(&sha256_bytes(&self.data))
    }
}

/// Summary metadata for one slot recorded inside [`ServerTrousseauManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSummary {
    pub kind: ServerSlotKind,
    pub name: String,
    pub target_path: String,
    pub byte_len: u64,
    pub sha256_hex: String,
    pub secret: bool,
    pub shibari_only: bool,
}

/// Plaintext manifest embedded inside the encrypted Server Trousseau payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerTrousseauManifest {
    pub schema_version: u16,
    pub identity: ServerIdentity,
    pub created_at: u64,
    pub slots: Vec<SlotSummary>,
}

/// Unencrypted bundle header (authenticated as AAD in every chunk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServerBundleHeader {
    pub version: u16,
    pub flags: u16,
    pub key_id: [u8; 8],
    pub created_at: u64,
    pub host_id_hash: [u8; 16],
    pub nonce_prefix: [u8; 16],
    pub chunk_size: u32,
    pub chunk_count: u32,
    pub total_plaintext_len: u64,
}

impl ServerBundleHeader {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0..8].copy_from_slice(SERVER_TROUSSEAU_MAGIC);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..20].copy_from_slice(&self.key_id);
        out[20..28].copy_from_slice(&self.created_at.to_le_bytes());
        out[28..44].copy_from_slice(&self.host_id_hash);
        out[44..60].copy_from_slice(&self.nonce_prefix);
        out[60..64].copy_from_slice(&self.chunk_size.to_le_bytes());
        out[64..68].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[68..76].copy_from_slice(&self.total_plaintext_len.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> core::result::Result<Self, ServerTrousseauError> {
        if bytes.len() < HEADER_LEN || &bytes[0..8] != SERVER_TROUSSEAU_MAGIC {
            return Err(ServerTrousseauError::NotABundle);
        }
        let version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(ServerTrousseauError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes(bytes[10..12].try_into().unwrap());
        let mut key_id = [0u8; 8];
        key_id.copy_from_slice(&bytes[12..20]);
        let created_at = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
        let mut host_id_hash = [0u8; 16];
        host_id_hash.copy_from_slice(&bytes[28..44]);
        let mut nonce_prefix = [0u8; 16];
        nonce_prefix.copy_from_slice(&bytes[44..60]);
        let chunk_size = u32::from_le_bytes(bytes[60..64].try_into().unwrap());
        let chunk_count = u32::from_le_bytes(bytes[64..68].try_into().unwrap());
        let total_plaintext_len = u64::from_le_bytes(bytes[68..76].try_into().unwrap());

        if (chunk_size as usize) < MIN_CHUNK_SIZE || (chunk_size as usize) > MAX_CHUNK_SIZE {
            return Err(ServerTrousseauError::Damaged);
        }
        if chunk_count == 0 {
            return Err(ServerTrousseauError::Damaged);
        }

        Ok(Self {
            version,
            flags,
            key_id,
            created_at,
            host_id_hash,
            nonce_prefix,
            chunk_size,
            chunk_count,
            total_plaintext_len,
        })
    }
}

/// Errors produced when sealing, inspecting, opening, or loading a Server Trousseau.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerTrousseauError {
    NotABundle,
    UnsupportedVersion(u16),
    WrongKey,
    Damaged,
    TooBig,
    InvalidSlot(String),
    InvalidChunkSize,
    IntegrityMismatch(String),
    ShibariFull,
}

/// An opened, verified Server Trousseau ready for boot restoration or inspection.
#[derive(Clone, Debug)]
pub struct OpenedServerTrousseau {
    pub header: ServerBundleHeader,
    pub manifest: ServerTrousseauManifest,
    pub slots: Vec<ServerSlot>,
}

impl OpenedServerTrousseau {
    /// Find a slot by kind and logical name.
    pub fn find_slot(&self, kind: ServerSlotKind, name: &str) -> Option<&ServerSlot> {
        self.slots.iter().find(|s| s.kind == kind && s.name == name)
    }

    /// Return all slots matching a given kind.
    pub fn slots_of_kind(&self, kind: ServerSlotKind) -> Vec<&ServerSlot> {
        self.slots.iter().filter(|s| s.kind == kind).collect()
    }

    /// Load every Shibari-bound secret slot directly into a RAM-only [`shibari::Keeper`],
    /// returning a map from canonical slot key (`"<kind>:<name>"`) to its opaque [`Knot`].
    pub fn load_secrets_into_shibari(
        &self,
        owner: Owner,
        keeper: &mut Keeper,
    ) -> core::result::Result<BTreeMap<String, Knot>, ServerTrousseauError> {
        let mut knots = BTreeMap::new();
        for slot in &self.slots {
            if !slot.is_shibari_only() {
                continue;
            }
            let label = format!("{}:{}", slot.kind.as_str(), slot.name);
            let knot = keeper
                .tie(owner, &label, &slot.data)
                .map_err(|_| ServerTrousseauError::ShibariFull)?;
            knots.insert(label, knot);
        }
        Ok(knots)
    }
}

fn chunk_nonce(prefix: &[u8; 16], chunk_index: u32) -> [u8; 24] {
    let mut nonce = [0u8; 24];
    nonce[0..16].copy_from_slice(prefix);
    nonce[16..24].copy_from_slice(&(chunk_index as u64).to_le_bytes());
    nonce
}

fn chunk_aad(header_bytes: &[u8; HEADER_LEN], chunk_index: u32, is_final: bool) -> [u8; HEADER_LEN + 5] {
    let mut aad = [0u8; HEADER_LEN + 5];
    aad[0..HEADER_LEN].copy_from_slice(header_bytes);
    aad[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&chunk_index.to_le_bytes());
    aad[HEADER_LEN + 4] = is_final as u8;
    aad
}

/// Inspect the unencrypted header of a Server Trousseau bundle without the key.
pub fn inspect_header(bundle: &[u8]) -> core::result::Result<ServerBundleHeader, ServerTrousseauError> {
    ServerBundleHeader::decode(bundle)
}

/// Seal a server's identity and typed slots into a chunked multi-MiB E2E-encrypted bundle.
///
/// `nonce_prefix` must be 16 fresh random bytes from the caller's CSPRNG for every seal.
pub fn seal_server_bundle(
    key: &TrousseauKey,
    identity: &ServerIdentity,
    nonce_prefix: [u8; 16],
    created_at: u64,
    slots: &[ServerSlot],
    chunk_size: usize,
) -> core::result::Result<Vec<u8>, ServerTrousseauError> {
    if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size) {
        return Err(ServerTrousseauError::InvalidChunkSize);
    }
    if slots.len() > MAX_SERVER_SLOTS {
        return Err(ServerTrousseauError::TooBig);
    }

    let mut summaries = Vec::with_capacity(slots.len());
    for slot in slots {
        if slot.name.is_empty() || slot.name.len() > 128 {
            return Err(ServerTrousseauError::InvalidSlot(format!(
                "invalid slot name {:?}",
                slot.name
            )));
        }
        if !is_safe_server_path(&slot.target_path) {
            return Err(ServerTrousseauError::InvalidSlot(format!(
                "unsafe target path {:?}",
                slot.target_path
            )));
        }
        if slot.data.len() > MAX_SLOT_BYTES {
            return Err(ServerTrousseauError::TooBig);
        }
        summaries.push(SlotSummary {
            kind: slot.kind,
            name: slot.name.clone(),
            target_path: slot.target_path.clone(),
            byte_len: slot.data.len() as u64,
            sha256_hex: slot.sha256_hex(),
            secret: slot.is_secret(),
            shibari_only: slot.is_shibari_only(),
        });
    }

    let manifest = ServerTrousseauManifest {
        schema_version: FORMAT_VERSION,
        identity: identity.clone(),
        created_at,
        slots: summaries,
    };
    let manifest_json =
        serde_json::to_vec(&manifest).map_err(|_| ServerTrousseauError::Damaged)?;

    // Encode plaintext stream: manifest_len(u32) | manifest_json | slot_count(u32) | slots...
    let mut plain = Vec::with_capacity(
        8 + manifest_json.len()
            + slots
                .iter()
                .map(|s| 12 + s.name.len() + s.target_path.len() + s.data.len())
                .sum::<usize>(),
    );
    plain.extend_from_slice(&(manifest_json.len() as u32).to_le_bytes());
    plain.extend_from_slice(&manifest_json);
    plain.extend_from_slice(&(slots.len() as u32).to_le_bytes());
    for slot in slots {
        plain.extend_from_slice(&slot.kind.tag().to_le_bytes());
        plain.extend_from_slice(&(slot.name.len() as u16).to_le_bytes());
        plain.extend_from_slice(slot.name.as_bytes());
        plain.extend_from_slice(&(slot.target_path.len() as u16).to_le_bytes());
        plain.extend_from_slice(slot.target_path.as_bytes());
        plain.extend_from_slice(&slot.flags.to_le_bytes());
        plain.extend_from_slice(&(slot.data.len() as u32).to_le_bytes());
        plain.extend_from_slice(&slot.data);
    }

    let chunk_count = plain.len().div_ceil(chunk_size).max(1) as u32;
    let estimated_out = HEADER_LEN + plain.len() + (chunk_count as usize) * (4 + TAG_LEN);
    if estimated_out > MAX_SERVER_BUNDLE_BYTES {
        plain.zeroize();
        return Err(ServerTrousseauError::TooBig);
    }

    let header = ServerBundleHeader {
        version: FORMAT_VERSION,
        flags: 0,
        key_id: key.id(),
        created_at,
        host_id_hash: host_id_hash(&identity.host_name),
        nonce_prefix,
        chunk_size: chunk_size as u32,
        chunk_count,
        total_plaintext_len: plain.len() as u64,
    };
    let header_bytes = header.encode();

    let mut seal_key = derive_server_seal_key(key);
    let cipher = XChaCha20Poly1305::new((&seal_key).into());

    let mut out = Vec::with_capacity(estimated_out);
    out.extend_from_slice(&header_bytes);

    let mut offset = 0usize;
    for idx in 0..chunk_count {
        let end = (offset + chunk_size).min(plain.len());
        let is_final = idx + 1 == chunk_count;
        let nonce = chunk_nonce(&nonce_prefix, idx);
        let aad = chunk_aad(&header_bytes, idx, is_final);
        let ct = cipher
            .encrypt(
                XNonce::from_slice(&nonce),
                Payload { msg: &plain[offset..end], aad: &aad },
            )
            .map_err(|_| ServerTrousseauError::TooBig);
        let ct = match ct {
            Ok(c) => c,
            Err(e) => {
                plain.zeroize();
                seal_key.zeroize();
                return Err(e);
            }
        };
        out.extend_from_slice(&(ct.len() as u32).to_le_bytes());
        out.extend_from_slice(&ct);
        offset = end;
    }

    plain.zeroize();
    seal_key.zeroize();
    Ok(out)
}

/// Open and cryptographically verify a chunked Server Trousseau bundle under `key`.
pub fn open_server_bundle(
    key: &TrousseauKey,
    bundle: &[u8],
) -> core::result::Result<OpenedServerTrousseau, ServerTrousseauError> {
    if bundle.len() > MAX_SERVER_BUNDLE_BYTES {
        return Err(ServerTrousseauError::TooBig);
    }
    let header = ServerBundleHeader::decode(bundle)?;
    if header.key_id != key.id() {
        return Err(ServerTrousseauError::WrongKey);
    }
    let header_bytes: [u8; HEADER_LEN] = bundle[..HEADER_LEN].try_into().unwrap();
    if header.total_plaintext_len as usize > MAX_SERVER_BUNDLE_BYTES {
        return Err(ServerTrousseauError::TooBig);
    }

    let mut seal_key = derive_server_seal_key(key);
    let cipher = XChaCha20Poly1305::new((&seal_key).into());

    let mut plain = Vec::with_capacity(header.total_plaintext_len as usize);
    let mut cursor = HEADER_LEN;

    for idx in 0..header.chunk_count {
        if cursor + 4 > bundle.len() {
            plain.zeroize();
            seal_key.zeroize();
            return Err(ServerTrousseauError::Damaged);
        }
        let ct_len = u32::from_le_bytes(bundle[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        if ct_len < TAG_LEN
            || ct_len > (header.chunk_size as usize) + TAG_LEN
            || cursor + ct_len > bundle.len()
        {
            plain.zeroize();
            seal_key.zeroize();
            return Err(ServerTrousseauError::Damaged);
        }
        let is_final = idx + 1 == header.chunk_count;
        let nonce = chunk_nonce(&header.nonce_prefix, idx);
        let aad = chunk_aad(&header_bytes, idx, is_final);
        let decrypted = cipher.decrypt(
            XNonce::from_slice(&nonce),
            Payload { msg: &bundle[cursor..cursor + ct_len], aad: &aad },
        );
        match decrypted {
            Ok(mut chunk) => {
                plain.extend_from_slice(&chunk);
                chunk.zeroize();
            }
            Err(_) => {
                plain.zeroize();
                seal_key.zeroize();
                return Err(ServerTrousseauError::Damaged);
            }
        }
        cursor += ct_len;
    }
    seal_key.zeroize();

    if cursor != bundle.len() || plain.len() as u64 != header.total_plaintext_len {
        plain.zeroize();
        return Err(ServerTrousseauError::Damaged);
    }

    let parsed = parse_plaintext(&plain, &header);
    plain.zeroize();
    parsed
}

fn parse_plaintext(
    plain: &[u8],
    header: &ServerBundleHeader,
) -> core::result::Result<OpenedServerTrousseau, ServerTrousseauError> {
    let mut cur = 0usize;
    let read_u16 = |buf: &[u8], c: &mut usize| -> core::result::Result<u16, ServerTrousseauError> {
        if *c + 2 > buf.len() {
            return Err(ServerTrousseauError::Damaged);
        }
        let v = u16::from_le_bytes(buf[*c..*c + 2].try_into().unwrap());
        *c += 2;
        Ok(v)
    };
    let read_u32 = |buf: &[u8], c: &mut usize| -> core::result::Result<u32, ServerTrousseauError> {
        if *c + 4 > buf.len() {
            return Err(ServerTrousseauError::Damaged);
        }
        let v = u32::from_le_bytes(buf[*c..*c + 4].try_into().unwrap());
        *c += 4;
        Ok(v)
    };

    let manifest_len = read_u32(plain, &mut cur)? as usize;
    if cur + manifest_len > plain.len() {
        return Err(ServerTrousseauError::Damaged);
    }
    let manifest: ServerTrousseauManifest = serde_json::from_slice(&plain[cur..cur + manifest_len])
        .map_err(|_| ServerTrousseauError::Damaged)?;
    cur += manifest_len;

    if host_id_hash(&manifest.identity.host_name) != header.host_id_hash {
        return Err(ServerTrousseauError::IntegrityMismatch(
            "host_id_hash does not match manifest identity".into(),
        ));
    }

    let slot_count = read_u32(plain, &mut cur)? as usize;
    if slot_count > MAX_SERVER_SLOTS || slot_count != manifest.slots.len() {
        return Err(ServerTrousseauError::Damaged);
    }

    let mut slots = Vec::with_capacity(slot_count);
    for i in 0..slot_count {
        let tag = read_u16(plain, &mut cur)?;
        let kind = ServerSlotKind::from_tag(tag).ok_or(ServerTrousseauError::Damaged)?;
        let name_len = read_u16(plain, &mut cur)? as usize;
        if cur + name_len > plain.len() {
            return Err(ServerTrousseauError::Damaged);
        }
        let name = core::str::from_utf8(&plain[cur..cur + name_len])
            .map_err(|_| ServerTrousseauError::Damaged)?
            .to_string();
        cur += name_len;

        let path_len = read_u16(plain, &mut cur)? as usize;
        if cur + path_len > plain.len() {
            return Err(ServerTrousseauError::Damaged);
        }
        let target_path = core::str::from_utf8(&plain[cur..cur + path_len])
            .map_err(|_| ServerTrousseauError::Damaged)?
            .to_string();
        cur += path_len;

        if !is_safe_server_path(&target_path) {
            return Err(ServerTrousseauError::InvalidSlot(target_path));
        }

        let flags = read_u16(plain, &mut cur)?;
        let data_len = read_u32(plain, &mut cur)? as usize;
        if data_len > MAX_SLOT_BYTES || cur + data_len > plain.len() {
            return Err(ServerTrousseauError::Damaged);
        }
        let data = plain[cur..cur + data_len].to_vec();
        cur += data_len;

        let slot = ServerSlot { kind, name, target_path, flags, data };
        let summary = &manifest.slots[i];
        if summary.sha256_hex != slot.sha256_hex()
            || summary.kind != slot.kind
            || summary.name != slot.name
            || summary.target_path != slot.target_path
        {
            return Err(ServerTrousseauError::IntegrityMismatch(format!(
                "slot {} checksum or metadata mismatch",
                slot.name
            )));
        }
        slots.push(slot);
    }

    if cur != plain.len() {
        return Err(ServerTrousseauError::Damaged);
    }

    Ok(OpenedServerTrousseau { header: *header, manifest, slots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_key(b: u8) -> TrousseauKey {
        TrousseauKey::from_bytes([b; 32])
    }

    #[test]
    fn round_trip_all_typed_server_slots_and_phrase_recovery() {
        let key = sample_key(0x42);
        let identity = ServerIdentity::derive(
            &key,
            "zima",
            "zima.tailnet.internal",
            ServerRole::PrimaryMediaNas,
            1_800_000_000,
        );

        let slots = vec![
            ServerSlot::new(ServerSlotKind::ServerConfig, "server", b"[server]\nhost = \"zima\"\n".to_vec()),
            ServerSlot::new(ServerSlotKind::AcmeAccount, "letsencrypt", b"{\"email\":\"ops@example.com\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::TlsCert, "wildcard.pem", b"-----BEGIN CERTIFICATE-----\n".to_vec()),
            ServerSlot::new(ServerSlotKind::HeadscaleNodeKey, "zima-node", b"nodekey:abc123".to_vec()),
            ServerSlot::new(ServerSlotKind::HeadscalePreauthKey, "bootstrap", b"{\"key\":\"hskey-123\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::HeadscaleAcl, "acl", b"{\"acls\":[]}".to_vec()),
            ServerSlot::new(ServerSlotKind::WireGuardEgress, "ch-zurich", b"[Interface]\nPrivateKey=secret_ch\n".to_vec()),
            ServerSlot::new(ServerSlotKind::WireGuardEgress, "nl-amsterdam", b"[Interface]\nPrivateKey=secret_nl\n".to_vec()),
            ServerSlot::new(ServerSlotKind::S3Credentials, "minio", b"{\"access\":\"ak\",\"secret\":\"sk\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::DavAccount, "personal", b"{\"user\":\"andreas\",\"pass\":\"pw\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::ArrIndexerKey, "prowlarr", b"{\"api_key\":\"arr-999\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::IptvCredentials, "provider1", b"{\"m3u\":\"https://iptv.local/m3u\"}".to_vec()),
            ServerSlot::new(ServerSlotKind::RadicleIdentity, "zima-rad", b"rad-ed25519-key".to_vec()),
            ServerSlot::new(ServerSlotKind::WatchScrobbleIndex, "watch_scrobble", b"{\"watched\":142}".to_vec()),
            ServerSlot::new(ServerSlotKind::ImmichAlbumIndex, "immich_albums", b"{\"albums\":38}".to_vec()),
            ServerSlot::new(ServerSlotKind::EngineManifest, "ingress", b"[ingress]\nport = 443\n".to_vec()),
        ];

        let bundle = seal_server_bundle(
            &key,
            &identity,
            [7u8; 16],
            1_800_000_000,
            &slots,
            DEFAULT_CHUNK_SIZE,
        )
        .expect("seal succeeds");

        // No secret leaks in ciphertext.
        assert!(!bundle.windows(9).any(|w| w == b"secret_ch"));
        assert!(!bundle.windows(9).any(|w| w == b"secret_nl"));
        assert!(!bundle.windows(7).any(|w| w == b"arr-999"));

        let hdr = inspect_header(&bundle).expect("header decodes");
        assert_eq!(hdr.key_id, key.id());
        assert_eq!(hdr.host_id_hash, host_id_hash("zima"));
        assert_eq!(hdr.chunk_count, 1);

        // Recover via 24-word BIP-39 phrase as on a fresh SexOS Server boot.
        let recovered = TrousseauKey::from_words(&key.words()).expect("valid phrase");
        let opened = open_server_bundle(&recovered, &bundle).expect("open succeeds");
        assert_eq!(opened.manifest.identity, identity);
        assert_eq!(opened.slots.len(), slots.len());
        assert_eq!(
            opened
                .find_slot(ServerSlotKind::WireGuardEgress, "ch-zurich")
                .unwrap()
                .target_path,
            "/system/server/wg/ch-zurich.conf"
        );
        assert_eq!(
            opened
                .find_slot(ServerSlotKind::WireGuardEgress, "nl-amsterdam")
                .unwrap()
                .target_path,
            "/system/server/wg/nl-amsterdam.conf"
        );

        // Load secret slots into Shibari RAM-only Keeper.
        let mut keeper = Keeper::new(0x1337, 64);
        let owner = Owner(10);
        let knots = opened
            .load_secrets_into_shibari(owner, &mut keeper)
            .expect("shibari load");
        assert!(knots.contains_key("wireguard_egress:ch-zurich"));
        assert!(knots.contains_key("wireguard_egress:nl-amsterdam"));
        assert!(knots.contains_key("arr_indexer_key:prowlarr"));
        assert!(knots.contains_key("radicle_identity:zima-rad"));
        assert!(!knots.contains_key("server_config:server"));

        let wg_knot = knots["wireguard_egress:ch-zurich"];
        assert_eq!(
            keeper.with(owner, wg_knot, |b| b.windows(9).any(|w| w == b"secret_ch")),
            Ok(true)
        );
        // Another protection domain cannot read it.
        assert!(keeper.with(Owner(99), wg_knot, |_| ()).is_err());
    }

    #[test]
    fn multi_megabyte_chunked_bundle_lifts_64kib_cap() {
        let key = sample_key(0x11);
        let identity = ServerIdentity::derive(
            &key,
            "zima",
            "zima.tailnet.internal",
            ServerRole::PrimaryMediaNas,
            1_800_000_100,
        );
        // 1.25 MiB Immich album metadata index + 300 KiB Watch/Scrobble index -> > 1.5 MiB total.
        let big_immich: Vec<u8> = (0..(1280 * 1024)).map(|i| ((i * 31) % 251) as u8).collect();
        let big_watch: Vec<u8> = (0..(300 * 1024)).map(|i| ((i * 17) % 241) as u8).collect();
        let slots = vec![
            ServerSlot::new(ServerSlotKind::ImmichAlbumIndex, "immich_albums", big_immich.clone()),
            ServerSlot::new(ServerSlotKind::WatchScrobbleIndex, "watch_scrobble", big_watch.clone()),
        ];

        let bundle = seal_server_bundle(
            &key,
            &identity,
            [9u8; 16],
            1_800_000_100,
            &slots,
            DEFAULT_CHUNK_SIZE,
        )
        .expect("multi-MiB seal succeeds");

        let hdr = inspect_header(&bundle).unwrap();
        assert!(hdr.chunk_count >= 24, "expected >= 24 chunks, got {}", hdr.chunk_count);
        assert!(bundle.len() > 1_500_000);

        let opened = open_server_bundle(&key, &bundle).expect("multi-MiB open succeeds");
        assert_eq!(
            opened.find_slot(ServerSlotKind::ImmichAlbumIndex, "immich_albums").unwrap().data,
            big_immich
        );
        assert_eq!(
            opened.find_slot(ServerSlotKind::WatchScrobbleIndex, "watch_scrobble").unwrap().data,
            big_watch
        );
    }

    #[test]
    fn tamper_truncation_reordering_and_wrong_key_rejected() {
        let key = sample_key(0x55);
        let wrong = sample_key(0x66);
        let identity = ServerIdentity::derive(
            &key,
            "narwal",
            "narwal.tailnet.internal",
            ServerRole::EdgeGateway,
            1_800_000_200,
        );
        // Force 3 chunks using 4 KiB chunk size.
        let payload = vec![0xABu8; 10_000];
        let slots = vec![ServerSlot::new(ServerSlotKind::EngineManifest, "caddy", payload)];
        let bundle = seal_server_bundle(&key, &identity, [3u8; 16], 1_800_000_200, &slots, MIN_CHUNK_SIZE)
            .unwrap();
        assert_eq!(inspect_header(&bundle).unwrap().chunk_count, 3);

        // Wrong key.
        assert_eq!(open_server_bundle(&wrong, &bundle).unwrap_err(), ServerTrousseauError::WrongKey);

        // Tampered header (created_at byte).
        let mut bad_hdr = bundle.clone();
        bad_hdr[20] ^= 0x01;
        assert_eq!(open_server_bundle(&key, &bad_hdr).unwrap_err(), ServerTrousseauError::Damaged);

        // Tampered ciphertext byte.
        let mut bad_ct = bundle.clone();
        let last = bad_ct.len() - 1;
        bad_ct[last] ^= 0x01;
        assert_eq!(open_server_bundle(&key, &bad_ct).unwrap_err(), ServerTrousseauError::Damaged);

        // Truncated bundle.
        let truncated = &bundle[..bundle.len() - 20];
        assert_eq!(open_server_bundle(&key, truncated).unwrap_err(), ServerTrousseauError::Damaged);

        // Reordered first two chunks.
        let mut reordered = bundle.clone();
        let c0_len = u32::from_le_bytes(reordered[HEADER_LEN..HEADER_LEN + 4].try_into().unwrap()) as usize;
        let c0_end = HEADER_LEN + 4 + c0_len;
        let c1_len = u32::from_le_bytes(reordered[c0_end..c0_end + 4].try_into().unwrap()) as usize;
        let c1_end = c0_end + 4 + c1_len;
        let c0 = reordered[HEADER_LEN..c0_end].to_vec();
        let c1 = reordered[c0_end..c1_end].to_vec();
        reordered[HEADER_LEN..HEADER_LEN + c1.len()].copy_from_slice(&c1);
        reordered[HEADER_LEN + c1.len()..c1_end].copy_from_slice(&c0);
        assert_eq!(open_server_bundle(&key, &reordered).unwrap_err(), ServerTrousseauError::Damaged);
    }

    #[test]
    fn unsafe_paths_are_refused() {
        assert!(is_safe_server_path("/system/server.toml"));
        assert!(is_safe_server_path("/system/server/wg/ch-zurich.conf"));
        assert!(!is_safe_server_path("/etc/passwd"));
        assert!(!is_safe_server_path("/system/server/../password"));
        assert!(!is_safe_server_path("/system/server/wg//a.conf"));
        assert!(!is_safe_server_path("/system/server/wg/\0evil"));

        let key = sample_key(0x22);
        let identity = ServerIdentity::derive(&key, "zima", "zima.local", ServerRole::AllInOne, 1);
        let bad = ServerSlot::new(ServerSlotKind::EngineManifest, "x", b"hi".to_vec())
            .with_target_path("/system/server/../evil");
        assert!(matches!(
            seal_server_bundle(&key, &identity, [1u8; 16], 1, &[bad], DEFAULT_CHUNK_SIZE),
            Err(ServerTrousseauError::InvalidSlot(_))
        ));
    }

    #[test]
    fn all_32_slot_kinds_and_over_256_slots_round_trip() {
        for tag in 1u16..=32 {
            let kind = ServerSlotKind::from_tag(tag).expect("valid tag");
            assert_eq!(kind.tag(), tag);
            assert!(!kind.as_str().is_empty());
            let path = kind.default_target_path("sample_item-01.json");
            assert!(is_safe_server_path(&path), "unsafe path for tag {tag}: {path}");
            assert!(path.len() <= 240);
            let long_path = kind.default_target_path(&"x".repeat(230));
            assert!(is_safe_server_path(&long_path), "unsafe long path for tag {tag}: {long_path}");
            assert!(long_path.len() <= 240);
        }
        assert!(ServerSlotKind::from_tag(0).is_none());
        assert!(ServerSlotKind::from_tag(33).is_none());

        let key = sample_key(0x77);
        let identity = ServerIdentity::derive(
            &key,
            "narwal",
            "narwal.net.narwallagram.com",
            ServerRole::EdgeGateway,
            1_800_000_300,
        );
        let mut slots = Vec::new();
        for tag in 1u16..=32 {
            let kind = ServerSlotKind::from_tag(tag).unwrap();
            slots.push(ServerSlot::new(
                kind,
                format!("slot_{tag:02}"),
                format!("payload-{tag}-secret_marker").into_bytes(),
            ));
        }
        // Push past the legacy 256-slot cap (e.g. 320 slots total).
        for idx in 0..288 {
            slots.push(ServerSlot::new(
                ServerSlotKind::TlsCert,
                format!("cert_{idx:03}.crt"),
                format!("CERT-{idx:03}").into_bytes(),
            ));
        }
        assert_eq!(slots.len(), 320);

        let bundle = seal_server_bundle(
            &key,
            &identity,
            [0x55u8; 16],
            1_800_000_300,
            &slots,
            DEFAULT_CHUNK_SIZE,
        )
        .expect("seal 320 slots");
        let opened = open_server_bundle(&key, &bundle).expect("open 320 slots");
        assert_eq!(opened.slots.len(), 320);
        assert_eq!(
            opened.find_slot(ServerSlotKind::HomarrBoard, "slot_28").unwrap().target_path,
            "/system/server/homarr/slot_28.json"
        );
        assert_eq!(
            opened.find_slot(ServerSlotKind::HomarrMedia, "slot_29").unwrap().target_path,
            "/system/server/homarr/media/slot_29"
        );
        assert_eq!(
            opened.find_slot(ServerSlotKind::StaticSite, "slot_32").unwrap().target_path,
            "/system/server/sites/slot_32.json"
        );

        let mut keeper = Keeper::new(0xABCD, 1024);
        let knots = opened.load_secrets_into_shibari(Owner(2), &mut keeper).expect("shibari 320");
        assert!(knots.contains_key("headscale_instance:slot_21"));
        assert!(knots.contains_key("gluetun_vpn:slot_22"));
        assert!(knots.contains_key("rustdesk_relay:slot_23"));
        assert!(knots.contains_key("matrix_xmeta:slot_24"));
        assert!(knots.contains_key("agent_workload:slot_31"));
        assert!(!knots.contains_key("homarr_board:slot_28"));
        assert!(!knots.contains_key("homarr_media:slot_29"));
    }
}
