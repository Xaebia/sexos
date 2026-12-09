// SPDX-License-Identifier: GPL-3.0-only
//! Packs a [`MigrationInventory`] into a Leeloo Multipass Server Trousseau (`STROUS01`),
//! emits a `sex-ops check`-valid `/system/server.toml`, and restores & verifies bundles.

use crate::{CaddySite, HostProfile, MigrationInventory};
use leeloo_trousseau::{find as find_word, word as bip39_word, Key as TrousseauKey, WORDS};
use sex_multipass::b64;
use sex_multipass::server_trousseau::{
    is_safe_server_path, open_server_bundle, seal_server_bundle, OpenedServerTrousseau,
    ServerIdentity, ServerSlot, ServerSlotKind, DEFAULT_CHUNK_SIZE,
};
use shibari::{Keeper, Owner};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Output of packing a [`MigrationInventory`] into a Server Trousseau.
pub struct PackOutput {
    pub identity: ServerIdentity,
    pub server_toml: String,
    pub bundle_bytes: Vec<u8>,
    pub slot_count: usize,
    pub secret_slot_count: usize,
}

/// Summary produced after verifying and/or restoring a Server Trousseau bundle.
#[derive(Clone, Debug)]
pub struct RestoreReport {
    pub host_name: String,
    pub key_id_hex: String,
    pub fingerprint_hex: String,
    pub chunk_count: u32,
    pub total_slots: usize,
    pub secret_slots: usize,
    pub shibari_knots_verified: usize,
    pub written_files: Vec<PathBuf>,
}

/// Format a 256-bit Trousseau key as a space-separated 24-word BIP-39 phrase.
pub fn format_phrase(key: &TrousseauKey) -> String {
    key.words()
        .iter()
        .map(|&idx| bip39_word(idx))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parse a 24-word BIP-39 recovery phrase into a [`TrousseauKey`].
pub fn parse_phrase(phrase: &str) -> Result<TrousseauKey, String> {
    let parts: Vec<&str> = phrase.split_whitespace().collect();
    if parts.len() != WORDS {
        return Err(format!("expected {WORDS} BIP-39 words, got {}", parts.len()));
    }
    let mut indices = [0u16; WORDS];
    for (i, w) in parts.iter().enumerate() {
        indices[i] = find_word(w)
            .ok_or_else(|| format!("unknown BIP-39 word at position {}: {w:?}", i + 1))?;
    }
    TrousseauKey::from_words(&indices).ok_or_else(|| "BIP-39 phrase checksum mismatch".into())
}

/// Read cryptographic random bytes from `/dev/urandom` on Unix hosts.
pub fn os_random_bytes<const N: usize>() -> Result<[u8; N], String> {
    use std::io::Read;
    let mut f = fs::File::open("/dev/urandom").map_err(|e| format!("open /dev/urandom: {e}"))?;
    let mut buf = [0u8; N];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read /dev/urandom: {e}"))?;
    Ok(buf)
}

fn escape_toml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn format_string_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(&escape_toml(item));
        out.push('"');
    }
    out.push(']');
    out
}

fn route_target_engine(host: &str) -> &'static str {
    let h = host.to_ascii_lowercase();
    if h.starts_with("home.") || h.starts_with("dash.") || h.starts_with("sys.") || h.starts_with("track.") {
        "sex-ops"
    } else if h.starts_with("cloud.")
        || h.starts_with("www.cloud.")
        || h.starts_with("office.")
        || h.starts_with("im.")
        || h.starts_with("photos.")
        || h.starts_with("s3.")
    {
        "sex-vault"
    } else if h.starts_with("watch.")
        || h.starts_with("x.")
        || h.starts_with("www.x.")
        || h.starts_with("music.")
        || h.starts_with("books.")
        || h.starts_with("audiobooks.")
        || h.starts_with("listen.")
    {
        "sex-media-srv"
    } else if h.starts_with("dl.")
        || h.starts_with("qui.")
        || h.starts_with("region.")
        || h.starts_with("index.")
        || h.starts_with("movies.")
        || h.starts_with("shows.")
        || h.starts_with("tunes.")
        || h.starts_with("subs.")
        || h.starts_with("requests.")
        || h.starts_with("adults.")
    {
        "sex-acquire"
    } else if h.starts_with("narhorn.") {
        "sex-agent"
    } else if h.starts_with("matrix.")
        || h.starts_with("auth.")
        || h.starts_with("passport.")
        || h.starts_with("metaspace.")
        || h.starts_with("realtime.")
        || h.starts_with("passage.")
    {
        "sex-comms"
    } else if h.starts_with("docs.") || h.starts_with("tv.") {
        "drag-vmm"
    } else {
        "sex-edge"
    }
}

#[derive(Clone, Debug)]
struct RenderedRoute {
    host: String,
    upstream: String,
    tls: &'static str,
    auth: &'static str,
    css_inject: Option<String>,
}

fn normalize_route_host(raw: &str) -> String {
    let trimmed = raw.trim();
    let no_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    no_scheme.trim().to_string()
}

fn build_engine_routes(
    inv: &MigrationInventory,
) -> std::collections::BTreeMap<&'static str, Vec<RenderedRoute>> {
    let mut map: std::collections::BTreeMap<&'static str, Vec<RenderedRoute>> =
        std::collections::BTreeMap::new();
    let mut seen_hosts = BTreeSet::new();

    let mut push_route = |eng: &'static str, site: &CaddySite| {
        let host = normalize_route_host(&site.host);
        if host.is_empty() || !seen_hosts.insert(host.clone()) {
            return;
        }
        let upstream = site
            .upstreams
            .first()
            .cloned()
            .filter(|u| !u.trim().is_empty())
            .unwrap_or_else(|| format!("ring://{eng}/{}", site.kind));
        let tls = if site.host.starts_with("http://") || inv.host == HostProfile::Zima {
            "internal"
        } else {
            "acme"
        };
        let auth = if site.access_gate == "tailnet" {
            "shibari"
        } else {
            "none"
        };
        let css_inject = if host.starts_with("watch.") {
            Some("jellyfin-theme.css".into())
        } else if host.starts_with("music.") {
            Some("navidrome-theme.css".into())
        } else {
            None
        };
        map.entry(eng).or_default().push(RenderedRoute {
            host,
            upstream,
            tls,
            auth,
            css_inject,
        });
    };

    for site in &inv.caddy_sites {
        let eng = route_target_engine(&normalize_route_host(&site.host));
        push_route(eng, site);
    }

    // Ensure every primary host has at least one baseline route when scanning sparse mock fixtures
    if seen_hosts.is_empty() {
        let default_host = match inv.host {
            HostProfile::Zima => "dash.zima.lan",
            HostProfile::Narwal => "dash.narwallagram.com",
        };
        map.entry("sex-ops").or_default().push(RenderedRoute {
            host: default_host.into(),
            upstream: "ring://sex-ops/webui".into(),
            tls: if inv.host == HostProfile::Zima { "internal" } else { "acme" },
            auth: "shibari",
            css_inject: None,
        });
    }

    map
}

fn sanitize_toml_key(raw: &str, fallback_idx: usize) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    s = s.trim_matches('-').to_string();
    if s.is_empty() {
        format!("job-{fallback_idx}")
    } else {
        s
    }
}

/// Generate a ready-to-boot `/system/server.toml` strictly compliant with
/// `sex_ops::manifest::ServerManifest::parse()` and `sex-ops check`.
pub fn render_server_toml(inv: &MigrationInventory, identity: &ServerIdentity) -> String {
    let profile = match inv.host {
        HostProfile::Zima => "nas",
        HostProfile::Narwal => "vps",
    };
    let swap_mib = match inv.host {
        HostProfile::Zima => 0,
        HostProfile::Narwal => 953,
    };
    let mesh_tailnet = inv
        .headscales
        .first()
        .or(inv.headscale.as_ref())
        .and_then(|h| h.base_domain.as_deref())
        .filter(|s| !s.is_empty())
        .unwrap_or(&identity.tailnet_fqdn);

    let mut out = String::new();
    out.push_str("# /system/server.toml — generated by sex-migrate\n");
    out.push_str(&format!(
        "# identity: role={} multipass_key_id={} fingerprint={}\n\n",
        identity.role.as_str(),
        identity.key_id_hex(),
        identity.fingerprint_hex()
    ));

    out.push_str("[server]\n");
    out.push_str(&format!("hostname = \"{}\"\n", escape_toml(&identity.host_name)));
    out.push_str(&format!("profile = \"{profile}\"\n"));
    out.push_str("edition = \"server\"\n");
    out.push_str("ota_channel = \"server\"\n");
    out.push_str("listen_addr = \"0.0.0.0:8080\"\n");
    out.push_str("ram_total_mib = 15360\n");
    out.push_str(&format!("swap_total_mib = {swap_mib}\n"));
    out.push_str(&format!("mesh_tailnet = \"{}\"\n", escape_toml(mesh_tailnet)));

    out.push_str("\n[denim]\n");
    out.push_str("enabled = true\n");
    out.push_str(&format!(
        "sweep_interval_ms = {}\n",
        if inv.host == HostProfile::Zima { 4000 } else { 3000 }
    ));
    out.push_str("default_policy = \"Standard\"\n");
    out.push_str(&format!(
        "target_ratio_x10 = {}\n",
        if inv.host == HostProfile::Zima { 38 } else { 40 }
    ));
    out.push_str("max_slab_mib = 2048\n");

    let routes_map = build_engine_routes(inv);
    let write_routes = |buf: &mut String, eng_name: &str| {
        if let Some(routes) = routes_map.get(eng_name) {
            if !routes.is_empty() {
                buf.push_str(&format!("\n[engine.{eng_name}.routes]\n"));
                for r in routes {
                    let mut fields = vec![
                        format!("upstream = \"{}\"", escape_toml(&r.upstream)),
                        format!("tls = \"{}\"", r.tls),
                        format!("auth = \"{}\"", r.auth),
                    ];
                    if let Some(ref css) = r.css_inject {
                        fields.push(format!("css_inject = \"{}\"", escape_toml(css)));
                    }
                    buf.push_str(&format!(
                        "\"{}\" = {{ {} }}\n",
                        escape_toml(&r.host),
                        fields.join(", ")
                    ));
                }
            }
        }
    };

    // 1. sex-edge
    let hs_count = inv.headscales.len().max(usize::from(inv.headscale.is_some()));
    out.push_str("\n[engine.sex-edge]\n");
    out.push_str(&format!(
        "description = \"{}\"\n",
        escape_toml(&format!(
            "TLS1.3/ACME ingress ({} routes), AdGuard DNS ({}), Headscale ({} instance(s)), WG/RustDesk",
            inv.caddy_sites.len(),
            if inv.adguard.is_some() { "active" } else { "none" },
            hs_count
        ))
    ));
    out.push_str("enabled = true\n");
    out.push_str("binary = \"/programs/sex-edge\"\n");
    out.push_str("pku_key = 1\n");
    out.push_str("denim_policy = \"Pinned\"\n");
    out.push_str(&format!(
        "ram_cap_mib = {}\n",
        if inv.host == HostProfile::Narwal { 96 } else { 48 }
    ));
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sexnet\", \"shibari\"]\n");
    out.push_str("\n[engine.sex-edge.collar]\n");
    out.push_str(
        "capabilities = [\"+net:bind:53,80,443,853,3478,21115-21119,41641\", \"+net:wg-mesh\", \"+fs:/system/certs:rw\"]\n",
    );
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.sex-edge.healthcheck]\n");
    out.push_str("kind = \"http\"\n");
    out.push_str("target = \"http://127.0.0.1:8082/health\"\n");
    out.push_str("interval_secs = 10\n");
    out.push_str("timeout_ms = 1000\n");
    out.push_str("retries = 3\n");
    write_routes(&mut out, "sex-edge");

    // 2. sex-ops
    out.push_str("\n[engine.sex-ops]\n");
    out.push_str(&format!(
        "description = \"{}\"\n",
        escape_toml(&format!(
            "Frosted-glass Server Workspace ({} Homarr board(s), {} media blob(s), {} systemd units)",
            inv.homarr_boards.len(),
            inv.homarr_media.len(),
            inv.systemd_units.len()
        ))
    ));
    out.push_str("enabled = true\n");
    out.push_str("binary = \"/programs/sex-ops\"\n");
    out.push_str("pku_key = 5\n");
    out.push_str("denim_policy = \"Pinned\"\n");
    out.push_str("ram_cap_mib = 28\n");
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sexinit\", \"collar\", \"denim\", \"sex-edge\"]\n");
    out.push_str("\n[engine.sex-ops.collar]\n");
    out.push_str(
        "capabilities = [\"+sv:control\", \"+collar:audit\", \"+denim:stats\", \"+fs:/system/server.toml:rw\"]\n",
    );
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.sex-ops.healthcheck]\n");
    out.push_str("kind = \"http\"\n");
    out.push_str("target = \"http://127.0.0.1:8080/api/v1/status\"\n");
    out.push_str("interval_secs = 10\n");
    out.push_str("timeout_ms = 1000\n");
    out.push_str("retries = 3\n");
    write_routes(&mut out, "sex-ops");

    // 3. sex-vault
    let has_vault = inv.immich.is_some()
        || inv.nextcloud.is_some()
        || !inv.s3_credentials.is_empty()
        || !inv.dav_accounts.is_empty()
        || !inv.storage.fstab_entries.is_empty();
    out.push_str("\n[engine.sex-vault]\n");
    out.push_str("description = \"SEXFS2 NAS, Gaze Photos (Immich), Quil Cloud/DAV, S3 & SMART\"\n");
    out.push_str(&format!("enabled = {}\n", has_vault || inv.host == HostProfile::Zima));
    out.push_str("binary = \"/programs/sex-vault\"\n");
    out.push_str("pku_key = 4\n");
    out.push_str("denim_policy = \"Pinned\"\n");
    out.push_str("ram_cap_mib = 96\n");
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sexfiles\", \"sexstore\", \"sex-edge\"]\n");
    out.push_str("\n[engine.sex-vault.collar]\n");
    out.push_str("capabilities = [\"+fs:/srv:rw\", \"+disk:smart\", \"+net:smb,x9,s3,dav\"]\n");
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.sex-vault.healthcheck]\n");
    out.push_str("kind = \"ring\"\n");
    out.push_str("target = \"ring://sex-vault/health\"\n");
    out.push_str("interval_secs = 15\n");
    out.push_str("timeout_ms = 2000\n");
    out.push_str("retries = 3\n");
    out.push_str("\n[engine.sex-vault.timers]\n");
    out.push_str(
        "\"smart-poll\" = { schedule = \"every:300s\", command = \"sexdrive smart --all\", enabled = true }\n",
    );
    write_routes(&mut out, "sex-vault");

    // 4. sex-media-srv
    let has_media = inv.jellyfin.is_some() || inv.navidrome.is_some() || !inv.media_extras.is_empty();
    out.push_str("\n[engine.sex-media-srv]\n");
    out.push_str("description = \"Jellyfin, Navidrome/Subsonic, Koito, Kavita, Audiobookshelf & Tracearr\"\n");
    out.push_str(&format!("enabled = {has_media}\n"));
    out.push_str("binary = \"/programs/sex-media-srv\"\n");
    out.push_str("pku_key = 2\n");
    out.push_str("denim_policy = \"Standard\"\n");
    out.push_str(&format!(
        "ram_cap_mib = {}\n",
        if inv.host == HostProfile::Zima { 192 } else { 160 }
    ));
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sex-vault\", \"sex-edge\", \"sexstore\"]\n");
    out.push_str("\n[engine.sex-media-srv.collar]\n");
    out.push_str("capabilities = [\"+fs:/srv/media:ro\", \"+gpu:vaapi,qsv\", \"+store:media\"]\n");
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.sex-media-srv.healthcheck]\n");
    out.push_str("kind = \"http\"\n");
    out.push_str("target = \"http://127.0.0.1:8096/System/Info/Public\"\n");
    out.push_str("interval_secs = 20\n");
    out.push_str("timeout_ms = 2000\n");
    out.push_str("retries = 3\n");
    write_routes(&mut out, "sex-media-srv");

    // 5. sex-acquire
    let has_acquire = !inv.arr_services.is_empty()
        || inv.qbittorrent.is_some()
        || inv.gluetun.is_some()
        || inv.qui.is_some()
        || !inv.wireguard_profiles.is_empty();
    let vpn_region = inv
        .gluetun
        .as_ref()
        .and_then(|g| g.server_regions.clone())
        .or_else(|| inv.wireguard_profiles.first().map(|w| w.name.clone()))
        .or_else(|| if has_acquire { Some("ch-zurich".into()) } else { None });
    out.push_str("\n[engine.sex-acquire]\n");
    out.push_str("description = \"qBittorrent/Qui, Prowlarr/Jackett, *Arrs, Bazarr & Seerr over VPN\"\n");
    out.push_str(&format!("enabled = {has_acquire}\n"));
    out.push_str("binary = \"/programs/sex-acquire\"\n");
    out.push_str("pku_key = 3\n");
    out.push_str("denim_policy = \"AggressiveIdle\"\n");
    out.push_str("ram_cap_mib = 96\n");
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sexnet\", \"sex-vault\", \"sex-edge\"]\n");
    out.push_str("\n[engine.sex-acquire.collar]\n");
    out.push_str(
        "capabilities = [\"+net:vpn-egress\", \"+fs:/srv/media:rw\", \"+store:acquire\"]\n",
    );
    if let Some(ref region) = vpn_region {
        out.push_str(&format!("vpn_egress = \"{}\"\n", escape_toml(region)));
        out.push_str("vpn_killswitch = \"strict\"\n");
        out.push_str("dns_leak_guard = true\n");
    } else {
        out.push_str("vpn_killswitch = \"off\"\n");
        out.push_str("dns_leak_guard = false\n");
    }
    out.push_str("\n[engine.sex-acquire.healthcheck]\n");
    out.push_str("kind = \"ring\"\n");
    out.push_str("target = \"ring://sex-acquire/health\"\n");
    out.push_str("interval_secs = 20\n");
    out.push_str("timeout_ms = 2000\n");
    out.push_str("retries = 4\n");
    out.push_str("\n[engine.sex-acquire.timers]\n");
    out.push_str(
        "\"arr-wanted-sync\" = { schedule = \"every:900s\", command = \"swingers arr-poll\", enabled = true }\n",
    );
    write_routes(&mut out, "sex-acquire");

    // 6. sex-agent
    let has_agent =
        !inv.agents.is_empty() || !inv.radicle_identities.is_empty() || !inv.cron_jobs.is_empty();
    out.push_str("\n[engine.sex-agent]\n");
    out.push_str("description = \"Narhorn bridge, Radicle git, Dograh voice & automation pollers\"\n");
    out.push_str(&format!("enabled = {has_agent}\n"));
    out.push_str("binary = \"/programs/sex-agent\"\n");
    out.push_str("pku_key = 6\n");
    out.push_str("denim_policy = \"AggressiveIdle\"\n");
    out.push_str("ram_cap_mib = 48\n");
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sex-edge\", \"sexstore\"]\n");
    out.push_str("\n[engine.sex-agent.collar]\n");
    out.push_str("capabilities = [\"+net:outbound\", \"+store:agent\"]\n");
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.sex-agent.healthcheck]\n");
    out.push_str("kind = \"ring\"\n");
    out.push_str("target = \"ring://sex-agent/health\"\n");
    out.push_str("interval_secs = 30\n");
    out.push_str("timeout_ms = 1500\n");
    out.push_str("retries = 3\n");
    let valid_crons: Vec<_> = inv
        .cron_jobs
        .iter()
        .filter(|c| c.schedule.split_whitespace().count() == 5)
        .collect();
    if !valid_crons.is_empty() {
        out.push_str("\n[engine.sex-agent.timers]\n");
        let mut seen_timers = BTreeSet::new();
        for (idx, cj) in valid_crons.iter().enumerate() {
            let base = Path::new(cj.command.split_whitespace().next().unwrap_or("job"))
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("cron-{idx}"));
            let mut key = sanitize_toml_key(&base, idx);
            while !seen_timers.insert(key.clone()) {
                key = format!("{key}-{idx}");
            }
            out.push_str(&format!(
                "\"{}\" = {{ schedule = \"cron:{}\", command = \"{}\", enabled = true }}\n",
                escape_toml(&key),
                escape_toml(&cj.schedule),
                escape_toml(&cj.command)
            ));
        }
    }
    write_routes(&mut out, "sex-agent");

    // 7. sex-comms
    let has_comms = inv.xmeta.is_some();
    out.push_str("\n[engine.sex-comms]\n");
    out.push_str("description = \"Native Rust Matrix homeserver, MAS & XMetaspace realtime\"\n");
    out.push_str(&format!("enabled = {has_comms}\n"));
    out.push_str("binary = \"/programs/sex-comms\"\n");
    out.push_str("pku_key = 7\n");
    out.push_str("denim_policy = \"Standard\"\n");
    out.push_str("ram_cap_mib = 64\n");
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sex-edge\", \"sexstore\"]\n");
    out.push_str("\n[engine.sex-comms.collar]\n");
    out.push_str("capabilities = [\"+net:federation\", \"+store:comms\"]\n");
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    write_routes(&mut out, "sex-comms");

    // 8. drag-vmm
    let has_vmm = inv.collabora.is_some()
        || !inv.iptv_credentials.is_empty()
        || inv.media_extras.iter().any(|m| m.name.contains("dispatcharr"));
    out.push_str("\n[engine.drag-vmm]\n");
    out.push_str("description = \"Denim DeepFreeze microVM escape hatch (Collabora, Dispatcharr IPTV, Dresby)\"\n");
    out.push_str(&format!("enabled = {has_vmm}\n"));
    out.push_str("binary = \"/programs/drag\"\n");
    out.push_str("pku_key = 8\n");
    out.push_str("denim_policy = \"DeepFreeze\"\n");
    out.push_str(&format!(
        "ram_cap_mib = {}\n",
        if inv.host == HostProfile::Narwal { 1024 } else { 256 }
    ));
    out.push_str("restart = \"always\"\n");
    out.push_str("backoff_ms = 500\n");
    out.push_str("max_restarts = 8\n");
    out.push_str("depends_on = [\"sex-vault\", \"sex-edge\"]\n");
    out.push_str("\n[engine.drag-vmm.collar]\n");
    out.push_str("capabilities = [\"+vmm:vmx\", \"+fs:/srv/vmm:rw\", \"+net:virtio\"]\n");
    out.push_str("vpn_killswitch = \"off\"\n");
    out.push_str("dns_leak_guard = false\n");
    out.push_str("\n[engine.drag-vmm.healthcheck]\n");
    out.push_str("kind = \"tcp\"\n");
    out.push_str(&format!(
        "target = \"{}\"\n",
        if inv.host == HostProfile::Zima { "127.0.0.1:9191" } else { "127.0.0.1:9980" }
    ));
    out.push_str("interval_secs = 30\n");
    out.push_str("timeout_ms = 3000\n");
    out.push_str("retries = 3\n");
    write_routes(&mut out, "drag-vmm");

    // Unused helper warning suppression if format_string_array isn't called directly
    let _ = format_string_array(&[]);

    out
}

fn contains_secret_markers(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("password")
        || lower.contains("secret")
        || lower.contains("token")
        || lower.contains("passphrase")
        || lower.contains("private key")
        || lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("caddypath")
        || lower.contains("/etc/sexos-runner/pat")
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn push_unique_slot(
    slots: &mut Vec<ServerSlot>,
    seen_paths: &mut BTreeSet<String>,
    mut slot: ServerSlot,
) {
    let truncated = truncate_utf8_bytes(&slot.name, 120).to_string();
    slot.name = if truncated.is_empty() {
        "item".into()
    } else {
        truncated
    };
    if !is_safe_server_path(&slot.target_path) {
        slot.target_path = slot.kind.default_target_path(&slot.name);
    }
    let is_homarr_css =
        slot.kind == ServerSlotKind::HomarrBoard && slot.target_path.ends_with(".css");
    let orig_css_seg = if is_homarr_css {
        slot.target_path
            .strip_prefix("/system/server/homarr/")
            .and_then(|s| s.strip_suffix(".css"))
            .map(str::to_string)
    } else {
        None
    };
    let orig_name = slot.name.clone();
    let mut suffix = 1usize;
    while !seen_paths.insert(slot.target_path.clone()) {
        let suffix_str = suffix.to_string();
        let max_prefix = 120usize.saturating_sub(suffix_str.len() + 1);
        let prefix = truncate_utf8_bytes(&orig_name, max_prefix);
        let candidate = if prefix.is_empty() {
            format!("item_{suffix_str}")
        } else {
            format!("{prefix}_{suffix_str}")
        };
        slot.name = candidate;
        if let Some(ref css_seg) = orig_css_seg {
            let max_css_prefix = 179usize.saturating_sub(suffix_str.len());
            let css_prefix = truncate_utf8_bytes(css_seg, max_css_prefix);
            let css_candidate = if css_prefix.is_empty() {
                format!("board_{suffix_str}")
            } else {
                format!("{css_prefix}_{suffix_str}")
            };
            slot.target_path = format!("/system/server/homarr/{css_candidate}.css");
        } else {
            slot.target_path = slot.kind.default_target_path(&slot.name);
        }
        suffix += 1;
    }
    slots.push(slot);
}

/// Convert a [`MigrationInventory`] into typed [`ServerSlot`]s (tags `1..=32`) and seal them
/// into a chunked Leeloo Multipass Server Trousseau bundle (`STROUS01`).
pub fn pack_inventory(
    inv: &MigrationInventory,
    key: &TrousseauKey,
    nonce_prefix: [u8; 16],
    created_at: u64,
) -> Result<PackOutput, String> {
    let primary_hs = inv.headscales.first().or(inv.headscale.as_ref());
    let fqdn = primary_hs
        .and_then(|h| h.base_domain.as_ref())
        .map(|d| format!("{}.{d}", inv.host.as_str()))
        .unwrap_or_else(|| inv.host.default_tailnet_fqdn().to_string());

    let identity = ServerIdentity::derive(
        key,
        inv.host.as_str(),
        &fqdn,
        inv.host.default_role(),
        created_at,
    );
    let server_toml = render_server_toml(inv, &identity);

    let mut slots: Vec<ServerSlot> = Vec::new();
    let mut seen_paths = BTreeSet::new();

    push_unique_slot(
        &mut slots,
        &mut seen_paths,
        ServerSlot::new(
            ServerSlotKind::ServerConfig,
            "server",
            server_toml.as_bytes().to_vec(),
        ),
    );

    // 2. ACME accounts & 3. TLS certs
    for acme in &inv.acme_accounts {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::AcmeAccount,
                &acme.name,
                acme.content.as_bytes().to_vec(),
            ),
        );
    }
    for cert in &inv.tls_certs {
        let is_priv = cert.name.contains("key") || contains_secret_markers(&cert.content);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::TlsCert,
                &cert.name,
                cert.content.as_bytes().to_vec(),
            )
            .with_secret_flags(true, is_priv),
        );
    }

    // 4-6. Primary Headscale legacy slots + 21. Multi-instance HeadscaleInstance slots
    if let Some(hs) = primary_hs {
        if let Some(nk) = &hs.node_key_pem {
            push_unique_slot(
                &mut slots,
                &mut seen_paths,
                ServerSlot::new(
                    ServerSlotKind::HeadscaleNodeKey,
                    inv.host.as_str(),
                    nk.as_bytes().to_vec(),
                ),
            );
        }
        if !hs.preauth_keys.is_empty() {
            let json = serde_json::to_vec_pretty(&hs.preauth_keys).map_err(|e| e.to_string())?;
            push_unique_slot(
                &mut slots,
                &mut seen_paths,
                ServerSlot::new(ServerSlotKind::HeadscalePreauthKey, "bootstrap", json),
            );
        }
        if let Some(acl) = &hs.acl_json {
            push_unique_slot(
                &mut slots,
                &mut seen_paths,
                ServerSlot::new(
                    ServerSlotKind::HeadscaleAcl,
                    "acl",
                    acl.as_bytes().to_vec(),
                ),
            );
        }
    }
    let all_hs: Vec<_> = if !inv.headscales.is_empty() {
        inv.headscales.iter().collect()
    } else {
        inv.headscale.iter().collect()
    };
    for hs in all_hs {
        let name = if hs.instance_name.is_empty() {
            "headscale"
        } else {
            &hs.instance_name
        };
        let json = serde_json::to_vec_pretty(hs).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::HeadscaleInstance, name, json),
        );
    }

    // 7. WireGuard VPN egress configs
    for wg in &inv.wireguard_profiles {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::WireGuardEgress,
                &wg.name,
                wg.raw_conf.as_bytes().to_vec(),
            ),
        );
    }

    // 8. S3 credentials
    for s3 in &inv.s3_credentials {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::S3Credentials,
                &s3.name,
                s3.content.as_bytes().to_vec(),
            ),
        );
    }

    // 9. DAV accounts
    for dav in &inv.dav_accounts {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::DavAccount,
                &dav.name,
                dav.content.as_bytes().to_vec(),
            ),
        );
    }

    // 10. *Arr / Bazarr / Jackett / Seerr / Whisparr API keys
    for arr in &inv.arr_services {
        let json = serde_json::to_vec_pretty(arr).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::ArrIndexerKey, &arr.app, json),
        );
    }

    // 11. IPTV credentials
    for iptv in &inv.iptv_credentials {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::IptvCredentials,
                &iptv.name,
                iptv.content.as_bytes().to_vec(),
            ),
        );
    }

    // 12. Radicle node identities
    for rad in &inv.radicle_identities {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::RadicleIdentity,
                &rad.name,
                rad.content.as_bytes().to_vec(),
            ),
        );
    }

    // 13. Watch/Scrobble & Jellyfin config + 14. Immich album index & config
    if let Some(jf) = &inv.jellyfin {
        if let Some(watch) = &jf.watch_history_json {
            push_unique_slot(
                &mut slots,
                &mut seen_paths,
                ServerSlot::new(
                    ServerSlotKind::WatchScrobbleIndex,
                    "jellyfin_watch_scrobble",
                    watch.as_bytes().to_vec(),
                ),
            );
        }
        let jf_json = serde_json::to_vec_pretty(jf).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::WatchScrobbleIndex,
                "jellyfin_config",
                jf_json,
            ),
        );
    }
    if let Some(im) = &inv.immich {
        if let Some(albums) = &im.albums_json {
            push_unique_slot(
                &mut slots,
                &mut seen_paths,
                ServerSlot::new(
                    ServerSlotKind::ImmichAlbumIndex,
                    "immich_albums",
                    albums.as_bytes().to_vec(),
                ),
            );
        }
        let im_json = serde_json::to_vec_pretty(im).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::ImmichAlbumIndex, "immich_config", im_json),
        );
    }

    // 15. Engine manifests (Caddy ingress, AdGuard DNS, qBittorrent, Nextcloud/Quil Cloud)
    if !inv.caddy_sites.is_empty() {
        let json = serde_json::to_vec_pretty(&inv.caddy_sites).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::EngineManifest, "ingress", json),
        );
    }
    if let Some(ag) = &inv.adguard {
        let has_secret = contains_secret_markers(&ag.raw_yaml);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::EngineManifest,
                "dns_adguard",
                ag.raw_yaml.as_bytes().to_vec(),
            )
            .with_secret_flags(has_secret, has_secret),
        );
    }
    if let Some(qb) = &inv.qbittorrent {
        let has_secret = contains_secret_markers(&qb.raw_conf);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::EngineManifest,
                "torrent_qbittorrent",
                qb.raw_conf.as_bytes().to_vec(),
            )
            .with_secret_flags(has_secret, has_secret),
        );
    }
    if let Some(nc) = &inv.nextcloud {
        let json = serde_json::to_vec_pretty(nc).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::EngineManifest,
                "quil_cloud_nextcloud",
                json,
            ),
        );
    }

    // 16. Container units (compose, quadlets, container-*.service, podman ps)
    for c in &inv.containers {
        let json = serde_json::to_vec_pretty(c).map_err(|e| e.to_string())?;
        let has_secret = !c.env.is_empty() && contains_secret_markers(&String::from_utf8_lossy(&json));
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::ContainerUnit, &c.name, json)
                .with_secret_flags(true, has_secret || true),
        );
    }

    // 17. Systemd units (.service, .timer, .mount, .automount)
    for u in &inv.systemd_units {
        let json = serde_json::to_vec_pretty(u).map_err(|e| e.to_string())?;
        let has_secret = contains_secret_markers(&u.raw_unit);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::SystemdUnit, &u.name, json)
                .with_secret_flags(has_secret, has_secret),
        );
    }

    // 18. Cron jobs
    if !inv.cron_jobs.is_empty() {
        let json = serde_json::to_vec_pretty(&inv.cron_jobs).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::CronJob, "cron_jobs", json),
        );
    }

    // 19. Storage topology
    if !inv.storage.fstab_entries.is_empty()
        || !inv.storage.nfs_exports.is_empty()
        || inv.storage.smb_conf.is_some()
        || !inv.storage.btrfs_mounts.is_empty()
    {
        let json = serde_json::to_vec_pretty(&inv.storage).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::StorageTopology, "storage_topology", json),
        );
    }

    // 20. Firewall policy
    if let Some(fw) = &inv.firewall {
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::FirewallPolicy,
                &fw.name,
                fw.content.as_bytes().to_vec(),
            ),
        );
    }

    // 22. Gluetun VPN + PIA port forward + vpn-widget + pf-sync
    if let Some(glu) = &inv.gluetun {
        let json = serde_json::to_vec_pretty(glu).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::GluetunVpn, "gluetun_vpn", json),
        );
    }

    // 23. RustDesk relay
    if let Some(rd) = &inv.rustdesk {
        let json = serde_json::to_vec_pretty(rd).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::RustDeskRelay, "rustdesk_relay", json),
        );
    }

    // 24. XMetaspace + Matrix Synapse + MAS + Coturn
    if let Some(xm) = &inv.xmeta {
        let json = serde_json::to_vec_pretty(xm).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::MatrixXMeta, "xmeta_matrix", json),
        );
    }

    // 25. Cloud Office (Collabora + Nextcloud)
    if let Some(co) = &inv.collabora {
        let json = serde_json::to_vec_pretty(co).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::CloudOffice, "collabora", json),
        );
    }

    // 26. Media / Reader stack (Navidrome + Kavita + ABS + Koito + Dispatcharr + Tracearr + proxies)
    if let Some(nd) = &inv.navidrome {
        let json = serde_json::to_vec_pretty(nd).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::MediaReaderStack, "navidrome", json),
        );
    }
    for extra in &inv.media_extras {
        let json = serde_json::to_vec_pretty(extra).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::MediaReaderStack, &extra.name, json),
        );
    }

    // 27. Torrent control (`qui` + qBittorrent metadata)
    if let Some(qui) = &inv.qui {
        let json = serde_json::to_vec_pretty(qui).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::TorrentControl, "qui", json),
        );
    }

    // 28. Homarr boards & custom frosted-glass CSS
    for board in &inv.homarr_boards {
        let bname = if board.name.is_empty() {
            board.id.as_str()
        } else {
            board.name.as_str()
        };
        let json = serde_json::to_vec_pretty(board).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::HomarrBoard, bname, json),
        );
        if let Some(ref css) = board.custom_css {
            if !css.trim().is_empty() {
                let css_name = format!("{bname}.css");
                let safe_css_seg: String = bname
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
                    .collect();
                let bounded_css_seg = truncate_utf8_bytes(&safe_css_seg, 180);
                let bounded_css_seg =
                    if bounded_css_seg.is_empty() || bounded_css_seg == "." || bounded_css_seg == ".." {
                        "board"
                    } else {
                        bounded_css_seg
                    };
                push_unique_slot(
                    &mut slots,
                    &mut seen_paths,
                    ServerSlot::new(
                        ServerSlotKind::HomarrBoard,
                        &css_name,
                        css.as_bytes().to_vec(),
                    )
                    .with_target_path(format!("/system/server/homarr/{bounded_css_seg}.css")),
                );
            }
        }
    }

    // 29. Homarr wallpaper / logo media blobs (decoded back to raw image bytes)
    for media in &inv.homarr_media {
        let bytes = b64::decode(&media.data_base64)
            .ok_or_else(|| format!("invalid base64 in homarr_media {:?}", media.name))?;
        let slot_name = format!("{}_{}", media.id, media.name);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::HomarrMedia, &slot_name, bytes),
        );
    }

    // 30. Ops telemetry tools (Dashdot, Glances, Headplane, Cockpit)
    for ops in &inv.ops_tools {
        let has_secret = contains_secret_markers(&ops.content);
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(
                ServerSlotKind::OpsTelemetry,
                &ops.name,
                ops.content.as_bytes().to_vec(),
            )
            .with_secret_flags(has_secret, has_secret),
        );
    }

    // 31. Agent workloads (Narhorn, Dresby, Dograh, pollers, sexos-runner@)
    for agent in &inv.agents {
        let json = serde_json::to_vec_pretty(agent).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::AgentWorkload, &agent.name, json),
        );
    }

    // 32. Static sites
    for site in &inv.static_sites {
        let json = serde_json::to_vec_pretty(site).map_err(|e| e.to_string())?;
        push_unique_slot(
            &mut slots,
            &mut seen_paths,
            ServerSlot::new(ServerSlotKind::StaticSite, &site.host, json),
        );
    }

    let secret_slot_count = slots.iter().filter(|s| s.is_secret()).count();
    let slot_count = slots.len();

    let bundle_bytes = seal_server_bundle(
        key,
        &identity,
        nonce_prefix,
        created_at,
        &slots,
        DEFAULT_CHUNK_SIZE,
    )
    .map_err(|e| format!("failed to seal Server Trousseau: {e:?}"))?;

    Ok(PackOutput {
        identity,
        server_toml,
        bundle_bytes,
        slot_count,
        secret_slot_count,
    })
}

/// Open, cryptographically verify, and (unless `verify_only`) restore a Server Trousseau
/// bundle into `target_dir`.
pub fn restore_bundle(
    bundle_bytes: &[u8],
    key: &TrousseauKey,
    target_dir: &Path,
    verify_only: bool,
) -> Result<(OpenedServerTrousseau, RestoreReport), String> {
    let opened = open_server_bundle(key, bundle_bytes)
        .map_err(|e| format!("failed to open/verify Server Trousseau: {e:?}"))?;

    // Verify all Shibari-bound secrets can be tied into a RAM-only Keeper cleanly.
    let mut keeper = Keeper::new(0x5E05_CAFE, 1024);
    let knots = opened
        .load_secrets_into_shibari(Owner(1), &mut keeper)
        .map_err(|e| format!("Shibari secret verification failed: {e:?}"))?;

    let mut written_files = Vec::new();
    if !verify_only {
        for slot in &opened.slots {
            if !is_safe_server_path(&slot.target_path) {
                return Err(format!("refusing unsafe restore path {:?}", slot.target_path));
            }
            let rel = slot.target_path.trim_start_matches('/');
            let dest = target_dir.join(rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
            fs::write(&dest, &slot.data)
                .map_err(|e| format!("write {}: {e}", dest.display()))?;
            written_files.push(dest);
        }
    }

    let report = RestoreReport {
        host_name: opened.manifest.identity.host_name.clone(),
        key_id_hex: opened.manifest.identity.key_id_hex(),
        fingerprint_hex: opened.manifest.identity.fingerprint_hex(),
        chunk_count: opened.header.chunk_count,
        total_slots: opened.slots.len(),
        secret_slots: opened.slots.iter().filter(|s| s.is_secret()).count(),
        shibari_knots_verified: knots.len(),
        written_files,
    };

    Ok((opened, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HomarrBoardExport;

    #[test]
    fn push_unique_slot_handles_colliding_long_utf8_names_without_panic_or_loop() {
        let mut slots = Vec::new();
        let mut seen = BTreeSet::new();
        // 35 x 4-byte emoji = 140 bytes, crosses byte 120 cleanly on UTF-8 boundary
        let long_utf8 = "🦀".repeat(35);
        assert!(long_utf8.len() > 130);
        // Also test ASCII + multi-byte right on byte 119..121
        let mixed_utf8 = format!("{}ééééé", "a".repeat(119));
        assert!(mixed_utf8.len() > 125);

        for i in 0..5 {
            push_unique_slot(
                &mut slots,
                &mut seen,
                ServerSlot::new(ServerSlotKind::ContainerUnit, &long_utf8, vec![i as u8]),
            );
            push_unique_slot(
                &mut slots,
                &mut seen,
                ServerSlot::new(ServerSlotKind::ContainerUnit, &mixed_utf8, vec![(i + 10) as u8]),
            );
        }
        assert_eq!(slots.len(), 10);
        assert_eq!(seen.len(), 10);
        for s in &slots {
            assert!(s.name.len() <= 120);
            assert!(is_safe_server_path(&s.target_path));
        }
    }

    #[test]
    fn homarr_long_board_name_preserves_css_extension_under_240_bytes() {
        let mut inv = MigrationInventory::empty(HostProfile::Zima, "/mock");
        let long_board = format!("Xaebia_{}", "glass".repeat(45)); // > 230 chars
        assert!(long_board.len() > 220);
        inv.homarr_boards.push(HomarrBoardExport {
            id: "b1".into(),
            name: long_board,
            custom_css: Some(".glass { backdrop-filter: blur(18px); }".into()),
            ..Default::default()
        });

        let key = TrousseauKey::from_bytes([0x55; 32]);
        let packed = pack_inventory(&inv, &key, [0x22; 16], 1_800_000_000).expect("pack");
        let opened = open_server_bundle(&key, &packed.bundle_bytes).expect("open");
        let css_slot = opened
            .slots
            .iter()
            .find(|s| s.kind == ServerSlotKind::HomarrBoard && s.target_path.ends_with(".css"))
            .expect("must have .css HomarrBoard slot");
        assert!(css_slot.target_path.len() <= 240);
        assert!(is_safe_server_path(&css_slot.target_path));
    }

    #[test]
    fn colliding_long_homarr_boards_both_preserve_css_extension_under_240_bytes() {
        let mut inv = MigrationInventory::empty(HostProfile::Zima, "/mock");
        let shared_prefix = format!("Xaebia_{}", "glass".repeat(44)); // > 220 chars
        assert!(shared_prefix.len() > 220);
        let board_a = format!("{shared_prefix}_alpha");
        let board_b = format!("{shared_prefix}_beta");

        inv.homarr_boards.push(HomarrBoardExport {
            id: "b1".into(),
            name: board_a,
            custom_css: Some(".a { opacity: 0.1; }".into()),
            ..Default::default()
        });
        inv.homarr_boards.push(HomarrBoardExport {
            id: "b2".into(),
            name: board_b,
            custom_css: Some(".b { opacity: 0.2; }".into()),
            ..Default::default()
        });

        let key = TrousseauKey::from_bytes([0x55; 32]);
        let packed = pack_inventory(&inv, &key, [0x22; 16], 1_800_000_000).expect("pack");
        let opened = open_server_bundle(&key, &packed.bundle_bytes).expect("open");
        let css_slots: Vec<_> = opened
            .slots
            .iter()
            .filter(|s| s.kind == ServerSlotKind::HomarrBoard && s.target_path.ends_with(".css"))
            .collect();
        assert_eq!(css_slots.len(), 2, "both colliding boards must keep .css target_path");
        assert_ne!(css_slots[0].target_path, css_slots[1].target_path);
        for s in css_slots {
            assert!(s.target_path.len() <= 240);
            assert!(is_safe_server_path(&s.target_path));
        }
    }
}
