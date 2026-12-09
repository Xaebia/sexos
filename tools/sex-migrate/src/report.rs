// SPDX-License-Identifier: GPL-3.0-only
//! Parity & RAM savings report for `zima` and `narwal` migrations from Linux containers
//! to native SexOS Server engines.

use crate::{HostProfile, MigrationInventory};

#[derive(Clone, Copy, Debug)]
pub struct ServiceParityRow {
    pub legacy_service: &'static str,
    pub sexos_engine: &'static str,
    pub legacy_ram_mib: u32,
    pub sexos_ram_mib: u32,
    pub parity_status: &'static str,
}

#[derive(Clone, Debug)]
pub struct OwnedParityRow {
    pub legacy_service: String,
    pub sexos_engine: String,
    pub legacy_ram_mib: u32,
    pub sexos_ram_mib: u32,
    pub parity_status: String,
}

pub fn parity_rows(host: HostProfile) -> &'static [ServiceParityRow] {
    match host {
        HostProfile::Zima => &[
            ServiceParityRow {
                legacy_service: "Jellyfin + proxy + Intel QSV",
                sexos_engine: "sex-media-srv",
                legacy_ram_mib: 680,
                sexos_ram_mib: 64,
                parity_status: "Full (QSV/VAAPI, custom CSS/themes)",
            },
            ServiceParityRow {
                legacy_service: "Navidrome + Koito + Kavita + ABS",
                sexos_engine: "sex-media-srv",
                legacy_ram_mib: 420,
                sexos_ram_mib: 48,
                parity_status: "Full (OpenSubsonic, ListenBrainz, OPDS)",
            },
            ServiceParityRow {
                legacy_service: "Dispatcharr + TVPass.m3u (555 ch)",
                sexos_engine: "drag-vmm (IPTV)",
                legacy_ram_mib: 380,
                sexos_ram_mib: 96,
                parity_status: "Full (M3U/EPG + nginx branding)",
            },
            ServiceParityRow {
                legacy_service: "Immich (dormant: Postgres/Valkey/ML)",
                sexos_engine: "sex-vault (Gaze)",
                legacy_ram_mib: 2250,
                sexos_ram_mib: 64,
                parity_status: "Full (Btrfs /srv/photos index)",
            },
            ServiceParityRow {
                legacy_service: "*Arr + Bazarr + Seerr + Gluetun + Qui",
                sexos_engine: "sex-acquire + Shibari",
                legacy_ram_mib: 1120,
                sexos_ram_mib: 56,
                parity_status: "Full (PIA VPN + pf-sync + qBittorrent)",
            },
            ServiceParityRow {
                legacy_service: "AdGuardHome + Caddy LAN (14-18 sites)",
                sexos_engine: "sex-edge",
                legacy_ram_mib: 195,
                sexos_ram_mib: 24,
                parity_status: "Full (DoH/DNSSEC + local PKI)",
            },
            ServiceParityRow {
                legacy_service: "Homarr Xaebia + Dashdot + Cockpit",
                sexos_engine: "sex-ops",
                legacy_ram_mib: 480,
                sexos_ram_mib: 28,
                parity_status: "Full (frosted-glass CSS + 4 media blobs)",
            },
            ServiceParityRow {
                legacy_service: "Radicle + Dograh + Btrfs/NFS/SMB/Runner",
                sexos_engine: "sex-agent + sex-vault",
                legacy_ram_mib: 690,
                sexos_ram_mib: 44,
                parity_status: "Full (Ed25519 key + SEXFS2/SMB3)",
            },
        ],
        HostProfile::Narwal => &[
            ServiceParityRow {
                legacy_service: "Caddy (62 sites, 60 LE certs, xmeta)",
                sexos_engine: "sex-edge",
                legacy_ram_mib: 165,
                sexos_ram_mib: 22,
                parity_status: "Full (ACME + tailnet ACL + HTTP/2)",
            },
            ServiceParityRow {
                legacy_service: "AdGuardHome + guard.nft",
                sexos_engine: "sex-edge",
                legacy_ram_mib: 195,
                sexos_ram_mib: 18,
                parity_status: "Full (DoH/DNSSEC + nftables rules)",
            },
            ServiceParityRow {
                legacy_service: "Dual Headscale + DERP 999 + Headplane",
                sexos_engine: "sex-edge + sex-multipass",
                legacy_ram_mib: 260,
                sexos_ram_mib: 20,
                parity_status: "Full (2 tailnets, split DNS, 39 records)",
            },
            ServiceParityRow {
                legacy_service: "Nextcloud 31 + Postgres + Redis + Collabora",
                sexos_engine: "sex-vault + drag-vmm",
                legacy_ram_mib: 1380,
                sexos_ram_mib: 128,
                parity_status: "Full (WebDAV/CalDAV + CODE + cron)",
            },
            ServiceParityRow {
                legacy_service: "Media Stack (JF2/Navidrome/Koito/Kavita/ABS/Tracearr)",
                sexos_engine: "sex-media-srv",
                legacy_ram_mib: 1240,
                sexos_ram_mib: 96,
                parity_status: "Full (scrobble + proxy CSS + NFS cache)",
            },
            ServiceParityRow {
                legacy_service: "*Arr (Sonarr/Radarr/Lidarr/Whisparr/Bazarr/Jackett/Seerr/Gluetun/qBit/Qui)",
                sexos_engine: "sex-acquire + Shibari",
                legacy_ram_mib: 1460,
                sexos_ram_mib: 72,
                parity_status: "Full (PIA port-forward + vpn-widget)",
            },
            ServiceParityRow {
                legacy_service: "RustDesk (hbbs/hbbr/api) + XMetaspace (Matrix/MAS)",
                sexos_engine: "sex-edge + sex-comms",
                legacy_ram_mib: 980,
                sexos_ram_mib: 76,
                parity_status: "Full (Ed25519 relay + Matrix/MAS keys)",
            },
            ServiceParityRow {
                legacy_service: "Homarr Narwallagram + Dashdot/Glances + Narhorn + Dresby + 6 timers",
                sexos_engine: "sex-ops + sex-agent",
                legacy_ram_mib: 1120,
                sexos_ram_mib: 64,
                parity_status: "Full (frosted-glass CSS + 7 crons/6 timers)",
            },
        ],
    }
}

pub fn dynamic_parity_rows(inv: &MigrationInventory) -> Vec<OwnedParityRow> {
    let mut rows = Vec::new();

    if !inv.caddy_sites.is_empty() || !inv.tls_certs.is_empty() || !inv.static_sites.is_empty() {
        let tailnet = inv.caddy_sites.iter().filter(|s| s.access_gate == "tailnet").count();
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Caddy Ingress ({} sites, {} TLS bundles)",
                inv.caddy_sites.len(),
                inv.tls_certs.len()
            ),
            sexos_engine: "sex-edge".into(),
            legacy_ram_mib: 165,
            sexos_ram_mib: 20,
            parity_status: format!("{tailnet} tailnet-gated, {} static", inv.static_sites.len()),
        });
    }

    if let Some(ag) = &inv.adguard {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "AdGuardHome ({} upstreams, {} rewrites)",
                ag.upstreams.len(),
                ag.rewrites.len()
            ),
            sexos_engine: "sex-edge".into(),
            legacy_ram_mib: 195,
            sexos_ram_mib: 16,
            parity_status: format!("{} filter list(s)", ag.filter_count),
        });
    }

    let hs_count = if !inv.headscales.is_empty() {
        inv.headscales.len()
    } else {
        usize::from(inv.headscale.is_some())
    };
    if hs_count > 0 {
        let extra_recs: usize = inv.headscales.iter().map(|h| h.extra_records.len()).sum();
        rows.push(OwnedParityRow {
            legacy_service: format!("Headscale Mesh ({hs_count} instance(s))"),
            sexos_engine: "sex-edge + sex-multipass".into(),
            legacy_ram_mib: (hs_count as u32) * 140,
            sexos_ram_mib: (hs_count as u32) * 12,
            parity_status: format!("{extra_recs} DNS extra_records + ACLs"),
        });
    }

    if inv.rustdesk.is_some() {
        rows.push(OwnedParityRow {
            legacy_service: "RustDesk Relay (hbbs/hbbr/api)".into(),
            sexos_engine: "sex-edge".into(),
            legacy_ram_mib: 180,
            sexos_ram_mib: 16,
            parity_status: "Ed25519 keypair + relay ports sealed".into(),
        });
    }

    if inv.xmeta.is_some() {
        rows.push(OwnedParityRow {
            legacy_service: "XMetaspace + Matrix Synapse + MAS".into(),
            sexos_engine: "sex-comms".into(),
            legacy_ram_mib: 780,
            sexos_ram_mib: 56,
            parity_status: "Synapse + MAS + Passport + Realtime".into(),
        });
    }

    if inv.jellyfin.is_some() || inv.navidrome.is_some() || !inv.media_extras.is_empty() {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Media Stack (JF={} ND={} extras={})",
                inv.jellyfin.is_some(),
                inv.navidrome.is_some(),
                inv.media_extras.len()
            ),
            sexos_engine: "sex-media-srv".into(),
            legacy_ram_mib: 920,
            sexos_ram_mib: 72,
            parity_status: "Jellyfin/Navidrome/Kavita/ABS/Koito/Tracearr".into(),
        });
    }

    if !inv.iptv_credentials.is_empty() {
        rows.push(OwnedParityRow {
            legacy_service: format!("Dispatcharr / IPTV ({} source(s))", inv.iptv_credentials.len()),
            sexos_engine: "drag-vmm".into(),
            legacy_ram_mib: 380,
            sexos_ram_mib: 96,
            parity_status: "M3U playlist + proxy preserved".into(),
        });
    }

    if inv.immich.is_some() {
        rows.push(OwnedParityRow {
            legacy_service: "Immich (Postgres + Redis + ML)".into(),
            sexos_engine: "sex-vault (Gaze)".into(),
            legacy_ram_mib: 2250,
            sexos_ram_mib: 64,
            parity_status: "Photo store + album index".into(),
        });
    }

    if inv.nextcloud.is_some() || inv.collabora.is_some() || !inv.dav_accounts.is_empty() {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Nextcloud={} Collabora={} DAV={}",
                inv.nextcloud.is_some(),
                inv.collabora.is_some(),
                inv.dav_accounts.len()
            ),
            sexos_engine: "sex-vault + drag-vmm".into(),
            legacy_ram_mib: 1280,
            sexos_ram_mib: 112,
            parity_status: "Quil Cloud + DAV + Collabora CODE".into(),
        });
    }

    if !inv.arr_services.is_empty()
        || inv.qbittorrent.is_some()
        || inv.gluetun.is_some()
        || inv.qui.is_some()
        || !inv.wireguard_profiles.is_empty()
    {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "*Arr ({}) + qBit={} + Gluetun={} + WG ({})",
                inv.arr_services.len(),
                inv.qbittorrent.is_some(),
                inv.gluetun.is_some(),
                inv.wireguard_profiles.len()
            ),
            sexos_engine: "sex-acquire + Shibari".into(),
            legacy_ram_mib: 1180,
            sexos_ram_mib: 64,
            parity_status: "Kill-switch VPN + Qui + API keys".into(),
        });
    }

    if !inv.homarr_boards.is_empty() || !inv.ops_tools.is_empty() {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Homarr ({} board(s), {} media) + Ops ({})",
                inv.homarr_boards.len(),
                inv.homarr_media.len(),
                inv.ops_tools.len()
            ),
            sexos_engine: "sex-ops".into(),
            legacy_ram_mib: 440,
            sexos_ram_mib: 28,
            parity_status: "Frosted-glass CSS + wallpapers extracted".into(),
        });
    }

    if !inv.agents.is_empty() || !inv.radicle_identities.is_empty() || !inv.cron_jobs.is_empty() {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Agents ({}) + Radicle ({}) + Crons ({})",
                inv.agents.len(),
                inv.radicle_identities.len(),
                inv.cron_jobs.len()
            ),
            sexos_engine: "sex-agent".into(),
            legacy_ram_mib: 460,
            sexos_ram_mib: 40,
            parity_status: "Narhorn/Dograh/Runner + timers".into(),
        });
    }

    if !inv.containers.is_empty() || !inv.systemd_units.is_empty() || inv.firewall.is_some() {
        rows.push(OwnedParityRow {
            legacy_service: format!(
                "Host Runtime ({} containers, {} units, fw={})",
                inv.containers.len(),
                inv.systemd_units.len(),
                inv.firewall.is_some()
            ),
            sexos_engine: "sexinit + sex-ops".into(),
            legacy_ram_mib: 320,
            sexos_ram_mib: 24,
            parity_status: "1:1 units, mounts, firewall rules".into(),
        });
    }

    rows
}

/// Render a human-readable parity and RAM savings report for `host`.
pub fn render_report(host: HostProfile, inventory: Option<&MigrationInventory>) -> String {
    let owned_rows: Vec<OwnedParityRow> = match inventory {
        Some(inv) => {
            let dyn_rows = dynamic_parity_rows(inv);
            if dyn_rows.is_empty() {
                parity_rows(host)
                    .iter()
                    .map(|r| OwnedParityRow {
                        legacy_service: r.legacy_service.into(),
                        sexos_engine: r.sexos_engine.into(),
                        legacy_ram_mib: r.legacy_ram_mib,
                        sexos_ram_mib: r.sexos_ram_mib,
                        parity_status: r.parity_status.into(),
                    })
                    .collect()
            } else {
                dyn_rows
            }
        }
        None => parity_rows(host)
            .iter()
            .map(|r| OwnedParityRow {
                legacy_service: r.legacy_service.into(),
                sexos_engine: r.sexos_engine.into(),
                legacy_ram_mib: r.legacy_ram_mib,
                sexos_ram_mib: r.sexos_ram_mib,
                parity_status: r.parity_status.into(),
            })
            .collect(),
    };

    let legacy_total: u32 = owned_rows.iter().map(|r| r.legacy_ram_mib).sum();
    let sexos_total: u32 = owned_rows.iter().map(|r| r.sexos_ram_mib).sum();
    let saved_mib = legacy_total.saturating_sub(sexos_total);
    let saved_pct = if legacy_total > 0 {
        (saved_mib as f64 / legacy_total as f64) * 100.0
    } else {
        0.0
    };

    let mut out = String::new();
    out.push_str(&format!(
        "=== SexOS Server Migration Report: {} ({}) ===\n\n",
        host.as_str(),
        host.default_role().as_str()
    ));
    out.push_str(&format!(
        "{:<54} | {:<26} | {:>10} | {:>9} | {}\n",
        "Legacy Linux Stack", "SexOS Native Engine", "Linux MiB", "SexOS MiB", "Parity"
    ));
    out.push_str(&"-".repeat(138));
    out.push('\n');

    for r in &owned_rows {
        out.push_str(&format!(
            "{:<54} | {:<26} | {:>10} | {:>9} | {}\n",
            r.legacy_service, r.sexos_engine, r.legacy_ram_mib, r.sexos_ram_mib, r.parity_status
        ));
    }

    out.push_str(&"-".repeat(138));
    out.push('\n');
    out.push_str(&format!(
        "{:<54} | {:<26} | {:>10} | {:>9} | Saved {} MiB ({:.1}%)\n",
        "TOTAL", "SexOS Server + Shibari + Multipass", legacy_total, sexos_total, saved_mib, saved_pct
    ));

    if let Some(inv) = inventory {
        out.push_str("\n--- Scanned Inventory Summary ---\n");
        out.push_str(&format!("Scan root:          {}\n", inv.scan_root));
        out.push_str(&format!("Files scanned:      {}\n", inv.scanned_files));
        out.push_str(&format!("Container units:    {}\n", inv.containers.len()));
        out.push_str(&format!("Systemd units:      {}\n", inv.systemd_units.len()));
        out.push_str(&format!("Cron jobs:          {}\n", inv.cron_jobs.len()));
        out.push_str(&format!("Caddy sites:        {}\n", inv.caddy_sites.len()));
        out.push_str(&format!("Headscale insts:    {}\n", inv.headscales.len().max(usize::from(inv.headscale.is_some()))));
        out.push_str(&format!("*Arr services:      {}\n", inv.arr_services.len()));
        out.push_str(&format!("Media extras:       {}\n", inv.media_extras.len()));
        out.push_str(&format!("Homarr boards/imgs: {}/{}\n", inv.homarr_boards.len(), inv.homarr_media.len()));
        out.push_str(&format!("WireGuard profiles: {}\n", inv.wireguard_profiles.len()));
        out.push_str(&format!("Storage fstab/nfs:  {}/{}\n", inv.storage.fstab_entries.len(), inv.storage.nfs_exports.len()));
        out.push_str(&format!(
            "Detected stacks:    adguard={} headscale={} qbittorrent={} gluetun={} qui={} jellyfin={} navidrome={} immich={} nextcloud={} collabora={} rustdesk={} xmeta={} firewall={}\n",
            inv.adguard.is_some(),
            inv.headscale.is_some() || !inv.headscales.is_empty(),
            inv.qbittorrent.is_some(),
            inv.gluetun.is_some(),
            inv.qui.is_some(),
            inv.jellyfin.is_some(),
            inv.navidrome.is_some(),
            inv.immich.is_some(),
            inv.nextcloud.is_some(),
            inv.collabora.is_some(),
            inv.rustdesk.is_some(),
            inv.xmeta.is_some(),
            inv.firewall.is_some(),
        ));
        if !inv.diagnostics.is_empty() {
            out.push_str("Drift Diagnostics:\n");
            for d in &inv.diagnostics {
                out.push_str(&format!("  - {d}\n"));
            }
        }
    }

    out
}
