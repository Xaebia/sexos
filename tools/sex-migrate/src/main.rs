// SPDX-License-Identifier: GPL-3.0-only
//! `sex-migrate` CLI: scan, pack, restore, and report migrations for `zima` and `narwal`.

use leeloo_trousseau::Key as TrousseauKey;
#[cfg(target_os = "hermit")]
use sex_std as _;
use sex_migrate::packer::{
    format_phrase, os_random_bytes, pack_inventory, parse_phrase, restore_bundle,
};
use sex_migrate::report::render_report;
use sex_migrate::scanner::scan_host;
use sex_migrate::{HostProfile, MigrationInventory};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

fn usage() -> &'static str {
    "\
sex-migrate — SexOS Server migration CLI for zima & narwal

USAGE:
  sex-migrate scan --host zima|narwal [--root <dir>] [--out <inventory.json>]
  sex-migrate pack --inventory <json> --out <server.trousseau> [--phrase <24 words> | --key-file <path>] [--key-out <path>] [--server-toml <path>]
  sex-migrate restore --bundle <server.trousseau> --target <dir> [--phrase <24 words> | --key-file <path>] [--verify-only]
  sex-migrate report --host zima|narwal [--inventory <json>]
"
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn take_opt(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_key(args: &[String], allow_generate: bool) -> Result<(TrousseauKey, bool), String> {
    if let Some(phrase) = take_opt(args, "--phrase") {
        return Ok((parse_phrase(&phrase)?, false));
    }
    if let Some(path) = take_opt(args, "--key-file") {
        let raw = fs::read_to_string(&path).map_err(|e| format!("read key file {path}: {e}"))?;
        let trimmed = raw.trim();
        if trimmed.split_whitespace().count() == 24 {
            return Ok((parse_phrase(trimmed)?, false));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read key file {path}: {e}"))?;
        if bytes.len() == 32 {
            let mut k = [0u8; 32];
            k.copy_from_slice(&bytes);
            return Ok((TrousseauKey::from_bytes(k), false));
        }
        return Err(format!(
            "key file {path} must contain either a 24-word BIP-39 phrase or 32 raw bytes"
        ));
    }
    if allow_generate {
        let bytes: [u8; 32] = os_random_bytes()?;
        Ok((TrousseauKey::from_bytes(bytes), true))
    } else {
        Err("either --phrase or --key-file is required to open a Server Trousseau".into())
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || has_flag(&args, "--help") || has_flag(&args, "-h") {
        print!("{}", usage());
        return Ok(());
    }

    match args[0].as_str() {
        "scan" => cmd_scan(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "restore" => cmd_restore(&args[1..]),
        "report" => cmd_report(&args[1..]),
        other => Err(format!("unknown subcommand {other:?}\n\n{}", usage())),
    }
}

fn cmd_scan(args: &[String]) -> Result<(), String> {
    let host_str = take_opt(args, "--host")
        .ok_or_else(|| "scan requires --host zima|narwal".to_string())?;
    let host = HostProfile::parse(&host_str)?;
    let root = take_opt(args, "--root").unwrap_or_else(|| "/".into());
    let inv = scan_host(host, Path::new(&root))?;
    let json = serde_json::to_string_pretty(&inv).map_err(|e| e.to_string())?;

    if let Some(out_path) = take_opt(args, "--out") {
        if let Some(parent) = Path::new(&out_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        fs::write(&out_path, &json).map_err(|e| format!("write {out_path}: {e}"))?;
        eprintln!(
            "Scanned {} ({} files): {} containers, {} caddy sites, {} *Arr, {} WG profiles -> {}",
            host.as_str(),
            inv.scanned_files,
            inv.containers.len(),
            inv.caddy_sites.len(),
            inv.arr_services.len(),
            inv.wireguard_profiles.len(),
            out_path
        );
    } else {
        println!("{json}");
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let inv_path = take_opt(args, "--inventory")
        .ok_or_else(|| "pack requires --inventory <json>".to_string())?;
    let out_path = take_opt(args, "--out")
        .ok_or_else(|| "pack requires --out <server.trousseau>".to_string())?;

    let inv_json = fs::read_to_string(&inv_path)
        .map_err(|e| format!("read inventory {inv_path}: {e}"))?;
    let inv: MigrationInventory = serde_json::from_str(&inv_json)
        .map_err(|e| format!("parse inventory {inv_path}: {e}"))?;

    let (key, generated) = load_key(args, true)?;
    let nonce_prefix: [u8; 16] = os_random_bytes()?;
    let packed = pack_inventory(&inv, &key, nonce_prefix, now_unix())?;

    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&out_path, &packed.bundle_bytes)
        .map_err(|e| format!("write bundle {out_path}: {e}"))?;

    let toml_path = take_opt(args, "--server-toml").map(PathBuf::from).unwrap_or_else(|| {
        Path::new(&out_path)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("server.toml")
    });
    fs::write(&toml_path, &packed.server_toml)
        .map_err(|e| format!("write server.toml {}: {e}", toml_path.display()))?;

    let phrase = format_phrase(&key);
    if let Some(key_out) = take_opt(args, "--key-out") {
        fs::write(&key_out, format!("{phrase}\n"))
            .map_err(|e| format!("write key-out {key_out}: {e}"))?;
    }

    println!("Packed Server Trousseau for host '{}'", packed.identity.host_name);
    println!("  Bundle:       {} ({} bytes)", out_path, packed.bundle_bytes.len());
    println!("  Server TOML:  {}", toml_path.display());
    println!("  Key ID:       {}", packed.identity.key_id_hex());
    println!("  Fingerprint:  {}", packed.identity.fingerprint_hex());
    println!("  Slots:        {} total ({} secret)", packed.slot_count, packed.secret_slot_count);
    if generated {
        println!("  Recovery Phrase (SAVE THIS — 24 BIP-39 words):");
        println!("    {phrase}");
    }
    Ok(())
}

fn cmd_restore(args: &[String]) -> Result<(), String> {
    let bundle_path = take_opt(args, "--bundle")
        .ok_or_else(|| "restore requires --bundle <server.trousseau>".to_string())?;
    let target = take_opt(args, "--target")
        .ok_or_else(|| "restore requires --target <dir>".to_string())?;
    let verify_only = has_flag(args, "--verify-only");

    let (key, _) = load_key(args, false)?;
    let bundle_bytes = fs::read(&bundle_path)
        .map_err(|e| format!("read bundle {bundle_path}: {e}"))?;

    let (_, report) = restore_bundle(&bundle_bytes, &key, Path::new(&target), verify_only)?;
    println!(
        "{} Server Trousseau for host '{}'",
        if verify_only { "Verified" } else { "Restored" },
        report.host_name
    );
    println!("  Key ID:        {}", report.key_id_hex);
    println!("  Fingerprint:   {}", report.fingerprint_hex);
    println!("  Chunks:        {}", report.chunk_count);
    println!("  Slots:         {} total ({} secret)", report.total_slots, report.secret_slots);
    println!("  Shibari Knots: {} verified", report.shibari_knots_verified);
    if !verify_only {
        println!("  Files Written: {} under {}", report.written_files.len(), target);
    }
    Ok(())
}

fn cmd_report(args: &[String]) -> Result<(), String> {
    let host_str = take_opt(args, "--host")
        .ok_or_else(|| "report requires --host zima|narwal".to_string())?;
    let host = HostProfile::parse(&host_str)?;
    let inv = if let Some(path) = take_opt(args, "--inventory") {
        let raw = fs::read_to_string(&path).map_err(|e| format!("read inventory {path}: {e}"))?;
        let parsed: MigrationInventory =
            serde_json::from_str(&raw).map_err(|e| format!("parse inventory {path}: {e}"))?;
        Some(parsed)
    } else {
        None
    };
    print!("{}", render_report(host, inv.as_ref()));
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
