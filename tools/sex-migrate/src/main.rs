// SPDX-License-Identifier: GPL-3.0-only
//! `sex-migrate` CLI: scan, pack, restore, and report migrations for `zima` and `narwal`.

use leeloo_trousseau::Key as TrousseauKey;
#[cfg(target_os = "hermit")]
use sex_std as _;
use sex_migrate::packer::{
    format_phrase, os_random_bytes, pack_inventory, parse_phrase, restore_bundle,
};
use sex_migrate::report::render_report;
use sex_migrate::scanner::{scan_host_with_options, scan_snapshot, scan_ssh};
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
  sex-migrate scan --host zima|narwal [--root <dir> | --ssh [<target>] | --snapshot <dir>] [--ssh-jump <jump>] [--save-snapshot <dir>] [--include-homarr-media] [--redact] [--out <inventory.json>]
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
    let eq_prefix = format!("{flag}=");
    for (i, arg) in args.iter().enumerate() {
        if arg == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(val) = arg.strip_prefix(&eq_prefix) {
            return Some(val.to_string());
        }
    }
    None
}

fn take_opt_allow_bare(args: &[String], flag: &str) -> Option<Option<String>> {
    let eq_prefix = format!("{flag}=");
    for (i, arg) in args.iter().enumerate() {
        if let Some(val) = arg.strip_prefix(&eq_prefix) {
            return Some(if val.is_empty() { None } else { Some(val.to_string()) });
        }
        if arg == flag {
            return match args.get(i + 1) {
                Some(next) if !next.starts_with("--") => Some(Some(next.clone())),
                _ => Some(None),
            };
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn resolve_output_path_from(path: &Path, base_dir: &Path, depth: u8) -> Result<PathBuf, String> {
    if depth > 32 {
        return Err(format!(
            "symlink loop while resolving output path {}",
            path.display()
        ));
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    };

    let mut resolved = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::Prefix(p) => resolved.push(p.as_os_str()),
            std::path::Component::RootDir => {
                resolved.push(std::path::Component::RootDir.as_os_str());
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => match resolved.components().next_back() {
                Some(std::path::Component::Normal(_)) => {
                    resolved.pop();
                }
                Some(std::path::Component::RootDir) | Some(std::path::Component::Prefix(_)) => {}
                None | Some(std::path::Component::ParentDir) => {
                    resolved.push(std::path::Component::ParentDir.as_os_str());
                }
                Some(std::path::Component::CurDir) => {}
            },
            std::path::Component::Normal(seg) => {
                resolved.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&resolved) {
                    if meta.file_type().is_symlink() {
                        let link_target = fs::read_link(&resolved).map_err(|e| {
                            format!("read symlink {}: {e}", resolved.display())
                        })?;
                        let link_base = resolved.parent().unwrap_or_else(|| Path::new("/"));
                        resolved = resolve_output_path_from(&link_target, link_base, depth + 1)?;
                    }
                }
            }
        }
    }
    Ok(resolved)
}

fn find_nearest_git_root(resolved: &Path) -> Option<PathBuf> {
    let mut cur = if resolved.is_dir() {
        Some(resolved)
    } else {
        resolved.parent()
    };
    while let Some(dir) = cur {
        if fs::symlink_metadata(dir.join(".git")).is_ok() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn read_git_config_text(repo_root: &Path) -> String {
    let dot_git = repo_root.join(".git");
    let Ok(meta) = fs::metadata(&dot_git) else {
        return String::new();
    };
    if meta.is_dir() {
        return fs::read_to_string(dot_git.join("config")).unwrap_or_default();
    }
    if meta.is_file() {
        let Ok(raw) = fs::read_to_string(&dot_git) else {
            return String::new();
        };
        for line in raw.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("gitdir:") {
                let gd_raw = Path::new(rest.trim());
                let gd = if gd_raw.is_absolute() {
                    gd_raw.to_path_buf()
                } else {
                    repo_root.join(gd_raw)
                };
                let mut combined = fs::read_to_string(gd.join("config")).unwrap_or_default();
                if let Ok(common_raw) = fs::read_to_string(gd.join("commondir")) {
                    let cd_trim = common_raw.trim();
                    if !cd_trim.is_empty() {
                        let cd_path = Path::new(cd_trim);
                        let common_dir = if cd_path.is_absolute() {
                            cd_path.to_path_buf()
                        } else {
                            gd.join(cd_path)
                        };
                        if let Ok(common_cfg) = fs::read_to_string(common_dir.join("config")) {
                            combined.push('\n');
                            combined.push_str(&common_cfg);
                        }
                    }
                }
                return combined;
            }
        }
    }
    String::new()
}

fn is_public_sexos_remote(cfg: &str) -> bool {
    let lower = cfg.to_ascii_lowercase();
    let needle = "xaebia/sexos";
    let mut pos = 0;
    while let Some(rel_idx) = lower[pos..].find(needle) {
        let after = &lower[pos + rel_idx + needle.len()..];
        if after.is_empty()
            || after.starts_with(".git")
            || after.starts_with('/')
            || after.starts_with(|c: char| c.is_whitespace() || c == '"' || c == '\'')
        {
            return true;
        }
        pos += rel_idx + needle.len();
    }
    false
}

fn has_sexosdotfiles_marker(repo_root: &Path, cfg: &str) -> bool {
    let name_has = repo_root
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|s| s.to_ascii_lowercase().contains("sexosdotfiles"));
    name_has || cfg.to_ascii_lowercase().contains("sexosdotfiles")
}

fn is_temp_outside_repo(resolved: &Path, repo_root: &Path, base_dir: &Path) -> bool {
    if repo_root != Path::new("/") {
        return false;
    }
    const OS_TEMP_ROOTS: [&str; 4] = [
        "/tmp",
        "/private/tmp",
        "/var/folders",
        "/private/var/folders",
    ];
    for raw_tmp in OS_TEMP_ROOTS {
        if let Ok(tmp) = resolve_output_path_from(Path::new(raw_tmp), base_dir, 0) {
            if resolved.starts_with(&tmp) {
                return true;
            }
        }
    }
    false
}

fn guard_repo_output_with_base(
    path: &Path,
    artifact_kind: &str,
    allow_redact_hint: bool,
    base_dir: &Path,
    explicit_dotfiles_dir: Option<&Path>,
) -> Result<(), String> {
    let resolved = resolve_output_path_from(path, base_dir, 0)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(meta) = fs::symlink_metadata(&resolved) {
            if meta.is_file() && meta.nlink() > 1 {
                return Err(format!(
                    "refusing to write {artifact_kind} to hardlinked target '{}' (nlink={}): \
                     hardlinked files may point into a tracked repository.",
                    resolved.display(),
                    meta.nlink()
                ));
            }
        }
    }
    let Some(repo_root) = find_nearest_git_root(&resolved) else {
        return Ok(());
    };
    if is_temp_outside_repo(&resolved, &repo_root, base_dir) {
        return Ok(());
    }
    let cfg = read_git_config_text(&repo_root);
    let in_explicit_dotfiles = explicit_dotfiles_dir
        .and_then(|d| resolve_output_path_from(d, base_dir, 0).ok())
        .is_some_and(|dir| resolved.starts_with(&dir));
    if !is_public_sexos_remote(&cfg)
        && (has_sexosdotfiles_marker(&repo_root, &cfg) || in_explicit_dotfiles)
    {
        return Ok(());
    }
    let redact_hint = if allow_redact_hint {
        " For structural-only inventories in the public repo, re-run with `--redact`."
    } else {
        ""
    };
    Err(format!(
        "refusing to write {artifact_kind} to '{}' inside git repository '{}': \
         keep all real server secrets and sealed bundles out of public repositories; \
         write only to private `sexosdotfiles` (e.g. ~/sexosdotfiles/), seal into Leeloo Multipass Server Trousseau (`STROUS01`), \
         or use a temporary directory outside the repository.{redact_hint}",
        resolved.display(),
        repo_root.display()
    ))
}

fn guard_repo_output(
    path: &Path,
    artifact_kind: &str,
    allow_redact_hint: bool,
) -> Result<(), String> {
    let cwd = env::current_dir().map_err(|e| format!("resolve current_dir: {e}"))?;
    let dotfiles_override = env::var_os("SEXOS_DOTFILES_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    guard_repo_output_with_base(
        path,
        artifact_kind,
        allow_redact_hint,
        &cwd,
        dotfiles_override.as_deref(),
    )
}

fn load_key(args: &[String], allow_generate: bool) -> Result<(TrousseauKey, bool), String> {
    if let Some(phrase) = take_opt(args, "--phrase") {
        return Ok((parse_phrase(&phrase)?, false));
    }
    if let Some(path) = take_opt(args, "--key-file") {
        let bytes = fs::read(&path).map_err(|e| format!("read key file {path}: {e}"))?;
        if bytes.len() == 32 {
            let mut k = [0u8; 32];
            k.copy_from_slice(&bytes);
            return Ok((TrousseauKey::from_bytes(k), false));
        }
        let raw = String::from_utf8(bytes).map_err(|e| format!("read key file {path}: {e}"))?;
        let trimmed = raw.trim();
        if trimmed.split_whitespace().count() == 24 {
            return Ok((parse_phrase(trimmed)?, false));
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
    let include_homarr_media =
        !has_flag(args, "--no-homarr-media") || has_flag(args, "--include-homarr-media");
    let redact = has_flag(args, "--redact");
    let out_opt = take_opt(args, "--out");
    let save_snap = take_opt(args, "--save-snapshot");

    if let Some(ref snap) = save_snap {
        guard_repo_output(Path::new(snap), "raw host snapshot", false)?;
    }
    if let Some(ref out_path) = out_opt {
        if !redact {
            guard_repo_output(Path::new(out_path), "unredacted migration inventory", true)?;
        }
    }

    let mut inv = if let Some(ssh_target) = take_opt_allow_bare(args, "--ssh") {
        let jump = take_opt(args, "--ssh-jump");
        scan_ssh(
            host,
            ssh_target.as_deref(),
            jump.as_deref(),
            include_homarr_media,
            save_snap.as_deref().map(Path::new),
        )?
    } else if let Some(snap_dir) = take_opt(args, "--snapshot") {
        scan_snapshot(host, Path::new(&snap_dir), include_homarr_media)?
    } else {
        let root = take_opt(args, "--root").unwrap_or_else(|| "/".into());
        scan_host_with_options(host, Path::new(&root), include_homarr_media)?
    };

    if redact {
        inv.redact_secrets();
    }

    let json = serde_json::to_string_pretty(&inv).map_err(|e| e.to_string())?;

    if let Some(out_path) = out_opt {
        if let Some(parent) = Path::new(&out_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        fs::write(&out_path, &json).map_err(|e| format!("write {out_path}: {e}"))?;
        eprintln!(
            "Scanned {} ({} files): {} containers, {} units, {} crons, {} caddy sites, {} *Arr, {} Homarr boards ({} media blobs) -> {}",
            host.as_str(),
            inv.scanned_files,
            inv.containers.len(),
            inv.systemd_units.len(),
            inv.cron_jobs.len(),
            inv.caddy_sites.len(),
            inv.arr_services.len(),
            inv.homarr_boards.len(),
            inv.homarr_media.len(),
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
    let toml_path = take_opt(args, "--server-toml").map(PathBuf::from).unwrap_or_else(|| {
        Path::new(&out_path)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("server.toml")
    });
    let key_out_opt = take_opt(args, "--key-out");

    guard_repo_output(Path::new(&out_path), "STROUS01 Server Trousseau bundle", false)?;
    guard_repo_output(&toml_path, "generated server.toml", false)?;
    if let Some(ref key_out) = key_out_opt {
        guard_repo_output(Path::new(key_out), "plaintext 24-word recovery key", false)?;
    }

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

    if let Some(parent) = toml_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&toml_path, &packed.server_toml)
        .map_err(|e| format!("write server.toml {}: {e}", toml_path.display()))?;

    let phrase = format_phrase(&key);
    if let Some(key_out) = key_out_opt {
        if let Some(parent) = Path::new(&key_out).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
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

    if !verify_only {
        guard_repo_output(Path::new(&target), "restored server secrets and configs", false)?;
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn guard_blocks_standard_git_dir_and_allows_outside_temp() {
        let tmp = TempDir::new().unwrap();
        let repo = tmp.path().join("public-repo");
        fs::create_dir_all(repo.join(".git")).unwrap();

        let err = guard_repo_output_with_base(
            Path::new("out.trousseau"),
            "STROUS01 Server Trousseau bundle",
            false,
            &repo,
            None,
        )
        .unwrap_err();
        assert!(err.contains("sexosdotfiles"));
        assert!(err.contains("STROUS01"));

        let nested_err = guard_repo_output_with_base(
            Path::new("a/b/c/out.trousseau"),
            "STROUS01 Server Trousseau bundle",
            true,
            &repo,
            None,
        )
        .unwrap_err();
        assert!(nested_err.contains("--redact"));

        let outside = tmp.path().join("outside/out.trousseau");
        assert!(guard_repo_output_with_base(&outside, "bundle", false, &repo, None).is_ok());
    }

    #[test]
    fn guard_blocks_git_worktree_dot_git_file_with_xaebia_sexos_remote() {
        let tmp = TempDir::new().unwrap();
        let main_repo = tmp.path().join("main-sexos");
        let git_wt_dir = main_repo.join(".git/worktrees/feat-x");
        fs::create_dir_all(&git_wt_dir).unwrap();
        fs::write(
            main_repo.join(".git/config"),
            "[remote \"origin\"]\n\turl = https://github.com/Xaebia/sexos.git\n",
        )
        .unwrap();
        fs::write(git_wt_dir.join("commondir"), "../..\n").unwrap();

        let wt = tmp.path().join("wt-x");
        fs::create_dir_all(&wt).unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", git_wt_dir.display())).unwrap();

        let err = guard_repo_output_with_base(
            &wt.join("secrets/zima.trousseau"),
            "bundle",
            false,
            &wt,
            None,
        )
        .unwrap_err();
        assert!(err.contains("refusing to write"));
    }

    #[test]
    fn guard_blocks_symlink_into_git_repo() {
        #[cfg(unix)]
        {
            let tmp = TempDir::new().unwrap();
            let repo = tmp.path().join("repo");
            fs::create_dir_all(repo.join(".git")).unwrap();
            fs::create_dir_all(repo.join("sub")).unwrap();

            let link = tmp.path().join("escape_link");
            std::os::unix::fs::symlink(repo.join("sub"), &link).unwrap();

            let err = guard_repo_output_with_base(
                &link.join("nested/zima.trousseau"),
                "bundle",
                false,
                tmp.path(),
                None,
            )
            .unwrap_err();
            assert!(err.contains("refusing to write"));

            // Traversal via `..` after a symlink into repo/sub must resolve the symlink BEFORE folding `..`.
            let err_dotdot = guard_repo_output_with_base(
                &link.join("../leaked.inv.json"),
                "unredacted migration inventory",
                true,
                tmp.path(),
                None,
            )
            .unwrap_err();
            assert!(err_dotdot.contains("refusing to write"));
        }
    }

    #[test]
    fn guard_allows_private_sexosdotfiles_repo_and_blocks_spoofed_or_nested_sexos_repo() {
        let tmp = TempDir::new().unwrap();

        // 1. Legitimate private sexosdotfiles repo
        let dotfiles = tmp.path().join("sexosdotfiles");
        fs::create_dir_all(dotfiles.join(".git")).unwrap();
        fs::write(
            dotfiles.join(".git/config"),
            "[remote \"origin\"]\n\turl = git@github.com:Xaebia/sexosdotfiles.git\n",
        )
        .unwrap();
        assert!(guard_repo_output_with_base(
            &dotfiles.join("zima/zima.trousseau"),
            "bundle",
            false,
            &dotfiles,
            None,
        )
        .is_ok());

        // 2. Spoofed dir named sexosdotfiles whose remote is public Xaebia/sexos
        let spoofed = tmp.path().join("spoofed/sexosdotfiles");
        fs::create_dir_all(spoofed.join(".git")).unwrap();
        fs::write(
            spoofed.join(".git/config"),
            "[remote \"origin\"]\n\turl = git@github.com:Xaebia/sexos.git\n",
        )
        .unwrap();
        assert!(guard_repo_output_with_base(
            &spoofed.join("zima.trousseau"),
            "bundle",
            false,
            &spoofed,
            Some(&spoofed),
        )
        .is_err());

        // 3. Nested sexosdotfiles/ dir inside public Xaebia/sexos repo
        let pub_repo = tmp.path().join("sexos");
        fs::create_dir_all(pub_repo.join(".git")).unwrap();
        fs::create_dir_all(pub_repo.join("sexosdotfiles")).unwrap();
        assert!(guard_repo_output_with_base(
            &pub_repo.join("sexosdotfiles/zima.trousseau"),
            "bundle",
            false,
            &pub_repo,
            None,
        )
        .is_err());
    }

    #[test]
    fn guard_only_exempts_fixed_os_temp_roots_when_repo_is_root() {
        let tmp = TempDir::new().unwrap();
        let fake_repo = tmp.path().join("ci_workspace");
        fs::create_dir_all(fake_repo.join(".git")).unwrap();
        // Inside any real git repo (repo_root != "/"), temp exemption is NEVER granted.
        assert!(!is_temp_outside_repo(
            &fake_repo.join("out.trousseau"),
            &fake_repo,
            &fake_repo,
        ));
        assert!(!is_temp_outside_repo(
            &fake_repo.join("sub/out.trousseau"),
            &fake_repo,
            &fake_repo.join("sub"),
        ));
        // Only when repo_root is literally `/`, fixed OS temp roots (e.g. /tmp) are exempted.
        let resolved_tmp = resolve_output_path_from(Path::new("/tmp/out.trousseau"), tmp.path(), 0).unwrap();
        assert!(is_temp_outside_repo(
            &resolved_tmp,
            Path::new("/"),
            tmp.path(),
        ));
        assert!(!is_temp_outside_repo(
            Path::new("/etc/out.trousseau"),
            Path::new("/"),
            tmp.path(),
        ));
    }
}
