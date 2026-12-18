// SPDX-License-Identifier: GPL-3.0-only
//! sexpkg: builds, signs, catalogs, scaffolds, verifies, grafts, rolls back,
//! and prunes SexOS packages and third-party catalogues on a build/host machine.
//!
//! Legacy commands (preserved for `package_gate.py`, `store_gate.py`, `patchwork_pack.py`):
//!   sexpkg build KEY MANIFEST OUT ENTRY=FILE...
//!   sexpkg public KEY
//!   sexpkg verify PUB PACKAGE
//!   sexpkg index KEY DIR
//!
//! Signed catalogue & SDK commands:
//!   sexpkg scaffold DIR NAME [--version VER] [--grant network|microphone] [--summary TEXT]
//!   sexpkg pack-dir KEY DIR OUT [--bin PATH]
//!   sexpkg catalogue KEY DIR REPO EPOCH
//!   sexpkg catalogue-verify PUB DIR [--repo REPO] [--min-epoch N]
//!   sexpkg trust-add STORE KEY_HEX
//!   sexpkg graft STORE CATALOGUE_DIR NAME [--allow-downgrade] [--no-keep-prev]
//!   sexpkg status STORE [NAME]
//!   sexpkg rollback STORE NAME
//!   sexpkg prune STORE NAME
//!   sexpkg recover STORE
//!   sexpkg gc STORE
//!
//! KEY is a file holding a 64-digit hex secret seed, "-" for SEXPKG_SECRET, or "test"
//! for the gates' public test key (trusted only after `pkg trust` / `trust-add`).
mod fs_store;

use fs_store::FsStoreBackend;
use sex_pkg::catalogue::{
    self, CatalogueAsset, CatalogueEntry, CatalogueManifest, TrustPolicy,
    CATALOGUE_FILE, CATALOGUE_SIG_FILE,
};
use sex_pkg::journal::StoreEngine;
use sex_pkg::{index, Manifest, GRANTS};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::exit;

/// The gates' key. Its secret is public on purpose.
const TEST_SEED: [u8; 32] = *b"SexOS package gates: test only!!";

fn die(msg: &str) -> ! {
    eprintln!("sexpkg: {msg}");
    exit(1)
}

fn read(p: &str) -> Vec<u8> {
    fs::read(p).unwrap_or_else(|e| die(&format!("{p}: {e}")))
}

fn seed(key: &str) -> [u8; 32] {
    let text = match key {
        "test" => return TEST_SEED,
        "-" => std::env::var("SEXPKG_SECRET").unwrap_or_else(|_| die("SEXPKG_SECRET is not set")),
        p => String::from_utf8(read(p)).unwrap_or_else(|_| die("key file is not text")),
    };
    let line: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).collect();
    sex_pkg::unhex::<32>(line.trim().as_bytes())
        .unwrap_or_else(|| die("the key is not 64 hex digits"))
}

fn parse_pubkeys(public: &str) -> Vec<[u8; 32]> {
    if Path::new(public).is_file() {
        let k = sex_pkg::parse_keys(&read(public));
        if !k.is_empty() {
            return k;
        }
    }
    vec![sex_pkg::unhex::<32>(public.as_bytes())
        .unwrap_or_else(|| die("PUB is neither a key file nor 64 hex digits"))]
}

/// Deterministic uncompressed RGB PNG icon generator (zero external dependencies).
fn generate_icon_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in data {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn chunk(tag: &[u8; 4], body: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let mut crc_in = Vec::with_capacity(4 + body.len());
        crc_in.extend_from_slice(tag);
        crc_in.extend_from_slice(body);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
    }
    let mut raw = Vec::with_capacity(((w * 3 + 1) * h) as usize);
    for y in 0..h {
        raw.push(0); // filter type 0
        for x in 0..w {
            let border = x < 2 || y < 2 || x + 2 >= w || y + 2 >= h;
            if border {
                raw.extend_from_slice(&[244, 63, 94]);
            } else {
                raw.extend_from_slice(&rgb);
            }
        }
    }
    // Valid zlib stream with stored DEFLATE blocks (max 65535 bytes per block).
    let mut zlib = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, blk) in chunks.iter().enumerate() {
        let last = if i + 1 == chunks.len() { 1u8 } else { 0u8 };
        let len = blk.len() as u16;
        zlib.push(last);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(blk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::from(&b"\x89PNG\r\n\x1a\n"[..]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr, &mut png);
    chunk(b"IDAT", &zlib, &mut png);
    chunk(b"IEND", &[], &mut png);
    png
}

fn read_no_symlink(p: &Path) -> Vec<u8> {
    let meta = fs::symlink_metadata(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
    if meta.file_type().is_symlink() {
        die(&format!("{}: symlinks are refused", p.display()));
    }
    fs::read(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())))
}

/// Validates and converts a package version string into a Cargo `X.Y.Z` SemVer string.
fn cargo_semver(ver: &str) -> Result<String, &'static str> {
    let parsed = sex_pkg::Version::parse(ver)
        .ok_or("invalid --version (expected dotted numbers like 1.0 or 1.2.3)")?;
    let parts = ver.split('.').count();
    if parts > 3 {
        return Err("Cargo scaffold version must have at most 3 components (X.Y.Z)");
    }
    Ok(format!("{}.{}.{}", parsed.0[0], parsed.0[1], parsed.0[2]))
}

/// The store page fields for one package, from `DIR/NAME.store` if there is one.
fn page(dir: &Path, item: &mut index::Item) {
    let side = dir.join(format!("{}.store", item.name));
    let Ok(text) = fs::read_to_string(&side) else { return };
    let asset = |file: &str| {
        if !sex_pkg::valid_rel(file) || !index::is_picture(file) {
            die(&format!(
                "{}: {file} is not a picture path inside the store folder",
                side.display()
            ));
        }
        let bytes = read_no_symlink(&dir.join(file));
        index::Asset { file: file.into(), sha256: Sha256::digest(&bytes).into() }
    };
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (k, v) = line
            .split_once('=')
            .unwrap_or_else(|| die(&format!("{}: lines are key=value", side.display())));
        let v = v.trim();
        match k.trim() {
            "category" if sex_pkg::valid_name(v) => item.category = v.into(),
            "featured" => item.featured = v == "1" || v == "yes",
            "description" => {
                if !item.description.is_empty() {
                    item.description.push('\n');
                }
                item.description.push_str(v);
            }
            "icon" => item.icon = Some(asset(v)),
            "screenshot" if item.screenshots.len() < index::SCREENSHOTS_MAX => {
                item.screenshots.push(asset(v));
            }
            _ => die(&format!("{}: unknown or bad line: {line}", side.display())),
        }
    }
}

fn enrich_catalogue_entry(dir: &Path, entry: &mut CatalogueEntry) {
    let side = dir.join(format!("{}.store", entry.name));
    let Ok(text) = fs::read_to_string(&side) else { return };
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (k, v) = line
            .split_once('=')
            .unwrap_or_else(|| die(&format!("{}: lines are key=value", side.display())));
        let v = v.trim();
        match k.trim() {
            "category" if sex_pkg::valid_name(v) => entry.category = v.into(),
            "depends" => {
                entry.depends = v
                    .split(',')
                    .map(str::trim)
                    .filter(|d| sex_pkg::valid_name(d))
                    .map(String::from)
                    .collect();
            }
            "icon" => {
                if !sex_pkg::valid_rel(v) || !index::is_picture(v) {
                    die(&format!(
                        "{}: {v} is not a safe picture path inside the store folder",
                        side.display()
                    ));
                }
                let bytes = read_no_symlink(&dir.join(v));
                entry.icon = Some(
                    CatalogueAsset::from_bytes(v, &bytes)
                        .unwrap_or_else(|e| die(e.why())),
                );
            }
            "license" => entry.license = v.into(),
            "featured" | "description" | "screenshot" => {}
            _ => die(&format!("{}: unknown or bad line: {line}", side.display())),
        }
    }
}

fn collect_data_files(dir: &Path, base: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    if !dir.exists() {
        return;
    }
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| die(&format!("{}: {e}", dir.display())))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    entries.sort();
    for p in entries {
        let meta = fs::symlink_metadata(&p)
            .unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
        if meta.file_type().is_symlink() {
            die(&format!("{}: symlinks are refused in data/", p.display()));
        }
        if meta.is_dir() {
            collect_data_files(&p, base, out);
        } else if meta.is_file() {
            let rel = p
                .strip_prefix(base)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((format!("data/{rel}"), read_no_symlink(&p)));
        }
    }
}

fn cmd_scaffold(args: &[&str]) {
    if args.len() < 2 {
        die("usage: sexpkg scaffold DIR NAME [--version VER] [--grant network|microphone] [--summary TEXT]");
    }
    let dir = PathBuf::from(args[0]);
    let name = args[1];
    if !sex_pkg::valid_name(name) {
        die("NAME must be 1 to 16 lowercase letters, digits, '-' or '_'");
    }
    let mut version = "1.0".to_string();
    let mut grants: Vec<String> = Vec::new();
    let mut summary = format!("Out-of-tree SexOS app {name}");
    let mut i = 2;
    while i < args.len() {
        match args[i] {
            "--version" if i + 1 < args.len() => {
                version = args[i + 1].to_string();
                i += 2;
            }
            "--grant" if i + 1 < args.len() => {
                let g = args[i + 1];
                if !GRANTS.iter().any(|x| x.1 == g) {
                    die(&format!("unknown grant '{g}' (expected network or microphone)"));
                }
                grants.push(g.to_string());
                i += 2;
            }
            "--summary" if i + 1 < args.len() => {
                summary = args[i + 1].to_string();
                i += 2;
            }
            other => die(&format!("unknown scaffold flag: {other}")),
        }
    }
    let semver = cargo_semver(&version).unwrap_or_else(|e| die(e));

    fs::create_dir_all(dir.join("src")).unwrap_or_else(|e| die(&e.to_string()));
    fs::create_dir_all(dir.join("data")).unwrap_or_else(|e| die(&e.to_string()));
    fs::create_dir_all(dir.join("icons")).unwrap_or_else(|e| die(&e.to_string()));

    let mut manifest = format!(
        "name={name}\nversion={version}\nprogram={name}\nsummary={summary}\nlicense=GPL-3.0-only\n"
    );
    for g in &grants {
        manifest.push_str(&format!("grant={g}\n"));
    }
    fs::write(dir.join("manifest.txt"), &manifest).unwrap_or_else(|e| die(&e.to_string()));

    let store_sidecar = format!(
        "category=tools\ndescription={summary}\nicon=icons/{name}.png\n"
    );
    fs::write(dir.join(format!("{name}.store")), &store_sidecar)
        .unwrap_or_else(|e| die(&e.to_string()));

    let cargo_toml = format!(
        "[package]\nname = \"{name}\"\nversion = \"{semver}\"\nedition = \"2021\"\nlicense = \"GPL-3.0-only\"\n\n[workspace]\n"
    );
    fs::write(dir.join("Cargo.toml"), cargo_toml).unwrap_or_else(|e| die(&e.to_string()));

    let main_rs = format!(
        "// SPDX-License-Identifier: GPL-3.0-only\nfn main() {{\n    println!(\"{name} {version} ready\");\n}}\n"
    );
    fs::write(dir.join("src/main.rs"), main_rs).unwrap_or_else(|e| die(&e.to_string()));
    fs::write(
        dir.join("data/README.txt"),
        format!("{name} {version}\n{summary}\n"),
    )
    .unwrap_or_else(|e| die(&e.to_string()));
    let icon = generate_icon_png(32, 32, [24, 28, 40]);
    fs::write(dir.join(format!("icons/{name}.png")), icon).unwrap_or_else(|e| die(&e.to_string()));
    println!("scaffolded {} {} in {}", name, version, dir.display());
}

fn cmd_pack_dir(args: &[&str]) {
    if args.len() < 3 {
        die("usage: sexpkg pack-dir KEY DIR OUT [--bin PATH]");
    }
    let key = args[0];
    let dir = Path::new(args[1]);
    let out = args[2];
    let mut bin_override: Option<PathBuf> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i] {
            "--bin" if i + 1 < args.len() => {
                bin_override = Some(PathBuf::from(args[i + 1]));
                i += 2;
            }
            other => die(&format!("unknown pack-dir flag: {other}")),
        }
    }
    let m_text = String::from_utf8(read(&dir.join("manifest.txt").to_string_lossy()))
        .unwrap_or_else(|_| die("manifest.txt is not UTF-8"));
    let m = Manifest::parse(&m_text).unwrap_or_else(|e| die(e.why()));
    let bin_path = bin_override.unwrap_or_else(|| dir.join("bin").join(&m.program));
    let mut entries: Vec<(String, Vec<u8>)> = vec![(
        format!("bin/{}", m.program),
        read(&bin_path.to_string_lossy()),
    )];
    collect_data_files(&dir.join("data"), &dir.join("data"), &mut entries);
    let icon_path = dir.join("icons").join(format!("{}.png", m.program));
    if icon_path.is_file() && !entries.iter().any(|(n, _)| n == "data/icon.png") {
        entries.push(("data/icon.png".into(), read(&icon_path.to_string_lossy())));
    }
    let files: Vec<(&str, &[u8])> = entries.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
    let pkg = sex_pkg::build(&m, &files, seed(key)).unwrap_or_else(|e| die(e.why()));
    fs::write(out, &pkg).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    println!(
        "{out}: {} {} ({} files, {} bytes)",
        m.name,
        m.version,
        files.len(),
        pkg.len()
    );
}

fn cmd_catalogue(args: &[&str]) {
    if args.len() != 4 {
        die("usage: sexpkg catalogue KEY DIR REPO EPOCH");
    }
    let s = seed(args[0]);
    let pk = sex_pkg::public_key(s);
    let dir = Path::new(args[1]);
    let repo = args[2];
    if !sex_pkg::valid_name(repo) {
        die("REPO must be 1 to 16 lowercase letters, digits, '-' or '_'");
    }
    let epoch: u64 = args[3]
        .parse()
        .unwrap_or_else(|_| die("EPOCH must be a non-negative integer"));
    let mut pkgs: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| die(&format!("{}: {e}", dir.display())))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "sexpkg"))
        .collect();
    pkgs.sort();
    let mut entries = Vec::new();
    for p in pkgs {
        let bytes = read(&p.to_string_lossy());
        let file = p.file_name().unwrap().to_string_lossy().to_string();
        let mut entry = CatalogueEntry::from_package(file, &bytes, &[pk])
            .unwrap_or_else(|e| die(&format!("{}: {}", p.display(), e.why())));
        enrich_catalogue_entry(dir, &mut entry);
        entries.push(entry);
    }
    let manifest = CatalogueManifest::new(repo, epoch, pk, entries);
    let text = manifest.to_canonical_text();
    let sig = catalogue::sign_catalogue_ed25519(text.as_bytes(), s);
    fs::write(dir.join(CATALOGUE_FILE), &text).unwrap_or_else(|e| die(&e.to_string()));
    fs::write(dir.join(CATALOGUE_SIG_FILE), &sig).unwrap_or_else(|e| die(&e.to_string()));
    println!(
        "catalogue {}: {} entries (epoch {}) in {}",
        repo,
        manifest.entries.len(),
        epoch,
        dir.join(CATALOGUE_FILE).display()
    );
}

fn cmd_catalogue_verify(args: &[&str]) {
    if args.len() < 2 {
        die("usage: sexpkg catalogue-verify PUB DIR [--repo REPO] [--min-epoch N]");
    }
    let keys = parse_pubkeys(args[0]);
    let dir = Path::new(args[1]);
    let mut repo = None;
    let mut min_epoch = 0u64;
    let mut i = 2;
    while i < args.len() {
        match args[i] {
            "--repo" if i + 1 < args.len() => {
                repo = Some(args[i + 1].to_string());
                i += 2;
            }
            "--min-epoch" if i + 1 < args.len() => {
                min_epoch = args[i + 1].parse().unwrap_or_else(|_| die("invalid --min-epoch"));
                i += 2;
            }
            other => die(&format!("unknown flag: {other}")),
        }
    }
    let text = read(&dir.join(CATALOGUE_FILE).to_string_lossy());
    let sig = fs::read(dir.join(CATALOGUE_SIG_FILE)).unwrap_or_default();
    let policy = TrustPolicy {
        expected_repo: repo,
        trusted_ed25519: keys,
        require_pq: false,
        min_epoch,
    };
    let manifest = catalogue::verify_catalogue(&text, &sig, &policy)
        .unwrap_or_else(|e| die(&e.to_string()));
    println!(
        "ok repo={} epoch={} entries={}",
        manifest.repo,
        manifest.epoch,
        manifest.entries.len()
    );
}

fn open_engine(store: &str) -> StoreEngine<FsStoreBackend> {
    let backend = FsStoreBackend::open(store).unwrap_or_else(|e| die(&e.to_string()));
    StoreEngine::new(backend)
}

fn cmd_trust_add(store: &str, key_hex: &str) {
    let key = sex_pkg::unhex::<32>(key_hex.as_bytes())
        .unwrap_or_else(|| die("KEY_HEX must be 64 hex digits"));
    let mut engine = open_engine(store);
    engine.trust_key(key).unwrap_or_else(|e| die(&e.to_string()));
    println!("trusted {}", sex_pkg::hex(&key));
}

fn cmd_graft(args: &[&str]) {
    if args.len() < 3 {
        die("usage: sexpkg graft STORE CATALOGUE_DIR NAME [--allow-downgrade] [--no-keep-prev]");
    }
    let store = args[0];
    let cat_dir = Path::new(args[1]);
    let name = args[2];
    let mut allow_downgrade = false;
    let mut keep_previous = true;
    for flag in &args[3..] {
        match *flag {
            "--allow-downgrade" => allow_downgrade = true,
            "--no-keep-prev" => keep_previous = false,
            other => die(&format!("unknown graft flag: {other}")),
        }
    }
    let mut engine = open_engine(store);
    let keys = engine.trusted_keys();
    let cat_bytes = read(&cat_dir.join(CATALOGUE_FILE).to_string_lossy());
    let sig_bytes = fs::read(cat_dir.join(CATALOGUE_SIG_FILE)).unwrap_or_default();
    let policy = TrustPolicy {
        expected_repo: None,
        trusted_ed25519: keys.clone(),
        require_pq: false,
        min_epoch: 0,
    };
    let manifest = engine
        .verify_and_record_catalogue(&cat_bytes, &sig_bytes, policy)
        .unwrap_or_else(|e| die(&e.to_string()));
    let entry = manifest
        .get(name)
        .unwrap_or_else(|| die(&format!("package '{name}' not found in catalogue")));
    let pkg_bytes = read_no_symlink(&cat_dir.join(&entry.file));
    let icon_bytes = entry
        .icon
        .as_ref()
        .map(|a| read_no_symlink(&cat_dir.join(&a.file)));
    let receipt = engine
        .install_from_catalogue(
            &manifest.repo,
            manifest.epoch,
            entry,
            &pkg_bytes,
            icon_bytes.as_deref(),
            &keys,
            allow_downgrade,
            keep_previous,
        )
        .unwrap_or_else(|e| die(&e.to_string()));
    println!(
        "{} {} {} program={} tx={} dedup_reused={} new_blobs={} freed={} orphan_bytes={}",
        receipt.kind.as_str(),
        receipt.name,
        receipt.version,
        receipt.program,
        receipt.tx_id,
        receipt.dedup_blobs_reused,
        receipt.new_blobs_written,
        receipt.gc.freed_bytes,
        engine.cas_usage().2
    );
}

fn cmd_status(store: &str, name: Option<&str>) {
    let engine = open_engine(store);
    let (blobs, bytes, orphans) = engine.cas_usage();
    if let Some(n) = name {
        let meta = engine
            .execution_metadata(n)
            .or_else(|| engine.list_installed().into_iter().find(|m| m.name == n))
            .unwrap_or_else(|| die(&format!("not installed: {n}")));
        print!("{}", meta.to_text());
        println!("bin_path={}", meta.bin_path());
        println!("entry_count={}", meta.entry_count());
        println!("cas_blobs={blobs} cas_bytes={bytes} orphan_bytes={orphans}");
    } else {
        for meta in engine.list_installed() {
            println!(
                "{} {} {} repo={} grants={} epoch={} bin={}",
                meta.program,
                meta.name,
                meta.version,
                meta.repo,
                meta.grant_words(),
                meta.epoch,
                meta.bin_blake3.to_uri()
            );
        }
        println!("cas_blobs={blobs} cas_bytes={bytes} orphan_bytes={orphans}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["build", key, manifest, out, entries @ ..] if !entries.is_empty() => {
            let m = Manifest::parse(
                &String::from_utf8(read(manifest)).unwrap_or_else(|_| die("manifest is not UTF-8")),
            )
            .unwrap_or_else(|e| die(e.why()));
            let data: Vec<(String, Vec<u8>)> = entries
                .iter()
                .map(|e| {
                    let (name, file) = e.split_once('=').unwrap_or_else(|| die("entries are NAME=FILE"));
                    (name.to_string(), read(file))
                })
                .collect();
            let files: Vec<(&str, &[u8])> = data.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
            let pkg = sex_pkg::build(&m, &files, seed(key)).unwrap_or_else(|e| die(e.why()));
            fs::write(out, &pkg).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            println!("{out}: {} {} ({} files, {} bytes)", m.name, m.version, files.len(), pkg.len());
        }
        ["public", key] => println!("{}", sex_pkg::hex(&sex_pkg::public_key(seed(key)))),
        ["verify", public, pkg] => {
            let k = parse_pubkeys(public);
            let bytes = read(pkg);
            let (layout, key) = sex_pkg::verify(&bytes, &k).unwrap_or_else(|e| die(e.why()));
            print!("{}publisher={}\n", layout.manifest.to_text(), sex_pkg::hex(&key));
            for e in layout.entries {
                println!("  {:?} {} bytes", e.target, e.size);
            }
        }
        ["index", key, dir] => {
            let mut items = Vec::new();
            let mut names: Vec<_> = fs::read_dir(dir)
                .unwrap_or_else(|e| die(&format!("{dir}: {e}")))
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "sexpkg"))
                .collect();
            names.sort();
            let s = seed(key);
            for p in names {
                let bytes = fs::read(&p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
                let (layout, _) = sex_pkg::verify(&bytes, &[sex_pkg::public_key(s)])
                    .unwrap_or_else(|e| die(&format!("{}: {}", p.display(), e.why())));
                let m = layout.manifest;
                let mut item = index::Item {
                    name: m.name,
                    version: m.version,
                    file: p.file_name().unwrap().to_string_lossy().into(),
                    bytes: bytes.len() as u64,
                    sha256: Sha256::digest(&bytes).into(),
                    grants: m.grants,
                    summary: m.summary,
                    ..Default::default()
                };
                page(Path::new(dir), &mut item);
                items.push(item);
            }
            let mut text = String::from("# SexOS store\n");
            for i in &items {
                text.push_str(&index::line(i));
            }
            let dir = Path::new(dir);
            fs::write(dir.join(index::INDEX_FILE), &text).unwrap_or_else(|e| die(&e.to_string()));
            fs::write(
                dir.join(index::SIG_FILE),
                sex_pkg::hex(&index::sign(text.as_bytes(), s)) + "\n",
            )
            .unwrap_or_else(|e| die(&e.to_string()));
            println!("{} packages in {}", items.len(), dir.join(index::INDEX_FILE).display());
        }
        ["scaffold", rest @ ..] => cmd_scaffold(rest),
        ["pack-dir", rest @ ..] => cmd_pack_dir(rest),
        ["catalogue", rest @ ..] => cmd_catalogue(rest),
        ["catalogue-verify", rest @ ..] => cmd_catalogue_verify(rest),
        ["trust-add", store, key_hex] => cmd_trust_add(store, key_hex),
        ["graft", rest @ ..] => cmd_graft(rest),
        ["status", store] => cmd_status(store, None),
        ["status", store, name] => cmd_status(store, Some(name)),
        ["rollback", store, name] => {
            let mut engine = open_engine(store);
            let r = engine.rollback(name).unwrap_or_else(|e| die(&e.to_string()));
            println!("rolled_back {} to {} tx={}", r.name, r.version, r.tx_id);
        }
        ["prune", store, name] => {
            let mut engine = open_engine(store);
            let r = engine.prune(name).unwrap_or_else(|e| die(&e.to_string()));
            println!(
                "pruned {} {} removed_blobs={} freed={} remaining_blobs={} remaining_bytes={} orphan_bytes={}",
                r.name,
                r.version,
                r.gc.removed_blobs,
                r.gc.freed_bytes,
                r.gc.remaining_blobs,
                r.gc.remaining_bytes,
                engine.cas_usage().2
            );
        }
        ["recover", store] => {
            let mut engine = open_engine(store);
            let r = engine.recover_pending().unwrap_or_else(|e| die(&e.to_string()));
            println!(
                "recovered={} cleaned_committed={} corrupt={} failed={} orphan_bytes={}",
                r.recovered,
                r.cleaned_committed,
                r.corrupt.len(),
                r.failed_rollbacks.len(),
                engine.cas_usage().2
            );
            if !r.corrupt.is_empty() || !r.failed_rollbacks.is_empty() {
                exit(1);
            }
        }
        ["gc", store] => {
            let mut engine = open_engine(store);
            let r = engine.gc_orphans().unwrap_or_else(|e| die(&e.to_string()));
            println!(
                "removed_blobs={} freed={} remaining_blobs={} remaining_bytes={}",
                r.removed_blobs, r.freed_bytes, r.remaining_blobs, r.remaining_bytes
            );
        }
        _ => die(
            "usage: sexpkg (build|public|verify|index|scaffold|pack-dir|catalogue|catalogue-verify|trust-add|graft|status|rollback|prune|recover|gc) ...",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::cargo_semver;

    #[test]
    fn cargo_semver_handles_short_and_three_part_versions() {
        assert_eq!(cargo_semver("1").unwrap(), "1.0.0");
        assert_eq!(cargo_semver("1.2").unwrap(), "1.2.0");
        assert_eq!(cargo_semver("1.2.3").unwrap(), "1.2.3");
        assert!(cargo_semver("1.2.3.4").is_err());
        assert!(cargo_semver("1.x").is_err());
    }
}
