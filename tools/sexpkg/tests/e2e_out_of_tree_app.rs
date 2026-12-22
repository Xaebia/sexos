// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end out-of-tree app SDK integration test exercising the real `sexpkg` CLI:
//! scaffold -> compile out-of-tree binary -> sign v1 & v2 -> publish signed catalogue ->
//! trust key -> reject tampered/unsigned/untrusted/downgrade manifests ->
//! graft sibling + widget v1 -> verify dedup & execution metadata ->
//! upgrade widget v1 -> v2 -> rollback -> re-upgrade -> prune widget (zero orphans,
//! sibling & user file intact) -> prune sibling (zero bytes remaining in store).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn sexpkg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sexpkg")
}

fn run_sexpkg(args: &[&str]) -> Output {
    Command::new(sexpkg_bin())
        .args(args)
        .output()
        .expect("spawn sexpkg")
}

fn run_ok(args: &[&str]) -> String {
    let out = run_sexpkg(args);
    assert!(
        out.status.success(),
        "sexpkg {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 stdout")
}

fn run_err(args: &[&str]) -> String {
    let out = run_sexpkg(args);
    assert!(
        !out.status.success(),
        "expected sexpkg {:?} to fail, but succeeded:\nstdout: {}",
        args,
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn dir_bytes(path: &Path) -> (usize, u64) {
    if !path.exists() {
        return (0, 0);
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    for entry in fs::read_dir(path).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            let (f, b) = dir_bytes(&p);
            files += f;
            bytes += b;
        } else if p.is_file() {
            files += 1;
            bytes += fs::metadata(&p).unwrap().len();
        }
    }
    (files, bytes)
}

fn make_temp_root(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("sexpkg-e2e-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn out_of_tree_app_scaffold_sign_graft_upgrade_rollback_and_prune_zero_orphans() {
    let root = make_temp_root("sdk");
    let widget_dir = root.join("src-widget");
    let sibling_dir = root.join("src-sibling");
    let repo_v1 = root.join("repo-v1");
    let repo_v2 = root.join("repo-v2");
    let repo_bad = root.join("repo-bad");
    let store = root.join("store");
    let untrusted_store = root.join("store-untrusted");
    for d in [&repo_v1, &repo_v2, &repo_bad, &store, &untrusted_store] {
        fs::create_dir_all(d).unwrap();
    }

    // 1. Scaffold out-of-tree apps (`widget` + `sibling`) with icon, permissions, and shared asset.
    run_ok(&[
        "scaffold",
        widget_dir.to_str().unwrap(),
        "widget",
        "--version",
        "1.0",
        "--grant",
        "network",
        "--summary",
        "Third-party widget app",
    ]);
    run_ok(&[
        "scaffold",
        sibling_dir.to_str().unwrap(),
        "sibling",
        "--version",
        "1.0",
        "--summary",
        "Sibling app sharing asset",
    ]);

    let shared_payload = b"SHARED-RUNTIME-LUT-DATA-0123456789ABCDEF";
    fs::write(widget_dir.join("data/shared.lut"), shared_payload).unwrap();
    fs::write(sibling_dir.join("data/shared.lut"), shared_payload).unwrap();

    // Verify generated PNG icon magic header.
    let icon_bytes = fs::read(widget_dir.join("icons/widget.png")).unwrap();
    assert!(icon_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 2. Compile real out-of-tree executables with rustc (proving real build-to-package flow).
    let widget_bin_v1 = root.join("widget-v1-bin");
    let widget_bin_v2 = root.join("widget-v2-bin");
    let sibling_bin = root.join("sibling-bin");
    for (src, out_bin) in [
        (widget_dir.join("src/main.rs"), &widget_bin_v1),
        (sibling_dir.join("src/main.rs"), &sibling_bin),
    ] {
        let status = Command::new("rustc")
            .args([
                src.to_str().unwrap(),
                "-O",
                "-o",
                out_bin.to_str().unwrap(),
            ])
            .status()
            .expect("rustc compile out-of-tree app");
        assert!(status.success(), "rustc failed on {}", src.display());
    }

    // 3. Sign widget v1 & sibling v1 with test key and emit signed catalogue (epoch 1).
    let pubkey = run_ok(&["public", "test"]).trim().to_string();
    assert_eq!(pubkey.len(), 64);

    let widget_v1_pkg = repo_v1.join("widget-1.0.sexpkg");
    let sibling_v1_pkg = repo_v1.join("sibling-1.0.sexpkg");
    run_ok(&[
        "pack-dir",
        "test",
        widget_dir.to_str().unwrap(),
        widget_v1_pkg.to_str().unwrap(),
        "--bin",
        widget_bin_v1.to_str().unwrap(),
    ]);
    run_ok(&[
        "pack-dir",
        "test",
        sibling_dir.to_str().unwrap(),
        sibling_v1_pkg.to_str().unwrap(),
        "--bin",
        sibling_bin.to_str().unwrap(),
    ]);
    // Copy widget icon into repo for catalogue asset verification.
    fs::create_dir_all(repo_v1.join("icons")).unwrap();
    fs::copy(widget_dir.join("icons/widget.png"), repo_v1.join("icons/widget.png")).unwrap();
    fs::copy(widget_dir.join("widget.store"), repo_v1.join("widget.store")).unwrap();
    run_ok(&["catalogue", "test", repo_v1.to_str().unwrap(), "friends", "1"]);
    let verify_out = run_ok(&[
        "catalogue-verify",
        &pubkey,
        repo_v1.to_str().unwrap(),
        "--repo",
        "friends",
        "--min-epoch",
        "1",
    ]);
    assert!(verify_out.contains("ok repo=friends epoch=1 entries=2"));

    // 4. Negative security checks BEFORE grafting anything: untrusted, unsigned, tampered!
    run_err(&["graft", untrusted_store.to_str().unwrap(), repo_v1.to_str().unwrap(), "widget"]);
    assert_eq!(dir_bytes(&untrusted_store.join("cas")), (0, 0));

    run_ok(&["trust-add", store.to_str().unwrap(), &pubkey]);

    // Unsigned catalogue rejected.
    fs::copy(repo_v1.join("catalogue.txt"), repo_bad.join("catalogue.txt")).unwrap();
    fs::write(repo_bad.join("catalogue.sig"), "").unwrap();
    fs::copy(&widget_v1_pkg, repo_bad.join("widget-1.0.sexpkg")).unwrap();
    let err_unsigned = run_err(&["graft", store.to_str().unwrap(), repo_bad.to_str().unwrap(), "widget"]);
    assert!(err_unsigned.contains("unsigned"), "unexpected err: {err_unsigned}");
    assert_eq!(dir_bytes(&store.join("cas")), (0, 0));

    // Tampered catalogue rejected.
    let mut bad_cat = fs::read_to_string(repo_v1.join("catalogue.txt")).unwrap();
    bad_cat = bad_cat.replace("Third-party widget app", "Tampered widget app");
    fs::write(repo_bad.join("catalogue.txt"), bad_cat).unwrap();
    fs::copy(repo_v1.join("catalogue.sig"), repo_bad.join("catalogue.sig")).unwrap();
    let err_tampered = run_err(&["graft", store.to_str().unwrap(), repo_bad.to_str().unwrap(), "widget"]);
    assert!(err_tampered.contains("invalid") || err_tampered.contains("tampered"), "unexpected err: {err_tampered}");
    assert_eq!(dir_bytes(&store.join("cas")), (0, 0));

    // Tampered .sexpkg archive rejected before extract.
    fs::copy(repo_v1.join("catalogue.txt"), repo_bad.join("catalogue.txt")).unwrap();
    fs::copy(repo_v1.join("catalogue.sig"), repo_bad.join("catalogue.sig")).unwrap();
    fs::create_dir_all(repo_bad.join("icons")).unwrap();
    fs::copy(repo_v1.join("icons/widget.png"), repo_bad.join("icons/widget.png")).unwrap();
    let mut bad_pkg = fs::read(&widget_v1_pkg).unwrap();
    let last = bad_pkg.len() - 1;
    bad_pkg[last] ^= 0xAA;
    fs::write(repo_bad.join("widget-1.0.sexpkg"), bad_pkg).unwrap();
    let err_pkg = run_err(&["graft", store.to_str().unwrap(), repo_bad.to_str().unwrap(), "widget"]);
    assert!(err_pkg.contains("SHA-256"), "unexpected err: {err_pkg}");
    assert_eq!(dir_bytes(&store.join("cas")), (0, 0));

    // 5. Graft sibling v1 and widget v1 into /store; verify dedup & real execution metadata.
    run_ok(&["graft", store.to_str().unwrap(), repo_v1.to_str().unwrap(), "sibling"]);
    let graft_w1 = run_ok(&["graft", store.to_str().unwrap(), repo_v1.to_str().unwrap(), "widget"]);
    assert!(graft_w1.contains("install widget 1.0"));
    let dedup_reused: usize = graft_w1
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("dedup_reused="))
        .and_then(|v| v.parse().ok())
        .expect("dedup_reused token");
    assert!(
        dedup_reused >= 1,
        "expected shared.lut (and icon) dedup, got: {graft_w1}"
    );
    assert!(graft_w1.contains("orphan_bytes=0"));

    // Verify grafted executable actually runs and prints v1 banner!
    let exec_v1 = Command::new(store.join("bin/widget"))
        .output()
        .expect("execute grafted widget v1");
    assert!(exec_v1.status.success());
    assert!(String::from_utf8_lossy(&exec_v1.stdout).contains("widget 1.0 ready"));

    let st_v1 = run_ok(&["status", store.to_str().unwrap(), "widget"]);
    assert!(st_v1.contains("version=1.0"));
    assert!(st_v1.contains("repo=friends"));
    assert!(st_v1.contains("grants=network"));
    assert!(st_v1.contains("pkg_blake3=hash://blake3:"));
    assert!(st_v1.contains("bin_blake3=hash://blake3:"));
    assert!(st_v1.contains("icon_uri=hash://blake3:"));
    assert!(st_v1.contains("orphan_bytes=0"));

    // Save a user-created file inside widget's data folder; must survive upgrade & prune.
    fs::write(store.join("data/widget/user-notes.txt"), b"user data survives").unwrap();

    // 6. Build, sign, and publish widget v2.0 (catalogue epoch 2), upgrade v1 -> v2!
    fs::write(
        widget_dir.join("manifest.txt"),
        "name=widget\nversion=2.0\nprogram=widget\nsummary=Third-party widget v2\nlicense=GPL-3.0-only\ngrant=network\n",
    )
    .unwrap();
    fs::write(
        widget_dir.join("src/main.rs"),
        "// SPDX-License-Identifier: GPL-3.0-only\nfn main() { println!(\"widget 2.0 upgraded\"); }\n",
    )
    .unwrap();
    fs::write(widget_dir.join("data/v2-only.txt"), b"only in v2").unwrap();
    let status = Command::new("rustc")
        .args([
            widget_dir.join("src/main.rs").to_str().unwrap(),
            "-O",
            "-o",
            widget_bin_v2.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let widget_v2_pkg = repo_v2.join("widget-2.0.sexpkg");
    run_ok(&[
        "pack-dir",
        "test",
        widget_dir.to_str().unwrap(),
        widget_v2_pkg.to_str().unwrap(),
        "--bin",
        widget_bin_v2.to_str().unwrap(),
    ]);
    fs::create_dir_all(repo_v2.join("icons")).unwrap();
    fs::copy(widget_dir.join("icons/widget.png"), repo_v2.join("icons/widget.png")).unwrap();
    fs::copy(widget_dir.join("widget.store"), repo_v2.join("widget.store")).unwrap();
    run_ok(&["catalogue", "test", repo_v2.to_str().unwrap(), "friends", "2"]);

    let graft_w2 = run_ok(&["graft", store.to_str().unwrap(), repo_v2.to_str().unwrap(), "widget"]);
    assert!(graft_w2.contains("upgrade widget 2.0"));
    assert!(graft_w2.contains("orphan_bytes=0"));

    // Verify v2 runs and execution metadata updated cleanly.
    let exec_v2 = Command::new(store.join("bin/widget")).output().unwrap();
    assert!(String::from_utf8_lossy(&exec_v2.stdout).contains("widget 2.0 upgraded"));
    let st_v2 = run_ok(&["status", store.to_str().unwrap(), "widget"]);
    assert!(st_v2.contains("version=2.0"));
    assert!(st_v2.contains("epoch=2"));
    assert!(st_v2.contains("orphan_bytes=0"));

    // Epoch downgrade (replaying repo_v1 at epoch 1 after epoch 2) MUST be rejected!
    let err_epoch = run_err(&["graft", store.to_str().unwrap(), repo_v1.to_str().unwrap(), "widget"]);
    assert!(err_epoch.contains("epoch downgrade"), "unexpected err: {err_epoch}");

    // Rollback v2 -> v1 and back v1 -> v2.
    run_ok(&["rollback", store.to_str().unwrap(), "widget"]);
    let exec_rb = Command::new(store.join("bin/widget")).output().unwrap();
    assert!(String::from_utf8_lossy(&exec_rb.stdout).contains("widget 1.0 ready"));
    run_ok(&["rollback", store.to_str().unwrap(), "widget"]);
    let exec_fwd = Command::new(store.join("bin/widget")).output().unwrap();
    assert!(String::from_utf8_lossy(&exec_fwd.stdout).contains("widget 2.0 upgraded"));

    // 7. Prune widget: sibling app, shared CAS blob, and user-notes.txt stay untouched; zero orphan bytes!
    let prune_w = run_ok(&["prune", store.to_str().unwrap(), "widget"]);
    assert!(prune_w.contains("pruned widget 2.0"));
    assert!(prune_w.contains("orphan_bytes=0"));
    assert!(!store.join("bin/widget").exists());
    assert!(!store.join("registry/widget").exists());
    assert!(!store.join("data/widget/v2-only.txt").exists());
    assert_eq!(fs::read(store.join("data/widget/user-notes.txt")).unwrap(), b"user data survives");
    assert!(store.join("bin/sibling").exists());
    assert_eq!(fs::read(store.join("data/sibling/shared.lut")).unwrap(), shared_payload);

    // 8. Prune sibling: zero CAS blobs, zero bytes, zero registry files, zero pending WAL files!
    let prune_s = run_ok(&["prune", store.to_str().unwrap(), "sibling"]);
    assert!(prune_s.contains("remaining_blobs=0 remaining_bytes=0 orphan_bytes=0"));
    assert_eq!(dir_bytes(&store.join("cas")), (0, 0));
    assert_eq!(dir_bytes(&store.join("bin")), (0, 0));
    assert_eq!(dir_bytes(&store.join("registry")), (0, 0));
    if store.join("journal").exists() {
        for e in fs::read_dir(store.join("journal")).unwrap() {
            let name = e.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.ends_with(".wal"), "leftover WAL file: {name}");
        }
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn scaffold_three_part_semver_is_valid_for_cargo() {
    let root = make_temp_root("semver");
    let app_dir = root.join("tri");
    run_ok(&[
        "scaffold",
        app_dir.to_str().unwrap(),
        "tri",
        "--version",
        "1.2.3",
    ]);
    let toml = fs::read_to_string(app_dir.join("Cargo.toml")).unwrap();
    assert!(toml.contains("version = \"1.2.3\""), "bad Cargo.toml:\n{toml}");
    assert!(!toml.contains("1.2.3.0"));
    let meta = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
            app_dir.join("Cargo.toml").to_str().unwrap(),
        ])
        .output()
        .expect("cargo metadata");
    assert!(
        meta.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&meta.stderr)
    );
    let _ = fs::remove_dir_all(&root);
}
