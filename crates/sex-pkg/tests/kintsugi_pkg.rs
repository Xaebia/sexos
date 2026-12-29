// SPDX-License-Identifier: GPL-3.0-only
use sex_pkg::blake3_cas::blake3;
use sex_pkg::catalogue::{sign_catalogue_ed25519, CatalogueManifest, TrustPolicy};
use sex_pkg::journal::{
    BackendError, InstalledMeta, JournalRecord, StoreBackend, StoreEngine, StoreError, TxKind,
    TxState,
};
use sex_pkg::lockfile_audit::LicensePolicy;
use sex_pkg::{build, Manifest, Version};
use std::collections::BTreeMap;

#[derive(Default)]
struct MemBackend {
    files: BTreeMap<String, Vec<u8>>,
}

impl StoreBackend for MemBackend {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }
    fn write_atomic(&mut self, path: &str, bytes: &[u8]) -> Result<(), BackendError> {
        self.files.insert(path.to_string(), bytes.to_vec());
        Ok(())
    }
    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        self.files.remove(path);
        Ok(())
    }
    fn exists(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        Ok(self
            .files
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }
}

#[test]
fn manifest_and_catalogue_reject_control_injection_and_bad_duplicates() {
    let mut m = Manifest::new("demo", "1.0.0");
    m.summary = "ok\ngrant=network".to_string();
    m.license = "MIT\nprogram=evil".to_string();
    let txt = m.to_text();
    assert!(!txt.contains("\ngrant=network"));
    assert!(!txt.contains("\nprogram=evil"));

    // Invalid epoch/publisher followed by a valid duplicate must fail closed.
    let bad_epoch = "repo=main\nepoch=notanumber\nepoch=5\npublisher=0000000000000000000000000000000000000000000000000000000000000000\n";
    assert!(CatalogueManifest::parse(bad_epoch).is_err());
    let bad_pub = "repo=main\nepoch=5\npublisher=zzzz\npublisher=0000000000000000000000000000000000000000000000000000000000000000\n";
    assert!(CatalogueManifest::parse(bad_pub).is_err());
}

#[test]
fn installed_meta_and_wal_roundtrip_equals_in_data_path() {
    let d = blake3(b"payload");
    let mut data_files = BTreeMap::new();
    data_files.insert("sub/a=b=c.dat".to_string(), d);
    let meta = InstalledMeta {
        name: "eqpkg".into(),
        program: "eqpkg".into(),
        version: Version::parse("1.0.0").unwrap(),
        repo: "main".into(),
        publisher: [1u8; 32],
        grants: 0,
        license: "MIT".into(),
        summary: "eq".into(),
        icon_uri: None,
        pkg_blake3: d,
        bin_blake3: d,
        data_files,
        depends: Vec::new(),
        epoch: 1,
    };
    let parsed = InstalledMeta::parse(&meta.to_text()).expect("meta with '=' must parse");
    assert_eq!(parsed.data_files.get("sub/a=b=c.dat"), Some(&d));

    let wal = JournalRecord {
        tx_id: 7,
        kind: TxKind::Install,
        state: TxState::Prepared,
        program: "eqpkg".into(),
        name: "eqpkg".into(),
        touched_paths: vec!["data/eqpkg/sub/a=b=c.dat".into()],
        backup_files: vec![("data/eqpkg/sub/a=b=c.dat".into(), d)],
        added_blobs: vec![d],
    };
    let dec = JournalRecord::decode(7, &wal.encode()).expect("wal with '=' must decode");
    assert_eq!(dec.backup_files, wal.backup_files);
}

#[test]
fn store_rejects_unmanaged_data_invalid_repo_and_missing_expected_repo() {
    let mut backend = MemBackend::default();
    backend
        .write_atomic("data/demo/user.cfg", b"do-not-clobber")
        .unwrap();
    let mut store = StoreEngine::new(backend);

    let m = Manifest::new("demo", "1.0.0");
    let pkg = build(&m, &[("bin/demo", b"BIN"), ("data/user.cfg", b"PKG")], [2u8; 32]).unwrap();
    let layout = sex_pkg::layout(pkg.len() as u64, |off, buf| -> Result<(), ()> {
        let s = off as usize;
        buf.copy_from_slice(&pkg[s..s + buf.len()]);
        Ok(())
    })
    .unwrap();
    let d = blake3(&pkg);

    // Invalid repo traversal name rejected.
    assert!(store
        .install_verified_layout(
            "../trust",
            1,
            &layout.manifest,
            &layout.entries,
            &pkg,
            d,
            [2u8; 32],
            None,
            &[],
            false,
            true,
        )
        .is_err());

    // Unmanaged existing data file returns AlreadyClaimed and stays intact.
    let err = store
        .install_verified_layout(
            "main",
            1,
            &layout.manifest,
            &layout.entries,
            &pkg,
            d,
            [2u8; 32],
            None,
            &[],
            false,
            true,
        )
        .unwrap_err();
    assert!(matches!(err, StoreError::AlreadyClaimed { .. }));
    assert_eq!(
        store.backend().read("data/demo/user.cfg").unwrap(),
        b"do-not-clobber"
    );

    // verify_and_record_catalogue requires expected_repo.
    let seed = [9u8; 32];
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    let mut pub_hex = String::new();
    for b in kp.pk.as_ref() {
        pub_hex.push_str(&format!("{b:02x}"));
    }
    let cat = format!("repo=main\nepoch=1\npublisher={pub_hex}\n");
    let sig = sign_catalogue_ed25519(cat.as_bytes(), seed);
    let pk: [u8; 32] = kp.pk.as_ref().try_into().unwrap();
    let policy = TrustPolicy::ed25519(pk, 0);
    assert!(store
        .verify_and_record_catalogue(cat.as_bytes(), sig.as_bytes(), policy)
        .is_err());
}

#[test]
fn gc_orphans_fails_closed_on_corrupt_meta_and_wal() {
    let mut store = StoreEngine::new(MemBackend::default());
    let d = blake3(b"live-blob");
    let cas_key = format!("cas/{}", d.to_hex());
    store
        .backend_mut()
        .write_atomic(&cas_key, b"live-blob")
        .unwrap();
    store
        .backend_mut()
        .write_atomic("registry/bad/meta.txt", b"not-valid-meta\n")
        .unwrap();
    assert!(store.gc_orphans().is_err());
    assert!(
        store.backend().exists(&cas_key),
        "GC must not wipe CAS on corrupt meta"
    );

    // Bad WAL stem is flagged corrupt and blocks GC.
    let _ = store.backend_mut().remove("registry/bad/meta.txt");
    store
        .backend_mut()
        .write_atomic("journal/notnum.wal", b"garbage")
        .unwrap();
    let rep = store.recover_pending().unwrap();
    assert!(!rep.corrupt.is_empty());
    assert!(
        store.backend().exists(&cas_key),
        "recover_pending must not GC when corrupt WALs exist"
    );
    // Non-canonical WAL stem ("01.wal") is also rejected as corrupt.
    let _ = store.backend_mut().remove("journal/notnum.wal");
    let wal1 = JournalRecord {
        tx_id: 1,
        kind: TxKind::Install,
        state: TxState::Prepared,
        program: "demo".into(),
        name: "demo".into(),
        touched_paths: Vec::new(),
        backup_files: Vec::new(),
        added_blobs: Vec::new(),
    };
    store
        .backend_mut()
        .write_atomic("journal/01.wal", &wal1.encode())
        .unwrap();
    assert!(store.gc_orphans().is_err());
    let rep2 = store.recover_pending().unwrap();
    assert!(!rep2.corrupt.is_empty());
}

#[test]
fn spdx_blocks_deep_nesting_unbalanced_and_trailing_or() {
    let policy = LicensePolicy::default_permissive();
    assert!(policy.is_allowed("MIT OR GPL-3.0-only"));
    assert!(!policy.is_allowed("()"));
    assert!(!policy.is_allowed("MIT OR"));
    assert!(!policy.is_allowed("MIT OR ()"));
    assert!(!policy.is_allowed("MIT OR (GPL-3.0-only AND)"));
    assert!(!policy.is_allowed("MIT /"));
    assert!(!policy.is_allowed("MIT AND"));
    assert!(!policy.is_allowed("MIT OR (GPL-3.0-only"));
    let deep = format!("{}MIT{}", "(".repeat(20), ")".repeat(20));
    assert!(!policy.is_allowed(&deep));
}
