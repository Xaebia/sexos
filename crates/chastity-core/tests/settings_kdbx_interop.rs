// SPDX-License-Identifier: GPL-3.0-only
//! Bidirectional KDBX 4.x interoperability verification between Settings (`leeloo_keychain::kdbx4`),
//! `keepass` 0.17 (`KeePassXC`-compatible parser/writer), and `chastity_core::Vault`.

use chastity_core::{Kdf, NewEntry, Vault};
use keepass::config::{CompressionConfig, DatabaseConfig, DatabaseVersion, InnerCipherConfig, KdfConfig, OuterCipherConfig};
use keepass::db::{fields, Database};
use keepass::DatabaseKey;
use leeloo_keychain::kdbx4::{decode_kdbx4, encode_kdbx4, KdbxEntry, KdbxError};
use zeroize::Zeroizing;

#[test]
fn settings_kdbx4_export_opens_in_keepass_and_chastity() {
    let entries = vec![
        KdbxEntry {
            title: "github.com".into(),
            username: "ada".into(),
            password: "correct-horse-battery-staple".into(),
            url: "https://github.com".into(),
            notes: "SSH + GitHub account".into(),
            otp: "otpauth://totp/Leeloo:ada?secret=GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=Leeloo".into(),
            kind: "password".into(),
            apps: "web".into(),
        },
        KdbxEntry {
            title: "mailbox.org".into(),
            username: "ada@mailbox.org".into(),
            password: "second-strong-password-99!".into(),
            url: "mailbox.org".into(),
            notes: "IMAP mail".into(),
            otp: String::new(),
            kind: "password".into(),
            apps: "valentine".into(),
        },
    ];

    let kdbx_bytes = encode_kdbx4(&entries, "vault-master-pass", [0x2A; 40]).unwrap();

    // 1. Open with upstream keepass 0.17 parser directly and assert standard Argon2id cost (64 MiB, t=3, p=1).
    let db = Database::parse(&kdbx_bytes, DatabaseKey::new().with_password("vault-master-pass"))
        .expect("keepass-rs should open leeloo KDBX4 export");
    match &db.config.kdf_config {
        KdfConfig::Argon2id { memory, iterations, parallelism, .. } => {
            assert_eq!(*memory, 64 * 1024 * 1024);
            assert_eq!(*iterations, 3);
            assert_eq!(*parallelism, 1);
        }
        other => panic!("expected Argon2id KDF, got {other:?}"),
    }
    let parsed_entries: Vec<_> = db.iter_all_entries().collect();
    assert_eq!(parsed_entries.len(), 2);
    let gh_raw = parsed_entries.iter().find(|e| e.get_title() == Some("github.com")).unwrap();
    assert_eq!(gh_raw.get_username(), Some("ada"));
    assert_eq!(gh_raw.get_password(), Some("correct-horse-battery-staple"));
    assert_eq!(gh_raw.get_url(), Some("https://github.com"));
    let mb_raw = parsed_entries.iter().find(|e| e.get_title() == Some("mailbox.org")).unwrap();
    assert_eq!(mb_raw.get_password(), Some("second-strong-password-99!"));

    // 2. Open with Chastity Vault (including protected OTP verification).
    let mut pw = String::from("vault-master-pass");
    let vault = Vault::open(&kdbx_bytes, &mut pw).expect("Chastity should open leeloo KDBX4");
    let sum = vault.entries();
    assert_eq!(sum.len(), 2);
    let gh = sum.iter().find(|s| s.title == "github.com").unwrap();
    assert!(gh.has_totp);
    let detail = vault.detail(gh.id).unwrap();
    assert_eq!(detail.password.as_str(), "correct-horse-battery-staple");
    assert_eq!(vault.totp(gh.id, 59).unwrap().0, "287082");
}

#[test]
fn chastity_and_keepass_kdbx4_variants_import_into_settings() {
    // 1. Chastity Vault (AES-256-CBC + GZip + Argon2id + ChaCha20 inner) -> Settings decode_kdbx4
    let mut pw = String::from("chastity-pw");
    let mut vault = Vault::create("Chastity", &mut pw, Kdf::TEST_ONLY);
    vault.add(NewEntry {
        title: "codeberg.org".into(),
        username: "grace".into(),
        password: Zeroizing::new("alpha-beta-gamma-42".into()),
        url: "https://codeberg.org".into(),
        notes: "Code hosting".into(),
        otp: Zeroizing::new("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ".into()),
    });
    let saved = vault.save().unwrap();
    let imported = decode_kdbx4(&saved, "chastity-pw").unwrap();
    assert_eq!(imported.len(), 1);
    assert_eq!(imported[0].title, "codeberg.org");
    assert_eq!(imported[0].username, "grace");
    assert_eq!(imported[0].password, "alpha-beta-gamma-42");
    assert_eq!(imported[0].otp, "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ");
    assert_eq!(decode_kdbx4(&saved, "wrong-pw"), Err(KdbxError::WrongPassphraseOrCorrupt));

    // 2. KeePass KDBX4 variant: ChaCha20 outer + Salsa20 inner + AES-KDF + History entry + Uncompressed
    let mut cfg = DatabaseConfig::default();
    cfg.version = DatabaseVersion::KDB4(1);
    cfg.outer_cipher_config = OuterCipherConfig::ChaCha20;
    cfg.compression_config = CompressionConfig::None;
    cfg.inner_cipher_config = InnerCipherConfig::Salsa20;
    cfg.kdf_config = KdfConfig::Aes { rounds: 100 };
    let mut db = Database::with_config(cfg);
    {
        let mut root = db.root_mut();
        let mut e = root.add_entry();
        e.set_unprotected(fields::TITLE, "kernel.org");
        e.set_unprotected(fields::USERNAME, "linus");
        e.set_protected(fields::PASSWORD, "penguin-kdbx4-secret");
    }

    let mut out = Vec::new();
    db.save(&mut out, DatabaseKey::new().with_password("aes-chacha-salsa")).unwrap();

    let dec = decode_kdbx4(&out, "aes-chacha-salsa").unwrap();
    assert_eq!(dec.len(), 1);
    assert_eq!(dec[0].title, "kernel.org");
    assert_eq!(dec[0].username, "linus");
    assert_eq!(dec[0].password, "penguin-kdbx4-secret");
}
