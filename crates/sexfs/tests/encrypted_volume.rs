// SPDX-License-Identifier: GPL-3.0-only
#![cfg(feature = "crypt")]

use leeloo_keychain::volume_vault::{VaultError, VolumeVault};
use sex_crypt::{Cost, EntropySource, Error as CryptError};
use sexfs::crypt::{
    check_volume_caller, detect_volume_kind, migrate_unencrypted_to_encrypted, mount_store_coexist,
    EncryptedVolume, StoreVolume, VolumeKind,
};
use sexfs::{Device, Error, Fs, Memory, Slot, BLOCK};
use shibari::Owner;

#[derive(Clone)]
struct RamDisk {
    blocks: Vec<[u8; BLOCK]>,
}

impl RamDisk {
    fn new(count: usize) -> Self {
        Self {
            blocks: vec![[0u8; BLOCK]; count],
        }
    }
}

impl Device for RamDisk {
    fn blocks(&self) -> u64 {
        self.blocks.len() as u64
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        *out = *self.blocks.get(block as usize).ok_or(())?;
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        let slot = self.blocks.get_mut(block as usize).ok_or(())?;
        *slot = *data;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }
}

fn memory(blocks: u64) -> Memory<'static> {
    let words = (blocks as usize).div_ceil(64) + 1;
    Memory {
        cache: vec![[0u8; BLOCK]; 64].leak(),
        slots: vec![Slot::EMPTY; 64].leak(),
        used: vec![0u64; words].leak(),
        pending: vec![0u64; words].leak(),
        scratch: Box::leak(Box::new([0u8; BLOCK])),
    }
}

struct TestEntropy(u8);
impl EntropySource for TestEntropy {
    fn fill_entropy(&mut self, out: &mut [u8]) -> Result<(), CryptError> {
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.0.wrapping_add((i as u8).wrapping_mul(13)).wrapping_add(3);
        }
        self.0 = self.0.wrapping_add(41);
        Ok(())
    }
}

#[test]
fn passkey_encrypted_volume_binds_to_shibari_and_refuses_wrong_key() {
    let mut vault = VolumeVault::new(0x1234_5678_9ABC_DEF0, 8);
    let mut rng = TestEntropy(9);
    let owner = Owner(11);
    let disk = RamDisk::new(1024);

    assert_eq!(check_volume_caller(0, true), Err(Error::PermissionDenied));
    assert_eq!(check_volume_caller(11, false), Err(Error::PermissionDenied));

    let mut vol = EncryptedVolume::format_encrypted(
        disk,
        b"my-passkey-prf-secret",
        Cost {
            memory_kib: 64,
            passes: 1,
            lanes: 1,
        },
        &mut rng,
        &mut vault,
        11,
        owner,
        "sexfs:/store",
        memory(1023),
    )
    .unwrap();
    assert_eq!(vault.active_count(), 1);

    let id = vol.fs.create(b"/secret.txt", 100).unwrap();
    vol.fs.write(id, 0, b"confidential-user-data", 100).unwrap();
    let knot = vol.knot;

    // Locking commits, wipes XTS, and unties the master key from Shibari.
    let disk_after = vol.lock(&mut vault, 11).unwrap();
    assert_eq!(vault.active_count(), 0);
    assert_eq!(
        vault.with_volume_key(11, owner, knot, |_| ()),
        Err(VaultError::Locked)
    );

    // Raw disk does not contain plaintext anywhere.
    assert!(
        !disk_after
            .blocks
            .iter()
            .any(|b| b.windows(12).any(|w| w == b"confidential")),
        "plaintext leaked to raw blocks"
    );

    // Wrong passkey returns explicit PermissionDenied and refuses mount.
    let wrong = EncryptedVolume::unlock_and_mount(
        disk_after.clone(),
        b"wrong-passkey",
        &mut vault,
        11,
        owner,
        "sexfs:/store",
        memory(1023),
    );
    assert!(matches!(wrong, Err(Error::PermissionDenied)));
    assert_eq!(vault.active_count(), 0);

    // Correct passkey unlocks via Shibari and recovers data.
    let mut reopened = EncryptedVolume::unlock_and_mount(
        disk_after,
        b"my-passkey-prf-secret",
        &mut vault,
        11,
        owner,
        "sexfs:/store",
        memory(1023),
    )
    .unwrap();
    assert_eq!(vault.active_count(), 1);
    let st = reopened.fs.open(b"/secret.txt").unwrap();
    let mut buf = vec![0u8; st.size as usize];
    let n = reopened.fs.read(st.id, 0, &mut buf).unwrap();
    assert_eq!(&buf[..n], b"confidential-user-data");
}

#[test]
fn upgraded_unencrypted_store_coexists_and_migrates_without_wiping_user_data() {
    let mut vault = VolumeVault::new(0xCAFE_BABE_1122_3344, 8);
    let mut rng = TestEntropy(17);
    let owner = Owner(11);

    // Upgraded-machine fixture: unencrypted /store with existing settings, login, and Tether pairing.
    let mut legacy_disk = RamDisk::new(1024);
    {
        let mut legacy_fs = Fs::format(legacy_disk.clone(), memory(1024)).unwrap();
        legacy_fs.mkdir(b"/system", 1).unwrap();
        legacy_fs.mkdir(b"/system/accounts", 1).unwrap();
        legacy_fs.mkdir(b"/data", 1).unwrap();
        let s = legacy_fs.create(b"/system/settings.toml", 1).unwrap();
        legacy_fs
            .write(s, 0, b"[session]\nsetup_done = true\n", 1)
            .unwrap();
        let p = legacy_fs.create(b"/system/password", 1).unwrap();
        legacy_fs
            .write(p, 0, b"argon2id$m=2048,t=4,p=1$salt$hash", 1)
            .unwrap();
        let t = legacy_fs.create(b"/data/tether.conf", 1).unwrap();
        legacy_fs
            .write(t, 0, b"host=andreas-mac.local\npubkey=ed25519:abc\n", 1)
            .unwrap();
        legacy_fs.commit().unwrap();
        legacy_disk = legacy_fs.into_parts().0;
    }

    assert_eq!(
        detect_volume_kind(&mut legacy_disk.clone()).unwrap(),
        VolumeKind::UnencryptedLegacySexfs
    );

    // Coexistence mount succeeds WITHOUT passkey and NEVER wipes settings, login, or Tether!
    let coexisted = mount_store_coexist(
        legacy_disk.clone(),
        None,
        &mut vault,
        11,
        owner,
        "sexfs:/store",
        memory(1024),
    )
    .unwrap();
    let mut legacy_fs = match coexisted {
        StoreVolume::LegacyUnencrypted(fs) => fs,
        StoreVolume::Encrypted(_) => panic!("expected legacy unencrypted volume"),
    };
    let mut out = [0u8; 128];
    let st_tether = legacy_fs.open(b"/data/tether.conf").unwrap();
    let n = legacy_fs.read(st_tether.id, 0, &mut out).unwrap();
    assert_eq!(
        &out[..n],
        b"host=andreas-mac.local\npubkey=ed25519:abc\n"
    );

    // Non-destructive migration into a new passkey-encrypted volume preserves every file.
    let enc_disk = RamDisk::new(1024);
    let migrated = migrate_unencrypted_to_encrypted(
        &mut legacy_fs,
        enc_disk,
        b"upgraded-user-passkey",
        Cost {
            memory_kib: 64,
            passes: 1,
            lanes: 1,
        },
        &mut rng,
        &mut vault,
        11,
        owner,
        "sexfs:/store-enc",
        memory(1023),
    )
    .unwrap();
    let sealed_disk = migrated.lock(&mut vault, 11).unwrap();
    assert_eq!(
        detect_volume_kind(&mut sealed_disk.clone()).unwrap(),
        VolumeKind::EncryptedSexCrypt
    );

    // Encrypted store refuses mount without passkey, then mounts and preserves all migrated files.
    assert!(matches!(
        mount_store_coexist(
            sealed_disk.clone(),
            None,
            &mut vault,
            11,
            owner,
            "sexfs:/store-enc",
            memory(1023),
        ),
        Err(Error::PermissionDenied)
    ));
    let reopened = match mount_store_coexist(
        sealed_disk,
        Some(b"upgraded-user-passkey"),
        &mut vault,
        11,
        owner,
        "sexfs:/store-enc",
        memory(1023),
    )
    .unwrap()
    {
        StoreVolume::Encrypted(v) => v,
        StoreVolume::LegacyUnencrypted(_) => panic!("expected encrypted volume"),
    };
    let mut fs = reopened.fs;
    let st_settings = fs.open(b"/system/settings.toml").unwrap();
    let n = fs.read(st_settings.id, 0, &mut out).unwrap();
    assert_eq!(&out[..n], b"[session]\nsetup_done = true\n");
    let st_tether2 = fs.open(b"/data/tether.conf").unwrap();
    let n = fs.read(st_tether2.id, 0, &mut out).unwrap();
    assert_eq!(
        &out[..n],
        b"host=andreas-mac.local\npubkey=ed25519:abc\n"
    );
}
