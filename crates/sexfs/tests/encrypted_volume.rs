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

#[test]
fn upgraded_unencrypted_store_byte_identical_after_boot_mount_and_settings_change() {
    let mut vault = VolumeVault::new(0xAAAA_BBBB_CCCC_DDDD, 4);
    let owner = Owner(11);

    // Simulate an existing upgraded machine's unencrypted sexfs /store volume.
    let mut store_disk = RamDisk::new(1024);
    {
        let mut fs = Fs::format(store_disk, memory(1024)).unwrap();
        fs.mkdir(b"/store", 1).unwrap();
        fs.mkdir(b"/home", 1).unwrap();
        let f1 = fs.create(b"/store/user-photo.bin", 1).unwrap();
        fs.write(f1, 0, &[0x5Au8; 6000], 1).unwrap();
        let f2 = fs.create(b"/home/notes.txt", 1).unwrap();
        fs.write(f2, 0, b"upgraded user notes stay untouched\n", 1).unwrap();
        fs.commit().unwrap();
        store_disk = fs.into_parts().0;
    }
    let baseline_blocks = store_disk.blocks.clone();

    // Boot + mount via coexist path WITHOUT auto-converting, re-keying, or mutating any sector,
    // alongside an unrelated settings change on the separate system settings state.
    let mut settings_toml = b"language = \"en\"\nhour24 = 0\n".to_vec();
    for boot_cycle in 0..2 {
        assert!(settings_toml.starts_with(b"language = \"en\""));
        assert_eq!(
            detect_volume_kind(&mut store_disk).unwrap(),
            VolumeKind::UnencryptedLegacySexfs
        );
        let coexisted = mount_store_coexist(
            store_disk,
            None,
            &mut vault,
            11,
            owner,
            "sexfs:/store",
            memory(1024),
        )
        .unwrap();
        let mut fs = match coexisted {
            StoreVolume::LegacyUnencrypted(fs) => fs,
            StoreVolume::Encrypted(_) => panic!("existing unencrypted store must never auto-convert"),
        };
        let mut buf = [0u8; 6000];
        let st1 = fs.open(b"/store/user-photo.bin").unwrap();
        assert_eq!(fs.read(st1.id, 0, &mut buf).unwrap(), 6000);
        assert!(buf.iter().all(|&b| b == 0x5A));
        let st2 = fs.open(b"/home/notes.txt").unwrap();
        let n = fs.read(st2.id, 0, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"upgraded user notes stay untouched\n");
        store_disk = fs.into_parts().0;

        // Simulate saving a Settings change on /system/settings.toml (separate from /store).
        settings_toml = format!("language = \"en\"\nhour24 = {}\n", boot_cycle + 1).into_bytes();
        assert!(!settings_toml.is_empty());

        assert_eq!(
            store_disk.blocks, baseline_blocks,
            "existing unencrypted store must remain 100% byte-identical after boot/mount/settings cycle {boot_cycle}"
        );
    }
}

#[test]
fn lost_or_changed_passkey_recovers_via_recovery_slot_and_keyholder_escrow() {
    let mut vault = VolumeVault::new(0x1357_2468_9ABC_DEF0, 4);
    let mut rng = TestEntropy(0x41);
    let owner = Owner(11);
    let fast_cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };

    let (mut vol, rec_key) = EncryptedVolume::format_encrypted_with_recovery(
        RamDisk::new(1024),
        b"original-passkey-1",
        fast_cost,
        &mut rng,
        &mut vault,
        11,
        owner,
        "sexfs:/home",
        memory(1023),
    )
    .unwrap();
    let f = vol.fs.create(b"/diary.txt", 1).unwrap();
    vol.fs.write(f, 0, b"important user data", 1).unwrap();

    // Seal recovery key into Keyholder/Trousseau escrow under 32-byte backup key.
    let trousseau_key = [0x6Cu8; 32];
    let escrow_blob =
        VolumeVault::seal_recovery_escrow(11, owner, &trousseau_key, &*rec_key, [0x2Au8; 16])
            .unwrap();

    // Changing the passkey when known preserves the recovery slot.
    vol.rewrap_passkey(b"original-passkey-1", b"changed-passkey-2", &mut rng, 11)
        .unwrap();
    let mut disk = vol.lock(&mut vault, 11).unwrap();

    // Suppose the user forgot "changed-passkey-2": normal unlock refuses, Keyholder escrow recovers it.
    assert!(matches!(
        EncryptedVolume::unlock_and_mount(
            disk.clone(),
            b"wrong-guess",
            &mut vault,
            11,
            owner,
            "sexfs:/home",
            memory(1023),
        ),
        Err(Error::PermissionDenied)
    ));
    let unsealed_rec =
        VolumeVault::unseal_recovery_escrow(11, owner, &trousseau_key, &escrow_blob).unwrap();
    assert!(matches!(
        EncryptedVolume::recover_and_rewrap_passkey(
            &mut disk,
            &[0x11u8; 32],
            b"brand-new-passkey-3",
            &mut rng,
            11,
        ),
        Err(Error::PermissionDenied)
    ));
    EncryptedVolume::recover_and_rewrap_passkey(
        &mut disk,
        &*unsealed_rec,
        b"brand-new-passkey-3",
        &mut rng,
        11,
    )
    .unwrap();

    // Forgotten passkey is refused; new passkey unlocks all data intact.
    assert!(matches!(
        EncryptedVolume::unlock_and_mount(
            disk.clone(),
            b"changed-passkey-2",
            &mut vault,
            11,
            owner,
            "sexfs:/home",
            memory(1023),
        ),
        Err(Error::PermissionDenied)
    ));
    let mut reopened = EncryptedVolume::unlock_and_mount(
        disk,
        b"brand-new-passkey-3",
        &mut vault,
        11,
        owner,
        "sexfs:/home",
        memory(1023),
    )
    .unwrap();
    let st = reopened.fs.open(b"/diary.txt").unwrap();
    let mut out = [0u8; 64];
    let n = reopened.fs.read(st.id, 0, &mut out).unwrap();
    assert_eq!(&out[..n], b"important user data");
    let _ = reopened.lock(&mut vault, 11).unwrap();
}
