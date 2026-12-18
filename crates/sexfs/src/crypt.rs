// SPDX-License-Identifier: GPL-3.0-only
//! Passkey-bound `sexfs` encryption at rest (`crates/sex-crypt` + `leeloo-keychain` + `shibari`):
//!
//! - Block 0 holds the 4 KiB `SEXCRYPT` header (Argon2id `m=64 MiB, t=3` KEK wrapping
//!   a 512-bit XTS-AES-256 volume master key generated from fail-closed hardware entropy).
//! - Blocks `1..` hold the encrypted `sexfs` filesystem blocks (`Xts` tweaked by block index).
//! - The unwrapped master key is tied into `leeloo_keychain::volume_vault::VolumeVault`
//!   (`shibari::Keeper`); locking unties the `Knot` and zeroes key pages in RAM.
//! - Upgraded unencrypted `/store` volumes (`SEXFSB1` at block 0) mount cleanly in
//!   coexistence mode without wiping user data, and can migrate to passkey encryption
//!   without data loss.

use crate::{Device, Error, Fs, Kind, Memory, BLOCK};
use alloc::vec::Vec;
use leeloo_keychain::volume_vault::{VaultError, VolumeVault};
use sex_crypt::{
    authorize_volume_caller, header_with_entropy, header_with_recovery_entropy, rewrap_with_entropy,
    rewrap_with_recovery_entropy, unlock_with_recovery_zeroizing, unlock_zeroizing, Cost,
    EntropySource, Error as CryptError, Xts, HEADER, MAGIC as CRYPT_MAGIC, RECOVERY_KEY_BYTES,
};
use shibari::{Knot, Owner};

const SEXFS_MAGIC_BYTES: [u8; 8] = [0x53, 0x45, 0x58, 0x46, 0x53, 0x42, 0x31, 0x00]; // "SEXFSB1\0"

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeKind {
    EncryptedSexCrypt,
    UnencryptedLegacySexfs,
    Unformatted,
}

fn map_crypt_err(e: CryptError) -> Error {
    match e {
        CryptError::WrongPassword | CryptError::PermissionDenied => Error::PermissionDenied,
        CryptError::NotEncrypted => Error::Unformatted,
        CryptError::Corrupt => Error::Corrupt,
        CryptError::NoMemory | CryptError::NoEntropy => Error::Io,
    }
}

fn map_vault_err(e: VaultError) -> Error {
    match e {
        VaultError::PermissionDenied | VaultError::WrongKey | VaultError::Locked => {
            Error::PermissionDenied
        }
        VaultError::Full => Error::NoSpace,
        VaultError::Damaged => Error::Corrupt,
    }
}

/// Pure caller authorization check for encrypted volume mount/unlock/lock (Rule 3).
pub fn check_volume_caller(caller_pd: u32, is_trusted_service: bool) -> Result<(), Error> {
    authorize_volume_caller(caller_pd, is_trusted_service).map_err(map_crypt_err)
}

/// Inspects block 0 to distinguish passkey-encrypted `SEXCRYPT` volumes from
/// legacy unencrypted `sexfs` volumes (`SEXFSB1`, e.g., upgraded `/store`).
pub fn detect_volume_kind(dev: &mut impl Device) -> Result<VolumeKind, Error> {
    if dev.blocks() < 2 {
        return Ok(VolumeKind::Unformatted);
    }
    let mut b0 = [0u8; BLOCK];
    dev.read(0, &mut b0).map_err(|_| Error::Io)?;
    if &b0[..8] == CRYPT_MAGIC {
        return Ok(VolumeKind::EncryptedSexCrypt);
    }
    if b0[..8] == SEXFS_MAGIC_BYTES {
        return Ok(VolumeKind::UnencryptedLegacySexfs);
    }
    // Check backup superblock at block 1 for legacy unencrypted volumes.
    let mut b1 = [0u8; BLOCK];
    if dev.read(1, &mut b1).is_ok() && b1[..8] == SEXFS_MAGIC_BYTES {
        return Ok(VolumeKind::UnencryptedLegacySexfs);
    }
    Ok(VolumeKind::Unformatted)
}

/// Block device adapter translating `Fs` blocks `0..N-1` to encrypted disk blocks `1..N`.
pub struct EncryptedBlockDev<D: Device> {
    inner: D,
    xts: Xts,
}

impl<D: Device> EncryptedBlockDev<D> {
    pub fn into_inner(mut self) -> D {
        self.xts.wipe();
        self.inner
    }
}

impl<D: Device> Device for EncryptedBlockDev<D> {
    fn blocks(&self) -> u64 {
        self.inner.blocks().saturating_sub(1)
    }

    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> core::result::Result<(), ()> {
        self.inner.read(block + 1, out)?;
        if out.iter().all(|&b| b == 0) {
            return Ok(());
        }
        self.xts.decrypt(block, out);
        Ok(())
    }

    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> core::result::Result<(), ()> {
        let mut enc = *data;
        self.xts.encrypt(block, &mut enc);
        let res = self.inner.write(block + 1, &enc);
        for b in enc.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        res
    }

    fn flush(&mut self) -> core::result::Result<(), ()> {
        self.inner.flush()
    }
}

/// An unlocked passkey-encrypted `sexfs` volume whose master key is held inside
/// Leeloo Keychain (`Shibari`).
pub struct EncryptedVolume<D: Device> {
    pub fs: Fs<'static, EncryptedBlockDev<D>>,
    pub knot: Knot,
    pub owner: Owner,
}

impl<D: Device> EncryptedVolume<D> {
    /// Formats a fresh passkey-bound encrypted `sexfs` volume using fail-closed hardware
    /// entropy and Argon2id (`Cost::PASSKEY_DEFAULT` = 64 MiB, t=3), sealing the
    /// master key inside `Shibari` (`vault`).
    #[allow(clippy::too_many_arguments)]
    pub fn format_encrypted(
        mut inner: D,
        passkey: &[u8],
        cost: Cost,
        rng: &mut dyn EntropySource,
        vault: &mut VolumeVault,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        mem: Memory<'static>,
    ) -> Result<Self, Error> {
        check_volume_caller(caller_pd, true)?;
        if inner.blocks() < 16 {
            return Err(Error::NoSpace);
        }
        let (hdr, master) = header_with_entropy(passkey, cost, rng).map_err(map_crypt_err)?;
        let hdr_block: [u8; BLOCK] = hdr;
        inner.write(0, &hdr_block).map_err(|_| Error::Io)?;
        inner.flush().map_err(|_| Error::Io)?;
        let knot = vault
            .tie_volume_key(caller_pd, owner, label, master)
            .map_err(map_vault_err)?;
        let dev = vault
            .with_volume_key(caller_pd, owner, knot, |k| EncryptedBlockDev {
                inner,
                xts: Xts::new(k),
            })
            .map_err(map_vault_err)?;
        let mut fs = Fs::format(dev, mem).inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        fs.commit().inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        Ok(Self { fs, knot, owner })
    }

    /// Unlocks an existing `SEXCRYPT` volume with `passkey`, binds its master key inside
    /// `Shibari`, and mounts the inner `sexfs` filesystem. Wrong passkey returns
    /// `Err(Error::PermissionDenied)` and refuses mount.
    pub fn unlock_and_mount(
        mut inner: D,
        passkey: &[u8],
        vault: &mut VolumeVault,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        mem: Memory<'static>,
    ) -> Result<Self, Error> {
        check_volume_caller(caller_pd, true)?;
        if passkey.is_empty() {
            return Err(Error::PermissionDenied);
        }
        let mut hdr = [0u8; HEADER];
        inner.read(0, &mut hdr).map_err(|_| Error::Io)?;
        let master = unlock_zeroizing(&hdr, passkey).map_err(map_crypt_err)?;
        let knot = vault
            .tie_volume_key(caller_pd, owner, label, master)
            .map_err(map_vault_err)?;
        let dev = vault
            .with_volume_key(caller_pd, owner, knot, |k| EncryptedBlockDev {
                inner,
                xts: Xts::new(k),
            })
            .map_err(map_vault_err)?;
        let fs = Fs::mount(dev, mem).inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        Ok(Self { fs, knot, owner })
    }

    /// Formats a fresh passkey-bound encrypted `sexfs` volume with a hardware-entropy
    /// `SEXRCOV1` recovery escrow slot, returning `(volume, recovery_key)`.
    #[allow(clippy::too_many_arguments)]
    pub fn format_encrypted_with_recovery(
        mut inner: D,
        passkey: &[u8],
        cost: Cost,
        rng: &mut dyn EntropySource,
        vault: &mut VolumeVault,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        mem: Memory<'static>,
    ) -> Result<(Self, zeroize::Zeroizing<[u8; RECOVERY_KEY_BYTES]>), Error> {
        check_volume_caller(caller_pd, true)?;
        if inner.blocks() < 16 {
            return Err(Error::NoSpace);
        }
        let (hdr, master, recovery_key) =
            header_with_recovery_entropy(passkey, cost, rng).map_err(map_crypt_err)?;
        let hdr_block: [u8; BLOCK] = hdr;
        inner.write(0, &hdr_block).map_err(|_| Error::Io)?;
        inner.flush().map_err(|_| Error::Io)?;
        let knot = vault
            .tie_volume_key(caller_pd, owner, label, master)
            .map_err(map_vault_err)?;
        let dev = vault
            .with_volume_key(caller_pd, owner, knot, |k| EncryptedBlockDev {
                inner,
                xts: Xts::new(k),
            })
            .map_err(map_vault_err)?;
        let mut fs = Fs::format(dev, mem).inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        fs.commit().inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        Ok((Self { fs, knot, owner }, recovery_key))
    }

    /// Unlocks an encrypted `sexfs` volume using its `SEXRCOV1` recovery key.
    pub fn unlock_with_recovery(
        mut inner: D,
        recovery_key: &[u8],
        vault: &mut VolumeVault,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        mem: Memory<'static>,
    ) -> Result<Self, Error> {
        check_volume_caller(caller_pd, true)?;
        if recovery_key.is_empty() {
            return Err(Error::PermissionDenied);
        }
        let mut hdr = [0u8; HEADER];
        inner.read(0, &mut hdr).map_err(|_| Error::Io)?;
        let master = unlock_with_recovery_zeroizing(&hdr, recovery_key).map_err(map_crypt_err)?;
        let knot = vault
            .tie_volume_key(caller_pd, owner, label, master)
            .map_err(map_vault_err)?;
        let dev = vault
            .with_volume_key(caller_pd, owner, knot, |k| EncryptedBlockDev {
                inner,
                xts: Xts::new(k),
            })
            .map_err(map_vault_err)?;
        let fs = Fs::mount(dev, mem).inspect_err(|_| {
            let _ = vault.lock_volume(caller_pd, owner, knot);
        })?;
        Ok(Self { fs, knot, owner })
    }

    /// Resets a lost passkey using the `SEXRCOV1` recovery key on a locked device
    /// without touching encrypted volume data blocks.
    pub fn recover_and_rewrap_passkey(
        inner: &mut D,
        recovery_key: &[u8],
        new_passkey: &[u8],
        rng: &mut dyn EntropySource,
        caller_pd: u32,
    ) -> Result<(), Error> {
        check_volume_caller(caller_pd, true)?;
        let mut hdr = [0u8; HEADER];
        inner.read(0, &mut hdr).map_err(|_| Error::Io)?;
        let next =
            rewrap_with_recovery_entropy(&hdr, recovery_key, new_passkey, rng).map_err(map_crypt_err)?;
        inner.write(0, &next).map_err(|_| Error::Io)?;
        inner.flush().map_err(|_| Error::Io)?;
        Ok(())
    }

    /// Rotates the wrapping passkey without re-encrypting volume data blocks.
    pub fn rewrap_passkey(
        &mut self,
        old_passkey: &[u8],
        new_passkey: &[u8],
        rng: &mut dyn EntropySource,
        caller_pd: u32,
    ) -> Result<(), Error> {
        check_volume_caller(caller_pd, true)?;
        self.fs.commit()?;
        let mut hdr = [0u8; HEADER];
        self.fs
            .device()
            .inner
            .read(0, &mut hdr)
            .map_err(|_| Error::Io)?;
        let next = rewrap_with_entropy(&hdr, old_passkey, new_passkey, rng).map_err(map_crypt_err)?;
        self.fs
            .device()
            .inner
            .write(0, &next)
            .map_err(|_| Error::Io)?;
        self.fs
            .device()
            .inner
            .flush()
            .map_err(|_| Error::Io)?;
        Ok(())
    }

    /// Commits, zeroes key schedules in RAM, and unties the volume master key from Shibari.
    pub fn lock(mut self, vault: &mut VolumeVault, caller_pd: u32) -> Result<D, Error> {
        check_volume_caller(caller_pd, true)?;
        self.fs.commit()?;
        let (bdev, _mem) = self.fs.into_parts();
        let dev = bdev.into_inner();
        vault
            .lock_volume(caller_pd, self.owner, self.knot)
            .map_err(map_vault_err)?;
        Ok(dev)
    }
}

/// Coexistence wrapper for `/store` mounts on fresh or upgraded machines.
pub enum StoreVolume<D: Device> {
    Encrypted(EncryptedVolume<D>),
    LegacyUnencrypted(Fs<'static, D>),
}

/// Safely mounts an existing `/store` volume:
/// - Upgraded unencrypted `/store` (`SEXFSB1`) mounts directly without wiping user data!
/// - Encrypted `/store` (`SEXCRYPT`) requires a valid `passkey` and refuses mount with
///   `Error::PermissionDenied` if missing or wrong.
pub fn mount_store_coexist<D: Device>(
    mut dev: D,
    passkey: Option<&[u8]>,
    vault: &mut VolumeVault,
    caller_pd: u32,
    owner: Owner,
    label: &str,
    mem: Memory<'static>,
) -> Result<StoreVolume<D>, Error> {
    check_volume_caller(caller_pd, true)?;
    match detect_volume_kind(&mut dev)? {
        VolumeKind::UnencryptedLegacySexfs => {
            let fs = Fs::mount(dev, mem)?;
            Ok(StoreVolume::LegacyUnencrypted(fs))
        }
        VolumeKind::EncryptedSexCrypt => {
            let key = passkey.ok_or(Error::PermissionDenied)?;
            let vol = EncryptedVolume::unlock_and_mount(dev, key, vault, caller_pd, owner, label, mem)?;
            Ok(StoreVolume::Encrypted(vol))
        }
        VolumeKind::Unformatted => Err(Error::Unformatted),
    }
}

/// Non-destructively migrates an unencrypted legacy `sexfs` volume into a newly
/// passkey-encrypted `EncryptedVolume` (`target`), copying every directory and file.
pub fn migrate_unencrypted_to_encrypted<S: Device, T: Device>(
    src: &mut Fs<'static, S>,
    dst_dev: T,
    passkey: &[u8],
    cost: Cost,
    rng: &mut dyn EntropySource,
    vault: &mut VolumeVault,
    caller_pd: u32,
    owner: Owner,
    label: &str,
    dst_mem: Memory<'static>,
) -> Result<EncryptedVolume<T>, Error> {
    let mut dst = EncryptedVolume::format_encrypted(
        dst_dev, passkey, cost, rng, vault, caller_pd, owner, label, dst_mem,
    )?;
    copy_dir_recursive(src, &mut dst.fs, b"/")?;
    dst.fs.commit()?;
    Ok(dst)
}

fn copy_dir_recursive<S: Device, T: Device>(
    src: &mut Fs<'static, S>,
    dst: &mut Fs<'static, T>,
    path: &[u8],
) -> Result<(), Error> {
    let dir_stat = src.open(path)?;
    let mut cursor = 0u64;
    let mut name_buf = [0u8; crate::NAME_MAX];
    let mut names: Vec<Vec<u8>> = Vec::new();
    while let Some((len, _, _, next_cursor)) = src.read_dir(dir_stat.id, cursor, &mut name_buf)? {
        cursor = next_cursor;
        names.push(name_buf[..len].to_vec());
    }
    for name in names {
        let mut child = Vec::with_capacity(path.len() + 1 + name.len());
        child.extend_from_slice(path);
        if !child.ends_with(b"/") {
            child.push(b'/');
        }
        child.extend_from_slice(&name);
        let st = src.open(&child)?;
        match st.kind {
            Kind::Dir => {
                if dst.open(&child).is_err() {
                    dst.mkdir(&child, st.mtime)?;
                }
                copy_dir_recursive(src, dst, &child)?;
            }
            Kind::File => {
                let dst_id = match dst.open(&child) {
                    Ok(existing) => existing.id,
                    Err(_) => dst.create(&child, st.mtime)?,
                };
                let mut off = 0u64;
                let mut buf = alloc::vec![0u8; BLOCK];
                while off < st.size {
                    let n = src.read(st.id, off, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                    dst.write(dst_id, off, &buf[..n], st.mtime)?;
                    off += n as u64;
                }
            }
        }
    }
    Ok(())
}
