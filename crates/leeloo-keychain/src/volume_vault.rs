// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Volume master-key custody inside Leeloo Keychain (`Shibari`):
//!
//! - Volume master keys (512-bit XTS-AES-256 keys) live ONLY inside `shibari::Keeper`
//!   RAM slots keyed by `(Owner, Knot)` — never in plaintext on disk and never handed
//!   to untrusted domains.
//! - Callers operate through `with_volume_key(caller_pd, owner, knot, f)` which checks
//!   caller authorization in a pure function before running `f` over the key bytes.
//! - Locking unties the `Knot` from `shibari::Keeper`, immediately wiping the key in RAM
//!   (`Zeroizing`), and seals/unseals backup recovery blobs under `leeloo_keychain::Sealer`.

use crate::{program_key, wipe, Opener, SealError, Sealer, CHUNK, SEAL_HEADER, TAG};
use alloc::vec::Vec;
use shibari::{Keeper, Knot, Owner, Refused};
use zeroize::Zeroizing;

pub const VOLUME_KEY_BYTES: usize = 64;
pub const RECOVERY_KEY_BYTES: usize = 32;
pub const RECOVERY_ESCROW_LABEL: &[u8] = b"sexos.home.recovery.escrow/v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultError {
    PermissionDenied,
    Locked,
    Full,
    Damaged,
    WrongKey,
}

/// Pure caller authorization check for volume master-key operations inside Shibari (Rule 3).
pub const fn authorize_caller(caller_pd: u32, expected_owner: Owner) -> Result<(), VaultError> {
    if caller_pd == 0 || caller_pd != expected_owner.0 {
        Err(VaultError::PermissionDenied)
    } else {
        Ok(())
    }
}

/// RAM-only Shibari keeper holding unlocked volume master keys.
pub struct VolumeVault {
    keeper: Keeper,
}

impl VolumeVault {
    /// Creates a new vault with hardware-entropy `salt` and capacity `limit`.
    pub fn new(salt: u64, limit: usize) -> Self {
        Self {
            keeper: Keeper::new(salt, limit),
        }
    }

    pub fn active_count(&self) -> usize {
        self.keeper.len()
    }

    /// Stores a 64-byte volume master key inside Shibari for `owner` and wipes the
    /// caller's `Zeroizing` handle.
    pub fn tie_volume_key(
        &mut self,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        master_key: Zeroizing<[u8; VOLUME_KEY_BYTES]>,
    ) -> Result<Knot, VaultError> {
        authorize_caller(caller_pd, owner)?;
        self.keeper
            .tie(owner, label, &*master_key)
            .map_err(|e| match e {
                Refused::Full => VaultError::Full,
                Refused::Unknown => VaultError::PermissionDenied,
            })
    }

    /// Borrows the 64-byte volume key inside Shibari without exposing ownership outside.
    pub fn with_volume_key<R>(
        &self,
        caller_pd: u32,
        owner: Owner,
        knot: Knot,
        f: impl FnOnce(&[u8; VOLUME_KEY_BYTES]) -> R,
    ) -> Result<R, VaultError> {
        authorize_caller(caller_pd, owner)?;
        let res = self.keeper.with(owner, knot, |bytes| {
            if bytes.len() != VOLUME_KEY_BYTES {
                return Err(VaultError::Damaged);
            }
            let mut key = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
            key.copy_from_slice(bytes);
            Ok(f(&*key))
        });
        match res {
            Ok(inner) => inner,
            Err(Refused::Unknown) => Err(VaultError::Locked),
            Err(Refused::Full) => Err(VaultError::Full),
        }
    }

    /// Locks the volume: unties the `Knot` from Shibari, wiping its key bytes in RAM.
    pub fn lock_volume(
        &mut self,
        caller_pd: u32,
        owner: Owner,
        knot: Knot,
    ) -> Result<(), VaultError> {
        authorize_caller(caller_pd, owner)?;
        self.keeper.untie(owner, knot).map_err(|_| VaultError::Locked)
    }

    /// Locks every volume owned by `owner` (e.g., on session lock or domain exit).
    pub fn lock_all(&mut self, caller_pd: u32, owner: Owner) -> Result<usize, VaultError> {
        authorize_caller(caller_pd, owner)?;
        Ok(self.keeper.untie_all(owner))
    }

    /// Seals an unlocked volume master key into a Leeloo Keychain backup blob using
    /// `keychain_master` + `volume_label` and hardware `nonce_prefix` (16 bytes).
    pub fn seal_backup(
        &self,
        caller_pd: u32,
        owner: Owner,
        knot: Knot,
        keychain_master: &[u8; 32],
        volume_label: &[u8],
        nonce_prefix: [u8; 16],
    ) -> Result<Vec<u8>, VaultError> {
        let mut seal_key = Zeroizing::new(program_key(keychain_master, volume_label));
        let mut out = Vec::new();
        self.with_volume_key(caller_pd, owner, knot, |master| {
            let mut sealer = Sealer::new(&seal_key, nonce_prefix);
            out.extend_from_slice(sealer.header());
            let body = sealer.seal(master, true).map_err(|_| VaultError::Damaged)?;
            out.extend_from_slice(&body);
            Ok(())
        })??;
        wipe(&mut *seal_key);
        Ok(out)
    }

    /// Unseals a backed-up volume master key directly into Shibari RAM, returning its `Knot`.
    pub fn unseal_into_shibari(
        &mut self,
        caller_pd: u32,
        owner: Owner,
        label: &str,
        keychain_master: &[u8; 32],
        volume_label: &[u8],
        sealed_blob: &[u8],
    ) -> Result<Knot, VaultError> {
        authorize_caller(caller_pd, owner)?;
        if sealed_blob.len() < SEAL_HEADER + TAG || sealed_blob.len() > SEAL_HEADER + CHUNK + TAG {
            return Err(VaultError::Damaged);
        }
        let mut seal_key = Zeroizing::new(program_key(keychain_master, volume_label));
        let mut opener = Opener::new(&seal_key, &sealed_blob[..SEAL_HEADER]).map_err(|e| {
            wipe(&mut *seal_key);
            match e {
                SealError::WrongKey => VaultError::WrongKey,
                _ => VaultError::Damaged,
            }
        })?;
        let mut plain = Zeroizing::new(
            opener
                .open(&sealed_blob[SEAL_HEADER..], true)
                .map_err(|e| {
                    wipe(&mut *seal_key);
                    match e {
                        SealError::WrongKey => VaultError::WrongKey,
                        _ => VaultError::Damaged,
                    }
                })?,
        );
        wipe(&mut *seal_key);
        if plain.len() != VOLUME_KEY_BYTES {
            wipe(&mut *plain);
            return Err(VaultError::Damaged);
        }
        let mut master = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
        master.copy_from_slice(&plain);
        wipe(&mut *plain);
        self.tie_volume_key(caller_pd, owner, label, master)
    }

    /// Seals a 32-byte volume recovery key into an authenticated Leeloo Keychain
    /// Keyholder escrow blob bound to `escrow_secret` (e.g., Trousseau backup key).
    pub fn seal_recovery_escrow(
        caller_pd: u32,
        owner: Owner,
        escrow_secret: &[u8; 32],
        recovery_key: &[u8; RECOVERY_KEY_BYTES],
        nonce_prefix: [u8; 16],
    ) -> Result<Vec<u8>, VaultError> {
        authorize_caller(caller_pd, owner)?;
        let mut seal_key = Zeroizing::new(program_key(escrow_secret, RECOVERY_ESCROW_LABEL));
        let mut sealer = Sealer::new(&seal_key, nonce_prefix);
        let mut out = Vec::with_capacity(SEAL_HEADER + RECOVERY_KEY_BYTES + TAG);
        out.extend_from_slice(sealer.header());
        let body = sealer.seal(recovery_key, true).map_err(|_| {
            wipe(&mut *seal_key);
            VaultError::Damaged
        })?;
        out.extend_from_slice(&body);
        wipe(&mut *seal_key);
        Ok(out)
    }

    /// Unseals a Keyholder-escrowed 32-byte volume recovery key inside `Zeroizing`.
    pub fn unseal_recovery_escrow(
        caller_pd: u32,
        owner: Owner,
        escrow_secret: &[u8; 32],
        sealed_blob: &[u8],
    ) -> Result<Zeroizing<[u8; RECOVERY_KEY_BYTES]>, VaultError> {
        authorize_caller(caller_pd, owner)?;
        if sealed_blob.len() < SEAL_HEADER + TAG || sealed_blob.len() > SEAL_HEADER + CHUNK + TAG {
            return Err(VaultError::Damaged);
        }
        let mut seal_key = Zeroizing::new(program_key(escrow_secret, RECOVERY_ESCROW_LABEL));
        let mut opener = Opener::new(&seal_key, &sealed_blob[..SEAL_HEADER]).map_err(|e| {
            wipe(&mut *seal_key);
            match e {
                SealError::WrongKey => VaultError::WrongKey,
                _ => VaultError::Damaged,
            }
        })?;
        let mut plain = Zeroizing::new(
            opener
                .open(&sealed_blob[SEAL_HEADER..], true)
                .map_err(|e| {
                    wipe(&mut *seal_key);
                    match e {
                        SealError::WrongKey => VaultError::WrongKey,
                        _ => VaultError::Damaged,
                    }
                })?,
        );
        wipe(&mut *seal_key);
        if plain.len() != RECOVERY_KEY_BYTES {
            wipe(&mut *plain);
            return Err(VaultError::Damaged);
        }
        let mut rec = Zeroizing::new([0u8; RECOVERY_KEY_BYTES]);
        rec.copy_from_slice(&plain);
        wipe(&mut *plain);
        Ok(rec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shibari_volume_vault_enforces_owner_and_wipes_on_lock() {
        let mut vault = VolumeVault::new(0xDEAD_BEEF_CAFE_0001, 8);
        let files_owner = Owner(11);
        let rogue_owner = Owner(42);
        let master = Zeroizing::new([0x7Au8; VOLUME_KEY_BYTES]);

        // Pure caller check refuses domain 0 or mismatched PD.
        assert_eq!(authorize_caller(0, files_owner), Err(VaultError::PermissionDenied));
        assert_eq!(authorize_caller(rogue_owner.0, files_owner), Err(VaultError::PermissionDenied));

        let knot = vault
            .tie_volume_key(11, files_owner, "sexfs:/home", master)
            .unwrap();
        assert_eq!(vault.active_count(), 1);

        // Authorized caller can use key inside Shibari closure.
        let sum = vault
            .with_volume_key(11, files_owner, knot, |k| k.iter().map(|&b| b as u64).sum::<u64>())
            .unwrap();
        assert_eq!(sum, 0x7A * 64);

        // Unauthorized caller is refused.
        assert_eq!(
            vault.with_volume_key(42, files_owner, knot, |_| ()),
            Err(VaultError::PermissionDenied)
        );
        assert_eq!(
            vault.with_volume_key(42, rogue_owner, knot, |_| ()),
            Err(VaultError::Locked)
        );

        // Seal & unseal roundtrip into Shibari.
        let kc_master = [0x33u8; 32];
        let sealed = vault
            .seal_backup(11, files_owner, knot, &kc_master, b"sexfs:/home", [0x99u8; 16])
            .unwrap();
        assert_eq!(
            vault.unseal_into_shibari(11, files_owner, "bad", &[0x44u8; 32], b"sexfs:/home", &sealed),
            Err(VaultError::WrongKey)
        );

        // Locking unties and wipes the key in Shibari RAM.
        vault.lock_volume(11, files_owner, knot).unwrap();
        assert_eq!(vault.active_count(), 0);
        assert_eq!(
            vault.with_volume_key(11, files_owner, knot, |_| ()),
            Err(VaultError::Locked)
        );

        let restored_knot = vault
            .unseal_into_shibari(11, files_owner, "sexfs:/home", &kc_master, b"sexfs:/home", &sealed)
            .unwrap();
        assert_eq!(
            vault.with_volume_key(11, files_owner, restored_knot, |k| *k),
            Ok([0x7Au8; VOLUME_KEY_BYTES])
        );

        // Recovery escrow seal & unseal roundtrip + rogue caller / wrong key rejection.
        let rec_key = [0x5Au8; RECOVERY_KEY_BYTES];
        let escrow_secret = [0x22u8; 32];
        assert_eq!(
            VolumeVault::seal_recovery_escrow(42, files_owner, &escrow_secret, &rec_key, [0x11u8; 16]),
            Err(VaultError::PermissionDenied)
        );
        let escrow_blob =
            VolumeVault::seal_recovery_escrow(11, files_owner, &escrow_secret, &rec_key, [0x11u8; 16])
                .unwrap();
        assert_eq!(
            VolumeVault::unseal_recovery_escrow(11, files_owner, &[0x99u8; 32], &escrow_blob),
            Err(VaultError::WrongKey)
        );
        assert_eq!(
            *VolumeVault::unseal_recovery_escrow(11, files_owner, &escrow_secret, &escrow_blob)
                .unwrap(),
            rec_key
        );
    }
}
