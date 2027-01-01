// SPDX-License-Identifier: GPL-3.0-only
//! High-level BDSM encrypted volume workflow wrapping `sex-crypt`.
//! Provides Argon2id + XTS-AES-256 partition formatting, passphrase unlock into
//! sector-translating `EncryptedBlockIo`, passphrase rewrapping, and cryptographic header erasure.

use crate::device::{BlockIo, ZERO_BUF_32K};
use crate::error::{CorsetError, IoError, IoErrorKind};
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut};

pub use sex_crypt::Cost;

/// Size of the on-disk encrypted volume header in bytes.
pub const CRYPT_HEADER_BYTES: usize = sex_crypt::HEADER; // 4096 bytes
/// Size of the XTS-AES-256 master key (512 bits / 64 bytes).
pub const MASTER_KEY_BYTES: usize = sex_crypt::KEY; // 64 bytes

const MIN_ARGON2_MEMORY_KIB: u32 = 8;
const MAX_ARGON2_MEMORY_KIB: u32 = 1024 * 1024;
const MIN_ARGON2_PASSES: u32 = 1;
const MAX_ARGON2_PASSES: u32 = 16;
const MIN_ARGON2_LANES: u32 = 1;
const MAX_ARGON2_LANES: u32 = 8;

/// Zeroizes `buf` with an optimization barrier (`black_box`) so LLVM cannot
/// elide the wipe under `#![forbid(unsafe_code)]`.
#[inline(never)]
fn wipe_bytes(buf: &mut [u8]) {
    buf.fill(0);
    core::hint::black_box(buf);
}

/// Fixed-size stack buffer that wipes itself on drop (including early `?` error returns).
struct WipeArray<const N: usize>([u8; N]);

impl<const N: usize> WipeArray<N> {
    fn new(buf: [u8; N]) -> Self {
        Self(buf)
    }

    fn zeroed() -> Self {
        Self([0u8; N])
    }
}

impl<const N: usize> Deref for WipeArray<N> {
    type Target = [u8; N];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const N: usize> DerefMut for WipeArray<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<const N: usize> Drop for WipeArray<N> {
    fn drop(&mut self) {
        wipe_bytes(&mut self.0);
    }
}

/// Heap buffer that wipes itself on drop.
struct WipeVec(Vec<u8>);

impl Deref for WipeVec {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for WipeVec {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for WipeVec {
    fn drop(&mut self) {
        wipe_bytes(&mut self.0);
    }
}

/// Borrowed slice guard that wipes its slice on drop (including early `?` error returns).
struct WipeSliceGuard<'a>(&'a mut [u8]);

impl Drop for WipeSliceGuard<'_> {
    fn drop(&mut self) {
        wipe_bytes(self.0);
    }
}

#[inline]
fn is_all_zero_32(bytes: &[u8]) -> bool {
    let a = u64::from_ne_bytes(bytes[0..8].try_into().unwrap());
    let b = u64::from_ne_bytes(bytes[8..16].try_into().unwrap());
    let c = u64::from_ne_bytes(bytes[16..24].try_into().unwrap());
    let d = u64::from_ne_bytes(bytes[24..32].try_into().unwrap());
    (a | b | c | d) == 0
}

#[inline]
fn equal_ct_32(lhs: &[u8], rhs: &[u8]) -> bool {
    let a = u64::from_ne_bytes(lhs[0..8].try_into().unwrap())
        ^ u64::from_ne_bytes(rhs[0..8].try_into().unwrap());
    let b = u64::from_ne_bytes(lhs[8..16].try_into().unwrap())
        ^ u64::from_ne_bytes(rhs[8..16].try_into().unwrap());
    let c = u64::from_ne_bytes(lhs[16..24].try_into().unwrap())
        ^ u64::from_ne_bytes(rhs[16..24].try_into().unwrap());
    let d = u64::from_ne_bytes(lhs[24..32].try_into().unwrap())
        ^ u64::from_ne_bytes(rhs[24..32].try_into().unwrap());
    (a | b | c | d) == 0
}

fn validate_xts_sector_size(sector_size: u32) -> Result<(), CorsetError> {
    if sector_size == 0 || (sector_size & 15) != 0 {
        return Err(CorsetError::UnsupportedSectorSize(sector_size));
    }
    Ok(())
}

fn validate_salt(salt: &[u8; 32]) -> Result<(), CorsetError> {
    if is_all_zero_32(salt) {
        return Err(CorsetError::InvalidParameter("salt cannot be all zeros"));
    }
    Ok(())
}

/// Validates an IEEE 1619 / NIST SP 800-38E XTS-AES-256 512-bit master key.
/// Rejects identical data/tweak halves (`K1 == K2`, which also rejects all-zero
/// and constant-byte keys) as well as either half being all zeros.
fn validate_master_key(key: &[u8; MASTER_KEY_BYTES]) -> Result<(), CorsetError> {
    let (k1, k2) = key.split_at(32);
    if equal_ct_32(k1, k2) {
        return Err(CorsetError::InvalidParameter(
            "XTS master key halves must be distinct",
        ));
    }
    if is_all_zero_32(k1) || is_all_zero_32(k2) {
        return Err(CorsetError::InvalidParameter(
            "XTS master key half cannot be all zeros",
        ));
    }
    Ok(())
}

/// Validates Argon2id cost parameters against `sex_crypt::cost` unlock bounds
/// so formatting can never produce an un-unlockable header.
fn validate_cost(cost: Cost) -> Result<(), CorsetError> {
    if !(MIN_ARGON2_MEMORY_KIB..=MAX_ARGON2_MEMORY_KIB).contains(&cost.memory_kib)
        || !(MIN_ARGON2_PASSES..=MAX_ARGON2_PASSES).contains(&cost.passes)
        || !(MIN_ARGON2_LANES..=MAX_ARGON2_LANES).contains(&cost.lanes)
        || cost.memory_kib < 8 * cost.lanes
    {
        return Err(CorsetError::InvalidParameter(
            "Argon2id cost parameters out of supported bounds",
        ));
    }
    Ok(())
}

/// Formats and enrolls a new BDSM encrypted volume header on `dev` using an
/// explicit caller-supplied CSPRNG `master_key` and `salt`.
///
/// Writes the 4096-byte `sex-crypt` header at LBA 0 of the partition.
pub fn format_encrypted_volume_with_key<D: BlockIo + ?Sized>(
    dev: &mut D,
    passphrase: &[u8],
    salt: &[u8; 32],
    master_key: &[u8; MASTER_KEY_BYTES],
    cost: Option<Cost>,
) -> Result<(), CorsetError> {
    if passphrase.is_empty() {
        return Err(CorsetError::InvalidParameter("passphrase cannot be empty"));
    }
    validate_salt(salt)?;
    validate_master_key(master_key)?;

    let sector_size = dev.sector_size();
    validate_xts_sector_size(sector_size)?;
    let header_sectors = (CRYPT_HEADER_BYTES as u64).div_ceil(sector_size as u64);
    if dev.sector_count() <= header_sectors {
        return Err(CorsetError::NoSpace(
            "device too small to hold encrypted volume header and data",
        ));
    }

    let cost = cost.unwrap_or(Cost::SMALL);
    validate_cost(cost)?;

    let header_bytes = WipeArray::new(sex_crypt::header(passphrase, salt, master_key, cost)?);

    // Write 4096-byte header to LBA 0
    dev.write_bytes_at(0, &header_bytes[..])?;
    dev.flush()?;
    Ok(())
}

/// Formats and enrolls a new BDSM encrypted volume header on `dev`.
/// Writes the 4096-byte `sex-crypt` header at LBA 0 of the partition.
///
/// Because `corset-core` is `#![no_std]` with no platform CSPRNG, `master_key`
/// MUST be supplied as `Some(&key)` generated from a cryptographic RNG (and
/// `salt` must be fresh CSPRNG bytes). Passing `None` is rejected to prevent
/// deterministic or low-entropy master keys.
pub fn format_encrypted_volume<D: BlockIo + ?Sized>(
    dev: &mut D,
    passphrase: &[u8],
    salt: &[u8; 32],
    master_key: Option<&[u8; MASTER_KEY_BYTES]>,
    cost: Option<Cost>,
) -> Result<[u8; MASTER_KEY_BYTES], CorsetError> {
    if passphrase.is_empty() {
        return Err(CorsetError::InvalidParameter("passphrase cannot be empty"));
    }
    let master = master_key.ok_or(CorsetError::InvalidParameter(
        "master_key is required and must be supplied from a CSPRNG",
    ))?;
    format_encrypted_volume_with_key(dev, passphrase, salt, master, cost)?;
    Ok(*master)
}

/// Unlocks an existing BDSM encrypted volume using `passphrase`.
/// Returns a sector-translating `EncryptedBlockIo` wrapper over the volume.
pub fn unlock_encrypted_volume<'a, D: BlockIo + ?Sized>(
    dev: &'a mut D,
    passphrase: &[u8],
) -> Result<EncryptedBlockIo<'a, D>, CorsetError> {
    validate_xts_sector_size(dev.sector_size())?;
    let mut header_buf = WipeArray::<CRYPT_HEADER_BYTES>::zeroed();
    dev.read_bytes_at(0, &mut header_buf[..])?;

    let master_key = WipeArray::new(sex_crypt::unlock(&header_buf[..], passphrase)?);
    drop(header_buf);
    EncryptedBlockIo::new(dev, &master_key)
}

/// Changes the passphrase on an encrypted volume by rewrapping the master key in place.
pub fn rewrap_passphrase<D: BlockIo + ?Sized>(
    dev: &mut D,
    old_passphrase: &[u8],
    new_passphrase: &[u8],
    new_salt: &[u8; 32],
) -> Result<(), CorsetError> {
    if new_passphrase.is_empty() {
        return Err(CorsetError::InvalidParameter("new passphrase cannot be empty"));
    }
    validate_salt(new_salt)?;
    validate_xts_sector_size(dev.sector_size())?;

    let mut header_buf = WipeArray::<CRYPT_HEADER_BYTES>::zeroed();
    dev.read_bytes_at(0, &mut header_buf[..])?;

    if &header_buf[..8] == sex_crypt::MAGIC && &header_buf[32..64] == new_salt {
        return Err(CorsetError::InvalidParameter(
            "new_salt must differ from existing header salt",
        ));
    }

    let new_header = WipeArray::new(sex_crypt::rewrap(
        &header_buf[..],
        old_passphrase,
        new_passphrase,
        new_salt,
    )?);
    drop(header_buf);
    dev.write_bytes_at(0, &new_header[..])?;
    dev.flush()?;
    Ok(())
}

/// Cryptographically erases the encrypted volume header by overwriting it with zeros.
/// Guarantees that subsequent unlock attempts will fail with `CryptNotEncrypted`.
pub fn erase_encrypted_header<D: BlockIo + ?Sized>(dev: &mut D) -> Result<(), CorsetError> {
    if dev.sector_size() == 0 {
        return Err(CorsetError::UnsupportedSectorSize(0));
    }
    dev.write_bytes_at(0, &ZERO_BUF_32K[..CRYPT_HEADER_BYTES])?;
    dev.flush()?;
    Ok(())
}

/// A sector-translating, transparently encrypting and decrypting `BlockIo` view
/// of a BDSM encrypted partition.
pub struct EncryptedBlockIo<'a, D: BlockIo + ?Sized> {
    dev: &'a mut D,
    xts: sex_crypt::Xts,
    header_sectors: u64,
    sector_count: u64,
    sector_size: u32,
    scratch: WipeVec,
}

impl<'a, D: BlockIo + ?Sized> EncryptedBlockIo<'a, D> {
    pub fn new(dev: &'a mut D, master_key: &[u8; MASTER_KEY_BYTES]) -> Result<Self, CorsetError> {
        validate_master_key(master_key)?;
        let sector_size = dev.sector_size();
        validate_xts_sector_size(sector_size)?;
        let header_sectors = (CRYPT_HEADER_BYTES as u64).div_ceil(sector_size as u64);
        let total = dev.sector_count();
        if total <= header_sectors {
            return Err(CorsetError::NoSpace("device too small for encrypted payload"));
        }
        let sector_count = total - header_sectors;
        let xts = sex_crypt::Xts::new(master_key);

        Ok(Self {
            dev,
            xts,
            header_sectors,
            sector_count,
            sector_size,
            scratch: WipeVec(Vec::new()),
        })
    }

    pub fn usable_sectors(&self) -> u64 {
        self.sector_count
    }
}

impl<'a, D: BlockIo + ?Sized> core::fmt::Debug for EncryptedBlockIo<'a, D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncryptedBlockIo")
            .field("header_sectors", &self.header_sectors)
            .field("sector_count", &self.sector_count)
            .field("sector_size", &self.sector_size)
            .finish()
        }
}

impl<'a, D: BlockIo + ?Sized> BlockIo for EncryptedBlockIo<'a, D> {
    fn sector_size(&self) -> u32 {
        self.sector_size
    }

    fn sector_count(&self) -> u64 {
        self.sector_count
    }

    fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), CorsetError> {
        let ss = self.sector_size as usize;
        let (sectors, misaligned) = if ss == 0 {
            (0, true)
        } else if ss.is_power_of_two() {
            ((buf.len() >> ss.trailing_zeros()) as u64, buf.is_empty() || (buf.len() & (ss - 1)) != 0)
        } else {
            ((buf.len() / ss) as u64, buf.is_empty() || buf.len() % ss != 0)
        };
        if misaligned {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::MisalignedBuffer,
                lba,
                sectors,
            }));
        }
        let end = lba.checked_add(sectors).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        if end > self.sector_count {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::OutOfBounds,
                lba,
                sectors,
            }));
        }

        let physical_lba = self.header_sectors.checked_add(lba).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        let phys_end = physical_lba.checked_add(sectors).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        if phys_end > self.dev.sector_count() {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::OutOfBounds,
                lba,
                sectors,
            }));
        }

        self.dev.read_sectors(physical_lba, buf)?;

        // Decrypt each sector in-place using its relative logical sector as the XTS data unit.
        // `lba + sectors` was already bounds-checked above so `unit` cannot overflow.
        let mut unit = lba;
        for chunk in buf.chunks_exact_mut(ss) {
            self.xts.decrypt(unit, chunk);
            unit += 1;
        }

        Ok(())
    }

    fn write_sectors(&mut self, lba: u64, buf: &[u8]) -> Result<(), CorsetError> {
        let ss = self.sector_size as usize;
        let (sectors, misaligned) = if ss == 0 {
            (0, true)
        } else if ss.is_power_of_two() {
            ((buf.len() >> ss.trailing_zeros()) as u64, buf.is_empty() || (buf.len() & (ss - 1)) != 0)
        } else {
            ((buf.len() / ss) as u64, buf.is_empty() || buf.len() % ss != 0)
        };
        if misaligned {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::MisalignedBuffer,
                lba,
                sectors,
            }));
        }
        let end = lba.checked_add(sectors).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        if end > self.sector_count {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::OutOfBounds,
                lba,
                sectors,
            }));
        }

        let physical_lba = self.header_sectors.checked_add(lba).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        let phys_end = physical_lba.checked_add(sectors).ok_or(CorsetError::Io(IoError {
            kind: IoErrorKind::OutOfBounds,
            lba,
            sectors,
        }))?;
        if phys_end > self.dev.sector_count() {
            return Err(CorsetError::Io(IoError {
                kind: IoErrorKind::OutOfBounds,
                lba,
                sectors,
            }));
        }

        // Fast stack path for single-sector 512B writes (zero heap allocation, wiped on drop).
        if buf.len() == 512 {
            let mut encrypted = WipeArray::new(<[u8; 512]>::try_from(buf).unwrap());
            if ss == 512 {
                self.xts.encrypt(lba, &mut encrypted[..]);
            } else {
                let mut unit = lba;
                for chunk in encrypted.chunks_exact_mut(ss) {
                    self.xts.encrypt(unit, chunk);
                    unit += 1;
                }
            }
            self.dev.write_sectors(physical_lba, &encrypted[..])?;
            return Ok(());
        }

        // Reuse persistent scratch buffer (zero per-call alloc after warmup; wiped on drop even on I/O error).
        if self.scratch.0.len() < buf.len() {
            self.scratch.0.resize(buf.len(), 0);
        }
        let guard = WipeSliceGuard(&mut self.scratch.0[..buf.len()]);
        guard.0.copy_from_slice(buf);
        let mut unit = lba;
        for chunk in guard.0.chunks_exact_mut(ss) {
            self.xts.encrypt(unit, chunk);
            unit += 1;
        }

        self.dev.write_sectors(physical_lba, guard.0)?;

        Ok(())
    }

    fn flush(&mut self) -> Result<(), CorsetError> {
        self.dev.flush()
    }
}
