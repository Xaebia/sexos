// SPDX-License-Identifier: GPL-3.0-only
//! Encryption for a SexOS volume at rest: XTS-AES-256 per block (IEEE 1619, the mode disk
//! encryption uses everywhere), with the volume's own random 512-bit key kept in a header
//! wrapped by a key derived from the password with Argon2id (RFC 9106).
//!
//! The password never touches the data: changing it rewraps 64 bytes in the header. A wrong
//! password is told apart from damage by a check value of the unwrapped key, so it can be
//! refused before a single block is read with the wrong key.
#![cfg_attr(not(test), no_std)]
extern crate alloc;

#[cfg(feature = "hybrid")]
pub mod hybrid;

use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit};
use aes::{Aes256, Block};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

pub const MAGIC: &[u8; 8] = b"SEXCRYPT";
pub const RECOVERY_MAGIC: &[u8; 8] = b"SEXRCOV1";
pub const VERSION: u32 = 1;
/// Bytes of header at the start of an encrypted volume; data follows.
pub const HEADER: usize = 4096;
pub const KEY: usize = 64;
pub const RECOVERY_KEY_BYTES: usize = 32;
const RECOVERY_OFF: usize = 160;
const RECOVERY_END: usize = 264;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No SEXCRYPT header: not an encrypted volume.
    NotEncrypted,
    WrongPassword,
    /// A header we can't read (another version, impossible parameters).
    Corrupt,
    /// Not enough memory for the key derivation the header asks for.
    NoMemory,
    /// Hardware entropy source (`rdseed`/`rdrand`) unavailable or exhausted (fail-closed).
    NoEntropy,
    /// Caller lacks permission to unwrap or mutate volume key material.
    PermissionDenied,
}

impl Error {
    pub const fn is_auth_denied(self) -> bool {
        matches!(self, Self::WrongPassword | Self::PermissionDenied)
    }
}

/// Pure caller authorization check for volume key operations (Rule 3).
/// Rejects unbound domain 0 and untrusted callers before touching key material.
pub const fn authorize_volume_caller(caller_pd: u32, is_trusted_service: bool) -> Result<(), Error> {
    if caller_pd == 0 || !is_trusted_service {
        Err(Error::PermissionDenied)
    } else {
        Ok(())
    }
}

/// Fail-closed hardware entropy source for salts, nonces, and master keys.
pub trait EntropySource {
    fn fill_entropy(&mut self, out: &mut [u8]) -> Result<(), Error>;
}

/// Hardware CPU entropy (`asm!` `rdseed` -> `rdrand`, fail-closed, zero timer fallback,
/// zero LLVM intrinsics).
pub struct HardwareEntropy;

impl EntropySource for HardwareEntropy {
    fn fill_entropy(&mut self, out: &mut [u8]) -> Result<(), Error> {
        hardware_entropy(out)
    }
}

#[cfg(target_arch = "x86_64")]
fn cpuid_asm(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
    let eax: u32;
    let mut ebx: u64 = 0;
    let ecx: u32;
    let edx: u32;
    unsafe {
        core::arch::asm!(
            "xchg {ebx_tmp}, rbx",
            "cpuid",
            "xchg {ebx_tmp}, rbx",
            ebx_tmp = inout(reg) ebx,
            inout("eax") leaf => eax,
            inout("ecx") subleaf => ecx,
            lateout("edx") edx,
            options(nomem, nostack),
        );
    }
    (eax, ebx as u32, ecx, edx)
}

#[cfg(target_arch = "x86_64")]
fn hw_rand64() -> Result<u64, Error> {
    let (max_leaf, _, _, _) = cpuid_asm(0, 0);
    let has_rdseed = max_leaf >= 7 && (cpuid_asm(7, 0).1 & (1 << 18)) != 0;
    if has_rdseed {
        for _ in 0..32 {
            let word: u64;
            let ok: u8;
            unsafe {
                core::arch::asm!(
                    "rdseed {w}",
                    "setc {c}",
                    w = out(reg) word,
                    c = out(reg_byte) ok,
                    options(nomem, nostack),
                );
            }
            if ok == 1 {
                return Ok(word);
            }
        }
    }
    let has_rdrand = max_leaf >= 1 && (cpuid_asm(1, 0).2 & (1 << 30)) != 0;
    if has_rdrand {
        for _ in 0..32 {
            let word: u64;
            let ok: u8;
            unsafe {
                core::arch::asm!(
                    "rdrand {w}",
                    "setc {c}",
                    w = out(reg) word,
                    c = out(reg_byte) ok,
                    options(nomem, nostack),
                );
            }
            if ok == 1 {
                return Ok(word);
            }
        }
    }
    Err(Error::NoEntropy)
}

/// Fills `out` using fail-closed CPU hardware entropy (`asm!` `rdseed`/`rdrand`).
/// Never falls back to timers/TSC and never uses LLVM intrinsics.
pub fn hardware_entropy(out: &mut [u8]) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    {
        for chunk in out.chunks_mut(8) {
            let mut word = hw_rand64()?;
            chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
            word.zeroize();
        }
        Ok(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = out;
        Err(Error::NoEntropy)
    }
}

/// Argon2id cost: memory in KiB, passes, lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost { pub memory_kib: u32, pub passes: u32, pub lanes: u32 }
impl Cost {
    /// Production passkey KDF profile: Argon2id `m=64 MiB, t=3, p=1`.
    pub const DEFAULT: Cost = Cost { memory_kib: 64 * 1024, passes: 3, lanes: 1 };
    /// Explicit alias for the mandatory passkey baseline (`m=64 MiB, t=3`).
    pub const PASSKEY_DEFAULT: Cost = Self::DEFAULT;
    /// Legacy/constrained profile: 16 MiB, 4 passes. Existing headers keep unlocking.
    pub const SMALL: Cost = Cost { memory_kib: 16 * 1024, passes: 4, lanes: 1 };
}

/// XTS-AES-256 with a 512-bit key: the first half encrypts, the second makes tweaks.
/// Zeroes key-schedule memory on drop/lock.
pub struct Xts { data: Aes256, tweak: Aes256 }

impl Drop for Xts {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl Xts {
    pub fn new(key: &[u8; KEY]) -> Xts {
        Xts { data: Aes256::new_from_slice(&key[..32]).unwrap(), tweak: Aes256::new_from_slice(&key[32..]).unwrap() }
    }
    /// Scrubs AES key schedules in RAM (called automatically on Drop).
    pub fn wipe(&mut self) {
        let ptr = (self as *mut Self).cast::<u8>();
        let len = core::mem::size_of::<Self>();
        for i in 0..len {
            unsafe { core::ptr::write_volatile(ptr.add(i), 0); }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
    fn first_tweak(&self, unit: u64) -> [u8; 16] {
        let mut t = [0u8; 16];
        t[..8].copy_from_slice(&unit.to_le_bytes());
        let mut b = Block::from(t);
        self.tweak.encrypt_block(&mut b);
        b.into()
    }
    /// Encrypts one data unit (a block) in place; `data.len()` is a multiple of 16.
    pub fn encrypt(&self, unit: u64, data: &mut [u8]) { self.run(unit, data, true) }
    pub fn decrypt(&self, unit: u64, data: &mut [u8]) { self.run(unit, data, false) }
    fn run(&self, unit: u64, data: &mut [u8], enc: bool) {
        assert!(data.len() % 16 == 0 && !data.is_empty());
        let mut t = self.first_tweak(unit);
        for chunk in data.chunks_exact_mut(16) {
            for (c, k) in chunk.iter_mut().zip(&t) { *c ^= k; }
            let mut b = Block::clone_from_slice(chunk);
            if enc { self.data.encrypt_block(&mut b) } else { self.data.decrypt_block(&mut b) }
            for ((c, x), k) in chunk.iter_mut().zip(b.iter()).zip(&t) { *c = x ^ k; }
            // Multiply the tweak by x in GF(2^128), little-endian.
            let carry = t[15] >> 7;
            for i in (1..16).rev() { t[i] = (t[i] << 1) | (t[i - 1] >> 7); }
            t[0] = (t[0] << 1) ^ (carry * 0x87);
        }
        t.zeroize();
    }
}

fn kek(password: &[u8], salt: &[u8; 32], cost: Cost) -> Result<Zeroizing<[u8; KEY]>, Error> {
    let params = argon2::Params::new(cost.memory_kib, cost.passes, cost.lanes, Some(KEY)).map_err(|_| Error::Corrupt)?;
    let a = argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params);
    // Its working memory is asked for, not assumed: a server that can't grow says so.
    let mut blocks: alloc::vec::Vec<argon2::Block> = alloc::vec::Vec::new();
    blocks.try_reserve_exact(cost.memory_kib as usize).map_err(|_| Error::NoMemory)?;
    blocks.resize(cost.memory_kib as usize, argon2::Block::default());
    let mut out = Zeroizing::new([0u8; KEY]);
    let res = a.hash_password_into_with_memory(password, salt, &mut *out, &mut blocks[..]);
    let block_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            blocks.as_mut_ptr().cast::<u8>(),
            blocks.len() * core::mem::size_of::<argon2::Block>(),
        )
    };
    block_bytes.zeroize();
    res.map_err(|_| Error::Corrupt)?;
    Ok(out)
}
fn check(master: &[u8; KEY]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"sexcrypt key check v1");
    h.update(master);
    h.finalize().into()
}
/// The unit number the wrapped key is encrypted under: never a data block's.
const WRAP_UNIT: u64 = u64::MAX;
/// Distinct XTS unit for the optional recovery escrow slot in bytes `160..264`.
const RECOVERY_WRAP_UNIT: u64 = u64::MAX - 1;

/// Returns `true` when `h` carries a `SEXRCOV1` recovery escrow slot.
pub fn has_recovery_slot(h: &[u8]) -> bool {
    h.len() >= HEADER && &h[..8] == MAGIC && &h[RECOVERY_OFF..RECOVERY_OFF + 8] == RECOVERY_MAGIC
}

fn attach_recovery_slot(
    h: &mut [u8; HEADER],
    master: &[u8; KEY],
    recovery_key: &[u8],
    recovery_salt: &[u8; 32],
    cost: Cost,
) -> Result<(), Error> {
    if recovery_key.is_empty() {
        return Err(Error::PermissionDenied);
    }
    let mut wrapped = Zeroizing::new(*master);
    let k = kek(recovery_key, recovery_salt, cost)?;
    Xts::new(&k).encrypt(RECOVERY_WRAP_UNIT, &mut *wrapped);
    h[RECOVERY_OFF..RECOVERY_OFF + 8].copy_from_slice(RECOVERY_MAGIC);
    h[RECOVERY_OFF + 8..RECOVERY_OFF + 40].copy_from_slice(recovery_salt);
    h[RECOVERY_OFF + 40..RECOVERY_END].copy_from_slice(&*wrapped);
    Ok(())
}

/// A new header for `master`, wrapped by `password`. `salt` and `master` must be random.
pub fn header(password: &[u8], salt: &[u8; 32], master: &[u8; KEY], cost: Cost) -> Result<[u8; HEADER], Error> {
    let mut h = [0u8; HEADER];
    header_into(&mut h, password, salt, master, cost)?;
    Ok(h)
}
/// [`header`] written into `h`, for a caller whose stack is small.
pub fn header_into(h: &mut [u8; HEADER], password: &[u8], salt: &[u8; 32], master: &[u8; KEY], cost: Cost) -> Result<(), Error> {
    h.fill(0);
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&cost.memory_kib.to_le_bytes());
    h[16..20].copy_from_slice(&cost.passes.to_le_bytes());
    h[20..24].copy_from_slice(&cost.lanes.to_le_bytes());
    h[32..64].copy_from_slice(salt);
    let mut wrapped = Zeroizing::new(*master);
    let k = kek(password, salt, cost)?;
    Xts::new(&k).encrypt(WRAP_UNIT, &mut *wrapped);
    h[64..128].copy_from_slice(&*wrapped);
    h[128..160].copy_from_slice(&check(master));
    Ok(())
}
/// Generates a fresh 32-byte salt and 64-byte master key from `rng` (fail-closed) and
/// wraps the volume key using Argon2id (`cost`, e.g., `Cost::PASSKEY_DEFAULT`).
pub fn header_with_entropy(
    passkey: &[u8],
    cost: Cost,
    rng: &mut dyn EntropySource,
) -> Result<([u8; HEADER], Zeroizing<[u8; KEY]>), Error> {
    if passkey.is_empty() {
        return Err(Error::PermissionDenied);
    }
    let mut salt = Zeroizing::new([0u8; 32]);
    let mut master = Zeroizing::new([0u8; KEY]);
    rng.fill_entropy(&mut *salt)?;
    rng.fill_entropy(&mut *master)?;
    let hdr = header(passkey, &salt, &master, cost)?;
    Ok((hdr, master))
}
/// Generates a fresh header with BOTH the primary passkey slot AND a 256-bit
/// hardware-entropy recovery escrow slot (`SEXRCOV1`), returning `(header, master, recovery_key)`.
pub fn header_with_recovery_entropy(
    passkey: &[u8],
    cost: Cost,
    rng: &mut dyn EntropySource,
) -> Result<([u8; HEADER], Zeroizing<[u8; KEY]>, Zeroizing<[u8; RECOVERY_KEY_BYTES]>), Error> {
    if passkey.is_empty() {
        return Err(Error::PermissionDenied);
    }
    let mut salt = Zeroizing::new([0u8; 32]);
    let mut master = Zeroizing::new([0u8; KEY]);
    let mut recovery_key = Zeroizing::new([0u8; RECOVERY_KEY_BYTES]);
    let mut recovery_salt = Zeroizing::new([0u8; 32]);
    rng.fill_entropy(&mut *salt)?;
    rng.fill_entropy(&mut *master)?;
    rng.fill_entropy(&mut *recovery_key)?;
    rng.fill_entropy(&mut *recovery_salt)?;
    let mut hdr = header(passkey, &salt, &master, cost)?;
    attach_recovery_slot(&mut hdr, &master, &*recovery_key, &recovery_salt, cost)?;
    Ok((hdr, master, recovery_key))
}
/// The cost a header asks for, or why it can't be read.
pub fn cost(h: &[u8]) -> Result<Cost, Error> {
    if h.len() < HEADER || &h[..8] != MAGIC { return Err(Error::NotEncrypted); }
    let word = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().unwrap());
    if word(8) != VERSION { return Err(Error::Corrupt); }
    let c = Cost { memory_kib: word(12), passes: word(16), lanes: word(20) };
    // Bounds that keep a damaged header from asking for a gigabyte or an hour.
    if !(8..=1024 * 1024).contains(&c.memory_kib) || !(1..=16).contains(&c.passes) || !(1..=8).contains(&c.lanes) { return Err(Error::Corrupt); }
    Ok(c)
}
/// The volume's key wrapped in `Zeroizing`, if `password` is the one it was wrapped with.
pub fn unlock_zeroizing(h: &[u8], password: &[u8]) -> Result<Zeroizing<[u8; KEY]>, Error> {
    let cost = cost(h)?;
    let salt: [u8; 32] = h[32..64].try_into().unwrap();
    let mut master = Zeroizing::new([0u8; KEY]);
    master.copy_from_slice(&h[64..128]);
    let k = kek(password, &salt, cost)?;
    Xts::new(&k).decrypt(WRAP_UNIT, &mut *master);
    if check(&master)[..] != h[128..160] { return Err(Error::WrongPassword); }
    Ok(master)
}
/// The volume's key, if `password` is the one it was wrapped with.
pub fn unlock(h: &[u8], password: &[u8]) -> Result<[u8; KEY], Error> {
    unlock_zeroizing(h, password).map(|z| *z)
}
/// Unlocks the volume's master key using its `SEXRCOV1` recovery escrow key.
pub fn unlock_with_recovery_zeroizing(h: &[u8], recovery_key: &[u8]) -> Result<Zeroizing<[u8; KEY]>, Error> {
    let cost = cost(h)?;
    if recovery_key.is_empty() {
        return Err(Error::PermissionDenied);
    }
    if !has_recovery_slot(h) {
        return Err(Error::Corrupt);
    }
    let recovery_salt: [u8; 32] = h[RECOVERY_OFF + 8..RECOVERY_OFF + 40].try_into().unwrap();
    let mut master = Zeroizing::new([0u8; KEY]);
    master.copy_from_slice(&h[RECOVERY_OFF + 40..RECOVERY_END]);
    let k = kek(recovery_key, &recovery_salt, cost)?;
    Xts::new(&k).decrypt(RECOVERY_WRAP_UNIT, &mut *master);
    if check(&master)[..] != h[128..160] {
        return Err(Error::WrongPassword);
    }
    Ok(master)
}
/// The same volume key under a new password (and a new salt), preserving any recovery slot.
pub fn rewrap(h: &[u8], old: &[u8], new: &[u8], salt: &[u8; 32]) -> Result<[u8; HEADER], Error> {
    let master = unlock_zeroizing(h, old)?;
    let mut next = header(new, salt, &master, cost(h)?)?;
    if has_recovery_slot(h) {
        next[RECOVERY_OFF..RECOVERY_END].copy_from_slice(&h[RECOVERY_OFF..RECOVERY_END]);
    }
    Ok(next)
}
/// Rewraps an existing volume header under a new passkey using the recovery key and fail-closed entropy.
pub fn rewrap_with_recovery_entropy(
    h: &[u8],
    recovery_key: &[u8],
    new_passkey: &[u8],
    rng: &mut dyn EntropySource,
) -> Result<[u8; HEADER], Error> {
    if new_passkey.is_empty() {
        return Err(Error::PermissionDenied);
    }
    let cost = cost(h)?;
    let master = unlock_with_recovery_zeroizing(h, recovery_key)?;
    let mut salt = Zeroizing::new([0u8; 32]);
    rng.fill_entropy(&mut *salt)?;
    let mut next = header(new_passkey, &salt, &master, cost)?;
    next[RECOVERY_OFF..RECOVERY_END].copy_from_slice(&h[RECOVERY_OFF..RECOVERY_END]);
    Ok(next)
}
/// Rewraps an existing volume header under a new passkey using fail-closed entropy for the new salt.
pub fn rewrap_with_entropy(
    h: &[u8],
    old: &[u8],
    new: &[u8],
    rng: &mut dyn EntropySource,
) -> Result<[u8; HEADER], Error> {
    if new.is_empty() {
        return Err(Error::PermissionDenied);
    }
    let mut salt = Zeroizing::new([0u8; 32]);
    rng.fill_entropy(&mut *salt)?;
    rewrap(h, old, new, &salt)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sha(b: &[u8]) -> String { Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect() }

    #[test]
    fn xts_matches_an_independent_implementation() {
        // Reference values from OpenSSL (Python `cryptography`, XTS mode, 4096-byte units).
        let key: [u8; 64] = core::array::from_fn(|i| i as u8);
        let plain: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 255) as u8).collect();
        let x = Xts::new(&key);
        for (unit, want) in [(0u64, "96b1135aa7d85b8be88ae0c31c00230fd19de4b815f406a7e55a27a4582454f4"),
                             (1, "6af740bec4675d66aa3ee6b3029fd49c62f5c669aba292f70c11aad90ae03797"),
                             (0x1_2345_6789, "1b9958015f862f3b8e0415dd3ef35a25453053adebcddf544dd00369e953ff51")] {
            let mut d = plain.clone();
            x.encrypt(unit, &mut d);
            assert_eq!(sha(&d), want, "unit {unit}");
            x.decrypt(unit, &mut d);
            assert_eq!(d, plain);
        }
    }
    #[test]
    fn argon2id_matches_an_independent_implementation() {
        let salt16: &[u8] = b"sexcrypt-salt-16";
        let params = argon2::Params::new(256, 2, 1, Some(64)).unwrap();
        let mut out = [0u8; 64];
        argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params).hash_password_into(b"correct horse", salt16, &mut out).unwrap();
        let hex: String = out.iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(hex, "8b6144174e03a72dd5885a1de3c4cf8693ebb4d1825228c3a7244877a1b2e02a217b8ceb65a064f97dd757ce3e8890ac56d298cc9a4ff72bd730987fbe261bb7");
    }
    #[test]
    fn right_password_unlocks_wrong_one_does_not() {
        let cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };
        let master: [u8; KEY] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let h = header(b"hunter2 but longer", &[9; 32], &master, cost).unwrap();
        assert_eq!(unlock(&h, b"hunter2 but longer").unwrap(), master);
        assert_eq!(unlock(&h, b"hunter3 but longer").unwrap_err(), Error::WrongPassword);
        assert_eq!(unlock(&[0u8; HEADER], b"x").unwrap_err(), Error::NotEncrypted);
        let h2 = rewrap(&h, b"hunter2 but longer", b"new one", &[7; 32]).unwrap();
        assert_eq!(unlock(&h2, b"new one").unwrap(), master);
        assert_eq!(unlock(&h2, b"hunter2 but longer").unwrap_err(), Error::WrongPassword);
        // The key itself is nowhere in the header.
        assert!(!h.windows(16).any(|w| w == &master[..16]));
        let mut bad = h;
        bad[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(unlock(&bad, b"hunter2 but longer").unwrap_err(), Error::Corrupt);
    }
}
