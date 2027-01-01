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

use aes::cipher::{
    consts::U16,
    inout::InOutBuf,
    typenum::Unsigned,
    BlockBackend, BlockClosure, BlockDecrypt, BlockEncrypt, BlockSizeUser, KeyInit,
};
use aes::{Aes256, Aes256Enc, Block};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

pub const MAGIC: &[u8; 8] = b"SEXCRYPT";
pub const VERSION: u32 = 1;
/// Bytes of header at the start of an encrypted volume; data follows.
pub const HEADER: usize = 4096;
pub const KEY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No SEXCRYPT header: not an encrypted volume.
    NotEncrypted,
    WrongPassword,
    /// A header we can't read (another version, impossible parameters).
    Corrupt,
    /// Not enough memory for the key derivation the header asks for.
    NoMemory,
}

/// Argon2id cost: memory in KiB, passes, lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost { pub memory_kib: u32, pub passes: u32, pub lanes: u32 }
impl Cost {
    /// About a second on one core of a laptop; more under QEMU's software CPU.
    pub const DEFAULT: Cost = Cost { memory_kib: 64 * 1024, passes: 3, lanes: 1 };
    /// For a service whose memory is small: 16 MiB, more passes (RFC 9106's second
    /// recommended option scaled down, still far above what a GPU farm likes).
    pub const SMALL: Cost = Cost { memory_kib: 16 * 1024, passes: 4, lanes: 1 };
}

/// Multiply a 128-bit little-endian XTS tweak by `x` in GF(2^128)
/// modulo `x^128 + x^7 + x^2 + x + 1` (IEEE 1619). Constant-time and branchless.
#[inline(always)]
fn mul_alpha(t: u128) -> u128 {
    let carry = ((t as i128) >> 127) as u128;
    (t << 1) ^ (carry & 0x87)
}

#[inline(always)]
fn xor_block_inplace(blk: &mut [u8], tweak: u128) {
    let v = u128::from_le_bytes(blk.try_into().unwrap()) ^ tweak;
    blk.copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn proc_blocks_buf<B: BlockBackend<BlockSize = U16>>(backend: &mut B, blocks: &mut [Block]) {
    if B::ParBlocksSize::USIZE > 1 {
        let (chunks, tail) = InOutBuf::from(blocks).into_chunks();
        for chunk in chunks {
            backend.proc_par_blocks(chunk);
        }
        if !tail.is_empty() {
            backend.proc_tail_blocks(tail);
        }
    } else {
        for block in blocks {
            backend.proc_block_inplace(block);
        }
    }
}

/// Process a 16-byte-aligned XTS slice in place directly on `data` (zero stack block copies
/// on the aligned fast path) and return the next tweak `t * alpha^(data.len() / 16)`.
#[inline(always)]
fn proc_xts_aligned<B: BlockBackend<BlockSize = U16>>(
    backend: &mut B,
    mut t: u128,
    data: &mut [u8],
) -> u128 {
    if B::ParBlocksSize::USIZE >= 8 {
        // 8-block (128 B) zero-copy in-place loop for AES-NI / ARMv8 pipelines.
        let mut tweaks = [0u128; 8];
        let mut chunks = data.chunks_exact_mut(128);
        for chunk in &mut chunks {
            for (blk, tw) in chunk.chunks_exact_mut(16).zip(&mut tweaks) {
                *tw = t;
                xor_block_inplace(blk, t);
                t = mul_alpha(t);
            }
            let (blocks, _) = InOutBuf::from(&mut chunk[..]).into_chunks::<U16>();
            let (par, tail) = blocks.into_chunks::<B::ParBlocksSize>();
            for p in par {
                backend.proc_par_blocks(p);
            }
            if !tail.is_empty() {
                backend.proc_tail_blocks(tail);
            }
            for (blk, &tw) in chunk.chunks_exact_mut(16).zip(&tweaks) {
                xor_block_inplace(blk, tw);
            }
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let n = rem.len() / 16;
            if n == 1 {
                xor_block_inplace(rem, t);
                let (mut blocks, _) = InOutBuf::from(&mut rem[..]).into_chunks::<U16>();
                backend.proc_block(blocks.get(0));
                xor_block_inplace(rem, t);
                t = mul_alpha(t);
            } else {
                let mut bufs = [Block::default(); 8];
                for ((blk, buf), tw) in rem
                    .chunks_exact(16)
                    .zip(&mut bufs[..n])
                    .zip(&mut tweaks[..n])
                {
                    *tw = t;
                    let v = u128::from_le_bytes(blk.try_into().unwrap()) ^ t;
                    buf.copy_from_slice(&v.to_le_bytes());
                    t = mul_alpha(t);
                }
                let pad = if n >= 4 && B::ParBlocksSize::USIZE == 8 { 8 } else { n };
                proc_blocks_buf(backend, &mut bufs[..pad]);
                for ((blk, buf), &tw) in rem
                    .chunks_exact_mut(16)
                    .zip(&bufs[..n])
                    .zip(&tweaks[..n])
                {
                    let v = u128::from_le_bytes(buf.as_slice().try_into().unwrap()) ^ tw;
                    blk.copy_from_slice(&v.to_le_bytes());
                }
                for b in &mut bufs[..n] {
                    b.as_mut_slice().zeroize();
                }
            }
        }
        tweaks.zeroize();
    } else if B::ParBlocksSize::USIZE == 4 {
        // 4-block (64 B) zero-copy in-place loop for 64-bit fixslice software AES.
        let mut tweaks = [0u128; 4];
        let mut chunks = data.chunks_exact_mut(64);
        for chunk in &mut chunks {
            for (blk, tw) in chunk.chunks_exact_mut(16).zip(&mut tweaks) {
                *tw = t;
                xor_block_inplace(blk, t);
                t = mul_alpha(t);
            }
            let (blocks, _) = InOutBuf::from(&mut chunk[..]).into_chunks::<U16>();
            let (par, tail) = blocks.into_chunks::<B::ParBlocksSize>();
            for p in par {
                backend.proc_par_blocks(p);
            }
            if !tail.is_empty() {
                backend.proc_tail_blocks(tail);
            }
            for (blk, &tw) in chunk.chunks_exact_mut(16).zip(&tweaks) {
                xor_block_inplace(blk, tw);
            }
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let n = rem.len() / 16;
            if n == 1 {
                xor_block_inplace(rem, t);
                let (mut blocks, _) = InOutBuf::from(&mut rem[..]).into_chunks::<U16>();
                backend.proc_block(blocks.get(0));
                xor_block_inplace(rem, t);
                t = mul_alpha(t);
            } else {
                // Fixslice64 always evaluates 4 lanes at once; pad 2..3 blocks to 4.
                let mut bufs = [Block::default(); 4];
                for ((blk, buf), tw) in rem
                    .chunks_exact(16)
                    .zip(&mut bufs[..n])
                    .zip(&mut tweaks[..n])
                {
                    *tw = t;
                    let v = u128::from_le_bytes(blk.try_into().unwrap()) ^ t;
                    buf.copy_from_slice(&v.to_le_bytes());
                    t = mul_alpha(t);
                }
                proc_blocks_buf(backend, &mut bufs);
                for ((blk, buf), &tw) in rem
                    .chunks_exact_mut(16)
                    .zip(&bufs[..n])
                    .zip(&tweaks[..n])
                {
                    let v = u128::from_le_bytes(buf.as_slice().try_into().unwrap()) ^ tw;
                    blk.copy_from_slice(&v.to_le_bytes());
                }
                for b in &mut bufs[..n] {
                    b.as_mut_slice().zeroize();
                }
            }
        }
        tweaks.zeroize();
    } else {
        for blk in data.chunks_exact_mut(16) {
            xor_block_inplace(blk, t);
            let (mut blocks, _) = InOutBuf::from(&mut *blk).into_chunks::<U16>();
            backend.proc_block(blocks.get(0));
            xor_block_inplace(blk, t);
            t = mul_alpha(t);
        }
    }
    t
}

struct XtsRun<'a> {
    tweak: u128,
    data: &'a mut [u8],
}

impl BlockSizeUser for XtsRun<'_> {
    type BlockSize = U16;
}

impl BlockClosure for XtsRun<'_> {
    #[inline(always)]
    fn call<B: BlockBackend<BlockSize = U16>>(mut self, backend: &mut B) {
        let mut t = proc_xts_aligned(backend, self.tweak, self.data);
        t.zeroize();
        self.tweak.zeroize();
    }
}

struct XtsUnitsRun<'a> {
    tweaks: [u128; 8],
    count: usize,
    unit_len: usize,
    data: &'a mut [u8],
}

impl BlockSizeUser for XtsUnitsRun<'_> {
    type BlockSize = U16;
}

impl BlockClosure for XtsUnitsRun<'_> {
    #[inline(always)]
    fn call<B: BlockBackend<BlockSize = U16>>(mut self, backend: &mut B) {
        for (unit_data, &tweak) in self
            .data
            .chunks_exact_mut(self.unit_len)
            .zip(&self.tweaks[..self.count])
        {
            let mut end_t = proc_xts_aligned(backend, tweak, unit_data);
            end_t.zeroize();
        }
        self.tweaks.zeroize();
    }
}

struct XtsCtsRun<'a> {
    tweak: u128,
    data: &'a mut [u8],
    enc: bool,
}

impl BlockSizeUser for XtsCtsRun<'_> {
    type BlockSize = U16;
}

impl BlockClosure for XtsCtsRun<'_> {
    #[inline(always)]
    fn call<B: BlockBackend<BlockSize = U16>>(mut self, backend: &mut B) {
        let rem = self.data.len() % 16;
        if rem == 0 {
            let mut end_t = proc_xts_aligned(backend, self.tweak, self.data);
            end_t.zeroize();
            self.tweak.zeroize();
            return;
        }
        let prefix_len = self.data.len() - 16 - rem;
        let (prefix, tail) = self.data.split_at_mut(prefix_len);
        let mut t_prev = proc_xts_aligned(backend, self.tweak, prefix);
        let mut t_last = mul_alpha(t_prev);
        let (penult, partial) = tail.split_at_mut(16);

        let mut cc = Block::default();
        let mut pp = Block::default();
        if self.enc {
            // IEEE 1619 Section 5.2: CC = XTS_Enc(P_{m-1}, T_{m-1})
            let v = u128::from_le_bytes(penult.try_into().unwrap()) ^ t_prev;
            cc.copy_from_slice(&v.to_le_bytes());
            backend.proc_block_inplace(&mut cc);
            let cc_u128 = u128::from_le_bytes(cc.as_slice().try_into().unwrap()) ^ t_prev;
            cc.copy_from_slice(&cc_u128.to_le_bytes());

            // PP = P_m || CC[rem..16]; C_m = CC[..rem]
            pp[..rem].copy_from_slice(partial);
            pp[rem..].copy_from_slice(&cc[rem..]);
            partial.copy_from_slice(&cc[..rem]);

            // C_{m-1} = XTS_Enc(PP, T_m)
            let v = u128::from_le_bytes(pp.as_slice().try_into().unwrap()) ^ t_last;
            pp.copy_from_slice(&v.to_le_bytes());
            backend.proc_block_inplace(&mut pp);
            let c_prev = u128::from_le_bytes(pp.as_slice().try_into().unwrap()) ^ t_last;
            penult.copy_from_slice(&c_prev.to_le_bytes());
        } else {
            // IEEE 1619 Section 5.3: PP = XTS_Dec(C_{m-1}, T_m)
            let v = u128::from_le_bytes(penult.try_into().unwrap()) ^ t_last;
            pp.copy_from_slice(&v.to_le_bytes());
            backend.proc_block_inplace(&mut pp);
            let pp_u128 = u128::from_le_bytes(pp.as_slice().try_into().unwrap()) ^ t_last;
            pp.copy_from_slice(&pp_u128.to_le_bytes());

            // CC = C_m || PP[rem..16]; P_m = PP[..rem]
            cc[..rem].copy_from_slice(partial);
            cc[rem..].copy_from_slice(&pp[rem..]);
            partial.copy_from_slice(&pp[..rem]);

            // P_{m-1} = XTS_Dec(CC, T_{m-1})
            let v = u128::from_le_bytes(cc.as_slice().try_into().unwrap()) ^ t_prev;
            cc.copy_from_slice(&v.to_le_bytes());
            backend.proc_block_inplace(&mut cc);
            let p_prev = u128::from_le_bytes(cc.as_slice().try_into().unwrap()) ^ t_prev;
            penult.copy_from_slice(&p_prev.to_le_bytes());
        }

        cc.as_mut_slice().zeroize();
        pp.as_mut_slice().zeroize();
        t_prev.zeroize();
        t_last.zeroize();
        self.tweak.zeroize();
    }
}

/// XTS-AES-256 with a 512-bit key: the first half encrypts/decrypts data blocks,
/// the second encrypts tweaks (encrypt-only schedule).
/// Dropping it wipes all round keys (the `aes` crate's `zeroize` feature).
pub struct Xts {
    data: Aes256,
    tweak: Aes256Enc,
}

impl ZeroizeOnDrop for Xts {}

impl Xts {
    pub fn new(key: &[u8; KEY]) -> Xts {
        Xts {
            data: Aes256::new_from_slice(&key[..32]).unwrap(),
            tweak: Aes256Enc::new_from_slice(&key[32..]).unwrap(),
        }
    }
    #[inline(always)]
    fn first_tweak(&self, unit: u64) -> u128 {
        let mut b = Block::default();
        b[..8].copy_from_slice(&unit.to_le_bytes());
        self.tweak.encrypt_block(&mut b);
        let t = u128::from_le_bytes(b.as_slice().try_into().unwrap());
        b.as_mut_slice().zeroize();
        t
    }
    /// Encrypts one data unit (a block) in place; `data.len()` is a multiple of 16.
    pub fn encrypt(&self, unit: u64, data: &mut [u8]) {
        self.run(unit, data, true)
    }
    pub fn decrypt(&self, unit: u64, data: &mut [u8]) {
        self.run(unit, data, false)
    }
    /// Encrypts one data unit of any length `>= 16` in place using IEEE 1619 XTS-AES-256
    /// with ciphertext stealing (CTS) when `data.len()` is not a multiple of 16.
    pub fn encrypt_cts(&self, unit: u64, data: &mut [u8]) {
        self.run_cts(unit, data, true)
    }
    /// Decrypts one data unit of any length `>= 16` in place using IEEE 1619 XTS-AES-256
    /// with ciphertext stealing (CTS) when `data.len()` is not a multiple of 16.
    pub fn decrypt_cts(&self, unit: u64, data: &mut [u8]) {
        self.run_cts(unit, data, false)
    }
    /// Encrypts consecutive fixed-size data units in place starting at `start_unit`.
    /// `unit_len` must be a non-zero multiple of 16 and `data.len()` a multiple of `unit_len`.
    /// Batches up to 8 sector tweaks per AES call and enters the data AES backend once per batch.
    pub fn encrypt_units(&self, start_unit: u64, unit_len: usize, data: &mut [u8]) {
        self.run_units(start_unit, unit_len, data, true)
    }
    /// Decrypts consecutive fixed-size data units in place starting at `start_unit`.
    /// `unit_len` must be a non-zero multiple of 16 and `data.len()` a multiple of `unit_len`.
    pub fn decrypt_units(&self, start_unit: u64, unit_len: usize, data: &mut [u8]) {
        self.run_units(start_unit, unit_len, data, false)
    }
    fn run(&self, unit: u64, data: &mut [u8], enc: bool) {
        assert!(data.len() % 16 == 0 && !data.is_empty());
        let runner = XtsRun {
            tweak: self.first_tweak(unit),
            data,
        };
        if enc {
            self.data.encrypt_with_backend(runner);
        } else {
            self.data.decrypt_with_backend(runner);
        }
    }
    fn run_cts(&self, unit: u64, data: &mut [u8], enc: bool) {
        assert!(data.len() >= 16);
        let runner = XtsCtsRun {
            tweak: self.first_tweak(unit),
            data,
            enc,
        };
        if enc {
            self.data.encrypt_with_backend(runner);
        } else {
            self.data.decrypt_with_backend(runner);
        }
    }
    fn run_units(&self, start_unit: u64, unit_len: usize, data: &mut [u8], enc: bool) {
        assert!(unit_len > 0 && unit_len % 16 == 0 && data.len() % unit_len == 0);
        if data.is_empty() {
            return;
        }
        let batch_bytes = unit_len.checked_mul(8).unwrap_or(unit_len);
        let mut unit = start_unit;
        let mut tweak_blocks = [Block::default(); 8];
        for batch in data.chunks_mut(batch_bytes) {
            let count = batch.len() / unit_len;
            for b in &mut tweak_blocks[..count] {
                *b = Block::default();
                b[..8].copy_from_slice(&unit.to_le_bytes());
                unit = unit.wrapping_add(1);
            }
            let pad = if count > 4 {
                8
            } else if count > 1 {
                4
            } else {
                1
            };
            for b in &mut tweak_blocks[count..pad] {
                *b = Block::default();
            }
            self.tweak.encrypt_blocks(&mut tweak_blocks[..pad]);
            let mut tweaks = [0u128; 8];
            for (tw, blk) in tweaks[..count].iter_mut().zip(&tweak_blocks[..count]) {
                *tw = u128::from_le_bytes(blk.as_slice().try_into().unwrap());
            }
            let runner = XtsUnitsRun {
                tweaks,
                count,
                unit_len,
                data: batch,
            };
            if enc {
                self.data.encrypt_with_backend(runner);
            } else {
                self.data.decrypt_with_backend(runner);
            }
        }
        for b in &mut tweak_blocks {
            b.as_mut_slice().zeroize();
        }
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
    let done = a.hash_password_into_with_memory(password, salt, &mut out[..], &mut blocks[..]);
    // The last block written gives the key away: wipe the lot before it goes back to the heap.
    blocks.iter_mut().for_each(Zeroize::zeroize);
    done.map_err(|_| Error::Corrupt)?;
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
    Xts::new(&*kek(password, salt, cost)?).encrypt(WRAP_UNIT, &mut wrapped[..]);
    h[64..128].copy_from_slice(&wrapped[..]);
    h[128..160].copy_from_slice(&check(master));
    Ok(())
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
/// The volume's key, if `password` is the one it was wrapped with. The caller's to wipe.
pub fn unlock(h: &[u8], password: &[u8]) -> Result<[u8; KEY], Error> {
    let cost = cost(h)?;
    let salt: [u8; 32] = h[32..64].try_into().unwrap();
    let mut master: Zeroizing<[u8; KEY]> = Zeroizing::new(h[64..128].try_into().unwrap());
    Xts::new(&*kek(password, &salt, cost)?).decrypt(WRAP_UNIT, &mut master[..]);
    if !bool::from(check(&master)[..].ct_eq(&h[128..160])) { return Err(Error::WrongPassword); }
    Ok(*master)
}
/// The same volume key under a new password (and a new salt).
pub fn rewrap(h: &[u8], old: &[u8], new: &[u8], salt: &[u8; 32]) -> Result<[u8; HEADER], Error> {
    let master = Zeroizing::new(unlock(h, old)?);
    header(new, salt, &master, cost(h)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sha(b: &[u8]) -> String { Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect() }

    #[test]
    fn mul_alpha_matches_bytewise_gf128() {
        fn bytewise(mut t: [u8; 16]) -> [u8; 16] {
            let carry = t[15] >> 7;
            for i in (1..16).rev() {
                t[i] = (t[i] << 1) | (t[i - 1] >> 7);
            }
            t[0] = (t[0] << 1) ^ (carry * 0x87);
            t
        }
        fn check_one(t: [u8; 16]) {
            let got = mul_alpha(u128::from_le_bytes(t)).to_le_bytes();
            assert_eq!(got, bytewise(t), "mismatch for {t:02x?}");
        }
        // Corner cases: all-zeros, all-ones, bit 127 = 1, bit 63 = 1, both = 1.
        check_one([0u8; 16]);
        check_one([0xffu8; 16]);
        let mut bit127 = [0u8; 16];
        bit127[15] = 0x80;
        check_one(bit127);
        let mut bit63 = [0u8; 16];
        bit63[7] = 0x80;
        check_one(bit63);
        let mut both = [0u8; 16];
        both[7] = 0x80;
        both[15] = 0x80;
        check_one(both);
        // Every single bit position 0..128.
        for bit in 0..128 {
            let mut single = [0u8; 16];
            single[bit / 8] = 1u8 << (bit % 8);
            check_one(single);
        }
        // Chained sequence exercising carries across 1024 consecutive multiplies.
        let mut cur = [0x5au8; 16];
        for _ in 0..1024 {
            check_one(cur);
            cur = bytewise(cur);
        }
    }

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
    /// Compile-time: what is wiped on drop stays so.
    #[test]
    fn keys_are_wiped_on_drop() {
        fn wiped<T: zeroize::ZeroizeOnDrop>() {}
        wiped::<Aes256>();
        wiped::<Aes256Enc>();
        wiped::<Xts>();
        wiped::<Zeroizing<[u8; KEY]>>();
        let cost = Cost { memory_kib: 64, passes: 1, lanes: 1 };
        let _: Zeroizing<[u8; KEY]> = kek(b"pw", &[1; 32], cost).unwrap();
        // Every byte of the check counts.
        let h = header(b"pw", &[1; 32], &[3; KEY], cost).unwrap();
        for at in 128..160 {
            let mut bad = h;
            bad[at] ^= 1;
            assert_eq!(unlock(&bad, b"pw"), Err(Error::WrongPassword));
        }
    }
}
