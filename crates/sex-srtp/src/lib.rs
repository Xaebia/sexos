// SPDX-License-Identifier: GPL-3.0-only
//! SRTP and SRTCP for WebRTC media (RFC 3711, RFC 7714). No I/O: a packet goes in, the
//! protected or opened packet comes out.
//!
//! Profiles are the ones DTLS-SRTP negotiates (RFC 5764 use_srtp): AES-128 counter mode with
//! an 80- or 32-bit HMAC-SHA1 tag, and AEAD AES-128-GCM. One `Context` holds one direction's
//! master key and salt; a WebRTC session has two, one to send and one to receive.
//!
//! Each SSRC has its own rollover counter (RFC 3711 3.3.1, the index guess of Appendix A) and
//! a 64-packet replay window. Tags are compared in constant time.
#![cfg_attr(not(test), no_std)]
extern crate alloc;

use aes::cipher::{BlockEncrypt, KeyInit};
use aes::{Aes128, Block};
use aes_gcm::aead::{AeadInPlace, KeyInit as AeadKeyInit};
use aes_gcm::{Aes128Gcm, Nonce, Tag};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use subtle::ConstantTimeEq;

/// DTLS-SRTP protection profiles (RFC 5764 4.1.2, RFC 7714 14.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Aes128CmHmacSha1_80,
    Aes128CmHmacSha1_32,
    AeadAes128Gcm,
}

impl Profile {
    /// The use_srtp profile number.
    pub fn id(self) -> u16 {
        match self {
            Profile::Aes128CmHmacSha1_80 => 0x0001,
            Profile::Aes128CmHmacSha1_32 => 0x0002,
            Profile::AeadAes128Gcm => 0x0007,
        }
    }
    pub fn from_id(id: u16) -> Option<Profile> {
        match id {
            0x0001 => Some(Profile::Aes128CmHmacSha1_80),
            0x0002 => Some(Profile::Aes128CmHmacSha1_32),
            0x0007 => Some(Profile::AeadAes128Gcm),
            _ => None,
        }
    }
    pub fn key_len(self) -> usize {
        16
    }
    pub fn salt_len(self) -> usize {
        match self {
            Profile::AeadAes128Gcm => 12,
            _ => 14,
        }
    }
    /// Bytes added to an RTP packet.
    pub fn rtp_overhead(self) -> usize {
        match self {
            Profile::Aes128CmHmacSha1_80 => 10,
            Profile::Aes128CmHmacSha1_32 => 4,
            Profile::AeadAes128Gcm => 16,
        }
    }
    /// Bytes added to an RTCP packet (tag and the E|index word).
    pub fn rtcp_overhead(self) -> usize {
        match self {
            Profile::AeadAes128Gcm => 16 + 4,
            _ => 10 + 4,
        }
    }
    fn gcm(self) -> bool {
        self == Profile::AeadAes128Gcm
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Too short or not version 2.
    Malformed,
    /// Tag did not match.
    Auth,
    /// Seen before or older than the window.
    Replay,
    /// Master key or salt of the wrong length.
    KeyLength,
    /// Packet index space exhausted (or would underflow ROC 0).
    IndexExhausted,
    /// Context already tracks the maximum number of distinct SSRCs.
    StreamLimit,
}

/// Upper bound on distinct SSRCs tracked by a single `Context`.
/// Caps memory even under authenticated SSRC flooding while leaving ample headroom for WebRTC.
const MAX_STREAMS: usize = 1024;
/// Highest legal 31-bit SRTCP packet index (RFC 3711 §3.4).
const MAX_SRTCP_INDEX: u32 = 0x7fff_ffff;
/// Max encrypted payload bytes under AES-CM so the 16-bit block counter in `iv[14..16]`
/// (`2^16 * 16 = 1 MiB`) never carries into `iv[13]` (RFC 3711 §4.1.1).
const MAX_CM_PAYLOAD: usize = 1 << 20;

/// A 64-packet sliding window over a stream's packet index.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayWindow {
    top: u64,
    bits: u64,
    any: bool,
}

impl ReplayWindow {
    #[inline]
    pub fn check(&self, index: u64) -> bool {
        if !self.any || index > self.top {
            return true;
        }
        let back = self.top - index;
        back < 64 && self.bits & (1u64 << back) == 0
    }
    /// Mark an index seen. Call only after the tag checked out.
    #[inline]
    pub fn accept(&mut self, index: u64) {
        if !self.any {
            self.any = true;
            self.top = index;
            self.bits = 1;
        } else if index > self.top {
            let shift = index - self.top;
            self.bits = if shift >= 64 { 0 } else { self.bits << shift };
            self.bits |= 1;
            self.top = index;
        } else {
            let back = self.top - index;
            if back < 64 {
                self.bits |= 1u64 << back;
            }
        }
    }
}

/// Compact precomputed HMAC-SHA1 key storing only the 40-byte inner and outer SHA-1 midstates.
#[derive(Clone, Copy)]
struct HmacSha1Key {
    ipad: [u32; 5],
    opad: [u32; 5],
}

const SHA1_INIT: [u32; 5] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0];

#[inline]
fn sha1_compress(state: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 16];
    for i in 0..16 {
        let o = i * 4;
        w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }
    let [mut a, mut b, mut c, mut d, mut e] = *state;

    macro_rules! msg_ext {
        ($i:expr) => {{
            let idx = $i & 15;
            let x = w[(idx + 13) & 15] ^ w[(idx + 8) & 15] ^ w[(idx + 2) & 15] ^ w[idx];
            let v = x.rotate_left(1);
            w[idx] = v;
            v
        }};
    }
    macro_rules! r0 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $w:expr) => {
            $e = $e
                .wrapping_add($a.rotate_left(5))
                .wrapping_add((($c ^ $d) & $b) ^ $d)
                .wrapping_add(0x5a82_7999)
                .wrapping_add($w);
            $b = $b.rotate_left(30);
        };
    }
    macro_rules! r1 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $w:expr) => {
            $e = $e
                .wrapping_add($a.rotate_left(5))
                .wrapping_add($b ^ $c ^ $d)
                .wrapping_add(0x6ed9_eba1)
                .wrapping_add($w);
            $b = $b.rotate_left(30);
        };
    }
    macro_rules! r2 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $w:expr) => {
            $e = $e
                .wrapping_add($a.rotate_left(5))
                .wrapping_add(($b & $c) | ($d & ($b | $c)))
                .wrapping_add(0x8f1b_bcdc)
                .wrapping_add($w);
            $b = $b.rotate_left(30);
        };
    }
    macro_rules! r3 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $w:expr) => {
            $e = $e
                .wrapping_add($a.rotate_left(5))
                .wrapping_add($b ^ $c ^ $d)
                .wrapping_add(0xca62_c1d6)
                .wrapping_add($w);
            $b = $b.rotate_left(30);
        };
    }

    // Rounds 0..16
    r0!(a, b, c, d, e, w[0]);  r0!(e, a, b, c, d, w[1]);  r0!(d, e, a, b, c, w[2]);  r0!(c, d, e, a, b, w[3]);
    r0!(b, c, d, e, a, w[4]);  r0!(a, b, c, d, e, w[5]);  r0!(e, a, b, c, d, w[6]);  r0!(d, e, a, b, c, w[7]);
    r0!(c, d, e, a, b, w[8]);  r0!(b, c, d, e, a, w[9]);  r0!(a, b, c, d, e, w[10]); r0!(e, a, b, c, d, w[11]);
    r0!(d, e, a, b, c, w[12]); r0!(c, d, e, a, b, w[13]); r0!(b, c, d, e, a, w[14]); r0!(a, b, c, d, e, w[15]);
    // Rounds 16..20
    r0!(e, a, b, c, d, msg_ext!(16)); r0!(d, e, a, b, c, msg_ext!(17));
    r0!(c, d, e, a, b, msg_ext!(18)); r0!(b, c, d, e, a, msg_ext!(19));
    // Rounds 20..40
    r1!(a, b, c, d, e, msg_ext!(20)); r1!(e, a, b, c, d, msg_ext!(21)); r1!(d, e, a, b, c, msg_ext!(22)); r1!(c, d, e, a, b, msg_ext!(23));
    r1!(b, c, d, e, a, msg_ext!(24)); r1!(a, b, c, d, e, msg_ext!(25)); r1!(e, a, b, c, d, msg_ext!(26)); r1!(d, e, a, b, c, msg_ext!(27));
    r1!(c, d, e, a, b, msg_ext!(28)); r1!(b, c, d, e, a, msg_ext!(29)); r1!(a, b, c, d, e, msg_ext!(30)); r1!(e, a, b, c, d, msg_ext!(31));
    r1!(d, e, a, b, c, msg_ext!(32)); r1!(c, d, e, a, b, msg_ext!(33)); r1!(b, c, d, e, a, msg_ext!(34)); r1!(a, b, c, d, e, msg_ext!(35));
    r1!(e, a, b, c, d, msg_ext!(36)); r1!(d, e, a, b, c, msg_ext!(37)); r1!(c, d, e, a, b, msg_ext!(38)); r1!(b, c, d, e, a, msg_ext!(39));
    // Rounds 40..60
    r2!(a, b, c, d, e, msg_ext!(40)); r2!(e, a, b, c, d, msg_ext!(41)); r2!(d, e, a, b, c, msg_ext!(42)); r2!(c, d, e, a, b, msg_ext!(43));
    r2!(b, c, d, e, a, msg_ext!(44)); r2!(a, b, c, d, e, msg_ext!(45)); r2!(e, a, b, c, d, msg_ext!(46)); r2!(d, e, a, b, c, msg_ext!(47));
    r2!(c, d, e, a, b, msg_ext!(48)); r2!(b, c, d, e, a, msg_ext!(49)); r2!(a, b, c, d, e, msg_ext!(50)); r2!(e, a, b, c, d, msg_ext!(51));
    r2!(d, e, a, b, c, msg_ext!(52)); r2!(c, d, e, a, b, msg_ext!(53)); r2!(b, c, d, e, a, msg_ext!(54)); r2!(a, b, c, d, e, msg_ext!(55));
    r2!(e, a, b, c, d, msg_ext!(56)); r2!(d, e, a, b, c, msg_ext!(57)); r2!(c, d, e, a, b, msg_ext!(58)); r2!(b, c, d, e, a, msg_ext!(59));
    // Rounds 60..80
    r3!(a, b, c, d, e, msg_ext!(60)); r3!(e, a, b, c, d, msg_ext!(61)); r3!(d, e, a, b, c, msg_ext!(62)); r3!(c, d, e, a, b, msg_ext!(63));
    r3!(b, c, d, e, a, msg_ext!(64)); r3!(a, b, c, d, e, msg_ext!(65)); r3!(e, a, b, c, d, msg_ext!(66)); r3!(d, e, a, b, c, msg_ext!(67));
    r3!(c, d, e, a, b, msg_ext!(68)); r3!(b, c, d, e, a, msg_ext!(69)); r3!(a, b, c, d, e, msg_ext!(70)); r3!(e, a, b, c, d, msg_ext!(71));
    r3!(d, e, a, b, c, msg_ext!(72)); r3!(c, d, e, a, b, msg_ext!(73)); r3!(b, c, d, e, a, msg_ext!(74)); r3!(a, b, c, d, e, msg_ext!(75));
    macro_rules! msg_ext_last {
        ($i:expr) => {{
            let idx = $i & 15;
            (w[(idx + 13) & 15] ^ w[(idx + 8) & 15] ^ w[(idx + 2) & 15] ^ w[idx]).rotate_left(1)
        }};
    }
    r3!(e, a, b, c, d, msg_ext!(76)); r3!(d, e, a, b, c, msg_ext_last!(77)); r3!(c, d, e, a, b, msg_ext_last!(78)); r3!(b, c, d, e, a, msg_ext_last!(79));

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
}

impl HmacSha1Key {
    fn new(key: &[u8; 20]) -> Self {
        let mut ipad_blk = [0x36u8; 64];
        let mut opad_blk = [0x5cu8; 64];
        for i in 0..20 {
            ipad_blk[i] ^= key[i];
            opad_blk[i] ^= key[i];
        }
        let mut ipad = SHA1_INIT;
        let mut opad = SHA1_INIT;
        sha1_compress(&mut ipad, &ipad_blk);
        sha1_compress(&mut opad, &opad_blk);
        Self { ipad, opad }
    }

    #[inline]
    fn finish_with_inner(&self, inner: [u32; 5]) -> [u8; 20] {
        let mut outer_blk = [0u8; 64];
        for (i, &word) in inner.iter().enumerate() {
            outer_blk[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        outer_blk[20] = 0x80;
        // Total outer message length: 64-byte opad + 20-byte inner hash = 84 bytes = 672 bits.
        outer_blk[56..64].copy_from_slice(&(672u64).to_be_bytes());
        let mut out_state = self.opad;
        sha1_compress(&mut out_state, &outer_blk);
        let mut tag = [0u8; 20];
        for (i, &word) in out_state.iter().enumerate() {
            tag[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        tag
    }

    #[inline]
    fn mac_two(&self, a: &[u8], b: &[u8]) -> [u8; 20] {
        let mut state = self.ipad;
        let mut chunks = a.chunks_exact(64);
        for blk in &mut chunks {
            let arr: &[u8; 64] = blk.try_into().unwrap();
            sha1_compress(&mut state, arr);
        }
        let rem = chunks.remainder();
        let mut tail = [0u8; 64];
        let mut pos = rem.len();
        tail[..pos].copy_from_slice(rem);
        // Append `b` (4-byte ROC or empty).
        if !b.is_empty() {
            let mut off = 0usize;
            if pos + b.len() >= 64 {
                let take = 64 - pos;
                tail[pos..64].copy_from_slice(&b[..take]);
                sha1_compress(&mut state, &tail);
                off = take;
                pos = 0;
                while off + 64 <= b.len() {
                    let arr: &[u8; 64] = b[off..off + 64].try_into().unwrap();
                    sha1_compress(&mut state, arr);
                    off += 64;
                }
            }
            let left = b.len() - off;
            tail[pos..pos + left].copy_from_slice(&b[off..]);
            pos += left;
        }
        let total_bits = ((64u64).wrapping_add(a.len() as u64).wrapping_add(b.len() as u64)) << 3;
        tail[pos] = 0x80;
        pos += 1;
        if pos > 56 {
            tail[pos..64].fill(0);
            sha1_compress(&mut state, &tail);
            tail.fill(0);
        } else {
            tail[pos..56].fill(0);
        }
        tail[56..64].copy_from_slice(&total_bits.to_be_bytes());
        sha1_compress(&mut state, &tail);
        self.finish_with_inner(state)
    }
}

/// Profile-specific cipher and authentication state (invalid states unrepresentable).
enum Mode {
    Gcm(Aes128Gcm),
    Cm { aes: Aes128, auth: HmacSha1Key },
}

/// Session keys for one of SRTP or SRTCP.
struct Keys {
    mode: Mode,
    /// Pre-packed 14-byte salt shifted into high 112 bits of big-endian u128 for O(1) AES-CM IV.
    salt_cm: u128,
    /// 12-byte salt for AES-GCM IV construction.
    salt_gcm: [u8; 12],
}

#[inline]
fn xor_block16(dst: &mut [u8], ks: &[u8; 16]) {
    let a = u128::from_ne_bytes(dst.try_into().unwrap());
    let b = u128::from_ne_bytes(*ks);
    dst.copy_from_slice(&(a ^ b).to_ne_bytes());
}

/// AES-CM keystream XOR (RFC 3711 4.1.1): counter block is IV, incremented as one 128-bit
/// big-endian number. Batched 8 blocks at a time so fixslice64 saturates all parallel lanes.
#[inline]
fn aes_cm_ctr(aes: &Aes128, mut ctr: u128, data: &mut [u8]) {
    let mut blocks = [Block::default(); 8];
    let mut chunks = data.chunks_exact_mut(128);
    for chunk in &mut chunks {
        for b in &mut blocks {
            *b = Block::from(ctr.to_be_bytes());
            ctr = ctr.wrapping_add(1);
        }
        aes.encrypt_blocks(&mut blocks);
        for (dst, ks) in chunk.chunks_exact_mut(16).zip(&blocks) {
            let ks_arr: &[u8; 16] = ks.as_slice().try_into().unwrap();
            xor_block16(dst, ks_arr);
        }
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let n = rem.len().div_ceil(16);
        for b in &mut blocks[..n] {
            *b = Block::from(ctr.to_be_bytes());
            ctr = ctr.wrapping_add(1);
        }
        // Round up to a multiple of 4 blocks so fixslice64 encrypts 2-3 remainder blocks
        // in a single parallel 4-block pass instead of 2-3 serial single-block passes.
        let batch = (n + 3) & !3;
        aes.encrypt_blocks(&mut blocks[..batch]);
        let full = rem.len() / 16;
        for (dst, ks) in rem[..full * 16].chunks_exact_mut(16).zip(&blocks[..full]) {
            let ks_arr: &[u8; 16] = ks.as_slice().try_into().unwrap();
            xor_block16(dst, ks_arr);
        }
        let tail = &mut rem[full * 16..];
        if !tail.is_empty() {
            let ks = blocks[full].as_slice();
            for (d, &k) in tail.iter_mut().zip(ks.iter()) {
                *d ^= k;
            }
        }
    }
}

#[cfg(test)]
fn aes_cm(aes: &Aes128, iv: [u8; 16], data: &mut [u8]) {
    aes_cm_ctr(aes, u128::from_be_bytes(iv), data);
}

#[cfg(test)]
fn derive(kdf: &Aes128, salt: &[u8; 14], label: u8, out: &mut [u8]) {
    let mut iv = [0u8; 16];
    iv[..14].copy_from_slice(salt);
    iv[7] ^= label;
    out.fill(0);
    aes_cm(kdf, iv, out);
}

#[inline]
fn mac_rtp(auth: &HmacSha1Key, pkt: &[u8], roc: u32) -> [u8; 20] {
    auth.mac_two(pkt, &roc.to_be_bytes())
}

#[inline]
fn mac_rtcp(auth: &HmacSha1Key, pkt_and_word: &[u8]) -> [u8; 20] {
    auth.mac_two(pkt_and_word, &[])
}

#[inline]
fn kdf_block(salt: &[u8; 14], label: u8, ctr: u16) -> Block {
    let mut iv = [0u8; 16];
    iv[..14].copy_from_slice(salt);
    iv[7] ^= label;
    iv[14..16].copy_from_slice(&ctr.to_be_bytes());
    Block::from(iv)
}

#[inline]
fn pack_salt(salt14: &[u8; 14]) -> (u128, [u8; 12]) {
    let mut s16 = [0u8; 16];
    s16[..14].copy_from_slice(salt14);
    let mut s12 = [0u8; 12];
    s12.copy_from_slice(&salt14[..12]);
    (u128::from_be_bytes(s16), s12)
}

/// Derive both SRTP (base=0) and SRTCP (base=3) session keys in a single batched `encrypt_blocks` call.
fn derive_all_keys(profile: Profile, kdf: &Aes128, ms: &[u8; 14]) -> (Keys, Keys) {
    if profile.gcm() {
        let mut blks = [
            kdf_block(ms, 0, 0), // rtp key
            kdf_block(ms, 2, 0), // rtp salt (12B)
            kdf_block(ms, 3, 0), // rtcp key
            kdf_block(ms, 5, 0), // rtcp salt (12B)
        ];
        kdf.encrypt_blocks(&mut blks);
        let mut rtp_s14 = [0u8; 14];
        rtp_s14[..12].copy_from_slice(&blks[1][..12]);
        let (rtp_cm, rtp_gcm) = pack_salt(&rtp_s14);
        let mut rtcp_s14 = [0u8; 14];
        rtcp_s14[..12].copy_from_slice(&blks[3][..12]);
        let (rtcp_cm, rtcp_gcm) = pack_salt(&rtcp_s14);
        (
            Keys {
                mode: Mode::Gcm(<Aes128Gcm as AeadKeyInit>::new(&blks[0])),
                salt_cm: rtp_cm,
                salt_gcm: rtp_gcm,
            },
            Keys {
                mode: Mode::Gcm(<Aes128Gcm as AeadKeyInit>::new(&blks[2])),
                salt_cm: rtcp_cm,
                salt_gcm: rtcp_gcm,
            },
        )
    } else {
        let mut blks = [
            kdf_block(ms, 0, 0), // rtp key
            kdf_block(ms, 2, 0), // rtp salt (14B)
            kdf_block(ms, 1, 0), // rtp auth [0..16]
            kdf_block(ms, 1, 1), // rtp auth [16..20]
            kdf_block(ms, 3, 0), // rtcp key
            kdf_block(ms, 5, 0), // rtcp salt (14B)
            kdf_block(ms, 4, 0), // rtcp auth [0..16]
            kdf_block(ms, 4, 1), // rtcp auth [16..20]
        ];
        kdf.encrypt_blocks(&mut blks);
        let mut rtp_s14 = [0u8; 14];
        rtp_s14.copy_from_slice(&blks[1][..14]);
        let (rtp_cm, rtp_gcm) = pack_salt(&rtp_s14);
        let mut rtp_auth = [0u8; 20];
        rtp_auth[..16].copy_from_slice(&blks[2]);
        rtp_auth[16..20].copy_from_slice(&blks[3][..4]);

        let mut rtcp_s14 = [0u8; 14];
        rtcp_s14.copy_from_slice(&blks[5][..14]);
        let (rtcp_cm, rtcp_gcm) = pack_salt(&rtcp_s14);
        let mut rtcp_auth = [0u8; 20];
        rtcp_auth[..16].copy_from_slice(&blks[6]);
        rtcp_auth[16..20].copy_from_slice(&blks[7][..4]);
        (
            Keys {
                mode: Mode::Cm { aes: Aes128::new(&blks[0]), auth: HmacSha1Key::new(&rtp_auth) },
                salt_cm: rtp_cm,
                salt_gcm: rtp_gcm,
            },
            Keys {
                mode: Mode::Cm { aes: Aes128::new(&blks[4]), auth: HmacSha1Key::new(&rtcp_auth) },
                salt_cm: rtcp_cm,
                salt_gcm: rtcp_gcm,
            },
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Stream {
    roc: u32,
    s_l: u16,
    started: bool,
    replay: ReplayWindow,
    /// SRTCP: next index to send.
    rtcp_next: u32,
    rtcp_replay: ReplayWindow,
}

impl Stream {
    /// RFC 3711 Appendix A: the ROC this sequence number most likely belongs to.
    /// Returns `None` if guessing would underflow ROC 0 or overflow `u32::MAX`.
    #[inline]
    fn guess(&self, seq: u16) -> Option<u32> {
        if !self.started {
            return Some(self.roc);
        }
        let (s_l, seq) = (self.s_l as i32, seq as i32);
        if s_l < 32768 {
            if seq - s_l > 32768 {
                self.roc.checked_sub(1)
            } else {
                Some(self.roc)
            }
        } else if s_l - 32768 > seq {
            self.roc.checked_add(1)
        } else {
            Some(self.roc)
        }
    }
    #[inline]
    fn update(&mut self, roc: u32, seq: u16) {
        let idx = ((roc as u64) << 16) | seq as u64;
        let top = ((self.roc as u64) << 16) | self.s_l as u64;
        if !self.started || idx > top {
            self.roc = roc;
            self.s_l = seq;
            self.started = true;
        }
    }
}

const INLINE_STREAMS: usize = 4;

/// One direction of SRTP and SRTCP under one master key.
pub struct Context {
    profile: Profile,
    rtp: Keys,
    rtcp: Keys,
    /// Inline fast-path cache for the first 4 SSRCs (zero heap allocation on normal WebRTC sessions).
    inline_streams: [(u32, Stream); INLINE_STREAMS],
    inline_len: usize,
    /// Overflow map for sessions with >4 SSRCs (bounded so total <= MAX_STREAMS).
    overflow_streams: BTreeMap<u32, Stream>,
    /// Index the first SRTCP packet of a new stream gets.
    pub first_srtcp_index: u32,
}

/// Length of the RTP header with CSRCs and the extension.
#[inline]
pub fn rtp_header_len(p: &[u8]) -> Result<usize, Error> {
    if p.len() < 12 || p[0] >> 6 != 2 {
        return Err(Error::Malformed);
    }
    let mut n = 12 + 4 * (p[0] & 0x0f) as usize;
    if p[0] & 0x10 != 0 {
        if p.len() < n + 4 {
            return Err(Error::Malformed);
        }
        n += 4 + 4 * u16::from_be_bytes([p[n + 2], p[n + 3]]) as usize;
    }
    if p.len() < n {
        return Err(Error::Malformed);
    }
    Ok(n)
}

#[inline]
fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

impl Context {
    pub fn new(profile: Profile, master_key: &[u8], master_salt: &[u8]) -> Result<Context, Error> {
        if master_key.len() != profile.key_len() || master_salt.len() != profile.salt_len() {
            return Err(Error::KeyLength);
        }
        let mut mk = [0u8; 16];
        mk.copy_from_slice(master_key);
        let mut ms = [0u8; 14];
        ms[..master_salt.len()].copy_from_slice(master_salt);
        let kdf = Aes128::new((&mk).into());
        let (rtp, rtcp) = derive_all_keys(profile, &kdf, &ms);
        Ok(Context {
            profile,
            rtp,
            rtcp,
            inline_streams: [(0, Stream::default()); INLINE_STREAMS],
            inline_len: 0,
            overflow_streams: BTreeMap::new(),
            first_srtcp_index: 0,
        })
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// The rollover counter this context holds for an SSRC.
    pub fn roc(&self, ssrc: u32) -> Option<u32> {
        for i in 0..self.inline_len {
            if self.inline_streams[i].0 == ssrc {
                return Some(self.inline_streams[i].1.roc);
            }
        }
        if !self.overflow_streams.is_empty() {
            self.overflow_streams.get(&ssrc).map(|s| s.roc)
        } else {
            None
        }
    }

    /// Start a stream at a known ROC (for trusted local signalling or session resume).
    ///
    /// Bypasses `MAX_STREAMS` because it is driven by local signalling rather than untrusted
    /// packets; preserves `self.first_srtcp_index` when creating a new stream entry.
    pub fn set_roc(&mut self, ssrc: u32, roc: u32) {
        for i in 0..self.inline_len {
            if self.inline_streams[i].0 == ssrc {
                self.inline_streams[i].1.roc = roc;
                return;
            }
        }
        if self.inline_len < INLINE_STREAMS && !self.overflow_streams.contains_key(&ssrc) {
            let idx = self.inline_len;
            self.inline_streams[idx] = (
                ssrc,
                Stream { roc, rtcp_next: self.first_srtcp_index, ..Stream::default() },
            );
            self.inline_len += 1;
            return;
        }
        let first = self.first_srtcp_index;
        let s = self
            .overflow_streams
            .entry(ssrc)
            .or_insert_with(|| Stream { rtcp_next: first, ..Stream::default() });
        s.roc = roc;
    }

    /// Read stream state without inserting; returns `(stream, Option<inline_slot>)`.
    /// Rejects new SSRCs once `MAX_STREAMS` is reached. Callers commit only after validation/auth succeeds.
    #[inline]
    fn lookup_stream(&self, ssrc: u32) -> Result<(Stream, Option<usize>), Error> {
        for i in 0..self.inline_len {
            if self.inline_streams[i].0 == ssrc {
                return Ok((self.inline_streams[i].1, Some(i)));
            }
        }
        if !self.overflow_streams.is_empty() {
            if let Some(&s) = self.overflow_streams.get(&ssrc) {
                return Ok((s, None));
            }
        }
        if self.inline_len + self.overflow_streams.len() >= MAX_STREAMS {
            return Err(Error::StreamLimit);
        }
        Ok((Stream { rtcp_next: self.first_srtcp_index, ..Stream::default() }, None))
    }

    #[inline]
    fn commit_stream(&mut self, ssrc: u32, slot: Option<usize>, s: Stream) {
        if let Some(i) = slot {
            self.inline_streams[i].1 = s;
            return;
        }
        if self.inline_len < INLINE_STREAMS {
            let idx = self.inline_len;
            self.inline_streams[idx] = (ssrc, s);
            self.inline_len += 1;
        } else {
            self.overflow_streams.insert(ssrc, s);
        }
    }

    #[inline]
    fn gcm_rtp_iv(k: &Keys, ssrc: u32, roc: u32, seq: u16) -> [u8; 12] {
        let mut iv = k.salt_gcm;
        let sb = ssrc.to_be_bytes();
        let rb = roc.to_be_bytes();
        let qb = seq.to_be_bytes();
        iv[2] ^= sb[0];
        iv[3] ^= sb[1];
        iv[4] ^= sb[2];
        iv[5] ^= sb[3];
        iv[6] ^= rb[0];
        iv[7] ^= rb[1];
        iv[8] ^= rb[2];
        iv[9] ^= rb[3];
        iv[10] ^= qb[0];
        iv[11] ^= qb[1];
        iv
    }

    #[inline]
    fn cm_iv_ctr(k: &Keys, ssrc: u32, index: u64) -> u128 {
        k.salt_cm ^ ((ssrc as u128) << 64) ^ (((index & 0xffff_ffff_ffff) as u128) << 16)
    }

    /// Protect one RTP packet in place inside `buf[..len]`, writing the authentication tag into
    /// `buf[len..len + overhead]`. Returns the protected length on success. Zero heap allocations.
    pub fn protect_rtp_slice(&mut self, buf: &mut [u8], len: usize) -> Result<usize, Error> {
        let tl = self.profile.rtp_overhead();
        if len > buf.len() || buf.len() - len < tl {
            return Err(Error::Malformed);
        }
        let hl = rtp_header_len(&buf[..len])?;
        let seq = u16::from_be_bytes([buf[2], buf[3]]);
        let ssrc = be32(&buf[8..12]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        let roc = s.guess(seq).ok_or(Error::IndexExhausted)?;
        let index = ((roc as u64) << 16) | seq as u64;
        if !s.replay.check(index) {
            return Err(Error::Replay);
        }
        if matches!(self.rtp.mode, Mode::Cm { .. }) && len - hl > MAX_CM_PAYLOAD {
            return Err(Error::Malformed);
        }
        match &self.rtp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtp_iv(&self.rtp, ssrc, roc, seq);
                let (pkt_buf, tag_buf) = buf.split_at_mut(len);
                let (h, body) = pkt_buf.split_at_mut(hl);
                let tag = g
                    .encrypt_in_place_detached(Nonce::from_slice(&iv), h, body)
                    .map_err(|_| Error::Malformed)?;
                tag_buf[..16].copy_from_slice(&tag);
            }
            Mode::Cm { aes, auth } => {
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtp, ssrc, index), &mut buf[hl..len]);
                let tag = mac_rtp(auth, &buf[..len], roc);
                buf[len..len + tl].copy_from_slice(&tag[..tl]);
            }
        }
        s.replay.accept(index);
        s.update(roc, seq);
        self.commit_stream(ssrc, slot, s);
        Ok(len + tl)
    }

    /// Protect one RTP packet in place inside a `Vec<u8>`, avoiding allocation when capacity suffices.
    pub fn protect_rtp_in_place(&mut self, buf: &mut Vec<u8>) -> Result<(), Error> {
        let len = buf.len();
        let tl = self.profile.rtp_overhead();
        let hl = rtp_header_len(buf)?;
        let seq = u16::from_be_bytes([buf[2], buf[3]]);
        let ssrc = be32(&buf[8..12]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        let roc = s.guess(seq).ok_or(Error::IndexExhausted)?;
        let index = ((roc as u64) << 16) | seq as u64;
        if !s.replay.check(index) {
            return Err(Error::Replay);
        }
        if matches!(self.rtp.mode, Mode::Cm { .. }) && len - hl > MAX_CM_PAYLOAD {
            return Err(Error::Malformed);
        }
        buf.reserve(tl);
        match &self.rtp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtp_iv(&self.rtp, ssrc, roc, seq);
                let (h, body) = buf.split_at_mut(hl);
                let tag = g
                    .encrypt_in_place_detached(Nonce::from_slice(&iv), h, body)
                    .map_err(|_| Error::Malformed)?;
                buf.extend_from_slice(&tag);
            }
            Mode::Cm { aes, auth } => {
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtp, ssrc, index), &mut buf[hl..]);
                let tag = mac_rtp(auth, buf, roc);
                buf.extend_from_slice(&tag[..tl]);
            }
        }
        s.replay.accept(index);
        s.update(roc, seq);
        self.commit_stream(ssrc, slot, s);
        Ok(())
    }

    /// Protect `pkt` into reusable buffer `out` (zero allocations once `out` has capacity).
    pub fn protect_rtp_into(&mut self, pkt: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
        let hl = rtp_header_len(pkt)?;
        let seq = u16::from_be_bytes([pkt[2], pkt[3]]);
        let ssrc = be32(&pkt[8..12]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        let roc = s.guess(seq).ok_or(Error::IndexExhausted)?;
        let index = ((roc as u64) << 16) | seq as u64;
        if !s.replay.check(index) {
            return Err(Error::Replay);
        }
        if matches!(self.rtp.mode, Mode::Cm { .. }) && pkt.len() - hl > MAX_CM_PAYLOAD {
            return Err(Error::Malformed);
        }
        let tl = self.profile.rtp_overhead();
        out.clear();
        out.reserve(pkt.len() + tl);
        out.extend_from_slice(pkt);
        match &self.rtp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtp_iv(&self.rtp, ssrc, roc, seq);
                let (h, body) = out.split_at_mut(hl);
                let tag = g
                    .encrypt_in_place_detached(Nonce::from_slice(&iv), h, body)
                    .map_err(|_| {
                        out.clear();
                        Error::Malformed
                    })?;
                out.extend_from_slice(&tag);
            }
            Mode::Cm { aes, auth } => {
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtp, ssrc, index), &mut out[hl..]);
                let tag = mac_rtp(auth, out, roc);
                out.extend_from_slice(&tag[..tl]);
            }
        }
        s.replay.accept(index);
        s.update(roc, seq);
        self.commit_stream(ssrc, slot, s);
        Ok(())
    }

    /// Protect one RTP packet. Rejects duplicate or >63-packet-stale `(ssrc, roc, seq)` indices
    /// with `Err(Error::Replay)` to prevent AES-CM keystream / AES-GCM nonce reuse.
    pub fn protect_rtp(&mut self, pkt: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        self.protect_rtp_into(pkt, &mut out)?;
        Ok(out)
    }

    /// Check and open one SRTP packet in place inside `buf`, returning the plaintext RTP length.
    /// Zero heap allocations; stream state is never modified if authentication fails.
    pub fn unprotect_rtp_slice(&mut self, buf: &mut [u8]) -> Result<usize, Error> {
        let tl = self.profile.rtp_overhead();
        if buf.len() < 12 + tl {
            return Err(Error::Malformed);
        }
        let body_end = buf.len() - tl;
        let hl = rtp_header_len(&buf[..body_end])?;
        let seq = u16::from_be_bytes([buf[2], buf[3]]);
        let ssrc = be32(&buf[8..12]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        let roc = s.guess(seq).ok_or(Error::IndexExhausted)?;
        let index = ((roc as u64) << 16) | seq as u64;
        if !s.replay.check(index) {
            return Err(Error::Replay);
        }
        match &self.rtp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtp_iv(&self.rtp, ssrc, roc, seq);
                let (pkt_buf, tag_buf) = buf.split_at_mut(body_end);
                let (h, body) = pkt_buf.split_at_mut(hl);
                g.decrypt_in_place_detached(
                    Nonce::from_slice(&iv),
                    h,
                    body,
                    Tag::from_slice(tag_buf),
                )
                .map_err(|_| Error::Auth)?;
            }
            Mode::Cm { aes, auth } => {
                if body_end - hl > MAX_CM_PAYLOAD {
                    return Err(Error::Malformed);
                }
                let tag = mac_rtp(auth, &buf[..body_end], roc);
                if !bool::from(tag[..tl].ct_eq(&buf[body_end..])) {
                    return Err(Error::Auth);
                }
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtp, ssrc, index), &mut buf[hl..body_end]);
            }
        }
        s.replay.accept(index);
        s.update(roc, seq);
        self.commit_stream(ssrc, slot, s);
        Ok(body_end)
    }

    /// Check and open one SRTP packet in place inside a `Vec<u8>`, truncating the tag on success.
    pub fn unprotect_rtp_in_place(&mut self, buf: &mut Vec<u8>) -> Result<(), Error> {
        let plain_len = self.unprotect_rtp_slice(buf)?;
        buf.truncate(plain_len);
        Ok(())
    }

    /// Check and open one SRTP packet into reusable buffer `out` (zero allocations after warmup).
    pub fn unprotect_rtp_into(&mut self, pkt: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
        let tl = self.profile.rtp_overhead();
        if pkt.len() < 12 + tl {
            return Err(Error::Malformed);
        }
        let body_end = pkt.len() - tl;
        let hl = rtp_header_len(&pkt[..body_end])?;
        let seq = u16::from_be_bytes([pkt[2], pkt[3]]);
        let ssrc = be32(&pkt[8..12]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        let roc = s.guess(seq).ok_or(Error::IndexExhausted)?;
        let index = ((roc as u64) << 16) | seq as u64;
        if !s.replay.check(index) {
            return Err(Error::Replay);
        }
        match &self.rtp.mode {
            Mode::Gcm(g) => {
                out.clear();
                out.extend_from_slice(&pkt[..body_end]);
                let iv = Self::gcm_rtp_iv(&self.rtp, ssrc, roc, seq);
                let (h, body) = out.split_at_mut(hl);
                if g.decrypt_in_place_detached(
                    Nonce::from_slice(&iv),
                    h,
                    body,
                    Tag::from_slice(&pkt[body_end..]),
                )
                .is_err()
                {
                    out.clear();
                    return Err(Error::Auth);
                }
            }
            Mode::Cm { aes, auth } => {
                if body_end - hl > MAX_CM_PAYLOAD {
                    return Err(Error::Malformed);
                }
                // Authenticate directly over the input slice before touching `out`.
                let tag = mac_rtp(auth, &pkt[..body_end], roc);
                if !bool::from(tag[..tl].ct_eq(&pkt[body_end..])) {
                    return Err(Error::Auth);
                }
                out.clear();
                out.extend_from_slice(&pkt[..body_end]);
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtp, ssrc, index), &mut out[hl..]);
            }
        }
        s.replay.accept(index);
        s.update(roc, seq);
        self.commit_stream(ssrc, slot, s);
        Ok(())
    }

    /// Check and open one SRTP packet.
    pub fn unprotect_rtp(&mut self, pkt: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        self.unprotect_rtp_into(pkt, &mut out)?;
        Ok(out)
    }

    /// Protect one compound RTCP packet in place inside `buf[..len]` (always encrypted, E set).
    /// Returns the protected length on success. Zero heap allocations.
    pub fn protect_rtcp_slice(&mut self, buf: &mut [u8], len: usize) -> Result<usize, Error> {
        let ov = self.profile.rtcp_overhead();
        if len < 8 || len > buf.len() || buf.len() - len < ov || buf[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        let ssrc = be32(&buf[4..8]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        if s.rtcp_next > MAX_SRTCP_INDEX {
            return Err(Error::IndexExhausted);
        }
        if matches!(self.rtcp.mode, Mode::Cm { .. }) && len - 8 > MAX_CM_PAYLOAD {
            return Err(Error::Malformed);
        }
        let index = s.rtcp_next;
        let word = (0x8000_0000 | index).to_be_bytes();
        match &self.rtcp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtcp_iv(&self.rtcp, ssrc, index);
                let mut aad = [0u8; 12];
                aad[..8].copy_from_slice(&buf[..8]);
                aad[8..].copy_from_slice(&word);
                let tag = g
                    .encrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut buf[8..len])
                    .map_err(|_| Error::Malformed)?;
                buf[len..len + 16].copy_from_slice(&tag);
                buf[len + 16..len + 20].copy_from_slice(&word);
            }
            Mode::Cm { aes, auth } => {
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtcp, ssrc, index as u64), &mut buf[8..len]);
                buf[len..len + 4].copy_from_slice(&word);
                let tag = mac_rtcp(auth, &buf[..len + 4]);
                buf[len + 4..len + 14].copy_from_slice(&tag[..10]);
            }
        }
        s.rtcp_next = index + 1;
        self.commit_stream(ssrc, slot, s);
        Ok(len + ov)
    }

    /// Protect one compound RTCP packet in place inside a `Vec<u8>`.
    pub fn protect_rtcp_in_place(&mut self, buf: &mut Vec<u8>) -> Result<(), Error> {
        let len = buf.len();
        let ov = self.profile.rtcp_overhead();
        if len < 8 || buf[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        buf.resize(len + ov, 0);
        match self.protect_rtcp_slice(buf, len) {
            Ok(new_len) => {
                buf.truncate(new_len);
                Ok(())
            }
            Err(e) => {
                buf.truncate(len);
                Err(e)
            }
        }
    }

    /// Protect one compound RTCP packet (always encrypted, E set).
    pub fn protect_rtcp(&mut self, pkt: &[u8]) -> Result<Vec<u8>, Error> {
        if pkt.len() < 8 || pkt[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        let ssrc = be32(&pkt[4..8]);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        if s.rtcp_next > MAX_SRTCP_INDEX {
            return Err(Error::IndexExhausted);
        }
        if matches!(self.rtcp.mode, Mode::Cm { .. }) && pkt.len() - 8 > MAX_CM_PAYLOAD {
            return Err(Error::Malformed);
        }
        let index = s.rtcp_next;
        let word = (0x8000_0000 | index).to_be_bytes();
        let mut out = Vec::with_capacity(pkt.len() + self.profile.rtcp_overhead());
        out.extend_from_slice(pkt);
        match &self.rtcp.mode {
            Mode::Gcm(g) => {
                let iv = Self::gcm_rtcp_iv(&self.rtcp, ssrc, index);
                let mut aad = [0u8; 12];
                aad[..8].copy_from_slice(&pkt[..8]);
                aad[8..].copy_from_slice(&word);
                let tag = g
                    .encrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut out[8..])
                    .map_err(|_| Error::Malformed)?;
                out.extend_from_slice(&tag);
                out.extend_from_slice(&word);
            }
            Mode::Cm { aes, auth } => {
                aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtcp, ssrc, index as u64), &mut out[8..]);
                out.extend_from_slice(&word);
                let tag = mac_rtcp(auth, &out);
                out.extend_from_slice(&tag[..10]);
            }
        }
        s.rtcp_next = index + 1;
        self.commit_stream(ssrc, slot, s);
        Ok(out)
    }

    #[inline]
    fn gcm_rtcp_iv(k: &Keys, ssrc: u32, index: u32) -> [u8; 12] {
        let mut iv = k.salt_gcm;
        let sb = ssrc.to_be_bytes();
        let ib = index.to_be_bytes();
        iv[2] ^= sb[0];
        iv[3] ^= sb[1];
        iv[4] ^= sb[2];
        iv[5] ^= sb[3];
        iv[8] ^= ib[0];
        iv[9] ^= ib[1];
        iv[10] ^= ib[2];
        iv[11] ^= ib[3];
        iv
    }

    /// Check and open one SRTCP packet in place inside `buf`, returning the plaintext RTCP length.
    /// Zero heap allocations for encrypted SRTCP; falls back to AAD assembly only for unencrypted GCM SRTCP.
    pub fn unprotect_rtcp_slice(&mut self, buf: &mut [u8]) -> Result<usize, Error> {
        let ov = self.profile.rtcp_overhead();
        if buf.len() < 8 + ov || buf[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        let ssrc = be32(&buf[4..8]);
        let word_at = if self.profile.gcm() { buf.len() - 4 } else { buf.len() - 14 };
        let word = be32(&buf[word_at..word_at + 4]);
        let (encrypted, index) = (word & 0x8000_0000 != 0, word & 0x7fff_ffff);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        if !s.rtcp_replay.check(index as u64) {
            return Err(Error::Replay);
        }
        let plain_len = match &self.rtcp.mode {
            Mode::Gcm(g) => {
                let body_end = buf.len() - 20;
                let iv = Self::gcm_rtcp_iv(&self.rtcp, ssrc, index);
                if encrypted {
                    let mut aad = [0u8; 12];
                    aad[..8].copy_from_slice(&buf[..8]);
                    aad[8..].copy_from_slice(&word.to_be_bytes());
                    let (pkt_buf, rest) = buf.split_at_mut(body_end);
                    let tag = Tag::from_slice(&rest[..16]);
                    g.decrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut pkt_buf[8..], tag)
                        .map_err(|_| Error::Auth)?;
                } else {
                    let tag = Tag::from_slice(&buf[body_end..body_end + 16]);
                    let mut aad = Vec::with_capacity(body_end + 4);
                    aad.extend_from_slice(&buf[..body_end]);
                    aad.extend_from_slice(&word.to_be_bytes());
                    g.decrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut [], tag)
                        .map_err(|_| Error::Auth)?;
                }
                body_end
            }
            Mode::Cm { aes, auth } => {
                if encrypted && word_at - 8 > MAX_CM_PAYLOAD {
                    return Err(Error::Malformed);
                }
                let tag = mac_rtcp(auth, &buf[..word_at + 4]);
                if !bool::from(tag[..10].ct_eq(&buf[word_at + 4..])) {
                    return Err(Error::Auth);
                }
                if encrypted {
                    aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtcp, ssrc, index as u64), &mut buf[8..word_at]);
                }
                word_at
            }
        };
        s.rtcp_replay.accept(index as u64);
        self.commit_stream(ssrc, slot, s);
        Ok(plain_len)
    }

    /// Check and open one SRTCP packet in place inside a `Vec<u8>`.
    pub fn unprotect_rtcp_in_place(&mut self, buf: &mut Vec<u8>) -> Result<(), Error> {
        let plain_len = self.unprotect_rtcp_slice(buf)?;
        buf.truncate(plain_len);
        Ok(())
    }

    /// Check and open one SRTCP packet.
    pub fn unprotect_rtcp(&mut self, pkt: &[u8]) -> Result<Vec<u8>, Error> {
        let ov = self.profile.rtcp_overhead();
        if pkt.len() < 8 + ov || pkt[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        let ssrc = be32(&pkt[4..8]);
        let word_at = if self.profile.gcm() { pkt.len() - 4 } else { pkt.len() - 14 };
        let word = be32(&pkt[word_at..word_at + 4]);
        let (encrypted, index) = (word & 0x8000_0000 != 0, word & 0x7fff_ffff);
        let (mut s, slot) = self.lookup_stream(ssrc)?;
        if !s.rtcp_replay.check(index as u64) {
            return Err(Error::Replay);
        }
        let out = match &self.rtcp.mode {
            Mode::Gcm(g) => {
                let body_end = pkt.len() - 20;
                let iv = Self::gcm_rtcp_iv(&self.rtcp, ssrc, index);
                let tag = Tag::from_slice(&pkt[body_end..body_end + 16]);
                if encrypted {
                    let mut aad = [0u8; 12];
                    aad[..8].copy_from_slice(&pkt[..8]);
                    aad[8..].copy_from_slice(&word.to_be_bytes());
                    let mut out = Vec::from(&pkt[..body_end]);
                    g.decrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut out[8..], tag)
                        .map_err(|_| Error::Auth)?;
                    out
                } else {
                    // Not encrypted: the whole packet and the word are the AAD. Reuse buffer as output.
                    let mut aad = Vec::with_capacity(body_end + 4);
                    aad.extend_from_slice(&pkt[..body_end]);
                    aad.extend_from_slice(&word.to_be_bytes());
                    g.decrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut [], tag)
                        .map_err(|_| Error::Auth)?;
                    aad.truncate(body_end);
                    aad
                }
            }
            Mode::Cm { aes, auth } => {
                if encrypted && word_at - 8 > MAX_CM_PAYLOAD {
                    return Err(Error::Malformed);
                }
                let tag = mac_rtcp(auth, &pkt[..word_at + 4]);
                if !bool::from(tag[..10].ct_eq(&pkt[word_at + 4..])) {
                    return Err(Error::Auth);
                }
                let mut out = Vec::from(&pkt[..word_at]);
                if encrypted {
                    aes_cm_ctr(aes, Self::cm_iv_ctr(&self.rtcp, ssrc, index as u64), &mut out[8..]);
                }
                out
            }
        };
        s.rtcp_replay.accept(index as u64);
        self.commit_stream(ssrc, slot, s);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3711_b2_keystream() {
        // RFC 3711 B.2: AES-CM keystream, session key and salt given.
        let key = hex("2B7E151628AED2A6ABF7158809CF4F3C");
        let aes = Aes128::new(key.as_slice().into());
        let mut iv = [0u8; 16];
        iv[..14].copy_from_slice(&hex("F0F1F2F3F4F5F6F7F8F9FAFBFCFD"));
        let mut ks = [0u8; 48];
        aes_cm(&aes, iv, &mut ks);
        assert_eq!(ks.to_vec(), hex("E03EAD0935C95E80E166B16DD92B4EB4D23513162B02D0F72A43A2FE4A5F97AB41E95B3BB0A2E8DD477901E4FCA894C0"));
    }

    #[test]
    fn rfc3711_b3_key_derivation() {
        let mk: [u8; 16] = hex("E1F97A0D3E018BE0D64FA32C06DE4139").try_into().unwrap();
        let kdf = Aes128::new((&mk).into());
        let mut ms = [0u8; 14];
        ms.copy_from_slice(&hex("0EC675AD498AFEEBB6960B3AABE6"));
        let mut k = [0u8; 16];
        derive(&kdf, &ms, 0, &mut k);
        assert_eq!(k.to_vec(), hex("C61E7A93744F39EE10734AFE3FF7A087"));
        let mut s = [0u8; 14];
        derive(&kdf, &ms, 2, &mut s);
        assert_eq!(s.to_vec(), hex("30CBBC08863D8C85D49DB34A9AE1"));
        let mut a = [0u8; 20];
        derive(&kdf, &ms, 1, &mut a);
        assert_eq!(a.to_vec(), hex("CEBE321F6FF7716B6FD4AB49AF256A156D38BAA4"));
    }

    #[test]
    fn replay_window() {
        let mut w = ReplayWindow::default();
        assert!(w.check(100));
        w.accept(100);
        assert!(!w.check(100));
        assert!(w.check(99));
        w.accept(99);
        assert!(!w.check(99));
        w.accept(200);
        assert!(!w.check(100));
        assert!(w.check(150));
        assert!(!w.check(136));
    }

    #[test]
    fn roc_guess() {
        let mut s = Stream::default();
        s.update(0, 65530);
        assert_eq!(s.guess(3), Some(1));
        s.update(1, 3);
        assert_eq!(s.guess(65534), Some(0));
        assert_eq!(s.guess(10), Some(1));
        let mut z = Stream::default();
        z.update(0, 10);
        assert_eq!(z.guess(40_000), None);
        let mut m = Stream::default();
        m.update(u32::MAX, 65530);
        assert_eq!(m.guess(3), None);
    }

    #[test]
    fn aes_cm_batched_matches_single_block() {
        let key = hex("2B7E151628AED2A6ABF7158809CF4F3C");
        let aes = Aes128::new(key.as_slice().into());
        let mut iv16 = [0u8; 16];
        iv16[..14].copy_from_slice(&hex("F0F1F2F3F4F5F6F7F8F9FAFBFCFD"));
        iv16[14..16].copy_from_slice(&[0xff, 0xfe]);
        let mut iv32 = iv16;
        iv32[12..16].copy_from_slice(&[0xff, 0xff, 0xff, 0xfe]);
        let iv_max = [0xff; 16];
        for iv in [iv16, iv32, iv_max] {
            for len in [0usize, 1, 15, 16, 17, 31, 32, 48, 63, 64, 65, 127, 128, 129, 200] {
                let mut batched: Vec<u8> = (0..len).map(|i| i as u8).collect();
                let mut naive = batched.clone();
                aes_cm(&aes, iv, &mut batched);
                let mut ctr = u128::from_be_bytes(iv);
                for chunk in naive.chunks_mut(16) {
                    let mut b = Block::from(ctr.to_be_bytes());
                    aes.encrypt_block(&mut b);
                    for (d, k) in chunk.iter_mut().zip(b.iter()) {
                        *d ^= k;
                    }
                    ctr = ctr.wrapping_add(1);
                }
                assert_eq!(batched, naive, "mismatch for iv={iv:02x?} len={len}");
            }
        }
    }

    #[test]
    fn unencrypted_srtcp_roundtrip_and_tamper() {
        let rtcp = hex("81c8000bcafebabeabababababababababababababababab");
        for (p, k, s) in [
            (
                Profile::AeadAes128Gcm,
                hex("000102030405060708090a0b0c0d0e0f"),
                hex("a0a1a2a3a4a5a6a7a8a9aaab"),
            ),
            (
                Profile::Aes128CmHmacSha1_80,
                hex("e1f97a0d3e018be0d64fa32c06de4139"),
                hex("0ec675ad498afeebb6960b3aabe6"),
            ),
        ] {
            let mut rx = Context::new(p, &k, &s).unwrap();
            let index = 7u32;
            let word = index.to_be_bytes(); // E = 0
            let mut pkt = rtcp.clone();
            match &rx.rtcp.mode {
                Mode::Gcm(g) => {
                    let iv = Context::gcm_rtcp_iv(&rx.rtcp, 0xcafebabe, index);
                    let mut aad = rtcp.clone();
                    aad.extend_from_slice(&word);
                    let tag = g
                        .encrypt_in_place_detached(Nonce::from_slice(&iv), &aad, &mut [])
                        .unwrap();
                    pkt.extend_from_slice(&tag);
                    pkt.extend_from_slice(&word);
                }
                Mode::Cm { auth, .. } => {
                    pkt.extend_from_slice(&word);
                    let tag = mac_rtcp(auth, &pkt);
                    pkt.extend_from_slice(&tag[..10]);
                }
            }
            let mut bad = pkt.clone();
            bad[12] ^= 1;
            assert_eq!(rx.unprotect_rtcp(&bad), Err(Error::Auth), "{p:?}");
            assert_eq!(rx.unprotect_rtcp(&pkt).unwrap(), rtcp, "{p:?}");
            assert_eq!(rx.unprotect_rtcp(&pkt), Err(Error::Replay), "{p:?}");
        }
    }

    pub fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
}
