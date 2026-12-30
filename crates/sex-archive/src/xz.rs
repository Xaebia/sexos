//! .xz container decoder over lzma-rust2's raw LZMA2 decoder.
//!
//! lzma-rust2's own xz reader pulls in sha2 0.11, which does not build for
//! SexOS's soft-float targets, so the container is parsed here with a compact
//! pure-Rust `#![no_std]` FIPS 180-4 SHA-256 hasher and compile-time
//! slicing-by-8 ECMA-182 CRC64 table. Supports LZMA2-only filter chains
//! (what `xz` writes by default) and verifies CRC32, CRC64, and SHA-256
//! block checks as well as Index CRC32/padding/record-count and Stream Footer
//! CRC32/backward-size/flags. BCJ/delta filter chains return `Unsupported`.

use alloc::vec::Vec;

use crate::codec::{BufIn, Lzma2Decoder};
use crate::io::Input;
use crate::{Counted, Error, Result};

const MAGIC: [u8; 6] = [0xfd, b'7', b'z', b'X', b'Z', 0];

const CRC64_POLY: u64 = 0xC96C_5795_D787_0F42;

const fn make_crc64_tables() -> [[u64; 256]; 8] {
    let mut t = [[0u64; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u64;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ CRC64_POLY } else { c >> 1 };
            j += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

/// Compile-time slicing-by-8 ECMA-182 CRC64 table (16 KiB in `.rodata`).
static CRC64_TABLES: [[u64; 256]; 8] = make_crc64_tables();

#[inline]
fn crc64_update(mut crc: u64, data: &[u8]) -> u64 {
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let x = crc ^ w;
        let a = CRC64_TABLES[7][(x & 0xff) as usize] ^ CRC64_TABLES[6][((x >> 8) & 0xff) as usize];
        let b = CRC64_TABLES[5][((x >> 16) & 0xff) as usize] ^ CRC64_TABLES[4][((x >> 24) & 0xff) as usize];
        let c = CRC64_TABLES[3][((x >> 32) & 0xff) as usize] ^ CRC64_TABLES[2][((x >> 40) & 0xff) as usize];
        let d = CRC64_TABLES[1][((x >> 48) & 0xff) as usize] ^ CRC64_TABLES[0][((x >> 56) & 0xff) as usize];
        crc = (a ^ b) ^ (c ^ d);
    }
    for &b in chunks.remainder() {
        crc = CRC64_TABLES[0][((crc ^ b as u64) & 0xff) as usize] ^ (crc >> 8);
    }
    crc
}

const SHA256_H0: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Compact `#![no_std]` FIPS 180-4 SHA-256 streaming hasher (soft-float safe).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self { state: SHA256_H0, buf: [0u8; 64], buf_len: 0, total_len: 0 }
    }

    #[inline(always)]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 16];
        for i in 0..16 {
            let o = i * 4;
            w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ (!$e & $g);
                let t1 = $h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add($k)
                    .wrapping_add($w);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                let t2 = s0.wrapping_add(maj);
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(t2);
            }};
        }

        macro_rules! sched_val {
            ($j:expr) => {{
                let w1 = w[($j + 1) & 15];
                let w14 = w[($j + 14) & 15];
                let s0 = w1.rotate_right(7) ^ w1.rotate_right(18) ^ (w1 >> 3);
                let s1 = w14.rotate_right(17) ^ w14.rotate_right(19) ^ (w14 >> 10);
                w[$j]
                    .wrapping_add(s0)
                    .wrapping_add(w[($j + 9) & 15])
                    .wrapping_add(s1)
            }};
        }

        macro_rules! sched {
            ($j:expr) => {{
                let v = sched_val!($j);
                w[$j] = v;
                v
            }};
        }

        // Rounds 0..16 (initial 16 words directly from `w`)
        round!(a, b, c, d, e, f, g, h, SHA256_K[0], w[0]);
        round!(h, a, b, c, d, e, f, g, SHA256_K[1], w[1]);
        round!(g, h, a, b, c, d, e, f, SHA256_K[2], w[2]);
        round!(f, g, h, a, b, c, d, e, SHA256_K[3], w[3]);
        round!(e, f, g, h, a, b, c, d, SHA256_K[4], w[4]);
        round!(d, e, f, g, h, a, b, c, SHA256_K[5], w[5]);
        round!(c, d, e, f, g, h, a, b, SHA256_K[6], w[6]);
        round!(b, c, d, e, f, g, h, a, SHA256_K[7], w[7]);

        round!(a, b, c, d, e, f, g, h, SHA256_K[8], w[8]);
        round!(h, a, b, c, d, e, f, g, SHA256_K[9], w[9]);
        round!(g, h, a, b, c, d, e, f, SHA256_K[10], w[10]);
        round!(f, g, h, a, b, c, d, e, SHA256_K[11], w[11]);
        round!(e, f, g, h, a, b, c, d, SHA256_K[12], w[12]);
        round!(d, e, f, g, h, a, b, c, SHA256_K[13], w[13]);
        round!(c, d, e, f, g, h, a, b, SHA256_K[14], w[14]);
        round!(b, c, d, e, f, g, h, a, SHA256_K[15], w[15]);

        // Rounds 16..64 (fully unrolled compile-time constant indices so all
        // 16 `w` words and 8 state variables remain in CPU registers).
        macro_rules! round16 {
            ($off:expr) => {{
                let w0 = sched!(0);  round!(a, b, c, d, e, f, g, h, SHA256_K[$off + 0], w0);
                let w1 = sched!(1);  round!(h, a, b, c, d, e, f, g, SHA256_K[$off + 1], w1);
                let w2 = sched!(2);  round!(g, h, a, b, c, d, e, f, SHA256_K[$off + 2], w2);
                let w3 = sched!(3);  round!(f, g, h, a, b, c, d, e, SHA256_K[$off + 3], w3);
                let w4 = sched!(4);  round!(e, f, g, h, a, b, c, d, SHA256_K[$off + 4], w4);
                let w5 = sched!(5);  round!(d, e, f, g, h, a, b, c, SHA256_K[$off + 5], w5);
                let w6 = sched!(6);  round!(c, d, e, f, g, h, a, b, SHA256_K[$off + 6], w6);
                let w7 = sched!(7);  round!(b, c, d, e, f, g, h, a, SHA256_K[$off + 7], w7);
                let w8 = sched!(8);  round!(a, b, c, d, e, f, g, h, SHA256_K[$off + 8], w8);
                let w9 = sched!(9);  round!(h, a, b, c, d, e, f, g, SHA256_K[$off + 9], w9);
                let w10 = sched!(10); round!(g, h, a, b, c, d, e, f, SHA256_K[$off + 10], w10);
                let w11 = sched!(11); round!(f, g, h, a, b, c, d, e, SHA256_K[$off + 11], w11);
                let w12 = sched!(12); round!(e, f, g, h, a, b, c, d, SHA256_K[$off + 12], w12);
                let w13 = sched!(13); round!(d, e, f, g, h, a, b, c, SHA256_K[$off + 13], w13);
                let w14 = sched!(14); round!(c, d, e, f, g, h, a, b, SHA256_K[$off + 14], w14);
                let w15 = sched!(15); round!(b, c, d, e, f, g, h, a, SHA256_K[$off + 15], w15);
            }};
        }
        round16!(16);
        round16!(32);
        // Final 16 rounds: last two words are never read again.
        let w0 = sched!(0);  round!(a, b, c, d, e, f, g, h, SHA256_K[48], w0);
        let w1 = sched!(1);  round!(h, a, b, c, d, e, f, g, SHA256_K[49], w1);
        let w2 = sched!(2);  round!(g, h, a, b, c, d, e, f, SHA256_K[50], w2);
        let w3 = sched!(3);  round!(f, g, h, a, b, c, d, e, SHA256_K[51], w3);
        let w4 = sched!(4);  round!(e, f, g, h, a, b, c, d, SHA256_K[52], w4);
        let w5 = sched!(5);  round!(d, e, f, g, h, a, b, c, SHA256_K[53], w5);
        let w6 = sched!(6);  round!(c, d, e, f, g, h, a, b, SHA256_K[54], w6);
        let w7 = sched!(7);  round!(b, c, d, e, f, g, h, a, SHA256_K[55], w7);
        let w8 = sched!(8);  round!(a, b, c, d, e, f, g, h, SHA256_K[56], w8);
        let w9 = sched!(9);  round!(h, a, b, c, d, e, f, g, SHA256_K[57], w9);
        let w10 = sched!(10); round!(g, h, a, b, c, d, e, f, SHA256_K[58], w10);
        let w11 = sched!(11); round!(f, g, h, a, b, c, d, e, SHA256_K[59], w11);
        let w12 = sched!(12); round!(e, f, g, h, a, b, c, d, SHA256_K[60], w12);
        let w13 = sched!(13); round!(d, e, f, g, h, a, b, c, SHA256_K[61], w13);
        let w14 = sched_val!(14); round!(c, d, e, f, g, h, a, b, SHA256_K[62], w14);
        let w15 = sched_val!(15); round!(b, c, d, e, f, g, h, a, SHA256_K[63], w15);

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            if let Ok(blk) = <&[u8; 64]>::try_from(chunk) {
                Self::compress(&mut self.state, blk);
            }
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

enum Check {
    None,
    Crc32(crc32fast::Hasher),
    Crc64(u64),
    Sha256(Sha256),
}

impl Check {
    fn new(kind: u8) -> Result<Self> {
        match kind {
            0 => Ok(Check::None),
            1 => Ok(Check::Crc32(crc32fast::Hasher::new())),
            4 => Ok(Check::Crc64(!0)),
            10 => Ok(Check::Sha256(Sha256::new())),
            _ => Err(Error::Unsupported("xz check type")),
        }
    }
    fn byte_len(&self) -> usize {
        match self {
            Check::None => 0,
            Check::Crc32(_) => 4,
            Check::Crc64(_) => 8,
            Check::Sha256(_) => 32,
        }
    }
    fn update(&mut self, d: &[u8]) {
        match self {
            Check::Crc32(h) => h.update(d),
            Check::Crc64(c) => *c = crc64_update(*c, d),
            Check::Sha256(h) => h.update(d),
            Check::None => {}
        }
    }
    fn verify<I: Input>(&mut self, src: &mut I) -> Result<()> {
        match self {
            Check::None => Ok(()),
            Check::Crc32(h) => {
                let mut b = [0u8; 4];
                src.read_exact(&mut b)?;
                let calc = core::mem::replace(h, crc32fast::Hasher::new()).finalize();
                if u32::from_le_bytes(b) != calc {
                    return Err(Error::Checksum);
                }
                Ok(())
            }
            Check::Crc64(c) => {
                let mut b = [0u8; 8];
                src.read_exact(&mut b)?;
                let calc = !*c;
                *c = !0;
                if u64::from_le_bytes(b) != calc {
                    return Err(Error::Checksum);
                }
                Ok(())
            }
            Check::Sha256(h) => {
                let mut b = [0u8; 32];
                src.read_exact(&mut b)?;
                let calc = core::mem::replace(h, Sha256::new()).finalize();
                if calc != b {
                    return Err(Error::Checksum);
                }
                Ok(())
            }
        }
    }
}

fn varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for i in 0..9 {
        let x = *b.get(*p).ok_or(Error::Corrupt("xz block header"))?;
        *p += 1;
        v |= ((x & 0x7f) as u64) << (7 * i);
        if x & 0x80 == 0 {
            if i > 0 && x == 0 {
                return Err(Error::Corrupt("xz non-canonical varint"));
            }
            return Ok(v);
        }
    }
    Err(Error::Corrupt("xz varint"))
}

fn read_varint_hashed<I: Input>(src: &mut I, crc: &mut crc32fast::Hasher) -> Result<u64> {
    let mut buf = [0u8; 9];
    let mut v = 0u64;
    for i in 0..9 {
        src.read_exact(&mut buf[i..i + 1])?;
        let b = buf[i];
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            crc.update(&buf[..=i]);
            if i > 0 && b == 0 {
                return Err(Error::Corrupt("xz non-canonical varint"));
            }
            return Ok(v);
        }
    }
    crc.update(&buf);
    Err(Error::Corrupt("xz varint"))
}

type Src<I> = Counted<BufIn<I>>;

struct BlockMeta {
    header_size: u64,
    data_start: u64,
    expected_compressed: Option<u64>,
    expected_uncompressed: Option<u64>,
    uncompressed_seen: u64,
}

pub(crate) struct XzDecoder<I: Input> {
    src: Option<Src<I>>,
    block: Option<Lzma2Decoder<Src<I>>>,
    cur_block: BlockMeta,
    blocks: Vec<(u64, u64)>,
    stream_flags: [u8; 2],
    check: Check,
    started: bool,
    done: bool,
}

impl<I: Input> XzDecoder<I> {
    pub fn new(inner: I) -> Self {
        Self {
            src: Some(Counted { inner: BufIn::new(inner), pos: 0 }),
            block: None,
            cur_block: BlockMeta {
                header_size: 0,
                data_start: 0,
                expected_compressed: None,
                expected_uncompressed: None,
                uncompressed_seen: 0,
            },
            blocks: Vec::new(),
            stream_flags: [0; 2],
            check: Check::None,
            started: false,
            done: false,
        }
    }

    fn src(&mut self) -> &mut Src<I> {
        self.src.as_mut().expect("xz source present between blocks")
    }

    /// Read a stream header; false at clean end of input.
    fn stream_header(&mut self) -> Result<bool> {
        // Skip inter-stream padding (multiples of four zero bytes); never skip leading zeros.
        loop {
            let s = self.src();
            let avail = s.inner.fill()?;
            if avail.is_empty() {
                return Ok(false);
            }
            if s.pos == 0 || avail[0] != 0 {
                break;
            }
            let mut pad = [0u8; 4];
            s.read_exact(&mut pad)?;
            if pad != [0; 4] {
                return Err(Error::Corrupt("xz stream padding"));
            }
        }
        let mut h = [0u8; 12];
        self.src().read_exact(&mut h)?;
        if h[..6] != MAGIC {
            return Err(Error::Corrupt("xz stream header"));
        }
        if crc32fast::hash(&h[6..8]) != u32::from_le_bytes([h[8], h[9], h[10], h[11]]) || h[6] != 0 || h[7] > 15 {
            return Err(Error::Corrupt("xz stream flags"));
        }
        self.stream_flags = [h[6], h[7]];
        self.blocks.clear();
        self.check = Check::new(h[7])?;
        Ok(true)
    }

    /// At a block boundary: start the next block, or consume and verify index+footer.
    /// Returns false when the whole input is done.
    fn next_block(&mut self) -> Result<bool> {
        loop {
            if !self.started {
                if !self.stream_header()? {
                    if self.src().pos == 0 {
                        return Err(Error::Corrupt("empty xz input"));
                    }
                    return Ok(false);
                }
                self.started = true;
            }
            let mut first = [0u8; 1];
            self.src().read_exact(&mut first)?;
            if first[0] == 0 {
                // Index: indicator(0x00), count, records, padding, crc32; then 12-byte footer.
                let expected_flags = self.stream_flags;
                let s = self.src.as_mut().expect("xz source present between blocks");
                let start = s.pos - 1;
                let mut idx_crc = crc32fast::Hasher::new();
                idx_crc.update(&first);
                let n = read_varint_hashed(s, &mut idx_crc)?;
                if n != self.blocks.len() as u64 {
                    return Err(Error::Corrupt("xz index record count"));
                }
                for &(exp_unpadded, exp_uncomp) in &self.blocks {
                    let unpadded = read_varint_hashed(s, &mut idx_crc)?;
                    let uncomp = read_varint_hashed(s, &mut idx_crc)?;
                    if unpadded == 0 || unpadded != exp_unpadded || uncomp != exp_uncomp {
                        return Err(Error::Corrupt("xz index record mismatch"));
                    }
                }
                let pad = (4 - (s.pos - start) % 4) % 4;
                let mut pad_buf = [0u8; 3];
                s.read_exact(&mut pad_buf[..pad as usize])?;
                if pad_buf[..pad as usize].iter().any(|&b| b != 0) {
                    return Err(Error::Corrupt("xz index padding"));
                }
                idx_crc.update(&pad_buf[..pad as usize]);
                let mut stored_idx_crc = [0u8; 4];
                s.read_exact(&mut stored_idx_crc)?;
                if idx_crc.finalize() != u32::from_le_bytes(stored_idx_crc) {
                    return Err(Error::Corrupt("xz index checksum"));
                }
                let actual_index_size = s.pos - start;

                let mut foot = [0u8; 12];
                s.read_exact(&mut foot)?;
                if &foot[10..12] != b"YZ" {
                    return Err(Error::Corrupt("xz stream footer"));
                }
                let stored_foot_crc = u32::from_le_bytes([foot[0], foot[1], foot[2], foot[3]]);
                if crc32fast::hash(&foot[4..10]) != stored_foot_crc {
                    return Err(Error::Corrupt("xz stream footer checksum"));
                }
                let back_size = (u32::from_le_bytes([foot[4], foot[5], foot[6], foot[7]]) as u64 + 1) * 4;
                if back_size != actual_index_size {
                    return Err(Error::Corrupt("xz stream footer backward size"));
                }
                if foot[8..10] != expected_flags {
                    return Err(Error::Corrupt("xz stream flags mismatch"));
                }
                self.started = false;
                self.blocks.clear();
                continue;
            }
            let size = (first[0] as usize + 1) * 4;
            let mut hb = [0u8; 1024];
            hb[0] = first[0];
            self.src().read_exact(&mut hb[1..size])?;
            let h = &hb[..size];
            let body = &h[..size - 4];
            if crc32fast::hash(body) != u32::from_le_bytes([h[size - 4], h[size - 3], h[size - 2], h[size - 1]]) {
                return Err(Error::Corrupt("xz block header checksum"));
            }
            let flags = body[1];
            if flags & 0x3c != 0 {
                return Err(Error::Unsupported("xz block flags"));
            }
            let mut p = 2;
            let expected_compressed = if flags & 0x40 != 0 {
                let c = varint(body, &mut p)?;
                if c == 0 {
                    return Err(Error::Corrupt("xz block compressed size"));
                }
                Some(c)
            } else {
                None
            };
            let expected_uncompressed = if flags & 0x80 != 0 {
                Some(varint(body, &mut p)?)
            } else {
                None
            };
            let nfilters = (flags & 3) + 1;
            if nfilters != 1 {
                return Err(Error::Unsupported("xz filter chain (BCJ/delta)"));
            }
            let id = varint(body, &mut p)?;
            let psize = varint(body, &mut p)?;
            if id != 0x21 || psize != 1 {
                return Err(Error::Unsupported("xz filter"));
            }
            let dp = *body.get(p).ok_or(Error::Corrupt("xz block header"))?;
            p += 1;
            if dp > 40 {
                return Err(Error::Corrupt("xz dictionary size"));
            }
            if body[p..].iter().any(|&b| b != 0) {
                return Err(Error::Corrupt("xz block header padding"));
            }
            let dict = if dp == 40 { u32::MAX } else { (2 | (dp as u32 & 1)) << (dp / 2 + 11) };
            let src = self.src.take().expect("source present");
            self.cur_block = BlockMeta {
                header_size: size as u64,
                data_start: src.pos,
                expected_compressed,
                expected_uncompressed,
                uncompressed_seen: 0,
            };
            self.block = Some(Lzma2Decoder::new(src, dict));
            return Ok(true);
        }
    }

    fn finish_block(&mut self) -> Result<()> {
        let block = self.block.take().expect("block present");
        let src = block.into_inner();
        let used = src.pos - self.cur_block.data_start;
        self.src = Some(src);
        if let Some(exp_c) = self.cur_block.expected_compressed {
            if used != exp_c {
                return Err(Error::Corrupt("xz block compressed size mismatch"));
            }
        }
        if let Some(exp_u) = self.cur_block.expected_uncompressed {
            if self.cur_block.uncompressed_seen != exp_u {
                return Err(Error::Corrupt("xz block uncompressed size mismatch"));
            }
        }
        let pad = (4 - used % 4) % 4;
        let mut z = [0u8; 3];
        self.src().read_exact(&mut z[..pad as usize])?;
        if z.iter().any(|&b| b != 0) {
            return Err(Error::Corrupt("xz block padding"));
        }
        let check_len = self.check.byte_len() as u64;
        let mut check = core::mem::replace(&mut self.check, Check::None);
        let r = check.verify(self.src());
        self.check = check;
        r?;
        let unpadded = self
            .cur_block
            .header_size
            .checked_add(used)
            .and_then(|v| v.checked_add(check_len))
            .ok_or(Error::TooLarge)?;
        self.blocks.push((unpadded, self.cur_block.uncompressed_seen));
        Ok(())
    }
}

impl<I: Input> Input for XzDecoder<I> {
    fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if self.done {
                return Ok(0);
            }
            if let Some(b) = self.block.as_mut() {
                let n = b.read(out)?;
                if n > 0 {
                    self.cur_block.uncompressed_seen =
                        self.cur_block.uncompressed_seen.checked_add(n as u64).ok_or(Error::TooLarge)?;
                    self.check.update(&out[..n]);
                    return Ok(n);
                }
                self.finish_block()?;
                continue;
            }
            if !self.next_block()? {
                self.done = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8; 32]) -> alloc::string::String {
        let mut s = alloc::string::String::with_capacity(64);
        for b in bytes {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn sha256_one_shot(data: &[u8]) -> alloc::string::String {
        let mut h = Sha256::new();
        h.update(data);
        hex(&h.finalize())
    }

    #[test]
    fn nist_sha256_vectors() {
        assert_eq!(
            sha256_one_shot(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_one_shot(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_one_shot(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Padding-boundary lengths (55/56/63/64/65/119/120 bytes of b'a').
        let cases: &[(usize, &str)] = &[
            (55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"),
            (56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"),
            (63, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"),
            (64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"),
            (65, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"),
            (119, "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb"),
            (120, "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c"),
        ];
        for &(len, expected) in cases {
            let input = alloc::vec![b'a'; len];
            assert_eq!(sha256_one_shot(&input), expected, "SHA-256 mismatch at len={len}");
        }
    }

    #[test]
    fn varint_rejects_overlong_and_non_canonical() {
        let mut p = 0;
        assert!(varint(&[0x80, 0x00], &mut p).is_err());
        let mut p = 0;
        assert!(varint(&[0x81, 0x00], &mut p).is_err());
        let mut p = 0;
        assert!(varint(&[0x81; 9], &mut p).is_err());
        let mut p = 0;
        assert_eq!(varint(&[0x81, 0x01], &mut p).unwrap(), 129);
    }

    #[test]
    fn sha256_streaming_multiblock_matches_one_shot() {
        let data: alloc::vec::Vec<u8> = (0..1024usize).map(|i| (i * 37 + 13) as u8).collect();
        let expected = sha256_one_shot(&data);
        for step in [1usize, 7, 13, 55, 56, 63, 64, 65, 128, 137] {
            let mut h = Sha256::new();
            for chunk in data.chunks(step) {
                h.update(chunk);
            }
            assert_eq!(hex(&h.finalize()), expected, "mismatch at step={step}");
        }
        // Reset check matches FIPS 180-4 empty message.
        let mut h = Sha256::new();
        h.update(&data);
        let _ = h.finalize();
        assert_eq!(sha256_one_shot(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }

    #[test]
    fn crc64_ecma182_vector_and_slicing_equivalence() {
        // Standard CRC-64/XZ check value for b"123456789".
        assert_eq!(!crc64_update(!0, b"123456789"), 0x995d_c9bb_df19_39fa);
        assert_eq!(!crc64_update(!0, b""), 0);

        let data: alloc::vec::Vec<u8> = (0..129usize).map(|i| (i * 73 + 5) as u8).collect();
        for len in 0..=data.len() {
            let slice = &data[..len];
            let fast = !crc64_update(!0, slice);
            let mut ref_c = !0u64;
            for &b in slice {
                ref_c = CRC64_TABLES[0][((ref_c ^ b as u64) & 0xff) as usize] ^ (ref_c >> 8);
            }
            assert_eq!(fast, !ref_c, "mismatch at len={len}");
        }
        // Split across unaligned boundaries matches one-shot.
        let mut split = !0u64;
        for chunk in data.chunks(13) {
            split = crc64_update(split, chunk);
        }
        assert_eq!(!split, !crc64_update(!0, &data));
    }
}
