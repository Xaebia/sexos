// SPDX-License-Identifier: GPL-3.0-only
//! BLAKE2s (RFC 7693), with the HMAC and HKDF WireGuard builds on it.

const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];
const PARAM_HASH32: u32 = 0x0101_0020;

#[inline]
fn zeroize_u32s(words: &mut [u32]) {
    for w in words.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline(always)]
fn load_words(block: &[u8; 64]) -> [u32; 16] {
    [
        u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
        u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
        u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
        u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
        u32::from_le_bytes([block[16], block[17], block[18], block[19]]),
        u32::from_le_bytes([block[20], block[21], block[22], block[23]]),
        u32::from_le_bytes([block[24], block[25], block[26], block[27]]),
        u32::from_le_bytes([block[28], block[29], block[30], block[31]]),
        u32::from_le_bytes([block[32], block[33], block[34], block[35]]),
        u32::from_le_bytes([block[36], block[37], block[38], block[39]]),
        u32::from_le_bytes([block[40], block[41], block[42], block[43]]),
        u32::from_le_bytes([block[44], block[45], block[46], block[47]]),
        u32::from_le_bytes([block[48], block[49], block[50], block[51]]),
        u32::from_le_bytes([block[52], block[53], block[54], block[55]]),
        u32::from_le_bytes([block[56], block[57], block[58], block[59]]),
        u32::from_le_bytes([block[60], block[61], block[62], block[63]]),
    ]
}

#[inline(always)]
fn words_to_bytes32(h: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_le_bytes());
    }
    out
}

#[inline(always)]
fn g4(
    a: &mut [u32; 4],
    b: &mut [u32; 4],
    c: &mut [u32; 4],
    d: &mut [u32; 4],
    x: [u32; 4],
    y: [u32; 4],
) {
    for i in 0..4 {
        a[i] = a[i].wrapping_add(b[i]).wrapping_add(x[i]);
    }
    for i in 0..4 {
        d[i] = (d[i] ^ a[i]).rotate_right(16);
    }
    for i in 0..4 {
        c[i] = c[i].wrapping_add(d[i]);
    }
    for i in 0..4 {
        b[i] = (b[i] ^ c[i]).rotate_right(12);
    }
    for i in 0..4 {
        a[i] = a[i].wrapping_add(b[i]).wrapping_add(y[i]);
    }
    for i in 0..4 {
        d[i] = (d[i] ^ a[i]).rotate_right(8);
    }
    for i in 0..4 {
        c[i] = c[i].wrapping_add(d[i]);
    }
    for i in 0..4 {
        b[i] = (b[i] ^ c[i]).rotate_right(7);
    }
}

#[inline]
fn compress_words(h: &mut [u32; 8], t: u64, m: &[u32; 16], last: bool) {
    let mut r0 = [h[0], h[1], h[2], h[3]];
    let mut r1 = [h[4], h[5], h[6], h[7]];
    let mut r2 = [IV[0], IV[1], IV[2], IV[3]];
    let mut r3 = [
        IV[4] ^ (t as u32),
        IV[5] ^ ((t >> 32) as u32),
        if last { !IV[6] } else { IV[6] },
        IV[7],
    ];

    macro_rules! round {
        (
            $s0:literal, $s1:literal, $s2:literal, $s3:literal,
            $s4:literal, $s5:literal, $s6:literal, $s7:literal,
            $s8:literal, $s9:literal, $s10:literal, $s11:literal,
            $s12:literal, $s13:literal, $s14:literal, $s15:literal
        ) => {
            g4(
                &mut r0,
                &mut r1,
                &mut r2,
                &mut r3,
                [m[$s0], m[$s2], m[$s4], m[$s6]],
                [m[$s1], m[$s3], m[$s5], m[$s7]],
            );
            r1 = [r1[1], r1[2], r1[3], r1[0]];
            r2 = [r2[2], r2[3], r2[0], r2[1]];
            r3 = [r3[3], r3[0], r3[1], r3[2]];
            g4(
                &mut r0,
                &mut r1,
                &mut r2,
                &mut r3,
                [m[$s8], m[$s10], m[$s12], m[$s14]],
                [m[$s9], m[$s11], m[$s13], m[$s15]],
            );
            r1 = [r1[3], r1[0], r1[1], r1[2]];
            r2 = [r2[2], r2[3], r2[0], r2[1]];
            r3 = [r3[1], r3[2], r3[3], r3[0]];
        };
    }

    round!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    round!(14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3);
    round!(11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4);
    round!(7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8);
    round!(9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13);
    round!(2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9);
    round!(12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11);
    round!(13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10);
    round!(6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5);
    round!(10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0);

    for i in 0..4 {
        h[i] ^= r0[i] ^ r2[i];
        h[i + 4] ^= r1[i] ^ r3[i];
    }
}

#[inline(always)]
fn compress_block(h: &mut [u32; 8], t: u64, block: &[u8; 64], last: bool) {
    let m = load_words(block);
    compress_words(h, t, &m, last);
}

#[inline(always)]
fn hash32_init() -> [u32; 8] {
    let mut h = IV;
    h[0] ^= PARAM_HASH32;
    h
}

pub struct State {
    h: [u32; 8],
    t: u64,
    buf: [u8; 64],
    len: usize,
    out: usize,
}

impl Drop for State {
    fn drop(&mut self) {
        crate::zeroize_bytes(&mut self.buf);
        zeroize_u32s(&mut self.h);
    }
}

impl State {
    pub fn new(out: usize, key: &[u8]) -> Self {
        assert!((1..=32).contains(&out) && key.len() <= 32);
        let mut h = IV;
        h[0] ^= 0x0101_0000 ^ ((key.len() as u32) << 8) ^ out as u32;
        let mut s = Self { h, t: 0, buf: [0; 64], len: 0, out };
        if !key.is_empty() {
            s.buf[..key.len()].copy_from_slice(key);
            s.len = 64;
        }
        s
    }

    pub fn update(&mut self, mut data: &[u8]) -> &mut Self {
        if data.is_empty() {
            return self;
        }
        if self.len > 0 {
            if self.len == 64 {
                self.t += 64;
                compress_block(&mut self.h, self.t, &self.buf, false);
                self.len = 0;
            } else {
                let take = (64 - self.len).min(data.len());
                self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
                self.len += take;
                data = &data[take..];
                if data.is_empty() {
                    return self;
                }
                self.t += 64;
                compress_block(&mut self.h, self.t, &self.buf, false);
                self.len = 0;
            }
        }
        // Compress full blocks directly from input; retain final 1..=64 bytes for `finish`.
        while data.len() > 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.t += 64;
            compress_block(&mut self.h, self.t, block, false);
            data = &data[64..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.len = data.len();
        self
    }

    pub fn finish(&mut self, out: &mut [u8]) {
        self.t += self.len as u64;
        self.buf[self.len..].fill(0);
        compress_block(&mut self.h, self.t, &self.buf, true);
        let full = words_to_bytes32(&self.h);
        out.copy_from_slice(&full[..self.out]);
    }
}

/// Precomputed keyed BLAKE2s-128 state after absorbing a 32-byte key block.
/// Saves one full BLAKE2s compression on every WireGuard MAC1 generation/check.
pub(crate) struct PrecomputedMac {
    h_after_key: [u32; 8],
}

impl Drop for PrecomputedMac {
    fn drop(&mut self) {
        zeroize_u32s(&mut self.h_after_key);
    }
}

impl PrecomputedMac {
    pub(crate) fn new(key: &[u8; 32]) -> Self {
        let mut h = IV;
        h[0] ^= 0x0101_0000 ^ (32u32 << 8) ^ 16u32;
        let mut m = [0u32; 16];
        for i in 0..8 {
            m[i] = u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }
        compress_words(&mut h, 64, &m, false);
        zeroize_u32s(&mut m);
        Self { h_after_key: h }
    }

    /// Computes a 16-byte BLAKE2s MAC for a non-empty `data` slice.
    pub(crate) fn mac_nonempty(&self, mut data: &[u8]) -> [u8; 16] {
        debug_assert!(!data.is_empty());
        let mut h = self.h_after_key;
        let mut t = 64u64;
        while data.len() > 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            t += 64;
            compress_block(&mut h, t, block, false);
            data = &data[64..];
        }
        let mut tail = [0u8; 64];
        tail[..data.len()].copy_from_slice(data);
        t += data.len() as u64;
        compress_block(&mut h, t, &tail, true);
        let mut out = [0u8; 16];
        for i in 0..4 {
            out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_le_bytes());
        }
        zeroize_u32s(&mut h);
        out
    }
}

/// Fast `hash(&[a, b])` for Noise `MixHash(h, data)` where `a` is 32 bytes.
pub(crate) fn hash_mix(a: &[u8; 32], b: &[u8]) -> [u8; 32] {
    let mut h = hash32_init();
    if b.len() <= 32 {
        let mut block = [0u8; 64];
        block[..32].copy_from_slice(a);
        block[32..32 + b.len()].copy_from_slice(b);
        compress_block(&mut h, (32 + b.len()) as u64, &block, true);
        return words_to_bytes32(&h);
    }
    let mut block = [0u8; 64];
    block[..32].copy_from_slice(a);
    block[32..64].copy_from_slice(&b[..32]);
    compress_block(&mut h, 64, &block, false);
    let mut rest = &b[32..];
    let mut t = 64u64;
    while rest.len() > 64 {
        let blk: &[u8; 64] = rest[..64].try_into().unwrap();
        t += 64;
        compress_block(&mut h, t, blk, false);
        rest = &rest[64..];
    }
    block.fill(0);
    block[..rest.len()].copy_from_slice(rest);
    t += rest.len() as u64;
    compress_block(&mut h, t, &block, true);
    words_to_bytes32(&h)
}

pub fn hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut s = State::new(32, &[]);
    for p in parts {
        s.update(p);
    }
    let mut o = [0u8; 32];
    s.finish(&mut o);
    o
}

/// Keyed BLAKE2s with a 16-byte output: WireGuard's MAC.
pub fn mac(key: &[u8], data: &[u8]) -> [u8; 16] {
    let mut o = [0u8; 16];
    State::new(16, key).update(data).finish(&mut o);
    o
}

/// Precomputed HMAC-BLAKE2s state after absorbing `ipad` and `opad`.
struct HmacState {
    inner_h: [u32; 8],
    outer_h: [u32; 8],
}

impl Drop for HmacState {
    fn drop(&mut self) {
        zeroize_u32s(&mut self.inner_h);
        zeroize_u32s(&mut self.outer_h);
    }
}

impl HmacState {
    fn new(key: &[u8]) -> Self {
        let mut k = [0u8; 64];
        if key.len() > 64 {
            k[..32].copy_from_slice(&hash(&[key]));
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut kw = load_words(&k);
        crate::zeroize_bytes(&mut k);
        let mut ipad = [0u32; 16];
        let mut opad = [0u32; 16];
        for i in 0..16 {
            ipad[i] = kw[i] ^ 0x3636_3636;
            opad[i] = kw[i] ^ 0x5c5c_5c5c;
        }
        zeroize_u32s(&mut kw);
        let mut inner_h = hash32_init();
        let mut outer_h = hash32_init();
        compress_words(&mut inner_h, 64, &ipad, false);
        compress_words(&mut outer_h, 64, &opad, false);
        zeroize_u32s(&mut ipad);
        zeroize_u32s(&mut opad);
        Self { inner_h, outer_h }
    }

    fn from_words(key_words: &[u32; 8]) -> Self {
        let mut ipad = [0x3636_3636u32; 16];
        let mut opad = [0x5c5c_5c5cu32; 16];
        for i in 0..8 {
            ipad[i] ^= key_words[i];
            opad[i] ^= key_words[i];
        }
        let mut inner_h = hash32_init();
        let mut outer_h = hash32_init();
        compress_words(&mut inner_h, 64, &ipad, false);
        compress_words(&mut outer_h, 64, &opad, false);
        zeroize_u32s(&mut ipad);
        zeroize_u32s(&mut opad);
        Self { inner_h, outer_h }
    }

    #[inline(always)]
    fn finish_outer(&self, inner_words: &[u32; 8]) -> [u32; 8] {
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(inner_words);
        let mut oh = self.outer_h;
        compress_words(&mut oh, 96, &m, true);
        zeroize_u32s(&mut m);
        oh
    }

    /// HMAC for an arbitrary slice list, returning raw BLAKE2s words.
    fn mac_parts_words(&self, parts: &[&[u8]]) -> [u32; 8] {
        let mut total_len = 0usize;
        for p in parts {
            total_len += p.len();
        }
        if total_len == 0 {
            // Only `ipad` was absorbed; wait — `inner_h` compressed `ipad` with `last = false`,
            // so empty payload needs a single compression with `last = true` on `ipad`!
            // That path is handled by `hmac_empty_input` or `State`.
            unreachable!("caller handles empty payload")
        }
        let mut h = self.inner_h;
        let mut t = 64u64;
        let mut buf = [0u8; 64];
        let mut len = 0usize;
        for &mut_p in parts {
            let mut data = mut_p;
            if data.is_empty() {
                continue;
            }
            if len > 0 {
                if len == 64 {
                    t += 64;
                    compress_block(&mut h, t, &buf, false);
                } else {
                    let take = (64 - len).min(data.len());
                    buf[len..len + take].copy_from_slice(&data[..take]);
                    len += take;
                    data = &data[take..];
                    if data.is_empty() {
                        continue;
                    }
                    t += 64;
                    compress_block(&mut h, t, &buf, false);
                }
            }
            while data.len() > 64 {
                let blk: &[u8; 64] = data[..64].try_into().unwrap();
                t += 64;
                compress_block(&mut h, t, blk, false);
                data = &data[64..];
            }
            buf[..data.len()].copy_from_slice(data);
            len = data.len();
        }
        buf[len..].fill(0);
        t += len as u64;
        compress_block(&mut h, t, &buf, true);
        crate::zeroize_bytes(&mut buf);
        let out = self.finish_outer(&h);
        zeroize_u32s(&mut h);
        out
    }

    #[inline(always)]
    fn mac_byte_words(&self, b: u8) -> [u32; 8] {
        let mut m = [0u32; 16];
        m[0] = b as u32;
        let mut h = self.inner_h;
        compress_words(&mut h, 65, &m, true);
        let out = self.finish_outer(&h);
        zeroize_u32s(&mut h);
        out
    }

    #[inline(always)]
    fn mac_words_plus_byte(&self, prev: &[u32; 8], b: u8) -> [u32; 8] {
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(prev);
        m[8] = b as u32;
        let mut h = self.inner_h;
        compress_words(&mut h, 97, &m, true);
        zeroize_u32s(&mut m);
        let out = self.finish_outer(&h);
        zeroize_u32s(&mut h);
        out
    }
}

pub fn hmac(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let any_data = parts.iter().any(|p| !p.is_empty());
    if !any_data {
        let mut k = [0u8; 64];
        if key.len() > 64 {
            k[..32].copy_from_slice(&hash(&[key]));
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut kw = load_words(&k);
        crate::zeroize_bytes(&mut k);
        let mut ipad = [0u32; 16];
        let mut opad = [0u32; 16];
        for i in 0..16 {
            ipad[i] = kw[i] ^ 0x3636_3636;
            opad[i] = kw[i] ^ 0x5c5c_5c5c;
        }
        zeroize_u32s(&mut kw);
        let mut ih = hash32_init();
        compress_words(&mut ih, 64, &ipad, true);
        let mut oh = hash32_init();
        compress_words(&mut oh, 64, &opad, false);
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(&ih);
        compress_words(&mut oh, 96, &m, true);
        let out = words_to_bytes32(&oh);
        zeroize_u32s(&mut ipad);
        zeroize_u32s(&mut opad);
        zeroize_u32s(&mut ih);
        zeroize_u32s(&mut oh);
        zeroize_u32s(&mut m);
        return out;
    }
    let st = HmacState::new(key);
    let mut words = st.mac_parts_words(parts);
    let out = words_to_bytes32(&words);
    zeroize_u32s(&mut words);
    out
}

/// HKDF with HMAC-BLAKE2s, giving `N` keys (WireGuard's KDF1/2/3).
pub fn kdf<const N: usize>(key: &[u8; 32], input: &[u8]) -> [[u8; 32]; N] {
    let mut t0_words = if input.is_empty() {
        let mut kw = [0u32; 8];
        for i in 0..8 {
            kw[i] = u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }
        let mut ipad = [0x3636_3636u32; 16];
        let mut opad = [0x5c5c_5c5cu32; 16];
        for i in 0..8 {
            ipad[i] ^= kw[i];
            opad[i] ^= kw[i];
        }
        zeroize_u32s(&mut kw);
        let mut ih = hash32_init();
        compress_words(&mut ih, 64, &ipad, true);
        let mut oh = hash32_init();
        compress_words(&mut oh, 64, &opad, false);
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(&ih);
        compress_words(&mut oh, 96, &m, true);
        zeroize_u32s(&mut ipad);
        zeroize_u32s(&mut opad);
        zeroize_u32s(&mut ih);
        zeroize_u32s(&mut m);
        oh
    } else {
        let st = HmacState::new(key);
        st.mac_parts_words(&[input])
    };
    let hk = HmacState::from_words(&t0_words);
    zeroize_u32s(&mut t0_words);
    let mut out = [[0u8; 32]; N];
    let mut prev = [0u32; 8];
    for i in 0..N {
        prev = if i == 0 {
            hk.mac_byte_words(1)
        } else {
            hk.mac_words_plus_byte(&prev, i as u8 + 1)
        };
        out[i] = words_to_bytes32(&prev);
    }
    zeroize_u32s(&mut prev);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex(s: &str) -> alloc::vec::Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }
    #[test]
    fn rfc7693_and_keyed_vectors() {
        assert_eq!(
            hash(&[b"abc"]).to_vec(),
            hex("508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982")
        );
        assert_eq!(
            hash(&[]).to_vec(),
            hex("69217a3079908094e11121d042354a7c1f55b6482ca1a51e1b250dfd1ed0eef9")
        );
        // BLAKE2s reference KAT: key 00..1f, message 00..fe (255 bytes).
        let key: alloc::vec::Vec<u8> = (0..32).collect();
        let msg: alloc::vec::Vec<u8> = (0..255).collect();
        let mut o = [0u8; 32];
        State::new(32, &key).update(&msg).finish(&mut o);
        assert_eq!(
            o.to_vec(),
            hex("3fb735061abc519dfe979e54c1ee5bfad0a9d858b3315bad34bde999efd724dd")
        );
        // Split updates give the same digest.
        let mut s = State::new(32, &key);
        for c in msg.chunks(13) {
            s.update(c);
        }
        let mut p = [0u8; 32];
        s.finish(&mut p);
        assert_eq!(o, p);
    }
}
