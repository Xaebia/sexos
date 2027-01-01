// SPDX-License-Identifier: GPL-3.0-only
//! Portable, `#![no_std]`, zero-`unsafe` hot-path primitives shared across volume drivers:
//! Slice-by-8 CRC32C, `u64` SWAR zero-slice detection, `u64` SWAR bitmap population count,
//! first-zero-bit search, contiguous zero-run claiming/scanning, and static zero page.

/// Static read-only zero page for zeroing clusters, holes, and truncation tails without
/// heap allocations or stack pressure.
pub(crate) static ZERO_PAGE: [u8; 4096] = [0u8; 4096];

const fn crc32c_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

static CRC32C_T: [[u32; 256]; 8] = crc32c_tables();

/// Raw Castagnoli CRC32C update (no pre/post inversion), using Slice-by-8 lookup tables.
#[inline]
pub fn crc32c_raw(seed: u32, data: &[u8]) -> u32 {
    let mut c = seed;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ c;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        c = CRC32C_T[7][(lo & 0xFF) as usize]
            ^ CRC32C_T[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_T[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_T[4][(lo >> 24) as usize]
            ^ CRC32C_T[3][(hi & 0xFF) as usize]
            ^ CRC32C_T[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_T[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_T[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC32C_T[0][((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c
}

/// Returns true iff every byte in `data` is 0, using 4x-unrolled `u64` SWAR word loads.
#[inline]
pub(crate) fn is_all_zero(data: &[u8]) -> bool {
    let mut blocks = data.chunks_exact(32);
    for b in &mut blocks {
        let w0 = u64::from_ne_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_ne_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_ne_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_ne_bytes(b[24..32].try_into().unwrap());
        if (w0 | w1 | w2 | w3) != 0 {
            return false;
        }
    }
    let mut words = blocks.remainder().chunks_exact(8);
    for w in &mut words {
        if u64::from_ne_bytes(w.try_into().unwrap()) != 0 {
            return false;
        }
    }
    words.remainder().iter().all(|&b| b == 0)
}

/// Counts set bits in the first `num_bits` bits of `data` (LSB-first per byte) using
/// `u64` SWAR popcount. Clamped to `data.len() * 8`.
#[inline]
pub(crate) fn count_ones_bits(data: &[u8], num_bits: usize) -> u64 {
    let bits = num_bits.min(data.len().saturating_mul(8));
    let full_bytes = bits / 8;
    let rem_bits = bits % 8;
    let mut ones = 0u64;
    let mut words = data[..full_bytes].chunks_exact(8);
    for w in &mut words {
        ones += u64::from_ne_bytes(w.try_into().unwrap()).count_ones() as u64;
    }
    for &b in words.remainder() {
        ones += b.count_ones() as u64;
    }
    if rem_bits != 0 {
        let mask = (1u8 << rem_bits) - 1;
        ones += (data[full_bytes] & mask).count_ones() as u64;
    }
    ones
}

/// Finds the lowest bit index in `start..limit` whose bit in `bitmap` is 0.
/// Uses `u64` SWAR word scans and `trailing_zeros`.
pub(crate) fn find_first_zero_bit(bitmap: &[u8], start: usize, limit: usize) -> Option<usize> {
    let limit = limit.min(bitmap.len().saturating_mul(8));
    if start >= limit {
        return None;
    }
    let mut bit = start;
    // Handle leading unaligned bits up to the next byte boundary.
    let bit_off = bit & 7;
    if bit_off != 0 {
        let inv = (!bitmap[bit >> 3]) >> bit_off;
        if inv != 0 {
            let idx = bit + inv.trailing_zeros() as usize;
            return (idx < limit).then_some(idx);
        }
        bit = (bit + 7) & !7;
        if bit >= limit {
            return None;
        }
    }
    // Advance byte-by-byte until 8-byte aligned (at most 7 bytes) or limit.
    let mut byte_idx = bit >> 3;
    let end_full_bytes = limit >> 3;
    while byte_idx < end_full_bytes && (byte_idx & 7) != 0 {
        let b = bitmap[byte_idx];
        if b != 0xFF {
            let idx = (byte_idx << 3) + (!b).trailing_zeros() as usize;
            return (idx < limit).then_some(idx);
        }
        byte_idx += 1;
    }
    // Main `u64` SWAR loop: 64 bits per step.
    while byte_idx + 8 <= end_full_bytes {
        let w = u64::from_le_bytes(bitmap[byte_idx..byte_idx + 8].try_into().unwrap());
        if w != u64::MAX {
            let idx = (byte_idx << 3) + (!w).trailing_zeros() as usize;
            return (idx < limit).then_some(idx);
        }
        byte_idx += 8;
    }
    // Remaining full bytes.
    while byte_idx < end_full_bytes {
        let b = bitmap[byte_idx];
        if b != 0xFF {
            let idx = (byte_idx << 3) + (!b).trailing_zeros() as usize;
            return (idx < limit).then_some(idx);
        }
        byte_idx += 1;
    }
    // Final partial byte.
    let rem_bits = limit & 7;
    if rem_bits != 0 {
        let b = bitmap[byte_idx];
        let mask = (1u8 << rem_bits) - 1;
        let inv = (!b) & mask;
        if inv != 0 {
            return Some((byte_idx << 3) + inv.trailing_zeros() as usize);
        }
    }
    None
}

/// Claims up to `max_want` contiguous zero bits starting at `start` (bounded by `limit`),
/// setting them to 1 in `bitmap`, and returns the count claimed.
pub(crate) fn claim_zero_run(bitmap: &mut [u8], start: usize, limit: usize, max_want: usize) -> usize {
    let limit = limit.min(bitmap.len().saturating_mul(8));
    if start >= limit || max_want == 0 {
        return 0;
    }
    let cap = (limit - start).min(max_want);
    let mut n = 0usize;
    let mut bit = start;
    // Unaligned leading bits within the starting byte.
    let bit_off = bit & 7;
    if bit_off != 0 {
        let avail = (8 - bit_off).min(cap);
        let shifted = bitmap[bit >> 3] >> bit_off;
        let tz = (shifted.trailing_zeros() as usize).min(avail);
        if tz > 0 {
            let mask = (((1u16 << tz) - 1) as u8) << bit_off;
            bitmap[bit >> 3] |= mask;
            n += tz;
            bit += tz;
        }
        if tz < avail || n == cap {
            return n;
        }
    }
    // Now `bit` is byte-aligned (`bit & 7 == 0`).
    let mut byte_idx = bit >> 3;
    while cap - n >= 64 {
        let w = u64::from_le_bytes(bitmap[byte_idx..byte_idx + 8].try_into().unwrap());
        if w == 0 {
            bitmap[byte_idx..byte_idx + 8].fill(0xFF);
            n += 64;
            byte_idx += 8;
        } else {
            let tz = w.trailing_zeros() as usize;
            if tz > 0 {
                let mask = (1u64 << tz) - 1;
                bitmap[byte_idx..byte_idx + 8].copy_from_slice(&(w | mask).to_le_bytes());
                n += tz;
            }
            return n;
        }
    }
    while cap - n >= 8 {
        let b = bitmap[byte_idx];
        if b == 0 {
            bitmap[byte_idx] = 0xFF;
            n += 8;
            byte_idx += 1;
        } else {
            let tz = b.trailing_zeros() as usize;
            if tz > 0 {
                bitmap[byte_idx] = b | ((1u8 << tz) - 1);
                n += tz;
            }
            return n;
        }
    }
    let rem = cap - n;
    if rem > 0 {
        let b = bitmap[byte_idx];
        let tz = (b.trailing_zeros() as usize).min(rem);
        if tz > 0 {
            bitmap[byte_idx] = b | ((1u8 << tz) - 1);
            n += tz;
        }
    }
    n
}

/// Sets (`on == true`) or clears (`on == false`) `count` bits starting at `start` in `bitmap`.
/// Returns the exact number of bits whose state actually flipped.
pub(crate) fn set_bit_run(bitmap: &mut [u8], start: usize, count: usize, on: bool) -> u64 {
    let max_bits = bitmap.len().saturating_mul(8);
    if count == 0 || start >= max_bits {
        return 0;
    }
    let count = count.min(max_bits - start);
    let mut changed = 0u64;
    let mut bit = start;
    let mut rem = count;
    let bit_off = bit & 7;
    if bit_off != 0 {
        let take = (8 - bit_off).min(rem);
        let mask = (((1u16 << take) - 1) as u8) << bit_off;
        let b = &mut bitmap[bit >> 3];
        let before = (*b & mask).count_ones() as u64;
        if on {
            *b |= mask;
            changed += take as u64 - before;
        } else {
            *b &= !mask;
            changed += before;
        }
        bit += take;
        rem -= take;
    }
    let mut byte_idx = bit >> 3;
    let full_bytes = rem >> 3;
    if full_bytes > 0 {
        let slice = &mut bitmap[byte_idx..byte_idx + full_bytes];
        let ones = count_ones_bits(slice, full_bytes * 8);
        if on {
            changed += (full_bytes as u64) * 8 - ones;
            slice.fill(0xFF);
        } else {
            changed += ones;
            slice.fill(0x00);
        }
        byte_idx += full_bytes;
        rem &= 7;
    }
    if rem > 0 {
        let mask = (1u8 << rem) - 1;
        let b = &mut bitmap[byte_idx];
        let before = (*b & mask).count_ones() as u64;
        if on {
            *b |= mask;
            changed += rem as u64 - before;
        } else {
            *b &= !mask;
            changed += before;
        }
    }
    changed
}

/// Returns true iff all `count` bits starting at `start` in `bitmap` are 0.
pub(crate) fn is_bit_run_zero(bitmap: &[u8], start: usize, count: usize) -> bool {
    let max_bits = bitmap.len().saturating_mul(8);
    if count == 0 || start >= max_bits {
        return true;
    }
    let count = count.min(max_bits - start);
    let mut bit = start;
    let mut rem = count;
    let bit_off = bit & 7;
    if bit_off != 0 {
        let take = (8 - bit_off).min(rem);
        let mask = (((1u16 << take) - 1) as u8) << bit_off;
        if bitmap[bit >> 3] & mask != 0 {
            return false;
        }
        bit += take;
        rem -= take;
    }
    let byte_idx = bit >> 3;
    let full_bytes = rem >> 3;
    if full_bytes > 0 && !is_all_zero(&bitmap[byte_idx..byte_idx + full_bytes]) {
        return false;
    }
    let tail = rem & 7;
    if tail > 0 {
        let mask = (1u8 << tail) - 1;
        if bitmap[byte_idx + full_bytes] & mask != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn scan_word_zero_run(mut w: u64, mut avail: usize, mut bit: usize, need: u64, cur_run: &mut u64) -> Option<usize> {
    if avail < 64 {
        w &= (1u64 << avail) - 1;
    }
    if w == 0 {
        let left = need - *cur_run;
        if (avail as u64) >= left {
            return Some(bit + left as usize);
        }
        *cur_run += avail as u64;
        return None;
    }
    if avail == 64 && w == u64::MAX {
        *cur_run = 0;
        return None;
    }
    while avail > 0 {
        if w == 0 {
            let left = need - *cur_run;
            if (avail as u64) >= left {
                return Some(bit + left as usize);
            }
            *cur_run += avail as u64;
            return None;
        }
        let tz = (w.trailing_zeros() as usize).min(avail);
        if tz > 0 {
            let left = need - *cur_run;
            if (tz as u64) >= left {
                return Some(bit + left as usize);
            }
            *cur_run += tz as u64;
            bit += tz;
            avail -= tz;
            if avail == 0 {
                return None;
            }
            w >>= tz;
        }
        *cur_run = 0;
        let to = (w.trailing_ones() as usize).min(avail);
        bit += to;
        avail -= to;
        if avail == 0 {
            return None;
        }
        w >>= to;
    }
    None
}

/// Scans bits `bit_start..bit_end` within `slice` looking for a run of `need` contiguous
/// zero bits (continuing a run of `*cur_run` zero bits from earlier sectors).
/// Returns `Some(end_bit_exclusive)` as soon as `*cur_run` reaches `need`.
pub(crate) fn scan_zero_run_in_slice(
    slice: &[u8],
    bit_start: usize,
    bit_end: usize,
    need: u64,
    cur_run: &mut u64,
) -> Option<usize> {
    let bit_end = bit_end.min(slice.len().saturating_mul(8));
    if need == 0 || bit_start >= bit_end {
        return None;
    }
    let mut bit = bit_start;
    let bit_off = bit & 7;
    if bit_off != 0 {
        let avail = (8 - bit_off).min(bit_end - bit);
        let w = (slice[bit >> 3] >> bit_off) as u64;
        if let Some(end) = scan_word_zero_run(w, avail, bit, need, cur_run) {
            return Some(end);
        }
        bit += avail;
        if bit >= bit_end {
            return None;
        }
    }
    let mut byte_idx = bit >> 3;
    let end_full_bytes = bit_end >> 3;
    while byte_idx < end_full_bytes && (byte_idx & 7) != 0 {
        let w = slice[byte_idx] as u64;
        if let Some(end) = scan_word_zero_run(w, 8, byte_idx << 3, need, cur_run) {
            return Some(end);
        }
        byte_idx += 1;
    }
    while byte_idx + 8 <= end_full_bytes {
        let w = u64::from_le_bytes(slice[byte_idx..byte_idx + 8].try_into().unwrap());
        if let Some(end) = scan_word_zero_run(w, 64, byte_idx << 3, need, cur_run) {
            return Some(end);
        }
        byte_idx += 8;
    }
    while byte_idx < end_full_bytes {
        let w = slice[byte_idx] as u64;
        if let Some(end) = scan_word_zero_run(w, 8, byte_idx << 3, need, cur_run) {
            return Some(end);
        }
        byte_idx += 1;
    }
    let rem_bits = bit_end & 7;
    if rem_bits != 0 {
        let w = slice[byte_idx] as u64;
        if let Some(end) = scan_word_zero_run(w, rem_bits, byte_idx << 3, need, cur_run) {
            return Some(end);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn swar_bitmap_primitives_match_scalar_oracle() {
        let mut bm = vec![0u8; 73];
        for (i, b) in bm.iter_mut().enumerate() {
            *b = ((i * 37 + 11) as u8) | 0xA5;
        }
        bm[3] = 0xFF;
        bm[4..12].fill(0xFF);
        bm[20..28].fill(0x00);

        let limit = bm.len() * 8 - 3;
        // find_first_zero_bit vs scalar across every start offset.
        for start in 0..=limit {
            let scalar = (start..limit).find(|&i| bm[i / 8] & (1 << (i % 8)) == 0);
            assert_eq!(find_first_zero_bit(&bm, start, limit), scalar, "start={start}");
        }
        // count_ones_bits vs scalar across every bit length.
        for bits in 0..=bm.len() * 8 {
            let scalar = (0..bits).filter(|&i| bm[i / 8] & (1 << (i % 8)) != 0).count() as u64;
            assert_eq!(count_ones_bits(&bm, bits), scalar, "bits={bits}");
        }
        // claim_zero_run vs scalar.
        for start in [0usize, 1, 7, 8, 159, 160, 161, 223, 575] {
            for max_want in [0usize, 1, 3, 7, 8, 63, 64, 65, 100] {
                let mut a = bm.clone();
                let mut b = bm.clone();
                let got = claim_zero_run(&mut a, start, limit, max_want);
                let mut want = 0usize;
                while want < max_want && start + want < limit && b[(start + want) / 8] & (1 << ((start + want) % 8)) == 0 {
                    b[(start + want) / 8] |= 1 << ((start + want) % 8);
                    want += 1;
                }
                assert_eq!(got, want, "start={start} max_want={max_want}");
                assert_eq!(a, b, "bitmap mismatch start={start} max_want={max_want}");
            }
        }
        // set_bit_run + is_bit_run_zero vs scalar.
        for on in [true, false] {
            for start in [0usize, 3, 7, 8, 13, 64, 127, 500] {
                for count in [0usize, 1, 5, 8, 17, 64, 71] {
                    if start + count > bm.len() * 8 { continue; }
                    let mut a = bm.clone();
                    let mut b = bm.clone();
                    let got = set_bit_run(&mut a, start, count, on);
                    let mut expected = 0u64;
                    for k in start..start + count {
                        let mask = 1u8 << (k % 8);
                        if (b[k / 8] & mask != 0) != on {
                            b[k / 8] ^= mask;
                            expected += 1;
                        }
                    }
                    assert_eq!(got, expected);
                    assert_eq!(a, b);
                    if !on {
                        assert!(is_bit_run_zero(&a, start, count));
                    }
                }
            }
        }
    }

    #[test]
    fn scan_zero_run_matches_scalar_across_edges() {
        let mut s = vec![0xFFu8; 64];
        // Carve zero runs of lengths 1, 5, 67, and 130 at various alignments.
        set_bit_run(&mut s, 3, 1, false);
        set_bit_run(&mut s, 11, 5, false);
        set_bit_run(&mut s, 61, 67, false);
        set_bit_run(&mut s, 250, 130, false);

        for start in [0usize, 1, 3, 4, 11, 60, 62, 249, 251] {
            for end in [start, 16, 64, 130, 385, 512] {
                if end < start { continue; }
                for need in [1u64, 2, 5, 6, 67, 68, 130, 131] {
                    let mut run = 0u64;
                    let got = scan_zero_run_in_slice(&s, start, end, need, &mut run);
                    let mut srun = 0u64;
                    let mut want = None;
                    for bit in start..end {
                        if s[bit / 8] & (1 << (bit % 8)) != 0 {
                            srun = 0;
                        } else {
                            srun += 1;
                            if srun == need {
                                want = Some(bit + 1);
                                break;
                            }
                        }
                    }
                    assert_eq!(got, want, "start={start} end={end} need={need}");
                    if want.is_none() {
                        assert_eq!(run, srun);
                    }
                }
            }
        }
    }

    #[test]
    fn scan_zero_run_same_byte_and_exhaustive_subranges() {
        // Concrete repro: same-byte unaligned range [1..5) has only 4 zero bits, never satisfies need=5.
        let mut run = 0u64;
        assert_eq!(scan_zero_run_in_slice(&[0x00], 1, 5, 5, &mut run), None);
        assert_eq!(run, 4);
        // Oversized bit_end is clamped to slice.len() * 8 without panic.
        let mut run_clamp = 0u64;
        assert_eq!(scan_zero_run_in_slice(&[0x00], 1, 100, 8, &mut run_clamp), None);
        assert_eq!(run_clamp, 7);

        // Exhaustive oracle check across every (start, end) pair in 0..=24 (all same-byte,
        // cross-byte, and multi-byte unaligned pairs), multiple bit patterns, initial runs, and needs.
        let patterns: [&[u8]; 4] = [
            &[0x00, 0x00, 0x00],
            &[0xFF, 0xFF, 0xFF],
            &[0x01, 0x80, 0x18],
            &[0xAA, 0x00, 0x55],
        ];
        for pat in patterns {
            for start in 0..=24usize {
                for end in start..=24usize {
                    for init_run in [0u64, 1, 2] {
                        for need in (init_run + 1)..=(init_run + 10) {
                            let mut r = init_run;
                            let got = scan_zero_run_in_slice(pat, start, end, need, &mut r);
                            let mut sr = init_run;
                            let mut want = None;
                            for bit in start..end {
                                if pat[bit / 8] & (1 << (bit % 8)) != 0 {
                                    sr = 0;
                                } else {
                                    sr += 1;
                                    if sr == need {
                                        want = Some(bit + 1);
                                        break;
                                    }
                                }
                            }
                            assert_eq!(got, want, "pat={pat:02x?} start={start} end={end} init={init_run} need={need}");
                            if want.is_none() {
                                assert_eq!(r, sr, "run mismatch pat={pat:02x?} start={start} end={end}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn is_all_zero_matches_scalar() {
        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 512, 4096] {
            let mut v = vec![0u8; len];
            assert!(is_all_zero(&v));
            if len > 0 {
                for pos in [0, len / 2, len - 1] {
                    v[pos] = 1;
                    assert!(!is_all_zero(&v));
                    v[pos] = 0;
                }
            }
        }
    }

    #[test]
    fn bench_fast_primitives_before_vs_after() {
        use core::hint::black_box;
        use std::time::Instant;
        let is_release = !cfg!(debug_assertions);
        let scale = if is_release { 1 } else { 20 };

        // 1. 4 KiB all-zero detection: scalar byte loop vs 4x-unrolled u64 SWAR
        let zeros = vec![0u8; 4096];
        let z_iters = (200_000 / scale).max(200);
        let t0 = Instant::now();
        let mut z0 = 0usize;
        for _ in 0..z_iters {
            if black_box(&zeros).iter().all(|b| *b == 0) { z0 += 1; }
        }
        let dt_z_before = t0.elapsed();
        let t1 = Instant::now();
        let mut z1 = 0usize;
        for _ in 0..z_iters {
            if is_all_zero(black_box(&zeros)) { z1 += 1; }
        }
        let dt_z_after = t1.elapsed();
        assert_eq!(z0, z1);

        // 2. 4 KiB bitmap (32,768 bits) popcount: byte loop vs u64 SWAR popcount
        let bm_pop: alloc::vec::Vec<u8> = (0..4096usize).map(|i| ((i * 53 + 17) & 0xFF) as u8).collect();
        let pop_iters = (50_000 / scale).max(100);
        let t2 = Instant::now();
        let mut p0 = 0u64;
        for _ in 0..pop_iters {
            let mut u = 0u64;
            for (k, &byte) in black_box(&bm_pop).iter().enumerate() {
                let valid = (32765u64 - (k as u64) * 8).min(8) as u32;
                u += (byte as u32 & ((1u32 << valid) - 1)).count_ones() as u64;
            }
            p0 += u;
        }
        let dt_pop_before = t2.elapsed();
        let t3 = Instant::now();
        let mut p1 = 0u64;
        for _ in 0..pop_iters {
            p1 += count_ones_bits(black_box(&bm_pop), 32765);
        }
        let dt_pop_after = t3.elapsed();
        assert_eq!(p0, p1);

        // 3. 4 KiB bitmap (32,768 bits, 98% full) first-zero search: bit-by-bit vs u64 SWAR trailing_zeros
        let mut bm_full = vec![0xFFu8; 4096];
        bm_full[4080] = 0x7F; // free bit at 32,647
        let f_iters = (50_000 / scale).max(100);
        let t4 = Instant::now();
        let mut f0 = 0usize;
        for _ in 0..f_iters {
            let b = black_box(&bm_full);
            f0 += (0..32768usize).find(|&i| b[i / 8] & (1 << (i % 8)) == 0).unwrap();
        }
        let dt_find_before = t4.elapsed();
        let t5 = Instant::now();
        let mut f1 = 0usize;
        for _ in 0..f_iters {
            f1 += find_first_zero_bit(black_box(&bm_full), 0, 32768).unwrap();
        }
        let dt_find_after = t5.elapsed();
        assert_eq!(f0, f1);

        // 4. 4 KiB bitmap (32,768 bits, 98% full) 16-bit free run scan: bit-by-bit vs SWAR scan_zero_run_in_slice
        let mut bm_run = vec![0xFFu8; 4096];
        bm_run[4080..4084].fill(0x00);
        let r_iters = (20_000 / scale).max(100);
        let t6 = Instant::now();
        let mut r0 = 0usize;
        for _ in 0..r_iters {
            let b = black_box(&bm_run);
            let mut run = 0u64;
            for bit in 0..32768usize {
                if b[bit / 8] & (1 << (bit % 8)) != 0 { run = 0; continue; }
                run += 1;
                if run == 16 { r0 += bit + 1; break; }
            }
        }
        let dt_run_before = t6.elapsed();
        let t7 = Instant::now();
        let mut r1 = 0usize;
        for _ in 0..r_iters {
            let mut run = 0u64;
            r1 += scan_zero_run_in_slice(black_box(&bm_run), 0, 32768, 16, &mut run).unwrap();
        }
        let dt_run_after = t7.elapsed();
        assert_eq!(r0, r1);

        std::println!(
            "\n=== fast SWAR primitives ({}) ===\n\
             is_all_zero 4KiB x{z_iters}: scalar={:.2}ms -> SWAR={:.2}ms ({:.2}x)\n\
             count_ones 32K-bit x{pop_iters}: byte-loop={:.2}ms -> SWAR={:.2}ms ({:.2}x)\n\
             find_first_zero 32K-bit x{f_iters}: bit-scan={:.2}ms -> SWAR={:.2}ms ({:.2}x)\n\
             scan_zero_run(16) 32K-bit x{r_iters}: bit-scan={:.2}ms -> SWAR={:.2}ms ({:.2}x)",
            if is_release { "RELEASE" } else { "DEBUG" },
            dt_z_before.as_secs_f64() * 1e3, dt_z_after.as_secs_f64() * 1e3,
            dt_z_before.as_secs_f64() / dt_z_after.as_secs_f64().max(1e-9),
            dt_pop_before.as_secs_f64() * 1e3, dt_pop_after.as_secs_f64() * 1e3,
            dt_pop_before.as_secs_f64() / dt_pop_after.as_secs_f64().max(1e-9),
            dt_find_before.as_secs_f64() * 1e3, dt_find_after.as_secs_f64() * 1e3,
            dt_find_before.as_secs_f64() / dt_find_after.as_secs_f64().max(1e-9),
            dt_run_before.as_secs_f64() * 1e3, dt_run_after.as_secs_f64() * 1e3,
            dt_run_before.as_secs_f64() / dt_run_after.as_secs_f64().max(1e-9),
        );
    }
}
