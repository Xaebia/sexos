// SPDX-License-Identifier: GPL-3.0-only
//! FastCDC content-defined chunking (Xia et al., USENIX ATC 2016) with normalized chunking
//! (level 2). The gear table is derived from a per-repository random seed so chunk
//! boundaries do not reveal content to someone who sees only chunk sizes.

/// Chunk size bounds in bytes. `avg` is rounded down to a power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkerParams {
    pub min: u32,
    pub avg: u32,
    pub max: u32,
}

impl Default for ChunkerParams {
    /// min 256 KiB, average 1 MiB, max 4 MiB.
    fn default() -> Self {
        ChunkerParams { min: 256 * 1024, avg: 1024 * 1024, max: 4 * 1024 * 1024 }
    }
}

impl ChunkerParams {
    pub fn is_valid(&self) -> bool {
        self.min >= 64 && self.min < self.avg && self.avg < self.max && self.max <= 64 * 1024 * 1024
    }
}

pub struct Chunker {
    gear: [u64; 256],
    min: usize,
    avg: usize,
    max: usize,
    mask_s: u64,
    mask_l: u64,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The gear hash shifts left, so its high bits carry the most history: test those.
fn top_mask(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else {
        !0u64 << (64 - bits.min(63))
    }
}

impl Chunker {
    pub fn new(p: ChunkerParams, seed: u64) -> Self {
        let mut s = seed;
        let mut gear = [0u64; 256];
        for g in gear.iter_mut() {
            *g = splitmix64(&mut s);
        }
        let bits = 31 - p.avg.leading_zeros();
        Chunker {
            gear,
            min: p.min as usize,
            avg: 1usize << bits,
            max: p.max as usize,
            mask_s: top_mask(bits + 2),
            mask_l: top_mask(bits.saturating_sub(2)),
        }
    }

    pub fn max_size(&self) -> usize {
        self.max
    }

    /// Length of the next chunk at the start of `data`. `data` must hold at least `max`
    /// bytes unless it is the end of the stream (`eof`).
    pub fn cut(&self, data: &[u8], eof: bool) -> usize {
        debug_assert!(eof || data.len() >= self.max);
        let n = data.len().min(self.max);
        if n <= self.min {
            return n;
        }
        let normal = self.avg.min(n);
        let mut h: u64 = 0;
        if let Some(pos) = scan_phase(&self.gear, &data[self.min..normal], self.min, &mut h, self.mask_s) {
            return pos;
        }
        if let Some(pos) = scan_phase(&self.gear, &data[normal..n], normal, &mut h, self.mask_l) {
            return pos;
        }
        n
    }
}

/// Scans `slice` (starting at byte offset `start_idx` in the chunk buffer) with an 8-way
/// tree-reduced Gear recurrence in `Z / 2^64 Z`.
///
/// Because left-shift by `k` is multiplication by `2^k` and distributes over `wrapping_add`
/// modulo `2^64`, `h_{t+k}` is mathematically bit-identical to the byte-at-a-time loop
/// `h = (h << 1).wrapping_add(gear[b])` at every byte offset while shortening the loop-carried
/// dependency on `h` by 8x.
#[inline]
fn scan_phase(gear: &[u64; 256], slice: &[u8], start_idx: usize, h: &mut u64, mask: u64) -> Option<usize> {
    if slice.is_empty() {
        return None;
    }
    if mask == 0 {
        return Some(start_idx + 1);
    }
    debug_assert_eq!(mask.trailing_zeros() + mask.count_ones(), 64);
    let low_mask = !mask;
    let mut cur = *h;
    let mut idx = start_idx;
    let mut chunks = slice.chunks_exact(8);
    for c in &mut chunks {
        let g0 = gear[c[0] as usize];
        let g1 = gear[c[1] as usize];
        let g2 = gear[c[2] as usize];
        let g3 = gear[c[3] as usize];
        let g4 = gear[c[4] as usize];
        let g5 = gear[c[5] as usize];
        let g6 = gear[c[6] as usize];
        let g7 = gear[c[7] as usize];

        let p01 = (g0 << 1).wrapping_add(g1);
        let p23 = (g2 << 1).wrapping_add(g3);
        let p45 = (g4 << 1).wrapping_add(g5);
        let p67 = (g6 << 1).wrapping_add(g7);
        let p03 = (p01 << 2).wrapping_add(p23);
        let p47 = (p45 << 2).wrapping_add(p67);
        let p07 = (p03 << 4).wrapping_add(p47);

        let h0 = (cur << 1).wrapping_add(g0);
        let h1 = (cur << 2).wrapping_add(p01);
        let h2 = (h1 << 1).wrapping_add(g2);
        let h3 = (cur << 4).wrapping_add(p03);
        let h4 = (h3 << 1).wrapping_add(g4);
        let h5 = (h3 << 2).wrapping_add(p45);
        let h6 = (h5 << 1).wrapping_add(g6);
        let h7 = (cur << 8).wrapping_add(p07);

        if h0 <= low_mask {
            return Some(idx + 1);
        }
        if h1 <= low_mask {
            return Some(idx + 2);
        }
        if h2 <= low_mask {
            return Some(idx + 3);
        }
        if h3 <= low_mask {
            return Some(idx + 4);
        }
        if h4 <= low_mask {
            return Some(idx + 5);
        }
        if h5 <= low_mask {
            return Some(idx + 6);
        }
        if h6 <= low_mask {
            return Some(idx + 7);
        }
        if h7 <= low_mask {
            return Some(idx + 8);
        }
        cur = h7;
        idx += 8;
    }
    for &b in chunks.remainder() {
        cur = (cur << 1).wrapping_add(gear[b as usize]);
        if cur & mask == 0 {
            return Some(idx + 1);
        }
        idx += 1;
    }
    *h = cur;
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn noise(n: usize, mut s: u64) -> Vec<u8> {
        (0..n).map(|_| splitmix64(&mut s) as u8).collect()
    }

    fn chunks(c: &Chunker, d: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < d.len() {
            let n = c.cut(&d[pos..], true);
            out.push(n);
            pos += n;
        }
        out
    }

    #[test]
    fn sizes_bounded_and_average_near_target() {
        let p = ChunkerParams { min: 2048, avg: 8192, max: 32768 };
        let c = Chunker::new(p, 7);
        let d = noise(4 << 20, 1);
        let v = chunks(&c, &d);
        assert!(v[..v.len() - 1].iter().all(|&n| n >= 2048 && n <= 32768));
        let avg = d.len() / v.len();
        assert!((6000..14000).contains(&avg), "avg {avg}");
    }

    #[test]
    fn boundaries_resync_after_insert() {
        let p = ChunkerParams { min: 2048, avg: 8192, max: 32768 };
        let c = Chunker::new(p, 7);
        let a = noise(1 << 20, 2);
        let mut b = a[..300_000].to_vec();
        b.extend_from_slice(b"inserted bytes");
        b.extend_from_slice(&a[300_000..]);
        let ca = chunks(&c, &a);
        let cb = chunks(&c, &b);
        // Same chunk sequence at the end: suffix boundaries survive.
        let tail = ca.iter().rev().zip(cb.iter().rev()).take_while(|(x, y)| x == y).count();
        assert!(tail * 10 > ca.len() * 6, "{tail} of {}", ca.len());
    }
}
