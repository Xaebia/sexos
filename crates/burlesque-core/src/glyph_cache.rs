// SPDX-License-Identifier: GPL-3.0-only
//! Bounded, `#![no_std]`, `#![forbid(unsafe_code)]` glyph rasterization cache,
//! kerning cache, and reusable scratch buffers for `burlesque-core`.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use sex_font::{Font, GlyphId};

const WRITING_BIT: u32 = 1 << 31;

// Tier 1: glyphs with tight ink bbox <= 2048 bytes (covers all 1080p glyphs & 4K body text).
const SMALL_WORDS: usize = 256; // 256 * 8 = 2048 bytes
const SMALL_SETS: usize = 128;
const SMALL_WAYS: usize = 2;
const SMALL_SLOTS: usize = SMALL_SETS * SMALL_WAYS;

// Tier 2: large glyphs with tight ink bbox 2049..=8192 bytes (covers 4K titles up to ~128px).
const LARGE_WORDS: usize = 1024; // 1024 * 8 = 8192 bytes
const LARGE_SETS: usize = 32;
const LARGE_WAYS: usize = 2;
const LARGE_SLOTS: usize = LARGE_SETS * LARGE_WAYS;

// Kerning lookup cache (avoids walking GPOS tables on every character pair).
const KERN_SLOTS: usize = 1024;

static STAMP: AtomicU32 = AtomicU32::new(1);

#[inline]
fn next_stamp() -> u32 {
    STAMP.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
}

struct CacheSlot<const WORDS: usize> {
    state: AtomicU32,
    use_stamp: AtomicU32,
    k0: AtomicU64,
    k1: AtomicU64,
    meta0: AtomicU64,
    meta1: AtomicU64,
    words: [AtomicU64; WORDS],
}

impl<const WORDS: usize> CacheSlot<WORDS> {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            use_stamp: AtomicU32::new(0),
            k0: AtomicU64::new(0),
            k1: AtomicU64::new(0),
            meta0: AtomicU64::new(0),
            meta1: AtomicU64::new(0),
            words: [const { AtomicU64::new(0) }; WORDS],
        }
    }
}

struct KernSlot {
    state: AtomicU32,
    k0: AtomicU64,
    k1: AtomicU64,
    kern: AtomicI32,
}

impl KernSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            k0: AtomicU64::new(0),
            k1: AtomicU64::new(0),
            kern: AtomicI32::new(0),
        }
    }
}

static SMALL_CACHE: [CacheSlot<SMALL_WORDS>; SMALL_SLOTS] =
    [const { CacheSlot::new() }; SMALL_SLOTS];
static LARGE_CACHE: [CacheSlot<LARGE_WORDS>; LARGE_SLOTS] =
    [const { CacheSlot::new() }; LARGE_SLOTS];
static KERN_CACHE: [KernSlot; KERN_SLOTS] = [const { KernSlot::new() }; KERN_SLOTS];

/// Reusable per-render scratch buffers. Allocated lazily only on cache misses / unpacks.
pub(crate) struct TextScratch {
    pub acc: Vec<i32>,
    pub out: Vec<u8>,
    pub glyph_buf: Vec<u8>,
}

impl TextScratch {
    #[inline]
    pub fn new() -> Self {
        Self {
            acc: Vec::new(),
            out: Vec::new(),
            glyph_buf: Vec::new(),
        }
    }

    #[inline]
    pub fn ensure_raster(&mut self, acc_len: usize, out_len: usize) {
        if self.acc.len() < acc_len {
            self.acc.resize(acc_len, 0);
        }
        if self.out.len() < out_len {
            self.out.resize(out_len, 0);
        }
    }

    #[inline]
    pub fn ensure_glyph_buf(&mut self, len: usize) {
        if self.glyph_buf.len() < len {
            self.glyph_buf.resize(len, 0);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CachedGlyphMeta {
    pub glyph: GlyphId,
    pub gn: u8,
    pub adv: i32,
    pub drawn: bool,
    pub min_x: usize,
    pub min_y: usize,
    pub bbox_w: usize,
    pub bbox_h: usize,
}

#[inline]
pub(crate) fn font_fingerprint(font: &Font<'_>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let (cap, desc) = font.ink_extent();
    mix(font.weight_number() as u64);
    mix(font.style().index() as u64);
    mix(font.ascender(4096) as i64 as u64);
    mix(font.descender(4096) as i64 as u64);
    mix(cap as i64 as u64);
    mix(desc as i64 as u64);
    for ch in ['M', 'i', 'g', '0', ' ', 'A', 'V'] {
        let gid = font.glyph(ch as u32).unwrap_or(GlyphId(0));
        mix(gid.0 as u64);
        mix(font.advance(gid, 4096) as i64 as u64);
    }
    let ga = font.glyph('A' as u32).unwrap_or(GlyphId(0));
    let gv = font.glyph('V' as u32).unwrap_or(GlyphId(0));
    mix(font.kerning(ga, gv, 4096) as i64 as u64);
    h
}

#[inline]
fn hash_keys(k0: u64, k1: u64) -> usize {
    let mut x = k0 ^ k1.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x as usize
}

#[inline]
pub(crate) fn pack_glyph_key(
    font_id: u64,
    gn: u8,
    id_or_scalar: u32,
    is_scalar_key: bool,
    size_arg: u32,
    glyph_box_w: usize,
) -> (u64, u64) {
    let k0 = font_id ^ (gn as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let k1 = ((is_scalar_key as u64) << 46)
        | ((id_or_scalar as u64 & 0x1F_FFFF) << 25)
        | ((size_arg as u64 & 0x7FFF) << 10)
        | (glyph_box_w as u64 & 0x3FF);
    (k0, k1)
}

#[inline]
fn unpack_meta(meta0: u64, meta1: u64) -> CachedGlyphMeta {
    let adv = (meta0 as u32) as i32;
    let glyph = GlyphId(((meta0 >> 32) & 0xFFFF) as u16);
    let drawn = ((meta0 >> 48) & 1) != 0;
    let gn = ((meta0 >> 49) & 0xFF) as u8;

    let min_x = (meta1 & 0x3FF) as usize;
    let min_y = ((meta1 >> 10) & 0x3FF) as usize;
    let bbox_w = ((meta1 >> 20) & 0x3FF) as usize;
    let bbox_h = ((meta1 >> 30) & 0x3FF) as usize;

    CachedGlyphMeta {
        glyph,
        gn,
        adv,
        drawn,
        min_x,
        min_y,
        bbox_w,
        bbox_h,
    }
}

#[inline]
fn pack_meta(m: CachedGlyphMeta) -> (u64, u64) {
    let meta0 = ((m.gn as u64) << 49)
        | ((m.drawn as u64) << 48)
        | ((m.glyph.0 as u64) << 32)
        | (m.adv as u32 as u64);
    let meta1 = ((m.bbox_h as u64 & 0x3FF) << 30)
        | ((m.bbox_w as u64 & 0x3FF) << 20)
        | ((m.min_y as u64 & 0x3FF) << 10)
        | (m.min_x as u64 & 0x3FF);
    (meta0, meta1)
}

fn lookup_in<const WORDS: usize>(
    table: &[CacheSlot<WORDS>],
    sets: usize,
    ways: usize,
    k0: u64,
    k1: u64,
    scratch: &mut TextScratch,
) -> Option<CachedGlyphMeta> {
    let set = hash_keys(k0, k1) & (sets - 1);
    let base = set * ways;
    for w in 0..ways {
        let slot = &table[base + w];
        let s = slot.state.load(Ordering::Acquire);
        if (s & WRITING_BIT) != 0 {
            continue;
        }
        if slot
            .state
            .compare_exchange(s, s + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            continue;
        }
        let hit = slot.k0.load(Ordering::Relaxed) == k0 && slot.k1.load(Ordering::Relaxed) == k1;
        let res = if hit {
            let meta0 = slot.meta0.load(Ordering::Relaxed);
            let meta1 = slot.meta1.load(Ordering::Relaxed);
            let meta = unpack_meta(meta0, meta1);
            let nbytes = meta.bbox_w * meta.bbox_h;
            if nbytes > 0 && nbytes <= WORDS * 8 {
                let nwords = nbytes.div_ceil(8);
                scratch.ensure_glyph_buf(nwords * 8);
                for i in 0..nwords {
                    let word = slot.words[i].load(Ordering::Relaxed).to_le_bytes();
                    let off = i * 8;
                    scratch.glyph_buf[off..off + 8].copy_from_slice(&word);
                }
            }
            slot.use_stamp.store(next_stamp(), Ordering::Relaxed);
            Some(meta)
        } else {
            None
        };
        slot.state.fetch_sub(1, Ordering::Release);
        if res.is_some() {
            return res;
        }
    }
    None
}

fn insert_in<const WORDS: usize>(
    table: &[CacheSlot<WORDS>],
    sets: usize,
    ways: usize,
    k0: u64,
    k1: u64,
    meta: CachedGlyphMeta,
    tight_bytes: &[u8],
) {
    debug_assert!(tight_bytes.len() <= WORDS * 8);
    let set = hash_keys(k0, k1) & (sets - 1);
    let base = set * ways;

    // Pick victim: prefer unused slot (k1 == 0) or lowest use_stamp.
    let mut order = [0usize; 2];
    if ways == 2 {
        let k1_0 = table[base].k1.load(Ordering::Relaxed);
        let k1_1 = table[base + 1].k1.load(Ordering::Relaxed);
        if k1_0 == 0 || (k1_0 == k1 && table[base].k0.load(Ordering::Relaxed) == k0) {
            order = [0, 1];
        } else if k1_1 == 0 || (k1_1 == k1 && table[base + 1].k0.load(Ordering::Relaxed) == k0) {
            order = [1, 0];
        } else {
            let st0 = table[base].use_stamp.load(Ordering::Relaxed);
            let st1 = table[base + 1].use_stamp.load(Ordering::Relaxed);
            if st0 <= st1 {
                order = [0, 1];
            } else {
                order = [1, 0];
            }
        }
    }

    let (meta0, meta1) = pack_meta(meta);
    let full_chunks = tight_bytes.len() / 8;
    let rem = tight_bytes.len() % 8;

    for &w in &order {
        let slot = &table[base + w];
        if slot
            .state
            .compare_exchange(0, WRITING_BIT, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            continue;
        }

        slot.k0.store(k0, Ordering::Relaxed);
        slot.k1.store(k1, Ordering::Relaxed);
        slot.meta0.store(meta0, Ordering::Relaxed);
        slot.meta1.store(meta1, Ordering::Relaxed);

        for i in 0..full_chunks {
            let o = i * 8;
            let word = u64::from_le_bytes([
                tight_bytes[o],
                tight_bytes[o + 1],
                tight_bytes[o + 2],
                tight_bytes[o + 3],
                tight_bytes[o + 4],
                tight_bytes[o + 5],
                tight_bytes[o + 6],
                tight_bytes[o + 7],
            ]);
            slot.words[i].store(word, Ordering::Relaxed);
        }
        if rem > 0 {
            let mut tail = [0u8; 8];
            tail[..rem].copy_from_slice(&tight_bytes[full_chunks * 8..]);
            slot.words[full_chunks].store(u64::from_le_bytes(tail), Ordering::Relaxed);
        }

        slot.use_stamp.store(next_stamp(), Ordering::Relaxed);
        slot.state.store(0, Ordering::Release);
        return;
    }
}

#[inline]
pub(crate) fn lookup_glyph(
    k0: u64,
    k1: u64,
    max_box_bytes: usize,
    scratch: &mut TextScratch,
) -> Option<CachedGlyphMeta> {
    if let Some(m) = lookup_in(&SMALL_CACHE, SMALL_SETS, SMALL_WAYS, k0, k1, scratch) {
        return Some(m);
    }
    if max_box_bytes > SMALL_WORDS * 8 {
        return lookup_in(&LARGE_CACHE, LARGE_SETS, LARGE_WAYS, k0, k1, scratch);
    }
    None
}

#[inline]
pub(crate) fn insert_glyph(k0: u64, k1: u64, meta: CachedGlyphMeta, tight_bytes: &[u8]) {
    let nbytes = tight_bytes.len();
    if nbytes <= SMALL_WORDS * 8 {
        insert_in(&SMALL_CACHE, SMALL_SETS, SMALL_WAYS, k0, k1, meta, tight_bytes);
    } else if nbytes <= LARGE_WORDS * 8 {
        insert_in(&LARGE_CACHE, LARGE_SETS, LARGE_WAYS, k0, k1, meta, tight_bytes);
    }
}

/// Cached `gf.kerning(prev, glyph, size_arg)` lookup.
#[inline]
pub(crate) fn cached_kerning(
    font_id: u64,
    gf: &Font<'_>,
    prev: GlyphId,
    glyph: GlyphId,
    size_arg: u32,
) -> i32 {
    let k0 = font_id;
    let k1 = ((prev.0 as u64) << 48)
        | ((glyph.0 as u64) << 32)
        | ((size_arg as u64) & 0x7FFF)
        | (1u64 << 31); // non-zero sentinel
    let idx = hash_keys(k0, k1) & (KERN_SLOTS - 1);
    let slot = &KERN_CACHE[idx];

    let s = slot.state.load(Ordering::Acquire);
    if (s & WRITING_BIT) == 0
        && slot
            .state
            .compare_exchange(s, s + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        let hit = slot.k0.load(Ordering::Relaxed) == k0 && slot.k1.load(Ordering::Relaxed) == k1;
        let val = if hit {
            Some(slot.kern.load(Ordering::Relaxed))
        } else {
            None
        };
        slot.state.fetch_sub(1, Ordering::Release);
        if let Some(k) = val {
            return k;
        }
    }

    let k = gf.kerning(prev, glyph, size_arg);
    if slot
        .state
        .compare_exchange(0, WRITING_BIT, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        slot.k0.store(k0, Ordering::Relaxed);
        slot.k1.store(k1, Ordering::Relaxed);
        slot.kern.store(k, Ordering::Relaxed);
        slot.state.store(0, Ordering::Release);
    }
    k
}
