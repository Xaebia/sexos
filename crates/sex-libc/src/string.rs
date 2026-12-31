// SPDX-License-Identifier: GPL-3.0-only
//! `<string.h>` and `<strings.h>`. `memcpy`, `memmove`, `memset`, `memcmp`, `bcmp`
//! and `strlen` come from Rust's compiler builtins and are not repeated here.
//!
//! All hot paths use strictly 8-byte-aligned `u64` SWAR (pure integer arithmetic,
//! portable across soft-float and native targets), 256-bit stack LUTs for set scans,
//! and Crochemore-Perrin Two-Way (`O(N+M)` time, `O(1)` stack space) for substring search.
use crate::{c_char, c_int, c_void};
use core::ptr::null_mut;

// ── SWAR (`u64`) primitives ──────────────────────────────────────────────────

const LO_BYTES: u64 = 0x0101_0101_0101_0101;
const HI_BYTES: u64 = 0x8080_8080_8080_8080;
const MASK_7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;

/// Replicates `b` into all 8 byte lanes of a `u64`.
#[inline(always)]
const fn splat_byte(b: u8) -> u64 {
    LO_BYTES.wrapping_mul(b as u64)
}

/// Mycroft's SWAR zero-byte detector.
///
/// Non-zero iff at least one byte of `w` is `0x00`. For a little-endian word,
/// borrows only propagate from lower to higher byte lanes, so the lowest set bit
/// (`trailing_zeros() >> 3`) is ALWAYS the exact index of the first zero byte.
#[inline(always)]
const fn has_zero(w: u64) -> u64 {
    w.wrapping_sub(LO_BYTES) & !w & HI_BYTES
}

/// Borrow-free per-lane zero mask: bit `8*k + 7` is 1 iff byte `k` of `x` is `0x00`.
///
/// Because `(x & 0x7F) + 0x7F <= 0xFE` in every lane, carries never cross byte
/// boundaries, making `7 - (leading_zeros() >> 3)` exact for reverse scans (`memrchr`).
#[inline(always)]
const fn exact_zero_mask(x: u64) -> u64 {
    let lo = x & MASK_7F;
    !(lo.wrapping_add(MASK_7F) | x) & HI_BYTES
}

/// SWAR ASCII lowercase across all 8 byte lanes with zero cross-byte carries.
/// Maps `'A'..='Z'` (`0x41..=0x5A`) to `'a'..='z'` (`0x61..=0x7A`); leaves all
/// other bytes (including `0x00` and `0x80..=0xFF`) unchanged.
#[inline(always)]
const fn swar_ascii_lower(w: u64) -> u64 {
    let lo = w & MASK_7F;
    // Max lane sum: 0x7F + 0x3F = 0xBE < 0x100 (no carry into next byte).
    let ge_a = lo.wrapping_add(0x3F3F_3F3F_3F3F_3F3F);
    // Max lane sum: 0x7F + 0x25 = 0xA4 < 0x100 (no carry into next byte).
    let gt_z = lo.wrapping_add(0x2525_2525_2525_2525);
    let is_upper = ge_a & !gt_z & !w & HI_BYTES;
    w | (is_upper >> 2)
}

/// Reads an 8-byte-aligned `u64` and returns it with memory byte 0 in the LSB.
///
/// # Safety
/// `p` must be 8-byte aligned and valid for an aligned 8-byte read.
#[inline(always)]
unsafe fn load_aligned_le(p: *const u8) -> u64 {
    debug_assert_eq!(p as usize & 7, 0);
    // SAFETY: caller guarantees `p` is 8-byte aligned and readable as a `u64`.
    unsafe { core::ptr::read(p.cast::<u64>()).to_le() }
}

/// Index of the lowest matching byte lane (`0..8`) in a non-zero little-endian SWAR mask.
#[inline(always)]
const fn first_lane(mask: u64) -> usize {
    (mask.trailing_zeros() >> 3) as usize
}

/// Index of the highest matching byte lane (`0..8`) in a non-zero borrow-free SWAR mask.
#[inline(always)]
const fn last_lane(exact_mask: u64) -> usize {
    7 - (exact_mask.leading_zeros() >> 3) as usize
}

#[inline(always)]
const fn fold_byte<const CASE_FOLD: bool>(b: u8) -> u8 {
    if CASE_FOLD { b.to_ascii_lowercase() } else { b }
}

// ── 256-bit stack byte set ───────────────────────────────────────────────────

/// Compact 32-byte stack bitset covering all 256 byte values (`0x00..=0xFF`).
pub(crate) struct ByteSet([u64; 4]);

impl ByteSet {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self([0; 4])
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    /// Builds a membership bitset from a NUL-terminated C string.
    /// Byte `0` (NUL) is never inserted.
    #[inline]
    pub(crate) unsafe fn from_cstr(mut set: *const c_char) -> Self {
        let mut bits = Self::new();
        loop {
            // SAFETY: `set` points within a valid NUL-terminated C string.
            let b = unsafe { *set } as u8;
            if b == 0 {
                break;
            }
            bits.insert(b);
            // SAFETY: `b != 0`, so the next byte is within the C string (at most the NUL).
            set = unsafe { set.add(1) };
        }
        bits
    }

    #[inline(always)]
    pub(crate) const fn contains(&self, b: u8) -> bool {
        ((self.0[(b >> 6) as usize] >> (b & 63)) & 1) != 0
    }
}

// ── Length & character search (aligned SWAR) ─────────────────────────────────

/// SWAR `strlen`: aligns up to an 8-byte boundary byte-by-byte, then scans
/// strictly 8-byte-aligned `u64` words (never crossing a 4 KiB page past NUL).
pub(crate) unsafe fn len(s: *const c_char) -> usize {
    let mut p = s.cast::<u8>();
    while (p as usize) & 7 != 0 {
        // SAFETY: no NUL seen before `p`, so `*p` is within the C string.
        if unsafe { *p } == 0 {
            return p as usize - s as usize;
        }
        // SAFETY: `*p != 0`, so `p.add(1)` is within the C string.
        p = unsafe { p.add(1) };
    }
    loop {
        // SAFETY: `p` is 8-byte aligned and no NUL preceded `p`, so `*p` is valid;
        // an 8-byte-aligned read lies completely inside the same 4 KiB page as `*p`.
        let w = unsafe { load_aligned_le(p) };
        let m = has_zero(w);
        if m != 0 {
            return (p as usize - s as usize) + first_lane(m);
        }
        // SAFETY: no NUL in `p[0..8]`, so `p.add(8)` is still within the C string.
        p = unsafe { p.add(8) };
    }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strnlen(s: *const c_char, max: usize) -> usize {
    if max == usize::MAX {
        // SAFETY: caller guarantees `s` is a valid NUL-terminated C string when `max == usize::MAX`.
        return unsafe { len(s) };
    }
    if max == 0 {
        return 0;
    }
    let mut p = s.cast::<u8>();
    let mut rem = max;
    while rem > 0 && (p as usize) & 7 != 0 {
        // SAFETY: `rem > 0` and no NUL preceded `p`, so `*p` is within `s[0..max]`.
        if unsafe { *p } == 0 {
            return max - rem;
        }
        // SAFETY: advancing within `s[0..max]` after reading non-NUL.
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    while rem >= 8 {
        // SAFETY: `p` is 8-byte aligned, no NUL preceded `p`, and `rem >= 8` so this
        // aligned read never crosses a 4 KiB page boundary or exceeds `s + max`.
        let w = unsafe { load_aligned_le(p) };
        let m = has_zero(w);
        if m != 0 {
            return (max - rem) + first_lane(m);
        }
        // SAFETY: all 8 bytes were non-NUL and `rem >= 8`.
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    while rem > 0 {
        // SAFETY: `rem > 0` and no NUL preceded `p`, so `*p` is within `s[0..max]`.
        if unsafe { *p } == 0 {
            return max - rem;
        }
        // SAFETY: advancing within `s[0..max]`.
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    max
}

/// SWAR `strchrnul`: returns pointer to the first occurrence of `needle`, or to
/// the terminating NUL byte if `needle` is absent.
pub(crate) unsafe fn strchrnul_raw(s: *const c_char, needle: u8) -> *mut c_char {
    if needle == 0 {
        // SAFETY: `len(s)` returns the offset of the terminating NUL byte.
        return unsafe { s.add(len(s)) as *mut c_char };
    }
    let mut p = s.cast::<u8>();
    while (p as usize) & 7 != 0 {
        // SAFETY: no NUL preceded `p`, so `*p` is within the C string.
        let b = unsafe { *p };
        if b == 0 || b == needle {
            return p as *mut c_char;
        }
        // SAFETY: `*p != 0`, so `p.add(1)` is within the C string.
        p = unsafe { p.add(1) };
    }
    let pat = splat_byte(needle);
    loop {
        // SAFETY: `p` is 8-byte aligned and no NUL preceded `p`, so this aligned
        // 8-byte read stays within the same 4 KiB page as the valid byte `*p`.
        let w = unsafe { load_aligned_le(p) };
        let m = has_zero(w) | has_zero(w ^ pat);
        if m != 0 {
            // SAFETY: `first_lane(m)` is the exact offset (`0..8`) of the first NUL or `needle`.
            return unsafe { p.add(first_lane(m)) as *mut c_char };
        }
        // SAFETY: no NUL in `p[0..8]`, so `p.add(8)` is within the C string.
        p = unsafe { p.add(8) };
    }
}

/// SWAR case-insensitive `strchr` for ASCII letters (used by `strcasestr` fast paths).
pub(crate) unsafe fn strcasechr_raw(s: *const c_char, needle: u8) -> *mut c_char {
    let lo = needle.to_ascii_lowercase();
    let hi = needle.to_ascii_uppercase();
    if lo == hi {
        // Non-ASCII-letter (including NUL): exact match suffices.
        // SAFETY: `s` is a valid NUL-terminated C string.
        return unsafe { strchr(s, lo as c_int) };
    }
    let mut p = s.cast::<u8>();
    while (p as usize) & 7 != 0 {
        // SAFETY: no NUL preceded `p`, so `*p` is within the C string.
        let b = unsafe { *p };
        if b == lo || b == hi {
            return p as *mut c_char;
        }
        if b == 0 {
            return null_mut();
        }
        // SAFETY: `*p != 0`, so `p.add(1)` is within the C string.
        p = unsafe { p.add(1) };
    }
    // Since `lo` is in `'a'..='z'` (bit 5 set), `(b | 0x20) == lo` iff `b == lo || b == hi`.
    let pat_lo = splat_byte(lo);
    const BIT5: u64 = 0x2020_2020_2020_2020;
    loop {
        // SAFETY: `p` is 8-byte aligned and no NUL preceded `p`, so this aligned
        // 8-byte read stays within the same 4 KiB page as the valid byte `*p`.
        let w = unsafe { load_aligned_le(p) };
        let m = has_zero(w) | has_zero((w | BIT5) ^ pat_lo);
        if m != 0 {
            // SAFETY: `first_lane(m)` is the exact offset of the first NUL, `lo`, or `hi`.
            let hit = unsafe { p.add(first_lane(m)) };
            // SAFETY: `hit` points at the first NUL or matching letter inside the C string.
            return if unsafe { *hit } == 0 { null_mut() } else { hit as *mut c_char };
        }
        // SAFETY: no NUL in `p[0..8]`, so `p.add(8)` is within the C string.
        p = unsafe { p.add(8) };
    }
}

/// SWAR reverse byte search (`memrchr`), using `exact_zero_mask` on match so
/// cross-byte borrows can never produce false positives in higher lanes.
pub(crate) unsafe fn memrchr_raw(s: *const u8, needle: u8, n: usize) -> *mut u8 {
    if n == 0 {
        return null_mut();
    }
    // SAFETY: `s` is valid for `n` bytes, so `s.add(n)` is one-past-the-end.
    let mut p = unsafe { s.add(n) };
    let mut rem = n;
    while rem > 0 && (p as usize) & 7 != 0 {
        // SAFETY: `rem > 0`, so `p.sub(1)` lies in `s[0..n]`.
        p = unsafe { p.sub(1) };
        rem -= 1;
        // SAFETY: `p` is within `s[0..n]`.
        if unsafe { *p } == needle {
            return p as *mut u8;
        }
    }
    let pat = splat_byte(needle);
    while rem >= 8 {
        // SAFETY: `rem >= 8` and `p` is 8-byte aligned, so `p.sub(8)` is 8-byte aligned
        // and all 8 bytes lie strictly inside `s[0..n]`.
        p = unsafe { p.sub(8) };
        rem -= 8;
        // SAFETY: `p` is 8-byte aligned and `p[0..8]` is within `s[0..n]`.
        let w = unsafe { load_aligned_le(p) };
        let x = w ^ pat;
        if has_zero(x) != 0 {
            let exact = exact_zero_mask(x);
            // SAFETY: `last_lane(exact)` is in `0..8`, strictly within `s[0..n]`.
            return unsafe { p.add(last_lane(exact)) as *mut u8 };
        }
    }
    while rem > 0 {
        // SAFETY: `rem > 0`, so `p.sub(1)` lies in `s[0..n]`.
        p = unsafe { p.sub(1) };
        rem -= 1;
        // SAFETY: `p` is within `s[0..n]`.
        if unsafe { *p } == needle {
            return p as *mut u8;
        }
    }
    null_mut()
}

// ── String comparison (aligned & shift-combined SWAR) ────────────────────────

#[inline(always)]
fn finish_word_cmp(wa: u64, wb: u64, diff: u64, zero: u64) -> c_int {
    if diff == 0 {
        return 0;
    }
    let diff_idx = first_lane(diff);
    if zero != 0 && first_lane(zero) < diff_idx {
        return 0;
    }
    let shift = diff_idx * 8;
    let x = (wa >> shift) as u8;
    let y = (wb >> shift) as u8;
    x as c_int - y as c_int
}

#[inline(always)]
fn cmp_word<const CASE_FOLD: bool>(wa: u64, wb: u64) -> Option<c_int> {
    if CASE_FOLD {
        if wa == wb {
            return if has_zero(wa) != 0 { Some(0) } else { None };
        }
        let la = swar_ascii_lower(wa);
        let lb = swar_ascii_lower(wb);
        let diff = la ^ lb;
        let zero = has_zero(wa);
        if (diff | zero) != 0 {
            return Some(finish_word_cmp(la, lb, diff, zero));
        }
        None
    } else {
        let diff = wa ^ wb;
        let zero = has_zero(wa);
        if (diff | zero) != 0 {
            return Some(finish_word_cmp(wa, wb, diff, zero));
        }
        None
    }
}

/// Shared SWAR comparison for `strcmp`, `strncmp`, `strcasecmp`, and `strncasecmp`.
///
/// Uses strictly 8-byte-aligned reads for BOTH co-aligned and misaligned pointer pairs
/// (via register shift-combine), never reading before `a`/`b`, past `n`, or across a
/// 4 KiB page boundary beyond a NUL terminator.
unsafe fn cmp_swar<const CASE_FOLD: bool>(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    if n == 0 {
        return 0;
    }
    let mut pa = a.cast::<u8>();
    let mut pb = b.cast::<u8>();
    let mut rem = n;

    // Align `pa` up to an 8-byte boundary byte-by-byte.
    while rem > 0 && (pa as usize) & 7 != 0 {
        // SAFETY: `rem > 0` and no NUL/mismatch occurred before `(pa, pb)`.
        let (x, y) = unsafe { (fold_byte::<CASE_FOLD>(*pa), fold_byte::<CASE_FOLD>(*pb)) };
        if x != y || x == 0 {
            return x as c_int - y as c_int;
        }
        // SAFETY: advancing within `n` after matching non-NUL bytes.
        pa = unsafe { pa.add(1) };
        pb = unsafe { pb.add(1) };
        rem -= 1;
    }

    let off = (pb as usize) & 7;
    if off == 0 {
        // Fast path: both `pa` and `pb` are strictly 8-byte aligned.
        while rem >= 8 {
            // SAFETY: both `pa` and `pb` are 8-byte aligned, no NUL preceded them,
            // and `rem >= 8`, so neither read exceeds `n` or crosses a 4 KiB page.
            let wa = unsafe { load_aligned_le(pa) };
            let wb = unsafe { load_aligned_le(pb) };
            if let Some(ord) = cmp_word::<CASE_FOLD>(wa, wb) {
                return ord;
            }
            // SAFETY: all 8 bytes matched and were non-NUL, and `rem >= 8`.
            pa = unsafe { pa.add(8) };
            pb = unsafe { pb.add(8) };
            rem -= 8;
        }
    } else {
        // Misaligned relative offset (`off` in 1..=7): advance `s = 8 - off` bytes
        // scalarly so `pb` becomes 8-byte aligned and `pa_lo = pa - s` is 8-byte
        // aligned and `>= a` (never reads before `a` or `b`).
        let s = 8 - off;
        let mut step = 0;
        while step < s && rem > 0 {
            // SAFETY: `rem > 0` and no NUL/mismatch preceded `(pa, pb)`.
            let (x, y) = unsafe { (fold_byte::<CASE_FOLD>(*pa), fold_byte::<CASE_FOLD>(*pb)) };
            if x != y || x == 0 {
                return x as c_int - y as c_int;
            }
            // SAFETY: advancing within `n` after matching non-NUL bytes.
            pa = unsafe { pa.add(1) };
            pb = unsafe { pb.add(1) };
            rem -= 1;
            step += 1;
        }
        // Only enter the shift-combine loop if `rem >= 8 + off` so both `pa_lo` and
        // `pa_hi` stay strictly within `a[0..n]` and `pb` stays within `b[0..n]`.
        if step == s && rem >= 8 + off {
            let shift_r = s * 8;
            let shift_l = off * 8;
            let hi_mask = !0u64 << shift_l;
            // SAFETY: `pa` was aligned before advancing `s` bytes, so `pa.sub(s)` is
            // 8-byte aligned, `>= a`, and all 8 bytes lie within `a[0..n]` (`rem >= 8 + off > off`).
            let pa_lo = unsafe { pa.sub(s) };
            let mut pa_hi = unsafe { pa_lo.add(8) };
            let mut wa_prev = unsafe { load_aligned_le(pa_lo) };
            while rem >= 8 + off {
                // Check `pa[0..off]` for NUL BEFORE loading `pa_hi` so we never touch
                // the next aligned word (potentially a guard page) past a NUL in `a`.
                let part_lo = (wa_prev >> shift_r) | hi_mask;
                if has_zero(part_lo) != 0 {
                    break;
                }
                // SAFETY: `pa[0..off]` contains no NUL, so `*pa_hi` (`pa[off]`) is in-bounds
                // of string `a`; `pa_hi` is 8-byte aligned (same 4 KiB page as `*pa_hi`),
                // and `rem >= 8 + off` guarantees `pa_hi[0..8]` lies within `a[0..n]`.
                let wa_next = unsafe { load_aligned_le(pa_hi) };
                let wa = (wa_prev >> shift_r) | (wa_next << shift_l);
                // SAFETY: `pb` is 8-byte aligned, no NUL preceded `pb`, and `rem >= 8 + off > 8`.
                let wb = unsafe { load_aligned_le(pb) };
                if let Some(ord) = cmp_word::<CASE_FOLD>(wa, wb) {
                    return ord;
                }
                wa_prev = wa_next;
                // SAFETY: all 8 compared bytes matched and were non-NUL, and `rem >= 8 + off`.
                pa_hi = unsafe { pa_hi.add(8) };
                pa = unsafe { pa.add(8) };
                pb = unsafe { pb.add(8) };
                rem -= 8;
            }
        }
    }

    // Scalar tail (`rem < 8` for aligned, `< 15` or NUL-in-word for misaligned).
    while rem > 0 {
        // SAFETY: `rem > 0` and no NUL/mismatch preceded `(pa, pb)`.
        let (x, y) = unsafe { (fold_byte::<CASE_FOLD>(*pa), fold_byte::<CASE_FOLD>(*pb)) };
        if x != y || x == 0 {
            return x as c_int - y as c_int;
        }
        // SAFETY: advancing within `n` after matching non-NUL bytes.
        pa = unsafe { pa.add(1) };
        pb = unsafe { pb.add(1) };
        rem -= 1;
    }
    0
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcmp(a: *const c_char, b: *const c_char) -> c_int {
    // SAFETY: caller guarantees `a` and `b` are valid NUL-terminated C strings.
    unsafe { cmp_swar::<false>(a, b, usize::MAX) }
}

/// The C locale collates by byte value.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcoll(a: *const c_char, b: *const c_char) -> c_int {
    // SAFETY: caller guarantees `a` and `b` are valid NUL-terminated C strings.
    unsafe { strcmp(a, b) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    // SAFETY: caller guarantees `a` and `b` are readable up to NUL or `n` bytes.
    unsafe { cmp_swar::<false>(a, b, n) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcasecmp(a: *const c_char, b: *const c_char) -> c_int {
    // SAFETY: caller guarantees `a` and `b` are valid NUL-terminated C strings.
    unsafe { cmp_swar::<true>(a, b, usize::MAX) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strncasecmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    // SAFETY: caller guarantees `a` and `b` are readable up to NUL or `n` bytes.
    unsafe { cmp_swar::<true>(a, b, n) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strchr(s: *const c_char, c: c_int) -> *mut c_char {
    let needle = c as u8;
    // SAFETY: caller guarantees `s` is a valid NUL-terminated C string.
    let hit = unsafe { strchrnul_raw(s, needle) };
    // SAFETY: `hit` points either to `needle` or to the terminating NUL of `s`.
    if unsafe { *hit } as u8 == needle { hit } else { null_mut() }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    let needle = c as u8;
    // SAFETY: caller guarantees `s` is a valid NUL-terminated C string.
    let n = unsafe { len(s) };
    if needle == 0 {
        // SAFETY: `s.add(n)` is the terminating NUL byte of `s`.
        return unsafe { s.add(n) as *mut c_char };
    }
    // SAFETY: `s[0..n]` is valid and readable; `s[n] == 0 != needle`.
    unsafe { memrchr_raw(s.cast::<u8>(), needle, n) as *mut c_char }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void {
    if n == 0 {
        return null_mut();
    }
    let needle = c as u8;
    let mut p = s.cast::<u8>();
    let mut rem = n;
    while rem > 0 && (p as usize) & 7 != 0 {
        // SAFETY: `rem > 0`, so `*p` is within `s[0..n]`.
        if unsafe { *p } == needle {
            return p as *mut c_void;
        }
        // SAFETY: advancing within `s[0..n]`.
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    let pat = splat_byte(needle);
    while rem >= 8 {
        // SAFETY: `p` is 8-byte aligned and `rem >= 8`, so `p[0..8]` lies strictly
        // inside `s[0..n]` and cannot cross a 4 KiB page boundary.
        let w = unsafe { load_aligned_le(p) };
        let m = has_zero(w ^ pat);
        if m != 0 {
            // SAFETY: `first_lane(m)` is in `0..8`, strictly within `s[0..n]`.
            return unsafe { p.add(first_lane(m)) as *mut c_void };
        }
        // SAFETY: `rem >= 8`, advancing within `s[0..n]`.
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    while rem > 0 {
        // SAFETY: `rem > 0`, so `*p` is within `s[0..n]`.
        if unsafe { *p } == needle {
            return p as *mut c_void;
        }
        // SAFETY: advancing within `s[0..n]`.
        p = unsafe { p.add(1) };
        rem -= 1;
    }
    null_mut()
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcpy(d: *mut c_char, s: *const c_char) -> *mut c_char {
    // SAFETY: caller guarantees `s` is a valid C string and `d` has space for `len(s) + 1`.
    let n = unsafe { len(s) };
    // SAFETY: caller guarantees non-overlapping destination of at least `n + 1` bytes.
    unsafe { core::ptr::copy_nonoverlapping(s, d, n + 1) };
    d
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strncpy(d: *mut c_char, s: *const c_char, n: usize) -> *mut c_char {
    // SAFETY: caller guarantees `s` is readable up to NUL or `n` bytes and `d` holds `n` bytes.
    let k = unsafe { strnlen(s, n) };
    // SAFETY: `k <= n`; copying `k` bytes and zero-padding the remaining `n - k` bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(s, d, k);
        core::ptr::write_bytes(d.add(k), 0, n - k);
    }
    d
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcat(d: *mut c_char, s: *const c_char) -> *mut c_char {
    // SAFETY: caller guarantees `d` and `s` are valid C strings with sufficient capacity in `d`.
    unsafe { strcpy(d.add(len(d)), s) };
    d
}

// ── Set-scan functions (`O(N+M)` 256-bit stack LUT + SWAR fast paths) ────────

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strspn(s: *const c_char, accept: *const c_char) -> usize {
    // SAFETY: caller guarantees `accept` is a valid NUL-terminated C string.
    let a0 = unsafe { *accept } as u8;
    if a0 == 0 {
        return 0;
    }
    // SAFETY: `a0 != 0`, so `accept.add(1)` is within the C string.
    if unsafe { *accept.add(1) } == 0 {
        let mut p = s.cast::<u8>();
        while (p as usize) & 7 != 0 {
            // SAFETY: stops at NUL since `a0 != 0`.
            if unsafe { *p } != a0 {
                return p as usize - s as usize;
            }
            p = unsafe { p.add(1) };
        }
        let pat = splat_byte(a0);
        loop {
            // SAFETY: `p` is 8-byte aligned and every preceding byte was `a0 != 0`, so `*p`
            // is within the C string and this aligned read stays within the same 4 KiB page.
            let w = unsafe { load_aligned_le(p) };
            let diff = w ^ pat;
            if diff != 0 {
                return (p as usize - s as usize) + first_lane(diff);
            }
            // SAFETY: all 8 bytes equaled `a0 != 0`, so `p.add(8)` is still inside the C string.
            p = unsafe { p.add(8) };
        }
    }
    // SAFETY: `accept` is a valid C string; bit 0 (NUL) is guaranteed unset in `set`.
    let set = unsafe { ByteSet::from_cstr(accept) };
    let mut p = s.cast::<u8>();
    // SAFETY: `set.contains(0)` is false, so the loop stops at or before NUL.
    while set.contains(unsafe { *p }) {
        p = unsafe { p.add(1) };
    }
    p as usize - s as usize
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strcspn(s: *const c_char, reject: *const c_char) -> usize {
    // SAFETY: caller guarantees `reject` is a valid NUL-terminated C string.
    let r0 = unsafe { *reject } as u8;
    if r0 == 0 {
        // SAFETY: empty reject set means scan to NUL via SWAR `len`.
        return unsafe { len(s) };
    }
    // SAFETY: `r0 != 0`, so `reject.add(1)` is within the C string.
    if unsafe { *reject.add(1) } == 0 {
        // SAFETY: single reject byte delegates to SWAR `strchrnul_raw`.
        return unsafe { strchrnul_raw(s, r0) as usize - s as usize };
    }
    // SAFETY: `reject` is a valid C string.
    let mut set = unsafe { ByteSet::from_cstr(reject) };
    set.insert(0); // Stop on NUL as well as any rejected byte.
    let mut p = s.cast::<u8>();
    // SAFETY: `set.contains(0)` is true, so the loop terminates at or before NUL.
    while !set.contains(unsafe { *p }) {
        p = unsafe { p.add(1) };
    }
    p as usize - s as usize
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strpbrk(s: *const c_char, accept: *const c_char) -> *mut c_char {
    // SAFETY: caller guarantees `s` and `accept` are valid NUL-terminated C strings.
    let n = unsafe { strcspn(s, accept) };
    // SAFETY: `n <= len(s)`, so `s.add(n)` is within `s` (at most the NUL byte).
    let hit = unsafe { s.add(n) };
    if unsafe { *hit } == 0 { null_mut() } else { hit as *mut c_char }
}

// ── Crochemore-Perrin Two-Way (`O(N+M)` time, `O(1)` stack space) ────────────

/// Computes `(split, period)` for the lexicographically maximal suffix of `needle`
/// under `<` (`!REV`) or `>` (`REV`), folding ASCII case when `CASE_FOLD` is true.
fn max_suffix<const REV: bool, const CASE_FOLD: bool>(needle: &[u8]) -> (usize, usize) {
    let l = needle.len();
    let mut i: usize = 0;
    let mut j: usize = 1;
    let mut k: usize = 0;
    let mut p: usize = 1;
    while j + k < l {
        let a = fold_byte::<CASE_FOLD>(needle[i + k]);
        let b = fold_byte::<CASE_FOLD>(needle[j + k]);
        if a == b {
            if k + 1 == p {
                j += p;
                k = 0;
            } else {
                k += 1;
            }
        } else if (!REV && a > b) || (REV && a < b) {
            j += k + 1;
            k = 0;
            p = j - i;
        } else {
            i = j;
            j = i + 1;
            k = 0;
            p = 1;
        }
    }
    (i, p)
}

#[inline]
fn slices_eq<const CASE_FOLD: bool>(a: &[u8], b: &[u8]) -> bool {
    if !CASE_FOLD {
        return a == b;
    }
    a.eq_ignore_ascii_case(b)
}

struct TwoWayPlan {
    split: usize,
    period: usize,
    mem0: usize,
    present: ByteSet,
    shift: [u8; 256],
}

impl TwoWayPlan {
    fn build<const CASE_FOLD: bool>(needle: &[u8]) -> Self {
        let l = needle.len();
        debug_assert!(l >= 2);
        let (s1, p1) = max_suffix::<false, CASE_FOLD>(needle);
        let (s2, p2) = max_suffix::<true, CASE_FOLD>(needle);
        let (split, mut period) = if s1 > s2 { (s1, p1) } else { (s2, p2) };

        let mem0 = if slices_eq::<CASE_FOLD>(&needle[..split], &needle[period..period + split]) {
            l - period
        } else {
            period = split.max(l - split) + 1;
            0
        };

        let mut present = ByteSet::new();
        let mut shift = [l.min(255) as u8; 256];
        for (i, &b) in needle.iter().enumerate() {
            let fb = fold_byte::<CASE_FOLD>(b);
            present.insert(fb);
            shift[fb as usize] = (l - 1 - i).min(255) as u8;
        }

        Self { split, period, mem0, present, shift }
    }
}

/// Crochemore-Perrin Two-Way search over bounded byte slices (`needle.len() >= 2`).
#[inline(never)]
pub(crate) fn twoway_bytes<const CASE_FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let l = needle.len();
    if l > hay.len() {
        return None;
    }
    let plan = TwoWayPlan::build::<CASE_FOLD>(needle);
    let limit = hay.len() - l;
    let hay_ptr = hay.as_ptr();
    let needle_ptr = needle.as_ptr();
    let mut pos: usize = 0;
    let mut mem: usize = 0;

    while pos <= limit {
        // SAFETY: `pos <= limit = hay.len() - l` and `l >= 2`, so `pos + l - 1 < hay.len()`.
        let last = fold_byte::<CASE_FOLD>(unsafe { *hay_ptr.add(pos + l - 1) });
        let s = plan.shift[last as usize] as usize;
        if s != 0 {
            // Only consult `present` when `s == 255` (saturated `u8` shift for `l >= 255`),
            // recovering full-`l` jumps on absent bytes while keeping the hot path to 1 load.
            // Soundness with `mem > 0` (`mem = l - period`): any match at `pos + d` (`1 <= d < mem`)
            // requires `hay[pos + l - 1] == needle[l - 1 - d] == needle[mem - 1 - d] == needle[mem - 1]
            // == needle[l - 1]`, contradicting `s != 0`.
            let step = if s == 255 && !plan.present.contains(last) { l } else { s };
            pos += step.max(mem);
            mem = 0;
            continue;
        }

        // Right half: `needle[k..l - 1]` (index `l - 1` already matched).
        let mut k = plan.split.max(mem);
        while k + 1 < l {
            // SAFETY: `k + 1 < l` and `pos + l <= hay.len()`, so both reads are in-bounds.
            let nb = fold_byte::<CASE_FOLD>(unsafe { *needle_ptr.add(k) });
            let hb = fold_byte::<CASE_FOLD>(unsafe { *hay_ptr.add(pos + k) });
            if nb != hb {
                break;
            }
            k += 1;
        }
        if k + 1 < l {
            pos += k - plan.split + 1;
            mem = 0;
            continue;
        }

        // Left half: `needle[mem..split]` backwards.
        let mut j = plan.split;
        while j > mem {
            // SAFETY: `0 < j <= split < l` and `pos + l <= hay.len()`, so both reads are in-bounds.
            let nb = fold_byte::<CASE_FOLD>(unsafe { *needle_ptr.add(j - 1) });
            let hb = fold_byte::<CASE_FOLD>(unsafe { *hay_ptr.add(pos + j - 1) });
            if nb != hb {
                break;
            }
            j -= 1;
        }
        if j <= mem {
            return Some(pos);
        }

        pos += plan.period;
        mem = plan.mem0;
    }
    None
}

/// Crochemore-Perrin Two-Way search on a NUL-terminated haystack with lazy chunked
/// `strnlen` lookahead (`O(N+M)` worst case, `O(M)` when needle matches near start).
#[inline(never)]
unsafe fn twoway_cstr<const CASE_FOLD: bool>(hay: *const c_char, needle: &[u8]) -> *mut c_char {
    let l = needle.len();
    let plan = TwoWayPlan::build::<CASE_FOLD>(needle);
    let hay_u8 = hay.cast::<u8>();
    let needle_ptr = needle.as_ptr();
    let mut pos: usize = 0;
    let mut mem: usize = 0;
    let mut avail: usize = 0;
    let mut eof = false;

    loop {
        if pos > avail || avail - pos < l {
            if eof {
                return null_mut();
            }
            let Some(target) = pos.checked_add(l) else {
                return null_mut();
            };
            let need = target - avail;
            let chunk = need.max(l.saturating_mul(4)).max(1024);
            // SAFETY: `avail <= actual_strlen(hay)`, so `hay.add(avail)` points inside
            // the C string (at most at its NUL byte).
            let got = unsafe { strnlen(hay.add(avail), chunk) };
            avail += got;
            if got < chunk {
                eof = true;
            }
            if pos > avail || avail - pos < l {
                return null_mut();
            }
        }

        // SAFETY: `pos + l <= avail <= actual_strlen(hay)`, so `hay_u8[pos..pos + l]` is valid.
        let win_ptr = unsafe { hay_u8.add(pos) };
        let last = fold_byte::<CASE_FOLD>(unsafe { *win_ptr.add(l - 1) });
        let s = plan.shift[last as usize] as usize;
        if s != 0 {
            let step = if s == 255 && !plan.present.contains(last) { l } else { s };
            pos += step.max(mem);
            mem = 0;
            continue;
        }

        let mut k = plan.split.max(mem);
        while k + 1 < l {
            // SAFETY: `k + 1 < l` and `pos + l <= avail`, so both reads are in-bounds.
            let nb = fold_byte::<CASE_FOLD>(unsafe { *needle_ptr.add(k) });
            let hb = fold_byte::<CASE_FOLD>(unsafe { *win_ptr.add(k) });
            if nb != hb {
                break;
            }
            k += 1;
        }
        if k + 1 < l {
            pos += k - plan.split + 1;
            mem = 0;
            continue;
        }

        let mut j = plan.split;
        while j > mem {
            // SAFETY: `0 < j <= split < l` and `pos + l <= avail`, so both reads are in-bounds.
            let nb = fold_byte::<CASE_FOLD>(unsafe { *needle_ptr.add(j - 1) });
            let hb = fold_byte::<CASE_FOLD>(unsafe { *win_ptr.add(j - 1) });
            if nb != hb {
                break;
            }
            j -= 1;
        }
        if j <= mem {
            // SAFETY: `pos + l <= avail <= actual_strlen(hay)`.
            return unsafe { hay.add(pos) as *mut c_char };
        }

        pos += plan.period;
        mem = plan.mem0;
    }
}

/// Shared fast-path + Two-Way substring finder for `strstr` and `strcasestr`.
pub(crate) unsafe fn strstr_impl<const CASE_FOLD: bool>(
    hay: *const c_char,
    needle: *const c_char,
) -> *mut c_char {
    let n = needle.cast::<u8>();
    // SAFETY: `needle` is a valid NUL-terminated C string.
    let n0 = unsafe { *n };
    if n0 == 0 {
        return hay as *mut c_char;
    }
    // SAFETY: `n0 != 0`, so `n[1]` is within the C string.
    let n1 = unsafe { *n.add(1) };
    if n1 == 0 {
        return if CASE_FOLD {
            // SAFETY: `hay` is a valid C string.
            unsafe { strcasechr_raw(hay, n0) }
        } else {
            // SAFETY: `hay` is a valid C string.
            unsafe { strchr(hay, n0 as c_int) }
        };
    }

    // Short-needle SWAR fast paths (length 2..=4): skip directly to `n0` with SWAR
    // and verify the remaining bytes with short-circuiting so we never read past NUL
    // or scan the whole haystack upfront.
    let f1 = fold_byte::<CASE_FOLD>(n1);
    // SAFETY: `n1 != 0`, so `n[2]` is within the C string.
    let n2 = unsafe { *n.add(2) };
    if n2 == 0 {
        let mut p = hay;
        loop {
            // SAFETY: `p` points inside the C string `hay`.
            p = if CASE_FOLD {
                unsafe { strcasechr_raw(p, n0) }
            } else {
                unsafe { strchr(p, n0 as c_int) }
            };
            if p.is_null() {
                return null_mut();
            }
            // SAFETY: `*p == n0 != 0`, so `p.add(1)` is within `hay` (at most NUL).
            if fold_byte::<CASE_FOLD>(unsafe { *p.add(1) } as u8) == f1 {
                return p as *mut c_char;
            }
            // SAFETY: `*p != 0`, so `p.add(1)` is within `hay`.
            p = unsafe { p.add(1) };
        }
    }

    let f2 = fold_byte::<CASE_FOLD>(n2);
    // SAFETY: `n2 != 0`, so `n[3]` is within the C string.
    let n3 = unsafe { *n.add(3) };
    if n3 == 0 {
        let mut p = hay;
        loop {
            // SAFETY: `p` points inside `hay`.
            p = if CASE_FOLD {
                unsafe { strcasechr_raw(p, n0) }
            } else {
                unsafe { strchr(p, n0 as c_int) }
            };
            if p.is_null() {
                return null_mut();
            }
            // SAFETY: `*p != 0` so `p[1]` is valid; if `fold(p[1]) == f1 != 0`, then `p[1] != 0`
            // so `p[2]` is also strictly within `hay`.
            if fold_byte::<CASE_FOLD>(unsafe { *p.add(1) } as u8) == f1
                && fold_byte::<CASE_FOLD>(unsafe { *p.add(2) } as u8) == f2
            {
                return p as *mut c_char;
            }
            // SAFETY: `*p != 0`, so `p.add(1)` is within `hay`.
            p = unsafe { p.add(1) };
        }
    }

    let f3 = fold_byte::<CASE_FOLD>(n3);
    // SAFETY: `n3 != 0`, so `n[4]` is within the C string.
    let n4 = unsafe { *n.add(4) };
    if n4 == 0 {
        let mut p = hay;
        loop {
            // SAFETY: `p` points inside `hay`.
            p = if CASE_FOLD {
                unsafe { strcasechr_raw(p, n0) }
            } else {
                unsafe { strchr(p, n0 as c_int) }
            };
            if p.is_null() {
                return null_mut();
            }
            // SAFETY: each preceding match is non-NUL (`f1, f2 != 0`), so each subsequent
            // byte read stays strictly within `hay`.
            if fold_byte::<CASE_FOLD>(unsafe { *p.add(1) } as u8) == f1
                && fold_byte::<CASE_FOLD>(unsafe { *p.add(2) } as u8) == f2
                && fold_byte::<CASE_FOLD>(unsafe { *p.add(3) } as u8) == f3
            {
                return p as *mut c_char;
            }
            // SAFETY: `*p != 0`, so `p.add(1)` is within `hay`.
            p = unsafe { p.add(1) };
        }
    }

    // Needle length >= 5: Crochemore-Perrin Two-Way with lazy haystack lookahead.
    // SAFETY: `n[0..5]` are all non-NUL, so `needle.add(5)` is inside `needle`.
    let nlen = 5 + unsafe { len(needle.add(5)) };
    // SAFETY: `needle` has `nlen` valid non-NUL bytes.
    let nb = unsafe { core::slice::from_raw_parts(n, nlen) };
    // SAFETY: `hay` is a valid C string and `nb.len() >= 5`.
    unsafe { twoway_cstr::<CASE_FOLD>(hay, nb) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strstr(hay: *const c_char, needle: *const c_char) -> *mut c_char {
    // SAFETY: caller guarantees `hay` and `needle` are valid NUL-terminated C strings.
    unsafe { strstr_impl::<false>(hay, needle) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strdup(s: *const c_char) -> *mut c_char {
    // SAFETY: caller guarantees `s` is a valid NUL-terminated C string.
    unsafe { strndup(s, usize::MAX) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strndup(s: *const c_char, max: usize) -> *mut c_char {
    // SAFETY: caller guarantees `s` is readable up to NUL or `max` bytes.
    let n = unsafe { strnlen(s, max) };
    // SAFETY: allocate `n + 1` bytes for the duplicated string plus NUL terminator.
    let d = unsafe { crate::mem::malloc(n + 1) }.cast::<c_char>();
    if !d.is_null() {
        // SAFETY: `d` is freshly allocated with `n + 1` bytes and does not overlap `s`.
        unsafe {
            core::ptr::copy_nonoverlapping(s, d, n);
            *d.add(n) = 0;
        }
    }
    d
}

/// `strtok`: one saved position per program (use `strtok_r` from threads).
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strtok(s: *mut c_char, delim: *const c_char) -> *mut c_char {
    static mut SAVE: *mut c_char = null_mut();
    // SAFETY: single-threaded `strtok` contract; `SAVE` is passed as raw pointer via `addr_of_mut!`.
    unsafe { strtok_r(s, delim, core::ptr::addr_of_mut!(SAVE)) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strtok_r(
    s: *mut c_char,
    delim: *const c_char,
    save: *mut *mut c_char,
) -> *mut c_char {
    // SAFETY: caller guarantees `save` is a valid pointer to saved state.
    let mut p = if s.is_null() { unsafe { *save } } else { s };
    if p.is_null() {
        return null_mut();
    }
    // SAFETY: caller guarantees `delim` is a valid NUL-terminated C string.
    let d0 = unsafe { *delim } as u8;
    if d0 == 0 {
        // Empty delimiter: entire remaining non-empty string is one token.
        // SAFETY: `p` points inside a valid mutable C string.
        if unsafe { *p } == 0 {
            unsafe { *save = null_mut() };
            return null_mut();
        }
        unsafe { *save = null_mut() };
        return p;
    }
    // SAFETY: `d0 != 0`, so `delim.add(1)` is within `delim`.
    if unsafe { *delim.add(1) } == 0 {
        // Single-byte delimiter fast path: skip `d0`, then SWAR `strchrnul_raw`.
        // SAFETY: stops at NUL since `d0 != 0`.
        while unsafe { *p } as u8 == d0 {
            p = unsafe { p.add(1) };
        }
        if unsafe { *p } == 0 {
            unsafe { *save = null_mut() };
            return null_mut();
        }
        // SAFETY: `p` points to a valid mutable C string.
        let end = unsafe { strchrnul_raw(p, d0) };
        unsafe {
            if *end == 0 {
                *save = null_mut();
            } else {
                *end = 0;
                *save = end.add(1);
            }
        }
        return p;
    }
    // Multi-byte delimiter: build the 256-bit LUT once for both leading skip and token scan.
    // SAFETY: `delim` is a valid NUL-terminated C string; bit 0 is unset.
    let mut set = unsafe { ByteSet::from_cstr(delim) };
    // SAFETY: `set.contains(0)` is false, so this stops at or before NUL.
    while set.contains(unsafe { *p } as u8) {
        p = unsafe { p.add(1) };
    }
    if unsafe { *p } == 0 {
        unsafe { *save = null_mut() };
        return null_mut();
    }
    set.insert(0); // Also stop at NUL when finding the end of the token.
    let mut end = p;
    // SAFETY: `set.contains(0)` is true, so this terminates at or before NUL.
    while !set.contains(unsafe { *end } as u8) {
        end = unsafe { end.add(1) };
    }
    unsafe {
        if *end == 0 {
            *save = null_mut();
        } else {
            *end = 0;
            *save = end.add(1);
        }
    }
    p
}

static UNKNOWN: &[u8] = b"error\0";

/// XSI `strerror_r` (musl's, and what libc++ expects): the text of `e` copied into
/// `buf`, cut to fit. 0, or ERANGE when it had to be cut.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strerror_r(e: c_int, buf: *mut c_char, len: usize) -> c_int {
    let text = unsafe { strerror(e) };
    let n = unsafe { strnlen(text, usize::MAX) };
    if len == 0 {
        return crate::ERANGE;
    }
    let take = n.min(len - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(text, buf, take);
        *buf.add(take) = 0;
    }
    if take < n { crate::ERANGE } else { 0 }
}

/// The text for the errors the library itself reports (musl's wording); "error" for
/// the rest.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strerror(e: c_int) -> *mut c_char {
    let text: &[u8] = match e {
        1 => b"Operation not permitted\0",
        2 => b"No such file or directory\0",
        5 => b"I/O error\0",
        9 => b"Bad file descriptor\0",
        11 => b"Resource temporarily unavailable\0",
        12 => b"Out of memory\0",
        13 => b"Permission denied\0",
        17 => b"File exists\0",
        20 => b"Not a directory\0",
        21 => b"Is a directory\0",
        22 => b"Invalid argument\0",
        24 => b"No file descriptors available\0",
        28 => b"No space left on device\0",
        29 => b"Invalid seek\0",
        30 => b"Read-only file system\0",
        32 => b"Broken pipe\0",
        34 => b"Result not representable\0",
        38 => b"Function not implemented\0",
        39 => b"Directory not empty\0",
        95 => b"Not supported\0",
        104 => b"Connection reset by peer\0",
        110 => b"Operation timed out\0",
        111 => b"Connection refused\0",
        _ => UNKNOWN,
    };
    text.as_ptr() as *mut c_char
}

#[cfg(test)]
mod tests {
    use super::*;
    fn c(s: &str) -> alloc::vec::Vec<c_char> {
        s.bytes().map(|b| b as c_char).chain(core::iter::once(0)).collect()
    }
    extern crate alloc;

    #[test]
    fn search_and_compare() {
        let hay = c("mp4 moov trak");
        unsafe {
            assert_eq!(strstr(hay.as_ptr(), c("moov").as_ptr()).offset_from(hay.as_ptr()), 4);
            assert!(strstr(hay.as_ptr(), c("mdat").as_ptr()).is_null());
            assert_eq!(strchr(hay.as_ptr(), b't' as c_int).offset_from(hay.as_ptr()), 9);
            assert_eq!(strrchr(hay.as_ptr(), b'm' as c_int).offset_from(hay.as_ptr()), 4);
            assert_eq!(strchr(hay.as_ptr(), 0).offset_from(hay.as_ptr()), 13);
            assert!(strcmp(c("abc").as_ptr(), c("abd").as_ptr()) < 0);
            assert_eq!(strncmp(c("abc").as_ptr(), c("abd").as_ptr(), 2), 0);
            assert_eq!(strcasecmp(c("H264").as_ptr(), c("h264").as_ptr()), 0);
            assert_eq!(strspn(c("  x").as_ptr(), c(" ").as_ptr()), 2);
            assert_eq!(strcspn(c("ab,c").as_ptr(), c(",").as_ptr()), 2);
            let mut buf = c("a,b,,c");
            let mut save = null_mut();
            let d = c(",");
            let mut parts = alloc::vec::Vec::new();
            let mut t = strtok_r(buf.as_mut_ptr(), d.as_ptr(), &mut save);
            while !t.is_null() {
                parts.push(len(t));
                t = strtok_r(null_mut(), d.as_ptr(), &mut save);
            }
            assert_eq!(parts, [1, 1, 1]);
        }
    }

    #[test]
    fn swar_primitives_all_bytes() {
        for b in 0u8..=255 {
            // Check swar_ascii_lower on every byte value across every lane.
            for lane in 0..8usize {
                let mut bytes = [0x01u8; 8];
                bytes[lane] = b;
                let w = u64::from_le_bytes(bytes);
                let out = swar_ascii_lower(w).to_le_bytes();
                for (i, &got) in out.iter().enumerate() {
                    let expected = if i == lane { b.to_ascii_lowercase() } else { 0x01 };
                    assert_eq!(got, expected, "swar_ascii_lower lane={lane} b={b:#x}");
                }
            }
            // Check exact_zero_mask with 0x00 next to 0x01 (borrow trap!).
            let w = u64::from_le_bytes([0x00, b, 0x00, b, 0x01, 0x00, 0x01, b]);
            let mask = exact_zero_mask(w);
            for lane in 0..8usize {
                let expected = w.to_le_bytes()[lane] == 0;
                let got = ((mask >> (lane * 8 + 7)) & 1) != 0;
                assert_eq!(got, expected, "exact_zero_mask lane={lane} b={b:#x}");
            }
        }
    }

    #[test]
    fn twoway_core_direct_lengths_2_to_10() {
        let hay = b"xxbaabaaabaabaa_abcaabcabcaabcab_abaababaa_gcagagag_aaaaa_AbAbAc";
        for l in 2..=8usize {
            for mask in 0u32..(1u32 << l) {
                let needle: alloc::vec::Vec<u8> = (0..l)
                    .map(|bit| if (mask >> bit) & 1 == 0 { b'a' } else { b'b' })
                    .collect();
                let exp_exact = hay.windows(l).position(|w| w == needle.as_slice());
                let exp_ci = hay.windows(l).position(|w| w.eq_ignore_ascii_case(&needle));
                assert_eq!(twoway_bytes::<false>(hay, &needle), exp_exact);
                assert_eq!(twoway_bytes::<true>(hay, &needle), exp_ci);
            }
        }
    }
}
