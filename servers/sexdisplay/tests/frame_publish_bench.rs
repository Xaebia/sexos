// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests & Before/After benchmarks for `sexdisplay` 64-bit frame diff,
//! RAM erase, and Write-Combining (WC) scanout burst publication.

use std::time::Instant;

// ── Exact copies of the optimized kernels from `frame_output.rs` & `main.rs` ─

#[inline]
fn rows_equal_u64(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let a0 = core::ptr::read_unaligned(ap.add(i) as *const u64);
            let b0 = core::ptr::read_unaligned(bp.add(i) as *const u64);
            let a1 = core::ptr::read_unaligned(ap.add(i + 2) as *const u64);
            let b1 = core::ptr::read_unaligned(bp.add(i + 2) as *const u64);
            let a2 = core::ptr::read_unaligned(ap.add(i + 4) as *const u64);
            let b2 = core::ptr::read_unaligned(bp.add(i + 4) as *const u64);
            let a3 = core::ptr::read_unaligned(ap.add(i + 6) as *const u64);
            let b3 = core::ptr::read_unaligned(bp.add(i + 6) as *const u64);
            if ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0 {
                return false;
            }
            i += 8;
        }
        while i + 2 <= n {
            let a0 = core::ptr::read_unaligned(ap.add(i) as *const u64);
            let b0 = core::ptr::read_unaligned(bp.add(i) as *const u64);
            if a0 != b0 {
                return false;
            }
            i += 2;
        }
        if i < n && *ap.add(i) != *bp.add(i) {
            return false;
        }
    }
    true
}

#[inline]
fn find_changed_span_u64(row: &[u32], old: &[u32]) -> Option<(usize, usize)> {
    let w = row.len().min(old.len());
    if w == 0 {
        return None;
    }
    let rp = row.as_ptr();
    let op = old.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 8 <= w {
            let r0 = core::ptr::read_unaligned(rp.add(i) as *const u64);
            let o0 = core::ptr::read_unaligned(op.add(i) as *const u64);
            let r1 = core::ptr::read_unaligned(rp.add(i + 2) as *const u64);
            let o1 = core::ptr::read_unaligned(op.add(i + 2) as *const u64);
            let r2 = core::ptr::read_unaligned(rp.add(i + 4) as *const u64);
            let o2 = core::ptr::read_unaligned(op.add(i + 4) as *const u64);
            let r3 = core::ptr::read_unaligned(rp.add(i + 6) as *const u64);
            let o3 = core::ptr::read_unaligned(op.add(i + 6) as *const u64);
            if ((r0 ^ o0) | (r1 ^ o1) | (r2 ^ o2) | (r3 ^ o3)) != 0 {
                break;
            }
            i += 8;
        }
        while i < w && *rp.add(i) == *op.add(i) {
            i += 1;
        }
        if i == w {
            return None;
        }
        let first = i;
        let mut j = w;
        while j >= first + 8 {
            let k = j - 8;
            let r0 = core::ptr::read_unaligned(rp.add(k) as *const u64);
            let o0 = core::ptr::read_unaligned(op.add(k) as *const u64);
            let r1 = core::ptr::read_unaligned(rp.add(k + 2) as *const u64);
            let o1 = core::ptr::read_unaligned(op.add(k + 2) as *const u64);
            let r2 = core::ptr::read_unaligned(rp.add(k + 4) as *const u64);
            let o2 = core::ptr::read_unaligned(op.add(k + 4) as *const u64);
            let r3 = core::ptr::read_unaligned(rp.add(k + 6) as *const u64);
            let o3 = core::ptr::read_unaligned(op.add(k + 6) as *const u64);
            if ((r0 ^ o0) | (r1 ^ o1) | (r2 ^ o2) | (r3 ^ o3)) != 0 {
                break;
            }
            j = k;
        }
        while j > first && *rp.add(j - 1) == *op.add(j - 1) {
            j -= 1;
        }
        Some((first, j))
    }
}

#[inline]
unsafe fn write_wc_span_u64(mut dst: *mut u32, src: &[u32]) {
    let mut i = 0usize;
    let n = src.len();
    if n == 0 {
        return;
    }
    let sp = src.as_ptr();
    if (dst as usize) & 4 != 0 {
        core::ptr::write_volatile(dst, *sp);
        dst = dst.add(1);
        i = 1;
    }
    while i + 8 <= n {
        let p0 = core::ptr::read_unaligned(sp.add(i) as *const u64);
        let p1 = core::ptr::read_unaligned(sp.add(i + 2) as *const u64);
        let p2 = core::ptr::read_unaligned(sp.add(i + 4) as *const u64);
        let p3 = core::ptr::read_unaligned(sp.add(i + 6) as *const u64);
        let d64 = dst as *mut u64;
        core::ptr::write_volatile(d64, p0);
        core::ptr::write_volatile(d64.add(1), p1);
        core::ptr::write_volatile(d64.add(2), p2);
        core::ptr::write_volatile(d64.add(3), p3);
        dst = dst.add(8);
        i += 8;
    }
    while i + 2 <= n {
        let p0 = core::ptr::read_unaligned(sp.add(i) as *const u64);
        core::ptr::write_volatile(dst as *mut u64, p0);
        dst = dst.add(2);
        i += 2;
    }
    if i < n {
        core::ptr::write_volatile(dst, *sp.add(i));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rows {
    first: usize,
    end: usize,
}
impl Rows {
    const NONE: Self = Self { first: 0, end: 0 };
}

fn changed_rows_within_u64(a: &[u32], b: &[u32], width: usize, within: Rows) -> Rows {
    let height = a.len() / width;
    let (first, end) = (within.first.min(height), within.end.min(height));
    let row = |y: usize| y * width..(y + 1) * width;
    let Some(first) = (first..end).find(|&y| !rows_equal_u64(&a[row(y)], &b[row(y)])) else {
        return Rows::NONE;
    };
    let last = (first..end)
        .rev()
        .find(|&y| !rows_equal_u64(&a[row(y)], &b[row(y)]))
        .unwrap_or(first);
    Rows { first, end: last + 1 }
}

#[inline]
fn blend_swar(rgba: u32, base: u32) -> u32 {
    let alpha = rgba >> 24;
    if alpha == 0 {
        return base;
    }
    if alpha == 255 {
        return rgba;
    }
    let inv = 255 - alpha;
    let rb = (rgba & 0x00FF_00FF) * alpha + (base & 0x00FF_00FF) * inv + 0x0080_0080;
    let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((rgba >> 8) & 0xFF) * alpha + ((base >> 8) & 0xFF) * inv + 128;
    let g = ((g + (g >> 8)) >> 8) & 0xFF;
    0xff00_0000 | rb | (g << 8)
}

#[inline(never)]
fn blend_scalar_ref(rgba: u32, base: u32) -> u32 {
    let alpha = rgba >> 24;
    if alpha == 0 {
        return base;
    }
    if alpha == 255 {
        return rgba;
    }
    let mut out = 0xff00_0000;
    for shift in [0, 8, 16] {
        let fg = (rgba >> shift) & 255;
        let bg = (base >> shift) & 255;
        out |= ((fg * alpha + bg * (255 - alpha) + 127) / 255) << shift;
    }
    out
}

#[inline]
fn coverage_blend_swar(fg: u32, bg: u32, coverage: u8) -> u32 {
    if coverage == 255 {
        return fg;
    }
    if coverage == 0 {
        return (fg & 0xFF00_0000) | (bg & 0x00FF_FFFF);
    }
    let a = coverage as u32;
    let inv = 255 - a;
    let rb = (fg & 0x00FF_00FF) * a + (bg & 0x00FF_00FF) * inv;
    let rb = ((rb + ((rb >> 8) & 0x00FF_00FF) + 0x0001_0001) >> 8) & 0x00FF_00FF;
    let g = ((fg >> 8) & 0xFF) * a + ((bg >> 8) & 0xFF) * inv;
    let g = ((g + (g >> 8) + 1) >> 8) & 0xFF;
    (fg & 0xFF00_0000) | rb | (g << 8)
}

#[inline(never)]
fn coverage_blend_scalar_ref(fg: u32, bg: u32, coverage: u8) -> u32 {
    if coverage == 255 {
        return fg;
    }
    let (a, inv) = (coverage as u32, 255 - coverage as u32);
    let mix = |shift: u32| ((((fg >> shift) & 0xFF) * a + ((bg >> shift) & 0xFF) * inv) / 255) << shift;
    (fg & 0xFF00_0000) | mix(16) | mix(8) | mix(0)
}

#[inline]
unsafe fn copy_xrgb_span_u64(dst: &mut [u32], mut src: *const u32) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let mut dp = dst.as_mut_ptr();
    let mut i = 0usize;
    if (src as usize) & 4 != 0 {
        *dp = core::ptr::read_volatile(src) & 0x00FF_FFFF;
        dp = dp.add(1);
        src = src.add(1);
        i = 1;
    }
    const MASK64: u64 = 0x00FF_FFFF_00FF_FFFF;
    while i + 8 <= n {
        let s64 = src as *const u64;
        let p0 = core::ptr::read_volatile(s64) & MASK64;
        let p1 = core::ptr::read_volatile(s64.add(1)) & MASK64;
        let p2 = core::ptr::read_volatile(s64.add(2)) & MASK64;
        let p3 = core::ptr::read_volatile(s64.add(3)) & MASK64;
        core::ptr::write_unaligned(dp as *mut u64, p0);
        core::ptr::write_unaligned(dp.add(2) as *mut u64, p1);
        core::ptr::write_unaligned(dp.add(4) as *mut u64, p2);
        core::ptr::write_unaligned(dp.add(6) as *mut u64, p3);
        dp = dp.add(8);
        src = src.add(8);
        i += 8;
    }
    while i + 2 <= n {
        let p0 = core::ptr::read_volatile(src as *const u64) & MASK64;
        core::ptr::write_unaligned(dp as *mut u64, p0);
        dp = dp.add(2);
        src = src.add(2);
        i += 2;
    }
    if i < n {
        *dp = core::ptr::read_volatile(src) & 0x00FF_FFFF;
    }
}

#[inline(never)]
unsafe fn copy_xrgb_span_scalar(dst: &mut [u32], src: *const u32) {
    for (i, o) in dst.iter_mut().enumerate() {
        *o = core::ptr::read_volatile(src.add(i)) & 0x00FF_FFFF;
    }
}

#[test]
fn test_swar_blend_bit_exact_and_xrgb_copy() {
    for a in (0u32..=255).step_by(5) {
        for fg_c in [0u32, 1, 127, 128, 254, 255] {
            for bg_c in [0u32, 1, 127, 128, 254, 255] {
                let rgba = (a << 24) | (fg_c << 16) | ((255 - fg_c) << 8) | fg_c;
                let base = 0xFF00_0000 | (bg_c << 16) | ((255 - bg_c) << 8) | bg_c;
                assert_eq!(blend_swar(rgba, base), blend_scalar_ref(rgba, base));
                assert_eq!(
                    coverage_blend_swar(rgba, base, a as u8),
                    coverage_blend_scalar_ref(rgba, base, a as u8)
                );
            }
        }
    }
    for src_off in 0..4 {
        for len in 0..=35 {
            let src: Vec<u32> = (0..len + 8).map(|i| 0xAB00_0000 | ((i as u32) * 31 + 3)).collect();
            let mut dst = vec![0u32; len];
            unsafe { copy_xrgb_span_u64(&mut dst, src.as_ptr().add(src_off)) };
            for i in 0..len {
                assert_eq!(dst[i], src[src_off + i] & 0x00FF_FFFF);
            }
        }
    }
}

#[test]
fn bench_swar_blend_and_xrgb_copy() {
    let n = 1920 * 1080;
    let src: Vec<u32> = (0..n as u32).map(|i| ((128 + (i & 63)) << 24) | (i * 2654435761 & 0x00FF_FFFF)).collect();
    let mut dst = vec![0xFF10_141Eu32; n];

    let iters = 15;
    let t0 = Instant::now();
    for _ in 0..iters {
        for i in 0..n {
            dst[i] = blend_scalar_ref(src[i], dst[i]);
        }
    }
    let blend_before = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        for i in 0..n {
            dst[i] = blend_swar(src[i], dst[i]);
        }
    }
    let blend_after = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t2 = Instant::now();
    for _ in 0..iters {
        unsafe { copy_xrgb_span_scalar(&mut dst, src.as_ptr()) };
    }
    let copy_before = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        unsafe { copy_xrgb_span_u64(&mut dst, src.as_ptr()) };
    }
    let copy_after = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    assert_ne!(dst[123], 0);
    println!("[bench.1080p] blend_alpha: before={blend_before:.3} ms after={blend_after:.3} ms speedup={:.2}x", blend_before / blend_after);
    println!("[bench.1080p] app_xrgb_copy: before={copy_before:.3} ms after={copy_after:.3} ms speedup={:.2}x", copy_before / copy_after);
}

// ── Scalar baselines (exact previous `sexdisplay` code) ──────────────────────

#[inline(never)]
fn find_changed_span_scalar(row: &[u32], old: &[u32]) -> Option<(usize, usize)> {
    let w = row.len().min(old.len());
    let first = (0..w).find(|&x| row[x] != old[x])?;
    let last = (first..w).rev().find(|&x| row[x] != old[x]).unwrap_or(first) + 1;
    Some((first, last))
}

#[inline(never)]
unsafe fn write_wc_span_scalar(dst: *mut u32, src: &[u32]) {
    for (index, pixel) in src.iter().enumerate() {
        core::ptr::write_volatile(dst.add(index), *pixel);
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[test]
fn test_find_changed_span_matches_scalar_all_cases() {
    for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 1920] {
        let a = vec![0xFF11_2233u32; len];
        let mut b = a.clone();
        assert_eq!(find_changed_span_u64(&a, &b), None);
        assert!(rows_equal_u64(&a, &b));

        for pos in [0, len / 3, len.saturating_sub(1)] {
            if pos >= len {
                continue;
            }
            b[pos] ^= 0x0000_0001;
            assert_eq!(
                find_changed_span_u64(&a, &b),
                find_changed_span_scalar(&a, &b),
                "len={len} pos={pos}"
            );
            assert!(!rows_equal_u64(&a, &b));
            b[pos] = a[pos];
        }
        if len >= 4 {
            b[1] = 0xDEAD_BEEF;
            b[len - 2] = 0xCAFE_BABE;
            assert_eq!(
                find_changed_span_u64(&a, &b),
                find_changed_span_scalar(&a, &b)
            );
        }
    }
}

#[test]
fn test_write_wc_span_u64_alignments_and_lengths() {
    for dst_off in 0..4 {
        for len in 0..=35 {
            let src: Vec<u32> = (0..len as u32).map(|i| 0xFF00_0000 | (i * 13 + 7)).collect();
            let mut dst = vec![0xAA55_AA55u32; len + 8];
            unsafe {
                write_wc_span_u64(dst.as_mut_ptr().add(dst_off), &src);
            }
            assert_eq!(
                &dst[dst_off..dst_off + len],
                &src[..],
                "dst_off={dst_off} len={len}"
            );
            for &guard in &dst[..dst_off] {
                assert_eq!(guard, 0xAA55_AA55);
            }
            for &guard in &dst[dst_off + len..] {
                assert_eq!(guard, 0xAA55_AA55);
            }
        }
    }
}

// ── Benchmarks ───────────────────────────────────────────────────────────────

#[test]
fn bench_before_after_1080p() {
    let w = 1920usize;
    let h = 1080usize;
    let total = w * h;
    let mut front = vec![0xFF10_141Eu32; total];
    let mut prev = front.clone();
    let mut scanout = vec![0u32; total];

    // 1. Full-frame erase: scalar write_volatile vs write_bytes
    let iters = 30;
    let t0 = Instant::now();
    for _ in 0..iters {
        for off in 0..total {
            unsafe { core::ptr::write_volatile(scanout.as_mut_ptr().add(off), 0) };
        }
    }
    let erase_before = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        unsafe { core::ptr::write_bytes(scanout.as_mut_ptr(), 0, total) };
    }
    let erase_after = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // 2. Full-frame publish: scalar write_volatile::<u32> vs write_wc_span_u64
    let t2 = Instant::now();
    for _ in 0..iters {
        for y in 0..h {
            let row = &front[y * w..(y + 1) * w];
            unsafe { write_wc_span_scalar(scanout.as_mut_ptr().add(y * w), row) };
        }
    }
    let pub_full_before = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        for y in 0..h {
            let row = &front[y * w..(y + 1) * w];
            unsafe { write_wc_span_u64(scanout.as_mut_ptr().add(y * w), row) };
        }
    }
    let pub_full_after = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // 3. Partial frame (64x32 glyph damage at y=500..532, x=400..464)
    for y in 500..532 {
        for x in 400..464 {
            front[y * w + x] = 0xFFF4_3F5E;
        }
    }
    let p_iters = 200;
    let t4 = Instant::now();
    for _ in 0..p_iters {
        let first_r = (0..h).find(|&y| front[y * w..(y + 1) * w] != prev[y * w..(y + 1) * w]).unwrap();
        let last_r = (first_r..h).rev().find(|&y| front[y * w..(y + 1) * w] != prev[y * w..(y + 1) * w]).unwrap() + 1;
        for y in first_r..last_r {
            if let Some((f, e)) = find_changed_span_scalar(&front[y * w..(y + 1) * w], &prev[y * w..(y + 1) * w]) {
                unsafe { write_wc_span_scalar(scanout.as_mut_ptr().add(y * w + f), &front[y * w + f..y * w + e]) };
            }
        }
    }
    let partial_before = t4.elapsed().as_secs_f64() * 1000.0 / p_iters as f64;

    let t5 = Instant::now();
    for _ in 0..p_iters {
        let within = Rows { first: 500, end: 532 };
        let cr = changed_rows_within_u64(&front, &prev, w, within);
        for y in cr.first..cr.end {
            if let Some((f, e)) = find_changed_span_u64(&front[y * w..(y + 1) * w], &prev[y * w..(y + 1) * w]) {
                unsafe { write_wc_span_u64(scanout.as_mut_ptr().add(y * w + f), &front[y * w + f..y * w + e]) };
            }
        }
    }
    let partial_after = t5.elapsed().as_secs_f64() * 1000.0 / p_iters as f64;

    // 4. Strip-only (1920x50 clock tick)
    for y in 12..36 {
        for x in 1760..1900 {
            front[y * w + x] = 0xFFF1_F5F9;
        }
    }
    let t6 = Instant::now();
    for _ in 0..p_iters {
        let first_r = (0..h).find(|&y| front[y * w..(y + 1) * w] != prev[y * w..(y + 1) * w]).unwrap();
        let last_r = (first_r..h).rev().find(|&y| front[y * w..(y + 1) * w] != prev[y * w..(y + 1) * w]).unwrap() + 1;
        for y in first_r..last_r {
            if let Some((f, e)) = find_changed_span_scalar(&front[y * w..(y + 1) * w], &prev[y * w..(y + 1) * w]) {
                unsafe { write_wc_span_scalar(scanout.as_mut_ptr().add(y * w + f), &front[y * w + f..y * w + e]) };
            }
        }
    }
    let strip_before = t6.elapsed().as_secs_f64() * 1000.0 / p_iters as f64;

    let t7 = Instant::now();
    for _ in 0..p_iters {
        let cr = changed_rows_within_u64(&front, &prev, w, Rows { first: 0, end: 50 });
        for y in cr.first..cr.end {
            if let Some((f, e)) = find_changed_span_u64(&front[y * w..(y + 1) * w], &prev[y * w..(y + 1) * w]) {
                unsafe { write_wc_span_u64(scanout.as_mut_ptr().add(y * w + f), &front[y * w + f..y * w + e]) };
            }
        }
    }
    let strip_after = t7.elapsed().as_secs_f64() * 1000.0 / p_iters as f64;

    // Prevent dead-code elimination
    assert_eq!(scanout[500 * w + 400], 0xFFF4_3F5E);
    assert_eq!(scanout[12 * w + 1760], 0xFFF1_F5F9);
    prev[0] = prev[0];

    println!("[bench.1080p] erase: before={erase_before:.3} ms after={erase_after:.3} ms speedup={:.2}x", erase_before / erase_after);
    println!("[bench.1080p] publish_full: before={pub_full_before:.3} ms after={pub_full_after:.3} ms speedup={:.2}x", pub_full_before / pub_full_after);
    println!("[bench.1080p] partial_64x32+limit_rows: before={partial_before:.3} ms after={partial_after:.3} ms speedup={:.2}x", partial_before / partial_after);
    println!("[bench.1080p] strip_1920x50+limit_rows: before={strip_before:.3} ms after={strip_after:.3} ms speedup={:.2}x", strip_before / strip_after);
}
