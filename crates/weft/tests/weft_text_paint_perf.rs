// SPDX-License-Identifier: GPL-3.0-only
//! Parity, exhaustive bit-exactness, and zero-allocation checks for `weft::text`
//! and `weft::paint`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use weft::geom::Rect;
use weft::paint::Painter;
use weft::text::{Face, Fonts};
use weft::theme::Color;

struct CountingAlloc;

/// Count of threads currently inside `count_allocs`. Keeps the allocator fast
/// path to one relaxed atomic load when idle while remaining exact when
/// multiple test threads measure concurrently.
static ACTIVE_TRACKERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[inline(always)]
fn record_thread_alloc() {
    if ACTIVE_TRACKERS.load(Ordering::Relaxed) != 0 {
        let _ = TRACK_THREAD.try_with(|tracking| {
            if tracking.get() {
                let _ = THREAD_ALLOCS.try_with(|count| count.set(count.get() + 1));
            }
        });
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_thread_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_thread_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_thread_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct TrackingGuard {
    prev_tracking: bool,
    prev_allocs: usize,
}

impl TrackingGuard {
    fn enter() -> Self {
        let prev_tracking = TRACK_THREAD.with(|t| t.get());
        let prev_allocs = THREAD_ALLOCS.with(|c| c.replace(0));
        ACTIVE_TRACKERS.fetch_add(1, Ordering::Acquire);
        TRACK_THREAD.with(|t| t.set(true));
        Self { prev_tracking, prev_allocs }
    }

    fn finish(self) -> usize {
        let n = THREAD_ALLOCS.with(|c| c.get());
        drop(self);
        n
    }
}

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        let _ = TRACK_THREAD.try_with(|t| t.set(self.prev_tracking));
        let _ = THREAD_ALLOCS.try_with(|c| {
            let cur = c.get();
            c.set(if self.prev_tracking {
                self.prev_allocs + cur
            } else {
                self.prev_allocs
            });
        });
        ACTIVE_TRACKERS.fetch_sub(1, Ordering::Release);
    }
}

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let guard = TrackingGuard::enter();
    let out = f();
    let n = guard.finish();
    (out, n)
}

fn ref_split_keep(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut at = 0;
    text.split('\n').map(move |p| {
        let s = at;
        at += p.len() + 1;
        (s, p)
    })
}

fn ref_wrap(fonts: &Fonts, face: Face, px: f32, text: &str, width: f32) -> Vec<(usize, usize)> {
    let mut lines = Vec::new();
    for (para_start, para) in ref_split_keep(text) {
        let mut adv = Vec::new();
        fonts.advances(face, px, para, &mut adv);
        let idx: Vec<usize> = para.char_indices().map(|(i, _)| i).collect();
        let mut start = 0usize;
        while start < idx.len() {
            let mut x = 0.0;
            let mut last_break: Option<usize> = None;
            let mut end = start;
            while end < idx.len() {
                let c = para[idx[end]..].chars().next().unwrap();
                if x + adv[end] > width && end > start {
                    break;
                }
                x += adv[end];
                if c == ' ' || c == '-' {
                    last_break = Some(end + 1);
                }
                end += 1;
            }
            let cut = if end >= idx.len() {
                idx.len()
            } else {
                last_break.filter(|b| *b > start).unwrap_or(end.max(start + 1))
            };
            let byte = |ci: usize| if ci >= idx.len() { para.len() } else { idx[ci] };
            let (mut a, mut b) = (byte(start), byte(cut));
            while b > a && para.as_bytes()[b - 1] == b' ' {
                b -= 1;
            }
            while a < b && para.as_bytes()[a] == b' ' && start > 0 {
                a += 1;
            }
            lines.push((para_start + a, para_start + b));
            start = cut;
        }
        if para.is_empty() {
            lines.push((para_start, para_start));
        }
    }
    lines
}

fn ref_fit(fonts: &Fonts, face: Face, px: f32, text: &str, width: f32) -> Option<usize> {
    let mut v = Vec::new();
    fonts.advances(face, px, text, &mut v);
    if v.iter().sum::<f32>() <= width {
        return None;
    }
    let mut ell_v = Vec::new();
    fonts.advances(face, px, "…", &mut ell_v);
    let ell: f32 = ell_v.iter().sum();
    let mut x = 0.0;
    for ((i, _), a) in text.char_indices().zip(v) {
        if x + a + ell > width {
            return Some(i);
        }
        x += a;
    }
    Some(text.len())
}

#[inline(always)]
fn div255_u16(v: u32) -> u32 {
    (v + 1 + (v >> 8)) >> 8
}

#[inline(always)]
fn div255_wide(v: u32) -> u32 {
    (((v as u64) * 0x0101_0102) >> 32) as u32
}

fn ref_blend_text(dst: u32, c: Color, cover: u8, k: i32) -> u32 {
    let cov = (sex_font::gamma::enhance(cover, k) as u32 * c.a() as u32 / 255) as u8;
    if cov == 0 {
        return dst;
    }
    0xFF00_0000 | (sex_font::gamma::blend_with(c.0, dst, cov, 0) & 0xFF_FFFF)
}

fn fast_blend_text(dst: u32, c: Color, cover: u8, k: i32) -> u32 {
    let enhanced = if k == 0 { cover } else { sex_font::gamma::enhance(cover, k) };
    let a = div255_u16(enhanced as u32 * c.a() as u32);
    if a == 0 {
        return dst;
    }
    let opaque_fg = 0xFF00_0000 | (c.0 & 0xFF_FFFF);
    if a == 255 {
        return opaque_fg;
    }
    let fr = sex_font::gamma::to_linear(c.r());
    let fg = sex_font::gamma::to_linear(c.g());
    let fb = sex_font::gamma::to_linear(c.b());
    let inv = 255 - a;
    let r = sex_font::gamma::to_srgb(div255_wide(fr * a + sex_font::gamma::to_linear((dst >> 16) as u8) * inv + 127)) as u32;
    let g = sex_font::gamma::to_srgb(div255_wide(fg * a + sex_font::gamma::to_linear((dst >> 8) as u8) * inv + 127)) as u32;
    let b = sex_font::gamma::to_srgb(div255_wide(fb * a + sex_font::gamma::to_linear(dst as u8) * inv + 127)) as u32;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

#[test]
fn measure_fit_and_wrap_match_reference_and_avoid_allocs() {
    let samples = [
        "",
        "short",
        "AV To We WAVE",
        "one two three four five six seven",
        "super-long-hyphenated-word-without-spaces",
        "  leading   multiple   trailing   ",
        "a\n\nb\n   \nlast line here",
        "\n\n",
        "مرحبا لا إله إلا الله السلام عليكم",
        "mixed English مع العربية لا-بأس!",
        "\u{2764}\u{FE0F}🔥 hello world",
        "café naïve résumé — test…",
    ];
    let widths = [-10.0, 0.0, 1.0, 12.0, 35.0, 80.0, 160.0, 1000.0, f32::NAN];
    let faces = [Face::Sans, Face::Sans.bold(), Face::Mono, Face::Mono.italic()];

    let fonts = Fonts::new();
    for &face in &faces {
        for &px in &[10.0, 14.0, 20.0] {
            for &text in &samples {
                let mut adv = Vec::new();
                fonts.advances(face, px, text, &mut adv);
                assert_eq!(adv.len(), text.chars().count(), "{text:?}");
                let mut visited = Vec::new();
                fonts.visit_advances(face, px, text, |bi, ch, a| visited.push((bi, ch, a)));
                let expected_chars: Vec<(usize, char)> = text.char_indices().collect();
                assert_eq!(visited.len(), expected_chars.len());
                for ((bi, ch, a), ((ebi, ech), ea)) in visited.into_iter().zip(expected_chars.into_iter().zip(adv.iter())) {
                    assert_eq!(bi, ebi);
                    assert_eq!(ch, ech);
                    assert_eq!(a.to_bits(), ea.to_bits());
                }
                let sum: f32 = adv.iter().copied().fold(0.0f32, |acc, x| acc + x);
                assert_eq!(fonts.measure(face, px, text).to_bits(), sum.to_bits());
                for &w in &widths {
                    assert_eq!(fonts.fit(face, px, text, w), ref_fit(&fonts, face, px, text, w), "fit {text:?} w={w}");
                    assert_eq!(fonts.wrap(face, px, text, w), ref_wrap(&fonts, face, px, text, w), "wrap {text:?} w={w}");
                }
            }
        }
    }

    let (w, allocs) = count_allocs(|| fonts.measure(Face::Sans, 14.0, "Hello, Weft zero-alloc measurement!"));
    assert!(w > 100.0);
    assert_eq!(allocs, 0, "measure allocated {allocs} times");

    let (fit_none, allocs) = count_allocs(|| fonts.fit(Face::Sans, 14.0, "short label", 240.0));
    assert_eq!(fit_none, None);
    assert_eq!(allocs, 0, "non-truncating fit allocated {allocs} times");

    let (fit_cut, allocs) = count_allocs(|| fonts.fit(Face::Sans, 14.0, "a much longer label that definitely truncates", 80.0));
    assert!(fit_cut.is_some());
    assert_eq!(allocs, 0, "truncating fit allocated {allocs} times");
}

#[test]
fn arena_glyph_cache_parity_zero_alloc_hits_and_rotation() {
    let mut fonts = Fonts::new();
    let ref_cov = fonts.glyph_for(Face::Sans, 'H', 14.0, 0, 0x000000).unwrap().coverage.clone();
    let g = fonts.glyph_for_ref(Face::Sans, 'H', 14.0, 0, 0x000000).unwrap();
    assert_eq!(g.coverage, ref_cov.as_slice());

    // Exercise generational rotation across many sizes/faces/phases/inks without panicking.
    let chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let faces = [Face::Sans, Face::Sans.bold(), Face::Mono, Face::Mono.italic()];
    for &px in &[12.0, 18.0, 28.0, 42.0, 64.0, 96.0] {
        for &face in &faces {
            for ch in chars.chars() {
                let g_ref = fonts.glyph_for_ref(face, ch, px, (ch as u8) & 3, 0x101010).unwrap();
                assert_eq!(g_ref.coverage.len(), g_ref.w * g_ref.h);
            }
        }
    }
    // Warm up a small hot glyph and confirm subsequent hits allocate zero times.
    let _ = fonts.glyph_for_ref(Face::Sans, 'W', 16.0, 1, 0x000000).unwrap();

    let (hit_len, allocs) = count_allocs(|| {
        let mut total = 0usize;
        for _ in 0..64 {
            let g = fonts.glyph_for_ref(Face::Sans, 'W', 16.0, 1, 0x000000).unwrap();
            total += g.coverage.len();
        }
        total
    });
    assert!(hit_len > 0);
    assert_eq!(allocs, 0, "glyph_for_ref hit allocated {allocs} times");
}

#[test]
fn div255_and_blend_text_are_exhaustively_bit_exact() {
    for v in 0..=65_534u32 {
        assert_eq!(div255_u16(v), v / 255, "div255_u16 mismatch at {v}");
    }
    for v in 0..=1_044_352u32 {
        assert_eq!(div255_wide(v), v / 255, "div255_wide mismatch at {v}");
    }

    let colors = [
        (0x000000, 0xFFFFFF),
        (0xFFFFFF, 0x000000),
        (0x123456, 0xFEDCBA),
        (0xE5487A, 0x18181B),
        (0x7F7F7F, 0x808080),
        (0x00FF00, 0xFF00FF),
    ];
    let ks = [
        0,
        sex_font::gamma::DARK_CONTRAST,
        sex_font::gamma::LIGHT_CONTRAST,
        sex_font::gamma::NOIR_LIGHT_CONTRAST,
        -255,
    ];
    for &(fg_rgb, bg_rgb) in &colors {
        let dst = 0xFF00_0000 | bg_rgb;
        for &k in &ks {
            for alpha in 0..=255u8 {
                let c = Color::hex(fg_rgb).with_alpha(alpha);
                for cover in 0..=255u8 {
                    assert_eq!(
                        fast_blend_text(dst, c, cover, k),
                        ref_blend_text(dst, c, cover, k),
                        "fg={fg_rgb:#x} bg={bg_rgb:#x} k={k} a={alpha} cov={cover}",
                    );
                }
            }
        }
    }
}

#[test]
fn painter_text_matches_reference_under_clip_and_alpha() {
    let mut fonts = Fonts::new();
    let cases = [
        ("Weft bit-exact!", Color::hex(0x000000), 0xFFFFFFu32, false),
        ("Noir light ink", Color::hex(0xF5F5F7), 0x111114u32, false),
        ("Translucent", Color::hex(0xE5487A).with_alpha(128), 0x202028u32, false),
        ("Zero alpha", Color::hex(0x112233).with_alpha(0), 0xDDEEFFu32, false),
        ("مرحبا لا", Color::hex(0x000000), 0xFAFAFAu32, true),
    ];
    for (text, color, bg, rtl) in cases {
        let (w, h) = (180usize, 40usize);
        let mut actual = vec![0xFF00_0000 | bg; w * h];
        let mut expected = vec![0xFF00_0000 | bg; w * h];
        let mut p = Painter::new(&mut actual, w, h, 1.0);
        p.push_clip(Rect::new(6.0, 4.0, 140.0, 30.0));
        let adv_actual = p.text_dir(&mut fonts, Face::Sans, 16.0, 4.0, 24.0, text, color, rtl);

        let visual = weft::text::visual_line(text, rtl);
        let mut adv = Vec::new();
        fonts.advances_raw(Face::Sans, 16.0, &visual, &mut adv);
        let mut pen = 4.0f32;
        let base = 24i32;
        let ink = color.0 & 0xFF_FFFF;
        let k = sex_font::gamma::contrast_for(ink);
        for (ch, a) in visual.chars().zip(adv.iter()) {
            if pen > 146.0 {
                break;
            }
            if ch != ' ' && !Fonts::invisible(ch) && pen + a >= -10.0 {
                let (whole, phase) = Fonts::phase_of(pen);
                if let Some(g) = fonts.glyph_for_ref(Face::Sans, ch, 16.0, phase, ink) {
                    let gx = whole + g.left;
                    let gy = base - g.top;
                    for row in 0..g.h as i32 {
                        let y = gy + row;
                        if !(4..34).contains(&y) {
                            continue;
                        }
                        for col in 0..g.w as i32 {
                            let cover = g.coverage[row as usize * g.w + col as usize];
                            if cover == 0 {
                                continue;
                            }
                            let x = gx + col;
                            if !(6..146).contains(&x) {
                                continue;
                            }
                            let idx = y as usize * w + x as usize;
                            expected[idx] = ref_blend_text(expected[idx], color, cover, k);
                        }
                    }
                }
            }
            pen += a;
        }
        assert_eq!(adv_actual.to_bits(), (pen - 4.0).to_bits());
        assert_eq!(actual, expected, "pixel mismatch for {text:?}");
    }
}

#[test]
fn count_allocs_is_isolated_from_concurrent_threads_and_observes_local_allocs() {
    let stop = Arc::new(AtomicBool::new(false));
    let bg_iters = Arc::new(AtomicUsize::new(0));
    let bg_stop = Arc::clone(&stop);
    let bg_count = Arc::clone(&bg_iters);
    let noise = std::thread::spawn(move || {
        while !bg_stop.load(Ordering::Relaxed) {
            let mut buf = Vec::<u8>::with_capacity(64);
            buf.push(0xA5);
            black_box(&buf);
            bg_count.fetch_add(1, Ordering::Release);
        }
    });

    while bg_iters.load(Ordering::Acquire) < 64 {
        std::thread::yield_now();
    }

    let fonts = Fonts::new();
    let before = bg_iters.load(Ordering::Acquire);
    let ((w, fit_cut, observed_bg), allocs) = count_allocs(|| {
        loop {
            let w = fonts.measure(Face::Sans, 14.0, "Hello, Weft zero-alloc measurement!");
            let cut = fonts.fit(
                Face::Sans,
                14.0,
                "a much longer label that definitely truncates",
                80.0,
            );
            let done = bg_iters.load(Ordering::Acquire) - before;
            if done >= 256 {
                break (w, cut, done);
            }
            std::thread::yield_now();
        }
    });

    stop.store(true, Ordering::Release);
    noise.join().unwrap();

    assert!(w > 100.0);
    assert!(fit_cut.is_some());
    assert!(
        observed_bg >= 256,
        "expected concurrent noise thread to allocate during count_allocs, saw {observed_bg}"
    );
    assert_eq!(
        allocs, 0,
        "background thread noise contaminated count_allocs ({allocs} allocs during {observed_bg} bg iters)"
    );

    let (boxed, allocs) = count_allocs(|| {
        let b = black_box(Box::new(1u8));
        *b
    });
    assert_eq!(boxed, 1);
    assert!(
        allocs >= 1,
        "CountingAlloc must observe local Box::new(1u8) allocation, got {allocs}"
    );
}
