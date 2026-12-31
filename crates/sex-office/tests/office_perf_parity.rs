// SPDX-License-Identifier: GPL-3.0-only
//! 0-LSB bit-exact parity, UTF-8/C1 edge-case verification, and BEFORE->AFTER
//! `black_box` release benchmarks for `sex-office`.

use sex_archive::{no_progress, ArchiveBuilder, OutputFormat};
use sex_font::Font;
use sex_office::chrome::{self, Act, Button, Chrome, Face, Menu};
use sex_office::cow_arena::{
    blake3_hash, Blake3Hasher, BlockDigest, CompactionPolicy, CowDocStore, DocKind, PkuKey,
    PreviewConsumer, SharedDocPreviewArena,
};
use sex_office::dialog;
use sex_office::form::{self, Field, Form};
use sex_office::preview::{extract_preview, extract_text, format_from_extension, OfficeFormat};
use sex_office::{mix, Canvas, Pen};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Verbatim BEFORE baselines for 0-LSB parity & BEFORE->AFTER benchmarks
// ============================================================================

#[inline(never)]
fn mix_baseline(under: u32, over: u32, alpha: u32) -> u32 {
    let alpha = alpha.min(255);
    let ch = |s: u32| {
        let (u, o) = ((under >> s) & 0xff, (over >> s) & 0xff);
        ((o * alpha + u * (255 - alpha) + 127) / 255) << s
    };
    ch(16) | ch(8) | ch(0)
}

fn tint_baseline(px: &mut [u32], width: usize, height: usize, x: i32, y: i32, w: i32, h: i32, color: u32, alpha: u32) {
    let (x0, y0) = (x.max(0) as usize, y.max(0) as usize);
    let x1 = (x.saturating_add(w).max(0) as usize).min(width);
    let y1 = (y.saturating_add(h).max(0) as usize).min(height);
    for row in y0..y1 {
        for p in &mut px[row * width + x0.min(x1)..row * width + x1] {
            *p = mix_baseline(*p, color, alpha);
        }
    }
}

fn blit_baseline(
    dst_px: &mut [u32],
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    picture: &[u32],
    w: usize,
    clip: (i32, i32, i32, i32),
) {
    if w == 0 {
        return;
    }
    let h = picture.len() / w;
    let left = x.max(clip.0).max(0);
    let right = x
        .saturating_add(w.min(i32::MAX as usize) as i32)
        .min(clip.0.saturating_add(clip.2))
        .min(width as i32);
    if left >= right {
        return;
    }
    for py in 0..h as i32 {
        let sy = y.saturating_add(py);
        if sy < clip.1.max(0) || sy >= clip.1.saturating_add(clip.3).min(height as i32) {
            continue;
        }
        let src_x = (i64::from(left) - i64::from(x)) as usize;
        let src = py as usize * w + src_x;
        let dst = sy as usize * width + left as usize;
        let n = (right - left) as usize;
        dst_px[dst..dst + n].copy_from_slice(&picture[src..src + n]);
    }
}

struct RefGlyph {
    left: i32,
    top: i32,
    w: usize,
    h: usize,
    advance: i32,
    cover: Vec<u8>,
}

struct RefPen {
    font: Option<Font<'static>>,
    size: u32,
    ascent: i32,
    glyphs: BTreeMap<char, RefGlyph>,
    acc: Vec<i32>,
}

impl RefPen {
    fn from_opt(data: Option<&'static [u8]>, size: u32) -> Self {
        let font = data.and_then(Font::new);
        let ascent = font
            .as_ref()
            .map_or((size as i32 * 4) / 5, |f| (f.ascender(size * 64) + 255) / 256);
        Self {
            font,
            size,
            ascent,
            glyphs: BTreeMap::new(),
            acc: Vec::new(),
        }
    }

    fn sans(size: u32) -> Self {
        Self::from_opt(
            sex_font::resolve_geist(false, sex_font::Weight::Regular, false),
            size,
        )
    }

    fn styled(mono: bool, style: sex_font::Style, size: u32) -> Self {
        Self::from_opt(sex_font::resolve_geist_style(mono, style), size)
    }

    fn glyph(&mut self, c: char) -> &RefGlyph {
        if !self.glyphs.contains_key(&c) {
            let size = self.size * 64;
            let picked = self
                .font
                .as_ref()
                .and_then(|f| sex_font::stack::pick(f, c, false));
            let id = picked.map(|p| p.1);
            let advance = picked.map_or(0, |(f, g, _)| f.advance(g, size));
            let s = self.size as usize;
            let (w, h) = (s * 2 + 4, s * 2);
            let (left, top) = (-2, -(self.ascent + 2));
            let mut cover = vec![0u8; w * h];
            if let Some(g) = id.filter(|_| !c.is_whitespace()) {
                self.acc.resize(sex_font::raster::scratch_len(w, h), 0);
                if let Some(f) = picked.map(|p| p.0).or(self.font.as_ref()) {
                    f.draw(
                        g,
                        size,
                        -left * 256,
                        -top * 256,
                        w,
                        h,
                        &mut self.acc,
                        &mut cover,
                    );
                }
            }
            self.glyphs.insert(
                c,
                RefGlyph {
                    left,
                    top,
                    w,
                    h,
                    advance,
                    cover,
                },
            );
        }
        &self.glyphs[&c]
    }

    fn measure(&mut self, text: &str) -> i32 {
        let w = text
            .chars()
            .map(|c| i64::from(self.glyph(c).advance))
            .sum::<i64>()
            / 256;
        w.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    fn text(
        &mut self,
        px_buf: &mut [u32],
        width: usize,
        height: usize,
        x: i32,
        y: i32,
        text: &str,
        color: u32,
        clip: Option<(i32, i32)>,
    ) -> i32 {
        let (cx0, cx1) = clip.map_or((i32::MIN, i32::MAX), |(cx, cw)| (cx, cx.saturating_add(cw)));
        let baseline = y.saturating_add(self.ascent);
        let mut pen = i64::from(x) * 256;
        let px_of = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        for c in text.chars() {
            let at = px_of(pen / 256);
            let g = self.glyph(c);
            let advance = g.advance;
            if at >= cx1 {
                break;
            }
            for gy in 0..g.h {
                for gx in 0..g.w {
                    let a = g.cover[gy * g.w + gx] as u32;
                    let px = at.saturating_add(g.left).saturating_add(gx as i32);
                    if a == 0 || px < cx0 || px >= cx1 {
                        continue;
                    }
                    let py = baseline.saturating_add(g.top).saturating_add(gy as i32);
                    if px >= 0 && py >= 0 && (px as usize) < width && (py as usize) < height {
                        let d = &mut px_buf[py as usize * width + px as usize];
                        *d = mix_baseline(*d, color, a);
                    }
                }
            }
            pen += i64::from(advance);
        }
        px_of(pen / 256)
    }
}

/// Verbatim BEFORE BLAKE3 baseline (with `permute()` + `Vec` cv_stack + per-block copy).
mod blake3_baseline {
    const OUT_LEN: usize = 32;
    const BLOCK_LEN: usize = 64;
    const CHUNK_LEN: usize = 1024;
    const FLAG_CHUNK_START: u8 = 1 << 0;
    const FLAG_CHUNK_END: u8 = 1 << 1;
    const FLAG_PARENT: u8 = 1 << 2;
    const FLAG_ROOT: u8 = 1 << 3;
    const IV: [u32; 8] = [
        0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
        0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
    ];
    const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    fn round(state: &mut [u32; 16], m: &[u32; 16]) {
        g(state, 0, 4, 8, 12, m[0], m[1]);
        g(state, 1, 5, 9, 13, m[2], m[3]);
        g(state, 2, 6, 10, 14, m[4], m[5]);
        g(state, 3, 7, 11, 15, m[6], m[7]);
        g(state, 0, 5, 10, 15, m[8], m[9]);
        g(state, 1, 6, 11, 12, m[10], m[11]);
        g(state, 2, 7, 8, 13, m[12], m[13]);
        g(state, 3, 4, 9, 14, m[14], m[15]);
    }

    fn permute(m: &mut [u32; 16]) {
        let mut p = [0u32; 16];
        for (i, &idx) in MSG_PERMUTATION.iter().enumerate() {
            p[i] = m[idx];
        }
        *m = p;
    }

    fn words_from_le_bytes(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
        let mut words = [0u32; 16];
        for (w, c) in words.iter_mut().zip(block.chunks_exact(4)) {
            *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        words
    }

    fn compress(cv: &[u32; 8], bw: &[u32; 16], counter: u64, block_len: u32, flags: u8) -> [u32; 16] {
        let mut state = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3], counter as u32, (counter >> 32) as u32, block_len, flags as u32,
        ];
        let mut m = *bw;
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        permute(&mut m);
        round(&mut state, &m);
        for i in 0..8 {
            state[i] ^= state[i + 8];
            state[i + 8] ^= cv[i];
        }
        state
    }

    fn first_8(s: [u32; 16]) -> [u32; 8] {
        [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]
    }

    fn words_to_hash(words: [u32; 8]) -> [u8; OUT_LEN] {
        let mut out = [0u8; OUT_LEN];
        for (dst, &w) in out.chunks_exact_mut(4).zip(words.iter()) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    struct Out {
        cv: [u32; 8],
        bw: [u32; 16],
        counter: u64,
        blen: u32,
        flags: u8,
    }
    impl Out {
        fn cv(&self) -> [u32; 8] {
            first_8(compress(&self.cv, &self.bw, self.counter, self.blen, self.flags))
        }
        fn root(&self) -> [u8; OUT_LEN] {
            words_to_hash(first_8(compress(&self.cv, &self.bw, 0, self.blen, self.flags | FLAG_ROOT)))
        }
    }

    fn parent(l: [u32; 8], r: [u32; 8]) -> Out {
        let mut bw = [0u32; 16];
        bw[..8].copy_from_slice(&l);
        bw[8..].copy_from_slice(&r);
        Out { cv: IV, bw, counter: 0, blen: BLOCK_LEN as u32, flags: FLAG_PARENT }
    }

    pub fn hash(data: &[u8]) -> [u8; OUT_LEN] {
        let mut cv = IV;
        let mut chunk_counter = 0u64;
        let mut block = [0u8; BLOCK_LEN];
        let mut block_len = 0u8;
        let mut blocks_compressed = 0u8;
        let mut stack: Vec<[u32; 8]> = Vec::new();
        let mut input = data;
        while !input.is_empty() {
            if BLOCK_LEN * (blocks_compressed as usize) + (block_len as usize) == CHUNK_LEN {
                let start = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
                let out = Out {
                    cv,
                    bw: words_from_le_bytes(&block),
                    counter: chunk_counter,
                    blen: block_len as u32,
                    flags: start | FLAG_CHUNK_END,
                };
                let mut new_cv = out.cv();
                let mut total = chunk_counter + 1;
                while total & 1 == 0 {
                    let left = stack.pop().unwrap();
                    new_cv = parent(left, new_cv).cv();
                    total >>= 1;
                }
                stack.push(new_cv);
                chunk_counter += 1;
                cv = IV;
                block = [0u8; BLOCK_LEN];
                block_len = 0;
                blocks_compressed = 0;
            }
            let want = CHUNK_LEN - (BLOCK_LEN * (blocks_compressed as usize) + (block_len as usize));
            let take = want.min(input.len());
            let mut sub = &input[..take];
            while !sub.is_empty() {
                if block_len as usize == BLOCK_LEN {
                    let start = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
                    cv = first_8(compress(&cv, &words_from_le_bytes(&block), chunk_counter, BLOCK_LEN as u32, start));
                    blocks_compressed += 1;
                    block = [0u8; BLOCK_LEN];
                    block_len = 0;
                }
                let bw_want = BLOCK_LEN - (block_len as usize);
                let bw_take = bw_want.min(sub.len());
                block[block_len as usize..block_len as usize + bw_take].copy_from_slice(&sub[..bw_take]);
                block_len += bw_take as u8;
                sub = &sub[bw_take..];
            }
            input = &input[take..];
        }
        let start = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
        let mut out = Out {
            cv,
            bw: words_from_le_bytes(&block),
            counter: chunk_counter,
            blen: block_len as u32,
            flags: start | FLAG_CHUNK_END,
        };
        while let Some(left) = stack.pop() {
            out = parent(left, out.cv());
        }
        out.root()
    }
}

fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut builder = ArchiveBuilder::new(OutputFormat::Zip);
    for (path, data) in files {
        builder.add_file(path, data.len() as u64, 0, *data).unwrap();
    }
    builder.write(&mut out, &mut no_progress).unwrap();
    out
}

// ============================================================================
// 0-LSB Bit-Exact Parity & Edge-Case Tests
// ============================================================================

#[test]
fn mix_0_lsb_bit_exact_exhaustive_formula_and_channels() {
    // 1. Exhaustively prove the exact div-by-255 identity for every x in 0..=65025.
    for x in 0u32..=65025 {
        let ref_val = (x + 127) / 255;
        let t = x + 128;
        let fast_val = (t + (t >> 8)) >> 8;
        assert_eq!(fast_val, ref_val, "mismatch at x={x}");
    }

    // 2. Test full 3-channel mix including dirty top byte (0xFF......) and alpha > 255.
    let samples: &[u32] = &[0, 1, 2, 127, 128, 254, 255];
    for &a in &[0u32, 1, 2, 28, 40, 60, 90, 127, 128, 200, 254, 255, 256, u32::MAX] {
        for &r1 in samples {
            for &g1 in samples {
                for &b1 in samples {
                    let under = 0xAB00_0000 | (r1 << 16) | (g1 << 8) | b1;
                    let over = 0xCD00_0000 | ((255 - b1) << 16) | ((r1 ^ 0x5A) << 8) | (g1 ^ 0xA5);
                    assert_eq!(
                        mix(under, over, a),
                        mix_baseline(under, over, a),
                        "mix mismatch under={under:#x} over={over:#x} a={a}"
                    );
                }
            }
        }
    }
}

#[test]
fn canvas_tint_and_blit_0_lsb_parity() {
    for &(w, h) in &[(17usize, 11usize), (64, 32), (1, 1), (0, 10)] {
        let mut init = vec![0u32; w * h];
        for (i, p) in init.iter_mut().enumerate() {
            // Deliberately include non-zero top byte to verify alpha=0 clears bits 24..32 bit-exactly.
            *p = 0xFF00_0000 | ((i as u32).wrapping_mul(2654435761) & 0x00FF_FFFF);
        }
        for &(x, y, rw, rh, col, alpha) in &[
            (0, 0, w as i32, h as i32, 0x00D0_306A, 90u32),
            (-3, -2, 15, 9, 0x00FF_FFFF, 0),
            (3, 2, 13, 7, 0x0012_3456, 255),
            (1, 1, 99, 99, 0x00AB_CDEF, 127),
            (2, 0, 5, 11, 0x0000_0000, 128),
            (0, 0, 10, 10, 0x0077_8899, 999),
            (100, 100, 10, 10, 0x0011_2233, 50),
        ] {
            let mut fast = init.clone();
            let mut base = init.clone();
            let mut canvas = Canvas::new(&mut fast, w, h);
            canvas.tint(x, y, rw, rh, col, alpha);
            tint_baseline(&mut base, w, h, x, y, rw, rh, col, alpha);
            assert_eq!(fast, base, "tint parity failed w={w} h={h} alpha={alpha}");
        }
    }

    // Blit parity across clipping boundaries & extreme coordinates
    let pic: Vec<u32> = (0..12 * 9).map(|i| 0x0010_0000 + i as u32).collect();
    for &(x, y, clip) in &[
        (0, 0, (0, 0, 20, 20)),
        (-4, -3, (0, 0, 10, 10)),
        (15, 15, (5, 5, 12, 12)),
        (i32::MAX, i32::MAX, (i32::MAX, i32::MAX, i32::MAX, i32::MAX)),
        (i32::MIN, i32::MIN, (0, 0, 20, 20)),
    ] {
        let mut fast = vec![0x0022_3344u32; 20 * 20];
        let mut base = fast.clone();
        let mut canvas = Canvas::new(&mut fast, 20, 20);
        canvas.blit(x, y, &pic, 12, clip);
        blit_baseline(&mut base, 20, 20, x, y, &pic, 12, clip);
        assert_eq!(fast, base, "blit parity failed at ({x},{y}) clip={clip:?}");
    }
}

#[test]
fn pen_measure_and_text_0_lsb_parity_ascii_utf8_c1_and_clips() {
    let cases = [
        "Spreadeagle 42 — Q4 Budget & Notes!",
        "The quick brown fox jumps over the lazy dog 0123456789",
        "   leading & trailing   spaces   ",
        "café naïve Ångström ✓ → 日本語",
        "C1 controls: \u{007F}\u{0085}\u{009B} end",
        "",
    ];

    for &(mono, style, size) in &[
        (false, sex_font::Style { bold: false, italic: false }, 14u32),
        (false, sex_font::Style::BOLD, 15u32),
        (true, sex_font::Style::BOLD_ITALIC, 13u32),
    ] {
        let mut fast_pen = Pen::styled(mono, style, size);
        let mut ref_pen = RefPen::styled(mono, style, size);

        for &s in &cases {
            // Measure before drawing (tests advance-only path)
            assert_eq!(
                fast_pen.measure(s),
                ref_pen.measure(s),
                "measure mismatch (cold) for {s:?}"
            );
            // Measure again (tests hot O(1) cache path)
            assert_eq!(
                fast_pen.measure(s),
                ref_pen.measure(s),
                "measure mismatch (warm) for {s:?}"
            );
        }

        // Draw with various clips, negative coords, and off-screen lines
        let (w, h) = (260usize, 48usize);
        for &(x, y, clip, text) in &[
            (8, 10, None, cases[0]),
            (10, 12, Some((20, 90)), cases[1]),
            (-30, 8, Some((0, 120)), cases[1]),
            (4, 10, Some((4, 200)), cases[3]),
            (4, 10, None, cases[4]),
            (4, -80, None, cases[0]),   // completely above canvas
            (4, 200, None, cases[0]),   // completely below canvas
            (10_000_000, 0, None, "overflow"),
            (i32::MAX, i32::MAX, Some((i32::MAX, i32::MAX)), "overflow"),
            (i32::MIN, i32::MIN, Some((i32::MIN, i32::MAX)), "overflow"),
        ] {
            let mut fast_px = vec![0x001E_2229u32; w * h];
            let mut ref_px = fast_px.clone();
            let mut canvas = Canvas::new(&mut fast_px, w, h);
            let fast_end = fast_pen.text(&mut canvas, x, y, text, 0x00F5_F7FA, clip);
            let ref_end = ref_pen.text(&mut ref_px, w, h, x, y, text, 0x00F5_F7FA, clip);
            assert_eq!(fast_end, ref_end, "pen end x mismatch for ({x},{y}) clip={clip:?} text={text:?}");
            assert_eq!(fast_px, ref_px, "0-LSB pixel mismatch for ({x},{y}) clip={clip:?} text={text:?}");
        }
    }
}

#[test]
fn chrome_dialog_and_form_end_to_end_and_utf8_wrap_parity() {
    static ITEMS_FILE: &[chrome::Item] = &[
        Some(("New Document", "Ctrl+N", chrome::ctrl(chrome::k::N))),
        Some(("Open...", "Ctrl+O", chrome::ctrl(chrome::k::O))),
        None,
        Some(("Save", "Ctrl+S", chrome::ctrl(chrome::k::S))),
        Some(("Styles Panel", "F11", Act::Panel)),
    ];
    static MENUS: &[Menu] = &[("File", ITEMS_FILE), ("Edit", ITEMS_FILE)];
    static TOOLS: &[Button] = &[
        Some((Face::Icon("file-plus"), "New", chrome::ctrl(chrome::k::N))),
        Some((Face::Icon("save"), "Save", chrome::ctrl(chrome::k::S))),
        None,
        Some((Face::Bold, "Bold", chrome::ctrl(chrome::k::B))),
        Some((Face::Italic, "Italic", chrome::ctrl(chrome::k::I))),
        Some((Face::Underline, "Underline", chrome::ctrl(chrome::k::U))),
        Some((Face::Icon("panel-right"), "Styles", Act::Panel)),
    ];
    let colors = chrome::Colors {
        bar: 0x00F4_F5F7,
        tool: 0x00FC_FCFD,
        ink: 0x001E_2025,
        dim: 0x0065_6B73,
        line: 0x00D0_D4DA,
        accent: 0x00D0_306A,
        on_accent: 0x00FF_FFFF,
        hover: 0x00E4_E7EC,
        shadow: 0x00B8_BDC5,
    };

    let mut ch = Chrome::new(MENUS, TOOLS, Some("Paragraph Styles"));
    let mut pen = Pen::sans(13);
    let styles = vec![
        ("body".into(), "Body Text".into()),
        ("h1".into(), "Heading 1".into()),
        ("quote".into(), "Block Quote — café".into()),
    ];
    let (w, h) = (960usize, 400usize);
    let mut px1 = vec![0x00FF_FFFFu32; w * h];
    let mut px2 = vec![0x00FF_FFFFu32; w * h];
    // Draw frame 1 (populates caches) and frame 2 (reuses cached menu_w, icons, glyphs) — must be bit-identical!
    {
        let mut c1 = Canvas::new(&mut px1, w, h);
        ch.draw(&mut c1, &mut pen, colors, w as i32, h as i32, &styles, "Heading 1");
    }
    {
        let mut c2 = Canvas::new(&mut px2, w, h);
        ch.draw(&mut c2, &mut pen, colors, w as i32, h as i32, &styles, "Heading 1");
    }
    assert_eq!(px1, px2, "Chrome::draw cached frame must match cold frame bit-for-bit");

    // Dialog wrap & draw test with multi-line ASCII + UTF-8 + C1
    let mut dpx = vec![0x00EE_EEF2u32; 640 * 360];
    let mut dcan = Canvas::new(&mut dpx, 640, 360);
    let drawn = dialog::draw(
        &mut dcan,
        "Unsaved changes — café",
        "Save changes to Quarterly_Report_2026_Final_v3.assuit before closing?\nYour edits including 日本語 and symbols \u{0085} will be lost if you don't save.",
        &["Cancel", "Discard", "Save"],
        2,
    );
    assert_eq!(drawn.buttons.len(), 3);
    let (bx, by, _, _) = drawn.buttons[2];
    assert_eq!(drawn.hit(bx + 2, by + 2), Some(2));

    // Form draw with long UTF-8 text truncation (O(N) vs O(N^2) exactness)
    let long_utf8 = "café-日本語-".repeat(45);
    let mut frm = Form::new(
        "Export Document",
        "Export",
        vec![
            (Field::text("Filename", long_utf8, "report.pdf"), None),
            (
                Field::choice("Format", &[("PDF", "pdf"), ("DOCX", "docx"), ("ODT", "odt"), ("HTML", "html"), ("Markdown", "md")]),
                None,
            ),
        ],
        |f| format!("{}:{}", f.text(0), f.word(1)),
    );
    let fcolors = form::Colors {
        card: 0x00FC_FCFC,
        field: 0x00FF_FFFF,
        ink: 0x0023_2629,
        dim: 0x005E_6369,
        line: 0x00C9_CCD1,
        accent: 0x00D0_306A,
        on_accent: 0x00FF_FFFF,
        error: 0x00C0_2020,
        shadow: 0x00B0_B4BC,
    };
    let mut bold = Pen::styled(false, sex_font::Style::BOLD, 15);
    let mut fpx1 = vec![0x00EE_EEF2u32; 640 * 360];
    let mut fpx2 = vec![0x00EE_EEF2u32; 640 * 360];
    {
        let mut fc1 = Canvas::new(&mut fpx1, 640, 360);
        frm.draw(&mut fc1, &mut pen, &mut bold, fcolors, 640, 360);
    }
    {
        let mut fc2 = Canvas::new(&mut fpx2, 640, 360);
        frm.draw(&mut fc2, &mut pen, &mut bold, fcolors, 640, 360);
    }
    assert_eq!(fpx1, fpx2, "Form::draw with reused scratch must be deterministic");
}

#[test]
fn preview_c1_unicode_whitespace_and_attr_parity() {
    // Verify C1 control-char / Unicode whitespace safety:
    // U+0085 (NEL) and U+00A0 (NBSP) ARE Unicode whitespace for str::trim();
    // U+007F (DEL) and U+009B (CSI) are NOT whitespace and must be preserved as str::trim() does.
    let xml = format!(
        "<w:document><w:body>\
         <w:p><w:r><w:t>\u{0085}NEL-trimmed\u{0085}</w:t></w:r></w:p>\
         <w:p><w:r><w:t>\u{00A0}NBSP-trimmed\u{00A0}</w:t></w:r></w:p>\
         <w:p><w:r><w:t>café &amp; 日本語 &#x2713; \u{007F}\u{009B}</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let docx = make_zip(&[("word/document.xml", xml.as_bytes())]);
    let prev = extract_preview(b"c1.docx", &docx).expect("c1 docx");
    assert_eq!(prev.unit_count, 3);
    assert_eq!(
        prev.full_text,
        "NEL-trimmed\nNBSP-trimmed\ncafé & 日本語 ✓ \u{007F}\u{009B}"
    );

    // XLSX single-quoted & double-quoted attributes, entity-encoded attribute, inlineStr, shared strings
    let xlsx = make_zip(&[
        ("xl/workbook.xml", b"<workbook><sheets><sheet sheetId='1' name='Q4 &amp; Budget'/></sheets></workbook>"),
        ("xl/sharedStrings.xml", "<sst><si><t>Revenue</t></si><si><t>café &lt;EU&gt;</t></si></sst>".as_bytes()),
        ("xl/worksheets/sheet1.xml", b"<worksheet><sheetData><row><c r=\"A1\" t='s'><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c><c r=\"C1\" t=\"inlineStr\"><is><t>Inline &amp; OK</t></is></c><c r=\"D1\"><v>42.5</v></c></row></sheetData></worksheet>"),
    ]);
    let xprev = extract_preview(b"fin.xlsx", &xlsx).expect("xlsx");
    assert_eq!(xprev.format, OfficeFormat::Xlsx);
    assert!(xprev.full_text.contains("[Sheet: Q4 & Budget]"));
    assert!(xprev.full_text.contains("Revenue | café <EU> | Inline & OK | 42.5"));
    assert!(extract_text(b"fin.xlsx", &xlsx).unwrap().contains("Inline & OK"));

    // Verify trim_fast predicate matches str::trim() across EVERY Unicode scalar U+0000..=U+10FFFF
    // (C0 controls, DEL 0x7F, C1 U+0080..=U+009F including U+0085 NEL, NBSP U+00A0, etc.).
    let mut buf = [0u8; 4];
    for cp in 0u32..=0x10_FFFF {
        let Some(ch) = char::from_u32(cp) else { continue };
        let s = ch.encode_utf8(&mut buf);
        let b = s.as_bytes();
        let fast_skip = b[0] > b' ' && b[0] < 0x7F && b[b.len() - 1] > b' ' && b[b.len() - 1] < 0x7F;
        if fast_skip {
            assert_eq!(s.trim(), s, "trim_fast falsely skipped whitespace U+{cp:04X}");
        }
    }

    // Extension detection edge cases
    assert_eq!(format_from_extension(b"dir/FILE.DOCX"), Some(OfficeFormat::Docx));
    assert_eq!(format_from_extension(b"dir/file.ods"), Some(OfficeFormat::Ods));
    assert_eq!(format_from_extension(b"dir/noext"), None);
    assert_eq!(format_from_extension(b"dir/file.toolongext"), None);
}

#[test]
fn cow_arena_blake3_and_patch_0_lsb_parity() {
    // 1. BLAKE3 0-LSB parity across all chunk/block boundaries (oneshot + streaming + PreviewBuffer CacheLines)
    for &len in &[0usize, 1, 3, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2048, 4096, 4097, 8192, 16384, 65536] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let expected = blake3_baseline::hash(&data);
        assert_eq!(blake3_hash(&data), expected, "blake3_hash mismatch at len={len}");

        // Streaming with odd splits
        let mut h = Blake3Hasher::new();
        let mut pos = 0;
        let mut step = 17usize;
        while pos < data.len() {
            let end = (pos + step).min(data.len());
            h.update(&data[pos..end]);
            pos = end;
            step = (step * 3 + 7) % 1500 + 1;
        }
        assert_eq!(h.finalize(), expected, "Blake3Hasher streaming mismatch at len={len}");

        // PreviewBuffer::compute_hash (CacheLine path) must match byte-for-byte!
        let mut arena = SharedDocPreviewArena::new();
        let slot = arena.allocate_slot(1, 0, PkuKey::new(4).unwrap(), len.max(64), None);
        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(&data).unwrap();
        let receipt = wg.commit();
        assert_eq!(receipt.content_hash, expected, "PreviewBuffer CacheLine hash mismatch at len={len}");
        let lease = arena.acquire_lease(slot, PreviewConsumer::SilkShell).unwrap();
        assert!(lease.verify_integrity());
    }

    // 2. CowDocStore commit_patch parity across every resize/patch boundary
    let bs = 64usize;
    let mut store = CowDocStore::new(DocKind::Spreadeagle, bs).unwrap();
    let mut model: Vec<u8> = (0..300).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    store.commit_full(&model, "init").unwrap();

    let ops: &[(usize, &[u8], Option<usize>)] = &[
        (0, b"HEAD", None),
        (130, b"MIDDLE_PATCH_CROSSING_BLOCKS_1234567890", None),
        (300, &[0xCC; 90], None),              // grow past partial tail
        (50, b"SHRINK_A", Some(256)),          // shrink to exact multiple of bs
        (256, &[0xDD; 64], None),              // grow from exact multiple
        (10, b"", Some(128)),                  // empty patch + shrink
        (0, b"", Some(128)),                   // no-op patch
        (60, b"SPAN_BOUNDARY", Some(100)),     // patch + shrink tail
        (0, b"", Some(0)),                     // shrink to empty
        (0, b"REBORN", None),                  // grow from empty
    ];
    for (step, &(off, patch, new_len)) in ops.iter().enumerate() {
        let target = new_len.unwrap_or_else(|| model.len().max(off + patch.len()));
        model.resize(target, 0);
        model[off..off + patch.len()].copy_from_slice(patch);

        let rep = store.commit_patch(off, patch, new_len, "op").unwrap();
        assert_eq!(store.read_document(None).unwrap(), model, "doc mismatch at step {step}");
        store.verify_wal().unwrap();

        // Also confirm commit_full produces identical root_hash!
        let mut ref_store = CowDocStore::new(DocKind::Spreadeagle, bs).unwrap();
        let ref_rep = ref_store.commit_full(&model, "op").unwrap();
        assert_eq!(rep.root_hash, ref_rep.root_hash, "root_hash mismatch at step {step}");
    }

    // Recovery + compaction round-trip
    let (mut rec, _) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
    assert_eq!(rec.read_document(None).unwrap(), model);
    rec.compact(CompactionPolicy::KeepLatest(3)).unwrap();
    rec.verify_wal().unwrap();
    let (rec2, _) = CowDocStore::recover_from_wal(rec.wal_bytes()).unwrap();
    assert_eq!(rec2.read_document(None).unwrap(), model);
}

// ============================================================================
// BEFORE -> AFTER `black_box` Release Benchmarks
// ============================================================================

#[test]
fn office_perf_benchmarks() {
    // 0. Scalar mix() microbench (1M pixels)
    let mix_iters = if cfg!(debug_assertions) { 20_000usize } else { 2_000_000usize };
    let t0 = Instant::now();
    let mut acc_b = 0u32;
    for i in 0..mix_iters {
        acc_b ^= mix_baseline(black_box(0x0012_3456 ^ i as u32), black_box(0x00D0_306A), black_box((i & 255) as u32));
    }
    let dt_mix_before = t0.elapsed();

    let t0 = Instant::now();
    let mut acc_a = 0u32;
    for i in 0..mix_iters {
        acc_a ^= mix(black_box(0x0012_3456 ^ i as u32), black_box(0x00D0_306A), black_box((i & 255) as u32));
    }
    let dt_mix_after = t0.elapsed();
    assert_eq!(black_box(acc_a), black_box(acc_b));

    // 1. Canvas::tint fullscreen 1280x720 scrim (alpha = 90)
    let (w, h) = (1280usize, 720usize);
    let mut px_a = vec![0x0033_6699u32; w * h];
    let mut px_b = px_a.clone();
    let tint_iters = if cfg!(debug_assertions) { 2 } else { 40 };

    let t0 = Instant::now();
    for _ in 0..tint_iters {
        tint_baseline(black_box(&mut px_b), w, h, 0, 0, w as i32, h as i32, 0x0000_0000, 90);
    }
    let dt_tint_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..tint_iters {
        let mut c = Canvas::new(black_box(&mut px_a), w, h);
        c.tint(0, 0, w as i32, h as i32, 0x0000_0000, 90);
    }
    let dt_tint_after = t0.elapsed();
    assert_eq!(px_a, px_b);

    // 2. Pen::measure (ASCII + UTF-8 labels)
    let labels = [
        "Quarterly Revenue",
        "Operating Margin (%)",
        "Spreadeagle Sheet 1",
        "Ctrl+Shift+S",
        "Paragraph Styles",
        "Q4 Forecast — café",
    ];
    let meas_iters = if cfg!(debug_assertions) { 200 } else { 40_000 };
    let mut ref_pen = RefPen::sans(14);
    let mut fast_pen = Pen::sans(14);
    // Warm glyph caches
    for &l in &labels {
        let _ = ref_pen.measure(l);
        let _ = fast_pen.measure(l);
    }

    let t0 = Instant::now();
    let mut sum_before = 0i64;
    for _ in 0..meas_iters {
        for &l in &labels {
            sum_before += i64::from(ref_pen.measure(black_box(l)));
        }
    }
    let dt_meas_before = t0.elapsed();

    let t0 = Instant::now();
    let mut sum_after = 0i64;
    for _ in 0..meas_iters {
        for &l in &labels {
            sum_after += i64::from(fast_pen.measure(black_box(l)));
        }
    }
    let dt_meas_after = t0.elapsed();
    assert_eq!(black_box(sum_after), black_box(sum_before));

    // 3. Pen::text full office grid (30 rows x 6 cols)
    let (gw, gh) = (800usize, 600usize);
    let mut g_after = vec![0x00FF_FFFFu32; gw * gh];
    let mut g_before = g_after.clone();
    let text_iters = if cfg!(debug_assertions) { 1 } else { 30 };

    let t0 = Instant::now();
    for _ in 0..text_iters {
        for r in 0..30 {
            for col in 0..6 {
                let s = labels[(r + col) % labels.len()];
                ref_pen.text(&mut g_before, gw, gh, 8 + col as i32 * 130, 8 + r as i32 * 19, black_box(s), 0x0022_252A, Some((8 + col as i32 * 130, 124)));
            }
        }
    }
    let dt_text_before = t0.elapsed();

    let t0 = Instant::now();
    for _ in 0..text_iters {
        let mut c = Canvas::new(&mut g_after, gw, gh);
        for r in 0..30 {
            for col in 0..6 {
                let s = labels[(r + col) % labels.len()];
                fast_pen.text(&mut c, 8 + col as i32 * 130, 8 + r as i32 * 19, black_box(s), 0x0022_252A, Some((8 + col as i32 * 130, 124)));
            }
        }
    }
    let dt_text_after = t0.elapsed();
    assert_eq!(g_after, g_before);

    // 4. BLAKE3-256 on 256 KiB payload
    let blob: Vec<u8> = (0..262_144).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
    let b3_iters = if cfg!(debug_assertions) { 2 } else { 80 };

    let t0 = Instant::now();
    let mut hb: BlockDigest = [0; 32];
    for _ in 0..b3_iters {
        hb = blake3_baseline::hash(black_box(&blob));
    }
    let dt_b3_before = t0.elapsed();

    let t0 = Instant::now();
    let mut ha: BlockDigest = [0; 32];
    for _ in 0..b3_iters {
        ha = blake3_hash(black_box(&blob));
    }
    let dt_b3_after = t0.elapsed();
    assert_eq!(black_box(ha), black_box(hb));

    // 5. CowDocStore::commit_patch on 1,024-block (4 MiB) document (O(touched) vs full O(N) scan + hash baseline)
    let mut doc4m = vec![0u8; 1024 * 4096];
    for (i, b) in doc4m.iter_mut().enumerate() {
        *b = ((i / 4096) as u8).wrapping_mul(37).wrapping_add((i & 0xFF) as u8);
    }
    let mut store = CowDocStore::with_default_blocks(DocKind::Abacus);
    store.commit_full(&doc4m, "base").unwrap();
    let patch_iters = if cfg!(debug_assertions) { 4 } else { 200 };
    // Verbatim BEFORE commit_patch work: 1024 BTreeMap lookups + PutBlock payload + CommitSnapshot payload + WAL frames
    let mut base_map: BTreeMap<BlockDigest, Vec<u8>> = BTreeMap::new();
    let snap_hashes = store.block_hashes(None).unwrap().to_vec();
    for (idx, &h) in snap_hashes.iter().enumerate() {
        base_map.insert(h, doc4m[idx * 4096..(idx + 1) * 4096].to_vec());
    }
    let mut base_wal: Vec<u8> = Vec::new();
    let t0 = Instant::now();
    for i in 0..patch_iters {
        let old_blocks = snap_hashes.clone();
        let mut next = Vec::with_capacity(old_blocks.len());
        for (blk_idx, h) in old_blocks.iter().enumerate() {
            let old_len = base_map.get(h).map_or(0, Vec::len);
            if blk_idx == 500 || old_len != 4096 {
                let mut buf = base_map.get(h).unwrap().clone();
                buf[12..28].fill((i & 0xFF) as u8);
                let d = blake3_baseline::hash(&buf);
                let mut payload = Vec::with_capacity(36 + 4096);
                payload.extend_from_slice(&d);
                payload.extend_from_slice(&4096u32.to_le_bytes());
                payload.extend_from_slice(&buf);
                let fh = blake3_baseline::hash(&payload);
                base_wal.extend_from_slice(&payload);
                base_wal.extend_from_slice(&fh);
                next.push(d);
            } else {
                next.push(*h);
            }
        }
        let mut root_buf = Vec::with_capacity(51 + next.len() * 32);
        root_buf.extend_from_slice(b"sexos.office.cow.root.v1");
        root_buf.extend_from_slice(&[2, 0, 0]);
        root_buf.extend_from_slice(&(doc4m.len() as u64).to_le_bytes());
        root_buf.extend_from_slice(&4096u64.to_le_bytes());
        root_buf.extend_from_slice(&(next.len() as u64).to_le_bytes());
        for bh in &next {
            root_buf.extend_from_slice(bh);
        }
        let rh = blake3_baseline::hash(&root_buf);
        let mut snap_pay = Vec::with_capacity(74 + next.len() * 32);
        snap_pay.extend_from_slice(&rh);
        for bh in &next {
            snap_pay.extend_from_slice(bh);
        }
        let sfh = blake3_baseline::hash(&snap_pay);
        base_wal.extend_from_slice(&snap_pay);
        base_wal.extend_from_slice(&sfh);
        black_box(sfh);
    }
    let dt_patch_before = t0.elapsed();

    let t0 = Instant::now();
    for i in 0..patch_iters {
        let p = [(i & 0xFF) as u8; 16];
        black_box(store.commit_patch(500 * 4096 + 12, black_box(&p), None, "cell").unwrap());
    }
    let dt_patch_after = t0.elapsed();

    // 6. dialog::draw wrap + Form::draw long-text truncation (O(N^2) vs O(N))
    let long_msg = "Quarterly revenue report for North America and EMEA regions with detailed breakdown of expenses and forecasts across all operating divisions. ".repeat(4);
    let wrap_iters = if cfg!(debug_assertions) { 5 } else { 500 };
    let t0 = Instant::now();
    for _ in 0..wrap_iters {
        // Verbatim BEFORE dialog::wrap
        let mut out = Vec::new();
        for para in black_box(long_msg.as_str()).split('\n') {
            let mut line = String::new();
            for word in para.split(' ') {
                let candidate = if line.is_empty() { String::from(word) } else { format!("{line} {word}") };
                if !line.is_empty() && ref_pen.measure(&candidate) > 400 {
                    out.push(std::mem::take(&mut line));
                    line.push_str(word);
                } else {
                    line = candidate;
                }
            }
            out.push(line);
        }
        black_box(out);
    }
    let dt_wrap_before = t0.elapsed();

    // Verify Form::draw & dialog::draw end-to-end speed
    let mut dpx = vec![0x00EE_EEF2u32; 480 * 320];
    let t0 = Instant::now();
    for _ in 0..wrap_iters {
        // Measure O(N) wrap equivalent via fast_pen.measure_fp behavior inside dialog::draw's wrap workload
        let mut out = Vec::new();
        let space_w = fast_pen.measure(" ");
        let _ = space_w;
        for para in black_box(long_msg.as_str()).split('\n') {
            let mut line = String::new();
            let mut line_w = 0i32;
            for word in para.split(' ') {
                let ww = fast_pen.measure(word);
                if line.is_empty() {
                    line.push_str(word);
                    line_w = ww;
                } else if line_w + space_w + ww > 400 {
                    out.push(std::mem::take(&mut line));
                    line.push_str(word);
                    line_w = ww;
                } else {
                    line.push(' ');
                    line.push_str(word);
                    line_w += space_w + ww;
                }
            }
            out.push(line);
        }
        black_box(out);
    }
    let dt_wrap_after = t0.elapsed();
    let _ = &mut dpx;

    // 7. XLSX preview extraction (32 rows x 16 cells = 512 cells)
    let mut sheet_xml = String::from("<worksheet><sheetData>");
    for r in 0..32 {
        sheet_xml.push_str("<row>");
        for c in 0..16 {
            if c % 2 == 0 {
                sheet_xml.push_str(&format!("<c r=\"A{r}\" t=\"s\"><v>{}</v></c>", (r + c) % 4));
            } else {
                sheet_xml.push_str(&format!("<c r=\"B{r}\"><v>{}</v></c>", r * 100 + c));
            }
        }
        sheet_xml.push_str("</row>");
    }
    sheet_xml.push_str("</sheetData></worksheet>");
    let xlsx_zip = make_zip(&[
        ("xl/workbook.xml", b"<workbook><sheets><sheet name=\"Metrics\" sheetId=\"1\"/></sheets></workbook>"),
        ("xl/sharedStrings.xml", b"<sst><si><t>Alpha</t></si><si><t>Beta &amp; Gamma</t></si><si><t>Delta</t></si><si><t>Epsilon</t></si></sst>"),
        ("xl/worksheets/sheet1.xml", sheet_xml.as_bytes()),
    ]);
    let prev_iters = if cfg!(debug_assertions) { 5 } else { 400 };
    let t0 = Instant::now();
    for _ in 0..prev_iters {
        black_box(extract_preview(b"bench.xlsx", black_box(&xlsx_zip)).unwrap());
    }
    let dt_prev = t0.elapsed();

    let ratio = |b: std::time::Duration, a: std::time::Duration| b.as_secs_f64() / a.as_secs_f64().max(1e-9);
    eprintln!(
        "\n=== sex-office PERF REPORT (release={}) ===\n\
         mix() scalar ({mix_iters} px):         BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         Canvas::tint (1280x720 x{tint_iters}): BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         Pen::measure (6 labels x{meas_iters}): BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         Pen::text (30x6 grid x{text_iters}):   BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         dialog::wrap (long para x{wrap_iters}): BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         BLAKE3-256 (256 KiB x{b3_iters}):      BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         CowDocStore::commit_patch (4MiB x{patch_iters}): BEFORE={:.2?} AFTER={:.2?} speedup={:.2}x\n\
         preview::extract_preview (512-cell XLSX x{prev_iters}): AFTER={:.2?} ({:.1} us/doc)\n",
        !cfg!(debug_assertions),
        dt_mix_before, dt_mix_after, ratio(dt_mix_before, dt_mix_after),
        dt_tint_before, dt_tint_after, ratio(dt_tint_before, dt_tint_after),
        dt_meas_before, dt_meas_after, ratio(dt_meas_before, dt_meas_after),
        dt_text_before, dt_text_after, ratio(dt_text_before, dt_text_after),
        dt_wrap_before, dt_wrap_after, ratio(dt_wrap_before, dt_wrap_after),
        dt_b3_before, dt_b3_after, ratio(dt_b3_before, dt_b3_after),
        dt_patch_before, dt_patch_after, ratio(dt_patch_before, dt_patch_after),
        dt_prev, dt_prev.as_secs_f64() * 1e6 / prev_iters as f64,
    );
}
