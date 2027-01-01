// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end 0-LSB pixel parity, steady-state zero-allocation proofs, cache rotation
//! verification, and `--release` `black_box` benchmarks for `sex_app::text_field`.

use std::hint::black_box;
use std::time::Instant;

use sex_app::text_field::{RichTextInput, TextFieldPalette, TextFieldRect, TextMode};
use sex_font::gamma::blend;
use sex_font::raster::{scratch_len, FX};
use sex_font::{Font, Render, Synthetic};
use sex_textedit::editor::{Key as EditorKey, Modifiers};
use sex_theme::candy_ui::{fill_rounded_rect, mix_rgb, CandyPalette};

// ---- Const-init thread-local CountingAlloc (when sex-app's guest heap is off) ----

#[cfg(not(feature = "heap"))]
mod alloc_track {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingAlloc;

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
            Self {
                prev_tracking,
                prev_allocs,
            }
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

    pub fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let guard = TrackingGuard::enter();
        let out = f();
        let n = guard.finish();
        (out, n)
    }
}

// ---- Pre-optimization reference renderer (0-LSB oracle) --------------------

fn ref_point_in_rounded_rect(px: i32, py: i32, w: i32, h: i32, r: i32) -> bool {
    if px < 0 || py < 0 || px >= w || py >= h {
        return false;
    }
    if r <= 0 {
        return true;
    }
    let cx = if px < r {
        r - px - 1
    } else if px >= w - r {
        px - (w - r)
    } else {
        return true;
    };
    let cy = if py < r {
        r - py - 1
    } else if py >= h - r {
        py - (h - r)
    } else {
        return true;
    };
    cx * cx + cy * cy <= r * r
}

fn ref_fill_rect_clipped(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    color: u32,
) {
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(bw as i32);
    let y1 = (y + h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let col = color & 0x00FF_FFFF;
    for py in y0..y1 {
        let row = py as usize * bw;
        for px in x0..x1 {
            buf[row + px as usize] = col;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_fill_rounded_rect_alpha(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    color: u32,
    alpha: u8,
) {
    if alpha >= 250 {
        fill_rounded_rect(buf, bw, bh, x, y, w, h, radius, color);
        return;
    }
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(bw as i32);
    let y1 = (y + h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let r = radius.clamp(0, w.min(h) / 2);
    let col = color & 0x00FF_FFFF;
    for py in y0..y1 {
        let row = py as usize * bw;
        for px in x0..x1 {
            if ref_point_in_rounded_rect(px - x, py - y, w, h, r) {
                let idx = row + px as usize;
                buf[idx] = mix_rgb(buf[idx], col, alpha);
            }
        }
    }
}

fn ref_draw_rounded_outline(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    rect: TextFieldRect,
    radius: i32,
    color: u32,
) {
    let x0 = rect.x.max(0);
    let y0 = rect.y.max(0);
    let x1 = (rect.x + rect.w).min(bw as i32);
    let y1 = (rect.y + rect.h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let r = radius.clamp(0, rect.w.min(rect.h) / 2);
    let col = color & 0x00FF_FFFF;
    for py in y0..y1 {
        let ry = py - rect.y;
        let row = py as usize * bw;
        for px in x0..x1 {
            let rx = px - rect.x;
            if ref_point_in_rounded_rect(rx, ry, rect.w, rect.h, r)
                && !ref_point_in_rounded_rect(rx - 1, ry - 1, rect.w - 2, rect.h - 2, (r - 1).max(0))
            {
                buf[row + px as usize] = col;
            }
        }
    }
}

fn ref_draw_wavy_underline(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x0: i32,
    x1: i32,
    y_base: i32,
    color: u32,
) {
    let col = color & 0x00FF_FFFF;
    for px in x0.max(0)..x1.min(bw as i32) {
        let phase = (px - x0) % 4;
        let dy = match phase {
            0 => 0,
            1 => -1,
            2 => 0,
            _ => 1,
        };
        let py = y_base + dy;
        if py >= 0 && py < bh as i32 {
            let idx = py as usize * bw + px as usize;
            if idx < buf.len() {
                buf[idx] = col;
            }
        }
        let py2 = py + 1;
        if py2 >= 0 && py2 < bh as i32 {
            let idx = py2 as usize * bw + px as usize;
            if idx < buf.len() {
                buf[idx] = mix_rgb(buf[idx], col, 140);
            }
        }
    }
}

struct RefRenderer {
    scroll_x: i32,
    acc: Vec<i32>,
    glyph: Vec<u8>,
}

impl RefRenderer {
    fn new() -> Self {
        Self {
            scroll_x: 0,
            acc: Vec::new(),
            glyph: Vec::new(),
        }
    }

    fn active_font(mode: TextMode) -> Option<Font<'static>> {
        if mode == TextMode::Code || mode == TextMode::Terminal {
            sex_font::resolve_font(true, sex_font::Weight::Regular, false)
                .or_else(|| sex_font::resolve_font(false, sex_font::Weight::Regular, false))
        } else {
            sex_font::resolve_font(false, sex_font::Weight::Regular, false)
        }
    }

    fn line_height_px(mode: TextMode, font_px: i32) -> i32 {
        let px_size = font_px.max(10);
        let Some(font) = Self::active_font(mode) else {
            return px_size + 4;
        };
        let size = (px_size as u32) * 64;
        ((font.ascender(size) - font.descender(size)) / FX + 2).max(px_size)
    }

    fn measure_prefix_px(mode: TextMode, font_px: i32, text: &str, byte_end: usize) -> i32 {
        let Some(font) = Self::active_font(mode) else {
            return 0;
        };
        let size = (font_px.max(10) as u32) * 64;
        let mut pen = 0i32;
        let mut prev = None;
        for ch in text[..byte_end.min(text.len())].chars() {
            let Some((gf, id, gn)) = sex_font::stack::pick(&font, ch, false) else {
                pen += (font_px / 2) * FX;
                prev = None;
                continue;
            };
            if let Some(p) = prev {
                pen += if gn == 0 { gf.kerning(p, id, size) } else { 0 };
            }
            pen += gf.advance(id, size);
            prev = (gn == 0).then_some(id);
        }
        pen / FX
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_span(
        &mut self,
        mode: TextMode,
        font_px: i32,
        buf: &mut [u32],
        bw: usize,
        bh: usize,
        x: i32,
        y: i32,
        clip_x0: i32,
        clip_x1: i32,
        text: &str,
        color: u32,
    ) {
        let mono = mode == TextMode::Code || mode == TextMode::Terminal;
        let Some(font) = sex_font::resolve_font(mono, sex_font::Weight::Regular, false) else {
            return;
        };
        let px_size = font_px.max(10) as usize;
        let size = (px_size * 64) as u32;
        let asc = font.ascender(size);
        let line_h = ((font.ascender(size) - font.descender(size)) / FX + 2).max(px_size as i32) as usize;
        let fg = color & 0x00FF_FFFF;
        let render = Render::ui_for(fg);
        let pad = 2usize;
        let mut pen = x * FX;
        let mut prev = None;

        for ch in text.chars() {
            if pen / FX >= clip_x1 {
                break;
            }
            let Some((gf, id, gn)) = sex_font::stack::pick(&font, ch, false) else {
                pen += (font_px / 2) * FX;
                prev = None;
                continue;
            };
            if let Some(p) = prev {
                pen += if gn == 0 { gf.kerning(p, id, size) } else { 0 };
            }
            let adv = gf.advance(id, size);
            let gx0 = (pen / FX) - pad as i32;
            let gw = ((adv / FX).max(0) as usize + 2 * pad + 2).min(64);
            if gx0 + gw as i32 >= clip_x0 && gw > 0 && line_h > 0 && line_h <= 64 {
                let slen = scratch_len(gw, line_h);
                if self.acc.len() < slen {
                    self.acc.resize(slen, 0);
                }
                if self.glyph.len() < gw * line_h {
                    self.glyph.resize(gw * line_h, 0);
                }
                self.glyph[..gw * line_h].fill(0);
                let sub = pen - (pen / FX) * FX + pad as i32 * FX;
                gf.draw_rendered(
                    id,
                    size,
                    sub,
                    asc + FX,
                    gw,
                    line_h,
                    &mut self.acc[..slen],
                    &mut self.glyph[..gw * line_h],
                    Synthetic::NONE,
                    render,
                );
                for row in 0..line_h {
                    let py = y + row as i32;
                    if py < 0 || py >= bh as i32 {
                        continue;
                    }
                    let row_off = py as usize * bw;
                    for col in 0..gw {
                        let px = gx0 + col as i32;
                        if px < clip_x0 || px >= clip_x1 || px < 0 || px >= bw as i32 {
                            continue;
                        }
                        let a = self.glyph[row * gw + col];
                        if a == 0 {
                            continue;
                        }
                        let idx = row_off + px as usize;
                        if idx < buf.len() {
                            buf[idx] = blend(fg, buf[idx], a);
                        }
                    }
                }
            }
            pen += adv;
            prev = (gn == 0).then_some(id);
        }
    }

    fn render(
        &mut self,
        field: &RichTextInput,
        buf: &mut [u32],
        bw: usize,
        bh: usize,
        rect: TextFieldRect,
        focused: bool,
        pal: &TextFieldPalette,
    ) {
        fill_rounded_rect(buf, bw, bh, rect.x, rect.y, rect.w, rect.h, field.radius, pal.bg);
        let rim = if focused { pal.border_focus } else { pal.border };
        ref_draw_rounded_outline(buf, bw, bh, rect, field.radius, rim);

        let text_x = rect.x + field.padding_x;
        let max_inner_w = (rect.w - field.padding_x * 2).max(8);
        let clip_x0 = text_x;
        let clip_x1 = text_x + max_inner_w;

        let mode = field.editor.mode;
        let disp: String = if mode == TextMode::Password {
            field.editor.text_str().chars().map(|_| '•').collect()
        } else {
            String::from(field.editor.text_str())
        };
        let line_h = Self::line_height_px(mode, field.font_px);
        let text_y = rect.y + ((rect.h - line_h) / 2).max(2);

        if disp.is_empty() {
            self.scroll_x = 0;
            if !field.placeholder.is_empty() {
                let ph = field.placeholder.clone();
                self.draw_text_span(mode, field.font_px, buf, bw, bh, text_x, text_y, clip_x0, clip_x1, &ph, pal.placeholder);
            }
            if focused {
                ref_fill_rect_clipped(buf, bw, bh, text_x, text_y, 2, line_h.max(12), pal.caret);
            }
            return;
        }

        let cursor_byte = if mode == TextMode::Password {
            disp.char_indices()
                .nth(
                    field.editor.text_str()[..field.editor.doc.cursor.min(field.editor.doc.len())]
                        .chars()
                        .count(),
                )
                .map_or(disp.len(), |(i, _)| i)
        } else {
            field.editor.doc.cursor.min(disp.len())
        };
        let caret_rel = Self::measure_prefix_px(mode, field.font_px, &disp, cursor_byte);
        if !mode.is_multiline() {
            if caret_rel - self.scroll_x > max_inner_w - 6 {
                self.scroll_x = caret_rel - (max_inner_w - 6);
            }
            if caret_rel - self.scroll_x < 0 {
                self.scroll_x = caret_rel;
            }
            self.scroll_x = self.scroll_x.max(0);
        } else {
            self.scroll_x = 0;
        }

        let draw_x = text_x - self.scroll_x;

        if let Some((a, b)) = field.editor.doc.selection() {
            let (da, db) = if mode == TextMode::Password {
                let ca = field.editor.text_str()[..a].chars().count();
                let cb = field.editor.text_str()[..b].chars().count();
                let ba = disp.char_indices().nth(ca).map_or(disp.len(), |(i, _)| i);
                let bb = disp.char_indices().nth(cb).map_or(disp.len(), |(i, _)| i);
                (ba, bb)
            } else {
                (a.min(disp.len()), b.min(disp.len()))
            };
            let x0 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, da)).max(clip_x0);
            let x1 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, db)).min(clip_x1);
            if x1 > x0 {
                ref_fill_rect_clipped(buf, bw, bh, x0, text_y - 1, x1 - x0, line_h + 2, pal.selection);
            }
        }

        self.draw_text_span(mode, field.font_px, buf, bw, bh, draw_x, text_y, clip_x0, clip_x1, &disp, pal.text);

        if focused {
            if let Some(ghost) = field.editor.ghost_suffix().map(String::from) {
                let gx = draw_x + caret_rel;
                if gx < clip_x1 - 4 {
                    self.draw_text_span(mode, field.font_px, buf, bw, bh, gx, text_y, clip_x0, clip_x1, &ghost, pal.ghost_text);
                }
            }
        }

        if field.editor.spellcheck_active() {
            let spans = field.editor.misspelled_spans().to_vec();
            let uy = text_y + line_h - 1;
            for sp in spans {
                if sp.end <= disp.len() && sp.start < sp.end {
                    let x0 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, sp.start)).max(clip_x0);
                    let x1 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, sp.end)).min(clip_x1);
                    if x1 > x0 + 2 {
                        ref_draw_wavy_underline(buf, bw, bh, x0, x1, uy, pal.spell_underline);
                    }
                }
            }
        }

        if let Some((a, b)) = field.editor.autocorrect_underline() {
            if b <= disp.len() && a < b {
                let x0 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, a)).max(clip_x0);
                let x1 = (draw_x + Self::measure_prefix_px(mode, field.font_px, &disp, b)).min(clip_x1);
                if x1 > x0 + 2 {
                    let uy = text_y + line_h - 1;
                    ref_fill_rect_clipped(buf, bw, bh, x0, uy, x1 - x0, 2, pal.autocorrect_underline);
                }
            }
        }

        if focused {
            let cx = draw_x + caret_rel;
            if cx >= clip_x0 - 1 && cx <= clip_x1 {
                ref_fill_rect_clipped(buf, bw, bh, cx, text_y, 2, line_h.max(12), pal.caret);
            }
        }
    }

    fn render_context_menu(
        &mut self,
        field: &RichTextInput,
        buf: &mut [u32],
        bw: usize,
        bh: usize,
        pal: &TextFieldPalette,
    ) {
        let Some(menu) = field.editor.context_menu.clone() else {
            return;
        };
        let menu_w = 216i32;
        let row_h = 25i32;
        let div_h = 7i32;
        let pad = 6i32;
        let has_div = menu.divider_after.is_some();
        let menu_h = pad * 2 + (menu.items.len() as i32) * row_h + if has_div { div_h } else { 0 };
        let mx = 0i32.min((bw as i32 - menu_w - 6).max(4)).max(4);
        let my = 0i32.min((bh as i32 - menu_h - 6).max(4)).max(4);
        let mrect = TextFieldRect::new(mx, my, menu_w, menu_h);

        ref_fill_rounded_rect_alpha(buf, bw, bh, mx + 2, my + 4, menu_w, menu_h, 10, 0x0004_0508, 120);
        ref_fill_rounded_rect_alpha(buf, bw, bh, mx, my, menu_w, menu_h, 10, pal.menu_bg, 245);
        ref_draw_rounded_outline(buf, bw, bh, mrect, 10, pal.menu_border);

        let mode = field.editor.mode;
        let mut cy = my + pad;
        for (idx, item) in menu.items.iter().enumerate() {
            let rrect = TextFieldRect::new(mx + 4, cy, menu_w - 8, row_h);
            let fg = if !item.enabled { pal.menu_disabled } else { pal.menu_text };
            self.draw_text_span(
                mode,
                field.font_px,
                buf,
                bw,
                bh,
                rrect.x + 10,
                rrect.y + 4,
                rrect.x + 6,
                rrect.x + rrect.w - 42,
                &item.label,
                fg,
            );
            if !item.shortcut.is_empty() {
                let sc_w = Self::measure_prefix_px(mode, field.font_px, item.shortcut, item.shortcut.len());
                self.draw_text_span(
                    mode,
                    field.font_px,
                    buf,
                    bw,
                    bh,
                    rrect.x + rrect.w - 10 - sc_w,
                    rrect.y + 4,
                    rrect.x + 10,
                    rrect.x + rrect.w - 6,
                    item.shortcut,
                    pal.menu_shortcut,
                );
            }
            cy += row_h;
            if menu.divider_after == Some(idx) {
                ref_fill_rect_clipped(buf, bw, bh, mx + 10, cy + 3, menu_w - 20, 1, pal.menu_divider);
                cy += div_h;
            }
        }
    }
}

fn make_bg(bw: usize, bh: usize) -> Vec<u32> {
    (0..bw * bh)
        .map(|i| {
            let x = (i % bw) as u32;
            let y = (i / bw) as u32;
            ((x * 3) & 0x3F) << 16 | ((y * 5) & 0x3F) << 8 | (((x ^ y) * 7) & 0x3F)
        })
        .collect()
}

fn make_rich_prose_field(with_selection: bool) -> RichTextInput {
    let mut field = RichTextInput::new("", TextMode::SingleLineProse).with_placeholder("Type a message…");
    field.editor.spellcheck_enabled = true;
    field.editor.autocorrect_enabled = true;
    field.editor.prediction_enabled = true;
    // Misspelled words + ghost prediction prefix ("hel") or autocorrect ("teh ").
    let seed = if with_selection {
        "zqxfoo recieve wrold teh "
    } else {
        "zqxfoo recieve wrold hel"
    };
    for ch in seed.chars() {
        field.editor.handle_key(EditorKey::Char(ch), Modifiers::default(), None);
    }
    if with_selection {
        field.editor.doc.anchor = Some(7);
    }
    field
}

#[test]
fn render_empty_and_placeholder_zero_lsb_parity() {
    let (bw, bh) = (320usize, 64usize);
    let bg = make_bg(bw, bh);
    let rect = TextFieldRect::new(12, 14, 280, 34);
    let palettes = [TextFieldPalette::noir(), TextFieldPalette::from_candy(&CandyPalette::dark())];

    for pal in &palettes {
        for focused in [false, true] {
            let mut field = RichTextInput::new("", TextMode::SingleLineProse)
                .with_placeholder("Search apps, packages, and docs…");
            let mut refr = RefRenderer::new();
            for _frame in 0..3 {
                let mut got = bg.clone();
                let mut want = bg.clone();
                field.render(&mut got, bw, bh, rect, focused, pal);
                refr.render(&field, &mut want, bw, bh, rect, focused, pal);
                assert_eq!(got, want, "empty/placeholder 0-LSB mismatch focused={focused}");
            }
        }
    }
}

#[test]
fn render_prose_selection_spell_autocorrect_ghost_zero_lsb_parity() {
    let (bw, bh) = (360usize, 72usize);
    let bg = make_bg(bw, bh);
    let mut light_pal = TextFieldPalette::noir();
    light_pal.bg = 0x00F4_F6FA;
    light_pal.text = 0x0014_1824; // dark ink exercises render.darken == true
    light_pal.ghost_text = 0x0050_5868;

    for pal in [TextFieldPalette::noir(), light_pal] {
        for with_selection in [false, true] {
            let mut field = make_rich_prose_field(with_selection);
            let mut refr = RefRenderer::new();
            // Narrow rect forces horizontal scroll (scroll_x > 0, draw_x < 0) + clipping
            for rect in [TextFieldRect::new(10, 16, 320, 34), TextFieldRect::new(10, 16, 140, 34)] {
                for focused in [true, false] {
                    for _frame in 0..3 {
                        let mut got = bg.clone();
                        let mut want = bg.clone();
                        field.render(&mut got, bw, bh, rect, focused, &pal);
                        refr.render(&field, &mut want, bw, bh, rect, focused, &pal);
                        assert_eq!(
                            got, want,
                            "prose render 0-LSB mismatch sel={with_selection} rect={rect:?} focused={focused}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn render_password_and_code_modes_zero_lsb_parity() {
    let (bw, bh) = (320usize, 64usize);
    let bg = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();

    for mode in [TextMode::Password, TextMode::Code, TextMode::Terminal, TextMode::Url] {
        let mut field = RichTextInput::new("p@ss—café-1234567890-abcdef", mode);
        field.editor.doc.cursor = field.text().len();
        field.editor.doc.anchor = Some(4);
        let mut refr = RefRenderer::new();
        for rect in [TextFieldRect::new(12, 12, 290, 34), TextFieldRect::new(12, 12, 110, 34)] {
            for _frame in 0..3 {
                let mut got = bg.clone();
                let mut want = bg.clone();
                field.render(&mut got, bw, bh, rect, true, &pal);
                refr.render(&field, &mut want, bw, bh, rect, true, &pal);
                assert_eq!(got, want, "mode={mode:?} rect={rect:?} 0-LSB mismatch");
            }
        }
    }
}

#[test]
fn render_context_menu_zero_lsb_parity() {
    let (bw, bh) = (320usize, 260usize);
    let bg = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();
    let mut field = make_rich_prose_field(false);
    field.editor.open_context_menu_at(9, true); // inside "recieve" -> suggestions + divider + actions
    assert!(field.has_context_menu());
    let mut refr = RefRenderer::new();

    for _frame in 0..3 {
        let mut got = bg.clone();
        let mut want = bg.clone();
        field.render_context_menu(&mut got, bw, bh, &pal);
        refr.render_context_menu(&field, &mut want, bw, bh, &pal);
        assert_eq!(got, want, "context menu 0-LSB mismatch");
    }
}

#[test]
fn render_clipping_and_degenerate_rects_zero_lsb_parity() {
    let (bw, bh) = (120usize, 60usize);
    let bg = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();
    let mut field = RichTextInput::new("AV To Wave clipped text 12345", TextMode::SingleLineProse);
    let mut refr = RefRenderer::new();

    let rects = [
        TextFieldRect::new(-15, -6, 90, 30),
        TextFieldRect::new(70, 38, 90, 34),
        TextFieldRect::new(10, 10, 1, 1),
        TextFieldRect::new(10, 10, 2, 2),
        TextFieldRect::new(10, 10, 4, 4),
        TextFieldRect::new(10, 10, 18, 12),
    ];
    for radius in [0, 1, 8, 25] {
        field.radius = radius;
        for rect in rects {
            let mut got = bg.clone();
            let mut want = bg.clone();
            field.render(&mut got, bw, bh, rect, true, &pal);
            refr.render(&field, &mut want, bw, bh, rect, true, &pal);
            assert_eq!(got, want, "clipped rect={rect:?} r={radius} 0-LSB mismatch");
        }
    }
}

#[test]
fn glyph_cache_rotation_preserves_zero_lsb_parity() {
    let (bw, bh) = (420usize, 64usize);
    let bg = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();
    let mut field = RichTextInput::new("", TextMode::SingleLineProse);
    let mut refr = RefRenderer::new();
    let rect = TextFieldRect::new(8, 12, 400, 40);

    // Cycle font sizes and diverse strings so hot <-> warm arena rotates multiple times.
    let strings = [
        "The quick brown fox jumps over the lazy dog 0123456789!",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz",
        "AV To We WAVE Ty Yo Va Fi Fl — café naïve résumé",
        "fn render(&mut self, buf: &mut [u32]) -> Result<(), Error>",
    ];
    for px in [12, 14, 16, 18, 22, 26, 30, 13] {
        field.font_px = px;
        for s in strings {
            field.set_text(s);
            refr.scroll_x = 0;
            let mut got = bg.clone();
            let mut want = bg.clone();
            field.render(&mut got, bw, bh, rect, true, &pal);
            refr.render(&field, &mut want, bw, bh, rect, true, &pal);
            assert_eq!(got, want, "cache rotation 0-LSB mismatch px={px} text={s:?}");
        }
    }
}

#[cfg(not(feature = "heap"))]
#[test]
fn steady_state_render_and_context_menu_zero_alloc() {
    use alloc_track::count_allocs;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let (bw, bh) = (360usize, 260usize);
    let mut buf = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();
    let rect = TextFieldRect::new(10, 16, 320, 34);

    // 1. Prose with selection + misspelled spans + autocorrect + ghost suffix
    let mut prose = make_rich_prose_field(true);
    prose.render(&mut buf, bw, bh, rect, true, &pal); // cold warm-up
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            prose.render(&mut buf, bw, bh, rect, true, &pal);
        }
    });
    assert_eq!(allocs, 0, "steady-state prose+selection render allocated {allocs} times");

    let mut prose_ghost = make_rich_prose_field(false);
    prose_ghost.render(&mut buf, bw, bh, rect, true, &pal);
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            prose_ghost.render(&mut buf, bw, bh, rect, true, &pal);
        }
    });
    assert_eq!(allocs, 0, "steady-state prose+ghost render allocated {allocs} times");

    // 2. Empty + placeholder
    let mut empty = RichTextInput::new("", TextMode::SingleLineProse).with_placeholder("Placeholder text…");
    empty.render(&mut buf, bw, bh, rect, true, &pal);
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            empty.render(&mut buf, bw, bh, rect, true, &pal);
        }
    });
    assert_eq!(allocs, 0, "steady-state placeholder render allocated {allocs} times");

    // 3. Password mode
    let mut pw = RichTextInput::new("super-secret-password-42", TextMode::Password);
    pw.editor.doc.anchor = Some(6);
    pw.render(&mut buf, bw, bh, rect, true, &pal);
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            pw.render(&mut buf, bw, bh, rect, true, &pal);
        }
    });
    assert_eq!(allocs, 0, "steady-state password render allocated {allocs} times");

    // 4. Floating context menu
    prose.editor.open_context_menu_at(9, true);
    prose.render_context_menu(&mut buf, bw, bh, &pal);
    let (_, allocs) = count_allocs(|| {
        for _ in 0..8 {
            prose.render_context_menu(&mut buf, bw, bh, &pal);
        }
    });
    assert_eq!(allocs, 0, "steady-state context menu render allocated {allocs} times");

    // 5. Thread-local CountingAlloc isolation under concurrent background heap churn
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg_thread = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            let v: Vec<u8> = black_box(Vec::with_capacity(64));
            black_box(v);
        }
    });
    let (_, noisy_allocs) = count_allocs(|| {
        prose.render(&mut buf, bw, bh, rect, true, &pal);
    });
    let (_, local_allocs) = count_allocs(|| {
        let b = black_box(Box::new(1u8));
        black_box(b);
    });
    stop.store(true, Ordering::Relaxed);
    bg_thread.join().unwrap();
    assert_eq!(noisy_allocs, 0, "thread-local alloc tracker leaked sibling noise");
    assert!(local_allocs >= 1, "thread-local alloc tracker missed local Box::new");
}

#[test]
fn bench_release_speedups_black_box() {
    let (bw, bh) = (360usize, 260usize);
    let bg = make_bg(bw, bh);
    let pal = TextFieldPalette::noir();
    let rect = TextFieldRect::new(10, 16, 320, 34);

    let mut field = make_rich_prose_field(true);
    let mut refr = RefRenderer::new();
    let mut buf_fast = bg.clone();
    let mut buf_ref = bg.clone();

    // Warm up + parity check
    field.render(&mut buf_fast, bw, bh, rect, true, &pal);
    refr.render(&field, &mut buf_ref, bw, bh, rect, true, &pal);
    assert_eq!(buf_fast, buf_ref);

    let iters = if cfg!(debug_assertions) { 10 } else { 400 };
    let t0 = Instant::now();
    for _ in 0..iters {
        field.render(black_box(&mut buf_fast), bw, bh, rect, true, &pal);
    }
    let dt_fast = t0.elapsed().as_nanos() as f64 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        refr.render(&field, black_box(&mut buf_ref), bw, bh, rect, true, &pal);
    }
    let dt_ref = t1.elapsed().as_nanos() as f64 / iters as f64;

    field.editor.open_context_menu_at(9, true);
    field.render_context_menu(&mut buf_fast, bw, bh, &pal);
    refr.render_context_menu(&field, &mut buf_ref, bw, bh, &pal);
    assert_eq!(buf_fast, buf_ref);

    let t2 = Instant::now();
    for _ in 0..iters {
        field.render_context_menu(black_box(&mut buf_fast), bw, bh, &pal);
    }
    let dt_menu_fast = t2.elapsed().as_nanos() as f64 / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        refr.render_context_menu(&field, black_box(&mut buf_ref), bw, bh, &pal);
    }
    let dt_menu_ref = t3.elapsed().as_nanos() as f64 / iters as f64;

    eprintln!(
        "[text_field_perf_parity] render: {:.1} us -> {:.1} us ({:.2}x) | context_menu: {:.1} us -> {:.1} us ({:.2}x)",
        dt_ref / 1000.0,
        dt_fast / 1000.0,
        dt_ref / dt_fast.max(1.0),
        dt_menu_ref / 1000.0,
        dt_menu_fast / 1000.0,
        dt_menu_ref / dt_menu_fast.max(1.0),
    );
}
