// SPDX-License-Identifier: GPL-3.0-only
//! Window decoration pass: rounded corners and soft drop shadows.
//!
//! `raster_row` paints each row with square windows first; this pass then
//! touches only the pixels near window edges. A corner pixel outside the
//! arc shows what is under the window (the next window or the wallpaper),
//! an arc pixel blends the two, and pixels around a window darken with its
//! shadow. The focused window is on top and shadows everything under it;
//! other windows shadow only the wallpaper (tiled windows sit side by side).
//! The shape numbers live in `sex_graphics::window_shape`, shared with the
//! Shell's hit masks.
//!
//! The pass reads only the immutable render scene, so a partial redraw of a
//! row gives the same pixels as a full one.

use core::sync::atomic::{AtomicBool, Ordering};
use sex_graphics::window_shape::{self as shape, Shadow};
use crate::surface_lifecycle::MAX_SURFACES;

/// Rounded corners and shadows on (the desktop look switch turns them off).
static EFFECTS: AtomicBool = AtomicBool::new(true);
pub fn set_effects(on: bool) -> bool { EFFECTS.swap(on, Ordering::Relaxed) != on }
pub fn effects() -> bool { EFFECTS.load(Ordering::Relaxed) }

/// Surfaces that are never decorated: the cursor and the Shell's modal
/// launcher (which draws its own panel on top of everything).
const CURSOR: u64 = 0x90;
const LAUNCHER_OVERLAY: u64 = 152;
const SHELL_PD: u32 = 3;

#[derive(Clone, Copy)]
struct Win { id: u64, x: i32, y: i32, w: u32, h: u32, r: u32, shadow: Shadow, focused: bool, fade: u8 }
impl Win {
    const EMPTY: Self = Self { id: 0, x: 0, y: 0, w: 0, h: 0, r: 0, shadow: Shadow { spread: 0, offset_y: 0, alpha: 0 }, focused: false, fade: 255 };
    #[inline]
    fn cover(&self, x: i32, y: i32) -> u8 {
        let (lx, ly) = (x - self.x, y - self.y);
        crate::decor_lut::corner_coverage(lx, ly, self.w, self.h, self.r)
            .unwrap_or_else(|| shape::coverage(lx, ly, self.w, self.h, self.r))
    }
    #[inline]
    fn shade(&self, x: i32, y: i32) -> u8 {
        // Cached 9-slice soft Gaussian shadow LUT: zero per-pixel sqrt() in the inner loop.
        crate::decor_lut::shadow_alpha_9slice(
            x - self.x,
            y - self.y,
            self.w,
            self.h,
            self.r,
            self.shadow.spread,
            self.shadow.offset_y,
            self.shadow.alpha,
        )
    }
}

/// Largest distance any decoration reaches past a window, at `scale`.
pub fn margin(scale: u32) -> usize { shape::FOCUSED.scaled(scale).reach() as usize + 1 }

/// A damage rectangle grown by the shadow reach, clipped below the bar.
pub fn grow(rect: crate::damage::Rect, w: usize, h: usize, bar: usize, scale: u32) -> crate::damage::Rect {
    if !effects() { return rect; }
    let m = margin(scale);
    crate::damage::Rect { x: rect.x.saturating_sub(m), y: rect.y.saturating_sub(m).max(bar),
        right: rect.right.saturating_add(m).min(w), bottom: rect.bottom.saturating_add(m).min(h) }
}

/// Opening windows fade in over the motion tween's time (window_motion::DURATION).
const FADES: usize = 8;
static mut OPENING: [(u64, u64); FADES] = [(0, 0); FADES];
/// This frame's time, set when the scene is captured, so every row agrees.
static mut FRAME_NOW: u64 = 0;
pub fn set_now(now: u64) { unsafe { FRAME_NOW = now; } }
/// A window just opened at `now`: it fades in (when animations are on).
pub fn opened(surface: u64, now: u64) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(OPENING) };
    let i = slots.iter().position(|s| s.0 == surface)
        .or_else(|| slots.iter().position(|s| s.0 == 0 || now.saturating_sub(s.1) >= sex_pdx::window_motion::DURATION))
        .unwrap_or_else(|| (0..FADES).min_by_key(|&i| slots[i].1).unwrap_or(0));
    slots[i] = (surface, now);
}
/// A window stops fading (animations off, or it moved instead).
pub fn forget(surface: u64) {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(OPENING) };
    for s in slots.iter_mut() { if s.0 == surface { *s = (0, 0); } }
}
/// Animations off: every fading window shows at once. True if any was fading.
pub fn clear_fades() -> bool {
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(OPENING) };
    let any = slots.iter().any(|s| s.0 != 0);
    *slots = [(0, 0); FADES];
    any
}
/// Opacity of `surface` in this frame: 255 unless it is fading in.
pub fn fade(surface: u64) -> u8 {
    let (slots, now) = unsafe { (&*core::ptr::addr_of!(OPENING), FRAME_NOW) };
    let Some(&(_, start)) = slots.iter().find(|s| s.0 == surface && s.0 != 0) else { return 255 };
    let k = sex_pdx::window_motion::ease(now.saturating_sub(start), sex_pdx::window_motion::DURATION);
    (k.min(1024) * 255 / 1024) as u8
}

const WORDS: usize = crate::MAX_FB_W / 64;
const _: () = assert!(MAX_SURFACES <= 64);

/// CPU timestamp for the frame-cost report (0 where there is none).
pub fn cycles_now() -> u64 {
    #[cfg(target_arch = "x86_64")] { unsafe { core::arch::x86_64::_rdtsc() } }
    #[cfg(not(target_arch = "x86_64"))] { 0 }
}
/// Cycles spent in this pass since the last call.
static mut CYCLES: u64 = 0;
pub fn take_cycles() -> u64 { unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(CYCLES)) } }
/// Compositor cycles by path for the frame-cost report: 0 fast runs, 1 per-pixel.
static mut TALLY: [u64; 4] = [0; 4];
pub fn tally(slot: usize, start: u64) {
    unsafe { let t = &mut *core::ptr::addr_of_mut!(TALLY); t[slot] = t[slot].wrapping_add(cycles_now().wrapping_sub(start)); }
}
pub fn take_tally(slot: usize) -> u64 { unsafe { core::mem::take(&mut (*core::ptr::addr_of_mut!(TALLY))[slot]) } }

/// Decorate framebuffer row `y` between `x0` and `x1`.
pub fn row(fb: *mut u32, y: usize, x0: usize, x1: usize, w: usize, h: usize, scene: &crate::scene::SceneSnapshot) {
    let start = cycles_now();
    decorate(fb, y, x0, x1, w, h, scene);
    unsafe { CYCLES = CYCLES.wrapping_add(cycles_now().wrapping_sub(start)); }
}

fn decorate(fb: *mut u32, y: usize, x0: usize, x1: usize, w: usize, h: usize, scene: &crate::scene::SceneSnapshot) {
    if !effects() || x0 >= x1 || x1 > w || w > crate::MAX_FB_W || y >= h { return; }
    let scale = scene.metrics.scale().max(1);
    let bar = scene.bar_visible_h as i32;
    let (yi, x0i, x1i) = (y as i32, x0 as i32, x1 as i32);
    let t0 = cycles_now();
    // The windows and their shadows are the same for every row of a frame:
    // gathered once per frame (begin_frame), then filtered by row.
    let cached = unsafe { &*core::ptr::addr_of!(FRAME_WINS) };
    let mut local = FrameWins::EMPTY;
    let frame = if cached.valid && cached.w == w && cached.h == h { cached } else { gather(&mut local, w, h, scale, bar, scene); &local };
    let overlay = frame.overlay;
    if let Some(o) = overlay {
        if yi >= o.y && yi < o.y + o.h as i32 && o.x <= x0i && o.x + o.w as i32 >= x1i {
            split(0, t0);
            return;
        }
    }
    let mut row_idx = [0u8; MAX_SURFACES];
    let mut n = 0usize;
    for (i, v) in frame.wins[..frame.n].iter().enumerate() {
        let in_body = yi >= v.y && yi < v.y + v.h as i32;
        let sp = if v.shadow.alpha != 0 { v.shadow.spread as i32 } else { 0 };
        let in_shadow = sp != 0
            && yi >= v.y + v.shadow.offset_y - sp
            && yi < v.y + v.h as i32 + v.shadow.offset_y + sp;
        if !in_body && !in_shadow { continue; }
        let h_pad = if in_shadow { sp } else { 0 };
        if v.x + v.w as i32 + h_pad <= x0i || v.x - h_pad >= x1i { continue; }
        row_idx[n] = i as u8;
        n += 1;
    }
    split(0, t0);
    if n == 0 { return; }
    decorate_row(fb, y, x0, x1, w, h, scene, &frame.wins[..frame.n], &row_idx[..n], overlay);
}

/// This frame's decorated windows in winner order (raised focus first).
struct FrameWins { valid: bool, w: usize, h: usize, n: usize, wins: [Win; MAX_SURFACES], overlay: Option<Win> }
impl FrameWins { const EMPTY: Self = Self { valid: false, w: 0, h: 0, n: 0, wins: [Win::EMPTY; MAX_SURFACES], overlay: None }; }
static mut FRAME_WINS: FrameWins = FrameWins::EMPTY;
/// Display's render of one immutable scene: rows share one gathering of the
/// windows until end_frame. Without it each row gathers its own.
pub fn begin_frame(w: usize, h: usize, scene: &crate::scene::SceneSnapshot) {
    let frame = unsafe { &mut *core::ptr::addr_of_mut!(FRAME_WINS) };
    frame.valid = false;
    if !effects() || w == 0 || h == 0 { return; }
    gather(frame, w, h, scene.metrics.scale().max(1), scene.bar_visible_h as i32, scene);
}
pub fn end_frame() { unsafe { (*core::ptr::addr_of_mut!(FRAME_WINS)).valid = false; } }
/// Decoration cycles by part for the frame-cost report: 0 gather, 1 mark, 2 pixels.
static mut SPLIT: [u64; 3] = [0; 3];
fn split(slot: usize, start: u64) { unsafe { (*core::ptr::addr_of_mut!(SPLIT))[slot] = (*core::ptr::addr_of!(SPLIT))[slot].wrapping_add(cycles_now().wrapping_sub(start)); } }
pub fn take_split() -> [u64; 3] { unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(SPLIT)) } }

fn gather(frame: &mut FrameWins, w: usize, h: usize, scale: u32, bar: i32, scene: &crate::scene::SceneSnapshot) {
    let focus = scene.groups.raised_focus(&scene.surfaces, scene.focus);
    let wins = &mut frame.wins;
    let mut n = 0;
    let mut overlay: Option<Win> = None;
    for pass in 0..2 {
        for s in scene.surfaces.iter() {
            if !s.active || s.w == 0 || s.h == 0 || (s.surface_id == focus) != (pass == 0) { continue; }
            if s.surface_id == CURSOR { continue; }
            if !scene.groups.independent(s) { continue; }
            // The compositor's own clamped rectangle, so shape and pixels agree.
            let (rx, ry, rw, rh) = scene.groups.rect(s, w, h);
            if rw == 0 || rh == 0 { continue; }
            let (sx, sy, sw, sh) = (rx as i32, ry as i32, rw as u32, rh as u32);
            if s.owner_pd == SHELL_PD && s.surface_id == LAUNCHER_OVERLAY {
                overlay = Some(Win { id: s.surface_id, x: sx, y: sy, w: sw, h: sh, ..Win::EMPTY });
                continue;
            }
            let focused = pass == 0;
            // A window filling the screen keeps square corners and casts nothing.
            let full = sx <= 0 && sy <= bar && sx + sw as i32 >= w as i32 && sy + sh as i32 >= h as i32;
            let shadow = if full { Shadow { spread: 0, offset_y: 0, alpha: 0 } }
                else if focused { shape::FOCUSED.scaled(scale) } else { shape::RESTING.scaled(scale) };
            let fade = fade(s.surface_id);
            let shadow = Shadow { alpha: (shadow.alpha as u32 * fade as u32 / 255) as u8, ..shadow };
            if n < MAX_SURFACES {
                wins[n] = Win { id: s.surface_id, x: sx, y: sy, w: sw, h: sh,
                    r: if full { 0 } else { shape::radius(scale, sw, sh) }, shadow, focused, fade };
                n += 1;
            }
        }
    }
    frame.n = n; frame.overlay = overlay; frame.w = w; frame.h = h; frame.valid = true;
}

#[inline]
fn set_range(bits: &mut [u64], word_lo: usize, a: i32, b: i32, x0i: i32, x1i: i32) {
    let a = a.max(x0i) as usize;
    let b = b.min(x1i).max(0) as usize;
    if a >= b { return; }
    let (w0, b0) = (a / 64 - word_lo, a % 64);
    let (w1, b1) = ((b - 1) / 64 - word_lo, (b - 1) % 64);
    if w0 == w1 {
        let count = b1 - b0 + 1;
        let mask = if count == 64 { !0u64 } else { ((1u64 << count) - 1) << b0 };
        bits[w0] |= mask;
    } else {
        bits[w0] |= !0u64 << b0;
        for w_idx in (w0 + 1)..w1 { bits[w_idx] = !0u64; }
        bits[w1] |= if b1 == 63 { !0u64 } else { (1u64 << (b1 + 1)) - 1 };
    }
}

#[inline]
fn set_range_masked(bits: &mut [u64], mask_out: &[u64], word_lo: usize, a: i32, b: i32, x0i: i32, x1i: i32) {
    let a = a.max(x0i) as usize;
    let b = b.min(x1i).max(0) as usize;
    if a >= b { return; }
    let (w0, b0) = (a / 64 - word_lo, a % 64);
    let (w1, b1) = ((b - 1) / 64 - word_lo, (b - 1) % 64);
    if w0 == w1 {
        let count = b1 - b0 + 1;
        let mask = if count == 64 { !0u64 } else { ((1u64 << count) - 1) << b0 };
        bits[w0] |= mask & !mask_out[w0];
    } else {
        bits[w0] |= (!0u64 << b0) & !mask_out[w0];
        for w_idx in (w0 + 1)..w1 { bits[w_idx] |= !mask_out[w_idx]; }
        let tail = if b1 == 63 { !0u64 } else { (1u64 << (b1 + 1)) - 1 };
        bits[w1] |= tail & !mask_out[w1];
    }
}

#[inline]
fn clear_range(bits: &mut [u64], word_lo: usize, a: i32, b: i32, x0i: i32, x1i: i32) {
    let a = a.max(x0i) as usize;
    let b = b.min(x1i).max(0) as usize;
    if a >= b { return; }
    let (w0, b0) = (a / 64 - word_lo, a % 64);
    let (w1, b1) = ((b - 1) / 64 - word_lo, (b - 1) % 64);
    if w0 == w1 {
        let count = b1 - b0 + 1;
        let mask = if count == 64 { !0u64 } else { ((1u64 << count) - 1) << b0 };
        bits[w0] &= !mask;
    } else {
        bits[w0] &= !(!0u64 << b0);
        for w_idx in (w0 + 1)..w1 { bits[w_idx] = 0; }
        bits[w1] &= !(if b1 == 63 { !0u64 } else { (1u64 << (b1 + 1)) - 1 });
    }
}

#[inline]
fn any_in_range(bits: &[u64], word_lo: usize, a: i32, b: i32, x0i: i32, x1i: i32) -> bool {
    let a = a.max(x0i) as usize;
    let b = b.min(x1i).max(0) as usize;
    if a >= b { return false; }
    let (w0, b0) = (a / 64 - word_lo, a % 64);
    let (w1, b1) = ((b - 1) / 64 - word_lo, (b - 1) % 64);
    if w0 == w1 {
        let count = b1 - b0 + 1;
        let mask = if count == 64 { !0u64 } else { ((1u64 << count) - 1) << b0 };
        (bits[w0] & mask) != 0
    } else {
        if (bits[w0] & (!0u64 << b0)) != 0 { return true; }
        for w_idx in (w0 + 1)..w1 {
            if bits[w_idx] != 0 { return true; }
        }
        let tail = if b1 == 63 { !0u64 } else { (1u64 << (b1 + 1)) - 1 };
        (bits[w1] & tail) != 0
    }
}

#[inline]
fn darken_fast(c: u32, alpha: u8) -> u32 {
    if alpha == 0 { return c; }
    let keep = 255 - alpha as u32;
    let d255 = |v: u32| (v + 1 + (v >> 8)) >> 8;
    let r = d255(((c >> 16) & 0xFF) * keep) << 16;
    let g = d255(((c >> 8) & 0xFF) * keep) << 8;
    let b = d255((c & 0xFF) * keep);
    (c & 0xFF00_0000) | r | g | b
}

#[derive(Clone, Copy)]
struct RowBody { idx: u8, x0: i32, x1: i32 }
impl RowBody { const EMPTY: Self = Self { idx: 0, x0: 0, x1: 0 }; }

#[derive(Clone, Copy)]
struct RowCaster { idx: u8, x0: i32, x1: i32, flat_a: i32, flat_b: i32, flat_shade: u8 }
impl RowCaster { const EMPTY: Self = Self { idx: 0, x0: 0, x1: 0, flat_a: 0, flat_b: 0, flat_shade: 0 }; }

fn decorate_row(
    fb: *mut u32,
    y: usize,
    x0: usize,
    x1: usize,
    w: usize,
    h: usize,
    scene: &crate::scene::SceneSnapshot,
    all_wins: &[Win],
    active: &[u8],
    overlay: Option<Win>,
) {
    let (yi, x0i, x1i) = (y as i32, x0 as i32, x1 as i32);
    let (word_lo, word_hi) = (x0 / 64, (x1 - 1) / 64);
    let t1 = cycles_now();

    // Pass 1: per-active-window row metadata, flat-shadow early-out for zero-alpha
    // outer rows, and focused caster lookup.
    let mut row_insets = [0i32; MAX_SURFACES];
    let mut flat_shades = [0u8; MAX_SURFACES];
    let mut in_body_mask = 0u64;
    let mut in_shadow_mask = 0u64;
    let mut focused_caster: Option<usize> = None;
    let mut has_resting_shadow = false;
    for (i, &wi) in active.iter().enumerate() {
        let v = &all_wins[wi as usize];
        let ly = yi - v.y;
        let in_body = ly >= 0 && ly < v.h as i32;
        if in_body {
            in_body_mask |= 1u64 << i;
            row_insets[i] = if v.fade < 255 {
                v.w as i32 / 2 + 1
            } else {
                crate::decor_lut::corner_row_inset(ly, v.w, v.h, v.r)
                    .unwrap_or_else(|| shape::row_inset(ly, v.w, v.h, v.r)) as i32
            };
        }
        let sp = if v.shadow.alpha != 0 { v.shadow.spread as i32 } else { 0 };
        if sp != 0 && yi >= v.y + v.shadow.offset_y - sp && yi < v.y + v.h as i32 + v.shadow.offset_y + sp {
            if !in_body {
                let vr = v.r.min(v.w / 2).min(v.h / 2) as i32;
                let flat_a = v.x + vr;
                let flat_b = v.x + v.w as i32 - vr;
                if flat_a < flat_b {
                    let fs = v.shade(flat_a, yi);
                    // Within the exact 64x64 HYPOT_64 LUT domain (sp + vr <= 64),
                    // straight-edge distance is strictly minimal on row `yi`, so
                    // fs == 0 guarantees the entire row is 0.
                    if fs == 0 && sp + vr <= 64 { continue; }
                    flat_shades[i] = fs;
                }
            }
            in_shadow_mask |= 1u64 << i;
            if v.focused {
                if focused_caster.is_none() { focused_caster = Some(i); }
            } else {
                has_resting_shadow = true;
            }
        }
    }

    let n_words = word_hi - word_lo + 1;
    // Union of all non-fading window opaque interiors on this row: resting
    // shadows only darken wallpaper, which can never show through any opaque interior.
    // Only initialize active words [0..n_words] (sound under strict provenance / Miri).
    let mut opaque_buf = [core::mem::MaybeUninit::<u64>::uninit(); WORDS];
    let opaque: &mut [u64] = if has_resting_shadow {
        for slot in &mut opaque_buf[..n_words] { slot.write(0); }
        let slice = unsafe { core::slice::from_raw_parts_mut(opaque_buf.as_mut_ptr() as *mut u64, n_words) };
        for (i, &wi) in active.iter().enumerate() {
            if (in_body_mask & (1u64 << i)) == 0 { continue; }
            let v = &all_wins[wi as usize];
            if v.fade < 255 { continue; }
            let inset = row_insets[i];
            let ia = v.x + inset;
            let ib = v.x + v.w as i32 - inset;
            if ia < ib {
                set_range(slice, word_lo, ia, ib, x0i, x1i);
            }
        }
        slice
    } else {
        &mut []
    };

    // Pass 2: exact bottom-to-top mark construction.
    // Every higher non-fading window's opaque interior [ia, ib) clears everything
    // below it cleanly — even when partially overlapped by higher windows or shadows.
    let mut mark_buf = [core::mem::MaybeUninit::<u64>::uninit(); WORDS];
    for slot in &mut mark_buf[..n_words] { slot.write(0); }
    let mark = unsafe { core::slice::from_raw_parts_mut(mark_buf.as_mut_ptr() as *mut u64, n_words) };
    for i in (0..active.len()).rev() {
        let v = &all_wins[active[i] as usize];
        let in_body = (in_body_mask & (1u64 << i)) != 0;
        let in_shadow = (in_shadow_mask & (1u64 << i)) != 0;
        let sp = v.shadow.spread as i32;
        if in_body {
            if v.fade == 255 {
                let inset = row_insets[i];
                let ia = v.x + inset;
                let ib = v.x + v.w as i32 - inset;
                if ia < ib {
                    clear_range(mark, word_lo, ia, ib, x0i, x1i);
                }
                if inset != 0 {
                    set_range(mark, word_lo, v.x, ia, x0i, x1i);
                    set_range(mark, word_lo, ib, v.x + v.w as i32, x0i, x1i);
                }
            } else {
                set_range(mark, word_lo, v.x, v.x + v.w as i32, x0i, x1i);
            }
            if in_shadow {
                if v.focused {
                    set_range(mark, word_lo, v.x - sp, v.x, x0i, x1i);
                    set_range(mark, word_lo, v.x + v.w as i32, v.x + v.w as i32 + sp, x0i, x1i);
                } else {
                    set_range_masked(mark, opaque, word_lo, v.x - sp, v.x, x0i, x1i);
                    set_range_masked(mark, opaque, word_lo, v.x + v.w as i32, v.x + v.w as i32 + sp, x0i, x1i);
                }
            }
        } else if in_shadow {
            if v.focused {
                set_range(mark, word_lo, v.x - sp, v.x + v.w as i32 + sp, x0i, x1i);
            } else {
                set_range_masked(mark, opaque, word_lo, v.x - sp, v.x + v.w as i32 + sp, x0i, x1i);
            }
        }
    }
    if let Some(o) = overlay {
        if yi >= o.y && yi < o.y + o.h as i32 {
            clear_range(mark, word_lo, o.x, o.x + o.w as i32, x0i, x1i);
        }
    }

    let mut any_bits = 0u64;
    for &m in mark.iter() { any_bits |= m; }
    split(1, t1);
    if any_bits == 0 { return; }

    if crate::organza_out::pending() {
        // Window content still deferred to the GPU under marked pixels: copy it now.
        // Skipped when nothing is deferred; empty mark words are stepped over whole.
        let mut x = x0;
        while x < x1 {
            let mw = mark[x / 64 - word_lo];
            if mw == 0 { x = (x / 64 + 1) * 64; continue; }
            if mw >> (x % 64) & 1 == 0 { x += 1; continue; }
            let a = x;
            while x < x1 && mark[x / 64 - word_lo] >> (x % 64) & 1 != 0 { x += 1; }
            crate::organza_out::take(y, a, x);
        }
    }

    let t2 = cycles_now();
    crate::selected_row_start();
    let back = crate::bg(y, h);
    let marked = crate::wallpaper_mark::span(y, w, h).is_some();
    let wall = |x: usize| if marked { crate::wallpaper_mark::pixel(x, y, w, h, back) } else { back };

    // Compact winner-ordered lists of bodies and shadow casters that actually
    // overlap at least one marked pixel on this row.
    let mut bodies = [RowBody::EMPTY; MAX_SURFACES];
    let mut n_bodies = 0usize;
    let mut casters = [RowCaster::EMPTY; MAX_SURFACES];
    let mut n_casters = 0usize;
    let mut focused_caster_slot: Option<usize> = None;

    for (i, &wi) in active.iter().enumerate() {
        let v = &all_wins[wi as usize];
        let in_body = (in_body_mask & (1u64 << i)) != 0;
        if in_body {
            bodies[n_bodies] = RowBody { idx: i as u8, x0: v.x, x1: v.x + v.w as i32 };
            n_bodies += 1;
        }
        if (in_shadow_mask & (1u64 << i)) != 0 {
            let sp = v.shadow.spread as i32;
            let (cx0, cx1) = if in_body {
                let inset = row_insets[i].min(v.w as i32);
                let la = v.x - sp;
                let lb = v.x + inset;
                let ra = v.x + v.w as i32 - inset;
                let rb = v.x + v.w as i32 + sp;
                let hit_l = any_in_range(mark, word_lo, la, lb, x0i, x1i);
                let hit_r = any_in_range(mark, word_lo, ra, rb, x0i, x1i);
                if !hit_l && !hit_r { continue; }
                (if hit_l { la } else { ra }, if hit_r { rb } else { lb })
            } else {
                let sa = v.x - sp;
                let sb = v.x + v.w as i32 + sp;
                if !any_in_range(mark, word_lo, sa, sb, x0i, x1i) { continue; }
                (sa, sb)
            };
            let (fa, fb, fs) = if !in_body {
                let vr = v.r.min(v.w / 2).min(v.h / 2) as i32;
                let flat_a = v.x + vr;
                let flat_b = v.x + v.w as i32 - vr;
                if flat_a < flat_b { (flat_a, flat_b, flat_shades[i]) } else { (0, 0, 0) }
            } else {
                (0, 0, 0)
            };
            if focused_caster == Some(i) { focused_caster_slot = Some(n_casters); }
            casters[n_casters] = RowCaster {
                idx: i as u8,
                x0: cx0,
                x1: cx1,
                flat_a: fa,
                flat_b: fb,
                flat_shade: fs,
            };
            n_casters += 1;
        }
    }

    // Track whether any lower window body overlaps body `bi` on this row (`u64` supports up to 64 surfaces).
    let mut has_below = 0u64;
    for bi in 0..n_bodies {
        let a = bodies[bi];
        for bj in (bi + 1)..n_bodies {
            let b = bodies[bj];
            if b.x0 < a.x1 && b.x1 > a.x0 {
                has_below |= 1u64 << a.idx;
                break;
            }
        }
    }

    let shade_caster = |c: &RowCaster, x: i32| -> u8 {
        if x >= c.flat_a && x < c.flat_b {
            c.flat_shade
        } else {
            all_wins[active[c.idx as usize] as usize].shade(x, yi)
        }
    };

    // Focused shadow on window `below` (O(1) check, with optional corner-coverage gate).
    let shade_focused = |x: i32, below: usize, check_cover: bool| -> u8 {
        let Some(slot) = focused_caster_slot else { return 0; };
        let c = &casters[slot];
        if (c.idx as usize) < below && x >= c.x0 && x < c.x1 {
            if !check_cover || all_wins[active[c.idx as usize] as usize].cover(x, yi) == 0 {
                return shade_caster(c, x);
            }
        }
        0
    };

    // Combined shadow on wallpaper when a window holds `x` (must verify `v.cover == 0`).
    let shade_wall = |x: i32| -> u8 {
        let mut a = 0u8;
        for c in &casters[..n_casters] {
            if x < c.x0 || x >= c.x1 { continue; }
            if all_wins[active[c.idx as usize] as usize].cover(x, yi) == 0 {
                a = shape::stack(a, shade_caster(c, x));
            }
        }
        a
    };

    // Combined shadow on bare wallpaper (no window holds `x`, so `v.cover == 0` for all casters).
    let shade_wall_bare = |x: i32| -> u8 {
        let mut a = 0u8;
        for c in &casters[..n_casters] {
            if x >= c.x0 && x < c.x1 {
                a = shape::stack(a, shade_caster(c, x));
            }
        }
        a
    };

    let row_ptr = unsafe { fb.add(y * w) };
    // Monotonic left-to-right topmost-window cursor: O(1) amortized per pixel.
    let mut span_top: Option<usize> = None;
    let mut span_end: i32 = i32::MIN;

    for word in word_lo..=word_hi {
        let mut bits = mark[word - word_lo];
        if bits == 0 { continue; }
        // Fast 64-pixel word run for flat focused shadow over an opaque window interior.
        if bits == !0u64 {
            let wx0 = (word * 64) as i32;
            let wx1 = wx0 + 64;
            if wx0 >= span_end {
                let mut found = None;
                let mut next_end = x1i;
                for bi in 0..n_bodies {
                    let b = bodies[bi];
                    if wx0 < b.x0 {
                        if b.x0 < next_end { next_end = b.x0; }
                    } else if wx0 < b.x1 {
                        found = Some(bi);
                        if b.x1 < next_end { next_end = b.x1; }
                        break;
                    }
                }
                span_top = found;
                span_end = next_end;
            }
            if wx1 <= span_end {
                if let (Some(bi), Some(slot)) = (span_top, focused_caster_slot) {
                    let t = bodies[bi].idx as usize;
                    let vt = &all_wins[active[t] as usize];
                    let inset = row_insets[t];
                    let fc = &casters[slot];
                    if !vt.focused
                        && vt.fade == 255
                        && (fc.idx as usize) < t
                        && wx0 >= vt.x + inset
                        && wx1 <= vt.x + vt.w as i32 - inset
                        && wx0 >= fc.flat_a
                        && wx1 <= fc.flat_b
                    {
                        let alpha = fc.flat_shade;
                        if alpha != 0 {
                            let slice = unsafe { core::slice::from_raw_parts_mut(row_ptr.add(word * 64), 64) };
                            for px in slice.iter_mut() {
                                *px = darken_fast(*px, alpha);
                            }
                        }
                        continue;
                    }
                }
            }
        }
        while bits != 0 {
            let x = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let xi = x as i32;
            if xi >= span_end {
                let mut found = None;
                let mut next_end = x1i;
                for bi in 0..n_bodies {
                    let b = bodies[bi];
                    if xi < b.x0 {
                        if b.x0 < next_end { next_end = b.x0; }
                    } else if xi < b.x1 {
                        found = Some(bi);
                        if b.x1 < next_end { next_end = b.x1; }
                        break;
                    }
                }
                span_top = found;
                span_end = next_end;
            }
            let cur = unsafe { *row_ptr.add(x) };
            let out = match span_top {
                None => darken_fast(cur, shade_wall_bare(xi)),
                Some(bi) => {
                    let t = bodies[bi].idx as usize;
                    let vt = &all_wins[active[t] as usize];
                    let inset = row_insets[t];
                    if vt.fade == 255 && xi >= vt.x + inset && xi < vt.x + vt.w as i32 - inset {
                        let over = if vt.focused { 0 } else { shade_focused(xi, t, false) };
                        if over == 0 { cur } else { darken_fast(cur, over) }
                    } else {
                        let cover = (vt.cover(xi, yi) as u32 * vt.fade as u32 / 255) as u8;
                        let over = if vt.focused { 0 } else { shade_focused(xi, t, false) };
                        if cover == 255 {
                            if over == 0 { cur } else { darken_fast(cur, over) }
                        } else if (has_below & (1u64 << t)) == 0 {
                            let under = darken_fast(wall(x), shade_wall(xi));
                            darken_fast(shape::blend(cur, under, cover), over)
                        } else {
                            // Down the stack: each window below with its own corner coverage.
                            let mut layers = [(0u32, 0u8); 4];
                            let mut depth = 0;
                            let mut from_bi = bi + 1;
                            let mut under = loop {
                                let mut hit = None;
                                for bj in from_bi..n_bodies {
                                    let b = bodies[bj];
                                    if xi >= b.x0 && xi < b.x1 { hit = Some(bj); break; }
                                }
                                let Some(bj) = hit else {
                                    break darken_fast(wall(x), shade_wall(xi));
                                };
                                let b = bodies[bj].idx as usize;
                                let vb = &all_wins[active[b] as usize];
                                let c = darken_fast(crate::selected_pixel(x, y, w, h, vb.id, scene), shade_focused(xi, b, true));
                                let k = (vb.cover(xi, yi) as u32 * vb.fade as u32 / 255) as u8;
                                if k == 255 || depth == layers.len() { break c; }
                                layers[depth] = (c, k); depth += 1; from_bi = bj + 1;
                            };
                            while depth > 0 { depth -= 1; let (c, k) = layers[depth]; under = shape::blend(c, under, k); }
                            darken_fast(shape::blend(cur, under, cover), over)
                        }
                    }
                }
            };
            if out != cur { unsafe { *row_ptr.add(x) = out; } }
        }
    }
    split(2, t2);
}
