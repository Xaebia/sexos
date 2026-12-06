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
    fn holds(&self, x: i32, y: i32) -> bool { x >= self.x && y >= self.y && x < self.x + self.w as i32 && y < self.y + self.h as i32 }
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
    let bar = scene.metrics.bar() as i32;
    let (yi, x0i, x1i) = (y as i32, x0 as i32, x1 as i32);
    let t0 = cycles_now();
    // The windows and their shadows are the same for every row of a frame:
    // gathered once per frame (begin_frame), then filtered by row.
    let cached = unsafe { &*core::ptr::addr_of!(FRAME_WINS) };
    let mut local = FrameWins::EMPTY;
    let frame = if cached.valid && cached.w == w && cached.h == h { cached } else { gather(&mut local, w, h, scale, bar, scene); &local };
    let overlay = frame.overlay;
    let mut wins = [Win::EMPTY; MAX_SURFACES];
    let mut n = 0;
    // Below an opaque window filling the work area nothing shows: its rows skip
    // every window under it (their shadows and corners land on covered pixels).
    let n_rows = if frame.cut < frame.n && yi >= frame.cut_y { frame.cut } else { frame.n };
    for v in &frame.wins[..n_rows] {
        let reach = v.shadow.reach() as i32;
        if yi < v.y - reach || yi >= v.y + v.h as i32 + reach { continue; }
        wins[n] = *v; n += 1;
    }
    split(0, t0);
    if n == 0 { return; }
    decorate_row(fb, y, x0, x1, w, h, scene, &wins[..n], overlay);
}

/// This frame's decorated windows in winner order (raised focus first).
/// `cut`: the windows from the first opaque, unfaded one filling the work area
/// (`cut_y` down) onwards are hidden by it; `n` when there is none.
struct FrameWins { valid: bool, w: usize, h: usize, n: usize, cut: usize, cut_y: i32, wins: [Win; MAX_SURFACES], overlay: Option<Win> }
impl FrameWins { const EMPTY: Self = Self { valid: false, w: 0, h: 0, n: 0, cut: 0, cut_y: 0, wins: [Win::EMPTY; MAX_SURFACES], overlay: None }; }
static mut FRAME_WINS: FrameWins = FrameWins::EMPTY;
/// Display's render of one immutable scene: rows share one gathering of the
/// windows until end_frame. Without it each row gathers its own.
pub fn begin_frame(w: usize, h: usize, scene: &crate::scene::SceneSnapshot) {
    let frame = unsafe { &mut *core::ptr::addr_of_mut!(FRAME_WINS) };
    frame.valid = false;
    if !effects() || w == 0 || h == 0 { return; }
    gather(frame, w, h, scene.metrics.scale().max(1), scene.metrics.bar() as i32, scene);
}
pub fn end_frame() { unsafe { (*core::ptr::addr_of_mut!(FRAME_WINS)).valid = false; } }
/// Frame cost by stage for [display.frame.cost] `parts=` (cycles): 0 prepare,
/// 1 SilkBar strip rows, 2 passes over the body (glass, panels, menus, cursor),
/// 3 output buffer wait and catch-up, 4 the whole publication (3 included).
static mut PARTS: [u64; 5] = [0; 5];
pub fn part(slot: usize, start: u64) { unsafe { let p = &mut *core::ptr::addr_of_mut!(PARTS); p[slot] = p[slot].wrapping_add(cycles_now().wrapping_sub(start)); } }
pub fn take_parts() -> [u64; 5] { unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(PARTS)) } }
/// Decoration cycles by part for the frame-cost report: 0 gather, 1 mark, 2 pixels.
static mut SPLIT: [u64; 3] = [0; 3];
fn split(slot: usize, start: u64) { unsafe { (*core::ptr::addr_of_mut!(SPLIT))[slot] = (*core::ptr::addr_of!(SPLIT))[slot].wrapping_add(cycles_now().wrapping_sub(start)); } }
pub fn take_split() -> [u64; 3] { unsafe { core::mem::take(&mut *core::ptr::addr_of_mut!(SPLIT)) } }

fn gather(frame: &mut FrameWins, w: usize, h: usize, scale: u32, bar: i32, scene: &crate::scene::SceneSnapshot) {
    let focus = scene.groups.raised_focus(&scene.surfaces, scene.focus);
    let wins = &mut frame.wins;
    let mut n = 0;
    let mut overlay: Option<Win> = None;
    let mut cut: Option<(usize, i32)> = None;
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
                if full && fade == 255 && cut.is_none() { cut = Some((n + 1, sy)); }
                n += 1;
            }
        }
    }
    (frame.cut, frame.cut_y) = cut.unwrap_or((n, 0));
    frame.n = n; frame.overlay = overlay; frame.w = w; frame.h = h; frame.valid = true;
}

fn decorate_row(fb: *mut u32, y: usize, x0: usize, x1: usize, w: usize, h: usize, scene: &crate::scene::SceneSnapshot, wins: &[Win], overlay: Option<Win>) {
    let (yi, x0i, x1i) = (y as i32, x0 as i32, x1 as i32);
    let t1 = cycles_now();
    // Mark the pixels that may change: shadow bands and corner arcs.
    let mut mark = [0u64; WORDS];
    let mut any = false;
    let mut set = |a: i32, b: i32| {
        let (a, b) = (a.max(x0i) as usize, b.min(x1i).max(0) as usize);
        // Whole words at a time: bits a..b.
        let mut x = a;
        while x < b {
            let word_end = ((x / 64 + 1) * 64).min(b);
            let n = word_end - x;
            mark[x / 64] |= (if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << (x % 64) });
            any = true;
            x = word_end;
        }
    };
    for v in wins {
        let reach = v.shadow.reach() as i32;
        let ly = yi - v.y;
        if ly < 0 || ly >= v.h as i32 {
            if v.shadow.alpha != 0 { set(v.x - reach, v.x + v.w as i32 + reach); }
        } else {
            let inset = if v.fade < 255 {
                v.w as i32 / 2 + 1
            } else {
                crate::decor_lut::corner_row_inset(ly, v.w, v.h, v.r)
                    .unwrap_or_else(|| shape::row_inset(ly, v.w, v.h, v.r)) as i32
            };
            if v.shadow.alpha != 0 || inset != 0 {
                set(v.x - reach, v.x + inset);
                set(v.x + v.w as i32 - inset, v.x + v.w as i32 + reach);
            }
        }
    }
    split(1, t1);
    if !any { return; }
    let t2 = cycles_now();
    crate::selected_row_start();
    let back = crate::bg(y, h);
    let marked = crate::wallpaper_mark::span(y, w, h).is_some();
    let wall = |x: usize| if marked { crate::wallpaper_mark::pixel(x, y, w, h, back) } else { back };
    // Shadow on whatever lies under window `below` (None = wallpaper).
    let shade_under = |x: i32, below: Option<usize>| -> u8 {
        let mut a = 0u8;
        for (i, v) in wins.iter().enumerate() {
            if v.shadow.alpha == 0 || below == Some(i) { continue; }
            // Over a window only the focused one (on top) casts.
            let casts = match below { None => true, Some(b) => v.focused && i < b };
            if casts && v.cover(x, yi) == 0 { a = shape::stack(a, v.shade(x, yi)); }
        }
        a
    };
    let row_ptr = unsafe { fb.add(y * w) };
    // Fading focused window on top: inside its fully covered span, over a
    // settled window's fully covered span, the general path below reduces to
    // blend(cur, under, fade) with no shadow (only the focused window casts on
    // a window, and it covers these pixels). Same numbers, without the
    // per-pixel coverage and shadow walk.
    let mut held = [(0u8, 0i32); MAX_SURFACES];
    let mut n_held = 0;
    let mut fast = (0i32, 0i32);
    let mut wall_ok = false;
    if let Some(f) = wins.first().filter(|f| f.focused && f.fade < 255 && yi >= f.y && yi < f.y + f.h as i32) {
        let inset = shape::row_inset(yi - f.y, f.w, f.h, f.r) as i32;
        fast = (f.x + inset, f.x + f.w as i32 - inset);
        // Windows below that cast on others: none may sit above the one read.
        let caster = wins.iter().skip(1).position(|v| v.focused).map_or(wins.len(), |i| i + 1);
        wall_ok = caster == wins.len() && wins.len() <= MAX_SURFACES;
        for (i, v) in wins.iter().enumerate().take(caster.min(MAX_SURFACES)).skip(1) {
            if yi >= v.y && yi < v.y + v.h as i32 { held[n_held] = (i as u8, shape::row_inset(yi - v.y, v.w, v.h, v.r) as i32); n_held += 1; }
        }
        if caster < wins.len() && wins[caster].focused && n_held < MAX_SURFACES {
            // Stop marker: a focused window below; pixels under it take the general path.
            held[n_held] = (caster as u8, 0); n_held += 1;
        }
    }
    // Some(Some(b)): a settled window's covered span; Some(None): wallpaper
    // (only when no focused window sits below); None: take the general path.
    let under_settled = |xi: i32| -> Option<Option<usize>> {
        for &(i, inset) in &held[..n_held] {
            let v = &wins[i as usize];
            if xi < v.x || xi >= v.x + v.w as i32 { continue; }
            if v.focused || v.fade < 255 { return None; }
            return (xi >= v.x + inset && xi < v.x + v.w as i32 - inset).then_some(Some(i as usize));
        }
        wall_ok.then_some(None)
    };
    // The answer of under_settled only changes at a window edge or inset, or
    // at a shadow band edge (for the wallpaper): runs up to the next one share it.
    let seg_end = |xi: i32| -> i32 {
        let mut end = fast.1;
        let mut edge = |e: i32| if e > xi && e < end { end = e; };
        for &(i, inset) in &held[..n_held] {
            let v = &wins[i as usize];
            let r = v.x + v.w as i32;
            edge(v.x); edge(v.x + inset); edge(r - inset); edge(r);
        }
        for v in wins.iter().skip(1) {
            let spread = v.shadow.spread as i32;
            let ly = yi - v.y - v.shadow.offset_y;
            if v.shadow.alpha == 0 || ly < -spread || ly >= v.h as i32 + spread { continue; }
            edge(v.x - spread); edge(v.x + v.w as i32 + spread);
        }
        end
    };
    // Whether any shadow band covers xi (else the wallpaper there is unshaded).
    let in_band = |xi: i32| wins.iter().skip(1).any(|v| {
        let spread = v.shadow.spread as i32;
        let ly = yi - v.y - v.shadow.offset_y;
        v.shadow.alpha != 0 && ly >= -spread && ly < v.h as i32 + spread && xi >= v.x - spread && xi < v.x + v.w as i32 + spread
    });
    // (end, kind): 0 general path, 1 window `seg_win`, 2 wallpaper, 3 shaded wallpaper.
    let (mut seg_to, mut seg_kind, mut seg_win) = (i32::MIN, 0u8, 0usize);
    // Pixels before `done` were painted as a run (all marked: a fading window
    // marks its whole rows).
    let mut done = 0usize;
    for word in x0 / 64..=(x1 - 1) / 64 {
        if (word + 1) * 64 <= done { continue; }
        let mut bits = mark[word];
        while bits != 0 {
            let x = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if x < x0 || x >= x1 || x < done { continue; }
            let xi = x as i32;
            if overlay.is_some_and(|o| o.holds(xi, yi)) { continue; }
            let cur = unsafe { core::ptr::read_volatile(row_ptr.add(x)) };
            if xi >= fast.0 && xi < fast.1 {
                if xi >= seg_to {
                    seg_to = seg_end(xi);
                    (seg_kind, seg_win) = match under_settled(xi) {
                        Some(Some(b)) => (1, b),
                        Some(None) => (if in_band(xi) { 3 } else { 2 }, 0),
                        None => (0, 0),
                    };
                }
                let run_end = (seg_to as usize).min(x1);
                let clear = overlay.is_none_or(|o| yi < o.y || yi >= o.y + o.h as i32 || o.x >= run_end as i32 || o.x + o.w as i32 <= xi);
                if (seg_kind == 1 || seg_kind == 2) && clear && run_end > x + 1 {
                    let fade = wins[0].fade;
                    for px in x..run_end {
                        let cur = unsafe { core::ptr::read_volatile(row_ptr.add(px)) };
                        let under = if seg_kind == 1 { crate::selected_pixel(px, y, w, h, wins[seg_win].id, scene) } else { wall(px) };
                        let out = shape::blend(cur, under, fade);
                        if out != cur { unsafe { core::ptr::write_volatile(row_ptr.add(px), out); } }
                    }
                    done = run_end;
                    continue;
                }
                if seg_kind != 0 {
                    let under = match seg_kind {
                        1 => crate::selected_pixel(x, y, w, h, wins[seg_win].id, scene),
                        2 => wall(x),
                        _ => shape::darken(wall(x), shade_under(xi, None)),
                    };
                    let out = shape::blend(cur, under, wins[0].fade);
                    if out != cur { unsafe { core::ptr::write_volatile(row_ptr.add(x), out); } }
                    continue;
                }
            }
            let top = wins.iter().position(|v| v.holds(xi, yi));
            let out = match top {
                None => shape::darken(cur, shade_under(xi, None)),
                Some(t) => {
                    let cover = (wins[t].cover(xi, yi) as u32 * wins[t].fade as u32 / 255) as u8;
                    let over = if wins[t].focused { 0 } else { shade_under(xi, Some(t)) };
                    if cover == 255 { shape::darken(cur, over) } else {
                        // Down the stack: each window below with its own corner coverage.
                        let mut layers = [(0u32, 0u8); 4];
                        let mut depth = 0;
                        let mut from = t + 1;
                        let mut under = loop {
                            let Some(b) = wins[from..].iter().position(|v| v.holds(xi, yi)).map(|i| i + from) else {
                                break shape::darken(wall(x), shade_under(xi, None));
                            };
                            let c = shape::darken(crate::selected_pixel(x, y, w, h, wins[b].id, scene), shade_under(xi, Some(b)));
                            let k = (wins[b].cover(xi, yi) as u32 * wins[b].fade as u32 / 255) as u8;
                            if k == 255 || depth == layers.len() { break c; }
                            layers[depth] = (c, k); depth += 1; from = b + 1;
                        };
                        while depth > 0 { depth -= 1; let (c, k) = layers[depth]; under = shape::blend(c, under, k); }
                        shape::darken(shape::blend(cur, under, cover), over)
                    }
                }
            };
            if out != cur { unsafe { core::ptr::write_volatile(row_ptr.add(x), out); } }
        }
    }
    split(2, t2);
}
