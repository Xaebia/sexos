// SPDX-License-Identifier: GPL-3.0-only
//! Display's real decoration pass (servers/sexdisplay/src/decor.rs) over a
//! flat reference compositor: rounded corners show what is under a window,
//! shadows fall where the stacking says, partial row redraws match full ones,
//! and the plain look leaves every pixel alone. Set DECOR_PREVIEW=path.ppm to
//! write a picture of the test desktop.
#![allow(dead_code)]
extern crate self as sex_graphics;
extern crate self as sex_pdx;
#[path = "../crates/sex-pdx/src/window_motion.rs"]
pub mod window_motion;
#[path = "../crates/sex-graphics/src/window_shape.rs"]
pub mod window_shape;
#[path = "../servers/sexdisplay/src/decor_lut.rs"]
pub mod decor_lut;

pub const MAX_FB_W: usize = 1920;

mod surface_lifecycle {
    pub const MAX_SURFACES: usize = 32;
    #[derive(Clone, Copy, Default)]
    pub struct Surface { pub active: bool, pub surface_id: u64, pub owner_pd: u32, pub x: i32, pub y: i32, pub w: u32, pub h: u32, pub color: u32 }
}
mod damage {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Rect { pub x: usize, pub y: usize, pub right: usize, pub bottom: usize }
}
mod organza_out {
    pub fn active() -> bool { false }
    pub fn pending() -> bool { false }
    pub fn take(_: usize, _: usize, _: usize) {}
}
mod wallpaper_mark {
    pub fn span(_: usize, _: usize, _: usize) -> Option<(usize, usize)> { None }
    pub fn pixel(_: usize, _: usize, _: usize, _: usize, back: u32) -> u32 { back }
}
mod scene {
    use crate::surface_lifecycle::{Surface, MAX_SURFACES};
    #[derive(Clone, Copy)]
    pub struct Metrics(pub u32);
    impl Metrics { pub fn scale(&self) -> u32 { self.0 } pub fn bar(&self) -> u32 { 28 * self.0 } }
    pub struct Groups;
    impl Groups {
        pub fn raised_focus(&self, _: &[Surface], focused: u64) -> u64 { focused }
        pub fn independent(&self, s: &Surface) -> bool { s.active }
        /// Production clamp (surface_groups::rect_below): origin clamped, extent kept.
        pub fn rect(&self, s: &Surface, w: usize, h: usize) -> (usize, usize, usize, usize) {
            let x = (s.x.max(0) as usize).min(w.saturating_sub(1));
            let y = (s.y.max(crate::BAR as i32) as usize).min(h.saturating_sub(1));
            (x, y, (s.w as usize).min(w.saturating_sub(x)), (s.h as usize).min(h.saturating_sub(y)))
        }
    }
    pub struct SceneSnapshot { pub surfaces: [Surface; MAX_SURFACES], pub groups: Groups, pub metrics: Metrics, pub focus: u64, pub bar_visible_h: u32 }
}
#[path = "../servers/sexdisplay/src/decor.rs"]
mod decor;

use scene::SceneSnapshot;
use surface_lifecycle::Surface;

const W: usize = 640;
const H: usize = 400;
const BAR: usize = 28;
const TITLE: i32 = 26;

fn bg(y: usize, h: usize) -> u32 {
    let t = (y * 255 / h.max(1)) as u32;
    let ch = |a: u32, b: u32| (a * (255 - t) + b * t) / 255;
    (ch(0x33, 0x1C) << 16) | (ch(0x2E, 0x19) << 8) | ch(0x2F, 0x19)
}
/// Window colour at a pixel: a title bar on top of a body.
fn paint(s: &Surface, y: usize) -> u32 { if (y as i32) < s.y + TITLE { 0x00_1E1E2E } else { s.color } }
fn holds(s: &Surface, x: usize, y: usize) -> bool {
    let (sx, sy, sw, sh) = scene::Groups.rect(s, W, H);
    s.active && x >= sx && y >= sy && x < sx + sw && y < sy + sh
}
/// Focused first, then slot order: the production winner rule.
fn winner(scene: &SceneSnapshot, x: usize, y: usize) -> Option<&Surface> {
    scene.surfaces.iter().find(|s| s.surface_id == scene.focus && holds(s, x, y))
        .or_else(|| scene.surfaces.iter().find(|s| s.surface_id != scene.focus && holds(s, x, y)))
}
fn composite_pixel_selected(x: usize, y: usize, _w: usize, _h: usize, back: u32, _focus: u64, selected: Option<u64>, scene: &SceneSnapshot) -> u32 {
    scene.surfaces.iter().find(|s| s.active && Some(s.surface_id) == selected && holds(s, x, y)).map_or(back, |s| paint(s, y))
}
fn selected_row_start() {}
fn selected_pixel(x: usize, y: usize, w: usize, h: usize, id: u64, scene: &SceneSnapshot) -> u32 {
    composite_pixel_selected(x, y, w, h, bg(y, h), scene.focus, Some(id), scene)
}
fn raster(scene: &SceneSnapshot, fb: &mut [u32], y: usize, x0: usize, x1: usize) {
    for x in x0..x1 { fb[y * W + x] = winner(scene, x, y).map_or(bg(y, H), |s| paint(s, y)); }
}
fn render(scene: &SceneSnapshot) -> Vec<u32> {
    let mut fb = vec![0u32; W * H];
    for y in BAR..H { raster(scene, &mut fb, y, 0, W); decor::row(fb.as_mut_ptr(), y, 0, W, W, H, scene); }
    fb
}
fn win(id: u64, x: i32, y: i32, w: u32, h: u32, color: u32) -> Surface {
    Surface { active: true, surface_id: id, owner_pd: 20 + id as u32, x, y, w, h, color }
}
/// Two tiles side by side (6 px gap) and a floating focused window over them.
fn desktop() -> SceneSnapshot {
    let mut surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    surfaces[0] = win(1, 8, 36, 305, 356, 0x00_2A2B3C);
    surfaces[1] = win(2, 319, 36, 313, 356, 0x00_303446);
    surfaces[2] = win(3, 180, 120, 280, 180, 0x00_F5E0DC);
    SceneSnapshot { surfaces, groups: scene::Groups, metrics: scene::Metrics(1), focus: 3, bar_visible_h: BAR as u32 }
}
fn dark(c: u32) -> u32 { ((c >> 16) & 255) + ((c >> 8) & 255) + (c & 255) }

#[test]
fn corners_show_the_wallpaper_and_bodies_are_untouched() {
    let _g = lock();
    decor::set_effects(true);
    let scene = desktop();
    let fb = render(&scene);
    // Top-left pixel of the left tile is wallpaper (a little shaded), not the title bar.
    let corner = fb[36 * W + 8];
    assert_ne!(corner, 0x00_1E1E2E);
    assert!(dark(corner) <= dark(bg(36, H)) && dark(corner) + 60 > dark(bg(36, H)), "corner {corner:06x}");
    // Middle of a body and a title bar are exactly the window.
    assert_eq!(fb[300 * W + 60], 0x00_2A2B3C);
    assert_eq!(fb[40 * W + 100], 0x00_1E1E2E);
    assert_eq!(fb[200 * W + 300], 0x00_F5E0DC);
}

#[test]
fn focused_window_casts_onto_windows_below_and_rests_only_on_wallpaper() {
    let _g = lock();
    decor::set_effects(true);
    let scene = desktop();
    let fb = render(&scene);
    // Just under the floating window, over the left tile: darker than the tile.
    let under = fb[(120 + 180 + 4) * W + 250];
    assert!(dark(under) < dark(0x00_2A2B3C), "shadow over tile {under:06x}");
    // Far from the floating window the tile is untouched.
    assert_eq!(fb[380 * W + 30], 0x00_2A2B3C);
    // The gap between the tiles is wallpaper with both resting shadows.
    let gap = fb[60 * W + 315];
    assert!(dark(gap) < dark(bg(60, H)), "gap shadow {gap:06x}");
    // The focused window's corner shows the tile beneath (blended), not the wallpaper.
    let fc = fb[120 * W + 180];
    assert!(dark(fc) < dark(0x00_F5E0DC));
}

#[test]
fn partial_row_redraws_match_a_full_frame() {
    let _g = lock();
    decor::set_effects(true);
    let scene = desktop();
    let full = render(&scene);
    let mut part = vec![0u32; W * H];
    for y in BAR..H {
        let mut x = 0;
        for step in [7usize, 64, 1, 130, 33, 200, 205] {
            let end = (x + step).min(W);
            raster(&scene, &mut part, y, x, end);
            decor::row(part.as_mut_ptr(), y, x, end, W, H, &scene);
            x = end;
        }
        assert_eq!(x, W);
    }
    for i in BAR * W..W * H { assert_eq!(full[i], part[i], "pixel {} {}", i % W, i / W); }
}

#[test]
fn plain_look_leaves_every_pixel_alone() {
    let _g = lock();
    let scene = desktop();
    assert!(decor::set_effects(false));
    let plain = render(&scene);
    decor::set_effects(true);
    for y in BAR..H { for x in 0..W { assert_eq!(plain[y * W + x], winner(&scene, x, y).map_or(bg(y, H), |s| paint(s, y))); } }
    let r = damage::Rect { x: 100, y: 100, right: 120, bottom: 110 };
    assert_eq!(decor::grow(r, W, H, BAR, 1), damage::Rect { x: 100 - decor::margin(1), y: 100 - decor::margin(1), right: 120 + decor::margin(1), bottom: 110 + decor::margin(1) });
    decor::set_effects(false);
    assert_eq!(decor::grow(r, W, H, BAR, 1), r);
    decor::set_effects(true);
}

#[test]
fn a_screen_filling_window_stays_square_and_casts_nothing() {
    let _g = lock();
    decor::set_effects(true);
    let mut scene = desktop();
    scene.surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    scene.surfaces[0] = win(9, 0, BAR as i32, W as u32, (H - BAR) as u32, 0x00_445566);
    scene.focus = 9;
    let fb = render(&scene);
    assert_eq!(fb[BAR * W], 0x00_1E1E2E);
    assert_eq!(fb[(H - 1) * W + W - 1], 0x00_445566);
}

#[test]
fn stacked_corners_show_the_wallpaper_not_the_window_below() {
    let _g = lock();
    decor::set_effects(true);
    let mut scene = desktop();
    scene.surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    scene.surfaces[0] = win(1, 100, 100, 200, 150, 0x00_445566);
    scene.surfaces[1] = win(2, 100, 100, 260, 200, 0x00_778899);
    scene.focus = 0;
    let fb = render(&scene);
    let c = fb[100 * W + 100];
    assert_ne!(c, 0x00_1E1E2E, "lower window's square title corner shows through");
    assert!(dark(c) <= dark(bg(100, H)));
}

#[test]
fn off_screen_origin_uses_the_drawn_rectangle() {
    let _g = lock();
    decor::set_effects(true);
    let mut scene = desktop();
    scene.surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    scene.surfaces[0] = win(1, -20, 100, 100, 100, 0x00_445566);
    scene.focus = 1;
    let fb = render(&scene);
    // Drawn across x=0..100: no shadow inside it at x=90, and the drawn corner is rounded.
    assert_eq!(fb[150 * W + 90], 0x00_445566);
    assert!(dark(fb[150 * W + 101]) < dark(bg(150, H)));
    assert_ne!(fb[199 * W + 99], 0x00_445566);
}

#[test]
fn an_opening_window_fades_in_with_its_shadow() {
    let _g = lock();
    decor::set_effects(true);
    let scene = desktop();
    decor::opened(3, 1000);
    decor::set_now(1000);
    let start = render(&scene);
    // Fully transparent at the start: the tile under it shows (plus no shadow).
    assert_eq!(start[200 * W + 300], 0x00_2A2B3C);
    decor::set_now(1000 + window_motion::DURATION / 4);
    let mid = render(&scene)[200 * W + 300];
    assert!(mid != 0x00_2A2B3C && mid != 0x00_F5E0DC, "half way {mid:06x}");
    decor::set_now(1000 + window_motion::DURATION);
    assert_eq!(render(&scene)[200 * W + 300], 0x00_F5E0DC);
    decor::opened(3, 2000);
    assert!(decor::clear_fades());
    decor::set_now(2000);
    assert_eq!(render(&scene)[200 * W + 300], 0x00_F5E0DC);
}

#[test]
fn windows_fading_in_together_show_the_wallpaper_at_first() {
    let _g = lock();
    decor::set_effects(true);
    let scene = desktop();
    decor::opened(1, 5000);
    decor::opened(3, 5000);
    decor::set_now(5000);
    let fb = render(&scene);
    // Inside both windows: neither is visible yet, so the wallpaper shows.
    assert_eq!(fb[200 * W + 250], bg(200, H));
    assert!(decor::clear_fades());
}

#[test]
fn preview() {
    let _g = lock();
    decor::set_effects(true);
    let Ok(path) = std::env::var("DECOR_PREVIEW") else { return };
    let fb = render(&desktop());
    let mut out = format!("P6\n{W} {H}\n255\n").into_bytes();
    for y in 0..H { for x in 0..W {
        let c = if y < BAR { 0x00_2A2526 } else { fb[y * W + x] };
        out.extend_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8]);
    } }
    std::fs::write(path, out).unwrap();
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Unoptimized, zero-culling per-pixel oracle matching the exact mathematical
/// specification of `decor::row` (rounded corners, 9-slice shadows, fades,
/// z-order stack walk, and launcher overlay).
fn reference_render(scene: &SceneSnapshot, w: usize, h: usize) -> Vec<u32> {
    use window_shape::{self as shape, Shadow};
    #[derive(Clone, Copy)]
    struct RefWin { id: u64, x: i32, y: i32, w: u32, h: u32, r: u32, shadow: Shadow, focused: bool, fade: u8 }
    impl RefWin {
        fn holds(&self, x: i32, y: i32) -> bool {
            x >= self.x && y >= self.y && x < self.x + self.w as i32 && y < self.y + self.h as i32
        }
        fn cover(&self, x: i32, y: i32) -> u8 {
            let (lx, ly) = (x - self.x, y - self.y);
            decor_lut::corner_coverage(lx, ly, self.w, self.h, self.r)
                .unwrap_or_else(|| shape::coverage(lx, ly, self.w, self.h, self.r))
        }
        fn shade(&self, x: i32, y: i32) -> u8 {
            decor_lut::shadow_alpha_9slice(
                x - self.x, y - self.y, self.w, self.h, self.r,
                self.shadow.spread, self.shadow.offset_y, self.shadow.alpha,
            )
        }
    }

    let scale = scene.metrics.scale().max(1);
    let bar = scene.bar_visible_h as i32;
    let focus = scene.groups.raised_focus(&scene.surfaces, scene.focus);
    let mut wins = Vec::new();
    let mut overlay: Option<RefWin> = None;
    for pass in 0..2 {
        for s in scene.surfaces.iter() {
            if !s.active || s.w == 0 || s.h == 0 || (s.surface_id == focus) != (pass == 0) { continue; }
            if s.surface_id == 0x90 { continue; }
            if !scene.groups.independent(s) { continue; }
            let (rx, ry, rw, rh) = scene.groups.rect(s, w, h);
            if rw == 0 || rh == 0 { continue; }
            let (sx, sy, sw, sh) = (rx as i32, ry as i32, rw as u32, rh as u32);
            if s.owner_pd == 3 && s.surface_id == 152 {
                overlay = Some(RefWin { id: s.surface_id, x: sx, y: sy, w: sw, h: sh, r: 0, shadow: Shadow { spread: 0, offset_y: 0, alpha: 0 }, focused: false, fade: 255 });
                continue;
            }
            let focused = pass == 0;
            let full = sx <= 0 && sy <= bar && sx + sw as i32 >= w as i32 && sy + sh as i32 >= h as i32;
            let shadow = if full { Shadow { spread: 0, offset_y: 0, alpha: 0 } }
                else if focused { shape::FOCUSED.scaled(scale) } else { shape::RESTING.scaled(scale) };
            let f = decor::fade(s.surface_id);
            let shadow = Shadow { alpha: (shadow.alpha as u32 * f as u32 / 255) as u8, ..shadow };
            wins.push(RefWin { id: s.surface_id, x: sx, y: sy, w: sw, h: sh, r: if full { 0 } else { shape::radius(scale, sw, sh) }, shadow, focused, fade: f });
        }
    }

    let mut fb = vec![0u32; w * h];
    let mut rects = [(0usize, 0usize, 0usize, 0usize); surface_lifecycle::MAX_SURFACES];
    for (idx, s) in scene.surfaces.iter().enumerate() {
        if s.active { rects[idx] = scene.groups.rect(s, w, h); }
    }
    let rect_holds = |idx: usize, x: usize, y: usize| -> bool {
        let (sx, sy, sw, sh) = rects[idx];
        scene.surfaces[idx].active && x >= sx && y >= sy && x < sx + sw && y < sy + sh
    };
    let mut win_surf = Vec::with_capacity(wins.len());
    for v in &wins {
        win_surf.push(scene.surfaces.iter().position(|s| s.active && s.surface_id == v.id).unwrap());
    }
    let mut order = Vec::new();
    for pass in 0..2 {
        for (idx, s) in scene.surfaces.iter().enumerate() {
            if s.active && (s.surface_id == scene.focus) == (pass == 0) { order.push(idx); }
        }
    }
    for y in BAR..h {
        let yi = y as i32;
        let back = bg(y, h);
        for x in 0..w {
            let xi = x as i32;
            let cur = order.iter().copied()
                .find(|&idx| rect_holds(idx, x, y))
                .map_or(back, |idx| paint(&scene.surfaces[idx], y));
            if overlay.is_some_and(|o| o.holds(xi, yi)) {
                fb[y * w + x] = cur;
                continue;
            }
            let shade_under = |below: Option<usize>| -> u8 {
                let mut a = 0u8;
                for (i, v) in wins.iter().enumerate() {
                    if v.shadow.alpha == 0 || below == Some(i) { continue; }
                    let casts = match below { None => true, Some(b) => v.focused && i < b };
                    if casts && v.cover(xi, yi) == 0 { a = shape::stack(a, v.shade(xi, yi)); }
                }
                a
            };
            let top = wins.iter().position(|v| v.holds(xi, yi));
            fb[y * w + x] = match top {
                None => shape::darken(cur, shade_under(None)),
                Some(t) => {
                    let cover = (wins[t].cover(xi, yi) as u32 * wins[t].fade as u32 / 255) as u8;
                    let over = if wins[t].focused { 0 } else { shade_under(Some(t)) };
                    if cover == 255 {
                        shape::darken(cur, over)
                    } else {
                        let mut layers = [(0u32, 0u8); 4];
                        let mut depth = 0;
                        let mut from = t + 1;
                        let mut under = loop {
                            let Some(b) = wins[from..].iter().position(|v| v.holds(xi, yi)).map(|i| i + from) else {
                                break shape::darken(back, shade_under(None));
                            };
                            let si = win_surf[b];
                            let sel = if rect_holds(si, x, y) { paint(&scene.surfaces[si], y) } else { back };
                            let c = shape::darken(sel, shade_under(Some(b)));
                            let k = (wins[b].cover(xi, yi) as u32 * wins[b].fade as u32 / 255) as u8;
                            if k == 255 || depth == layers.len() { break c; }
                            layers[depth] = (c, k); depth += 1; from = b + 1;
                        };
                        while depth > 0 { depth -= 1; let (c, k) = layers[depth]; under = shape::blend(c, under, k); }
                        shape::darken(shape::blend(cur, under, cover), over)
                    }
                }
            };
        }
    }
    fb
}

fn render_with_frame_cache(scene: &SceneSnapshot, w: usize, h: usize) -> Vec<u32> {
    let mut fb = vec![0u32; w * h];
    decor::begin_frame(w, h, scene);
    for y in BAR..h {
        for x in 0..w {
            fb[y * w + x] = scene.surfaces.iter()
                .find(|s| s.active && s.surface_id == scene.focus && {
                    let (sx, sy, sw, sh) = scene.groups.rect(s, w, h);
                    x >= sx && y >= sy && x < sx + sw && y < sy + sh
                })
                .or_else(|| scene.surfaces.iter().find(|s| s.active && s.surface_id != scene.focus && {
                    let (sx, sy, sw, sh) = scene.groups.rect(s, w, h);
                    x >= sx && y >= sy && x < sx + sw && y < sy + sh
                }))
                .map_or(bg(y, h), |s| paint(s, y));
        }
        decor::row(fb.as_mut_ptr(), y, 0, w, w, h, scene);
    }
    decor::end_frame();
    fb
}

#[test]
fn thirty_stacked_windows_bit_exact_against_reference_at_1x_2x_3x() {
    let _g = lock();
    decor::set_effects(true);
    decor::clear_fades();
    for scale in [1u32, 2, 3] {
        let mut surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
        for i in 0..30usize {
            let id = (i + 1) as u64;
            let x = 8 + ((i as i32) * 19) % 360;
            let y = 32 + ((i as i32) * 11) % 190;
            let ww = 180 + ((i as u32 * 23) % 110);
            let hh = 120 + ((i as u32 * 17) % 80);
            let color = ((((i * 53 + 40) & 0xFF) as u32) << 16)
                | ((((i * 97 + 60) & 0xFF) as u32) << 8)
                | (((i * 131 + 80) & 0xFF) as u32);
            surfaces[i] = win(id, x, y, ww, hh, color);
        }
        let scene = SceneSnapshot {
            surfaces,
            groups: scene::Groups,
            metrics: scene::Metrics(scale),
            focus: 17,
            bar_visible_h: BAR as u32,
        };
        let got = render_with_frame_cache(&scene, W, H);
        let want = reference_render(&scene, W, H);
        for y in BAR..H {
            for x in 0..W {
                assert_eq!(got[y * W + x], want[y * W + x],
                    "30-window scale={scale} mismatch at ({x},{y}): got={:06x} want={:06x}",
                    got[y * W + x], want[y * W + x]);
            }
        }
    }
}

#[test]
fn complex_overlaps_fades_corners_overlay_and_partial_strips_match_reference() {
    let _g = lock();
    decor::set_effects(true);
    decor::clear_fades();
    let mut surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    // Stacked overlapping windows, tiny windows, off-screen origin, and launcher overlay.
    surfaces[0] = win(1, 20, 40, 320, 260, 0x00_2A2B3C);
    surfaces[1] = win(2, 160, 90, 280, 240, 0x00_3A4B5C);
    surfaces[2] = win(3, 280, 120, 240, 190, 0x00_6A5B4C);
    surfaces[3] = win(4, 150, 80, 14, 14, 0x00_AA8866); // tiny corner-saturated window
    surfaces[4] = win(5, -15, 160, 90, 100, 0x00_557799); // off-screen origin
    surfaces[5] = win(6, 100, 100, 200, 150, 0x00_F5E0DC); // focused window
    surfaces[6] = win(7, 100, 100, 220, 160, 0x00_99AACC); // aligned corner below
    surfaces[7] = win(8, 100, 100, 240, 170, 0x00_88BB99); // 3rd aligned corner
    surfaces[8] = win(9, 100, 100, 260, 180, 0x00_CCAA77); // 4th aligned corner
    surfaces[9] = win(10, 100, 100, 280, 190, 0x00_DD99BB); // 5th aligned corner (depth cap)
    // Launcher overlay (owner_pd = 3, surface_id = 152) partially covering windows & shadows.
    surfaces[10] = Surface { active: true, surface_id: 152, owner_pd: 3, x: 240, y: 140, w: 120, h: 100, color: 0x00_112233 };
    let scene = SceneSnapshot { surfaces, groups: scene::Groups, metrics: scene::Metrics(1), focus: 6, bar_visible_h: BAR as u32 };

    // Test at multiple fade states (0%, 25%, 50%, 100%) with multiple simultaneous fades.
    decor::opened(6, 1000);
    decor::opened(7, 1000);
    decor::opened(8, 1000);
    decor::opened(9, 1000);
    decor::opened(10, 1000);
    for frac in [0u64, 4, 2, 1] {
        let now = if frac == 0 { 1000 } else { 1000 + window_motion::DURATION / frac };
        decor::set_now(now);
        let want = reference_render(&scene, W, H);
        let full = render_with_frame_cache(&scene, W, H);
        assert_eq!(full, want, "full mismatch at now={now}");

        // Also verify misaligned partial row strips across 64-bit word boundaries.
        let mut part = vec![0u32; W * H];
        decor::begin_frame(W, H, &scene);
        for y in BAR..H {
            let mut x = 0usize;
            for step in [1usize, 62, 2, 63, 1, 65, 130, 31, 97, 188] {
                let end = (x + step).min(W);
                raster(&scene, &mut part, y, x, end);
                decor::row(part.as_mut_ptr(), y, x, end, W, H, &scene);
                x = end;
            }
            assert_eq!(x, W);
        }
        decor::end_frame();
        for y in BAR..H {
            for x in 0..W {
                assert_eq!(part[y * W + x], want[y * W + x], "partial mismatch at ({x},{y}) now={now}");
            }
        }
    }
    decor::clear_fades();
}

#[test]
fn unfocused_only_stack_and_unaligned_damage_windows_match_reference() {
    let _g = lock();
    decor::set_effects(true);
    decor::clear_fades();
    let mut surfaces = [Surface::default(); surface_lifecycle::MAX_SURFACES];
    for i in 0..20usize {
        let id = (i + 1) as u64;
        surfaces[i] = win(id, 40 + (i as i32) * 15, 50 + (i as i32) * 8, 220, 140, 0x00_203040 + (i as u32) * 0x050307);
    }
    // focus = 0: NO focused window, resting shadows only!
    let scene = SceneSnapshot { surfaces, groups: scene::Groups, metrics: scene::Metrics(1), focus: 0, bar_visible_h: BAR as u32 };
    let want = reference_render(&scene, W, H);
    let got = render_with_frame_cache(&scene, W, H);
    assert_eq!(got, want);
}
