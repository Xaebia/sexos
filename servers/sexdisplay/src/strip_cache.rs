// SPDX-License-Identifier: GPL-3.0-only
//! The SilkBar strip of a full frame, reused while nothing it shows changed.
//!
//! `top_strip_pixel` lays out the bar's modules again for every pixel; the
//! strip cost about 35M cycles (15 ms) of every full frame on the x17 (v369
//! `[display.frame.cost] parts=`). A full frame now copies the last strip
//! when a hash of everything the strip reads is unchanged. Every 16th reuse
//! paints the strip fresh and compares: a difference means an input is
//! missing from the hash, is logged once (`[display.strip.cache]`) and after
//! three such misses reuse stops until the next boot.

use crate::scene::SceneSnapshot;
use silkbar_model::SilkBar;

/// A 1920-wide strip of up to 32 rows (240 KB, paid for by a smaller glyph
/// cache: Display must stay under service_restart's 2048 writable pages).
/// Larger strips are always painted.
const CAP: usize = 1920 * 32;
static mut PIXELS: [u32; CAP] = [0; CAP];
/// (hash, width, rows) of PIXELS, or None.
static mut HELD: Option<(u64, usize, usize)> = None;
static mut REUSED: u32 = 0;
/// Full frames that found the inputs changed since the held strip (clock tick, chip, menu...).
static mut CHANGED: u32 = 0;
/// Strips painted (not reused) since boot, for the periodic stats line.
static mut PAINTED: u32 = 0;
static mut MISSES: u32 = 0;
const VERIFY_EVERY: u32 = 16;
const MAX_MISSES: u32 = 3;

fn bytes<T>(v: &T) -> &[u8] {
    // Plain data read as bytes for hashing only; padding may differ run to
    // run, which can only cost a reuse, never show a stale strip.
    unsafe { core::slice::from_raw_parts((v as *const T) as *const u8, core::mem::size_of::<T>()) }
}
fn mix(h: u64, data: &[u8]) -> u64 {
    let mut h = h;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks { h = (h ^ u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29); }
    for &b in chunks.remainder() { h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3); }
    (h ^ data.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Everything `top_strip_pixel` reads, hashed (the open bar menu included:
/// its trigger is drawn lit).
fn key(bar: &SilkBar, lines: &[u8; 48], scene: &SceneSnapshot) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    // The bar minus its civil clock: the clock's health bookkeeping (observed
    // tick, turns) moves every loop, while the strip draws the clock only as
    // `lines`. Hashing the whole bar missed on every frame (x17 image 378).
    h = mix(h, bytes(&bar.layout));
    h = mix(h, bytes(&bar.workspaces));
    h = mix(h, bytes(&bar.chips));
    h = mix(h, bytes(&(bar.clock_hh, bar.clock_mm, bar.clock_ss, bar.civil_enabled, bar.selected_options_mask)));
    h = mix(h, bytes(&bar.bell_state));
    h = mix(h, bytes(&bar.phase1));
    h = mix(h, lines);
    h = mix(h, bytes(&scene.tokens));
    h = mix(h, bytes(&scene.metrics));
    h = mix(h, bytes(&(scene.focus, scene.width, scene.height, scene.bar_visible_h)));
    h = mix(h, bytes(&scene.blur_rows));
    h = mix(h, crate::surface_title(scene.focus).unwrap_or(b""));
    unsafe {
        h = mix(h, bytes(&*core::ptr::addr_of!(crate::PANEL_NOTICE)));
        h = mix(h, bytes(&*core::ptr::addr_of!(crate::PANEL_BATTERY)));
        h = mix(h, bytes(&*core::ptr::addr_of!(crate::TRAY_STATUS)));
        h = mix(h, bytes(&(*core::ptr::addr_of!(crate::SILKBAR_ANIM)).snapshot()));
    }
    h = mix(h, bytes(&crate::bg_apps::shown_state()));
    h = mix(h, bytes(&crate::silkbar_menus::active_kind()));
    h = mix(h, bytes(&(sex_pdx::desktop_look::theme(), sex_pdx::desktop_look::reduce_transparency())));
    h
}

/// Copies the held strip into rows 0..rows of `fb` when it is still current.
pub fn reuse(fb: *mut u32, w: usize, rows: usize, bar: &SilkBar, lines: &[u8; 48], scene: &SceneSnapshot) -> bool {
    let n = w * rows;
    if n == 0 || n > CAP { return false; }
    unsafe {
        if MISSES >= MAX_MISSES { return false; }
        let Some((held, hw, hr)) = HELD else { return false };
        if (hw, hr) != (w, rows) || held != key(bar, lines, scene) { CHANGED = CHANGED.wrapping_add(1); return false; }
        REUSED = REUSED.wrapping_add(1);
        if REUSED % 256 == 0 { report(); }
        if REUSED % VERIFY_EVERY == 0 { return false; }
        core::ptr::copy_nonoverlapping(core::ptr::addr_of!(PIXELS) as *const u32, fb, n);
    }
    true
}

/// Keeps rows 0..rows of `fb` (a strip just painted) for later full frames.
pub fn store(fb: *const u32, w: usize, rows: usize, bar: &SilkBar, lines: &[u8; 48], scene: &SceneSnapshot) {
    let n = w * rows;
    if n == 0 || n > CAP { return; }
    let k = key(bar, lines, scene);
    unsafe {
        let held = core::ptr::addr_of_mut!(PIXELS) as *mut u32;
        let fresh = core::slice::from_raw_parts(fb, n);
        if HELD == Some((k, w, rows)) && core::slice::from_raw_parts(held, n) != fresh {
            MISSES += 1;
            let first = (0..n).find(|&i| *held.add(i) != fresh[i]).unwrap_or(0);
            sex_pdx::serial_record!("[display.strip.cache] miss={} x={} y={} reuse={}", MISSES, first % w, first / w, (MISSES < MAX_MISSES) as u8);
        }
        core::ptr::copy_nonoverlapping(fb, held, n);
        HELD = Some((k, w, rows));
        PAINTED = PAINTED.wrapping_add(1);
        if PAINTED % 64 == 0 { report(); }
    }
}

/// painted = strips drawn (changed inputs, every 16th reuse re-checked, and
/// partial-frame strips); reused counts hits including the re-checked ones.
fn report() {
    unsafe { sex_pdx::serial_record!("[display.strip.cache] painted={} reused={} changed={} misses={}", PAINTED, REUSED, CHANGED, MISSES); }
}
