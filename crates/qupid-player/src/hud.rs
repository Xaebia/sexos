// SPDX-License-Identifier: GPL-3.0-only
//! Noir glass HUD, clickable/draggable scrub bar, PiP mini-player card, Sound DSP menu,
//! and Skip-Intro overlay for `qupid-player`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_episodes::segments::Segment;
use sex_font::Font;
use sex_media::audio_dsp::{AudioDspConfig, EqPreset};
use sex_media::{ScaleMode, ViewportRect};
use sex_theme::candy_ui::{
    draw_candy_button, fill_rounded_rect, ButtonState, ButtonStyle, CandyPalette,
};

pub const BG_CANVAS: u32 = 0x0007_090E;
pub const HUD_GLASS: u32 = 0x0010_1420;
pub const HUD_PANEL: u32 = 0x0015_1A2A;
pub const HUD_BORDER: u32 = 0x002A_3148;
pub const ACCENT_LAVENDER: u32 = 0x00C6_A0F6;
pub const ACCENT_MINT: u32 = 0x00A6_E3A1;
pub const TEXT_PRIMARY: u32 = 0x00F1_F5F9;
pub const TEXT_MUTED: u32 = 0x0094_A3B8;
pub const TEXT_DIM: u32 = 0x0064_748B;
pub const TRACK_BG: u32 = 0x0023_293F;
pub const TRACK_BUF: u32 = 0x003B_4466;

/// Interactive hit targets generated during HUD rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudHit {
    Back,
    PlayPause,
    SeekBack,
    SeekForward,
    ScrubBar { x: i32, w: i32 },
    Mute,
    VolumeBar { x: i32, w: i32 },
    ToggleScale,
    TogglePip,
    ToggleFullscreen,
    ToggleSoundMenu,
    PopOut,
    SkipSegment(u64),
    ExpandFromPip,
    ClosePip,
    VideoSurface,
}

#[derive(Clone, Copy, Debug)]
pub struct HitRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub kind: HudHit,
}

impl HitRect {
    #[inline]
    pub fn contains(&self, px: i32, py: i32) -> bool {
        px >= self.x && py >= self.y && px < self.x + self.w && py < self.y + self.h
    }
}

/// Snapshot of player state needed to paint the HUD.
pub struct HudState<'a> {
    pub title: &'a str,
    pub subtitle: &'a str,
    pub status_msg: &'a str,
    pub buffering: bool,
    pub buffer_pct: u8,
    pub error: Option<&'a str>,
    pub paused: bool,
    pub muted: bool,
    pub volume: u8,
    pub speed_pct: u32,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub buffered_ms: u64,
    pub scale_mode: ScaleMode,
    pub fullscreen: bool,
    pub show_back: bool,
    pub show_popout: bool,
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub hud_visible: bool,
    pub active_segment: Option<&'a Segment>,
    pub chapter_positions_ms: &'a [u64],
    pub sound_menu_row: Option<usize>,
    pub effects: &'a AudioDspConfig,
}

/// Format milliseconds as `MM:SS` or `H:MM:SS`.
pub fn format_time(ms: u64) -> String {
    let total_secs = ms / 1000;
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    if h > 0 {
        format!("{}:{:02}:{:02}", h, m, s)
    } else {
        format!("{:02}:{:02}", m, s)
    }
}

/// Alpha-blend a translucent dark pill directly onto `buf` without allocating.
pub fn fill_alpha_rect(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    color: u32,
    alpha: u8,
) {
    let x0 = x.max(0) as usize;
    let y0 = y.max(0) as usize;
    let x1 = (x + w).min(bw as i32).max(0) as usize;
    let y1 = (y + h).min(bh as i32).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let a = alpha as u32;
    let inv = 255 - a;
    let sr = (color >> 16) & 0xFF;
    let sg = (color >> 8) & 0xFF;
    let sb = color & 0xFF;
    for py in y0..y1 {
        let row = py * bw;
        if row + x1 > buf.len() {
            break;
        }
        for px in x0..x1 {
            let dst = buf[row + px];
            let dr = (dst >> 16) & 0xFF;
            let dg = (dst >> 8) & 0xFF;
            let db = dst & 0xFF;
            buf[row + px] = (((sr * a + dr * inv) / 255) << 16)
                | (((sg * a + dg * inv) / 255) << 8)
                | ((sb * a + db * inv) / 255);
        }
    }
}

/// Draw crisp anti-aliased UTF-8 text clipped to `max_w` using `sex_font`'s stack rasterizer.
pub fn draw_text(
    font: &Font<'static>,
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    max_w: i32,
    px_size: u16,
    text: &str,
    color: u32,
) {
    if max_w <= 0 || text.is_empty() {
        return;
    }
    use sex_font::raster::{scratch_len, FX};
    let px_h = (px_size as i32).max(10);
    let size = (px_h as u32) * 64;
    let asc = font.ascender(size);
    let line_h = ((font.ascender(size) - font.descender(size)) / FX + 2).max(px_h) as usize;
    let limit = (x + max_w).min(bw as i32);
    let cr = (color >> 16) & 0xFF;
    let cg = (color >> 8) & 0xFF;
    let cb = color & 0xFF;
    let pad = 2usize;
    let mut pen = x * FX;
    let mut prev = None;
    let mut acc = Vec::new();
    let mut glyph = Vec::new();
    for ch in text.chars() {
        if pen / FX >= limit - 4 {
            break;
        }
        let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) else {
            pen += (px_h / 2) * FX;
            prev = None;
            continue;
        };
        if let Some(p) = prev {
            if gn == 0 {
                pen += gf.kerning(p, id, size);
            }
        }
        let adv = gf.advance(id, size);
        let gx0 = (pen / FX) - pad as i32;
        let gw = ((adv / FX).max(0) as usize + 2 * pad + 2).min(64);
        if gw > 0 && line_h > 0 && line_h <= 64 {
            let slen = scratch_len(gw, line_h);
            if acc.len() < slen {
                acc.resize(slen, 0);
            }
            if glyph.len() < gw * line_h {
                glyph.resize(gw * line_h, 0);
            }
            glyph[..gw * line_h].fill(0);
            let sub = pen - (pen / FX) * FX + pad as i32 * FX;
            gf.draw(id, size, sub, asc + FX, gw, line_h, &mut acc[..slen], &mut glyph[..gw * line_h]);
            for row in 0..line_h {
                let py = y + row as i32;
                if py < 0 || py >= bh as i32 {
                    continue;
                }
                let row_off = py as usize * bw;
                for col in 0..gw {
                    let px = gx0 + col as i32;
                    if px < x || px >= limit || px < 0 || px >= bw as i32 {
                        continue;
                    }
                    let a = glyph[row * gw + col] as u32;
                    if a == 0 {
                        continue;
                    }
                    let idx = row_off + px as usize;
                    if idx >= buf.len() {
                        continue;
                    }
                    let dst = buf[idx];
                    let dr = (dst >> 16) & 0xFF;
                    let dg = (dst >> 8) & 0xFF;
                    let db = dst & 0xFF;
                    let inv = 255 - a;
                    buf[idx] = (((cr * a + dr * inv) / 255) << 16)
                        | (((cg * a + dg * inv) / 255) << 8)
                        | ((cb * a + db * inv) / 255);
                }
            }
        }
        pen += adv;
        prev = (gn == 0).then_some(id);
    }
}

/// Paint the full Inline / Fullscreen HUD overlay into `buf` within `vp` and record `hits`.
pub fn paint_stage_hud(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    vp: ViewportRect,
    state: &HudState<'_>,
    font: Option<&Font<'static>>,
    hits: &mut Vec<HitRect>,
) {
    hits.clear();
    let pal = CandyPalette::dark();
    let vx = vp.x as i32;
    let vy = vp.y as i32;
    let vw = vp.w as i32;
    let vh = vp.h as i32;

    // Buffering or error center card.
    if state.error.is_some() || state.buffering {
        let card_w = (vw - 64).clamp(240, 500);
        let card_h = 136;
        let cx = vx + (vw - card_w) / 2;
        let cy = vy + (vh - card_h) / 2;
        fill_rounded_rect(buf, bw, bh, cx, cy, card_w, card_h, 14, HUD_PANEL);
        if let Some(err) = state.error {
            if let Some(f) = font {
                draw_text(f, buf, bw, bh, cx + 22, cy + 20, card_w - 44, 15, "Playback Error", 0x00F3_8BA8);
                draw_text(f, buf, bw, bh, cx + 22, cy + 50, card_w - 44, 13, err, TEXT_PRIMARY);
                draw_text(f, buf, bw, bh, cx + 22, cy + 84, card_w - 44, 11, "Press Esc or click Back to return to gallery", TEXT_MUTED);
            }
        } else {
            let bar_w = card_w - 48;
            let bar_x = cx + 24;
            let bar_y = cy + 80;
            fill_rounded_rect(buf, bw, bh, bar_x, bar_y, bar_w, 6, 3, TRACK_BG);
            let fill_w = ((bar_w as u32 * state.buffer_pct as u32) / 100).max(16) as i32;
            fill_rounded_rect(buf, bw, bh, bar_x, bar_y, fill_w.min(bar_w), 6, 3, ACCENT_LAVENDER);
            if let Some(f) = font {
                let heading = if state.title.is_empty() { "Buffering stream..." } else { state.title };
                draw_text(f, buf, bw, bh, cx + 24, cy + 22, card_w - 48, 15, heading, TEXT_PRIMARY);
                let sub = format!("{} · {}%", state.status_msg, state.buffer_pct);
                draw_text(f, buf, bw, bh, cx + 24, cy + 50, card_w - 48, 12, &sub, TEXT_MUTED);
                draw_text(
                    f,
                    buf,
                    bw,
                    bh,
                    cx + 24,
                    cy + 100,
                    card_w - 48,
                    11,
                    "Space Play/Pause · F Fullscreen · P PiP · Esc Back",
                    TEXT_DIM,
                );
            }
        }
    }

    // Active subtitle bar (above transport dock).
    if !state.subtitle.is_empty() {
        let sub_w = (vw - 80).clamp(180, 680);
        let sub_h = 30;
        let sx = vx + (vw - sub_w) / 2;
        let sy = vy + vh - if state.hud_visible { 112 } else { 44 };
        fill_alpha_rect(buf, bw, bh, sx, sy, sub_w, sub_h, 0x0005_070C, 210);
        if let Some(f) = font {
            draw_text(f, buf, bw, bh, sx + 14, sy + 7, sub_w - 28, 14, state.subtitle, TEXT_PRIMARY);
        }
    }

    // Skip-Intro / Skip-Credits pill (bottom-right above dock).
    if let Some(seg) = state.active_segment {
        let pill_w = 148;
        let pill_h = 34;
        let px = vx + vw - pill_w - 22;
        let py = vy + vh - if state.hud_visible { 126 } else { 54 };
        let hov = state.mouse_x >= px && state.mouse_x < px + pill_w && state.mouse_y >= py && state.mouse_y < py + pill_h;
        draw_candy_button(
            buf,
            bw,
            bh,
            px,
            py,
            pill_w,
            pill_h,
            10,
            ButtonStyle::Primary,
            if hov { ButtonState::Hover } else { ButtonState::Rest },
            &pal,
        );
        if let Some(f) = font {
            let label = format!("{} ->", seg.kind.prompt());
            draw_text(f, buf, bw, bh, px + 14, py + 10, pill_w - 24, 12, &label, TEXT_PRIMARY);
        }
        hits.push(HitRect { x: px, y: py, w: pill_w, h: pill_h, kind: HudHit::SkipSegment(seg.end_ms) });
    }

    // Sound DSP menu overlay (when `E` is open).
    if let Some(sel_row) = state.sound_menu_row {
        let mw = 290;
        let mh = 186;
        let mx = vx + vw - mw - 20;
        let my = vy + 60;
        fill_alpha_rect(buf, bw, bh, mx, my, mw, mh, HUD_GLASS, 232);
        if let Some(f) = font {
            draw_text(f, buf, bw, bh, mx + 14, my + 12, mw - 28, 13, "Sound DSP (Up/Down, Left/Right, E close)", ACCENT_LAVENDER);
            let fx = state.effects;
            let preset_name = match fx.preset {
                EqPreset::Flat => "Flat",
                EqPreset::Projector => "Projector",
                EqPreset::Dialogue => "Dialogue",
                EqPreset::Cinema => "Cinema",
                EqPreset::Night => "Night",
                EqPreset::Custom => "Custom",
            };
            let rows = [
                format!("Boost: {}%", fx.boost_percent),
                format!("Preset: {}", preset_name),
                format!("Bass: {:+} dB", fx.bass_db),
                format!("Voice: {:+} dB", fx.voice_db),
                format!("Treble: {:+} dB", fx.treble_db),
                format!("Dialogue DRC: {}", if fx.dialogue_drc { "On" } else { "Off" }),
            ];
            for (i, line) in rows.iter().enumerate() {
                let ry = my + 38 + (i as i32) * 23;
                if i == sel_row {
                    fill_rounded_rect(buf, bw, bh, mx + 8, ry - 3, mw - 16, 21, 6, 0x0026_2140);
                }
                let col = if i == sel_row { ACCENT_LAVENDER } else { TEXT_PRIMARY };
                draw_text(f, buf, bw, bh, mx + 16, ry, mw - 32, 12, line, col);
            }
        }
    }

    if !state.hud_visible && !state.paused && !state.buffering && state.error.is_none() {
        hits.push(HitRect { x: vx, y: vy, w: vw, h: vh, kind: HudHit::VideoSurface });
        return;
    }

    // ── Top translucent Noir header overlay ──
    let top_h = 46;
    fill_alpha_rect(buf, bw, bh, vx, vy, vw, top_h, HUD_GLASS, 210);
    let mut left_x = vx + 14;
    if state.show_back {
        let bw_btn = 92;
        let bh_btn = 28;
        let by_btn = vy + 9;
        let hov = state.mouse_x >= left_x && state.mouse_x < left_x + bw_btn && state.mouse_y >= by_btn && state.mouse_y < by_btn + bh_btn;
        draw_candy_button(
            buf,
            bw,
            bh,
            left_x,
            by_btn,
            bw_btn,
            bh_btn,
            8,
            ButtonStyle::Subtle,
            if hov { ButtonState::Hover } else { ButtonState::Rest },
            &pal,
        );
        if let Some(f) = font {
            draw_text(f, buf, bw, bh, left_x + 12, by_btn + 7, bw_btn - 16, 12, "<- Gallery", TEXT_PRIMARY);
        }
        hits.push(HitRect { x: left_x, y: by_btn, w: bw_btn, h: bh_btn, kind: HudHit::Back });
        left_x += bw_btn + 12;
    }

    // Right-side header controls: Pop-out (optional), Fit/Fill, PiP, Fullscreen
    let mut right_x = vx + vw - 14;
    let btn_y = vy + 9;
    let btn_h = 28;

    // Fullscreen button
    let fs_w = 54;
    right_x -= fs_w;
    let fs_hov = state.mouse_x >= right_x && state.mouse_x < right_x + fs_w && state.mouse_y >= btn_y && state.mouse_y < btn_y + btn_h;
    draw_candy_button(
        buf,
        bw,
        bh,
        right_x,
        btn_y,
        fs_w,
        btn_h,
        8,
        if state.fullscreen { ButtonStyle::Primary } else { ButtonStyle::Subtle },
        if fs_hov { ButtonState::Hover } else { ButtonState::Rest },
        &pal,
    );
    if let Some(f) = font {
        let lbl = if state.fullscreen { "Exit" } else { "Full" };
        draw_text(f, buf, bw, bh, right_x + 12, btn_y + 7, fs_w - 14, 12, lbl, TEXT_PRIMARY);
    }
    hits.push(HitRect { x: right_x, y: btn_y, w: fs_w, h: btn_h, kind: HudHit::ToggleFullscreen });
    right_x -= 8;

    // PiP button (when host supports back-to-gallery)
    if state.show_back {
        let pip_w = 46;
        right_x -= pip_w;
        let pip_hov = state.mouse_x >= right_x && state.mouse_x < right_x + pip_w && state.mouse_y >= btn_y && state.mouse_y < btn_y + btn_h;
        draw_candy_button(
            buf,
            bw,
            bh,
            right_x,
            btn_y,
            pip_w,
            btn_h,
            8,
            ButtonStyle::Subtle,
            if pip_hov { ButtonState::Hover } else { ButtonState::Rest },
            &pal,
        );
        if let Some(f) = font {
            draw_text(f, buf, bw, bh, right_x + 11, btn_y + 7, pip_w - 12, 12, "PiP", TEXT_PRIMARY);
        }
        hits.push(HitRect { x: right_x, y: btn_y, w: pip_w, h: btn_h, kind: HudHit::TogglePip });
        right_x -= 8;
    }

    // Fit / Fill toggle
    let scale_w = 48;
    right_x -= scale_w;
    let sc_hov = state.mouse_x >= right_x && state.mouse_x < right_x + scale_w && state.mouse_y >= btn_y && state.mouse_y < btn_y + btn_h;
    draw_candy_button(
        buf,
        bw,
        bh,
        right_x,
        btn_y,
        scale_w,
        btn_h,
        8,
        ButtonStyle::Subtle,
        if sc_hov { ButtonState::Hover } else { ButtonState::Rest },
        &pal,
    );
    if let Some(f) = font {
        let lbl = match state.scale_mode {
            ScaleMode::Fit => "Fit",
            ScaleMode::Fill => "Fill",
        };
        draw_text(f, buf, bw, bh, right_x + 12, btn_y + 7, scale_w - 14, 12, lbl, TEXT_PRIMARY);
    }
    hits.push(HitRect { x: right_x, y: btn_y, w: scale_w, h: btn_h, kind: HudHit::ToggleScale });
    right_x -= 8;

    // Optional Pop-out button
    if state.show_popout {
        let pop_w = 64;
        right_x -= pop_w;
        let pop_hov = state.mouse_x >= right_x && state.mouse_x < right_x + pop_w && state.mouse_y >= btn_y && state.mouse_y < btn_y + btn_h;
        draw_candy_button(
            buf,
            bw,
            bh,
            right_x,
            btn_y,
            pop_w,
            btn_h,
            8,
            ButtonStyle::Subtle,
            if pop_hov { ButtonState::Hover } else { ButtonState::Rest },
            &pal,
        );
        if let Some(f) = font {
            draw_text(f, buf, bw, bh, right_x + 10, btn_y + 7, pop_w - 12, 11, "Qupid", TEXT_MUTED);
        }
        hits.push(HitRect { x: right_x, y: btn_y, w: pop_w, h: btn_h, kind: HudHit::PopOut });
        right_x -= 8;
    }

    if let Some(f) = font {
        let title_w = (right_x - left_x - 8).max(40);
        draw_text(f, buf, bw, bh, left_x, vy + 14, title_w, 14, state.title, TEXT_PRIMARY);
    }

    // ── Bottom floating Noir transport dock ──
    let dock_w = (vw - 36).clamp(280, 760);
    let dock_h = 74;
    let dock_x = vx + (vw - dock_w) / 2;
    let dock_y = vy + vh - dock_h - 14;
    fill_alpha_rect(buf, bw, bh, dock_x, dock_y, dock_w, dock_h, HUD_GLASS, 224);

    // Scrub bar
    let scrub_x = dock_x + 18;
    let scrub_y = dock_y + 14;
    let scrub_w = (dock_w - 36).max(60);
    let scrub_h = 6;
    fill_rounded_rect(buf, bw, bh, scrub_x, scrub_y, scrub_w, scrub_h, 3, TRACK_BG);

    if state.duration_ms > 0 {
        let buf_px = (((state.buffered_ms.min(state.duration_ms) as u128) * (scrub_w as u128))
            / (state.duration_ms as u128)) as i32;
        if buf_px > 0 {
            fill_rounded_rect(buf, bw, bh, scrub_x, scrub_y, buf_px.min(scrub_w), scrub_h, 3, TRACK_BUF);
        }
        let prog_px = (((state.position_ms.min(state.duration_ms) as u128) * (scrub_w as u128))
            / (state.duration_ms as u128)) as i32;
        if prog_px > 0 {
            fill_rounded_rect(buf, bw, bh, scrub_x, scrub_y, prog_px.min(scrub_w), scrub_h, 3, ACCENT_LAVENDER);
        }
        // Chapter tick marks
        for &ch_ms in state.chapter_positions_ms {
            if ch_ms > 0 && ch_ms < state.duration_ms {
                let cx = scrub_x + (((ch_ms as u128) * (scrub_w as u128)) / (state.duration_ms as u128)) as i32;
                fill_rounded_rect(buf, bw, bh, cx, scrub_y - 1, 2, scrub_h + 2, 1, TEXT_PRIMARY);
            }
        }
        // Draggable thumb
        let thumb_x = (scrub_x + prog_px - 6).clamp(scrub_x - 2, scrub_x + scrub_w - 10);
        fill_rounded_rect(buf, bw, bh, thumb_x, scrub_y - 3, 12, 12, 6, TEXT_PRIMARY);
    }
    hits.push(HitRect {
        x: scrub_x - 4,
        y: scrub_y - 8,
        w: scrub_w + 8,
        h: scrub_h + 16,
        kind: HudHit::ScrubBar { x: scrub_x, w: scrub_w },
    });

    // Transport buttons (center)
    let mid_x = dock_x + dock_w / 2;
    let row_y = dock_y + 30;
    let rew_x = mid_x - 76;
    let play_x = mid_x - 26;
    let fwd_x = mid_x + 34;

    let rew_hov = state.mouse_x >= rew_x && state.mouse_x < rew_x + 42 && state.mouse_y >= row_y + 2 && state.mouse_y < row_y + 30;
    let play_hov = state.mouse_x >= play_x && state.mouse_x < play_x + 52 && state.mouse_y >= row_y && state.mouse_y < row_y + 34;
    let fwd_hov = state.mouse_x >= fwd_x && state.mouse_x < fwd_x + 42 && state.mouse_y >= row_y + 2 && state.mouse_y < row_y + 30;

    draw_candy_button(buf, bw, bh, rew_x, row_y + 2, 42, 28, 8, ButtonStyle::Subtle, if rew_hov { ButtonState::Hover } else { ButtonState::Rest }, &pal);
    draw_candy_button(buf, bw, bh, play_x, row_y, 52, 34, 10, ButtonStyle::Primary, if play_hov { ButtonState::Hover } else { ButtonState::Rest }, &pal);
    draw_candy_button(buf, bw, bh, fwd_x, row_y + 2, 42, 28, 8, ButtonStyle::Subtle, if fwd_hov { ButtonState::Hover } else { ButtonState::Rest }, &pal);

    hits.push(HitRect { x: rew_x, y: row_y + 2, w: 42, h: 28, kind: HudHit::SeekBack });
    hits.push(HitRect { x: play_x, y: row_y, w: 52, h: 34, kind: HudHit::PlayPause });
    hits.push(HitRect { x: fwd_x, y: row_y + 2, w: 42, h: 28, kind: HudHit::SeekForward });

    // Right side of dock: DSP button + Mute + Volume slider
    let vol_w = 64;
    let vol_x = dock_x + dock_w - vol_w - 18;
    let vol_y = row_y + 14;
    fill_rounded_rect(buf, bw, bh, vol_x, vol_y, vol_w, 6, 3, TRACK_BG);
    let vol_fill = if state.muted { 0 } else { (vol_w * state.volume.min(100) as i32) / 100 };
    if vol_fill > 0 {
        fill_rounded_rect(buf, bw, bh, vol_x, vol_y, vol_fill, 6, 3, ACCENT_MINT);
    }
    hits.push(HitRect {
        x: vol_x - 4,
        y: vol_y - 8,
        w: vol_w + 8,
        h: 22,
        kind: HudHit::VolumeBar { x: vol_x, w: vol_w },
    });

    let mute_x = vol_x - 34;
    let mute_hov = state.mouse_x >= mute_x && state.mouse_x < mute_x + 28 && state.mouse_y >= row_y + 3 && state.mouse_y < row_y + 29;
    draw_candy_button(buf, bw, bh, mute_x, row_y + 3, 28, 26, 7, ButtonStyle::Subtle, if mute_hov { ButtonState::Hover } else { ButtonState::Rest }, &pal);
    hits.push(HitRect { x: mute_x, y: row_y + 3, w: 28, h: 26, kind: HudHit::Mute });

    let eq_x = mute_x - 40;
    let eq_hov = state.mouse_x >= eq_x && state.mouse_x < eq_x + 34 && state.mouse_y >= row_y + 3 && state.mouse_y < row_y + 29;
    draw_candy_button(
        buf,
        bw,
        bh,
        eq_x,
        row_y + 3,
        34,
        26,
        7,
        if state.sound_menu_row.is_some() { ButtonStyle::Primary } else { ButtonStyle::Subtle },
        if eq_hov { ButtonState::Hover } else { ButtonState::Rest },
        &pal,
    );
    hits.push(HitRect { x: eq_x, y: row_y + 3, w: 34, h: 26, kind: HudHit::ToggleSoundMenu });

    if let Some(f) = font {
        let time_str = if state.duration_ms > 0 {
            format!("{} / {}", format_time(state.position_ms), format_time(state.duration_ms))
        } else {
            format_time(state.position_ms)
        };
        draw_text(f, buf, bw, bh, dock_x + 18, row_y + 9, (rew_x - dock_x - 24).max(60), 12, &time_str, TEXT_MUTED);
        draw_text(f, buf, bw, bh, rew_x + 11, row_y + 9, 24, 12, "<<", TEXT_MUTED);
        let play_glyph = if state.paused { ">" } else { "||" };
        draw_text(f, buf, bw, bh, play_x + 19, row_y + 10, 20, 13, play_glyph, TEXT_PRIMARY);
        draw_text(f, buf, bw, bh, fwd_x + 11, row_y + 9, 24, 12, ">>", TEXT_MUTED);
        draw_text(f, buf, bw, bh, eq_x + 7, row_y + 9, 24, 11, "EQ", TEXT_MUTED);
        draw_text(f, buf, bw, bh, mute_x + 8, row_y + 9, 18, 11, if state.muted { "X" } else { "V" }, TEXT_MUTED);
    }

    // Background video click target (lowest priority: appended last).
    hits.push(HitRect { x: vx, y: vy, w: vw, h: vh, kind: HudHit::VideoSurface });
}

/// Compute the default bottom-right PiP card rectangle for a window of size `(bw, bh)`.
pub fn pip_rect(bw: usize, bh: usize) -> ViewportRect {
    let w = (bw / 3).clamp(240, 352).min(bw.saturating_sub(24));
    let h = ((w * 9) / 16).clamp(135, 198).min(bh.saturating_sub(24));
    let x = bw.saturating_sub(w + 18);
    let y = bh.saturating_sub(h + 18);
    ViewportRect { x, y, w, h }
}

/// Paint the floating PiP mini-player frame, progress strip, and hover controls over `pip_vp`.
pub fn paint_pip_chrome(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    vp: ViewportRect,
    state: &HudState<'_>,
    font: Option<&Font<'static>>,
    hits: &mut Vec<HitRect>,
) {
    hits.clear();
    let vx = vp.x as i32;
    let vy = vp.y as i32;
    let vw = vp.w as i32;
    let vh = vp.h as i32;

    // Subtle lavender border around PiP card.
    fill_rounded_rect(buf, bw, bh, vx - 2, vy - 2, vw + 4, 2, 1, ACCENT_LAVENDER);
    fill_rounded_rect(buf, bw, bh, vx - 2, vy + vh, vw + 4, 2, 1, HUD_BORDER);
    fill_rounded_rect(buf, bw, bh, vx - 2, vy, 2, vh, 1, HUD_BORDER);
    fill_rounded_rect(buf, bw, bh, vx + vw, vy, 2, vh, 1, HUD_BORDER);

    // Thin progress bar along bottom edge of PiP.
    let bar_y = vy + vh - 4;
    fill_alpha_rect(buf, bw, bh, vx, bar_y, vw, 4, TRACK_BG, 220);
    if state.duration_ms > 0 {
        let prog = (((state.position_ms.min(state.duration_ms) as u128) * (vw as u128))
            / (state.duration_ms as u128)) as i32;
        if prog > 0 {
            fill_rounded_rect(buf, bw, bh, vx, bar_y, prog.min(vw), 4, 0, ACCENT_LAVENDER);
        }
    }

    let hovered = state.mouse_x >= vx && state.mouse_x < vx + vw && state.mouse_y >= vy && state.mouse_y < vy + vh;
    if hovered || state.paused || state.buffering {
        let pal = CandyPalette::dark();
        // Top mini strip with title + Expand + Close
        fill_alpha_rect(buf, bw, bh, vx, vy, vw, 30, HUD_GLASS, 215);
        let close_x = vx + vw - 28;
        let exp_x = close_x - 46;
        draw_candy_button(buf, bw, bh, exp_x, vy + 4, 42, 22, 6, ButtonStyle::Primary, ButtonState::Rest, &pal);
        draw_candy_button(buf, bw, bh, close_x, vy + 4, 24, 22, 6, ButtonStyle::Subtle, ButtonState::Rest, &pal);
        hits.push(HitRect { x: exp_x, y: vy + 4, w: 42, h: 22, kind: HudHit::ExpandFromPip });
        hits.push(HitRect { x: close_x, y: vy + 4, w: 24, h: 22, kind: HudHit::ClosePip });

        // Bottom-left Play/Pause + Mute pill
        let ctrl_y = vy + vh - 32;
        draw_candy_button(buf, bw, bh, vx + 8, ctrl_y, 32, 22, 6, ButtonStyle::Primary, ButtonState::Rest, &pal);
        draw_candy_button(buf, bw, bh, vx + 44, ctrl_y, 28, 22, 6, ButtonStyle::Subtle, ButtonState::Rest, &pal);
        hits.push(HitRect { x: vx + 8, y: ctrl_y, w: 32, h: 22, kind: HudHit::PlayPause });
        hits.push(HitRect { x: vx + 44, y: ctrl_y, w: 28, h: 22, kind: HudHit::Mute });

        if let Some(f) = font {
            draw_text(f, buf, bw, bh, vx + 8, vy + 8, (exp_x - vx - 12).max(20), 11, state.title, TEXT_PRIMARY);
            draw_text(f, buf, bw, bh, exp_x + 7, vy + 8, 32, 10, "Open", TEXT_PRIMARY);
            draw_text(f, buf, bw, bh, close_x + 8, vy + 8, 12, 11, "x", TEXT_PRIMARY);
            draw_text(f, buf, bw, bh, vx + 17, ctrl_y + 4, 18, 11, if state.paused { ">" } else { "||" }, TEXT_PRIMARY);
            draw_text(f, buf, bw, bh, vx + 52, ctrl_y + 4, 16, 10, if state.muted { "X" } else { "V" }, TEXT_MUTED);
        }
    }

    // Clicking anywhere else on the PiP body expands back to Theater.
    hits.push(HitRect { x: vx, y: vy, w: vw, h: vh, kind: HudHit::ExpandFromPip });
}
