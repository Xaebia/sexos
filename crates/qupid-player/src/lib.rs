// SPDX-License-Identifier: GPL-3.0-only
//! Shared non-blocking media player engine for Qupid and BrootLite.
//!
//! Supports three seamless layout modes without re-buffering or spawning new windows:
//! - [`DisplayMode::Inline`] — embedded Theater stage inside the host window
//! - [`DisplayMode::Fullscreen`] — true OS-level borderless fullscreen (`Window::set_fullscreen`)
//! - [`DisplayMode::PiP`] — floating corner mini-player over the host app's UI

#![no_std]

extern crate alloc;

pub mod hud;
pub mod resume;
pub mod source;

use alloc::string::String;
use alloc::vec::Vec;
use hud::{HitRect, HudHit, HudState};
use sex_app::Window;
use sex_episodes::segments::{from_chapters, Chapter, Segment};
use sex_font::Font;
use sex_media::audio_dsp::{AudioDspConfig, EqPreset};
use sex_media::{PlaybackTelemetry, Player, PresentAction, ScaleMode, Step, ViewportRect};
use sex_pdx::app_key::Key;
use source::MediaSource;

const HUD_IDLE_HIDE_MS: u64 = 2600;
const SEEK_STEP_MS: i64 = 10_000;
const SOUND_MENU_ROWS: usize = 6;
/// Hold playback clock if stream bytes starve for >= 300 ms (matches Stream Tube).
const REBUFFER_STALL_MS: u64 = 300;
const PERF_LOG_MS: u64 = 5_000;

/// Visual layout mode of an active [`QupidPlayer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayMode {
    /// Embedded Theater stage filling the host window.
    Inline,
    /// True OS-level borderless fullscreen (zero bars, auto-hiding HUD).
    Fullscreen,
    /// Floating bottom-right Picture-in-Picture mini-player over the host UI.
    PiP,
}

/// High-level action returned to the host app from input or playback ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerAction {
    None,
    /// Needs a redraw of the host window.
    Redraw,
    /// User asked to return to the gallery / close the player.
    Close,
    /// User asked to pop out the current stream into standalone Qupid.
    PopOut,
    /// Playback reached end of stream.
    Ended,
    /// Layout mode changed (e.g. Inline <-> Fullscreen <-> PiP).
    ModeChanged(DisplayMode),
}

/// Configuration options when opening a [`QupidPlayer`] session.
pub struct SessionConfig {
    pub title: String,
    pub key: String,
    pub show_back: bool,
    pub show_popout: bool,
    pub live: bool,
    pub max_w: usize,
    pub max_h: usize,
}

/// Non-blocking media player session shared by BrootLite and Qupid.
pub struct QupidPlayer {
    pub title: String,
    pub key: String,
    pub show_back: bool,
    pub show_popout: bool,
    pub mode: DisplayMode,
    pub scale_mode: ScaleMode,
    pub effects: AudioDspConfig,
    pub sound_menu_row: Option<usize>,

    source: MediaSource,
    player: Option<Player>,
    status_msg: String,
    error: Option<String>,
    start_ms: u64,
    position_ms: u64,
    duration_ms: u64,
    paused: bool,
    muted: bool,
    volume: u8,
    speed_pct: u32,
    ended: bool,
    stall_since: Option<u64>,
    rebuffering: bool,
    last_perf_log_ms: u64,

    chapters: Vec<Chapter>,
    chapter_starts: Vec<u64>,
    segments: Vec<Segment>,
    subtitle_text: String,

    hud_until: u64,
    scrubbing: bool,
    mouse_x: i32,
    mouse_y: i32,
    hits: Vec<HitRect>,
    font: Option<Font<'static>>,
}

impl QupidPlayer {
    /// Start an HTTP/HTTPS or Swingers stream session with non-blocking range buffering.
    pub fn open_url(window: &mut Window, url: &str, cfg: SessionConfig) -> Self {
        let start_ms = if cfg.live { 0 } else { resume::load(window, &cfg.key) };
        let source = MediaSource::open_url(url, cfg.live, cfg.max_w, cfg.max_h);
        Self::new_with_source(source, cfg, start_ms, "Connecting to stream...")
    }

    /// Start a local SexOS file session.
    pub fn open_file(window: &mut Window, path: &[u8], cfg: SessionConfig) -> Result<Self, String> {
        let start_ms = resume::load(window, &cfg.key);
        let source = MediaSource::open_file(window, path, cfg.max_w, cfg.max_h)?;
        Ok(Self::new_with_source(source, cfg, start_ms, "Opening local media..."))
    }

    fn new_with_source(source: MediaSource, cfg: SessionConfig, start_ms: u64, status: &str) -> Self {
        let now = sex_pdx::get_ticks();
        Self {
            title: cfg.title,
            key: cfg.key,
            show_back: cfg.show_back,
            show_popout: cfg.show_popout,
            mode: DisplayMode::Inline,
            scale_mode: ScaleMode::Fit,
            effects: AudioDspConfig::default(),
            sound_menu_row: None,
            source,
            player: None,
            status_msg: String::from(status),
            error: None,
            start_ms,
            position_ms: start_ms,
            duration_ms: 0,
            paused: false,
            muted: false,
            volume: 100,
            speed_pct: 100,
            ended: false,
            stall_since: None,
            rebuffering: false,
            last_perf_log_ms: now,
            chapters: Vec::new(),
            chapter_starts: Vec::new(),
            segments: Vec::new(),
            subtitle_text: String::new(),
            hud_until: now.saturating_add(HUD_IDLE_HIDE_MS),
            scrubbing: false,
            mouse_x: -1,
            mouse_y: -1,
            hits: Vec::new(),
            font: sex_font::resolve_font(false, sex_font::Weight::Regular, false),
        }
    }

    /// Current playback time in ms.
    pub fn position_ms(&self) -> u64 {
        self.position_ms
    }

    /// Total duration in ms (0 if live or unknown).
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    /// True if playback is currently paused.
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// True if the player is in OS-level borderless fullscreen.
    pub fn is_fullscreen(&self) -> bool {
        self.mode == DisplayMode::Fullscreen
    }

    /// True if the player is in PiP mini-player mode.
    pub fn is_pip(&self) -> bool {
        self.mode == DisplayMode::PiP
    }

    /// True if the pointer `(x, y)` currently sits inside the PiP card.
    pub fn pip_contains(&self, bw: usize, bh: usize, x: i32, y: i32) -> bool {
        if self.mode != DisplayMode::PiP {
            return false;
        }
        let r = hud::pip_rect(bw, bh);
        x >= r.x as i32 && y >= r.y as i32 && x < (r.x + r.w) as i32 && y < (r.y + r.h) as i32
    }

    /// Wake the auto-hiding HUD for `HUD_IDLE_HIDE_MS`.
    pub fn touch_hud(&mut self) {
        self.hud_until = sex_pdx::get_ticks().saturating_add(HUD_IDLE_HIDE_MS);
    }

    /// Save resume position and cleanly release network + OS fullscreen state.
    pub fn shutdown(&mut self, window: &mut Window) {
        if let Some(p) = self.player.as_ref() {
            if p.telemetry().frames_presented > 0 {
                p.emit_4k60_telemetry("qupid-player");
            }
        }
        if self.mode == DisplayMode::Fullscreen {
            window.set_fullscreen(false);
            self.mode = DisplayMode::Inline;
        }
        if self.position_ms > 0 {
            resume::save(window, &self.key, self.position_ms, self.duration_ms);
        }
        self.source.cancel(window);
        self.player = None;
    }

    /// Switch layout mode, automatically toggling OS-level borderless fullscreen as needed.
    pub fn set_mode(&mut self, window: &mut Window, next: DisplayMode) -> PlayerAction {
        if self.mode == next {
            return PlayerAction::None;
        }
        let was_fs = self.mode == DisplayMode::Fullscreen;
        let now_fs = next == DisplayMode::Fullscreen;
        self.mode = next;
        if was_fs != now_fs {
            window.set_fullscreen(now_fs);
        }
        self.touch_hud();
        PlayerAction::ModeChanged(next)
    }

    /// Toggle between Fullscreen and Inline Theater.
    pub fn toggle_fullscreen(&mut self, window: &mut Window) -> PlayerAction {
        let next = if self.mode == DisplayMode::Fullscreen {
            DisplayMode::Inline
        } else {
            DisplayMode::Fullscreen
        };
        self.set_mode(window, next)
    }

    /// Toggle between PiP mini-player and Inline Theater.
    pub fn toggle_pip(&mut self, window: &mut Window) -> PlayerAction {
        let next = if self.mode == DisplayMode::PiP {
            DisplayMode::Inline
        } else {
            DisplayMode::PiP
        };
        self.set_mode(window, next)
    }

    /// Unified `[media.4k60]` telemetry snapshot for the active player.
    pub fn telemetry(&self) -> Option<PlaybackTelemetry> {
        self.player.as_ref().map(Player::telemetry)
    }

    /// Toggle play/pause and persist resume position on pause.
    pub fn toggle_pause(&mut self, window: &mut Window) {
        if let Some(p) = self.player.as_mut() {
            if self.paused {
                p.play();
                self.paused = false;
            } else {
                p.pause();
                self.paused = true;
                resume::save(window, &self.key, self.position_ms, self.duration_ms);
            }
            self.touch_hud();
        }
    }

    /// Seek to an absolute timestamp in milliseconds.
    pub fn seek_to(&mut self, ms: u64) {
        if let Some(p) = self.player.as_mut() {
            let clamped = if self.duration_ms > 0 {
                ms.min(self.duration_ms)
            } else {
                ms
            };
            p.seek(clamped);
            self.position_ms = clamped;
            self.ended = false;
            self.touch_hud();
        }
    }

    /// Relative seek by `delta_ms` (positive or negative).
    pub fn seek_by(&mut self, delta_ms: i64) {
        let target = (self.position_ms as i64).saturating_add(delta_ms).max(0) as u64;
        self.seek_to(target);
    }

    /// Toggle mute.
    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        if let Some(p) = self.player.as_mut() {
            p.set_muted(self.muted);
        }
        self.touch_hud();
    }

    /// Set volume (0..=100).
    pub fn set_volume(&mut self, vol: u8) {
        self.volume = vol.min(100);
        self.muted = self.volume == 0;
        if let Some(p) = self.player.as_mut() {
            p.set_muted(self.muted);
            p.set_volume(self.volume);
        }
        self.touch_hud();
    }

    /// Pump non-blocking buffering and decode one frame step.
    pub fn tick(&mut self, window: &mut Window) -> PlayerAction {
        if self.error.is_some() {
            return PlayerAction::None;
        }
        if let Err(err) = self.source.pump(window) {
            self.error = Some(err);
            return PlayerAction::Redraw;
        }

        if self.player.is_none() {
            match self.source.try_open_player() {
                Ok(Some(mut p)) => {
                    self.duration_ms = p.duration_ms();
                    self.chapters = p
                        .chapters()
                        .into_iter()
                        .map(|(title, start_ms)| Chapter { title, start_ms })
                        .collect();
                    self.segments = from_chapters(&self.chapters, self.duration_ms);
                    self.chapter_starts = self.chapters.iter().map(|c| c.start_ms).collect();
                    p.set_drop_late(true);
                    p.set_panel_refresh_hz(window.panel_refresh_hz());
                    p.set_sound_effects(self.effects);
                    if self.muted {
                        p.set_muted(true);
                    }
                    if self.start_ms > 0 {
                        p.seek(self.start_ms);
                    }
                    self.status_msg = String::from("Playing");
                    self.last_perf_log_ms = sex_pdx::get_ticks();
                    self.player = Some(p);
                    self.touch_hud();
                    return PlayerAction::Redraw;
                }
                Ok(None) => {
                    self.status_msg = String::from("Buffering");
                    return PlayerAction::Redraw;
                }
                Err(err) => {
                    self.error = Some(err);
                    return PlayerAction::Redraw;
                }
            }
        }

        let Some(p) = self.player.as_mut() else {
            return PlayerAction::None;
        };

        // Match Stream Tube's rebuffer clock hold: pause audio/video clock during byte
        // starvation so PTS doesn't drift ahead and smear/catch up wildly on recovery.
        let now_ms = sex_pdx::get_ticks();
        if self.rebuffering {
            if self.source.rebuffer_ready() {
                self.rebuffering = false;
                self.stall_since = None;
                self.status_msg = String::from("Playing");
                if !self.paused {
                    p.play();
                }
                return PlayerAction::Redraw;
            }
            return PlayerAction::None;
        } else if self.source.starved() && !self.paused && !p.paused() {
            let since = *self.stall_since.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) >= REBUFFER_STALL_MS {
                p.pause();
                p.record_rebuffer();
                self.rebuffering = true;
                self.status_msg = String::from("Buffering...");
                return PlayerAction::Redraw;
            }
        } else {
            self.stall_since = None;
        }

        let step = p.step();
        match step {
            Step::Picture { at_ms, .. } => {
                self.position_ms = at_ms.max(0) as u64;
                if self.duration_ms == 0 {
                    self.duration_ms = p.duration_ms();
                }
                // Shared sex-media / sex-scanout-pacing present gate (identical to Stream Tube
                // and standalone Qupid).
                match p.evaluate_present(window.ready()) {
                    PresentAction::Present => {
                        if now_ms.saturating_sub(self.last_perf_log_ms) >= PERF_LOG_MS {
                            self.last_perf_log_ms = now_ms;
                            p.emit_4k60_telemetry("qupid-player");
                        }
                        PlayerAction::Redraw
                    }
                    PresentAction::SkipLate | PresentAction::DropBusy => PlayerAction::None,
                }
            }
            Step::Wait { .. } => {
                self.position_ms = p.time_ms().max(0) as u64;
                PlayerAction::None
            }
            Step::Paused => PlayerAction::None,
            Step::Ended => {
                p.emit_4k60_telemetry("qupid-player");
                self.ended = true;
                self.paused = true;
                self.touch_hud();
                PlayerAction::Ended
            }
        }
    }

    /// Optimal milliseconds to sleep before the next `tick()` (matches Stream Tube).
    pub fn next_wake_ms(&mut self) -> u64 {
        let Some(p) = self.player.as_mut() else {
            return 2;
        };
        if self.rebuffering || p.paused() || p.ended() {
            return 10;
        }
        match p.next_due_in_us() {
            Some(0) => 0,
            Some(us) if us <= 2_000 => 1,
            Some(us) => ((us - 1_000) / 1_000).clamp(1, 8),
            None => 2,
        }
    }

    /// Handle pointer movement (updates hover + live scrub dragging).
    pub fn handle_pointer_move(&mut self, x: i32, y: i32) -> PlayerAction {
        let moved = (self.mouse_x, self.mouse_y) != (x, y);
        self.mouse_x = x;
        self.mouse_y = y;
        if self.scrubbing {
            if let Some(HitRect {
                kind: HudHit::ScrubBar { x: sx, w: sw },
                ..
            }) = self.hits.iter().find(|h| matches!(h.kind, HudHit::ScrubBar { .. })).copied()
            {
                self.apply_scrub_x(x, sx, sw);
                return PlayerAction::Redraw;
            }
        }
        if moved && self.mode != DisplayMode::PiP {
            self.touch_hud();
            return PlayerAction::Redraw;
        }
        if moved {
            return PlayerAction::Redraw;
        }
        PlayerAction::None
    }

    /// Handle pointer button release (ends scrub drag).
    pub fn handle_pointer_up(&mut self) {
        self.scrubbing = false;
    }

    fn apply_scrub_x(&mut self, px: i32, sx: i32, sw: i32) {
        if sw <= 0 || self.duration_ms == 0 {
            return;
        }
        let frac = (px - sx).clamp(0, sw) as u128;
        let target_ms = ((frac * self.duration_ms as u128) / sw as u128) as u64;
        self.seek_to(target_ms);
    }

    /// Handle left mouse click at `(x, y)`.
    pub fn handle_click(&mut self, window: &mut Window, x: i32, y: i32) -> PlayerAction {
        self.mouse_x = x;
        self.mouse_y = y;
        let hit = self.hits.iter().find(|h| h.contains(x, y)).map(|h| h.kind);
        let Some(kind) = hit else {
            return PlayerAction::None;
        };
        match kind {
            HudHit::Back => {
                self.shutdown(window);
                PlayerAction::Close
            }
            HudHit::ClosePip => {
                self.shutdown(window);
                PlayerAction::Close
            }
            HudHit::ExpandFromPip => self.set_mode(window, DisplayMode::Inline),
            HudHit::PlayPause => {
                self.toggle_pause(window);
                PlayerAction::Redraw
            }
            HudHit::SeekBack => {
                self.seek_by(-SEEK_STEP_MS);
                PlayerAction::Redraw
            }
            HudHit::SeekForward => {
                self.seek_by(SEEK_STEP_MS);
                PlayerAction::Redraw
            }
            HudHit::ScrubBar { x: sx, w: sw } => {
                self.scrubbing = true;
                self.apply_scrub_x(x, sx, sw);
                PlayerAction::Redraw
            }
            HudHit::Mute => {
                self.toggle_mute();
                PlayerAction::Redraw
            }
            HudHit::VolumeBar { x: vx, w: vw } => {
                if vw > 0 {
                    let v = (((x - vx).clamp(0, vw) * 100) / vw) as u8;
                    self.set_volume(v);
                }
                PlayerAction::Redraw
            }
            HudHit::ToggleScale => {
                self.scale_mode = match self.scale_mode {
                    ScaleMode::Fit => ScaleMode::Fill,
                    ScaleMode::Fill => ScaleMode::Fit,
                };
                self.touch_hud();
                PlayerAction::Redraw
            }
            HudHit::TogglePip => self.toggle_pip(window),
            HudHit::ToggleFullscreen => self.toggle_fullscreen(window),
            HudHit::ToggleSoundMenu => {
                self.sound_menu_row = if self.sound_menu_row.is_some() { None } else { Some(0) };
                self.touch_hud();
                PlayerAction::Redraw
            }
            HudHit::PopOut => PlayerAction::PopOut,
            HudHit::SkipSegment(end_ms) => {
                self.seek_to(end_ms);
                PlayerAction::Redraw
            }
            HudHit::VideoSurface => {
                self.toggle_pause(window);
                PlayerAction::Redraw
            }
        }
    }

    /// Handle keyboard input when the player has focus (Inline or Fullscreen).
    pub fn handle_key(&mut self, window: &mut Window, k: Key) -> PlayerAction {
        // Sound DSP menu takes arrow keys while open.
        if let Some(row) = self.sound_menu_row {
            let mut changed = false;
            match k.code {
                0x48 | 0x67 => {
                    self.sound_menu_row = Some(row.saturating_sub(1));
                    return PlayerAction::Redraw;
                }
                0x50 | 0x6C => {
                    self.sound_menu_row = Some((row + 1).min(SOUND_MENU_ROWS - 1));
                    return PlayerAction::Redraw;
                }
                0x4B | 0x69 => {
                    adjust_sound_dsp(&mut self.effects, row, -1);
                    changed = true;
                }
                0x4D | 0x6A | 0x1C => {
                    adjust_sound_dsp(&mut self.effects, row, 1);
                    changed = true;
                }
                0x12 | 0x01 => {
                    self.sound_menu_row = None;
                    return PlayerAction::Redraw;
                }
                _ => {}
            }
            if changed {
                if let Some(p) = self.player.as_mut() {
                    p.set_sound_effects(self.effects);
                }
                self.touch_hud();
                return PlayerAction::Redraw;
            }
        }

        match k.code {
            // Esc: exit Fullscreen first; if already Inline, return to gallery.
            0x01 => {
                if self.mode == DisplayMode::Fullscreen {
                    return self.set_mode(window, DisplayMode::Inline);
                }
                self.shutdown(window);
                PlayerAction::Close
            }
            // Backspace: return to gallery (exiting fullscreen if active).
            0x0E => {
                self.shutdown(window);
                PlayerAction::Close
            }
            // Space / K / hardware Play-Pause media key: Play/Pause
            0x39 | 0x25 | sex_pdx::app_key::KEY_PLAY_PAUSE => {
                self.toggle_pause(window);
                PlayerAction::Redraw
            }
            // Hardware Stop media key: pause & rewind to start
            sex_pdx::app_key::KEY_STOP => {
                if !self.paused {
                    self.toggle_pause(window);
                }
                self.seek_to(0);
                PlayerAction::Redraw
            }
            // F: OS-level borderless fullscreen toggle
            0x21 => self.toggle_fullscreen(window),
            // P: PiP mini-player toggle
            0x19 if self.show_back => self.toggle_pip(window),
            // Z: Fit / Fill scale toggle
            0x2C => {
                self.scale_mode = match self.scale_mode {
                    ScaleMode::Fit => ScaleMode::Fill,
                    ScaleMode::Fill => ScaleMode::Fit,
                };
                self.touch_hud();
                PlayerAction::Redraw
            }
            // M: Mute
            0x32 => {
                self.toggle_mute();
                PlayerAction::Redraw
            }
            // E: Sound DSP menu
            0x12 => {
                self.sound_menu_row = Some(0);
                self.touch_hud();
                PlayerAction::Redraw
            }
            // Left / J: Seek back 10s
            0x4B | 0x69 | 0x24 => {
                self.seek_by(-SEEK_STEP_MS);
                PlayerAction::Redraw
            }
            // Right / L: Seek forward 10s
            0x4D | 0x6A | 0x26 => {
                self.seek_by(SEEK_STEP_MS);
                PlayerAction::Redraw
            }
            // Up / Down: Volume +/- 10%
            0x48 | 0x67 => {
                self.set_volume(self.volume.saturating_add(10).min(100));
                PlayerAction::Redraw
            }
            0x50 | 0x6C => {
                self.set_volume(self.volume.saturating_sub(10));
                PlayerAction::Redraw
            }
            // 1..=9: jump to 10%..90%
            0x02..=0x0A if self.duration_ms > 0 => {
                let pct = (k.code - 0x01) as u64;
                self.seek_to((self.duration_ms * pct) / 10);
                PlayerAction::Redraw
            }
            // Enter: take active Skip Intro / Skip Credits card
            0x1C => {
                if let Some(seg) = self
                    .segments
                    .iter()
                    .find(|s| self.position_ms >= s.start_ms && self.position_ms < s.end_ms)
                {
                    let end = seg.end_ms;
                    self.seek_to(end);
                    return PlayerAction::Redraw;
                }
                PlayerAction::None
            }
            _ => PlayerAction::None,
        }
    }

    /// Zero-allocation render of the player (video + HUD or PiP card) directly into `buf`.
    pub fn render_into(&mut self, buf: &mut [u32], bw: usize, bh: usize, vp: ViewportRect) {
        let active_vp = if self.mode == DisplayMode::PiP {
            hud::pip_rect(bw, bh)
        } else {
            vp
        };

        // 1. Direct-to-backbuffer video blit (zero intermediate Vec<u32>).
        if let Some(p) = self.player.as_ref() {
            p.blit_into(buf, bw, bh, active_vp, self.scale_mode, hud::BG_CANVAS);
        } else {
            sex_media::blit_frame(&[], 0, 0, buf, bw, bh, active_vp, self.scale_mode, hud::BG_CANVAS);
        }

        // 2. Build HUD state snapshot and paint chrome.
        let now = sex_pdx::get_ticks();
        let hud_visible = now < self.hud_until || self.paused || self.scrubbing || self.sound_menu_row.is_some();
        let active_segment = self
            .segments
            .iter()
            .find(|s| self.position_ms >= s.start_ms && self.position_ms < s.end_ms);
        let buffered_ms = if self.duration_ms > 0 {
            self.position_ms.saturating_add(self.source.buffered_ahead() / 128).min(self.duration_ms)
        } else {
            0
        };

        let hud_state = HudState {
            title: &self.title,
            subtitle: &self.subtitle_text,
            status_msg: &self.status_msg,
            buffering: self.player.is_none() && self.error.is_none(),
            buffer_pct: self.source.initial_buffer_pct(),
            error: self.error.as_deref(),
            paused: self.paused,
            muted: self.muted,
            volume: self.volume,
            speed_pct: self.speed_pct,
            position_ms: self.position_ms,
            duration_ms: self.duration_ms,
            buffered_ms,
            scale_mode: self.scale_mode,
            fullscreen: self.mode == DisplayMode::Fullscreen,
            show_back: self.show_back,
            show_popout: self.show_popout,
            mouse_x: self.mouse_x,
            mouse_y: self.mouse_y,
            hud_visible,
            active_segment,
            chapter_positions_ms: &self.chapter_starts,
            sound_menu_row: self.sound_menu_row,
            effects: &self.effects,
        };

        if self.mode == DisplayMode::PiP {
            hud::paint_pip_chrome(buf, bw, bh, active_vp, &hud_state, self.font.as_ref(), &mut self.hits);
        } else {
            hud::paint_stage_hud(buf, bw, bh, active_vp, &hud_state, self.font.as_ref(), &mut self.hits);
        }
    }
}

fn adjust_sound_dsp(fx: &mut AudioDspConfig, row: usize, dir: i16) {
    match row {
        0 => {
            let next = (fx.boost_percent as i16 + dir * 10).clamp(50, 300) as u16;
            fx.boost_percent = next;
        }
        1 => {
            let presets = EqPreset::CYCLE_ORDER;
            let idx = presets.iter().position(|&p| p == fx.preset).unwrap_or(0) as i16;
            let next = (idx + dir).rem_euclid(presets.len() as i16) as usize;
            fx.preset = presets[next];
        }
        2 => fx.bass_db = (fx.bass_db as i16 + dir).clamp(-8, 8) as i8,
        3 => fx.voice_db = (fx.voice_db as i16 + dir).clamp(-8, 8) as i8,
        4 => fx.treble_db = (fx.treble_db as i16 + dir).clamp(-8, 8) as i8,
        5 => fx.dialogue_drc = !fx.dialogue_drc,
        _ => {}
    }
}
