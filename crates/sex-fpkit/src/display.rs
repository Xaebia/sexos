// SPDX-License-Identifier: GPL-3.0-only
//! Display settings, scanout surface, Silk resize handshake, refresh-rate-aware
//! frame pacing, and launch flag parsing for Foreplay on SexOS.
//!
//! Mirrors `crates/foreplay-platform/src/lib.rs` (`HostTarget`, `FrameRateCap`,
//! `DisplaySettings`, `DirtyRect`, `SilkResizeHandshake`, `SexOsScanoutSurface`)
//! and `crates/foreplay-showcase/src/launch.rs` (`LaunchOptions`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

/// Target execution host (mirrors `foreplay_platform::HostTarget`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostTarget {
    LinuxDesktop,
    SteamDeck,
    MacOsAppleSilicon,
    WindowsDesktop,
    WebGpuBrowser,
    SexOsSilkUserspace,
}

impl HostTarget {
    #[inline]
    pub const fn is_sexos(self) -> bool {
        matches!(self, Self::SexOsSilkUserspace)
    }

    #[inline]
    pub const fn is_handheld(self) -> bool {
        matches!(self, Self::SteamDeck)
    }
}

/// Target frame-rate limiter behavior (mirrors `foreplay_platform::FrameRateCap`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameRateCap {
    Uncapped,
    Fixed(u32),
    MonitorRefresh,
}

/// High-level display and presentation settings (mirrors `foreplay_platform::DisplaySettings`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DisplaySettings {
    pub frame_rate_cap: FrameRateCap,
    pub vsync: bool,
    resolution_scale: f32,
    pub borderless_fullscreen: bool,
    /// Actual output refresh rate reported by Display (0 = unknown until reported).
    pub monitor_refresh_hz: u32,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self {
            frame_rate_cap: FrameRateCap::MonitorRefresh,
            vsync: true,
            resolution_scale: 1.0,
            borderless_fullscreen: false,
            monitor_refresh_hz: 0,
        }
    }
}

impl DisplaySettings {
    #[inline]
    pub const fn resolution_scale(&self) -> f32 {
        self.resolution_scale
    }

    pub fn set_resolution_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.resolution_scale = scale.clamp(0.5, 2.0);
        }
    }

    pub fn scaled_viewport_size(&self, native_width: u32, native_height: u32) -> (u32, u32) {
        let scaled_w = ((native_width as f32) * self.resolution_scale + 0.5).max(1.0) as u32;
        let scaled_h = ((native_height as f32) * self.resolution_scale + 0.5).max(1.0) as u32;
        (scaled_w, scaled_h)
    }

    /// Target frame interval in microseconds derived from the real display refresh rate
    /// (never hardcoding 60 Hz when Display reports 120/240/360 Hz). Returns `None` for
    /// uncapped mode or when `MonitorRefresh` has not yet learned a panel refresh rate.
    pub const fn target_frame_us(&self) -> Option<u64> {
        match self.frame_rate_cap {
            FrameRateCap::Uncapped => None,
            FrameRateCap::Fixed(fps) if fps > 0 => Some(1_000_000u64 / fps as u64),
            FrameRateCap::Fixed(_) => None,
            FrameRateCap::MonitorRefresh if self.monitor_refresh_hz > 0 => {
                Some(1_000_000u64 / self.monitor_refresh_hz as u64)
            }
            FrameRateCap::MonitorRefresh => None,
        }
    }
}

/// Bounding dirty rectangle for partial scanout damage tracking.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl DirtyRect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = self.x.saturating_add(self.width).max(other.x.saturating_add(other.width));
        let y2 = self.y.saturating_add(self.height).max(other.y.saturating_add(other.height));
        Self {
            x: x1,
            y: y1,
            width: x2.saturating_sub(x1),
            height: y2.saturating_sub(y1),
        }
    }
}

/// Silk desktop window resize handshake tracking.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SilkResizeHandshake {
    pub pending_width: u32,
    pub pending_height: u32,
    pub request_generation: u64,
    pub acked_generation: u64,
}

impl SilkResizeHandshake {
    pub const fn is_pending(&self) -> bool {
        self.request_generation > self.acked_generation
    }
}

/// RGBA8 software scanout framebuffer with pitch, dirty-rect tracking, XRGB8888
/// export for SexOS `Window::frame`, and Silk window resize handshake metadata.
#[derive(Clone, Debug)]
pub struct SexOsScanoutSurface {
    width: u32,
    height: u32,
    pitch: usize,
    pixels: Vec<u8>,
    dirty_rect: Option<DirtyRect>,
    handshake: SilkResizeHandshake,
}

impl SexOsScanoutSurface {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pitch = (w as usize) * 4;
        Self {
            width: w,
            height: h,
            pitch,
            pixels: vec![0; pitch * (h as usize)],
            dirty_rect: Some(DirtyRect::new(0, 0, w, h)),
            handshake: SilkResizeHandshake::default(),
        }
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub const fn pitch(&self) -> usize {
        self.pitch
    }

    pub fn buffer(&self) -> &[u8] {
        &self.pixels
    }

    pub fn buffer_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    pub const fn dirty_rect(&self) -> Option<DirtyRect> {
        self.dirty_rect
    }

    pub const fn is_dirty(&self) -> bool {
        self.dirty_rect.is_some()
    }

    pub fn clear_dirty(&mut self) {
        self.dirty_rect = None;
    }

    pub fn mark_dirty(&mut self, rect: DirtyRect) {
        let clamped = DirtyRect {
            x: rect.x.min(self.width),
            y: rect.y.min(self.height),
            width: rect.width.min(self.width.saturating_sub(rect.x)),
            height: rect.height.min(self.height.saturating_sub(rect.y)),
        };
        if clamped.width == 0 || clamped.height == 0 {
            return;
        }
        self.dirty_rect = Some(match self.dirty_rect {
            Some(existing) => existing.union(&clamped),
            None => clamped,
        });
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_rect = Some(DirtyRect::new(0, 0, self.width, self.height));
    }

    pub const fn resize_handshake(&self) -> &SilkResizeHandshake {
        &self.handshake
    }

    pub fn request_silk_resize(&mut self, new_width: u32, new_height: u32) {
        self.handshake.pending_width = new_width.max(1);
        self.handshake.pending_height = new_height.max(1);
        self.handshake.request_generation += 1;
    }

    pub fn ack_silk_resize(&mut self) {
        if !self.handshake.is_pending() {
            return;
        }
        self.width = self.handshake.pending_width;
        self.height = self.handshake.pending_height;
        self.pitch = (self.width as usize) * 4;
        self.pixels.resize(self.pitch * (self.height as usize), 0);
        self.pixels.fill(0);
        self.handshake.acked_generation = self.handshake.request_generation;
        self.mark_all_dirty();
    }

    pub fn put_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let offset = (y as usize) * self.pitch + (x as usize) * 4;
        self.pixels[offset..offset + 4].copy_from_slice(&rgba);
        self.mark_dirty(DirtyRect::new(x, y, 1, 1));
    }

    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let offset = (y as usize) * self.pitch + (x as usize) * 4;
        let mut rgba = [0u8; 4];
        rgba.copy_from_slice(&self.pixels[offset..offset + 4]);
        Some(rgba)
    }

    pub fn clear(&mut self, rgba: [u8; 4]) {
        for chunk in self.pixels.chunks_exact_mut(4) {
            chunk.copy_from_slice(&rgba);
        }
        self.mark_all_dirty();
    }

    /// Blit RGBA8 surface into a SexOS `0x00RRGGBB` pixel area (`Window::frame`), returning rows copied.
    pub fn blit_xrgb8888(&self, dst: &mut [u32], dst_stride_px: usize) -> usize {
        if dst_stride_px == 0 {
            return 0;
        }
        let copy_w = (self.width as usize).min(dst_stride_px);
        let max_rows = dst.len() / dst_stride_px;
        let copy_h = (self.height as usize).min(max_rows);
        for y in 0..copy_h {
            let src_row = &self.pixels[y * self.pitch..y * self.pitch + copy_w * 4];
            let dst_row = &mut dst[y * dst_stride_px..y * dst_stride_px + copy_w];
            for (x, px) in src_row.chunks_exact(4).enumerate() {
                dst_row[x] = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
            }
        }
        copy_h
    }
}

/// Platform presentation surface implemented by SexOS windows, SDL, or headless test surfaces.
pub trait SurfaceBackend {
    fn surface_size(&self) -> (u32, u32);
    fn set_title(&mut self, title: &str);
    fn request_fullscreen(&mut self, enabled: bool) -> bool;
    fn is_fullscreen(&self) -> bool;
    fn present_surface(&mut self, surface: &mut SexOsScanoutSurface);
    /// Reported panel refresh rate in Hz (`0` when unknown).
    fn refresh_rate_hz(&self) -> u32 {
        0
    }
}

/// Headless RGBA8/XRGB8888 scanout sink capturing presents, dirty rects, and fullscreen state.
#[derive(Clone, Debug)]
pub struct SoftwareScanoutSurface {
    pub width: u32,
    pub height: u32,
    pub title: String,
    pub fullscreen_requested: bool,
    pub fullscreen_active: bool,
    pub refresh_hz: u32,
    pub presents: u64,
    pub last_dirty: Option<DirtyRect>,
    pub last_xrgb: Vec<u32>,
}

impl SoftwareScanoutSurface {
    pub fn new(width: u32, height: u32, refresh_hz: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            title: String::new(),
            fullscreen_requested: false,
            fullscreen_active: false,
            refresh_hz,
            presents: 0,
            last_dirty: None,
            last_xrgb: vec![0; (w as usize) * (h as usize)],
        }
    }

    /// Confirm Shell's exclusive fullscreen reply (`sex_pdx::fullscreen::decode_state`).
    pub fn ack_fullscreen(&mut self, active: bool) {
        self.fullscreen_active = active;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.last_xrgb
            .resize((self.width as usize) * (self.height as usize), 0);
    }
}

impl SurfaceBackend for SoftwareScanoutSurface {
    fn surface_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn set_title(&mut self, title: &str) {
        self.title = title.to_string();
    }

    fn request_fullscreen(&mut self, enabled: bool) -> bool {
        self.fullscreen_requested = enabled;
        true
    }

    fn is_fullscreen(&self) -> bool {
        self.fullscreen_active
    }

    fn present_surface(&mut self, surface: &mut SexOsScanoutSurface) {
        if surface.width() != self.width || surface.height() != self.height {
            self.resize(surface.width(), surface.height());
        }
        self.last_dirty = surface.dirty_rect();
        let _ = surface.blit_xrgb8888(&mut self.last_xrgb, self.width as usize);
        surface.clear_dirty();
        self.presents = self.presents.saturating_add(1);
    }

    fn refresh_rate_hz(&self) -> u32 {
        self.refresh_hz
    }
}

/// Zero-allocation frame-pacing telemetry driven by the real display mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePacer {
    target_us: Option<u64>,
    last_present_us: Option<u64>,
    pub frames_presented: u64,
    pub total_frame_us: u64,
    pub last_frame_us: u64,
    pub max_frame_us: u64,
    pub dropped_deadlines: u64,
}

impl FramePacer {
    pub const fn new(settings: &DisplaySettings) -> Self {
        Self {
            target_us: settings.target_frame_us(),
            last_present_us: None,
            frames_presented: 0,
            total_frame_us: 0,
            last_frame_us: 0,
            max_frame_us: 0,
            dropped_deadlines: 0,
        }
    }

    pub const fn target_us(&self) -> Option<u64> {
        self.target_us
    }

    pub fn update_settings(&mut self, settings: &DisplaySettings) {
        self.target_us = settings.target_frame_us();
    }

    /// How many microseconds to sleep before presenting the next frame at `now_us`.
    pub fn sleep_remaining_us(&self, now_us: u64) -> u64 {
        let (Some(target), Some(last)) = (self.target_us, self.last_present_us) else {
            return 0;
        };
        target.saturating_sub(now_us.saturating_sub(last))
    }

    /// Record a frame presentation timestamp in microseconds.
    pub fn record_present(&mut self, now_us: u64) {
        if let Some(prev) = self.last_present_us {
            let dt = now_us.saturating_sub(prev);
            self.last_frame_us = dt;
            self.total_frame_us = self.total_frame_us.saturating_add(dt);
            if dt > self.max_frame_us {
                self.max_frame_us = dt;
            }
            if let Some(target) = self.target_us {
                // Allow 10% jitter tolerance before counting a missed deadline.
                if dt > target.saturating_add(target / 10) {
                    self.dropped_deadlines = self.dropped_deadlines.saturating_add(1);
                }
            }
        }
        self.last_present_us = Some(now_us);
        self.frames_presented = self.frames_presented.saturating_add(1);
    }

    /// Average FPS multiplied by 10 (e.g. `600` = `60.0 FPS`, `3600` = `360.0 FPS`).
    pub const fn avg_fps_x10(&self) -> u32 {
        if self.frames_presented < 2 || self.total_frame_us == 0 {
            return 0;
        }
        let intervals = self.frames_presented - 1;
        let scaled = (intervals as u128).saturating_mul(10_000_000u128);
        (scaled / self.total_frame_us as u128) as u32
    }
}

/// Launch options matching `foreplay_showcase::launch::LaunchOptions` plus SexOS flags.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchArgs {
    pub play: bool,
    pub project: Option<String>,
    pub spawn: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub render_scale: f32,
    pub budget_ms: Option<f32>,
    pub bench_frames: u32,
    pub fullscreen: Option<bool>,
    pub audio_enabled: bool,
    pub controller_profile: Option<String>,
}

impl Default for LaunchArgs {
    fn default() -> Self {
        Self {
            play: true,
            project: None,
            spawn: "plaza".to_string(),
            width: None,
            height: None,
            render_scale: 1.0,
            budget_ms: None,
            bench_frames: 0,
            fullscreen: None,
            audio_enabled: true,
            controller_profile: None,
        }
    }
}

impl LaunchArgs {
    /// Parse CLI arguments into [`LaunchArgs`], rejecting malformed values cleanly.
    pub fn parse<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<Self, &'static str> {
        let mut out = Self::default();
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg {
                "--play" => out.play = true,
                "--still" => out.play = false,
                "--fullscreen" => out.fullscreen = Some(true),
                "--windowed" => out.fullscreen = Some(false),
                "--fixed-res" => out.budget_ms = None,
                "--no-audio" => out.audio_enabled = false,
                "--project" => {
                    let v = iter.next().ok_or("--project needs a value")?;
                    crate::launcher::validate_project_path(v)?;
                    out.project = Some(v.to_string());
                }
                "--spawn" => {
                    let v = iter.next().ok_or("--spawn needs a value")?;
                    crate::launcher::validate_arg_token(v, 64)?;
                    out.spawn = v.to_string();
                }
                "--width" => {
                    let v = iter.next().ok_or("--width needs a value")?;
                    let w: u32 = v.parse().map_err(|_| "invalid --width")?;
                    if w == 0 || w > 7680 {
                        return Err("--width out of range");
                    }
                    out.width = Some(w);
                }
                "--height" => {
                    let v = iter.next().ok_or("--height needs a value")?;
                    let h: u32 = v.parse().map_err(|_| "invalid --height")?;
                    if h == 0 || h > 4320 {
                        return Err("--height out of range");
                    }
                    out.height = Some(h);
                }
                "--scale" => {
                    let v = iter.next().ok_or("--scale needs a value")?;
                    let s: f32 = v.parse().map_err(|_| "invalid --scale")?;
                    if !s.is_finite() || !(0.5..=2.0).contains(&s) {
                        return Err("--scale out of range");
                    }
                    out.render_scale = s;
                }
                "--budget-ms" => {
                    let v = iter.next().ok_or("--budget-ms needs a value")?;
                    let b: f32 = v.parse().map_err(|_| "invalid --budget-ms")?;
                    if !b.is_finite() || !(1.0..=250.0).contains(&b) {
                        return Err("--budget-ms out of range");
                    }
                    out.budget_ms = Some(b);
                }
                "--bench" => {
                    let v = iter.next().ok_or("--bench needs a value")?;
                    out.bench_frames = v.parse().map_err(|_| "invalid --bench")?;
                }
                "--controller-profile" => {
                    let v = iter.next().ok_or("--controller-profile needs a value")?;
                    crate::launcher::validate_arg_token(v, 48)?;
                    out.controller_profile = Some(v.to_string());
                }
                _ => return Err("unknown Foreplay launch argument"),
            }
        }
        Ok(out)
    }

    /// Format arguments as a single space-separated command line string.
    pub fn to_cmdline(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.play {
            parts.push("--play".to_string());
        } else {
            parts.push("--still".to_string());
        }
        if let Some(fs) = self.fullscreen {
            parts.push(if fs { "--fullscreen" } else { "--windowed" }.to_string());
        }
        if !self.spawn.is_empty() {
            parts.push(format!("--spawn {}", self.spawn));
        }
        if let Some(w) = self.width {
            parts.push(format!("--width {w}"));
        }
        if let Some(h) = self.height {
            parts.push(format!("--height {h}"));
        }
        if let Some(p) = &self.project {
            parts.push(format!("--project {p}"));
        }
        if let Some(c) = &self.controller_profile {
            parts.push(format!("--controller-profile {c}"));
        }
        if !self.audio_enabled {
            parts.push("--no-audio".to_string());
        }
        if self.bench_frames > 0 {
            parts.push(format!("--bench {}", self.bench_frames));
        }
        parts.join(" ")
    }
}
