// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The objects a display driver exposes and the state they are in.
//!
//! Connector: a physical (or virtual) output and the modes it accepts.
//! CRTC: a scanout engine (Intel pipe+transcoder, virtio-gpu scanout) running one mode.
//! Plane: one layer a CRTC blends: primary picture, cursor or overlay (video).
//! Framebuffer: pixels a plane reads, registered with the driver beforehand.

use alloc::string::String;
use alloc::vec::Vec;
use crate::mode::Mode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ConnectorKind { Virtual = 0, Edp = 1, DisplayPort = 2, Hdmi = 3, Dvi = 4, Vga = 5, Lvds = 6, Dsi = 7 }
impl ConnectorKind {
    pub fn from(v: u8) -> Self {
        match v { 1 => Self::Edp, 2 => Self::DisplayPort, 3 => Self::Hdmi, 4 => Self::Dvi, 5 => Self::Vga, 6 => Self::Lvds, 7 => Self::Dsi, _ => Self::Virtual }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Virtual => "Virtual", Self::Edp => "eDP", Self::DisplayPort => "DP", Self::Hdmi => "HDMI",
            Self::Dvi => "DVI", Self::Vga => "VGA", Self::Lvds => "LVDS", Self::Dsi => "DSI" }
    }
    /// Built into the machine (a laptop panel), so it is the first screen.
    pub fn internal(self) -> bool { matches!(self, Self::Edp | Self::Lvds | Self::Dsi) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status { Disconnected = 0, Connected = 1, Unknown = 2 }
impl Status { pub fn from(v: u8) -> Self { match v { 0 => Self::Disconnected, 1 => Self::Connected, _ => Self::Unknown } } }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PlaneKind { Primary = 0, Cursor = 1, Overlay = 2 }

/// Pixel formats, as bits in a plane's `formats` mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format { Xrgb8888 = 0, Argb8888 = 1, Xbgr8888 = 2, Rgb565 = 3, Nv12 = 4, Xrgb2101010 = 5 }
impl Format {
    pub const fn bit(self) -> u32 { 1 << self as u8 }
    pub fn from(v: u8) -> Option<Self> {
        Some(match v { 0 => Self::Xrgb8888, 1 => Self::Argb8888, 2 => Self::Xbgr8888, 3 => Self::Rgb565, 4 => Self::Nv12, 5 => Self::Xrgb2101010, _ => return None })
    }
    /// Bytes per pixel of the first (luma) plane.
    pub fn bytes(self) -> u32 { match self { Self::Rgb565 => 2, Self::Nv12 => 1, _ => 4 } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect { pub x: i32, pub y: i32, pub w: u32, pub h: u32 }
impl Rect {
    #[inline]
    pub const fn new(x: i32, y: i32, w: u32, h: u32) -> Self { Self { x, y, w, h } }
    #[inline]
    pub const fn is_empty(&self) -> bool { self.w == 0 || self.h == 0 }
    #[inline]
    pub const fn area(&self) -> u64 { self.w as u64 * self.h as u64 }
    #[inline]
    pub fn right(&self) -> i64 { self.x as i64 + self.w as i64 }
    #[inline]
    pub fn bottom(&self) -> i64 { self.y as i64 + self.h as i64 }
    #[inline]
    pub fn intersects(&self, o: &Rect) -> bool {
        (self.x as i64) < o.right() && (o.x as i64) < self.right() && (self.y as i64) < o.bottom() && (o.y as i64) < self.bottom()
    }
    #[inline]
    pub fn contains(&self, o: &Rect) -> bool {
        self.x <= o.x && self.y <= o.y && o.right() <= self.right() && o.bottom() <= self.bottom()
    }
    #[inline]
    pub fn contains_point(&self, x: i32, y: i32) -> bool {
        x >= self.x && y >= self.y && (x as i64) < self.right() && (y as i64) < self.bottom()
    }
    /// Exact non-empty overlap of two rectangles, or `None` if disjoint or empty.
    #[inline]
    pub fn intersection(&self, o: &Rect) -> Option<Rect> {
        if self.is_empty() || o.is_empty() { return None; }
        let l = (self.x as i64).max(o.x as i64);
        let t = (self.y as i64).max(o.y as i64);
        let r = self.right().min(o.right());
        let b = self.bottom().min(o.bottom());
        if r <= l || b <= t { return None; }
        Some(Rect::new(l as i32, t as i32, (r - l) as u32, (b - t) as u32))
    }
    /// Bounding box containing both rectangles (ignoring empty operands).
    #[inline]
    pub fn union(&self, o: &Rect) -> Rect {
        if self.is_empty() { return *o; }
        if o.is_empty() { return *self; }
        let l = (self.x as i64).min(o.x as i64);
        let t = (self.y as i64).min(o.y as i64);
        let r = self.right().max(o.right());
        let b = self.bottom().max(o.bottom());
        Rect::new(
            l as i32,
            t as i32,
            (r - l).clamp(0, u32::MAX as i64) as u32,
            (b - t).clamp(0, u32::MAX as i64) as u32,
        )
    }
    /// True if two non-empty rectangles overlap or touch along an edge or corner.
    #[inline]
    fn touches(&self, o: &Rect) -> bool {
        (self.x as i64) <= o.right()
            && (o.x as i64) <= self.right()
            && (self.y as i64) <= o.bottom()
            && (o.y as i64) <= self.bottom()
    }
}

/// Coalesces dirty-damage rectangles in place with zero heap allocation.
///
/// 1. Drops empty rectangles (`w == 0 || h == 0`).
/// 2. Iteratively merges overlapping or edge-adjacent rectangles whose union
///    either removes overlap/containment or adds zero wasted pixels (same span).
/// 3. If more than `max_rects` remain, merges pairs to satisfy `rects.len() <= max_rects`
///    (collapsing to a single bounding box when `max_rects == 1`, or picking the
///    lowest-waste pair when `max_rects > 1`).
pub fn coalesce_damage(rects: &mut Vec<Rect>, max_rects: usize) {
    if max_rects == 0 {
        rects.clear();
        return;
    }
    rects.retain(|r| !r.is_empty());
    if rects.len() <= 1 {
        return;
    }
    if max_rects == 1 {
        let mut acc = rects[0];
        for r in &rects[1..] {
            acc = acc.union(r);
        }
        rects.clear();
        rects.push(acc);
        return;
    }

    // Fast in-place merge pass: absorb contained, overlapping, or edge-aligned adjacent rects.
    let mut changed = true;
    while changed && rects.len() > 1 {
        changed = false;
        let mut i = 0usize;
        while i < rects.len() {
            let mut j = i + 1;
            while j < rects.len() {
                let a = rects[i];
                let b = rects[j];
                let can_merge = if a.intersects(&b) {
                    true
                } else if a.touches(&b) {
                    // Exact zero-waste adjacency (same horizontal or vertical span).
                    (a.x == b.x && a.w == b.w) || (a.y == b.y && a.h == b.h)
                } else {
                    false
                };
                if can_merge {
                    rects[i] = a.union(&b);
                    rects.swap_remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }

    // If hardware damage list cap is still exceeded, greedily merge lowest-waste pairs.
    while rects.len() > max_rects {
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_waste = u128::MAX;
        let n = rects.len();
        for i in 0..n {
            let ai = rects[i];
            let area_i = ai.area() as u128;
            for j in (i + 1)..n {
                let aj = rects[j];
                let u = ai.union(&aj);
                let waste = (u.area() as u128).saturating_sub(area_i + aj.area() as u128);
                if waste < best_waste {
                    best_waste = waste;
                    best_i = i;
                    best_j = j;
                    if waste == 0 {
                        break;
                    }
                }
            }
            if best_waste == 0 {
                break;
            }
        }
        rects[best_i] = rects[best_i].union(&rects[best_j]);
        rects.swap_remove(best_j);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connector {
    pub kind: ConnectorKind,
    /// 1-based number among connectors of the same kind ("HDMI-2").
    pub number: u8,
    pub status: Status,
    pub modes: Vec<Mode>,
    pub width_mm: u16,
    pub height_mm: u16,
    /// Monitor name from EDID, empty when unknown.
    pub monitor: String,
    /// Bit `n` set: CRTC `n` can drive this connector.
    pub possible_crtcs: u32,
    /// Virtual outputs (virtio-gpu) accept any valid mode, not only listed ones.
    pub any_mode: bool,
}
impl Connector {
    pub fn new(kind: ConnectorKind, number: u8, possible_crtcs: u32) -> Self {
        Self { kind, number, status: Status::Unknown, modes: Vec::new(), width_mm: 0, height_mm: 0,
            monitor: String::new(), possible_crtcs, any_mode: kind == ConnectorKind::Virtual }
    }
    pub fn accepts(&self, m: &Mode) -> bool {
        m.valid() && (self.any_mode || self.modes.iter().any(|o| o.same_timing(m)))
    }
    pub fn preferred(&self) -> Option<Mode> {
        self.modes.iter().copied().find(|m| m.preferred()).or_else(|| self.modes.first().copied())
    }
    /// Fill status, size, name and modes from a parsed EDID.
    pub fn apply_edid(&mut self, e: &crate::edid::Edid) {
        self.status = Status::Connected;
        self.width_mm = e.width_mm;
        self.height_mm = e.height_mm;
        self.monitor = e.name.clone();
        self.modes = e.modes.clone();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub kind: PlaneKind,
    pub possible_crtcs: u32,
    pub formats: u32,
    pub max_width: u32,
    pub max_height: u32,
    /// The plane can scale (src size differs from dst size).
    pub scaling: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Framebuffer { pub width: u32, pub height: u32, pub stride: u32, pub format: Format }
impl Framebuffer {
    pub fn valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.width.checked_mul(self.format.bytes()).is_some_and(|row| self.stride >= row)
    }
}

/// What the hardware has: fixed for the life of the driver, apart from connector status and modes.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Device {
    pub connectors: Vec<Connector>,
    /// Number of CRTCs.
    pub crtcs: u32,
    pub planes: Vec<Plane>,
}
impl Device {
    pub fn primary_plane(&self, crtc: u32) -> Option<usize> {
        self.plane_of(crtc, PlaneKind::Primary)
    }
    pub fn plane_of(&self, crtc: u32, kind: PlaneKind) -> Option<usize> {
        if crtc >= self.crtcs { return None; }
        let bit = 1u32.checked_shl(crtc)?;
        self.planes.iter().position(|p| p.kind == kind && p.possible_crtcs & bit != 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Crtc { pub active: bool, pub mode: Option<Mode> }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PlaneState { pub crtc: Option<u32>, pub fb: Option<u32>, pub src: Rect, pub dst: Rect }

/// The configuration the hardware is in, or would be in after a commit.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct State {
    pub crtcs: Vec<Crtc>,
    /// The CRTC each connector is bound to.
    pub connectors: Vec<Option<u32>>,
    pub planes: Vec<PlaneState>,
    /// Registered framebuffers by id (index); `None` once removed.
    pub fbs: Vec<Option<Framebuffer>>,
}
impl State {
    /// Everything off: the state a driver starts from when it cannot read firmware's.
    pub fn off(dev: &Device) -> Self {
        Self { crtcs: alloc::vec![Crtc::default(); dev.crtcs as usize],
            connectors: alloc::vec![None; dev.connectors.len()],
            planes: alloc::vec![PlaneState::default(); dev.planes.len()], fbs: Vec::new() }
    }
    pub fn add_fb(&mut self, fb: Framebuffer) -> Option<u32> {
        if !fb.valid() { return None; }
        if let Some(i) = self.fbs.iter().position(|f| f.is_none()) {
            let id = u32::try_from(i).ok()?;
            self.fbs[i] = Some(fb);
            return Some(id);
        }
        let id = u32::try_from(self.fbs.len()).ok()?;
        self.fbs.push(Some(fb));
        Some(id)
    }
    /// A framebuffer still shown by a plane cannot be removed.
    pub fn remove_fb(&mut self, id: u32) -> bool {
        if self.planes.iter().any(|p| p.fb == Some(id)) { return false; }
        match self.fbs.get_mut(id as usize) { Some(f @ Some(_)) => { *f = None; true } _ => false }
    }
    pub fn fb(&self, id: u32) -> Option<Framebuffer> { self.fbs.get(id as usize).copied().flatten() }
    pub fn crtc_connectors(&self, crtc: u32) -> impl Iterator<Item = usize> + '_ {
        self.connectors.iter().enumerate().filter(move |(_, c)| **c == Some(crtc)).map(|(i, _)| i)
    }
}
