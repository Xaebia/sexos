// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Atomic commits: a list of changes checked as a whole against the device.
//! [`check`] returns the complete next state, or why it cannot exist. Drivers
//! program hardware only from a checked state, so a refused commit leaves the
//! screen exactly as it was.

use alloc::vec::Vec;
use crate::mode::Mode;
use crate::model::{Device, PlaneKind, PlaneState, Rect, State, Status};

/// The commit may change modes (blanks the screen briefly). Without it only
/// plane changes (flips, cursor moves) pass.
pub const ALLOW_MODESET: u32 = 1 << 0;
/// Check only; never touch hardware.
pub const TEST_ONLY: u32 = 1 << 1;
/// Send a [`FlipEvent`] for each touched CRTC when the change reaches the screen.
pub const PAGE_FLIP_EVENT: u32 = 1 << 2;
/// Return before vblank; the event reports completion.
pub const NONBLOCK: u32 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Bind a connector to a CRTC, or unbind it.
    Route { connector: u32, crtc: Option<u32> },
    Active { crtc: u32, on: bool },
    Mode { crtc: u32, mode: Option<Mode> },
    /// Full plane setup: which CRTC, which framebuffer, which part of it, where.
    Plane { plane: u32, crtc: Option<u32>, fb: Option<u32>, src: Rect, dst: Rect },
    /// Page flip: same geometry, new framebuffer.
    Flip { plane: u32, fb: u32 },
    /// Move a plane (the cursor) without changing what it shows.
    Move { plane: u32, x: i32, y: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Commit<'a> { pub changes: &'a [Change], pub flags: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitError {
    NoSuchConnector(u32),
    NoSuchCrtc(u32),
    NoSuchPlane(u32),
    NoSuchFramebuffer(u32),
    /// The connector cannot be wired to that CRTC.
    CrtcNotPossible { connector: u32, crtc: u32 },
    PlaneNotPossible { plane: u32, crtc: u32 },
    ConnectorDisconnected(u32),
    /// Active CRTC with no mode, or no connector.
    CrtcIncomplete(u32),
    /// A bound connector does not accept the CRTC's mode.
    ModeRejected { connector: u32, crtc: u32 },
    /// Active CRTC without a primary plane showing something.
    NoPrimary(u32),
    PlaneOnInactiveCrtc(u32),
    FormatUnsupported(u32),
    /// Source rectangle empty or outside its framebuffer.
    BadSource(u32),
    /// Plane cannot scale, or exceeds its size limit.
    BadSize(u32),
    /// Plane lies entirely outside its CRTC's picture.
    Offscreen(u32),
    /// Flip or move on a disabled plane.
    PlaneDisabled(u32),
    /// The commit needs a modeset but did not allow it.
    ModesetNotAllowed,
}

/// The result of a successful check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub state: State,
    /// CRTCs whose timing, activity or routing changed: the driver must modeset them.
    pub modeset: u32,
    /// CRTCs with any change, modeset or not: these get flip events.
    pub touched: u32,
}

/// Zero-allocation bitmask diff between two [`State`] snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct StateDiff {
    /// CRTCs whose `active` or `mode` changed (bits `0..32`).
    pub crtcs: u32,
    /// CRTCs requiring a full modeset (activity, active mode, or connector routing changed).
    pub modeset: u32,
    /// Planes whose state changed (bits `0..64`).
    pub planes: u64,
    /// Connectors whose CRTC routing changed (bits `0..64`).
    pub connectors: u64,
    /// Set if any plane with index `>= 64` changed.
    pub overflow_planes: bool,
    /// Set if any connector with index `>= 64` changed.
    pub overflow_connectors: bool,
}

impl StateDiff {
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.crtcs == 0
            && self.modeset == 0
            && self.planes == 0
            && self.connectors == 0
            && !self.overflow_planes
            && !self.overflow_connectors
    }
}

/// Computes an O(N) zero-allocation bitmask diff between two [`State`] snapshots.
pub fn diff(prev: &State, next: &State) -> StateDiff {
    let mut out = StateDiff::default();
    let n_crtcs = prev.crtcs.len().max(next.crtcs.len()).min(32);
    for c in 0..n_crtcs {
        let a = prev.crtcs.get(c).copied().unwrap_or_default();
        let b = next.crtcs.get(c).copied().unwrap_or_default();
        if a != b {
            let bit = 1u32 << c;
            out.crtcs |= bit;
            if a.active != b.active || (b.active && a.mode != b.mode) {
                out.modeset |= bit;
            }
        }
    }
    let n_conns = prev.connectors.len().max(next.connectors.len());
    for i in 0..n_conns {
        let a = prev.connectors.get(i).copied().flatten();
        let b = next.connectors.get(i).copied().flatten();
        if a != b {
            if i < 64 {
                out.connectors |= 1u64 << i;
            } else {
                out.overflow_connectors = true;
            }
            if let Some(c) = a {
                if c < 32 { out.modeset |= 1u32 << c; }
            }
            if let Some(c) = b {
                if c < 32 { out.modeset |= 1u32 << c; }
            }
        }
    }
    let n_planes = prev.planes.len().max(next.planes.len());
    for i in 0..n_planes {
        let a = prev.planes.get(i).copied().unwrap_or_default();
        let b = next.planes.get(i).copied().unwrap_or_default();
        if a != b {
            if i < 64 {
                out.planes |= 1u64 << i;
            } else {
                out.overflow_planes = true;
            }
        }
    }
    out
}

/// Reported at vblank after a flip reaches the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipEvent { pub crtc: u32, pub sequence: u64, pub time_us: u64 }

pub fn check(dev: &Device, cur: &State, commit: Commit<'_>) -> Result<Checked, CommitError> {
    let mut next = cur.clone();
    let mut touched = 0u32;
    let mut state_changed_crtcs = 0u32;
    let mut route_changed_crtcs = 0u32;
    let crtc_count = dev.crtcs.min(32).min(next.crtcs.len() as u32);
    let plane_count = next.planes.len();
    let crtc_bit = |c: u32| -> Result<u32, CommitError> {
        if c < crtc_count { Ok(1u32 << c) } else { Err(CommitError::NoSuchCrtc(c)) }
    };
    let plane_cap = |p: u32| -> Result<&crate::model::Plane, CommitError> {
        let idx = p as usize;
        if idx < plane_count {
            dev.planes.get(idx).ok_or(CommitError::NoSuchPlane(p))
        } else {
            Err(CommitError::NoSuchPlane(p))
        }
    };
    for ch in commit.changes {
        match *ch {
            Change::Route { connector, crtc } => {
                let idx = connector as usize;
                let con = if idx < next.connectors.len() {
                    dev.connectors.get(idx).ok_or(CommitError::NoSuchConnector(connector))?
                } else {
                    return Err(CommitError::NoSuchConnector(connector));
                };
                if let Some(c) = crtc {
                    let bit = crtc_bit(c)?;
                    if con.possible_crtcs & bit == 0 { return Err(CommitError::CrtcNotPossible { connector, crtc: c }); }
                }
                let old = next.connectors[idx];
                if let Some(old_c) = old {
                    if let Some(bit) = 1u32.checked_shl(old_c) {
                        touched |= bit;
                        if old_c < crtc_count && old != crtc {
                            route_changed_crtcs |= bit;
                        }
                    }
                }
                if let Some(c) = crtc {
                    let bit = 1u32 << c;
                    touched |= bit;
                    if old != crtc {
                        route_changed_crtcs |= bit;
                    }
                }
                next.connectors[idx] = crtc;
            }
            Change::Active { crtc, on } => {
                let bit = crtc_bit(crtc)?;
                next.crtcs[crtc as usize].active = on;
                touched |= bit;
                state_changed_crtcs |= bit;
            }
            Change::Mode { crtc, mode } => {
                let bit = crtc_bit(crtc)?;
                next.crtcs[crtc as usize].mode = mode;
                touched |= bit;
                state_changed_crtcs |= bit;
            }
            Change::Plane { plane: p, crtc, fb, src, dst } => {
                let pl = plane_cap(p)?;
                if let Some(c) = crtc {
                    let bit = crtc_bit(c)?;
                    if pl.possible_crtcs & bit == 0 { return Err(CommitError::PlaneNotPossible { plane: p, crtc: c }); }
                    touched |= bit;
                }
                if let Some(old) = next.planes[p as usize].crtc {
                    if let Some(bit) = 1u32.checked_shl(old) { touched |= bit; }
                }
                next.planes[p as usize] = PlaneState { crtc, fb, src, dst };
            }
            Change::Flip { plane: p, fb } => {
                plane_cap(p)?;
                let st = &mut next.planes[p as usize];
                let c = st.crtc.filter(|_| st.fb.is_some()).ok_or(CommitError::PlaneDisabled(p))?;
                let bit = crtc_bit(c)?;
                st.fb = Some(fb);
                touched |= bit;
            }
            Change::Move { plane: p, x, y } => {
                plane_cap(p)?;
                let st = &mut next.planes[p as usize];
                let c = st.crtc.filter(|_| st.fb.is_some()).ok_or(CommitError::PlaneDisabled(p))?;
                let bit = crtc_bit(c)?;
                st.dst.x = x; st.dst.y = y;
                touched |= bit;
            }
        }
    }

    // O(popcount) modeset detection: only inspect CRTCs touched by Active, Mode, or Route.
    let mut modeset = 0u32;
    let mut check_mask = state_changed_crtcs | route_changed_crtcs;
    while check_mask != 0 {
        let c = check_mask.trailing_zeros();
        let bit = 1u32 << c;
        check_mask &= check_mask - 1;
        let (a, b) = (&cur.crtcs[c as usize], &next.crtcs[c as usize]);
        let routing_changed = (route_changed_crtcs & bit) != 0
            && cur.crtc_connectors(c).ne(next.crtc_connectors(c));
        if a.active != b.active || (b.active && a.mode != b.mode) || routing_changed {
            modeset |= bit;
        }
    }
    if modeset != 0 && commit.flags & ALLOW_MODESET == 0 { return Err(CommitError::ModesetNotAllowed); }

    // Single pass over connectors: validate bindings, disconnected modesets, and mode acceptance.
    let mut crtc_has_connector = 0u32;
    let mut first_rejected = [u32::MAX; 32];
    for (i, bound) in next.connectors.iter().enumerate() {
        let Some(c) = *bound else { continue };
        let bit = crtc_bit(c)?;
        let Some(con) = dev.connectors.get(i) else { return Err(CommitError::NoSuchConnector(i as u32)); };
        if con.status == Status::Disconnected && modeset & bit != 0 {
            return Err(CommitError::ConnectorDisconnected(i as u32));
        }
        crtc_has_connector |= bit;
        let ci = c as usize;
        if first_rejected[ci] == u32::MAX {
            let cst = next.crtcs[ci];
            if cst.active {
                if let Some(mode) = cst.mode {
                    if mode.valid() && !con.accepts(&mode) {
                        first_rejected[ci] = i as u32;
                    }
                }
            }
        }
    }

    // Single pass over planes to build active-primary CRTC bitmask (O(P) instead of O(K * P)).
    let mut crtc_has_primary = 0u32;
    for (i, p) in next.planes.iter().enumerate() {
        if let (Some(c), Some(_)) = (p.crtc, p.fb) {
            if c < crtc_count && dev.planes.get(i).is_some_and(|pl| pl.kind == PlaneKind::Primary) {
                crtc_has_primary |= 1u32 << c;
            }
        }
    }

    // O(K) CRTC completeness validation preserving exact CRTC-index error precedence.
    for c in 0..crtc_count {
        let st = next.crtcs[c as usize];
        if !st.active { continue; }
        let bit = 1u32 << c;
        if !st.mode.is_some_and(|m| m.valid()) {
            return Err(CommitError::CrtcIncomplete(c));
        }
        let rej = first_rejected[c as usize];
        if rej != u32::MAX {
            return Err(CommitError::ModeRejected { connector: rej, crtc: c });
        }
        if crtc_has_connector & bit == 0 {
            return Err(CommitError::CrtcIncomplete(c));
        }
        if crtc_has_primary & bit == 0 {
            return Err(CommitError::NoPrimary(c));
        }
    }

    // Single pass over planes: validate format, source/destination geometry, scaling, and viewport.
    for (i, st) in next.planes.iter().enumerate() {
        let p = i as u32;
        let (Some(c), Some(fbid)) = (st.crtc, st.fb) else { continue };
        crtc_bit(c)?;
        let crtc = next.crtcs[c as usize];
        let Some(mode) = crtc.mode.filter(|_| crtc.active) else { return Err(CommitError::PlaneOnInactiveCrtc(p)) };
        let fb = next.fb(fbid).ok_or(CommitError::NoSuchFramebuffer(fbid))?;
        let pl = dev.planes.get(i).ok_or(CommitError::NoSuchPlane(p))?;
        if pl.formats & fb.format.bit() == 0 { return Err(CommitError::FormatUnsupported(p)); }
        let whole = Rect::new(0, 0, fb.width, fb.height);
        if st.src.w == 0 || st.src.h == 0 || !whole.contains(&st.src) { return Err(CommitError::BadSource(p)); }
        if st.dst.w == 0 || st.dst.h == 0 || st.dst.w > pl.max_width || st.dst.h > pl.max_height
            || (!pl.scaling && (st.src.w != st.dst.w || st.src.h != st.dst.h)) { return Err(CommitError::BadSize(p)); }
        let screen = Rect::new(0, 0, mode.hdisplay as u32, mode.vdisplay as u32);
        if !screen.intersects(&st.dst) { return Err(CommitError::Offscreen(p)); }
    }
    Ok(Checked { state: next, modeset, touched })
}

/// Extends a hardware frame counter (32-bit or narrower, wrapping) to a 64-bit
/// vblank sequence, so flip events never go backwards.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameCounter { last: Option<u32>, seq: u64, bits: u32 }
impl FrameCounter {
    pub fn new(bits: u32) -> Self { Self { last: None, seq: 0, bits: bits.clamp(1, 32) } }
    #[inline]
    pub fn update(&mut self, raw: u32) -> u64 {
        let mask = if self.bits == 32 { u32::MAX } else { (1u32 << self.bits) - 1 };
        let raw = raw & mask;
        if let Some(last) = self.last { self.seq = self.seq.wrapping_add((raw.wrapping_sub(last) & mask) as u64); }
        self.last = Some(raw);
        self.seq
    }
    #[inline]
    pub fn sequence(&self) -> u64 { self.seq }
}

/// Collects the changes for the usual "light this connector at its preferred
/// mode with this framebuffer full screen" commit.
pub fn light(dev: &Device, connector: u32, crtc: u32, fb: u32, fb_w: u32, fb_h: u32) -> Option<Vec<Change>> {
    let mode = dev.connectors.get(connector as usize)?.preferred()?;
    let primary = dev.primary_plane(crtc)? as u32;
    let (w, h) = (mode.hdisplay as u32, mode.vdisplay as u32);
    Some(alloc::vec![
        Change::Route { connector, crtc: Some(crtc) },
        Change::Mode { crtc, mode: Some(mode) },
        Change::Active { crtc, on: true },
        Change::Plane { plane: primary, crtc: Some(crtc), fb: Some(fb), src: Rect::new(0, 0, fb_w.min(w), fb_h.min(h)), dst: Rect::new(0, 0, fb_w.min(w), fb_h.min(h)) },
    ])
}
