//! Mixed-DPI multi-monitor layout manager with Q16.16 fixed-point scaling,
//! per-EDID-pair profile persistence, and deterministic unplug window rescue.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Q16.16 fixed-point scale factor representing 100% (1.0x).
pub const SCALE_100_Q16: u32 = 65_536;
/// Q16.16 fixed-point scale factor representing 125% (1.25x).
pub const SCALE_125_Q16: u32 = 81_920;
/// Q16.16 fixed-point scale factor representing 150% (1.5x).
pub const SCALE_150_Q16: u32 = 98_304;
/// Q16.16 fixed-point scale factor representing 175% (1.75x).
pub const SCALE_175_Q16: u32 = 114_688;
/// Q16.16 fixed-point scale factor representing 200% (2.0x).
pub const SCALE_200_Q16: u32 = 131_072;
/// Minimum allowed Q16.16 scale factor (50% = 0.5x).
pub const SCALE_MIN_Q16: u32 = 32_768;
/// Maximum allowed Q16.16 scale factor (400% = 4.0x).
pub const SCALE_MAX_Q16: u32 = 262_144;

/// Unique identifier for a connected physical display output.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputId(pub u32);

/// Whether a display output is the built-in laptop panel or an external display.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputKind {
    Internal,
    External,
}

/// Multi-monitor arrangement mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayoutMode {
    ExtendRight,
    ExtendLeft,
    ExtendAbove,
    Mirror,
    ExternalOnly,
    InternalOnly,
}

/// Logical desktop rectangle in global logical pixels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LogicalRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl LogicalRect {
    /// Returns `true` if logical point `(lx, ly)` lies inside `[x, x + width) x [y, y + height)`.
    pub fn contains_point(self, lx: i32, ly: i32) -> bool {
        let rx = (self.x as i64).saturating_add(self.width as i64);
        let ry = (self.y as i64).saturating_add(self.height as i64);
        (lx as i64) >= (self.x as i64)
            && (lx as i64) < rx
            && (ly as i64) >= (self.y as i64)
            && (ly as i64) < ry
    }

    /// Returns `true` if `other` is completely contained inside `self`.
    pub fn contains_rect(self, other: LogicalRect) -> bool {
        let self_r = (self.x as i64).saturating_add(self.width as i64);
        let self_b = (self.y as i64).saturating_add(self.height as i64);
        let other_r = (other.x as i64).saturating_add(other.width as i64);
        let other_b = (other.y as i64).saturating_add(other.height as i64);
        (other.x as i64) >= (self.x as i64)
            && (other.y as i64) >= (self.y as i64)
            && other_r <= self_r
            && other_b <= self_b
    }
}

/// A window's logical geometry and current output assignment.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WindowRect {
    pub id: u64,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub output_id: OutputId,
}

impl WindowRect {
    pub fn as_logical_rect(self) -> LogicalRect {
        LogicalRect {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// Canonical key identifying a pair of displays by their EDID fingerprints.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdidPairKey(pub u64, pub u64);

impl EdidPairKey {
    /// Creates an order-independent canonical key for two EDID fingerprints.
    pub fn new(edid_a: u64, edid_b: u64) -> Self {
        if edid_a <= edid_b {
            Self(edid_a, edid_b)
        } else {
            Self(edid_b, edid_a)
        }
    }
}

/// Saved multi-monitor profile for a specific EDID pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedLayoutProfile {
    pub mode: LayoutMode,
    pub primary_edid: u64,
    /// Per-EDID `scale_q16` overrides.
    pub output_scales: Vec<(u64, u32)>,
}

/// Errors returned by [`MonitorLayoutManager`] operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    OutputNotFound(OutputId),
    DuplicateOutput(OutputId),
    InvalidScale(u32),
    InvalidDimensions,
}

/// Converts a logical pixel delta into physical pixels using Q16.16 scaling
/// with symmetric round-to-nearest integer arithmetic (no floating point).
pub fn logical_to_physical_scalar(logical: i32, scale_q16: u32) -> i32 {
    let scale = scale_q16.clamp(SCALE_MIN_Q16, SCALE_MAX_Q16) as u64;
    let abs_logical = logical.unsigned_abs() as u64;
    let abs_phys = ((abs_logical.saturating_mul(scale)).saturating_add(32_768)) >> 16;
    let clamped = abs_phys.min(i32::MAX as u64) as i64;
    if logical < 0 {
        (-clamped) as i32
    } else {
        clamped as i32
    }
}

/// Converts a physical pixel delta into logical pixels using Q16.16 scaling
/// with symmetric round-to-nearest integer arithmetic (no floating point).
pub fn physical_to_logical_scalar(physical: i32, scale_q16: u32) -> i32 {
    let scale = scale_q16.clamp(SCALE_MIN_Q16, SCALE_MAX_Q16) as u64;
    let abs_phys = physical.unsigned_abs() as u64;
    let numer = (abs_phys << 16).saturating_add(scale / 2);
    let abs_logical = (numer / scale).min(i32::MAX as u64) as i64;
    if physical < 0 {
        (-abs_logical) as i32
    } else {
        abs_logical as i32
    }
}

/// Represents a physical display output and its logical desktop placement.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MonitorOutput {
    pub id: OutputId,
    pub edid_fingerprint: u64,
    pub kind: OutputKind,
    pub phys_width: u32,
    pub phys_height: u32,
    /// Refresh rate in millihertz (e.g. `360_000` for 360 Hz, `60_000` for 60 Hz).
    pub refresh_mhz: u32,
    /// Q16.16 fixed-point DPI scale (e.g. `65536` = 100%, `98304` = 150%).
    pub scale_q16: u32,
    pub logical_x: i32,
    pub logical_y: i32,
    pub primary: bool,
    pub enabled: bool,
}

impl MonitorOutput {
    /// Returns the logical width of this output derived via Q16.16 integer math.
    pub fn logical_width(&self) -> u32 {
        let scale = self.scale_q16.clamp(SCALE_MIN_Q16, SCALE_MAX_Q16) as u64;
        let numer = ((self.phys_width as u64) << 16).saturating_add(scale / 2);
        (numer / scale).max(1) as u32
    }

    /// Returns the logical height of this output derived via Q16.16 integer math.
    pub fn logical_height(&self) -> u32 {
        let scale = self.scale_q16.clamp(SCALE_MIN_Q16, SCALE_MAX_Q16) as u64;
        let numer = ((self.phys_height as u64) << 16).saturating_add(scale / 2);
        (numer / scale).max(1) as u32
    }

    /// Returns this output's logical bounding rectangle in global desktop space.
    pub fn logical_rect(&self) -> LogicalRect {
        LogicalRect {
            x: self.logical_x,
            y: self.logical_y,
            width: self.logical_width(),
            height: self.logical_height(),
        }
    }

    /// Converts global logical coordinates `(lx, ly)` to physical pixel
    /// coordinates relative to this output's top-left corner.
    pub fn logical_to_physical(&self, lx: i32, ly: i32) -> (i32, i32) {
        let rel_x = lx.saturating_sub(self.logical_x);
        let rel_y = ly.saturating_sub(self.logical_y);
        (
            logical_to_physical_scalar(rel_x, self.scale_q16),
            logical_to_physical_scalar(rel_y, self.scale_q16),
        )
    }

    /// Converts physical pixel coordinates `(px, py)` relative to this output
    /// back into global logical desktop coordinates.
    pub fn physical_to_logical(&self, px: i32, py: i32) -> (i32, i32) {
        let rel_lx = physical_to_logical_scalar(px, self.scale_q16);
        let rel_ly = physical_to_logical_scalar(py, self.scale_q16);
        (
            self.logical_x.saturating_add(rel_lx),
            self.logical_y.saturating_add(rel_ly),
        )
    }
}

/// Manages connected mixed-DPI monitors, saved per-EDID-pair profiles, and
/// deterministic window rescue on display unplug.
#[derive(Clone, Debug)]
pub struct MonitorLayoutManager {
    outputs: Vec<MonitorOutput>,
    mode: LayoutMode,
    profiles: BTreeMap<EdidPairKey, SavedLayoutProfile>,
}

impl Default for MonitorLayoutManager {
    fn default() -> Self {
        Self::new()
    }
}

impl MonitorLayoutManager {
    /// Creates an empty layout manager defaulting to [`LayoutMode::ExtendRight`].
    pub fn new() -> Self {
        Self {
            outputs: Vec::new(),
            mode: LayoutMode::ExtendRight,
            profiles: BTreeMap::new(),
        }
    }

    /// Returns the currently active layout mode.
    pub fn mode(&self) -> LayoutMode {
        self.mode
    }

    /// Returns all currently connected outputs.
    pub fn outputs(&self) -> &[MonitorOutput] {
        &self.outputs
    }

    /// Looks up a connected output by its [`OutputId`].
    pub fn output(&self, id: OutputId) -> Option<&MonitorOutput> {
        self.outputs.iter().find(|o| o.id == id)
    }

    /// Returns the current primary enabled output, if any display is connected.
    pub fn primary_output(&self) -> Option<&MonitorOutput> {
        self.outputs
            .iter()
            .find(|o| o.enabled && o.primary)
            .or_else(|| self.outputs.iter().find(|o| o.enabled))
    }

    /// Returns the active [`EdidPairKey`] when exactly two outputs are connected.
    pub fn active_edid_pair(&self) -> Option<EdidPairKey> {
        if self.outputs.len() == 2 {
            Some(EdidPairKey::new(
                self.outputs[0].edid_fingerprint,
                self.outputs[1].edid_fingerprint,
            ))
        } else {
            None
        }
    }

    /// Returns a saved profile for the given EDID pair, if one exists.
    pub fn saved_profile(&self, key: EdidPairKey) -> Option<&SavedLayoutProfile> {
        self.profiles.get(&key)
    }

    /// Connects a new physical display output. If the resulting pair of displays
    /// matches a saved EDID-pair profile, that profile's mode, primary display,
    /// and per-output Q16.16 scale factors are immediately restored.
    ///
    /// Returns `Ok(true)` if a saved profile was restored, or `Ok(false)` otherwise.
    pub fn hotplug_connect(&mut self, output: MonitorOutput) -> Result<bool, LayoutError> {
        if output.phys_width == 0 || output.phys_height == 0 {
            return Err(LayoutError::InvalidDimensions);
        }
        if output.scale_q16 < SCALE_MIN_Q16 || output.scale_q16 > SCALE_MAX_Q16 {
            return Err(LayoutError::InvalidScale(output.scale_q16));
        }
        if self.outputs.iter().any(|o| o.id == output.id) {
            return Err(LayoutError::DuplicateOutput(output.id));
        }

        self.outputs.push(output);

        let mut restored = false;
        if let Some(pair_key) = self.active_edid_pair() {
            if let Some(profile) = self.profiles.get(&pair_key).cloned() {
                self.apply_profile(&profile);
                restored = true;
            }
        }

        self.recompute_layout();
        Ok(restored)
    }

    /// Disconnects an output by [`OutputId`], promoting another output to
    /// primary if necessary and recomputing logical coordinates.
    pub fn hotplug_disconnect(&mut self, id: OutputId) -> Result<MonitorOutput, LayoutError> {
        let idx = self
            .outputs
            .iter()
            .position(|o| o.id == id)
            .ok_or(LayoutError::OutputNotFound(id))?;
        let removed = self.outputs.remove(idx);

        // If only one output remains, ensure it becomes enabled and primary.
        if self.outputs.len() == 1 {
            self.outputs[0].enabled = true;
            self.outputs[0].primary = true;
        }

        self.recompute_layout();
        Ok(removed)
    }

    /// Changes the active layout mode, recomputes logical coordinates, and
    /// persists the profile if an EDID pair is active.
    pub fn set_mode(&mut self, mode: LayoutMode) {
        self.mode = mode;
        self.recompute_layout();
        self.save_current_profile();
    }

    /// Updates a connected output's Q16.16 scale factor, recomputes logical
    /// coordinates, and persists the profile if an EDID pair is active.
    pub fn set_output_scale(
        &mut self,
        id: OutputId,
        scale_q16: u32,
    ) -> Result<(), LayoutError> {
        if scale_q16 < SCALE_MIN_Q16 || scale_q16 > SCALE_MAX_Q16 {
            return Err(LayoutError::InvalidScale(scale_q16));
        }
        let out = self
            .outputs
            .iter_mut()
            .find(|o| o.id == id)
            .ok_or(LayoutError::OutputNotFound(id))?;
        out.scale_q16 = scale_q16;
        self.recompute_layout();
        self.save_current_profile();
        Ok(())
    }

    /// Designates the specified connected output as primary, recomputes logical
    /// coordinates, and persists the profile if an EDID pair is active.
    pub fn set_primary(&mut self, id: OutputId) -> Result<(), LayoutError> {
        if !self.outputs.iter().any(|o| o.id == id) {
            return Err(LayoutError::OutputNotFound(id));
        }
        for out in &mut self.outputs {
            out.primary = out.id == id;
        }
        self.recompute_layout();
        self.save_current_profile();
        Ok(())
    }

    /// Saves the current 2-display configuration under its canonical EDID pair key.
    pub fn save_current_profile(&mut self) -> Option<EdidPairKey> {
        let pair_key = self.active_edid_pair()?;
        let primary_edid = self
            .primary_output()
            .map(|o| o.edid_fingerprint)
            .unwrap_or(self.outputs[0].edid_fingerprint);
        let output_scales = self
            .outputs
            .iter()
            .map(|o| (o.edid_fingerprint, o.scale_q16))
            .collect();
        self.profiles.insert(
            pair_key,
            SavedLayoutProfile {
                mode: self.mode,
                primary_edid,
                output_scales,
            },
        );
        Some(pair_key)
    }

    /// Returns the enabled output containing logical point `(lx, ly)`, if any.
    /// Prefers the primary output when outputs overlap (e.g. in [`LayoutMode::Mirror`]).
    pub fn output_at_logical_point(&self, lx: i32, ly: i32) -> Option<&MonitorOutput> {
        if let Some(primary) = self.primary_output() {
            if primary.logical_rect().contains_point(lx, ly) {
                return Some(primary);
            }
        }
        self.outputs
            .iter()
            .find(|o| o.enabled && o.logical_rect().contains_point(lx, ly))
    }

    /// Deterministically migrates and clamps every window belonging to a removed
    /// or disabled output (or stranded outside its output bounds) onto an active
    /// output (defaulting to the primary output) so zero windows are ever left
    /// off-screen.
    ///
    /// Returns the number of windows that were migrated or clamped.
    pub fn clamp_windows_on_unplug(&self, windows: &mut [WindowRect]) -> usize {
        let Some(primary) = self.primary_output() else {
            return 0;
        };
        let primary_id = primary.id;
        let primary_rect = primary.logical_rect();

        let mut modified_count = 0;

        for win in windows.iter_mut() {
            let active_target = self
                .outputs
                .iter()
                .find(|o| o.enabled && o.id == win.output_id)
                .map(|o| (o.id, o.logical_rect()));

            let (target_id, target_rect, migrated) = match active_target {
                Some((id, rect)) => (id, rect, false),
                None => (primary_id, primary_rect, true),
            };

            if !migrated && target_rect.contains_rect(win.as_logical_rect()) {
                continue;
            }

            let clamped_w = win.width.min(target_rect.width);
            let clamped_h = win.height.min(target_rect.height);

            let max_x = target_rect
                .x
                .saturating_add((target_rect.width - clamped_w) as i32);
            let max_y = target_rect
                .y
                .saturating_add((target_rect.height - clamped_h) as i32);

            let clamped_x = win.x.clamp(target_rect.x, max_x);
            let clamped_y = win.y.clamp(target_rect.y, max_y);

            if migrated
                || win.output_id != target_id
                || win.width != clamped_w
                || win.height != clamped_h
                || win.x != clamped_x
                || win.y != clamped_y
            {
                win.output_id = target_id;
                win.width = clamped_w;
                win.height = clamped_h;
                win.x = clamped_x;
                win.y = clamped_y;
                modified_count += 1;
            }
        }

        modified_count
    }

    fn apply_profile(&mut self, profile: &SavedLayoutProfile) {
        self.mode = profile.mode;
        for out in &mut self.outputs {
            if let Some(&(_, scale)) = profile
                .output_scales
                .iter()
                .find(|&&(edid, _)| edid == out.edid_fingerprint)
            {
                if (SCALE_MIN_Q16..=SCALE_MAX_Q16).contains(&scale) {
                    out.scale_q16 = scale;
                }
            }
            out.primary = out.edid_fingerprint == profile.primary_edid;
        }
    }

    fn recompute_layout(&mut self) {
        if self.outputs.is_empty() {
            return;
        }

        let has_internal = self.outputs.iter().any(|o| o.kind == OutputKind::Internal);
        let has_external = self.outputs.iter().any(|o| o.kind == OutputKind::External);

        // 1. Determine enabled state per output based on mode (with fail-safe
        //    so we never blank all connected displays).
        for out in &mut self.outputs {
            out.enabled = match self.mode {
                LayoutMode::InternalOnly if has_internal => out.kind == OutputKind::Internal,
                LayoutMode::ExternalOnly if has_external => out.kind == OutputKind::External,
                _ => true,
            };
        }

        // 2. Ensure exactly one enabled output is marked primary.
        let primary_idx = self
            .outputs
            .iter()
            .position(|o| o.enabled && o.primary)
            .or_else(|| {
                self.outputs
                    .iter()
                    .position(|o| o.enabled && o.kind == OutputKind::Internal)
            })
            .or_else(|| self.outputs.iter().position(|o| o.enabled))
            .unwrap_or(0);

        for (i, out) in self.outputs.iter_mut().enumerate() {
            out.primary = i == primary_idx;
            out.logical_x = 0;
            out.logical_y = 0;
        }

        let primary_w = self.outputs[primary_idx].logical_width() as i32;
        let mut cursor_right = primary_w;
        let mut cursor_left = 0i32;
        let mut cursor_top = 0i32;

        // 3. Place all other enabled outputs relative to the primary at (0, 0).
        for i in 0..self.outputs.len() {
            if i == primary_idx || !self.outputs[i].enabled {
                continue;
            }
            let w = self.outputs[i].logical_width() as i32;
            let h = self.outputs[i].logical_height() as i32;

            match self.mode {
                LayoutMode::ExtendRight | LayoutMode::ExternalOnly | LayoutMode::InternalOnly => {
                    self.outputs[i].logical_x = cursor_right;
                    self.outputs[i].logical_y = 0;
                    cursor_right = cursor_right.saturating_add(w);
                }
                LayoutMode::ExtendLeft => {
                    cursor_left = cursor_left.saturating_sub(w);
                    self.outputs[i].logical_x = cursor_left;
                    self.outputs[i].logical_y = 0;
                }
                LayoutMode::ExtendAbove => {
                    cursor_top = cursor_top.saturating_sub(h);
                    self.outputs[i].logical_x = 0;
                    self.outputs[i].logical_y = cursor_top;
                }
                LayoutMode::Mirror => {
                    self.outputs[i].logical_x = 0;
                    self.outputs[i].logical_y = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const X17_PANEL_ID: OutputId = OutputId(1);
    const X17_PANEL_EDID: u64 = 0xA11E_1700_0360_1080;

    const LG_TV_ID: OutputId = OutputId(2);
    const LG_TV_EDID: u64 = 0x1600_4C47_2160_0060;

    const DELL_MON_ID: OutputId = OutputId(3);
    const DELL_MON_EDID: u64 = 0xDE11_2720_1440_0144;

    fn x17_panel() -> MonitorOutput {
        MonitorOutput {
            id: X17_PANEL_ID,
            edid_fingerprint: X17_PANEL_EDID,
            kind: OutputKind::Internal,
            phys_width: 1920,
            phys_height: 1080,
            refresh_mhz: 360_000,
            scale_q16: SCALE_100_Q16,
            logical_x: 0,
            logical_y: 0,
            primary: true,
            enabled: true,
        }
    }

    fn lg_4k_tv(scale_q16: u32) -> MonitorOutput {
        MonitorOutput {
            id: LG_TV_ID,
            edid_fingerprint: LG_TV_EDID,
            kind: OutputKind::External,
            phys_width: 3840,
            phys_height: 2160,
            refresh_mhz: 60_000,
            scale_q16,
            logical_x: 0,
            logical_y: 0,
            primary: false,
            enabled: true,
        }
    }

    #[test]
    fn mixed_dpi_x17_1080p360_and_lg_tv_4k60_150_extend_right() {
        let mut mgr = MonitorLayoutManager::new();
        assert!(!mgr.hotplug_connect(x17_panel()).unwrap());
        assert!(!mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap());

        let panel = mgr.output(X17_PANEL_ID).unwrap();
        assert_eq!(panel.refresh_mhz, 360_000);
        assert_eq!(panel.logical_rect(), LogicalRect { x: 0, y: 0, width: 1920, height: 1080 });
        assert!(panel.primary);

        let tv = mgr.output(LG_TV_ID).unwrap();
        assert_eq!(tv.refresh_mhz, 60_000);
        // 3840 / 1.5 = 2560, 2160 / 1.5 = 1440
        assert_eq!(tv.logical_rect(), LogicalRect { x: 1920, y: 0, width: 2560, height: 1440 });
        assert!(!tv.primary);
    }

    #[test]
    fn edid_profile_persistence_restores_lg_tv_layout_on_replug() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        // Initially connect LG TV at default 100% scale, then configure 150% + ExtendRight.
        mgr.hotplug_connect(lg_4k_tv(SCALE_100_Q16)).unwrap();
        mgr.set_output_scale(LG_TV_ID, SCALE_150_Q16).unwrap();
        mgr.set_mode(LayoutMode::ExtendRight);

        // Unplug LG TV.
        mgr.hotplug_disconnect(LG_TV_ID).unwrap();
        assert_eq!(mgr.outputs().len(), 1);

        // Replug LG TV (driver reports default 100% scale); saved EDID profile must restore 150%!
        let restored = mgr.hotplug_connect(lg_4k_tv(SCALE_100_Q16)).unwrap();
        assert!(restored);

        let tv = mgr.output(LG_TV_ID).unwrap();
        assert_eq!(tv.scale_q16, SCALE_150_Q16);
        assert_eq!(tv.logical_rect(), LogicalRect { x: 1920, y: 0, width: 2560, height: 1440 });
        assert_eq!(mgr.mode(), LayoutMode::ExtendRight);
    }

    #[test]
    fn clamp_windows_on_unplug_rescues_and_clamps_all_windows() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();

        let mut windows = [
            // Window already nicely inside primary 1920x1080.
            WindowRect { id: 1, x: 100, y: 100, width: 800, height: 600, output_id: X17_PANEL_ID },
            // Normal window sitting on LG TV at (2200, 300).
            WindowRect { id: 2, x: 2200, y: 300, width: 900, height: 600, output_id: LG_TV_ID },
            // Maximized window on LG TV (2560x1440 — larger than 1080p primary!).
            WindowRect { id: 3, x: 1920, y: 0, width: 2560, height: 1440, output_id: LG_TV_ID },
            // Window partially off the bottom-right of LG TV.
            WindowRect { id: 4, x: 4300, y: 1200, width: 600, height: 500, output_id: LG_TV_ID },
        ];

        // Unplug LG TV and rescue windows.
        mgr.hotplug_disconnect(LG_TV_ID).unwrap();
        let rescued = mgr.clamp_windows_on_unplug(&mut windows);
        assert_eq!(rescued, 3);

        // Window 1 untouched.
        assert_eq!(windows[0], WindowRect { id: 1, x: 100, y: 100, width: 800, height: 600, output_id: X17_PANEL_ID });

        // All rescued windows must be assigned to primary and 100% contained in [0..1920, 0..1080].
        let primary_rect = mgr.primary_output().unwrap().logical_rect();
        for w in &windows {
            assert_eq!(w.output_id, X17_PANEL_ID);
            assert!(primary_rect.contains_rect(w.as_logical_rect()));
        }
        // Maximized 4K@150% window clamped to exact 1920x1080 at (0, 0).
        assert_eq!(windows[2], WindowRect { id: 3, x: 0, y: 0, width: 1920, height: 1080, output_id: X17_PANEL_ID });
        // Window 2 clamped to x = 1920 - 900 = 1020, y = 300.
        assert_eq!(windows[1], WindowRect { id: 2, x: 1020, y: 300, width: 900, height: 600, output_id: X17_PANEL_ID });
    }

    #[test]
    fn q16_coordinate_round_trip_across_scales() {
        let scales = [SCALE_100_Q16, SCALE_125_Q16, SCALE_150_Q16, SCALE_175_Q16, SCALE_200_Q16];
        let coords = [-1024, -400, -100, 0, 64, 400, 1280, 2560];

        for &scale in &scales {
            for &lx in &coords {
                let px = logical_to_physical_scalar(lx, scale);
                let round_tripped = physical_to_logical_scalar(px, scale);
                assert_eq!(round_tripped, lx, "round-trip mismatch for lx={lx}, scale={scale}");
            }
        }

        // Verify full output global logical <-> physical conversion on offset 4K@150% monitor.
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();
        let tv = mgr.output(LG_TV_ID).unwrap();

        // Global logical (1920, 0) is TV physical (0, 0).
        assert_eq!(tv.logical_to_physical(1920, 0), (0, 0));
        // Global logical (1920 + 2560, 1440) is TV physical (3840, 2160).
        assert_eq!(tv.logical_to_physical(4480, 1440), (3840, 2160));
        assert_eq!(tv.physical_to_logical(3840, 2160), (4480, 1440));
        assert_eq!(tv.physical_to_logical(1920, 1080), (3200, 720));
    }

    #[test]
    fn layout_modes_extend_left_and_extend_above() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();

        mgr.set_mode(LayoutMode::ExtendLeft);
        let tv_left = mgr.output(LG_TV_ID).unwrap();
        assert_eq!(tv_left.logical_rect(), LogicalRect { x: -2560, y: 0, width: 2560, height: 1440 });

        mgr.set_mode(LayoutMode::ExtendAbove);
        let tv_above = mgr.output(LG_TV_ID).unwrap();
        assert_eq!(tv_above.logical_rect(), LogicalRect { x: 0, y: -1440, width: 2560, height: 1440 });
    }

    #[test]
    fn layout_mode_mirror_overlaps_at_origin() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_200_Q16)).unwrap();

        mgr.set_mode(LayoutMode::Mirror);
        let panel = mgr.output(X17_PANEL_ID).unwrap();
        let tv = mgr.output(LG_TV_ID).unwrap();
        assert_eq!((panel.logical_x, panel.logical_y), (0, 0));
        assert_eq!((tv.logical_x, tv.logical_y), (0, 0));
        assert_eq!((tv.logical_width(), tv.logical_height()), (1920, 1080));
        assert!(panel.enabled && tv.enabled);
    }

    #[test]
    fn layout_modes_external_only_and_internal_only() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();

        mgr.set_mode(LayoutMode::ExternalOnly);
        assert!(!mgr.output(X17_PANEL_ID).unwrap().enabled);
        assert!(mgr.output(LG_TV_ID).unwrap().enabled);
        assert_eq!(mgr.primary_output().unwrap().id, LG_TV_ID);
        assert_eq!(mgr.output(LG_TV_ID).unwrap().logical_x, 0);

        mgr.set_mode(LayoutMode::InternalOnly);
        assert!(mgr.output(X17_PANEL_ID).unwrap().enabled);
        assert!(!mgr.output(LG_TV_ID).unwrap().enabled);
        assert_eq!(mgr.primary_output().unwrap().id, X17_PANEL_ID);
    }

    #[test]
    fn unplugging_primary_external_promotes_internal_and_rescues_windows() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();
        mgr.set_mode(LayoutMode::ExternalOnly);
        assert_eq!(mgr.primary_output().unwrap().id, LG_TV_ID);

        let mut windows = [WindowRect {
            id: 42,
            x: 2000,
            y: 1000,
            width: 800,
            height: 600,
            output_id: LG_TV_ID,
        }];

        // Unplugging the only enabled external monitor must fail-safe re-enable internal panel.
        mgr.hotplug_disconnect(LG_TV_ID).unwrap();
        let primary = mgr.primary_output().unwrap();
        assert_eq!(primary.id, X17_PANEL_ID);
        assert!(primary.enabled);

        assert_eq!(mgr.clamp_windows_on_unplug(&mut windows), 1);
        assert_eq!(windows[0].output_id, X17_PANEL_ID);
        assert!(primary.logical_rect().contains_rect(windows[0].as_logical_rect()));
    }

    #[test]
    fn multiple_edid_profiles_are_stored_independently() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();

        // Configure LG TV as 150% ExtendRight.
        mgr.hotplug_connect(lg_4k_tv(SCALE_100_Q16)).unwrap();
        mgr.set_output_scale(LG_TV_ID, SCALE_150_Q16).unwrap();
        mgr.set_mode(LayoutMode::ExtendRight);
        mgr.hotplug_disconnect(LG_TV_ID).unwrap();

        // Configure Dell QHD monitor as 125% ExtendAbove.
        let dell = MonitorOutput {
            id: DELL_MON_ID,
            edid_fingerprint: DELL_MON_EDID,
            kind: OutputKind::External,
            phys_width: 2560,
            phys_height: 1440,
            refresh_mhz: 144_000,
            scale_q16: SCALE_100_Q16,
            logical_x: 0,
            logical_y: 0,
            primary: false,
            enabled: true,
        };
        assert!(!mgr.hotplug_connect(dell).unwrap());
        mgr.set_output_scale(DELL_MON_ID, SCALE_125_Q16).unwrap();
        mgr.set_mode(LayoutMode::ExtendAbove);
        mgr.hotplug_disconnect(DELL_MON_ID).unwrap();

        // Replug LG TV -> restores 150% ExtendRight, not Dell's ExtendAbove.
        assert!(mgr.hotplug_connect(lg_4k_tv(SCALE_100_Q16)).unwrap());
        assert_eq!(mgr.mode(), LayoutMode::ExtendRight);
        assert_eq!(mgr.output(LG_TV_ID).unwrap().scale_q16, SCALE_150_Q16);
    }

    #[test]
    fn hit_testing_and_validation_errors() {
        let mut mgr = MonitorLayoutManager::new();
        mgr.hotplug_connect(x17_panel()).unwrap();
        mgr.hotplug_connect(lg_4k_tv(SCALE_150_Q16)).unwrap();

        assert_eq!(mgr.output_at_logical_point(100, 100).unwrap().id, X17_PANEL_ID);
        assert_eq!(mgr.output_at_logical_point(1920, 500).unwrap().id, LG_TV_ID);
        assert!(mgr.output_at_logical_point(5000, 500).is_none());

        assert_eq!(mgr.set_output_scale(LG_TV_ID, 0), Err(LayoutError::InvalidScale(0)));
        assert_eq!(
            mgr.set_output_scale(OutputId(99), SCALE_150_Q16),
            Err(LayoutError::OutputNotFound(OutputId(99)))
        );
        assert_eq!(
            mgr.hotplug_connect(x17_panel()),
            Err(LayoutError::DuplicateOutput(X17_PANEL_ID))
        );
    }
}
