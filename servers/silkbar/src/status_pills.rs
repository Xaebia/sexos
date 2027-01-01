// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]`, zero-heap, host-testable Live Telemetry Status Pills for SilkBar.
//!
//! Formats crisp, compact status pills with zero heap allocation:
//! - **Battery % + EWMA ETA + Power Profile badge (`P` / `B` / `Q`)**
//! - **Audio Route (`BT` / `USB` / `HP` / `HDMI` / `SPK`) + mute / 4-bar peak meter**
//! - **Network / Captive Portal state** (Offline, Ethernet, Wi-Fi %, VPN, Captive Portal alert)
//! - **Do-Not-Disturb indicator** (`DND` / `DND (N)`, hidden when inactive)
//! - **Active Space pill strip** (up to 16 Spaces with active brackets and urgency markers)
//!
//! Host-testable directly with:
//! `rustc --edition 2021 --test servers/silkbar/src/status_pills.rs -o /tmp/status_pills_test && /tmp/status_pills_test`

#![allow(dead_code)]

/// Maximum number of Spaces displayed in the SilkBar Space pill strip.
pub const MAX_SPACES: usize = 16;

/// Maximum UTF-8 byte length of a Space name stored in a Space pill.
pub const MAX_SPACE_LABEL_LEN: usize = 16;

/// Fixed byte capacity for an individual status pill string.
pub const PILL_TEXT_CAP: usize = 48;

/// Fixed byte capacity for the combined Space pill strip string.
pub const STRIP_TEXT_CAP: usize = 192;

/// Fixed byte capacity for the full formatted telemetry summary line.
pub const SUMMARY_TEXT_CAP: usize = 256;

/// Dirty-state bitmask flags for [`StatusPillBar`] change detection.
pub const DIRTY_BATTERY: u8 = 1 << 0;
pub const DIRTY_AUDIO: u8 = 1 << 1;
pub const DIRTY_NETWORK: u8 = 1 << 2;
pub const DIRTY_DND: u8 = 1 << 3;
pub const DIRTY_SPACES: u8 = 1 << 4;
pub const DIRTY_ALL: u8 = DIRTY_BATTERY | DIRTY_AUDIO | DIRTY_NETWORK | DIRTY_DND | DIRTY_SPACES;

const SLOT_NONE: u8 = 0xFE;
const SLOT_MULTI: u8 = 0xFF;

/// Two-digit ASCII decimal lookup table (`00`..=`99`) for branch-minimal stack formatting.
const DIGIT_PAIRS: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

/// Zero-heap fixed-capacity UTF-8 text buffer.
#[derive(Clone, Copy, Debug)]
pub struct FixedText<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> PartialEq for FixedText<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl<const N: usize> Eq for FixedText<N> {}

impl<const N: usize> FixedText<N> {
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push_byte(&mut self, b: u8) {
        if self.len < N {
            self.buf[self.len] = b;
            self.len += 1;
        }
    }

    /// Append a byte without exceeding `cap` (clamped to `N`).
    #[inline]
    fn push_byte_capped(&mut self, b: u8, cap: usize) {
        if self.len < cap {
            self.buf[self.len] = b;
            self.len += 1;
        }
    }

    /// Append known-ASCII bytes without UTF-8 boundary scanning, bounded by `cap`.
    #[inline]
    fn push_ascii_capped(&mut self, bytes: &[u8], cap: usize) {
        let avail = cap.saturating_sub(self.len);
        let take = bytes.len().min(avail);
        if take > 0 {
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
        }
    }

    /// Append known-ASCII bytes without UTF-8 boundary scanning.
    #[inline]
    fn push_ascii(&mut self, bytes: &[u8]) {
        self.push_ascii_capped(bytes, N);
    }

    /// Append valid-UTF-8 bytes, checking char boundaries only on actual truncation,
    /// bounded by `cap`.
    #[inline]
    fn push_utf8_bytes_capped(&mut self, bytes: &[u8], cap: usize) {
        let avail = cap.saturating_sub(self.len);
        if avail == 0 || bytes.is_empty() {
            return;
        }
        let take = if bytes.len() <= avail {
            bytes.len()
        } else {
            let mut cut = avail;
            while cut > 0 && (bytes[cut] & 0xC0) == 0x80 {
                cut -= 1;
            }
            cut
        };
        if take > 0 {
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
        }
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        self.push_utf8_bytes_capped(s.as_bytes(), N);
    }

    #[inline]
    fn push_u32_capped(&mut self, mut v: u32, cap: usize) {
        let avail = cap.saturating_sub(self.len);
        if avail == 0 {
            return;
        }
        if v < 10 {
            self.buf[self.len] = b'0' + v as u8;
            self.len += 1;
            return;
        }
        if v < 100 {
            let off = (v as usize) << 1;
            if avail >= 2 {
                self.buf[self.len] = DIGIT_PAIRS[off];
                self.buf[self.len + 1] = DIGIT_PAIRS[off + 1];
                self.len += 2;
            } else {
                self.buf[self.len] = DIGIT_PAIRS[off];
                self.len += 1;
            }
            return;
        }
        let mut tmp = [0u8; 10];
        let mut pos = 10usize;
        while v >= 100 {
            let rem = ((v % 100) as usize) << 1;
            v /= 100;
            pos -= 2;
            tmp[pos] = DIGIT_PAIRS[rem];
            tmp[pos + 1] = DIGIT_PAIRS[rem + 1];
        }
        if v >= 10 {
            let off = (v as usize) << 1;
            pos -= 2;
            tmp[pos] = DIGIT_PAIRS[off];
            tmp[pos + 1] = DIGIT_PAIRS[off + 1];
        } else {
            pos -= 1;
            tmp[pos] = b'0' + v as u8;
        }
        self.push_ascii_capped(&tmp[pos..], cap);
    }

    #[inline]
    pub fn push_u32(&mut self, v: u32) {
        self.push_u32_capped(v, N);
    }

    /// Format a duration in minutes as `"XhYm"` (or `"Ym"` if `< 60`).
    #[inline]
    pub fn push_eta_mins(&mut self, mins: u16) {
        if mins < 60 {
            self.push_u32(mins as u32);
            self.push_byte(b'm');
        } else {
            let h = mins / 60;
            let m = (mins % 60) as usize;
            let off = m << 1;
            self.push_u32(h as u32);
            self.push_ascii(&[b'h', DIGIT_PAIRS[off], DIGIT_PAIRS[off + 1], b'm']);
        }
    }
}

pub type PillText = FixedText<PILL_TEXT_CAP>;
pub type StripText = FixedText<STRIP_TEXT_CAP>;
pub type SummaryText = FixedText<SUMMARY_TEXT_CAP>;

/// Visual emphasis level for a status pill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PillTone {
    Normal,
    Muted,
    Accent,
    Warning,
    Critical,
}

/// Semantic category of a status pill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PillKind {
    Battery,
    Audio,
    Network,
    DoNotDisturb,
    SpaceStrip,
}

/// Formatted single status pill ready for SilkBar rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusPill {
    pub kind: PillKind,
    pub tone: PillTone,
    pub visible: bool,
    pub text: PillText,
}

impl StatusPill {
    #[inline]
    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }
}

/// System power profile badge (`P` / `B` / `Q`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerProfile {
    Performance,
    Balanced,
    Quiet,
}

impl PowerProfile {
    #[inline]
    pub const fn badge(self) -> &'static str {
        match self {
            PowerProfile::Performance => "P",
            PowerProfile::Balanced => "B",
            PowerProfile::Quiet => "Q",
        }
    }
}

/// Battery charge state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatteryChargeState {
    Discharging,
    Charging,
    Full,
    AcOnly,
}

/// Pure integer EWMA smoother for battery ETA minutes (`alpha = 1/4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryEwma {
    /// Smoothed ETA in quarter-minutes (fixed-point x4) for rounding accuracy.
    scaled_mins: Option<u32>,
    last_state: BatteryChargeState,
}

impl BatteryEwma {
    pub const fn new() -> Self {
        Self {
            scaled_mins: None,
            last_state: BatteryChargeState::AcOnly,
        }
    }

    /// Push a new raw ETA sample (in minutes). Resets automatically if charge
    /// state transitions (e.g. Discharging <-> Charging).
    pub fn push(&mut self, state: BatteryChargeState, raw_eta_mins: Option<u16>) {
        if state != self.last_state {
            self.scaled_mins = None;
            self.last_state = state;
        }
        match raw_eta_mins {
            None => {
                if matches!(state, BatteryChargeState::Full | BatteryChargeState::AcOnly) {
                    self.scaled_mins = None;
                }
            }
            Some(sample) => {
                // `sample` is `u16`, so `sample_x4 <= 262_140` and `3*prev + sample_x4 + 2 <= 1_048_562`
                // — strictly overflow-free in `u32`.
                let sample_x4 = (sample as u32) << 2;
                self.scaled_mins = Some(match self.scaled_mins {
                    None => sample_x4,
                    Some(prev) => (prev * 3 + sample_x4 + 2) >> 2,
                });
            }
        }
    }

    /// Current smoothed ETA rounded to the nearest whole minute.
    #[inline]
    pub const fn smoothed_mins(&self) -> Option<u16> {
        match self.scaled_mins {
            Some(s) => {
                let rounded = (s + 2) >> 2;
                if rounded > u16::MAX as u32 {
                    Some(u16::MAX)
                } else {
                    Some(rounded as u16)
                }
            }
            None => None,
        }
    }

    pub fn reset(&mut self) {
        self.scaled_mins = None;
    }
}

/// Live battery telemetry snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryTelemetry {
    pub percent: u8,
    pub charge_state: BatteryChargeState,
    pub raw_eta_mins: Option<u16>,
    pub profile: PowerProfile,
}

impl BatteryTelemetry {
    pub const fn ac_balanced() -> Self {
        Self {
            percent: 100,
            charge_state: BatteryChargeState::AcOnly,
            raw_eta_mins: None,
            profile: PowerProfile::Balanced,
        }
    }
}

/// Active audio output route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioRoute {
    Bluetooth,
    Usb,
    Headphones,
    Hdmi,
    Speaker,
}

impl AudioRoute {
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            AudioRoute::Bluetooth => "BT",
            AudioRoute::Usb => "USB",
            AudioRoute::Headphones => "HP",
            AudioRoute::Hdmi => "HDMI",
            AudioRoute::Speaker => "SPK",
        }
    }
}

/// Live audio telemetry snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioTelemetry {
    pub route: AudioRoute,
    pub volume_pct: u8,
    pub muted: bool,
    /// Instantaneous output peak level (`0..=100`), rendered as a 4-bar meter.
    pub peak_level: u8,
}

impl AudioTelemetry {
    pub const fn default_speaker() -> Self {
        Self {
            route: AudioRoute::Speaker,
            volume_pct: 70,
            muted: false,
            peak_level: 0,
        }
    }
}

/// Map a `0..=100` peak level to its 5-bucket meter index (`0..=4`).
#[inline(always)]
const fn peak_bar_bucket(peak_level: u8) -> u8 {
    match peak_level {
        0 => 0,
        1..=25 => 1,
        26..=50 => 2,
        51..=75 => 3,
        _ => 4,
    }
}

/// Format a `0..=100` peak level into a crisp 4-segment bar meter (`....` .. `||||`).
#[inline]
pub const fn peak_bar_4(peak_level: u8) -> &'static str {
    match peak_bar_bucket(peak_level) {
        0 => "....",
        1 => "|...",
        2 => "||..",
        3 => "|||.",
        _ => "||||",
    }
}

/// Underlying network link kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkKind {
    Offline,
    Ethernet { link_mbps: u16 },
    Wifi { signal_pct: u8 },
    Vpn,
}

/// Live network & captive portal telemetry snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkTelemetry {
    pub kind: NetworkKind,
    /// True when SexNet detected a captive portal redirect on the active link.
    pub captive_portal: bool,
}

impl NetworkTelemetry {
    pub const fn offline() -> Self {
        Self {
            kind: NetworkKind::Offline,
            captive_portal: false,
        }
    }
}

/// Live Do-Not-Disturb telemetry snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DndTelemetry {
    pub enabled: bool,
    pub suppressed_count: u16,
}

impl DndTelemetry {
    pub const fn off() -> Self {
        Self {
            enabled: false,
            suppressed_count: 0,
        }
    }
}

/// Metadata for one Space in SilkBar's Space pill strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpacePillEntry {
    pub index: u8,
    label_buf: [u8; MAX_SPACE_LABEL_LEN],
    label_len: u8,
    pub active: bool,
    pub urgent: bool,
    pub window_count: u16,
}

impl SpacePillEntry {
    pub const fn empty() -> Self {
        Self {
            index: 0,
            label_buf: [0u8; MAX_SPACE_LABEL_LEN],
            label_len: 0,
            active: false,
            urgent: false,
            window_count: 0,
        }
    }

    pub fn new(index: u8, label: &str, active: bool, urgent: bool, window_count: u16) -> Self {
        let mut entry = Self::empty();
        entry.index = index;
        entry.active = active;
        entry.urgent = urgent;
        entry.window_count = window_count;
        let bytes = label.as_bytes();
        let cut = if bytes.len() <= MAX_SPACE_LABEL_LEN {
            bytes.len()
        } else {
            let mut c = MAX_SPACE_LABEL_LEN;
            while c > 0 && (bytes[c] & 0xC0) == 0x80 {
                c -= 1;
            }
            c
        };
        entry.label_buf[..cut].copy_from_slice(&bytes[..cut]);
        entry.label_len = cut as u8;
        entry
    }

    #[inline]
    pub fn label_bytes(&self) -> &[u8] {
        &self.label_buf[..self.label_len as usize]
    }

    #[inline]
    pub fn label(&self) -> &str {
        core::str::from_utf8(self.label_bytes()).unwrap_or("")
    }
}

/// Pure `#![no_std]` zero-heap live telemetry status pill bar for SilkBar.
pub struct StatusPillBar {
    battery: BatteryTelemetry,
    battery_ewma: BatteryEwma,
    audio: AudioTelemetry,
    network: NetworkTelemetry,
    dnd: DndTelemetry,
    spaces: [SpacePillEntry; MAX_SPACES],
    space_count: usize,
    /// Bitmask of sections whose visible representation changed since last clear/read.
    dirty_mask: u8,
    /// Cached active Space slot (`0..space_count`, `SLOT_NONE`, or `SLOT_MULTI`).
    active_space_slot: u8,
    /// True when `spaces[i].index == i as u8` for all `i in 0..space_count`,
    /// enabling guaranteed O(1) active-space switching without scanning.
    spaces_sequential: bool,
}

impl StatusPillBar {
    /// Construct a default `StatusPillBar` (`const fn` for static placement in SilkBar).
    pub const fn new() -> Self {
        Self {
            battery: BatteryTelemetry::ac_balanced(),
            battery_ewma: BatteryEwma::new(),
            audio: AudioTelemetry::default_speaker(),
            network: NetworkTelemetry::offline(),
            dnd: DndTelemetry::off(),
            spaces: [SpacePillEntry::empty(); MAX_SPACES],
            space_count: 0,
            dirty_mask: DIRTY_ALL,
            active_space_slot: SLOT_NONE,
            spaces_sequential: true,
        }
    }

    /// Return the current dirty section bitmask (`DIRTY_*`).
    #[inline]
    pub const fn dirty_mask(&self) -> u8 {
        self.dirty_mask
    }

    /// True if any telemetry pill or Space strip changed since the last [`Self::clear_dirty`]
    /// or [`Self::take_dirty`] call.
    #[inline]
    pub const fn has_dirty(&self) -> bool {
        self.dirty_mask != 0
    }

    /// Clear all dirty bits.
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty_mask = 0;
    }

    /// Return and clear all dirty bits.
    #[inline]
    pub fn take_dirty(&mut self) -> u8 {
        let m = self.dirty_mask;
        self.dirty_mask = 0;
        m
    }

    /// Update battery telemetry and feed `raw_eta_mins` into the EWMA smoother.
    pub fn update_battery(&mut self, mut telemetry: BatteryTelemetry) {
        telemetry.percent = telemetry.percent.min(100);
        let old = self.battery;
        let old_eta = self.battery_ewma.smoothed_mins();
        self.battery_ewma
            .push(telemetry.charge_state, telemetry.raw_eta_mins);
        let new_eta = self.battery_ewma.smoothed_mins();
        self.battery = telemetry;
        let changed = match (old.charge_state, telemetry.charge_state) {
            (BatteryChargeState::AcOnly, BatteryChargeState::AcOnly) => {
                old.profile != telemetry.profile
            }
            (BatteryChargeState::Full, BatteryChargeState::Full) => {
                old.percent != telemetry.percent || old.profile != telemetry.profile
            }
            (a, b) if a == b => {
                old.percent != telemetry.percent
                    || old.profile != telemetry.profile
                    || old_eta != new_eta
            }
            _ => true,
        };
        if changed {
            self.dirty_mask |= DIRTY_BATTERY;
        }
    }

    /// Current EWMA-smoothed battery ETA in minutes.
    #[inline]
    pub const fn battery_ewma_mins(&self) -> Option<u16> {
        self.battery_ewma.smoothed_mins()
    }

    /// Update audio route, volume, mute state, and peak level.
    /// Micro-jitter within the same 4-bar peak bucket and below clip threshold
    /// does not mark the audio pill dirty.
    pub fn update_audio(&mut self, mut telemetry: AudioTelemetry) {
        telemetry.volume_pct = telemetry.volume_pct.min(100);
        telemetry.peak_level = telemetry.peak_level.min(100);
        let old = self.audio;
        self.audio = telemetry;
        let changed = old.route != telemetry.route
            || old.muted != telemetry.muted
            || (!telemetry.muted
                && (old.volume_pct != telemetry.volume_pct
                    || peak_bar_bucket(old.peak_level) != peak_bar_bucket(telemetry.peak_level)
                    || (old.peak_level >= 95) != (telemetry.peak_level >= 95)));
        if changed {
            self.dirty_mask |= DIRTY_AUDIO;
        }
    }

    /// Update network link and captive portal state.
    pub fn update_network(&mut self, telemetry: NetworkTelemetry) {
        let normalized = match telemetry.kind {
            NetworkKind::Wifi { signal_pct } => NetworkTelemetry {
                kind: NetworkKind::Wifi {
                    signal_pct: signal_pct.min(100),
                },
                captive_portal: telemetry.captive_portal,
            },
            _ => telemetry,
        };
        if self.network != normalized {
            self.network = normalized;
            self.dirty_mask |= DIRTY_NETWORK;
        }
    }

    /// Update Do-Not-Disturb state.
    pub fn update_dnd(&mut self, telemetry: DndTelemetry) {
        let old = self.dnd;
        self.dnd = telemetry;
        let old_vis = (
            old.enabled,
            if old.enabled { old.suppressed_count.min(100) } else { 0 },
        );
        let new_vis = (
            telemetry.enabled,
            if telemetry.enabled { telemetry.suppressed_count.min(100) } else { 0 },
        );
        if old_vis != new_vis {
            self.dirty_mask |= DIRTY_DND;
        }
    }

    /// Replace the Space pill strip entries (clamped to `MAX_SPACES`).
    pub fn set_spaces(&mut self, entries: &[SpacePillEntry]) {
        let count = entries.len().min(MAX_SPACES);
        if count == self.space_count && self.spaces[..count] == entries[..count] {
            return;
        }
        self.space_count = count;
        self.spaces[..count].copy_from_slice(&entries[..count]);
        let mut active_slot = SLOT_NONE;
        let mut sequential = true;
        let mut i = 0;
        while i < count {
            if self.spaces[i].index as usize != i {
                sequential = false;
            }
            if self.spaces[i].active {
                active_slot = if active_slot == SLOT_NONE {
                    i as u8
                } else {
                    SLOT_MULTI
                };
            }
            i += 1;
        }
        self.active_space_slot = active_slot;
        self.spaces_sequential = sequential;
        self.dirty_mask |= DIRTY_SPACES;
    }

    /// Mark `active_index` as the active Space in the strip.
    /// Runs in O(1) when spaces are sequential (`index == slot`) with zero writes
    /// when `active_index` is already active.
    #[inline]
    pub fn set_active_space(&mut self, active_index: u8) {
        if self.spaces_sequential && self.active_space_slot != SLOT_MULTI {
            let target = if (active_index as usize) < self.space_count {
                active_index
            } else {
                SLOT_NONE
            };
            if target == self.active_space_slot {
                return;
            }
            if (self.active_space_slot as usize) < self.space_count {
                self.spaces[self.active_space_slot as usize].active = false;
            }
            if (target as usize) < self.space_count {
                self.spaces[target as usize].active = true;
            }
            self.active_space_slot = target;
            self.dirty_mask |= DIRTY_SPACES;
            return;
        }

        let mut changed = false;
        let mut active_slot = SLOT_NONE;
        let mut i = 0;
        while i < self.space_count {
            let want = self.spaces[i].index == active_index;
            if self.spaces[i].active != want {
                self.spaces[i].active = want;
                changed = true;
            }
            if want {
                active_slot = if active_slot == SLOT_NONE {
                    i as u8
                } else {
                    SLOT_MULTI
                };
            }
            i += 1;
        }
        self.active_space_slot = active_slot;
        if changed {
            self.dirty_mask |= DIRTY_SPACES;
        }
    }

    /// Return the live Space pill slice.
    #[inline]
    pub fn spaces(&self) -> &[SpacePillEntry] {
        &self.spaces[..self.space_count]
    }

    #[inline]
    fn write_battery_into<const N: usize>(&self, text: &mut FixedText<N>) -> PillTone {
        match self.battery.charge_state {
            BatteryChargeState::AcOnly => {
                text.push_ascii(b"AC [");
                text.push_ascii(self.battery.profile.badge().as_bytes());
                text.push_byte(b']');
                PillTone::Normal
            }
            BatteryChargeState::Full => {
                text.push_u32(self.battery.percent as u32);
                text.push_ascii(b"% FULL [");
                text.push_ascii(self.battery.profile.badge().as_bytes());
                text.push_byte(b']');
                PillTone::Accent
            }
            BatteryChargeState::Charging => {
                text.push_byte(b'+');
                text.push_u32(self.battery.percent as u32);
                text.push_ascii(b"% ");
                if let Some(eta) = self.battery_ewma.smoothed_mins() {
                    text.push_eta_mins(eta);
                } else {
                    text.push_ascii(b"--");
                }
                text.push_ascii(b" [");
                text.push_ascii(self.battery.profile.badge().as_bytes());
                text.push_byte(b']');
                PillTone::Accent
            }
            BatteryChargeState::Discharging => {
                text.push_u32(self.battery.percent as u32);
                text.push_ascii(b"% ");
                if let Some(eta) = self.battery_ewma.smoothed_mins() {
                    text.push_eta_mins(eta);
                } else {
                    text.push_ascii(b"--");
                }
                text.push_ascii(b" [");
                text.push_ascii(self.battery.profile.badge().as_bytes());
                text.push_byte(b']');
                if self.battery.percent <= 10 {
                    PillTone::Critical
                } else if self.battery.percent <= 20 {
                    PillTone::Warning
                } else {
                    PillTone::Normal
                }
            }
        }
    }

    #[inline]
    fn write_audio_into<const N: usize>(&self, text: &mut FixedText<N>) -> PillTone {
        text.push_ascii(self.audio.route.tag().as_bytes());
        if self.audio.muted {
            text.push_ascii(b" MUTE");
            PillTone::Muted
        } else {
            text.push_byte(b' ');
            text.push_u32(self.audio.volume_pct as u32);
            text.push_ascii(b"% [");
            text.push_ascii(peak_bar_4(self.audio.peak_level).as_bytes());
            text.push_byte(b']');
            if self.audio.peak_level >= 95 {
                PillTone::Warning
            } else {
                PillTone::Normal
            }
        }
    }

    #[inline]
    fn write_network_into<const N: usize>(&self, text: &mut FixedText<N>) -> PillTone {
        match self.network.kind {
            NetworkKind::Offline => {
                text.push_ascii(b"NET OFF");
                PillTone::Muted
            }
            NetworkKind::Ethernet { link_mbps } => {
                if self.network.captive_portal {
                    text.push_ascii(b"ETH PORTAL!");
                    PillTone::Warning
                } else {
                    text.push_ascii(b"ETH ");
                    if link_mbps >= 1000 && link_mbps % 1000 == 0 {
                        text.push_u32((link_mbps / 1000) as u32);
                        text.push_byte(b'G');
                    } else if link_mbps > 0 {
                        text.push_u32(link_mbps as u32);
                        text.push_byte(b'M');
                    } else {
                        text.push_ascii(b"UP");
                    }
                    PillTone::Normal
                }
            }
            NetworkKind::Wifi { signal_pct } => {
                if self.network.captive_portal {
                    text.push_ascii(b"WIFI PORTAL!");
                    PillTone::Warning
                } else {
                    text.push_ascii(b"WIFI ");
                    text.push_u32(signal_pct.min(100) as u32);
                    text.push_byte(b'%');
                    if signal_pct <= 25 {
                        PillTone::Warning
                    } else {
                        PillTone::Normal
                    }
                }
            }
            NetworkKind::Vpn => {
                if self.network.captive_portal {
                    text.push_ascii(b"VPN PORTAL!");
                    PillTone::Warning
                } else {
                    text.push_ascii(b"VPN");
                    PillTone::Accent
                }
            }
        }
    }

    #[inline]
    fn write_dnd_into<const N: usize>(&self, text: &mut FixedText<N>) {
        if self.dnd.enabled {
            text.push_ascii(b"DND");
            if self.dnd.suppressed_count > 99 {
                text.push_ascii(b" (99+)");
            } else if self.dnd.suppressed_count > 0 {
                text.push_ascii(b" (");
                text.push_u32(self.dnd.suppressed_count as u32);
                text.push_byte(b')');
            }
        }
    }

    #[inline]
    fn write_space_strip_into<const N: usize>(&self, strip: &mut FixedText<N>, max_len: usize) {
        let cap = max_len.min(N);
        let mut i = 0;
        while i < self.space_count && strip.len < cap {
            if i > 0 {
                strip.push_byte_capped(b' ', cap);
            }
            let sp = &self.spaces[i];
            if sp.active {
                strip.push_byte_capped(b'[', cap);
            }
            strip.push_u32_capped((sp.index as u32).saturating_add(1), cap);
            let label = sp.label_bytes();
            if !label.is_empty() {
                strip.push_byte_capped(b':', cap);
                strip.push_utf8_bytes_capped(label, cap);
            }
            if sp.urgent {
                strip.push_byte_capped(b'!', cap);
            }
            if sp.active {
                strip.push_byte_capped(b']', cap);
            }
            i += 1;
        }
    }

    /// Format the Battery % + EWMA ETA + Power Profile (`P`/`B`/`Q`) pill.
    pub fn battery_pill(&self) -> StatusPill {
        let mut text = PillText::new();
        let tone = self.write_battery_into(&mut text);
        StatusPill {
            kind: PillKind::Battery,
            tone,
            visible: true,
            text,
        }
    }

    /// Format the Audio Route (`BT`/`USB`/`HP`/`HDMI`/`SPK`) + mute / peak bar pill.
    pub fn audio_pill(&self) -> StatusPill {
        let mut text = PillText::new();
        let tone = self.write_audio_into(&mut text);
        StatusPill {
            kind: PillKind::Audio,
            tone,
            visible: true,
            text,
        }
    }

    /// Format the Network / Captive Portal status pill.
    pub fn network_pill(&self) -> StatusPill {
        let mut text = PillText::new();
        let tone = self.write_network_into(&mut text);
        StatusPill {
            kind: PillKind::Network,
            tone,
            visible: true,
            text,
        }
    }

    /// Format the Do-Not-Disturb indicator pill (hidden when DND is off).
    pub fn dnd_pill(&self) -> StatusPill {
        let mut text = PillText::new();
        self.write_dnd_into(&mut text);
        StatusPill {
            kind: PillKind::DoNotDisturb,
            tone: PillTone::Accent,
            visible: self.dnd.enabled,
            text,
        }
    }

    /// Format the compact Active Space pill strip (e.g. `"[1:Main] 2:Code 3:Web!"`).
    pub fn format_space_strip(&self) -> StripText {
        let mut strip = StripText::new();
        self.write_space_strip_into(&mut strip, STRIP_TEXT_CAP);
        strip
    }

    /// Count how many right-side telemetry pills are currently visible.
    pub fn visible_telemetry_count(&self) -> usize {
        let mut count = 3; // battery, audio, network are always visible
        if self.dnd.enabled {
            count += 1;
        }
        if self.space_count > 0 {
            count += 1;
        }
        count
    }

    /// Write the full single-line SilkBar status summary directly into `out`,
    /// capping the Space strip at [`STRIP_TEXT_CAP`] (matching [`Self::format_space_strip`])
    /// so telemetry pills are never crowded out, with zero intermediate stack buffers.
    pub fn write_summary_into(&self, out: &mut SummaryText) {
        out.clear();
        if self.space_count > 0 {
            self.write_space_strip_into(out, STRIP_TEXT_CAP);
            if !out.is_empty() {
                out.push_ascii(b" | ");
            }
        }
        let _ = self.write_network_into(out);
        out.push_ascii(b" | ");
        let _ = self.write_audio_into(out);
        out.push_ascii(b" | ");
        let _ = self.write_battery_into(out);
        if self.dnd.enabled {
            out.push_ascii(b" | ");
            self.write_dnd_into(out);
        }
    }

    /// Format the full single-line SilkBar status summary (Space strip + telemetry pills).
    pub fn format_summary(&self) -> SummaryText {
        let mut out = SummaryText::new();
        self.write_summary_into(&mut out);
        out
    }

    /// Format the summary only when at least one section is dirty, clearing dirty bits.
    /// Returns `None` on steady-state unchanged ticks.
    #[inline]
    pub fn format_summary_if_dirty(&mut self) -> Option<SummaryText> {
        if self.dirty_mask == 0 {
            return None;
        }
        self.dirty_mask = 0;
        Some(self.format_summary())
    }

    /// Rewrite `out` in place only when at least one section is dirty, clearing dirty bits.
    /// Returns `true` when `out` was updated, `false` on unchanged ticks (zero work).
    #[inline]
    pub fn update_summary_if_dirty(&mut self, out: &mut SummaryText) -> bool {
        if self.dirty_mask == 0 {
            return false;
        }
        self.dirty_mask = 0;
        self.write_summary_into(out);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn battery_ewma_eta_and_power_profile_badges() {
        let mut bar = StatusPillBar::new();

        // AC-only default.
        let ac = bar.battery_pill();
        assert_eq!(ac.as_str(), "AC [B]");
        assert_eq!(ac.tone, PillTone::Normal);

        // Discharging with EWMA smoothing across multiple samples.
        bar.update_battery(BatteryTelemetry {
            percent: 82,
            charge_state: BatteryChargeState::Discharging,
            raw_eta_mins: Some(120),
            profile: PowerProfile::Balanced,
        });
        assert_eq!(bar.battery_ewma_mins(), Some(120));
        assert_eq!(bar.battery_pill().as_str(), "82% 2h00m [B]");

        // Sudden spike to 200m is smoothed: (3*120 + 200)/4 = 140m = 2h20m.
        bar.update_battery(BatteryTelemetry {
            percent: 81,
            charge_state: BatteryChargeState::Discharging,
            raw_eta_mins: Some(200),
            profile: PowerProfile::Quiet,
        });
        assert_eq!(bar.battery_ewma_mins(), Some(140));
        assert_eq!(bar.battery_pill().as_str(), "81% 2h20m [Q]");

        // Transition to Charging resets EWMA immediately.
        bar.update_battery(BatteryTelemetry {
            percent: 64,
            charge_state: BatteryChargeState::Charging,
            raw_eta_mins: Some(45),
            profile: PowerProfile::Performance,
        });
        assert_eq!(bar.battery_ewma_mins(), Some(45));
        let chg = bar.battery_pill();
        assert_eq!(chg.as_str(), "+64% 45m [P]");
        assert_eq!(chg.tone, PillTone::Accent);

        // Low and critical battery tones.
        bar.update_battery(BatteryTelemetry {
            percent: 18,
            charge_state: BatteryChargeState::Discharging,
            raw_eta_mins: Some(25),
            profile: PowerProfile::Quiet,
        });
        assert_eq!(bar.battery_pill().tone, PillTone::Warning);

        bar.update_battery(BatteryTelemetry {
            percent: 8,
            charge_state: BatteryChargeState::Discharging,
            raw_eta_mins: None,
            profile: PowerProfile::Quiet,
        });
        let crit = bar.battery_pill();
        assert_eq!(crit.tone, PillTone::Critical);
        assert_eq!(crit.as_str(), "8% 25m [Q]");

        // Full battery.
        bar.update_battery(BatteryTelemetry {
            percent: 100,
            charge_state: BatteryChargeState::Full,
            raw_eta_mins: None,
            profile: PowerProfile::Performance,
        });
        assert_eq!(bar.battery_pill().as_str(), "100% FULL [P]");
    }

    #[test]
    fn audio_routes_mute_and_peak_bar() {
        let mut bar = StatusPillBar::new();

        let routes = [
            (AudioRoute::Bluetooth, "BT"),
            (AudioRoute::Usb, "USB"),
            (AudioRoute::Headphones, "HP"),
            (AudioRoute::Hdmi, "HDMI"),
            (AudioRoute::Speaker, "SPK"),
        ];
        for (route, tag) in routes {
            bar.update_audio(AudioTelemetry {
                route,
                volume_pct: 75,
                muted: false,
                peak_level: 50,
            });
            let pill = bar.audio_pill();
            assert!(pill.as_str().starts_with(tag));
            assert!(pill.as_str().ends_with(" 75% [||..]"));
            assert_eq!(pill.tone, PillTone::Normal);
        }

        // Peak bar levels and clipping warning.
        assert_eq!(peak_bar_4(0), "....");
        assert_eq!(peak_bar_4(12), "|...");
        assert_eq!(peak_bar_4(40), "||..");
        assert_eq!(peak_bar_4(70), "|||.");
        assert_eq!(peak_bar_4(98), "||||");

        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Headphones,
            volume_pct: 90,
            muted: false,
            peak_level: 98,
        });
        assert_eq!(bar.audio_pill().as_str(), "HP 90% [||||]");
        assert_eq!(bar.audio_pill().tone, PillTone::Warning);

        // Muted state suppresses peak meter and uses Muted tone.
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Bluetooth,
            volume_pct: 75,
            muted: true,
            peak_level: 80,
        });
        let muted = bar.audio_pill();
        assert_eq!(muted.as_str(), "BT MUTE");
        assert_eq!(muted.tone, PillTone::Muted);
    }

    #[test]
    fn network_and_captive_portal_states() {
        let mut bar = StatusPillBar::new();

        assert_eq!(bar.network_pill().as_str(), "NET OFF");
        assert_eq!(bar.network_pill().tone, PillTone::Muted);

        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Ethernet { link_mbps: 1000 },
            captive_portal: false,
        });
        assert_eq!(bar.network_pill().as_str(), "ETH 1G");

        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Wifi { signal_pct: 84 },
            captive_portal: false,
        });
        assert_eq!(bar.network_pill().as_str(), "WIFI 84%");
        assert_eq!(bar.network_pill().tone, PillTone::Normal);

        // Captive portal overrides normal link with Warning tone.
        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Wifi { signal_pct: 84 },
            captive_portal: true,
        });
        let portal = bar.network_pill();
        assert_eq!(portal.as_str(), "WIFI PORTAL!");
        assert_eq!(portal.tone, PillTone::Warning);

        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Vpn,
            captive_portal: false,
        });
        assert_eq!(bar.network_pill().as_str(), "VPN");
        assert_eq!(bar.network_pill().tone, PillTone::Accent);
    }

    #[test]
    fn dnd_indicator_and_space_pill_strip_and_summary() {
        let mut bar = StatusPillBar::new();

        // DND off -> hidden.
        assert!(!bar.dnd_pill().visible);
        assert!(bar.dnd_pill().as_str().is_empty());
        assert_eq!(bar.visible_telemetry_count(), 3);

        // DND on with suppressed notifications.
        bar.update_dnd(DndTelemetry {
            enabled: true,
            suppressed_count: 3,
        });
        let dnd = bar.dnd_pill();
        assert!(dnd.visible);
        assert_eq!(dnd.as_str(), "DND (3)");

        bar.update_dnd(DndTelemetry {
            enabled: true,
            suppressed_count: 150,
        });
        assert_eq!(bar.dnd_pill().as_str(), "DND (99+)");

        // Space strip formatting + active switching.
        let spaces = [
            SpacePillEntry::new(0, "Main", true, false, 3),
            SpacePillEntry::new(1, "Code", false, false, 2),
            SpacePillEntry::new(2, "Web", false, true, 1),
            SpacePillEntry::new(3, "Media", false, false, 0),
        ];
        bar.set_spaces(&spaces);
        assert_eq!(
            bar.format_space_strip().as_str(),
            "[1:Main] 2:Code 3:Web! 4:Media"
        );
        assert_eq!(bar.visible_telemetry_count(), 5);

        bar.set_active_space(1);
        assert_eq!(
            bar.format_space_strip().as_str(),
            "1:Main [2:Code] 3:Web! 4:Media"
        );

        // Full summary combines Space strip + Network + Audio + Battery + DND.
        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Wifi { signal_pct: 92 },
            captive_portal: false,
        });
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 60,
            muted: false,
            peak_level: 30,
        });
        bar.update_battery(BatteryTelemetry {
            percent: 77,
            charge_state: BatteryChargeState::Discharging,
            raw_eta_mins: Some(185),
            profile: PowerProfile::Balanced,
        });
        bar.update_dnd(DndTelemetry {
            enabled: true,
            suppressed_count: 0,
        });
        assert_eq!(
            bar.format_summary().as_str(),
            "1:Main [2:Code] 3:Web! 4:Media | WIFI 92% | USB 60% [||..] | 77% 3h05m [B] | DND"
        );
    }

    #[test]
    fn fixed_text_u32_eta_utf8_and_clear_equality_parity() {
        let samples: &[u32] = &[
            0, 1, 9, 10, 11, 42, 99, 100, 101, 255, 999, 1000, 9999, 10000, 65535, 123_456,
            999_999, 1_000_000, 2_147_483_647, u32::MAX,
        ];
        for &n in samples {
            let mut t = PillText::new();
            t.push_u32(n);
            assert_eq!(t.as_str(), n.to_string());
        }

        // Tight-capacity truncation matches prefix of full decimal string.
        let mut tiny1 = FixedText::<1>::new();
        tiny1.push_u32(42);
        assert_eq!(tiny1.as_str(), "4");
        let mut tiny3 = FixedText::<3>::new();
        tiny3.push_u32(12345);
        assert_eq!(tiny3.as_str(), "123");

        // ETA minutes parity across 0..=1500.
        for mins in [0u16, 1, 9, 10, 59, 60, 61, 69, 70, 119, 120, 185, 600, 1439, 1440] {
            let mut t = PillText::new();
            t.push_eta_mins(mins);
            let expected = if mins < 60 {
                format!("{}m", mins)
            } else {
                format!("{}h{:02}m", mins / 60, mins % 60)
            };
            assert_eq!(t.as_str(), expected);
        }

        // clear() resets visible equality regardless of stale tail bytes.
        let mut a = PillText::new();
        a.push_str("LONG_TAIL_CONTENT");
        a.clear();
        a.push_str("OK");
        let mut b = PillText::new();
        b.push_str("OK");
        assert_eq!(a, b);

        // Multibyte UTF-8 truncation never splits a character.
        let mut utf = FixedText::<5>::new();
        utf.push_str("abéé"); // 'a'(1) + 'b'(1) + 'é'(2) + 'é'(2) = 6 bytes -> fits 4 bytes ("abé")
        assert_eq!(utf.as_str(), "abé");

        let sp = SpacePillEntry::new(0, "123456789012345é", false, false, 0);
        assert_eq!(sp.label(), "123456789012345");
    }

    #[test]
    fn dirty_state_gating_suppresses_micro_jitter_and_repeats() {
        let mut bar = StatusPillBar::new();
        assert_eq!(bar.dirty_mask(), DIRTY_ALL);

        let mut summary = SummaryText::new();
        assert!(bar.update_summary_if_dirty(&mut summary));
        assert!(!bar.has_dirty());
        assert!(!bar.update_summary_if_dirty(&mut summary));
        assert!(bar.format_summary_if_dirty().is_none());

        // Audio micro-jitter within same 4-bar bucket (26..=50) does not dirty.
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 60,
            muted: false,
            peak_level: 30,
        });
        assert_eq!(bar.take_dirty(), DIRTY_AUDIO);
        for lvl in 26..=50 {
            bar.update_audio(AudioTelemetry {
                route: AudioRoute::Usb,
                volume_pct: 60,
                muted: false,
                peak_level: lvl,
            });
            assert!(!bar.has_dirty(), "level {} should not dirty", lvl);
        }
        // Crossing bucket boundary (51 -> "|||.") or clip threshold (95) marks dirty.
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 60,
            muted: false,
            peak_level: 51,
        });
        assert_eq!(bar.take_dirty(), DIRTY_AUDIO);
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 60,
            muted: false,
            peak_level: 95,
        });
        assert_eq!(bar.take_dirty(), DIRTY_AUDIO);

        // Muted audio ignores volume & peak jitter.
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 60,
            muted: true,
            peak_level: 95,
        });
        assert_eq!(bar.take_dirty(), DIRTY_AUDIO);
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Usb,
            volume_pct: 20,
            muted: true,
            peak_level: 0,
        });
        assert!(!bar.has_dirty());

        // DND off ignores suppressed_count; DND > 99 clamps to "99+".
        bar.update_dnd(DndTelemetry { enabled: false, suppressed_count: 10 });
        assert!(!bar.has_dirty());
        bar.update_dnd(DndTelemetry { enabled: true, suppressed_count: 120 });
        assert_eq!(bar.take_dirty(), DIRTY_DND);
        bar.update_dnd(DndTelemetry { enabled: true, suppressed_count: 250 });
        assert!(!bar.has_dirty());

        // Network clamped Wifi signal does not dirty on >100 repeats.
        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Wifi { signal_pct: 100 },
            captive_portal: false,
        });
        assert_eq!(bar.take_dirty(), DIRTY_NETWORK);
        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Wifi { signal_pct: 120 },
            captive_portal: false,
        });
        assert!(!bar.has_dirty());

        // Identical set_spaces does not dirty.
        let spaces = [
            SpacePillEntry::new(0, "Main", true, false, 1),
            SpacePillEntry::new(1, "Code", false, false, 2),
            SpacePillEntry::new(2, "Web", false, true, 0),
        ];
        bar.set_spaces(&spaces);
        assert_eq!(bar.take_dirty(), DIRTY_SPACES);
        bar.set_spaces(&spaces);
        assert!(!bar.has_dirty());

        // Same active space is O(1) no-op.
        bar.set_active_space(0);
        assert!(!bar.has_dirty());
        bar.set_active_space(2);
        assert_eq!(bar.take_dirty(), DIRTY_SPACES);
        assert_eq!(bar.format_space_strip().as_str(), "1:Main 2:Code [3:Web!]");

        // Out-of-range active space clears active highlight cleanly.
        bar.set_active_space(99);
        assert_eq!(bar.take_dirty(), DIRTY_SPACES);
        assert_eq!(bar.format_space_strip().as_str(), "1:Main 2:Code 3:Web!");
        bar.set_active_space(99);
        assert!(!bar.has_dirty());
    }

    #[test]
    fn non_sequential_and_multi_active_spaces_preserve_exact_semantics() {
        let mut bar = StatusPillBar::new();
        let custom = [
            SpacePillEntry::new(4, "Ops", true, false, 1),
            SpacePillEntry::new(2, "Dev", true, false, 2),
            SpacePillEntry::new(9, "Log", false, true, 0),
        ];
        bar.set_spaces(&custom);
        bar.clear_dirty();

        bar.set_active_space(2);
        assert_eq!(bar.take_dirty(), DIRTY_SPACES);
        assert!(!bar.spaces()[0].active);
        assert!(bar.spaces()[1].active);
        assert!(!bar.spaces()[2].active);

        bar.set_active_space(2);
        assert!(!bar.has_dirty());

        bar.set_active_space(9);
        assert_eq!(bar.take_dirty(), DIRTY_SPACES);
        assert!(bar.spaces()[2].active);
        assert_eq!(bar.format_space_strip().as_str(), "5:Ops 3:Dev [10:Log!]");
    }

    #[test]
    fn format_summary_matches_direct_write_and_individual_pills() {
        let mut bar = StatusPillBar::new();
        let spaces = [
            SpacePillEntry::new(0, "One", false, false, 0),
            SpacePillEntry::new(1, "Two", true, true, 3),
        ];
        bar.set_spaces(&spaces);
        bar.update_network(NetworkTelemetry {
            kind: NetworkKind::Ethernet { link_mbps: 2500 },
            captive_portal: false,
        });
        bar.update_audio(AudioTelemetry {
            route: AudioRoute::Hdmi,
            volume_pct: 100,
            muted: false,
            peak_level: 75,
        });
        bar.update_battery(BatteryTelemetry {
            percent: 50,
            charge_state: BatteryChargeState::Charging,
            raw_eta_mins: Some(65),
            profile: PowerProfile::Performance,
        });
        bar.update_dnd(DndTelemetry { enabled: true, suppressed_count: 12 });

        let s1 = bar.format_summary();
        let mut s2 = SummaryText::new();
        bar.write_summary_into(&mut s2);
        assert_eq!(s1, s2);

        let expected = format!(
            "{} | {} | {} | {} | {}",
            bar.format_space_strip().as_str(),
            bar.network_pill().as_str(),
            bar.audio_pill().as_str(),
            bar.battery_pill().as_str(),
            bar.dnd_pill().as_str(),
        );
        assert_eq!(s1.as_str(), expected);
    }

    #[test]
    fn long_space_labels_cap_strip_at_192_preserving_telemetry_pills() {
        for label in ["Workspace_12", "LongSpaceLabel16", "Ümlaut_日本語"] {
            let mut bar = StatusPillBar::new();
            let mut spaces = [SpacePillEntry::empty(); MAX_SPACES];
            for i in 0..MAX_SPACES {
                spaces[i] = SpacePillEntry::new(i as u8, label, i == 0, i == 12, 1);
            }
            bar.set_spaces(&spaces);
            bar.update_network(NetworkTelemetry {
                kind: NetworkKind::Wifi { signal_pct: 92 },
                captive_portal: false,
            });
            bar.update_audio(AudioTelemetry {
                route: AudioRoute::Usb,
                volume_pct: 60,
                muted: false,
                peak_level: 30,
            });
            bar.update_battery(BatteryTelemetry {
                percent: 77,
                charge_state: BatteryChargeState::Discharging,
                raw_eta_mins: Some(185),
                profile: PowerProfile::Balanced,
            });
            bar.update_dnd(DndTelemetry { enabled: true, suppressed_count: 0 });

            let strip = bar.format_space_strip();
            assert!(strip.len() <= STRIP_TEXT_CAP);
            let summary = bar.format_summary();
            let expected = format!(
                "{} | {} | {} | {} | {}",
                strip.as_str(),
                bar.network_pill().as_str(),
                bar.audio_pill().as_str(),
                bar.battery_pill().as_str(),
                bar.dnd_pill().as_str(),
            );
            assert_eq!(summary.as_str(), expected);
            assert!(summary.as_str().ends_with("| WIFI 92% | USB 60% [||..] | 77% 3h05m [B] | DND"));
        }
    }
}
