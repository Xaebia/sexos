// SPDX-License-Identifier: GPL-3.0-only
//! Alienware Command Center (AWCC) over WMI: fans, temperatures and thermal profiles.
//!
//! Alienware laptops (the x17 R1 among them) expose their fan controller through the
//! `WMAX` method of WMI GUID `A70591CE-...` (see [`crate::wmi`]). Every call takes a
//! 4-byte buffer `[operation, arg1, arg2, arg3]` and answers one 32-bit word, with
//! `0xFFFFFFFF`/`0xFFFFFFFE` meaning "refused". Method 0x14 reads (system description,
//! resource ids, temperatures, fan speeds, the current profile), method 0x15 writes
//! (activate a profile, set a fan's boost) and method 0x13 tells which sensors drive a fan.
//!
//! The system description is four counts in one word: fans, temperature sensors, unknown
//! resources and thermal profiles. Resource ids are then read by index in that order. The
//! protocol matches Linux's `alienware-wmi-wmax` (which lists the "Alienware x17" with
//! fan monitoring and platform profiles); nothing here is Linux code.
//!
//! Everything goes through [`Firmware`], so the logic is tested on the host and
//! `servers/sexacpi` supplies the AML call.

use crate::profile::Profile;

pub use crate::wmi::guids::ALIENWARE_WMAX as GUID;

pub const METHOD_FAN_SENSORS: u32 = 0x13;
pub const METHOD_THERMAL_INFORMATION: u32 = 0x14;
pub const METHOD_THERMAL_CONTROL: u32 = 0x15;
pub const METHOD_GAME_SHIFT: u32 = 0x25;

// Method 0x13
pub const OP_FAN_TEMP_COUNT: u8 = 0x01;
pub const OP_FAN_TEMP_ID: u8 = 0x02;
// Method 0x14
pub const OP_SYSTEM_DESCRIPTION: u8 = 0x02;
pub const OP_RESOURCE_ID: u8 = 0x03;
pub const OP_TEMPERATURE: u8 = 0x04;
pub const OP_FAN_RPM: u8 = 0x05;
pub const OP_FAN_MIN_RPM: u8 = 0x08;
pub const OP_FAN_MAX_RPM: u8 = 0x09;
pub const OP_CURRENT_PROFILE: u8 = 0x0B;
pub const OP_FAN_BOOST: u8 = 0x0C;
// Method 0x15
pub const OP_ACTIVATE_PROFILE: u8 = 0x01;
pub const OP_SET_FAN_BOOST: u8 = 0x02;
// Method 0x25
pub const OP_TOGGLE_GAME_SHIFT: u8 = 0x01;
pub const OP_GAME_SHIFT_STATUS: u8 = 0x02;

pub const FAILURE: u32 = 0xFFFF_FFFF;
pub const FAILURE_2: u32 = 0xFFFF_FFFE;
/// Firmware never lists more than this many of one resource kind; more means garbage.
pub const MAX_RESOURCES: usize = 16;

/// The 4-byte input buffer as a little-endian word.
pub const fn args(operation: u8, arg1: u8, arg2: u8, arg3: u8) -> u32 {
    operation as u32 | (arg1 as u32) << 8 | (arg2 as u32) << 16 | (arg3 as u32) << 24
}

/// Where `WMAX` is: `servers/sexacpi` evaluates `WMAX(0, method, buffer)`.
pub trait Firmware {
    /// The answer word, or `None` when the method failed or returned nothing usable.
    fn call(&mut self, method: u32, args: u32) -> Option<u32>;
}

fn call(fw: &mut impl Firmware, method: u32, a: u32) -> Option<u32> {
    fw.call(method, a).filter(|v| *v != FAILURE && *v != FAILURE_2)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Description { pub fans: u8, pub temps: u8, pub unknown: u8, pub profiles: u8 }

impl Description {
    pub fn from_word(w: u32) -> Option<Self> {
        let d = Self { fans: w as u8, temps: (w >> 8) as u8, unknown: (w >> 16) as u8, profiles: (w >> 24) as u8 };
        [d.fans, d.temps, d.unknown, d.profiles].iter().all(|c| (*c as usize) <= MAX_RESOURCES).then_some(d)
    }
    pub fn word(&self) -> u32 { args(self.fans, self.temps, self.unknown, self.profiles) }
}

/// What a thermal profile id means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Custom, Quiet, Balanced, BalancedPerformance, Performance, Cool, LowPower, GMode }

pub const PROFILE_CUSTOM: u8 = 0x00;
pub const PROFILE_LEGACY_QUIET: u8 = 0x96;
pub const PROFILE_LEGACY_BALANCED: u8 = 0x97;
pub const PROFILE_LEGACY_BALANCED_PERFORMANCE: u8 = 0x98;
pub const PROFILE_LEGACY_PERFORMANCE: u8 = 0x99;
pub const PROFILE_USTT_BALANCED: u8 = 0xA0;
pub const PROFILE_USTT_BALANCED_PERFORMANCE: u8 = 0xA1;
pub const PROFILE_USTT_COOL: u8 = 0xA2;
pub const PROFILE_USTT_QUIET: u8 = 0xA3;
pub const PROFILE_USTT_PERFORMANCE: u8 = 0xA4;
pub const PROFILE_USTT_LOW_POWER: u8 = 0xA5;
pub const PROFILE_GMODE: u8 = 0xAB;

pub fn kind(id: u8) -> Option<Kind> {
    Some(match id {
        PROFILE_CUSTOM => Kind::Custom,
        PROFILE_LEGACY_QUIET | PROFILE_USTT_QUIET => Kind::Quiet,
        PROFILE_LEGACY_BALANCED | PROFILE_USTT_BALANCED => Kind::Balanced,
        PROFILE_LEGACY_BALANCED_PERFORMANCE | PROFILE_USTT_BALANCED_PERFORMANCE => Kind::BalancedPerformance,
        PROFILE_LEGACY_PERFORMANCE | PROFILE_USTT_PERFORMANCE => Kind::Performance,
        PROFILE_USTT_COOL => Kind::Cool,
        PROFILE_USTT_LOW_POWER => Kind::LowPower,
        PROFILE_GMODE => Kind::GMode,
        _ => return None,
    })
}

pub fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Custom => "custom",
        Kind::Quiet => "quiet",
        Kind::Balanced => "balanced",
        Kind::BalancedPerformance => "balanced_performance",
        Kind::Performance => "performance",
        Kind::Cool => "cool",
        Kind::LowPower => "low_power",
        Kind::GMode => "gmode",
    }
}

/// The firmware profile that matches the desktop's power profile, from the ones this
/// machine lists, in order of preference. G-Mode is never chosen on its own (it is a
/// separate toggle that runs the fans flat out).
pub fn for_profile(p: Profile, listed: &[u8]) -> Option<u8> {
    let wanted: &[Kind] = match p {
        Profile::Performance => &[Kind::Performance, Kind::BalancedPerformance, Kind::Balanced],
        Profile::Balanced => &[Kind::Balanced, Kind::BalancedPerformance],
        Profile::Saver => &[Kind::Quiet, Kind::LowPower, Kind::Cool, Kind::Balanced],
    };
    wanted.iter().find_map(|w| listed.iter().copied().find(|id| kind(*id) == Some(*w)))
}

/// Fan names by resource id.
pub fn fan_name(id: u8) -> &'static str {
    match id {
        0x32 => "cpu", 0x33 => "gpu", 0x34 => "pci", 0x35 => "mid", 0x36 => "top",
        0x37 => "side", 0x38 | 0x39 => "u2", 0x3A | 0x3F => "front", 0x3B => "cpu2",
        0x3C => "gpu2", 0x3D | 0x3E => "top", 0x40 | 0x41 => "bottom", _ => "fan",
    }
}

/// Temperature sensor names by resource id.
pub fn sensor_name(id: u8) -> &'static str {
    match id { 0x01 => "cpu", 0x03 => "front", 0x06 => "gpu", _ => "sensor" }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fan { pub id: u8, pub min_rpm: u16, pub max_rpm: u16 }

/// What the firmware lists, read once at start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inventory {
    pub description: Description,
    pub fans: [Fan; MAX_RESOURCES],
    pub fan_count: usize,
    pub sensors: [u8; MAX_RESOURCES],
    pub sensor_count: usize,
    pub profiles: [u8; MAX_RESOURCES],
    pub profile_count: usize,
    /// True when `PROFILE_GMODE` (`0xAB`) was reported in the firmware's resource table.
    pub has_gmode: bool,
}

impl Inventory {
    pub fn fans(&self) -> &[Fan] { &self.fans[..self.fan_count] }
    pub fn sensors(&self) -> &[u8] { &self.sensors[..self.sensor_count] }
    pub fn profiles(&self) -> &[u8] { &self.profiles[..self.profile_count] }
}

fn rpm(v: u32) -> u16 { v.min(u16::MAX as u32) as u16 }

/// Reads the description and every resource id. `None` when `WMAX` does not answer like
/// an AWCC controller.
pub fn probe(fw: &mut impl Firmware) -> Option<Inventory> {
    let d = Description::from_word(call(fw, METHOD_THERMAL_INFORMATION, args(OP_SYSTEM_DESCRIPTION, 0, 0, 0))?)?;
    let mut inv = Inventory { description: d, ..Inventory::default() };
    let id_at = |fw: &mut _, i: usize| call(fw, METHOD_THERMAL_INFORMATION, args(OP_RESOURCE_ID, i as u8, 0, 0)).map(|v| v as u8);
    for i in 0..d.fans as usize {
        let Some(id) = id_at(fw, i) else { break };
        let min = call(fw, METHOD_THERMAL_INFORMATION, args(OP_FAN_MIN_RPM, id, 0, 0)).map_or(0, rpm);
        let max = call(fw, METHOD_THERMAL_INFORMATION, args(OP_FAN_MAX_RPM, id, 0, 0)).map_or(0, rpm);
        inv.fans[inv.fan_count] = Fan { id, min_rpm: min, max_rpm: max };
        inv.fan_count += 1;
    }
    let base = d.fans as usize;
    for i in 0..d.temps as usize {
        let Some(id) = id_at(fw, base + i) else { break };
        inv.sensors[inv.sensor_count] = id;
        inv.sensor_count += 1;
    }
    // Profiles come last; some machines report more than they list, so stop at a refusal.
    let base = base + d.temps as usize + d.unknown as usize;
    for i in 0..d.profiles as usize {
        let Some(id) = id_at(fw, base + i) else { break };
        if id == PROFILE_GMODE { inv.has_gmode = true; continue; }
        if kind(id).is_none() { continue; }
        inv.profiles[inv.profile_count] = id;
        inv.profile_count += 1;
    }
    Some(inv)
}

/// Plausible degrees Celsius only (firmware returns 0, 2 or 255 for a missing or D3cold sensor).
pub fn plausible_celsius(v: u32) -> Option<u8> { (10..=125).contains(&v).then_some(v as u8) }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub rpm: [Option<u16>; MAX_RESOURCES],
    pub celsius: [Option<u8>; MAX_RESOURCES],
    pub profile: Option<u8>,
}

impl Reading {
    /// The hottest plausible temperature sensor reading in degrees Celsius.
    pub fn hottest_celsius(&self) -> Option<u8> {
        self.celsius.iter().flatten().copied().max()
    }

    /// The hottest sensor, in tenths of a kelvin (the unit ACPI thermal zones use).
    pub fn hottest_decikelvin(&self) -> Option<u32> {
        self.hottest_celsius().map(|c| c as u32 * 10 + 2732)
    }
}

pub fn read(fw: &mut impl Firmware, inv: &Inventory) -> Reading {
    let mut r = Reading::default();
    for (i, f) in inv.fans().iter().enumerate() {
        r.rpm[i] = call(fw, METHOD_THERMAL_INFORMATION, args(OP_FAN_RPM, f.id, 0, 0)).map(rpm);
    }
    for (i, s) in inv.sensors().iter().enumerate() {
        r.celsius[i] = call(fw, METHOD_THERMAL_INFORMATION, args(OP_TEMPERATURE, *s, 0, 0)).and_then(plausible_celsius);
    }
    r.profile = call(fw, METHOD_THERMAL_INFORMATION, args(OP_CURRENT_PROFILE, 0, 0, 0)).map(|v| v as u8);
    r
}

/// Activates a listed profile (or custom/G-Mode when supported). Unlisted ids are refused
/// without calling the firmware.
pub fn activate(fw: &mut impl Firmware, inv: &Inventory, id: u8) -> bool {
    if id != PROFILE_CUSTOM && !(id == PROFILE_GMODE && inv.has_gmode) && !inv.profiles().contains(&id) { return false; }
    call(fw, METHOD_THERMAL_CONTROL, args(OP_ACTIVATE_PROFILE, id, 0, 0)).is_some()
}

/// Extra fan speed on top of the firmware curve (0 = none, 255 = full). Only takes effect
/// in the custom profile.
pub fn set_boost(fw: &mut impl Firmware, inv: &Inventory, fan: u8, boost: u8) -> bool {
    if !inv.fans().iter().any(|f| f.id == fan) { return false; }
    call(fw, METHOD_THERMAL_CONTROL, args(OP_SET_FAN_BOOST, fan, boost, 0)).is_some()
}

/// Temperature (°C) at and above which AWCC fans are NEVER permitted to stop (0% / 0 RPM).
pub const SAFETY_FLOOR_TEMP_C: u8 = 60;
pub const MAX_CURVE_POINTS: usize = 8;

/// Strict minimum safe PWM duty percentage for `temp_c` (°C).
/// Below `60°C`, zero-RPM silent idle is permitted; at `>= 60°C`, a monotonically
/// rising safety floor ensures fans can never be stalled at high temperature.
pub const fn min_safe_duty_pct(temp_c: u8) -> u8 {
    if temp_c < SAFETY_FLOOR_TEMP_C { 0 }
    else if temp_c < 70 { 20 }
    else if temp_c < 80 { 35 }
    else if temp_c < 90 { 60 }
    else if temp_c < 95 { 85 }
    else { 100 }
}

/// Converts a duty percentage (`0..=100`) to AWCC boost (`0..=255`).
pub const fn duty_to_boost(duty_pct: u8) -> u8 {
    let pct = if duty_pct > 100 { 100 } else { duty_pct };
    ((pct as u16 * 255 + 50) / 100) as u8
}

/// Clamps a requested AWCC boost (`0..=255`) up to the strict thermal safety floor for `temp_c`.
pub const fn safe_boost_for_temp(requested_boost: u8, temp_c: u8) -> u8 {
    let floor = duty_to_boost(min_safe_duty_pct(temp_c));
    if requested_boost < floor { floor } else { requested_boost }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveError {
    Empty,
    TooManyPoints,
    NotStrictlyAscending,
    DutyOutOfRange,
    DecreasingDuty,
    UnsafeThermalFloor { temp_c: u8, min_duty_pct: u8 },
    RpmOutOfBounds { rpm: u16, min_rpm: u16, max_rpm: u16 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CurvePoint { pub temp_c: u8, pub duty_pct: u8 }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RpmPoint { pub temp_c: u8, pub rpm: u16 }

/// Validated piecewise-linear AWCC fan curve with a strict thermal safety floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwccFanCurve {
    points: [CurvePoint; MAX_CURVE_POINTS],
    len: usize,
}

impl AwccFanCurve {
    pub fn from_points(pts: &[CurvePoint]) -> Result<Self, CurveError> {
        if pts.is_empty() { return Err(CurveError::Empty); }
        if pts.len() > MAX_CURVE_POINTS { return Err(CurveError::TooManyPoints); }
        let mut out = [CurvePoint { temp_c: 0, duty_pct: 0 }; MAX_CURVE_POINTS];
        for (i, &p) in pts.iter().enumerate() {
            if p.duty_pct > 100 { return Err(CurveError::DutyOutOfRange); }
            if i > 0 {
                if p.temp_c <= pts[i - 1].temp_c { return Err(CurveError::NotStrictlyAscending); }
                if p.duty_pct < pts[i - 1].duty_pct { return Err(CurveError::DecreasingDuty); }
            }
            let min_safe = min_safe_duty_pct(p.temp_c);
            if p.duty_pct < min_safe {
                return Err(CurveError::UnsafeThermalFloor { temp_c: p.temp_c, min_duty_pct: min_safe });
            }
            out[i] = p;
        }
        // Also validate interpolated temperatures between points against the safety floor.
        for tc in SAFETY_FLOOR_TEMP_C..=100 {
            let min_safe = min_safe_duty_pct(tc);
            let eval = eval_points(&out[..pts.len()], tc);
            if eval < min_safe {
                return Err(CurveError::UnsafeThermalFloor { temp_c: tc, min_duty_pct: min_safe });
            }
        }
        Ok(Self { points: out, len: pts.len() })
    }

    pub fn default_balanced() -> Self {
        Self::from_points(&[
            CurvePoint { temp_c: 40, duty_pct: 0 },
            CurvePoint { temp_c: 55, duty_pct: 20 },
            CurvePoint { temp_c: 65, duty_pct: 35 },
            CurvePoint { temp_c: 75, duty_pct: 55 },
            CurvePoint { temp_c: 85, duty_pct: 80 },
            CurvePoint { temp_c: 95, duty_pct: 100 },
        ]).expect("built-in balanced AWCC curve is safe")
    }

    pub fn points(&self) -> &[CurvePoint] { &self.points[..self.len] }

    /// Evaluates the curve at `temp_c`, always enforcing `min_safe_duty_pct(temp_c)`.
    pub fn eval_duty(&self, temp_c: u8) -> u8 {
        eval_points(self.points(), temp_c).max(min_safe_duty_pct(temp_c))
    }
}

fn eval_points(pts: &[CurvePoint], temp_c: u8) -> u8 {
    if temp_c <= pts[0].temp_c { return pts[0].duty_pct; }
    let last = pts[pts.len() - 1];
    if temp_c >= last.temp_c { return last.duty_pct; }
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if temp_c <= b.temp_c {
            let dt = (b.temp_c - a.temp_c) as u32;
            let num = (temp_c - a.temp_c) as u32 * (b.duty_pct - a.duty_pct) as u32;
            return (a.duty_pct as u32 + (num + dt / 2) / dt).min(100) as u8;
        }
    }
    last.duty_pct
}

fn eval_rpm_points(pts: &[RpmPoint], temp_c: u8) -> u16 {
    if temp_c <= pts[0].temp_c { return pts[0].rpm; }
    let last = pts[pts.len() - 1];
    if temp_c >= last.temp_c { return last.rpm; }
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if temp_c <= b.temp_c {
            let dt = (b.temp_c - a.temp_c) as u32;
            let num = (temp_c - a.temp_c) as u32 * (b.rpm - a.rpm) as u32;
            return (a.rpm as u32 + (num + dt / 2) / dt).min(u16::MAX as u32) as u16;
        }
    }
    last.rpm
}

/// Validates an RPM-target fan curve against a hardware `Fan` descriptor's
/// `[min_rpm, max_rpm]` limits and the strict thermal safety floor across all
/// interpolated high temperatures (`60°C..=100°C`).
pub fn validate_rpm_curve(pts: &[RpmPoint], fan: &Fan) -> Result<(), CurveError> {
    if pts.is_empty() { return Err(CurveError::Empty); }
    if pts.len() > MAX_CURVE_POINTS { return Err(CurveError::TooManyPoints); }
    for (i, &p) in pts.iter().enumerate() {
        if i > 0 {
            if p.temp_c <= pts[i - 1].temp_c { return Err(CurveError::NotStrictlyAscending); }
            if p.rpm < pts[i - 1].rpm { return Err(CurveError::DecreasingDuty); }
        }
        if p.rpm < fan.min_rpm || (fan.max_rpm > 0 && p.rpm > fan.max_rpm) {
            return Err(CurveError::RpmOutOfBounds { rpm: p.rpm, min_rpm: fan.min_rpm, max_rpm: fan.max_rpm });
        }
        let min_duty = min_safe_duty_pct(p.temp_c);
        if min_duty > 0 {
            let min_safe_rpm = if fan.max_rpm > 0 {
                ((fan.max_rpm as u32 * min_duty as u32) / 100).max(fan.min_rpm as u32) as u16
            } else { 1 };
            if p.rpm < min_safe_rpm || p.rpm == 0 {
                return Err(CurveError::UnsafeThermalFloor { temp_c: p.temp_c, min_duty_pct: min_duty });
            }
        }
    }
    // Validate interpolated RPM across every temperature >= 60°C so sparse or
    // low-temperature-only curves cannot bypass the high-temperature safety floor.
    for tc in SAFETY_FLOOR_TEMP_C..=100 {
        let min_duty = min_safe_duty_pct(tc);
        let min_safe_rpm = if fan.max_rpm > 0 {
            ((fan.max_rpm as u32 * min_duty as u32) / 100).max(fan.min_rpm as u32) as u16
        } else { 1 };
        let rpm = eval_rpm_points(pts, tc);
        if rpm < min_safe_rpm || rpm == 0 {
            return Err(CurveError::UnsafeThermalFloor { temp_c: tc, min_duty_pct: min_duty });
        }
    }
    Ok(())
}

/// Conservative failsafe temperature (°C) used if all thermal sensors fail to
/// report while a custom AWCC curve is active (`min_safe_duty_pct(80) == 60%`).
pub const FAILSAFE_BLIND_TEMP_C: u8 = 80;

/// Sets fan boost while clamping to the strict thermal safety floor for `temp_c`.
pub fn set_boost_safe(fw: &mut impl Firmware, inv: &Inventory, fan: u8, requested_boost: u8, temp_c: u8) -> bool {
    let safe = safe_boost_for_temp(requested_boost, temp_c);
    set_boost(fw, inv, fan, safe)
}

/// Evaluates `curve` at the hottest plausible sensor temperature and applies the
/// resulting safe boost to every AWCC fan in `inv`. When no plausible temperature
/// sensor reading is available, fails safe to [`FAILSAFE_BLIND_TEMP_C`] rather
/// than leaving `boost = 0` latched.
pub fn apply_curve(fw: &mut impl Firmware, inv: &Inventory, reading: &Reading, curve: &AwccFanCurve) -> Option<u8> {
    if inv.fans().is_empty() { return None; }
    let temp_c = reading.hottest_celsius().unwrap_or(FAILSAFE_BLIND_TEMP_C);
    let duty = curve.eval_duty(temp_c);
    let boost = safe_boost_for_temp(duty_to_boost(duty), temp_c);
    if reading.profile != Some(PROFILE_CUSTOM) && !activate(fw, inv, PROFILE_CUSTOM) {
        return None;
    }
    let mut ok = true;
    for f in inv.fans() {
        ok &= set_boost(fw, inv, f.id, boost);
    }
    ok.then_some(boost)
}

#[cfg(test)]
pub mod fake {
    //! A pretend x17 R1 controller: two fans (CPU, GPU), three sensors, four profiles.
    use super::*;

    pub struct X17 { pub profile: u8, pub boost: [u8; 2], pub calls: usize, pub broken_profile_list: bool }
    impl Default for X17 { fn default() -> Self { Self { profile: PROFILE_USTT_BALANCED, boost: [0; 2], calls: 0, broken_profile_list: false } } }

    pub const RESOURCES: [u8; 9] = [0x32, 0x33, 0x01, 0x06, 0x03, PROFILE_USTT_BALANCED, PROFILE_USTT_PERFORMANCE, PROFILE_USTT_QUIET, PROFILE_GMODE];

    impl Firmware for X17 {
        fn call(&mut self, method: u32, a: u32) -> Option<u32> {
            self.calls += 1;
            let [op, a1, a2, _] = a.to_le_bytes();
            Some(match (method, op) {
                (METHOD_THERMAL_INFORMATION, OP_SYSTEM_DESCRIPTION) => args(2, 3, 0, if self.broken_profile_list { 6 } else { 4 }),
                (METHOD_THERMAL_INFORMATION, OP_RESOURCE_ID) => RESOURCES.get(a1 as usize).map_or(FAILURE, |v| 0x100 | *v as u32),
                (METHOD_THERMAL_INFORMATION, OP_FAN_MIN_RPM) => 0,
                (METHOD_THERMAL_INFORMATION, OP_FAN_MAX_RPM) => if a1 == 0x32 { 5600 } else { 5900 },
                (METHOD_THERMAL_INFORMATION, OP_FAN_RPM) => match a1 { 0x32 => 2400 + self.boost[0] as u32 * 10, 0x33 => 2100, _ => FAILURE },
                (METHOD_THERMAL_INFORMATION, OP_TEMPERATURE) => match a1 { 0x01 => 61, 0x06 => 48, 0x03 => 0, _ => FAILURE },
                (METHOD_THERMAL_INFORMATION, OP_CURRENT_PROFILE) => self.profile as u32,
                (METHOD_THERMAL_CONTROL, OP_ACTIVATE_PROFILE) => { self.profile = a1; 0 }
                (METHOD_THERMAL_CONTROL, OP_SET_FAN_BOOST) => { self.boost[(a1 - 0x32) as usize] = a2; 0 }
                _ => FAILURE,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding() {
        assert_eq!(args(OP_FAN_RPM, 0x32, 0, 0), 0x0000_3205);
        assert_eq!(args(1, 2, 3, 4).to_le_bytes(), [1, 2, 3, 4]);
        let d = Description::from_word(0x0400_0302).unwrap();
        assert_eq!(d, Description { fans: 2, temps: 3, unknown: 0, profiles: 4 });
        assert_eq!(d.word(), 0x0400_0302);
        assert_eq!(Description::from_word(0x0000_00FF), None);
    }

    #[test]
    fn probe_and_read_x17() {
        let mut fw = fake::X17::default();
        let inv = probe(&mut fw).unwrap();
        assert_eq!(inv.fans().iter().map(|f| f.id).collect::<Vec<_>>(), [0x32, 0x33]);
        assert_eq!(inv.fans()[0].max_rpm, 5600);
        assert_eq!(inv.sensors(), &[0x01, 0x06, 0x03]);
        // G-Mode is listed but never offered as an ordinary profile.
        assert_eq!(inv.profiles(), &[PROFILE_USTT_BALANCED, PROFILE_USTT_PERFORMANCE, PROFILE_USTT_QUIET]);
        let r = read(&mut fw, &inv);
        assert_eq!(&r.rpm[..2], &[Some(2400), Some(2100)]);
        assert_eq!(&r.celsius[..3], &[Some(61), Some(48), None]);
        assert_eq!(r.hottest_decikelvin(), Some(3342));
        assert_eq!(r.profile, Some(PROFILE_USTT_BALANCED));
        assert_eq!(fan_name(0x32), "cpu");
        assert_eq!(sensor_name(0x06), "gpu");
    }

    #[test]
    fn short_profile_list_stops_early() {
        let mut fw = fake::X17 { broken_profile_list: true, ..Default::default() };
        let inv = probe(&mut fw).unwrap();
        assert_eq!(inv.profile_count, 3);
    }

    #[test]
    fn profiles_follow_the_desktop() {
        let mut fw = fake::X17::default();
        let inv = probe(&mut fw).unwrap();
        let perf = for_profile(Profile::Performance, inv.profiles()).unwrap();
        assert_eq!(perf, PROFILE_USTT_PERFORMANCE);
        assert!(activate(&mut fw, &inv, perf));
        assert_eq!(fw.profile, PROFILE_USTT_PERFORMANCE);
        assert_eq!(for_profile(Profile::Saver, inv.profiles()), Some(PROFILE_USTT_QUIET));
        assert_eq!(for_profile(Profile::Balanced, inv.profiles()), Some(PROFILE_USTT_BALANCED));
        // Legacy-only machines map too; G-Mode alone is never picked.
        assert_eq!(for_profile(Profile::Saver, &[PROFILE_LEGACY_BALANCED, PROFILE_LEGACY_QUIET]), Some(PROFILE_LEGACY_QUIET));
        assert_eq!(for_profile(Profile::Performance, &[PROFILE_GMODE]), None);
        // Unlisted profiles never reach the firmware.
        let before = fw.calls;
        assert!(!activate(&mut fw, &inv, PROFILE_USTT_COOL));
        assert_eq!(fw.calls, before);
        // G-Mode is activatable when firmware lists it, even though omitted from profiles().
        assert!(inv.has_gmode);
        assert!(activate(&mut fw, &inv, PROFILE_GMODE));
        assert_eq!(fw.profile, PROFILE_GMODE);
    }

    #[test]
    fn manual_boost() {
        let mut fw = fake::X17::default();
        let inv = probe(&mut fw).unwrap();
        assert!(activate(&mut fw, &inv, PROFILE_CUSTOM));
        assert!(set_boost(&mut fw, &inv, 0x32, 100));
        assert_eq!(read(&mut fw, &inv).rpm[0], Some(3400));
        assert!(!set_boost(&mut fw, &inv, 0x40, 100));
    }

    #[test]
    fn rpm_refusal_vs_zero_and_d3cold_temp_filtering() {
        struct Mixed;
        impl Firmware for Mixed {
            fn call(&mut self, method: u32, a: u32) -> Option<u32> {
                let [op, a1, _, _] = a.to_le_bytes();
                Some(match (method, op) {
                    (METHOD_THERMAL_INFORMATION, OP_SYSTEM_DESCRIPTION) => args(2, 2, 0, 0),
                    (METHOD_THERMAL_INFORMATION, OP_RESOURCE_ID) => [0x32, 0x33, 0x01, 0x06].get(a1 as usize).map_or(FAILURE, |v| *v as u32),
                    (METHOD_THERMAL_INFORMATION, OP_FAN_RPM) => match a1 { 0x32 => 0, 0x33 => FAILURE, _ => FAILURE },
                    (METHOD_THERMAL_INFORMATION, OP_TEMPERATURE) => match a1 { 0x01 => 45, 0x06 => 2, _ => FAILURE },
                    _ => FAILURE,
                })
            }
        }
        let inv = probe(&mut Mixed).unwrap();
        let r = read(&mut Mixed, &inv);
        // Stopped fan reports Some(0); firmware refusal reports None instead of masking as 0 RPM.
        assert_eq!(&r.rpm[..2], &[Some(0), None]);
        // Bogus 2 C reading from a D3cold dGPU is filtered out.
        assert_eq!(&r.celsius[..2], &[Some(45), None]);
        assert_eq!(plausible_celsius(2), None);
        assert_eq!(plausible_celsius(9), None);
        assert_eq!(plausible_celsius(10), Some(10));
        assert_eq!(plausible_celsius(125), Some(125));
        assert_eq!(plausible_celsius(126), None);
    }

    #[test]
    fn refusals() {
        struct Dead;
        impl Firmware for Dead { fn call(&mut self, _: u32, _: u32) -> Option<u32> { Some(FAILURE) } }
        assert!(probe(&mut Dead).is_none());
        assert_eq!(plausible_celsius(0), None);
        assert_eq!(plausible_celsius(255), None);
        assert_eq!(kind(0x42), None);
    }

    #[test]
    fn thermal_safety_floor_prevents_zero_fan_at_high_temp_and_validates_rpm_curves() {
        // Rejects curves that try to set 0% fan at >= 60 C.
        assert!(matches!(
            AwccFanCurve::from_points(&[
                CurvePoint { temp_c: 40, duty_pct: 0 },
                CurvePoint { temp_c: 70, duty_pct: 0 },
                CurvePoint { temp_c: 90, duty_pct: 100 },
            ]),
            Err(CurveError::UnsafeThermalFloor { temp_c: 70, .. })
        ));
        // Rejects out-of-order or decreasing points.
        assert_eq!(
            AwccFanCurve::from_points(&[
                CurvePoint { temp_c: 70, duty_pct: 50 },
                CurvePoint { temp_c: 65, duty_pct: 60 },
            ]),
            Err(CurveError::NotStrictlyAscending)
        );
        assert_eq!(
            AwccFanCurve::from_points(&[
                CurvePoint { temp_c: 65, duty_pct: 70 },
                CurvePoint { temp_c: 75, duty_pct: 50 },
            ]),
            Err(CurveError::DecreasingDuty)
        );

        let fan = Fan { id: 0x32, min_rpm: 0, max_rpm: 5600 };
        assert!(matches!(
            validate_rpm_curve(&[RpmPoint { temp_c: 45, rpm: 0 }, RpmPoint { temp_c: 75, rpm: 0 }], &fan),
            Err(CurveError::UnsafeThermalFloor { temp_c: 75, .. })
        ));
        // Single-point curve below 60 C would hold 0 RPM at high temp -> rejected.
        assert!(matches!(
            validate_rpm_curve(&[RpmPoint { temp_c: 45, rpm: 0 }], &fan),
            Err(CurveError::UnsafeThermalFloor { temp_c: 60, .. })
        ));
        // Sparse 55 C -> 100 C curve interpolates below 20% at 60 C -> rejected.
        assert!(matches!(
            validate_rpm_curve(&[RpmPoint { temp_c: 55, rpm: 0 }, RpmPoint { temp_c: 100, rpm: 5600 }], &fan),
            Err(CurveError::UnsafeThermalFloor { temp_c: 60, .. })
        ));
        assert!(matches!(
            validate_rpm_curve(&[RpmPoint { temp_c: 60, rpm: 6000 }], &fan),
            Err(CurveError::RpmOutOfBounds { rpm: 6000, .. })
        ));
        assert!(validate_rpm_curve(
            &[
                RpmPoint { temp_c: 45, rpm: 0 },
                RpmPoint { temp_c: 65, rpm: 2200 },
                RpmPoint { temp_c: 85, rpm: 4800 },
                RpmPoint { temp_c: 95, rpm: 5600 },
            ],
            &fan
        ).is_ok());

        // Safe boost helper clamps 0 boost at high temperature up to the thermal safety floor.
        let mut fw = fake::X17::default();
        let inv = probe(&mut fw).unwrap();
        assert!(activate(&mut fw, &inv, PROFILE_CUSTOM));
        assert!(set_boost_safe(&mut fw, &inv, 0x32, 0, 82));
        assert!(fw.boost[0] >= duty_to_boost(60));

        // Curve application drives all fans safely from the hottest sensor (61 C in fake::X17).
        let curve = AwccFanCurve::default_balanced();
        let reading = read(&mut fw, &inv);
        let boost = apply_curve(&mut fw, &inv, &reading, &curve).unwrap();
        assert!(boost >= duty_to_boost(min_safe_duty_pct(61)));
        assert_eq!(fw.boost, [boost, boost]);

        // Sensor loss (all celsius == None) fails safe to FAILSAFE_BLIND_TEMP_C instead of 0 boost.
        let blind = Reading { rpm: [Some(0); MAX_RESOURCES], celsius: [None; MAX_RESOURCES], profile: Some(PROFILE_CUSTOM) };
        let blind_boost = apply_curve(&mut fw, &inv, &blind, &curve).unwrap();
        assert!(blind_boost >= duty_to_boost(min_safe_duty_pct(FAILSAFE_BLIND_TEMP_C)));
        assert_eq!(fw.boost, [blind_boost, blind_boost]);
    }
}
