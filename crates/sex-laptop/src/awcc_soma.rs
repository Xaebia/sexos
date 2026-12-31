// SPDX-License-Identifier: GPL-3.0-only
//! Soma thermal/DVFS governor on top of Alienware AWCC (`crate::awcc`).
//!
//! Protects the Alienware x17 R1's shared vapor chamber from the `98°C` balanced CPU trap
//! documented in `RTX_RAYSHOUSE_BLUEPRINT.md` by combining:
//! - Hysteresis-guarded `Balanced -> Performance -> GMode (0xAB)` transitions,
//! - Hard step-down when `cpu_temp_mc >= 95_000` or `gpu_temp_mc >= 85_000`,
//! - Strict battery lockout (`GMode` is never entered off AC),
//! - `>= 5_000 mC` cooldown hysteresis before stepping back up (prevents flapping),
//! - Proactive [`fan_floor_pct`] safety curve reaching 100% before `92°C` CPU / `83°C` GPU.
//!
//! All logic is `#![no_std]` (per crate root), `#![forbid(unsafe_code)]`, zero-dependency,
//! and pure integer arithmetic.

#![forbid(unsafe_code)]

use crate::awcc::{
    self, Inventory, Kind, PROFILE_GMODE, PROFILE_USTT_BALANCED, PROFILE_USTT_PERFORMANCE,
};
use crate::profile::Profile;

/// CPU emergency trip temperature in millidegrees Celsius (95.0°C).
pub const CPU_EMERGENCY_MC: i32 = 95_000;
/// GPU emergency trip temperature in millidegrees Celsius (85.0°C).
pub const GPU_EMERGENCY_MC: i32 = 85_000;
/// Safe lower clamp bound for custom emergency trip limits (50.0°C).
pub const MIN_EMERGENCY_MC: i32 = 50_000;
/// Safe upper clamp bound for custom emergency trip limits (105.0°C).
pub const MAX_EMERGENCY_MC: i32 = 105_000;
/// Default cooldown hysteresis required before recovering upward (5.0°C).
pub const DEFAULT_HYSTERESIS_MC: i32 = 5_000;
/// Pre-chill lookahead window below emergency throttle (10.0°C).
pub const PRECHILL_WINDOW_MC: i32 = 10_000;
/// Minimum pre-chill fan floor boost at the outer edge of [`PRECHILL_WINDOW_MC`].
pub const PRECHILL_BONUS_MIN_PCT: u8 = 15;
/// Maximum pre-chill fan floor boost at the emergency trip threshold.
pub const PRECHILL_BONUS_MAX_PCT: u8 = 20;
/// Implausible lower temperature bound in mC; below this indicates a corrupt sensor.
pub const MIN_PLAUSIBLE_MC: i32 = -20_000;
/// Implausible upper temperature bound in mC; above this indicates a corrupt sensor.
pub const MAX_PLAUSIBLE_MC: i32 = 125_000;

/// Typed CPU/GPU thermal reading in millidegrees Celsius so positional swaps are compile errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalSample {
    pub cpu_mc: i32,
    pub gpu_mc: i32,
}

/// Workload phase mirrored with `sex-soma-abi::DvfsPhase`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadPhase {
    Idle = 0,
    Decode = 1,
    Prefill = 2,
    Burst = 3,
}

impl WorkloadPhase {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::Decode),
            2 => Some(Self::Prefill),
            3 => Some(Self::Burst),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Active AWCC thermal profile tier managed by [`AwccSomaGovernor`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AwccTier {
    Balanced = 0,
    Performance = 1,
    GMode = 2,
}

impl AwccTier {
    /// Canonical USTT / G-Mode firmware profile byte from [`crate::awcc`].
    #[inline]
    pub const fn profile_id(self) -> u8 {
        match self {
            Self::Balanced => PROFILE_USTT_BALANCED,
            Self::Performance => PROFILE_USTT_PERFORMANCE,
            Self::GMode => PROFILE_GMODE,
        }
    }

    /// Corresponding [`awcc::Kind`].
    #[inline]
    pub const fn kind(self) -> Kind {
        match self {
            Self::Balanced => Kind::Balanced,
            Self::Performance => Kind::Performance,
            Self::GMode => Kind::GMode,
        }
    }

    /// Resolve against a probed [`awcc::Inventory`], reusing [`awcc::for_profile`] for
    /// legacy/USTT compatibility and honoring `inv.has_gmode` for `0xAB`.
    pub fn resolve_for_inventory(self, inv: &Inventory) -> Option<u8> {
        match self {
            Self::Balanced => awcc::for_profile(Profile::Balanced, inv.profiles()),
            Self::Performance => awcc::for_profile(Profile::Performance, inv.profiles()),
            Self::GMode => {
                if inv.has_gmode {
                    Some(PROFILE_GMODE)
                } else {
                    awcc::for_profile(Profile::Performance, inv.profiles())
                }
            }
        }
    }

    #[inline]
    const fn step_up(self) -> Self {
        match self {
            Self::Balanced => Self::Performance,
            Self::Performance | Self::GMode => Self::GMode,
        }
    }
}

/// Output emitted on every [`AwccSomaGovernor::update`] tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwccDecision {
    pub tier: AwccTier,
    /// Firmware profile byte (`awcc::PROFILE_USTT_BALANCED`, `PROFILE_USTT_PERFORMANCE`, or `PROFILE_GMODE`).
    pub profile_id: u8,
    /// True if `tier` changed relative to the previous tick.
    pub changed: bool,
    /// True when thermal lockout / emergency step-down is active.
    pub thermal_throttled: bool,
    /// Mandatory minimum fan duty cycle (`25..=100%`) protecting the shared vapor chamber.
    pub fan_floor_pct: u8,
    /// `fan_floor_pct` mapped linearly to `awcc::set_boost` (`0..=255`).
    pub fan_boost_u8: u8,
}

/// Hysteresis-guarded AWCC thermal & profile governor for Alienware x17 R1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AwccSomaGovernor {
    current: AwccTier,
    cpu_emergency_mc: i32,
    gpu_emergency_mc: i32,
    hysteresis_mc: i32,
    cooldown_locked: bool,
    trips: u32,
}

impl Default for AwccSomaGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl AwccSomaGovernor {
    pub const fn new() -> Self {
        Self {
            current: AwccTier::Balanced,
            cpu_emergency_mc: CPU_EMERGENCY_MC,
            gpu_emergency_mc: GPU_EMERGENCY_MC,
            hysteresis_mc: DEFAULT_HYSTERESIS_MC,
            cooldown_locked: false,
            trips: 0,
        }
    }

    /// Construct with custom limits:
    /// - clamps `cpu_emergency_mc` / `gpu_emergency_mc` to `[MIN_EMERGENCY_MC, MAX_EMERGENCY_MC]`
    ///   (`50°C..=105°C`),
    /// - clamps `hysteresis_mc` to `[DEFAULT_HYSTERESIS_MC, min(cpu_em, gpu_em)]` so callers
    ///   cannot re-introduce flapping or set a recovery threshold below `0°C`.
    pub const fn with_limits(cpu_emergency_mc: i32, gpu_emergency_mc: i32, hysteresis_mc: i32) -> Self {
        let cpu_em = clamp_i32(cpu_emergency_mc, MIN_EMERGENCY_MC, MAX_EMERGENCY_MC);
        let gpu_em = clamp_i32(gpu_emergency_mc, MIN_EMERGENCY_MC, MAX_EMERGENCY_MC);
        let max_hyst = if cpu_em < gpu_em { cpu_em } else { gpu_em };
        let hyst = clamp_i32(hysteresis_mc, DEFAULT_HYSTERESIS_MC, max_hyst);
        Self {
            current: AwccTier::Balanced,
            cpu_emergency_mc: cpu_em,
            gpu_emergency_mc: gpu_em,
            hysteresis_mc: hyst,
            cooldown_locked: false,
            trips: 0,
        }
    }

    #[inline]
    pub const fn cpu_emergency_mc(&self) -> i32 {
        self.cpu_emergency_mc
    }

    #[inline]
    pub const fn gpu_emergency_mc(&self) -> i32 {
        self.gpu_emergency_mc
    }

    #[inline]
    pub const fn hysteresis_mc(&self) -> i32 {
        self.hysteresis_mc
    }

    #[inline]
    pub const fn current_tier(&self) -> AwccTier {
        self.current
    }

    #[inline]
    pub const fn is_cooldown_locked(&self) -> bool {
        self.cooldown_locked
    }

    #[inline]
    pub const fn thermal_trips(&self) -> u32 {
        self.trips
    }

    /// Step the governor state machine deterministically for `(sample, on_ac, workload_phase)`.
    pub fn update(
        &mut self,
        sample: ThermalSample,
        on_ac: bool,
        workload_phase: WorkloadPhase,
    ) -> AwccDecision {
        let prev = self.current;
        let cpu_temp_mc = sample.cpu_mc;
        let gpu_temp_mc = sample.gpu_mc;
        let sensor_fault = !is_plausible_mc(cpu_temp_mc) || !is_plausible_mc(gpu_temp_mc);
        let overheat =
            cpu_temp_mc >= self.cpu_emergency_mc || gpu_temp_mc >= self.gpu_emergency_mc;

        let cpu_recover_mc = self.cpu_emergency_mc.saturating_sub(self.hysteresis_mc);
        let gpu_recover_mc = self.gpu_emergency_mc.saturating_sub(self.hysteresis_mc);
        let cooled_down = !sensor_fault
            && cpu_temp_mc <= cpu_recover_mc
            && gpu_temp_mc <= gpu_recover_mc;

        if overheat || sensor_fault {
            if !self.cooldown_locked {
                self.trips = self.trips.saturating_add(1);
            }
            self.cooldown_locked = true;
            // Immediate step-down out of GMode/Performance to shed vapor-chamber heat load.
            self.current = AwccTier::Balanced;
        } else if self.cooldown_locked && cooled_down {
            self.cooldown_locked = false;
        }

        if !overheat && !sensor_fault {
            let desired = match workload_phase {
                WorkloadPhase::Idle | WorkloadPhase::Decode => AwccTier::Balanced,
                WorkloadPhase::Prefill => AwccTier::Performance,
                WorkloadPhase::Burst => {
                    if on_ac {
                        AwccTier::GMode
                    } else {
                        AwccTier::Performance
                    }
                }
            };

            if desired < self.current {
                // Stepping down is always immediate (including unplugging AC while in GMode).
                self.current = desired;
            } else if desired > self.current && !self.cooldown_locked {
                // Never step up while already inside the hysteresis band near emergency trip.
                if cooled_down {
                    let next = self.current.step_up();
                    self.current = if next == AwccTier::GMode && !on_ac {
                        AwccTier::Performance
                    } else {
                        next
                    };
                }
            } else if self.current == AwccTier::GMode && !on_ac {
                self.current = AwccTier::Performance;
            }
        }

        let effective_phase = if self.cooldown_locked {
            WorkloadPhase::Idle
        } else {
            workload_phase
        };
        let floor = fan_floor_with_limits(
            sample,
            effective_phase,
            self.cpu_emergency_mc,
            self.gpu_emergency_mc,
        );
        let boost = ((floor as u16).saturating_mul(255) / 100) as u8;
        AwccDecision {
            tier: self.current,
            profile_id: self.current.profile_id(),
            changed: self.current != prev,
            thermal_throttled: self.cooldown_locked,
            fan_floor_pct: floor,
            fan_boost_u8: boost,
        }
    }
}

/// Proactive fan floor safety curve (`25..=100%`) preventing the `98°C` balanced CPU trap.
///
/// Reaches `100%` at `92°C` CPU or `83°C` GPU (well ahead of the `95°C` / `85°C` emergency
/// step-down limits). Implausible sensor readings fail safe to `100%`.
pub const fn fan_floor_pct(sample: ThermalSample) -> u8 {
    if !is_plausible_mc(sample.cpu_mc) || !is_plausible_mc(sample.gpu_mc) {
        return 100;
    }
    let cpu_pct = lerp_curve(
        sample.cpu_mc,
        &[
            (50_000, 25),
            (70_000, 50),
            (85_000, 80),
            (92_000, 100),
        ],
    );
    let gpu_pct = lerp_curve(
        sample.gpu_mc,
        &[
            (45_000, 25),
            (65_000, 55),
            (78_000, 85),
            (83_000, 100),
        ],
    );
    if cpu_pct >= gpu_pct {
        cpu_pct
    } else {
        gpu_pct
    }
}

/// Pre-chill lookahead fan floor (`25..=100%`) for upcoming workload transitions.
///
/// Ahead of [`WorkloadPhase::Prefill`] or [`WorkloadPhase::Burst`], ramps fans by
/// `+15..=+20%` (clamped at `100%`) once either sensor enters within `10°C` of its
/// emergency trip limit (`85°C` CPU / `75°C` GPU for the default x17 R1 limits).
pub const fn fan_floor_with_lookahead(sample: ThermalSample, upcoming_phase: WorkloadPhase) -> u8 {
    fan_floor_with_limits(sample, upcoming_phase, CPU_EMERGENCY_MC, GPU_EMERGENCY_MC)
}

const fn fan_floor_with_limits(
    sample: ThermalSample,
    upcoming_phase: WorkloadPhase,
    cpu_emergency_mc: i32,
    gpu_emergency_mc: i32,
) -> u8 {
    let base = fan_floor_pct(sample);
    if !matches!(upcoming_phase, WorkloadPhase::Prefill | WorkloadPhase::Burst) {
        return base;
    }
    let cpu_margin = cpu_emergency_mc.saturating_sub(sample.cpu_mc);
    let gpu_margin = gpu_emergency_mc.saturating_sub(sample.gpu_mc);
    let min_margin = if cpu_margin < gpu_margin {
        cpu_margin
    } else {
        gpu_margin
    };
    if min_margin > PRECHILL_WINDOW_MC {
        return base;
    }
    let clamped_margin = if min_margin < 0 { 0 } else { min_margin };
    let progress = (PRECHILL_WINDOW_MC - clamped_margin) as i64;
    let span = (PRECHILL_BONUS_MAX_PCT - PRECHILL_BONUS_MIN_PCT) as i64;
    let bonus = (PRECHILL_BONUS_MIN_PCT as i64 + (span * progress) / PRECHILL_WINDOW_MC as i64) as u8;
    let ramped = base.saturating_add(bonus);
    if ramped > 100 { 100 } else { ramped }
}

#[inline]
const fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
const fn is_plausible_mc(temp_mc: i32) -> bool {
    temp_mc >= MIN_PLAUSIBLE_MC && temp_mc <= MAX_PLAUSIBLE_MC
}

/// Piecewise-linear integer curve evaluator (`i64` intermediates, overflow-free).
const fn lerp_curve(temp_mc: i32, pts: &[(i32, u8); 4]) -> u8 {
    if temp_mc <= pts[0].0 {
        return pts[0].1;
    }
    if temp_mc >= pts[3].0 {
        return pts[3].1;
    }
    let mut i = 0;
    while i < 3 {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[i + 1];
        if temp_mc <= x1 {
            let span = (x1 as i64) - (x0 as i64);
            if span <= 0 {
                return y1;
            }
            let pos = (temp_mc as i64) - (x0 as i64);
            let dy = (y1 as i64) - (y0 as i64);
            return ((y0 as i64) + (dy * pos) / span) as u8;
        }
        i += 1;
    }
    pts[3].1
}
