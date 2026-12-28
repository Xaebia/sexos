// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! AMD Strix Halo / Zen 5 (Family 1Ah, model 0x70, ASUS TUF A14) power & S0ix governor.
//!
//! Pure `#![no_std]` (`core` only) and `#![forbid(unsafe_code)]`. All invariant-bearing
//! structures keep fields private behind checked constructors and setters so invalid power
//! envelopes, inverted CPPC bounds, premature S0ix transitions, and out-of-bounds SMU
//! mailbox wire frames cannot be constructed.

#![forbid(unsafe_code)]

use crate::mailbox::{self, Layout, Regs};
use crate::pmc::{
    self, Info, Unsupported, MSG_GET_CONSTRAINTS, MSG_GET_VERSION, MSG_LOG_DRAM_ADDR_HI,
    MSG_LOG_DRAM_ADDR_LO, MSG_LOG_DUMP, MSG_LOG_RESET, MSG_LOG_START, MSG_OS_HINT, MSG_TEST,
};
use crate::pmf::{
    self, Limits, GET_FPPT, GET_SPL, GET_SPPT, SET_FPPT, SET_SPL, SET_SPPT, SET_SPPT_APU_ONLY,
    SET_STT_LIMIT_APU, SET_STT_LIMIT_HS2, SET_STT_MIN_LIMIT,
};

/// AMD Family 1Ah (Zen 5 / Strix Halo).
pub const STRIX_HALO_FAMILY: u8 = 0x1A;
/// CPU model 0x70 (Strix Halo, `Fam1ahM70` in [`crate::pmc`]).
pub const STRIX_HALO_MODEL: u8 = 0x70;
/// Root complex PCI device IDs hosting Strix Halo (`00:00.0`).
pub const STRIX_HALO_ROOT_IDS: [u16; 2] = [0x1507, 0x1122];

/// Maximum plausible package power limit in milliwatts (200 W, matching [`crate::pmf::Table::plausible`]).
pub const MAX_PACKAGE_POWER_MW: u32 = 200_000;
/// Maximum plausible skin temperature limit in milli-Celsius (65 °C).
pub const MAX_SKIN_TEMP_MC: u32 = 65_000;
/// Maximum plausible silicon Tctl limit in milli-Celsius (105 °C).
pub const MAX_TCTL_LIMIT_MC: u32 = 105_000;
/// Default minimum idle dwell before S0ixDeep entry on TUF A14 (10 ms).
pub const DEFAULT_MIN_IDLE_DWELL_US: u64 = 10_000;
/// AMD Zen 5 CPPC request MSR (`MSR_AMD_CPPC_REQ`).
pub const MSR_AMD_CPPC_REQ: u32 = 0xC001_02B3;

/// Errors returned by checked Strix Halo governor constructors, state transitions, and wire codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrixHaloError {
    UnsupportedFamily { family: u8 },
    UnsupportedModel { model: u8 },
    UnsupportedRootComplex { device_id: u16 },
    ZeroPowerLimit,
    PowerCeilingExceeded { fppt_mw: u32, max_mw: u32 },
    InvalidPowerOrdering { spl_mw: u32, sppt_mw: u32, fppt_mw: u32 },
    ZeroThermalLimit,
    SkinTempExceedsLimit { skin_mc: u32, max_mc: u32 },
    TctlExceedsLimit { tctl_mc: u32, max_mc: u32 },
    SkinExceedsTctl { skin_mc: u32, tctl_mc: u32 },
    ZeroHighestPerf,
    InvalidCppcOrdering { min: u8, desired: u8, max: u8, highest: u8 },
    InvalidDwellThreshold,
    InvalidTransition { from: S0ixState, to: S0ixState },
    PcieBlockerActive { mask: u32 },
    UsbBlockerActive { mask: u32 },
    InsufficientIdleDwell { observed_us: u64, required_us: u64 },
    Lps0HintNotSent,
    Lps0HintAlreadySent,
    Lps0HintStillActive,
    InvalidMailboxDomain { raw: u32 },
    OpcodeOutOfRange { raw: u32 },
    UnsupportedOpcode { domain: MailboxDomain, opcode: u8 },
    ParamOutOfBounds { domain: MailboxDomain, opcode: u8, param: u32 },
    MailboxIo(mailbox::Error),
}

/// Verified Strix Halo / Family 1Ah silicon identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrixHaloIdentity {
    family: u8,
    model: u8,
    stepping: u8,
    root_device_id: u16,
}

impl StrixHaloIdentity {
    /// Constructs a verified Strix Halo silicon identity (`Family 1Ah`, `model 0x70`,
    /// root complex `0x1507` or `0x1122`).
    pub fn new(
        family: u8,
        model: u8,
        stepping: u8,
        root_device_id: u16,
    ) -> Result<Self, StrixHaloError> {
        if family != STRIX_HALO_FAMILY {
            return Err(StrixHaloError::UnsupportedFamily { family });
        }
        if model != STRIX_HALO_MODEL {
            return Err(StrixHaloError::UnsupportedModel { model });
        }
        if !STRIX_HALO_ROOT_IDS.contains(&root_device_id) {
            return Err(StrixHaloError::UnsupportedRootComplex { device_id: root_device_id });
        }
        Ok(Self { family, model, stepping, root_device_id })
    }

    /// Default ASUS TUF A14 Strix Halo identity (`0x1A` / `0x70`, root `0x1507`).
    pub const fn tuf_a14_default() -> Self {
        Self {
            family: STRIX_HALO_FAMILY,
            model: STRIX_HALO_MODEL,
            stepping: 0,
            root_device_id: STRIX_HALO_ROOT_IDS[0],
        }
    }

    pub const fn family(&self) -> u8 {
        self.family
    }

    pub const fn model(&self) -> u8 {
        self.model
    }

    pub const fn stepping(&self) -> u8 {
        self.stepping
    }

    pub const fn root_device_id(&self) -> u16 {
        self.root_device_id
    }

    /// Resolves the [`crate::pmc::Info`] table for this silicon identity.
    pub fn pmc_info(&self) -> Result<Info, Unsupported> {
        pmc::identify(self.root_device_id, self.model)
    }

    /// Resolves the [`crate::pmf`] SMU mailbox layout for this root complex.
    pub fn pmf_mailbox(&self) -> Option<Layout> {
        pmf::mailbox_for(self.root_device_id)
    }
}

/// Power/acoustic slider profiles for Strix Halo laptops (TUF A14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrixHaloProfile {
    Silent,
    Balanced,
    Performance,
    BatterySaver,
}

impl StrixHaloProfile {
    /// Returns the validated default power/thermal envelope for this profile and power source.
    pub const fn envelope(self, on_ac: bool) -> StrixHaloEnvelope {
        StrixHaloEnvelope::for_profile(self, on_ac)
    }

    /// Maps this profile to the closest [`crate::pmf::Slider`] position.
    pub const fn pmf_slider(self) -> pmf::Slider {
        match self {
            StrixHaloProfile::Performance => pmf::Slider::Performance,
            StrixHaloProfile::Balanced => pmf::Slider::Balanced,
            StrixHaloProfile::Silent | StrixHaloProfile::BatterySaver => pmf::Slider::PowerSaver,
        }
    }
}

/// Invariant-enforced power and thermal envelope for Strix Halo.
///
/// Guarantees:
/// - `0 < spl_mw <= sppt_mw <= fppt_mw <= MAX_PACKAGE_POWER_MW`
/// - `0 < skin_temp_limit_mc <= tctl_limit_mc <= MAX_TCTL_LIMIT_MC`
/// - `skin_temp_limit_mc <= MAX_SKIN_TEMP_MC`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrixHaloEnvelope {
    profile: StrixHaloProfile,
    spl_mw: u32,
    sppt_mw: u32,
    fppt_mw: u32,
    skin_temp_limit_mc: u32,
    tctl_limit_mc: u32,
}

impl StrixHaloEnvelope {
    /// Validates and constructs a [`StrixHaloEnvelope`].
    pub fn new(
        profile: StrixHaloProfile,
        spl_mw: u32,
        sppt_mw: u32,
        fppt_mw: u32,
        skin_temp_limit_mc: u32,
        tctl_limit_mc: u32,
    ) -> Result<Self, StrixHaloError> {
        validate_power_limits(spl_mw, sppt_mw, fppt_mw)?;
        validate_thermal_limits(skin_temp_limit_mc, tctl_limit_mc)?;
        Ok(Self {
            profile,
            spl_mw,
            sppt_mw,
            fppt_mw,
            skin_temp_limit_mc,
            tctl_limit_mc,
        })
    }

    /// Returns the tuned TUF A14 Strix Halo preset envelope for `profile` and `on_ac`.
    pub const fn for_profile(profile: StrixHaloProfile, on_ac: bool) -> Self {
        match (profile, on_ac) {
            (StrixHaloProfile::Performance, true) => Self {
                profile,
                spl_mw: 70_000,
                sppt_mw: 85_000,
                fppt_mw: 100_000,
                skin_temp_limit_mc: 50_000,
                tctl_limit_mc: 95_000,
            },
            (StrixHaloProfile::Performance, false) => Self {
                profile,
                spl_mw: 45_000,
                sppt_mw: 55_000,
                fppt_mw: 65_000,
                skin_temp_limit_mc: 46_000,
                tctl_limit_mc: 88_000,
            },
            (StrixHaloProfile::Balanced, true) => Self {
                profile,
                spl_mw: 55_000,
                sppt_mw: 65_000,
                fppt_mw: 75_000,
                skin_temp_limit_mc: 47_000,
                tctl_limit_mc: 90_000,
            },
            (StrixHaloProfile::Balanced, false) => Self {
                profile,
                spl_mw: 35_000,
                sppt_mw: 42_000,
                fppt_mw: 50_000,
                skin_temp_limit_mc: 44_000,
                tctl_limit_mc: 85_000,
            },
            (StrixHaloProfile::Silent, true) => Self {
                profile,
                spl_mw: 35_000,
                sppt_mw: 45_000,
                fppt_mw: 55_000,
                skin_temp_limit_mc: 43_000,
                tctl_limit_mc: 80_000,
            },
            (StrixHaloProfile::Silent, false) => Self {
                profile,
                spl_mw: 25_000,
                sppt_mw: 30_000,
                fppt_mw: 35_000,
                skin_temp_limit_mc: 42_000,
                tctl_limit_mc: 78_000,
            },
            (StrixHaloProfile::BatterySaver, true) => Self {
                profile,
                spl_mw: 25_000,
                sppt_mw: 30_000,
                fppt_mw: 35_000,
                skin_temp_limit_mc: 42_000,
                tctl_limit_mc: 78_000,
            },
            (StrixHaloProfile::BatterySaver, false) => Self {
                profile,
                spl_mw: 15_000,
                sppt_mw: 20_000,
                fppt_mw: 25_000,
                skin_temp_limit_mc: 40_000,
                tctl_limit_mc: 75_000,
            },
        }
    }

    /// Checked update of `(spl_mw, sppt_mw, fppt_mw)`.
    pub fn set_power_limits(
        &mut self,
        spl_mw: u32,
        sppt_mw: u32,
        fppt_mw: u32,
    ) -> Result<(), StrixHaloError> {
        validate_power_limits(spl_mw, sppt_mw, fppt_mw)?;
        self.spl_mw = spl_mw;
        self.sppt_mw = sppt_mw;
        self.fppt_mw = fppt_mw;
        Ok(())
    }

    /// Checked update of `(skin_temp_limit_mc, tctl_limit_mc)`.
    pub fn set_thermal_limits(
        &mut self,
        skin_temp_limit_mc: u32,
        tctl_limit_mc: u32,
    ) -> Result<(), StrixHaloError> {
        validate_thermal_limits(skin_temp_limit_mc, tctl_limit_mc)?;
        self.skin_temp_limit_mc = skin_temp_limit_mc;
        self.tctl_limit_mc = tctl_limit_mc;
        Ok(())
    }

    pub const fn profile(&self) -> StrixHaloProfile {
        self.profile
    }

    pub const fn spl_mw(&self) -> u32 {
        self.spl_mw
    }

    pub const fn sppt_mw(&self) -> u32 {
        self.sppt_mw
    }

    pub const fn fppt_mw(&self) -> u32 {
        self.fppt_mw
    }

    pub const fn skin_temp_limit_mc(&self) -> u32 {
        self.skin_temp_limit_mc
    }

    pub const fn tctl_limit_mc(&self) -> u32 {
        self.tctl_limit_mc
    }

    /// Computes remaining thermal headroom in milli-Celsius as
    /// `min(tctl_limit_mc - tctl_mc, skin_temp_limit_mc - skin_temp_mc)`.
    pub fn headroom_mc(&self, tctl_mc: u32, skin_temp_mc: u32) -> i32 {
        let tctl_diff = (self.tctl_limit_mc as i64) - (tctl_mc as i64);
        let skin_diff = (self.skin_temp_limit_mc as i64) - (skin_temp_mc as i64);
        let min_diff = if tctl_diff < skin_diff { tctl_diff } else { skin_diff };
        min_diff.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }

    /// Converts this envelope into a [`crate::pmf::Limits`] row for SMU submission.
    pub fn to_pmf_limits(&self, fan_id: u32) -> Limits {
        let skin_c = (self.skin_temp_limit_mc / 1000).clamp(1, u8::MAX as u32) as u8;
        let hs2_c = skin_c.saturating_sub(2).max(1);
        let apu_only = ((self.spl_mw as u64 * 85) / 100).max(1) as u32;
        let stt_min = ((self.spl_mw as u64 * 50) / 100).max(1) as u32;
        Limits {
            fppt: self.fppt_mw,
            sppt: self.sppt_mw,
            sppt_apu_only: apu_only.min(self.sppt_mw),
            spl: self.spl_mw,
            stt_min,
            skin_apu: skin_c,
            skin_hs2: hs2_c,
            fan_id,
        }
    }

    /// Builds the 6 wire-safe PMF [`SmuMailboxReq`] commands applying this envelope.
    pub fn to_smu_requests(&self) -> Result<[SmuMailboxReq; 6], StrixHaloError> {
        let limits = self.to_pmf_limits(0);
        Ok([
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_SPL, limits.spl)?,
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_SPPT, limits.sppt)?,
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_FPPT, limits.fppt)?,
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_SPPT_APU_ONLY, limits.sppt_apu_only)?,
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_STT_LIMIT_APU, pmf::q88(limits.skin_apu))?,
            SmuMailboxReq::new(MailboxDomain::Pmf, SET_STT_LIMIT_HS2, pmf::q88(limits.skin_hs2))?,
        ])
    }
}

fn validate_power_limits(spl_mw: u32, sppt_mw: u32, fppt_mw: u32) -> Result<(), StrixHaloError> {
    if spl_mw == 0 || sppt_mw == 0 || fppt_mw == 0 {
        return Err(StrixHaloError::ZeroPowerLimit);
    }
    if fppt_mw > MAX_PACKAGE_POWER_MW {
        return Err(StrixHaloError::PowerCeilingExceeded {
            fppt_mw,
            max_mw: MAX_PACKAGE_POWER_MW,
        });
    }
    if !(spl_mw <= sppt_mw && sppt_mw <= fppt_mw) {
        return Err(StrixHaloError::InvalidPowerOrdering {
            spl_mw,
            sppt_mw,
            fppt_mw,
        });
    }
    Ok(())
}

fn validate_thermal_limits(
    skin_temp_limit_mc: u32,
    tctl_limit_mc: u32,
) -> Result<(), StrixHaloError> {
    if skin_temp_limit_mc == 0 || tctl_limit_mc == 0 {
        return Err(StrixHaloError::ZeroThermalLimit);
    }
    if skin_temp_limit_mc > MAX_SKIN_TEMP_MC {
        return Err(StrixHaloError::SkinTempExceedsLimit {
            skin_mc: skin_temp_limit_mc,
            max_mc: MAX_SKIN_TEMP_MC,
        });
    }
    if tctl_limit_mc > MAX_TCTL_LIMIT_MC {
        return Err(StrixHaloError::TctlExceedsLimit {
            tctl_mc: tctl_limit_mc,
            max_mc: MAX_TCTL_LIMIT_MC,
        });
    }
    if skin_temp_limit_mc > tctl_limit_mc {
        return Err(StrixHaloError::SkinExceedsTctl {
            skin_mc: skin_temp_limit_mc,
            tctl_mc: tctl_limit_mc,
        });
    }
    Ok(())
}

/// Invariant-enforced CPPC performance target (`min_perf <= desired_perf <= max_perf <= highest_perf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CppcTarget {
    min_perf: u8,
    desired_perf: u8,
    max_perf: u8,
    highest_perf: u8,
    epp: u8,
}

impl CppcTarget {
    /// Constructs a [`CppcTarget`] with balanced default EPP (`0x80`), checking
    /// `highest_perf > 0` and `min_perf <= desired_perf <= max_perf <= highest_perf`.
    pub fn new(
        min_perf: u8,
        desired_perf: u8,
        max_perf: u8,
        highest_perf: u8,
    ) -> Result<Self, StrixHaloError> {
        Self::with_epp(min_perf, desired_perf, max_perf, highest_perf, 0x80)
    }

    /// Constructs a [`CppcTarget`] with explicit Energy Performance Preference (`epp`).
    pub fn with_epp(
        min_perf: u8,
        desired_perf: u8,
        max_perf: u8,
        highest_perf: u8,
        epp: u8,
    ) -> Result<Self, StrixHaloError> {
        if highest_perf == 0 {
            return Err(StrixHaloError::ZeroHighestPerf);
        }
        if !(min_perf <= desired_perf && desired_perf <= max_perf && max_perf <= highest_perf) {
            return Err(StrixHaloError::InvalidCppcOrdering {
                min: min_perf,
                desired: desired_perf,
                max: max_perf,
                highest: highest_perf,
            });
        }
        Ok(Self {
            min_perf,
            desired_perf,
            max_perf,
            highest_perf,
            epp,
        })
    }

    /// Updates `desired_perf` while preserving `min_perf <= desired_perf <= max_perf`.
    pub fn set_desired_perf(&mut self, desired_perf: u8) -> Result<(), StrixHaloError> {
        if !(self.min_perf <= desired_perf && desired_perf <= self.max_perf) {
            return Err(StrixHaloError::InvalidCppcOrdering {
                min: self.min_perf,
                desired: desired_perf,
                max: self.max_perf,
                highest: self.highest_perf,
            });
        }
        self.desired_perf = desired_perf;
        Ok(())
    }

    /// Updates `(min_perf, desired_perf, max_perf)` atomically against `highest_perf`.
    pub fn set_bounds(
        &mut self,
        min_perf: u8,
        desired_perf: u8,
        max_perf: u8,
    ) -> Result<(), StrixHaloError> {
        if !(min_perf <= desired_perf && desired_perf <= max_perf && max_perf <= self.highest_perf)
        {
            return Err(StrixHaloError::InvalidCppcOrdering {
                min: min_perf,
                desired: desired_perf,
                max: max_perf,
                highest: self.highest_perf,
            });
        }
        self.min_perf = min_perf;
        self.desired_perf = desired_perf;
        self.max_perf = max_perf;
        Ok(())
    }

    pub fn set_epp(&mut self, epp: u8) {
        self.epp = epp;
    }

    pub const fn min_perf(&self) -> u8 {
        self.min_perf
    }

    pub const fn desired_perf(&self) -> u8 {
        self.desired_perf
    }

    pub const fn max_perf(&self) -> u8 {
        self.max_perf
    }

    pub const fn highest_perf(&self) -> u8 {
        self.highest_perf
    }

    pub const fn epp(&self) -> u8 {
        self.epp
    }

    /// Encodes the target in AMD `MSR_AMD_CPPC_REQ` (`0xC001_02B3`) bit layout:
    /// bits `7:0` = `max_perf`, `15:8` = `min_perf`, `23:16` = `desired_perf`,
    /// `31:24` = `epp`, `63:32` = `0` (`highest_perf` lives in `MSR_AMD_CPPC_CAP1`).
    pub const fn to_msr_cppc_req(&self) -> u64 {
        (self.max_perf as u64)
            | ((self.min_perf as u64) << 8)
            | ((self.desired_perf as u64) << 16)
            | ((self.epp as u64) << 24)
    }
}

/// Inputs to the deterministic performance-per-watt CPPC selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CppcGovernorInput {
    /// Aggregate core/CCX utilization in percent (`0..=100`; values >100 clamp to 100).
    pub utilization_pct: u8,
    /// Remaining thermal headroom in milli-Celsius (<=0 triggers active throttling).
    pub thermal_headroom_mc: i32,
    pub on_ac: bool,
    pub profile: StrixHaloProfile,
    pub min_perf: u8,
    pub highest_perf: u8,
}

/// Deterministic performance-per-watt selector for Zen 5 / Strix Halo CPPC.
///
/// Computes `max_perf` from `(profile, on_ac, thermal_headroom_mc)` and maps
/// `utilization_pct` monotonically along a profile-tuned perf/watt curve into
/// `[min_perf, max_perf]`.
pub fn select_cppc_target(input: CppcGovernorInput) -> Result<CppcTarget, StrixHaloError> {
    if input.highest_perf == 0 {
        return Err(StrixHaloError::ZeroHighestPerf);
    }
    if input.min_perf > input.highest_perf {
        return Err(StrixHaloError::InvalidCppcOrdering {
            min: input.min_perf,
            desired: input.min_perf,
            max: input.min_perf,
            highest: input.highest_perf,
        });
    }

    let profile_permille: u64 = match (input.profile, input.on_ac) {
        (StrixHaloProfile::Performance, true) => 1_000,
        (StrixHaloProfile::Performance, false) => 780,
        (StrixHaloProfile::Balanced, true) => 860,
        (StrixHaloProfile::Balanced, false) => 650,
        (StrixHaloProfile::Silent, true) => 700,
        (StrixHaloProfile::Silent, false) => 520,
        (StrixHaloProfile::BatterySaver, true) => 550,
        (StrixHaloProfile::BatterySaver, false) => 400,
    };

    // Thermal headroom ramp: >= 15°C -> 100%, 0..15°C -> 25%..100%, -5..0°C -> 0%..25%, <= -5°C -> 0%.
    let thermal_permille: u64 = if input.thermal_headroom_mc >= 15_000 {
        1_000
    } else if input.thermal_headroom_mc >= 0 {
        250 + ((input.thermal_headroom_mc as u64) * 750) / 15_000
    } else if input.thermal_headroom_mc > -5_000 {
        (((input.thermal_headroom_mc + 5_000) as u64) * 250) / 5_000
    } else {
        0
    };

    let full_span = (input.highest_perf - input.min_perf) as u64;
    let profile_span = (full_span * profile_permille) / 1_000;
    let throttled_span = (profile_span * thermal_permille) / 1_000;
    let max_perf = input.min_perf + (throttled_span as u8);

    let util = input.utilization_pct.min(100) as u64;
    // Piecewise-linear perf/watt curve: keeps Balanced/Silent/BatterySaver near the Zen 5
    // efficiency knee at moderate utilization while still reaching `max_perf` at 100%.
    let eff_permille: u64 = match (input.profile, input.on_ac) {
        (StrixHaloProfile::Performance, true) => util * 10,
        (StrixHaloProfile::Balanced, _) | (StrixHaloProfile::Performance, false) => {
            if util <= 60 {
                util * 8
            } else {
                480 + (util - 60) * 13
            }
        }
        (StrixHaloProfile::Silent, _) | (StrixHaloProfile::BatterySaver, _) => {
            if util <= 70 {
                util * 7
            } else {
                490 + (util - 70) * 17
            }
        }
    };

    let desired_span = (throttled_span * eff_permille) / 1_000;
    let desired_perf = input.min_perf + (desired_span as u8);

    let epp = match (input.profile, input.on_ac) {
        (StrixHaloProfile::Performance, true) => 0x10,
        (StrixHaloProfile::Performance, false) => 0x40,
        (StrixHaloProfile::Balanced, true) => 0x60,
        (StrixHaloProfile::Balanced, false) => 0x80,
        (StrixHaloProfile::Silent, true) => 0xA0,
        (StrixHaloProfile::Silent, false) => 0xC0,
        (StrixHaloProfile::BatterySaver, true) => 0xD0,
        (StrixHaloProfile::BatterySaver, false) => 0xEE,
    };

    CppcTarget::with_epp(input.min_perf, desired_perf, max_perf, input.highest_perf, epp)
}

/// States of the Strix Halo S0ix entry/exit gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S0ixState {
    Active,
    DisplayOff,
    LowPowerIdle,
    S0ixDeep,
    Resuming,
}

/// S0ix entry/exit gate enforcing PCIe/USB blocker clearance, minimum idle dwell residency,
/// SMU LPS0 hint sequencing, and overflow-safe (`saturating_add`) residency accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrixS0ixGate {
    state: S0ixState,
    min_idle_dwell_us: u64,
    idle_dwell_us: u64,
    pcie_blockers: u32,
    usb_blockers: u32,
    lps0_hint_asserted: bool,
    display_off_residency_us: u64,
    low_power_idle_residency_us: u64,
    s0ix_deep_residency_us: u64,
    s0ix_entry_count: u64,
    s0ix_abort_count: u64,
}

impl StrixS0ixGate {
    /// Creates a new S0ix gate in [`S0ixState::Active`] with a non-zero minimum dwell threshold.
    pub fn new(min_idle_dwell_us: u64) -> Result<Self, StrixHaloError> {
        if min_idle_dwell_us == 0 {
            return Err(StrixHaloError::InvalidDwellThreshold);
        }
        Ok(Self {
            state: S0ixState::Active,
            min_idle_dwell_us,
            idle_dwell_us: 0,
            pcie_blockers: 0,
            usb_blockers: 0,
            lps0_hint_asserted: false,
            display_off_residency_us: 0,
            low_power_idle_residency_us: 0,
            s0ix_deep_residency_us: 0,
            s0ix_entry_count: 0,
            s0ix_abort_count: 0,
        })
    }

    /// Default gate tuned for ASUS TUF A14 (`10_000` µs minimum idle dwell).
    pub const fn tuf_a14_default() -> Self {
        Self {
            state: S0ixState::Active,
            min_idle_dwell_us: DEFAULT_MIN_IDLE_DWELL_US,
            idle_dwell_us: 0,
            pcie_blockers: 0,
            usb_blockers: 0,
            lps0_hint_asserted: false,
            display_off_residency_us: 0,
            low_power_idle_residency_us: 0,
            s0ix_deep_residency_us: 0,
            s0ix_entry_count: 0,
            s0ix_abort_count: 0,
        }
    }

    /// Updates the minimum required idle dwell threshold (must be non-zero).
    pub fn set_min_idle_dwell_us(&mut self, min_idle_dwell_us: u64) -> Result<(), StrixHaloError> {
        if min_idle_dwell_us == 0 {
            return Err(StrixHaloError::InvalidDwellThreshold);
        }
        self.min_idle_dwell_us = min_idle_dwell_us;
        Ok(())
    }

    pub fn set_pcie_blockers(&mut self, mask: u32) {
        self.pcie_blockers = mask;
    }

    pub fn set_usb_blockers(&mut self, mask: u32) {
        self.usb_blockers = mask;
    }

    pub const fn state(&self) -> S0ixState {
        self.state
    }

    pub const fn min_idle_dwell_us(&self) -> u64 {
        self.min_idle_dwell_us
    }

    pub const fn idle_dwell_us(&self) -> u64 {
        self.idle_dwell_us
    }

    pub const fn pcie_blockers(&self) -> u32 {
        self.pcie_blockers
    }

    pub const fn usb_blockers(&self) -> u32 {
        self.usb_blockers
    }

    pub const fn has_active_blockers(&self) -> bool {
        self.pcie_blockers != 0 || self.usb_blockers != 0
    }

    pub const fn lps0_hint_asserted(&self) -> bool {
        self.lps0_hint_asserted
    }

    pub const fn display_off_residency_us(&self) -> u64 {
        self.display_off_residency_us
    }

    pub const fn low_power_idle_residency_us(&self) -> u64 {
        self.low_power_idle_residency_us
    }

    pub const fn s0ix_deep_residency_us(&self) -> u64 {
        self.s0ix_deep_residency_us
    }

    pub const fn total_low_power_residency_us(&self) -> u64 {
        self.display_off_residency_us
            .saturating_add(self.low_power_idle_residency_us)
            .saturating_add(self.s0ix_deep_residency_us)
    }

    pub const fn s0ix_entry_count(&self) -> u64 {
        self.s0ix_entry_count
    }

    pub const fn s0ix_abort_count(&self) -> u64 {
        self.s0ix_abort_count
    }

    /// Transitions `Active -> DisplayOff`.
    pub fn enter_display_off(&mut self) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::Active {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::DisplayOff,
            });
        }
        self.idle_dwell_us = 0;
        self.state = S0ixState::DisplayOff;
        Ok(())
    }

    /// Accounts display-off dwell microseconds while in [`S0ixState::DisplayOff`].
    pub fn record_display_off_dwell(&mut self, delta_us: u64) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::DisplayOff {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::DisplayOff,
            });
        }
        self.display_off_residency_us = self.display_off_residency_us.saturating_add(delta_us);
        Ok(())
    }

    /// Transitions `DisplayOff -> LowPowerIdle`.
    pub fn enter_low_power_idle(&mut self) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::DisplayOff {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::LowPowerIdle,
            });
        }
        self.idle_dwell_us = 0;
        self.state = S0ixState::LowPowerIdle;
        Ok(())
    }

    /// Accounts idle dwell residency while in [`S0ixState::LowPowerIdle`].
    pub fn record_idle_dwell(&mut self, delta_us: u64) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::LowPowerIdle {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::LowPowerIdle,
            });
        }
        self.idle_dwell_us = self.idle_dwell_us.saturating_add(delta_us);
        self.low_power_idle_residency_us =
            self.low_power_idle_residency_us.saturating_add(delta_us);
        Ok(())
    }

    /// Marks the SMU LPS0 entry OS hint (`1`) as sent while in [`S0ixState::LowPowerIdle`].
    pub fn send_lps0_enter_hint(&mut self) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::LowPowerIdle {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::S0ixDeep,
            });
        }
        if self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintAlreadySent);
        }
        self.lps0_hint_asserted = true;
        Ok(())
    }

    /// Sends the SMU LPS0 entry OS hint (`1`) through `regs` and marks the hint active.
    pub fn send_lps0_enter_hint_smu(
        &mut self,
        regs: &mut impl Regs,
        layout: &Layout,
    ) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::LowPowerIdle {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::S0ixDeep,
            });
        }
        if self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintAlreadySent);
        }
        let req = SmuMailboxReq::pmc_os_hint(true);
        req.send(regs, layout)?;
        self.lps0_hint_asserted = true;
        Ok(())
    }

    /// Transitions `LowPowerIdle -> S0ixDeep` after enforcing every S0ix entry precondition:
    /// zero PCIe blockers, zero USB blockers, minimum idle dwell met, and LPS0 entry hint sent.
    pub fn enter_s0ix_deep(&mut self) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::LowPowerIdle {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::S0ixDeep,
            });
        }
        if self.pcie_blockers != 0 {
            return Err(StrixHaloError::PcieBlockerActive {
                mask: self.pcie_blockers,
            });
        }
        if self.usb_blockers != 0 {
            return Err(StrixHaloError::UsbBlockerActive {
                mask: self.usb_blockers,
            });
        }
        if self.idle_dwell_us < self.min_idle_dwell_us {
            return Err(StrixHaloError::InsufficientIdleDwell {
                observed_us: self.idle_dwell_us,
                required_us: self.min_idle_dwell_us,
            });
        }
        if !self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintNotSent);
        }
        self.state = S0ixState::S0ixDeep;
        self.s0ix_entry_count = self.s0ix_entry_count.saturating_add(1);
        Ok(())
    }

    /// Transitions `S0ixDeep -> Resuming` and records `deep_sleep_us` without `u64` overflow.
    pub fn wake_to_resuming(&mut self, deep_sleep_us: u64) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::S0ixDeep {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::Resuming,
            });
        }
        self.s0ix_deep_residency_us = self.s0ix_deep_residency_us.saturating_add(deep_sleep_us);
        self.idle_dwell_us = 0;
        self.state = S0ixState::Resuming;
        Ok(())
    }

    /// Clears the SMU LPS0 OS hint (`0`) while in [`S0ixState::Resuming`] or aborting from
    /// [`S0ixState::LowPowerIdle`].
    pub fn send_lps0_exit_hint(&mut self) -> Result<(), StrixHaloError> {
        if !matches!(self.state, S0ixState::Resuming | S0ixState::LowPowerIdle) {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::Active,
            });
        }
        if !self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintNotSent);
        }
        self.lps0_hint_asserted = false;
        Ok(())
    }

    /// Sends the SMU LPS0 exit OS hint (`0`) through `regs` and clears the hint flag.
    pub fn send_lps0_exit_hint_smu(
        &mut self,
        regs: &mut impl Regs,
        layout: &Layout,
    ) -> Result<(), StrixHaloError> {
        if !matches!(self.state, S0ixState::Resuming | S0ixState::LowPowerIdle) {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::Active,
            });
        }
        if !self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintNotSent);
        }
        let req = SmuMailboxReq::pmc_os_hint(false);
        req.send(regs, layout)?;
        self.lps0_hint_asserted = false;
        Ok(())
    }

    /// Transitions `Resuming -> Active` once the LPS0 exit hint has been cleared.
    pub fn finish_resume(&mut self) -> Result<(), StrixHaloError> {
        if self.state != S0ixState::Resuming {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::Active,
            });
        }
        if self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintStillActive);
        }
        self.state = S0ixState::Active;
        Ok(())
    }

    /// Aborts idle entry from `DisplayOff` or `LowPowerIdle` back to `Active`
    /// (requires any asserted LPS0 hint to be cleared first).
    pub fn abort_to_active(&mut self) -> Result<(), StrixHaloError> {
        if !matches!(self.state, S0ixState::DisplayOff | S0ixState::LowPowerIdle) {
            return Err(StrixHaloError::InvalidTransition {
                from: self.state,
                to: S0ixState::Active,
            });
        }
        if self.lps0_hint_asserted {
            return Err(StrixHaloError::Lps0HintStillActive);
        }
        self.idle_dwell_us = 0;
        self.s0ix_abort_count = self.s0ix_abort_count.saturating_add(1);
        self.state = S0ixState::Active;
        Ok(())
    }
}

/// Target SMU mailbox domain for a wire-encoded command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MailboxDomain {
    Pmc = 0,
    Pmf = 1,
}

impl MailboxDomain {
    fn from_u32(raw: u32) -> Result<Self, StrixHaloError> {
        match raw {
            0 => Ok(MailboxDomain::Pmc),
            1 => Ok(MailboxDomain::Pmf),
            _ => Err(StrixHaloError::InvalidMailboxDomain { raw }),
        }
    }
}

/// Wire-safe SMU mailbox command request with checked opcode and parameter bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmuMailboxReq {
    domain: MailboxDomain,
    opcode: u8,
    param: u32,
}

impl SmuMailboxReq {
    /// Validates and constructs an SMU mailbox request for `(domain, opcode, param)`.
    pub fn new(domain: MailboxDomain, opcode: u8, param: u32) -> Result<Self, StrixHaloError> {
        validate_smu_command(domain, opcode, param)?;
        Ok(Self { domain, opcode, param })
    }

    /// Constructs a PMC `MSG_OS_HINT` request (`1` = enter S0i3, `0` = exit).
    pub const fn pmc_os_hint(enter: bool) -> Self {
        Self {
            domain: MailboxDomain::Pmc,
            opcode: MSG_OS_HINT,
            param: if enter { 1 } else { 0 },
        }
    }

    /// Constructs a PMF `SET_SPL` request (`1..=MAX_PACKAGE_POWER_MW`).
    pub fn pmf_set_spl(mw: u32) -> Result<Self, StrixHaloError> {
        Self::new(MailboxDomain::Pmf, SET_SPL, mw)
    }

    /// Constructs a PMF `SET_SPPT` request (`1..=MAX_PACKAGE_POWER_MW`).
    pub fn pmf_set_sppt(mw: u32) -> Result<Self, StrixHaloError> {
        Self::new(MailboxDomain::Pmf, SET_SPPT, mw)
    }

    /// Constructs a PMF `SET_FPPT` request (`1..=MAX_PACKAGE_POWER_MW`).
    pub fn pmf_set_fppt(mw: u32) -> Result<Self, StrixHaloError> {
        Self::new(MailboxDomain::Pmf, SET_FPPT, mw)
    }

    /// Constructs a PMF `SET_STT_LIMIT_APU` request from milli-Celsius (`1..=MAX_TCTL_LIMIT_MC`).
    pub fn pmf_set_stt_apu_mc(temp_mc: u32) -> Result<Self, StrixHaloError> {
        if temp_mc == 0 || temp_mc > MAX_TCTL_LIMIT_MC {
            return Err(StrixHaloError::ParamOutOfBounds {
                domain: MailboxDomain::Pmf,
                opcode: SET_STT_LIMIT_APU,
                param: temp_mc,
            });
        }
        let degrees = (temp_mc / 1000).max(1) as u8;
        Self::new(MailboxDomain::Pmf, SET_STT_LIMIT_APU, pmf::q88(degrees))
    }

    pub const fn domain(&self) -> MailboxDomain {
        self.domain
    }

    pub const fn opcode(&self) -> u8 {
        self.opcode
    }

    pub const fn param(&self) -> u32 {
        self.param
    }

    /// Whether this command reads a return value back from the SMU argument register.
    pub const fn expects_reply(&self) -> bool {
        match self.domain {
            MailboxDomain::Pmc => matches!(
                self.opcode,
                MSG_GET_VERSION | MSG_LOG_DRAM_ADDR_HI | MSG_LOG_DRAM_ADDR_LO | MSG_GET_CONSTRAINTS
            ),
            MailboxDomain::Pmf => matches!(self.opcode, GET_SPL | GET_SPPT | GET_FPPT),
        }
    }

    /// Encodes `[domain, opcode, param]` as 3 little-endian 32-bit wire words.
    pub const fn to_le_words(&self) -> [u32; 3] {
        [
            (self.domain as u32).to_le(),
            (self.opcode as u32).to_le(),
            self.param.to_le(),
        ]
    }

    /// Decodes and validates 3 little-endian 32-bit wire words `[domain, opcode, param]`.
    pub fn from_le_words(words: [u32; 3]) -> Result<Self, StrixHaloError> {
        let domain = MailboxDomain::from_u32(u32::from_le(words[0]))?;
        let raw_opcode = u32::from_le(words[1]);
        if raw_opcode > u8::MAX as u32 {
            return Err(StrixHaloError::OpcodeOutOfRange { raw: raw_opcode });
        }
        let param = u32::from_le(words[2]);
        Self::new(domain, raw_opcode as u8, param)
    }

    /// Encodes `[domain, opcode, param]` as a 12-byte little-endian wire buffer.
    pub const fn to_le_bytes(&self) -> [u8; 12] {
        let d = (self.domain as u32).to_le_bytes();
        let o = (self.opcode as u32).to_le_bytes();
        let p = self.param.to_le_bytes();
        [
            d[0], d[1], d[2], d[3], o[0], o[1], o[2], o[3], p[0], p[1], p[2], p[3],
        ]
    }

    /// Decodes and validates a 12-byte little-endian wire buffer.
    pub fn from_le_bytes(bytes: [u8; 12]) -> Result<Self, StrixHaloError> {
        let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let w1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let w2 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        // `from_le_words` expects target-endian `to_le()` words, whereas `w0..w2` are
        // already decoded host-endian values from `from_le_bytes`.
        let domain = MailboxDomain::from_u32(w0)?;
        if w1 > u8::MAX as u32 {
            return Err(StrixHaloError::OpcodeOutOfRange { raw: w1 });
        }
        Self::new(domain, w1 as u8, w2)
    }

    /// Dispatches this validated request across [`crate::mailbox::send`].
    pub fn send(&self, regs: &mut impl Regs, layout: &Layout) -> Result<Option<u32>, StrixHaloError> {
        mailbox::send(regs, layout, self.opcode, self.param, self.expects_reply())
            .map_err(StrixHaloError::MailboxIo)
    }
}

fn validate_smu_command(
    domain: MailboxDomain,
    opcode: u8,
    param: u32,
) -> Result<(), StrixHaloError> {
    let max_q88_temp = pmf::q88((MAX_TCTL_LIMIT_MC / 1000) as u8);
    let ok = match (domain, opcode) {
        (MailboxDomain::Pmc, MSG_TEST) => true,
        (MailboxDomain::Pmc, MSG_OS_HINT) => param <= 1,
        (
            MailboxDomain::Pmc,
            MSG_GET_VERSION
            | MSG_LOG_DRAM_ADDR_HI
            | MSG_LOG_DRAM_ADDR_LO
            | MSG_LOG_START
            | MSG_LOG_RESET
            | MSG_LOG_DUMP
            | MSG_GET_CONSTRAINTS,
        ) => param == 0,
        (MailboxDomain::Pmc, _) => return Err(StrixHaloError::UnsupportedOpcode { domain, opcode }),

        (
            MailboxDomain::Pmf,
            SET_SPL | SET_SPPT | SET_FPPT | SET_SPPT_APU_ONLY | SET_STT_MIN_LIMIT,
        ) => (1..=MAX_PACKAGE_POWER_MW).contains(&param),
        (MailboxDomain::Pmf, SET_STT_LIMIT_APU | SET_STT_LIMIT_HS2) => {
            (1..=max_q88_temp).contains(&param)
        }
        (MailboxDomain::Pmf, GET_SPL | GET_SPPT | GET_FPPT) => param == 0,
        (MailboxDomain::Pmf, _) => return Err(StrixHaloError::UnsupportedOpcode { domain, opcode }),
    };
    if !ok {
        return Err(StrixHaloError::ParamOutOfBounds {
            domain,
            opcode,
            param,
        });
    }
    Ok(())
}
