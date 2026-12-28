// SPDX-License-Identifier: GPL-3.0-only
//! AMD Strix Halo S0ix power-management state machine and FADT capability check.
//!
//! Wires `sex_amd_pm` (`lps0`, `pmc`, `pmf`) into `sexacpi` with:
//! - Panic-free FADT `LOW_POWER_S0_IDLE_CAPABLE` parsing,
//! - Strict AMD CPU + AMD root-complex gating so Intel platforms (x17 R1) are
//!   guaranteed no-ops,
//! - Real `sex_amd_pm::lps0` + `sex_amd_pm::pmc` entry/check/exit state
//!   transitions and telemetry (no fabricated residency numbers).

use sex_amd_pm::lps0::{self, Masks, Ran, Step, Uuid};
use sex_amd_pm::mailbox::{Error as MailboxError, Regs};
use sex_amd_pm::pmc::{self, Checked, Dram, Info, Metrics, Pmc, Prepared, Restored, Skip, Soc, Unsupported};
use sex_amd_pm::pmf;
use sex_amd_pm::smn::Config;

/// Minimum FADT byte length required to read the fixed feature flags at offset 112.
pub const FADT_MIN_LEN_FOR_FLAGS: usize = 116;
/// FADT `FixedFeatureFlags` bit 20: `HW_REDUCED_ACPI`.
pub const FADT_FLAG_HW_REDUCED_ACPI: u32 = 1 << 20;
/// FADT `FixedFeatureFlags` bit 21: `LOW_POWER_S0_IDLE_CAPABLE`.
pub const FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE: u32 = 1 << 21;
/// AMD PCI vendor ID for the root complex (00:00.0).
pub const AMD_PCI_VENDOR_ID: u16 = 0x1022;
/// CPUID model ID for AMD Strix Halo (Family 1Ah Model 70h).
#[allow(dead_code)]
pub const STRIX_HALO_MODEL: u8 = 0x70;

/// Errors returned when parsing raw FADT bytes for S0ix capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadtError {
    TooShort,
    BadSignature,
    BadLength,
}

impl FadtError {
    pub const fn name(self) -> &'static str {
        match self {
            FadtError::TooShort => "too_short",
            FadtError::BadSignature => "bad_signature",
            FadtError::BadLength => "bad_length",
        }
    }
}

/// FADT fields relevant to S0ix capability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FadtS0ixInfo {
    pub flags: u32,
    pub low_power_s0_idle_capable: bool,
    pub hw_reduced_acpi: bool,
    pub preferred_pm_profile: u8,
}

impl FadtS0ixInfo {
    /// Parses raw FADT bytes without panicking on truncated, misaligned, or
    /// malformed tables.
    pub fn parse(bytes: &[u8]) -> Result<Self, FadtError> {
        if bytes.len() < FADT_MIN_LEN_FOR_FLAGS {
            return Err(FadtError::TooShort);
        }
        if bytes[0..4] != *b"FACP" {
            return Err(FadtError::BadSignature);
        }
        let declared_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if declared_len < FADT_MIN_LEN_FOR_FLAGS || declared_len > bytes.len() {
            return Err(FadtError::BadLength);
        }
        let flags = u32::from_le_bytes([bytes[112], bytes[113], bytes[114], bytes[115]]);
        Ok(Self {
            flags,
            low_power_s0_idle_capable: (flags & FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE) != 0,
            hw_reduced_acpi: (flags & FADT_FLAG_HW_REDUCED_ACPI) != 0,
            preferred_pm_profile: bytes[45],
        })
    }

    /// Constructs `FadtS0ixInfo` directly from decoded flags and PM profile.
    pub const fn from_flags(flags: u32, preferred_pm_profile: u8) -> Self {
        Self {
            flags,
            low_power_s0_idle_capable: (flags & FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE) != 0,
            hw_reduced_acpi: (flags & FADT_FLAG_HW_REDUCED_ACPI) != 0,
            preferred_pm_profile,
        }
    }
}

/// Hardware probe inputs for AMD S0ix detection.
#[derive(Clone, Copy, Debug)]
pub struct PlatformProbe {
    pub is_amd_cpu: bool,
    pub root_vendor_id: u16,
    pub root_device_id: u16,
    pub cpu_model: u8,
    pub fadt: FadtS0ixInfo,
    pub lps0_masks: Masks,
    pub has_pmc_device: bool,
    pub has_pmf_device: bool,
}

/// Result of probing the platform for AMD S0ix support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformSupport {
    /// Non-AMD CPU or non-AMD root complex (e.g., Intel x17 R1, QEMU Q35).
    /// Must remain a strict no-op.
    NonAmdNoOp,
    /// FADT does not advertise `LOW_POWER_S0_IDLE_CAPABLE`.
    FadtNotCapable,
    /// Missing `PNP0D80` LPS0 `_DSM` or `amd_pmc` ACPI device.
    MissingAcpiDevice,
    /// `sex_amd_pm::pmc::identify` reported this root complex as unsupported.
    UnsupportedHardware(Unsupported),
    /// Platform is ready for AMD S0ix via `sex_amd_pm`.
    Ready(S0ixConfig),
}

/// Validated configuration for an AMD S0ix-capable platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S0ixConfig {
    pub info: Info,
    pub masks: Masks,
    pub fadt: FadtS0ixInfo,
    pub is_strix_halo: bool,
    pub pmf_supported: bool,
}

/// Detects whether AMD S0ix should be activated.
///
/// Intel platforms (such as x17 R1) always return `PlatformSupport::NonAmdNoOp`
/// before touching any AMD-specific registers or tables.
pub fn detect(probe: &PlatformProbe) -> PlatformSupport {
    if !probe.is_amd_cpu || probe.root_vendor_id != AMD_PCI_VENDOR_ID {
        return PlatformSupport::NonAmdNoOp;
    }
    if !probe.fadt.low_power_s0_idle_capable {
        return PlatformSupport::FadtNotCapable;
    }
    if !probe.has_pmc_device || !probe.lps0_masks.attach() {
        return PlatformSupport::MissingAcpiDevice;
    }
    let info = match pmc::identify(probe.root_device_id, probe.cpu_model) {
        Ok(info) => info,
        Err(err) => return PlatformSupport::UnsupportedHardware(err),
    };
    let is_strix_halo = info.soc == Soc::Fam1ahM70;
    let pmf_supported = probe.has_pmf_device && pmf::mailbox_for(probe.root_device_id).is_some();
    PlatformSupport::Ready(S0ixConfig {
        info,
        masks: probe.lps0_masks,
        fadt: probe.fadt,
        is_strix_halo,
        pmf_supported,
    })
}

/// Current lifecycle phase of the AMD S0ix state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S0ixPhase {
    Active,
    Prepared,
    Checked,
    Faulted,
}

impl S0ixPhase {
    pub const fn name(self) -> &'static str {
        match self {
            S0ixPhase::Active => "active",
            S0ixPhase::Prepared => "prepared",
            S0ixPhase::Checked => "checked",
            S0ixPhase::Faulted => "faulted",
        }
    }
}

/// Telemetry counters and last-cycle hardware observations (no fabricated values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct S0ixTelemetry {
    pub entries_attempted: u64,
    pub entries_succeeded: u64,
    pub exits_completed: u64,
    pub s0i3_confirmed_count: u64,
    pub last_hw_sleep_us: Option<u64>,
    pub last_fch_residency_us: Option<u64>,
    pub last_idle_mask: Option<u32>,
    pub last_hint_err: Option<MailboxError>,
    pub last_logging_skip: Option<Skip>,
}

/// Outcome of preparing S0ix entry.
#[derive(Clone, Copy, Debug)]
pub struct EntryOutcome {
    pub ran: Ran,
    pub prepared: Option<Prepared>,
    pub phase: S0ixPhase,
}

/// Outcome of exiting S0ix.
#[derive(Clone, Copy, Debug)]
pub struct ExitOutcome {
    pub ran: Ran,
    pub checked: Option<Checked>,
    pub restored: Option<Restored>,
    #[allow(dead_code)]
    pub metrics: Option<Metrics>,
    pub fch_residency_us: Option<u64>,
    pub phase: S0ixPhase,
}

/// Stateful AMD S0ix controller built directly on `sex_amd_pm::pmc::Pmc` and
/// `sex_amd_pm::lps0`.
#[derive(Clone, Copy, Debug)]
pub struct AmdS0ixController {
    pub config: S0ixConfig,
    pub pmc: Pmc,
    pub phase: S0ixPhase,
    pub telemetry: S0ixTelemetry,
    entry_fch_tick: Option<u64>,
}

impl AmdS0ixController {
    pub fn new(config: S0ixConfig) -> Self {
        Self {
            pmc: Pmc::new(config.info),
            config,
            phase: S0ixPhase::Active,
            telemetry: S0ixTelemetry::default(),
            entry_fch_tick: None,
        }
    }

    /// Runs the AMD LPS0 entry `_DSM` sequence followed by `Pmc::prepare`.
    pub fn prepare_entry<R, S, D>(
        &mut self,
        regs: &mut R,
        smn: &mut S,
        dram: &mut D,
        entry_fch_tick: Option<u64>,
        dsm: impl FnMut(Uuid, u8) -> bool,
    ) -> EntryOutcome
    where
        R: Regs,
        S: Config,
        D: Dram,
    {
        self.telemetry.entries_attempted = self.telemetry.entries_attempted.saturating_add(1);
        self.entry_fch_tick = entry_fch_tick;
        let mut prepared: Option<Prepared> = None;

        let ran = lps0::run(true, &self.config.masks, dsm, |step| match step {
            Step::Prepare => {
                let p = self.pmc.prepare(regs, smn, dram);
                let ok = p.hint.is_ok();
                prepared = Some(p);
                ok
            }
            _ => false,
        });

        match prepared {
            Some(p) => {
                self.telemetry.last_logging_skip = p.logging.err();
                match p.hint {
                    Ok(()) => {
                        self.telemetry.entries_succeeded =
                            self.telemetry.entries_succeeded.saturating_add(1);
                        self.telemetry.last_hint_err = None;
                        self.phase = S0ixPhase::Prepared;
                    }
                    Err(e) => {
                        self.telemetry.last_hint_err = Some(e);
                        self.phase = S0ixPhase::Faulted;
                    }
                }
            }
            None => {
                self.phase = S0ixPhase::Faulted;
            }
        }

        EntryOutcome {
            ran,
            prepared,
            phase: self.phase,
        }
    }

    /// Runs `Pmc::check` after a wake event and updates `last_idle_mask`.
    #[allow(dead_code)]
    pub fn check_wake<R, S>(&mut self, regs: &mut R, smn: &mut S) -> Checked
    where
        R: Regs,
        S: Config,
    {
        let c = self.pmc.check(regs, smn);
        self.telemetry.last_idle_mask = c.idle_mask.ok();
        self.phase = S0ixPhase::Checked;
        c
    }

    /// Runs `Pmc::check`, `Pmc::restore`, and the AMD LPS0 exit `_DSM` sequence.
    pub fn complete_exit<R, S, D>(
        &mut self,
        regs: &mut R,
        smn: &mut S,
        dram: &mut D,
        exit_fch_ticks: Option<(u64, u64)>,
        dsm: impl FnMut(Uuid, u8) -> bool,
    ) -> ExitOutcome
    where
        R: Regs,
        S: Config,
        D: Dram,
    {
        let mut checked: Option<Checked> = None;
        let mut restored: Option<Restored> = None;

        let ran = lps0::run(false, &self.config.masks, dsm, |step| match step {
            Step::Check => {
                let c = self.pmc.check(regs, smn);
                self.telemetry.last_idle_mask = c.idle_mask.ok();
                checked = Some(c);
                c.idle_mask.is_ok()
            }
            Step::Restore => {
                let r = self.pmc.restore(regs, smn, dram);
                let ok = r.hint.is_ok();
                restored = Some(r);
                ok
            }
            _ => false,
        });

        self.telemetry.exits_completed = self.telemetry.exits_completed.saturating_add(1);

        let metrics = restored.and_then(|r| r.deepest.ok());
        if let Some(m) = metrics {
            self.telemetry.last_hw_sleep_us = Some(m.hw_sleep_us());
            if m.last_entry_ok {
                self.telemetry.s0i3_confirmed_count =
                    self.telemetry.s0i3_confirmed_count.saturating_add(1);
            }
        } else {
            self.telemetry.last_hw_sleep_us = None;
        }

        if let Some(r) = restored {
            if let Err(e) = r.hint {
                self.telemetry.last_hint_err = Some(e);
            }
        }

        let fch_residency_us = match (self.entry_fch_tick, exit_fch_ticks) {
            (Some(prev_entry), Some((new_entry, exit))) if new_entry != prev_entry && exit >= new_entry => {
                Some(pmc::residency_us(new_entry, exit))
            }
            _ => None,
        };
        self.telemetry.last_fch_residency_us = fch_residency_us;
        self.entry_fch_tick = None;
        self.phase = S0ixPhase::Active;

        ExitOutcome {
            ran,
            checked,
            restored,
            metrics,
            fch_residency_us,
            phase: self.phase,
        }
    }
}
