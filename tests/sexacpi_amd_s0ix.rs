// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for `servers/sexacpi/src/amd_s0ix.rs`.

#[path = "../servers/sexacpi/src/amd_s0ix.rs"]
mod amd_s0ix;

use amd_s0ix::{
    AmdS0ixController, FadtError, FadtS0ixInfo, PlatformProbe, PlatformSupport, S0ixPhase,
    AMD_PCI_VENDOR_ID, FADT_FLAG_HW_REDUCED_ACPI, FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE,
    FADT_MIN_LEN_FOR_FLAGS, STRIX_HALO_MODEL,
};
use sex_amd_pm::lps0::{Masks, Step, Uuid};
use sex_amd_pm::mailbox::{self, Error as MailboxError};
use sex_amd_pm::pmc::{
    self, Skip, Soc, Unsupported, FCH_TICKS_PER_US, METRICS_SIZE, MSG_GET_CONSTRAINTS,
    MSG_LOG_DRAM_ADDR_HI, MSG_LOG_DRAM_ADDR_LO, MSG_OS_HINT,
};
use sex_amd_pm::sim::{Memory, RootComplex, Smu};

fn valid_fadt_bytes(flags: u32, pm_profile: u8) -> Vec<u8> {
    let mut b = vec![0u8; 276];
    let len = b.len() as u32;
    b[0..4].copy_from_slice(b"FACP");
    b[4..8].copy_from_slice(&len.to_le_bytes());
    b[45] = pm_profile;
    b[112..116].copy_from_slice(&flags.to_le_bytes());
    b
}

fn strix_halo_probe(fadt: FadtS0ixInfo) -> PlatformProbe {
    PlatformProbe {
        is_amd_cpu: true,
        root_vendor_id: AMD_PCI_VENDOR_ID,
        root_device_id: 0x1507,
        cpu_model: STRIX_HALO_MODEL,
        fadt,
        lps0_masks: Masks::new(Some(&[0x3F]), Some(&[0xFF, 0x03]), Some("AMDI0007")),
        has_pmc_device: true,
        has_pmf_device: true,
    }
}

#[test]
fn intel_x17_non_amd_is_strict_noop() {
    let fadt = FadtS0ixInfo::from_flags(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);

    // Intel x17 R1: GenuineIntel CPU + Intel root complex 0x8086.
    let intel = PlatformProbe {
        is_amd_cpu: false,
        root_vendor_id: 0x8086,
        root_device_id: 0x4660,
        cpu_model: 0x9A,
        fadt,
        lps0_masks: Masks::new(None, Some(&[0xFF, 0x03]), Some("INT33A1")),
        has_pmc_device: false,
        has_pmf_device: false,
    };
    assert_eq!(amd_s0ix::detect(&intel), PlatformSupport::NonAmdNoOp);

    // QEMU `-cpu max` can report AuthenticAMD behind Q35's Intel root (0x8086).
    let qemu_q35 = PlatformProbe {
        is_amd_cpu: true,
        root_vendor_id: 0x8086,
        root_device_id: 0x29C0,
        cpu_model: 0x70,
        fadt,
        lps0_masks: Masks::default(),
        has_pmc_device: false,
        has_pmf_device: false,
    };
    assert_eq!(amd_s0ix::detect(&qemu_q35), PlatformSupport::NonAmdNoOp);
}

#[test]
fn strix_halo_s0ix_detection() {
    let raw = valid_fadt_bytes(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);
    let fadt = FadtS0ixInfo::parse(&raw).expect("valid FADT");
    assert!(fadt.low_power_s0_idle_capable);
    assert!(!fadt.hw_reduced_acpi);
    assert_eq!(fadt.preferred_pm_profile, 2);

    let probe = strix_halo_probe(fadt);
    let PlatformSupport::Ready(cfg) = amd_s0ix::detect(&probe) else {
        panic!("expected Strix Halo to be Ready");
    };
    assert_eq!(cfg.info.soc, Soc::Fam1ahM70);
    assert!(cfg.is_strix_halo);
    assert!(cfg.pmf_supported);

    // Also verify alternate Strix Halo root complex 0x1122.
    let mut alt = probe;
    alt.root_device_id = 0x1122;
    let PlatformSupport::Ready(alt_cfg) = amd_s0ix::detect(&alt) else {
        panic!("expected 0x1122 Strix Halo to be Ready");
    };
    assert_eq!(alt_cfg.info.soc, Soc::Fam1ahM70);
    assert!(alt_cfg.is_strix_halo);
}

#[test]
fn prepare_entry_check_exit_state_transitions_and_telemetry() {
    let fadt = FadtS0ixInfo::from_flags(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);
    let PlatformSupport::Ready(cfg) = amd_s0ix::detect(&strix_halo_probe(fadt)) else {
        panic!("expected Ready");
    };

    let mut ctrl = AmdS0ixController::new(cfg);
    assert_eq!(ctrl.phase, S0ixPhase::Active);

    let mut smu = Smu::new(cfg.info.mailbox);
    let mut rc = RootComplex::new(0xFED0_0000, 0);
    let mut mem = Memory::default();
    smu.answers.extend([
        (MSG_GET_CONSTRAINTS, 0x00FF_FFFF),
        (MSG_LOG_DRAM_ADDR_LO, 0x9000_0000),
        (MSG_LOG_DRAM_ADDR_HI, 0),
    ]);

    let mut dsm_log = Vec::new();
    let entry = ctrl.prepare_entry(&mut smu, &mut rc, &mut mem, Some(10_000), |u, f| {
        dsm_log.push((u, f));
        true
    });

    assert_eq!(entry.phase, S0ixPhase::Prepared);
    assert_eq!(ctrl.phase, S0ixPhase::Prepared);
    assert_eq!(ctrl.telemetry.entries_attempted, 1);
    assert_eq!(ctrl.telemetry.entries_succeeded, 1);
    assert_eq!(ctrl.telemetry.last_hint_err, None);
    assert_eq!(ctrl.telemetry.last_logging_skip, None);
    assert_eq!(
        dsm_log,
        [
            (Uuid::Amd, 4),
            (Uuid::Microsoft, 3),
            (Uuid::Amd, 2),
            (Uuid::Microsoft, 7),
            (Uuid::Microsoft, 5),
        ]
    );
    assert_eq!(mem.writes, (METRICS_SIZE / 4) as usize);

    // Wake check reports idle mask.
    smu.regs.insert(cfg.info.scratch.unwrap(), 0b101);
    let checked = ctrl.check_wake(&mut smu, &mut rc);
    assert_eq!(checked.idle_mask, Ok(0b101));
    assert_eq!(ctrl.phase, S0ixPhase::Checked);
    assert_eq!(ctrl.telemetry.last_idle_mask, Some(0b101));

    // Simulate SMU writing S0i3 confirmation + 2.5s sleep duration, plus FCH ticks.
    mem.words.insert(0x9000_0000 + 8, 1);
    mem.words.insert(0x9000_0000 + 48, 2_500_000);
    let fch_entry = 48_000u64;
    let fch_exit = fch_entry + 2_500_000 * FCH_TICKS_PER_US;

    dsm_log.clear();
    let exit = ctrl.complete_exit(
        &mut smu,
        &mut rc,
        &mut mem,
        Some((fch_entry, fch_exit)),
        |u, f| {
            dsm_log.push((u, f));
            true
        },
    );

    assert_eq!(exit.phase, S0ixPhase::Active);
    assert_eq!(ctrl.phase, S0ixPhase::Active);
    assert_eq!(ctrl.telemetry.exits_completed, 1);
    assert_eq!(ctrl.telemetry.s0i3_confirmed_count, 1);
    assert_eq!(ctrl.telemetry.last_hw_sleep_us, Some(2_500_000));
    assert_eq!(ctrl.telemetry.last_fch_residency_us, Some(2_500_000));
    assert_eq!(exit.fch_residency_us, Some(2_500_000));
    assert_eq!(
        dsm_log,
        [
            (Uuid::Amd, 3),
            (Uuid::Microsoft, 6),
            (Uuid::Microsoft, 9),
            (Uuid::Microsoft, 8),
            (Uuid::Microsoft, 4),
            (Uuid::Amd, 5),
        ]
    );
    assert!(exit.ran.iter().any(|(s, ok)| s == Step::Restore && ok));

    // Second cycle where S0i3 did NOT succeed: hw_sleep_us must be 0 and s0i3_confirmed_count stays 1.
    let _ = ctrl.prepare_entry(&mut smu, &mut rc, &mut mem, Some(fch_entry), |_, _| true);
    mem.words.insert(0x9000_0000 + 8, 0);
    mem.words.insert(0x9000_0000 + 48, 999_999);
    let _ = ctrl.complete_exit(&mut smu, &mut rc, &mut mem, Some((fch_entry, fch_exit)), |_, _| true);
    assert_eq!(ctrl.telemetry.s0i3_confirmed_count, 1);
    assert_eq!(ctrl.telemetry.last_hw_sleep_us, Some(0));
    assert_eq!(ctrl.telemetry.last_fch_residency_us, None);
}

#[test]
fn unsupported_and_error_fallback_paths() {
    // 1. FADT without LOW_POWER_S0_IDLE_CAPABLE.
    let no_s0ix_fadt = FadtS0ixInfo::from_flags(0, 2);
    assert_eq!(
        amd_s0ix::detect(&strix_halo_probe(no_s0ix_fadt)),
        PlatformSupport::FadtNotCapable
    );

    let s0ix_fadt = FadtS0ixInfo::from_flags(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);

    // 2. Missing PMC ACPI device or unattached LPS0 masks.
    let mut no_pmc = strix_halo_probe(s0ix_fadt);
    no_pmc.has_pmc_device = false;
    assert_eq!(amd_s0ix::detect(&no_pmc), PlatformSupport::MissingAcpiDevice);

    let mut no_lps0 = strix_halo_probe(s0ix_fadt);
    no_lps0.lps0_masks = Masks::default();
    assert_eq!(amd_s0ix::detect(&no_lps0), PlatformSupport::MissingAcpiDevice);

    // 3. Hardware explicitly lacking S0i3 or unknown root complex.
    let mut no_s0i3_hw = strix_halo_probe(s0ix_fadt);
    no_s0i3_hw.root_device_id = 0x153A;
    assert_eq!(
        amd_s0ix::detect(&no_s0i3_hw),
        PlatformSupport::UnsupportedHardware(Unsupported::NoS0i3)
    );

    let mut unknown_rc = strix_halo_probe(s0ix_fadt);
    unknown_rc.root_device_id = 0x29C0;
    assert_eq!(
        amd_s0ix::detect(&unknown_rc),
        PlatformSupport::UnsupportedHardware(Unsupported::UnknownRootComplex)
    );

    // 4. SMU refuses OS hint & DRAM metrics table is refused: Faulted without fabricated residency.
    let PlatformSupport::Ready(cfg) = amd_s0ix::detect(&strix_halo_probe(s0ix_fadt)) else {
        panic!("expected Ready");
    };
    let mut ctrl = AmdS0ixController::new(cfg);
    let mut smu = Smu::new(cfg.info.mailbox);
    let mut rc = RootComplex::new(0, 0);
    let mut mem = Memory {
        refuse: true,
        ..Memory::default()
    };
    smu.refuse.push((MSG_OS_HINT, mailbox::PREREQ));

    let entry = ctrl.prepare_entry(&mut smu, &mut rc, &mut mem, None, |_, _| true);
    assert_eq!(entry.phase, S0ixPhase::Faulted);
    assert_eq!(ctrl.telemetry.entries_attempted, 1);
    assert_eq!(ctrl.telemetry.entries_succeeded, 0);
    assert_eq!(ctrl.telemetry.last_hint_err, Some(MailboxError::Prerequisite));
    assert_eq!(ctrl.telemetry.last_logging_skip, Some(Skip::TableUnreachable));

    let exit = ctrl.complete_exit(&mut smu, &mut rc, &mut mem, None, |_, _| true);
    assert_eq!(exit.phase, S0ixPhase::Active);
    assert_eq!(ctrl.telemetry.last_hw_sleep_us, None);
    assert_eq!(ctrl.telemetry.last_fch_residency_us, None);
    assert_eq!(pmc::residency_us(100, 50), 0);
}

#[test]
fn malformed_fadt_inputs_never_panic() {
    assert_eq!(FadtS0ixInfo::parse(&[]), Err(FadtError::TooShort));
    assert_eq!(
        FadtS0ixInfo::parse(&[0u8; FADT_MIN_LEN_FOR_FLAGS - 1]),
        Err(FadtError::TooShort)
    );

    let mut bad_sig = valid_fadt_bytes(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);
    bad_sig[0..4].copy_from_slice(b"DSDT");
    assert_eq!(FadtS0ixInfo::parse(&bad_sig), Err(FadtError::BadSignature));

    let mut short_len = valid_fadt_bytes(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);
    short_len[4..8].copy_from_slice(&36u32.to_le_bytes());
    assert_eq!(FadtS0ixInfo::parse(&short_len), Err(FadtError::BadLength));

    let mut over_len = valid_fadt_bytes(FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE, 2);
    over_len[4..8].copy_from_slice(&9999u32.to_le_bytes());
    assert_eq!(FadtS0ixInfo::parse(&over_len), Err(FadtError::BadLength));

    let exact_min = valid_fadt_bytes(
        FADT_FLAG_LOW_POWER_S0_IDLE_CAPABLE | FADT_FLAG_HW_REDUCED_ACPI,
        2,
    );
    let parsed = FadtS0ixInfo::parse(&exact_min[..FADT_MIN_LEN_FOR_FLAGS]);
    // declared_len in exact_min is 276 > 116 -> BadLength; setting declared_len = 116 succeeds.
    assert_eq!(parsed, Err(FadtError::BadLength));

    let mut exact = exact_min[..FADT_MIN_LEN_FOR_FLAGS].to_vec();
    exact[4..8].copy_from_slice(&(FADT_MIN_LEN_FOR_FLAGS as u32).to_le_bytes());
    let ok = FadtS0ixInfo::parse(&exact).expect("minimum valid FADT");
    assert!(ok.low_power_s0_idle_capable);
    assert!(ok.hw_reduced_acpi);
}
