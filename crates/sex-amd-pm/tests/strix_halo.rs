// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_amd_pm::mailbox;
use sex_amd_pm::pmc::Soc;
use sex_amd_pm::sim::Smu;
use sex_amd_pm::strix_halo::{
    select_cppc_target, CppcGovernorInput, CppcTarget, MailboxDomain, S0ixState,
    SmuMailboxReq, StrixHaloEnvelope, StrixHaloError, StrixHaloIdentity, StrixHaloProfile,
    StrixS0ixGate, MAX_PACKAGE_POWER_MW, MAX_SKIN_TEMP_MC, MAX_TCTL_LIMIT_MC, STRIX_HALO_FAMILY,
    STRIX_HALO_MODEL,
};

#[test]
fn t01_silicon_identity_accepts_strix_halo_roots_and_rejects_others() {
    let a14 = StrixHaloIdentity::new(STRIX_HALO_FAMILY, STRIX_HALO_MODEL, 0, 0x1507).unwrap();
    assert_eq!(a14.family(), 0x1A);
    assert_eq!(a14.model(), 0x70);
    assert_eq!(a14.pmc_info().unwrap().soc, Soc::Fam1ahM70);
    assert_eq!(a14.pmf_mailbox(), Some(mailbox::PMF_V1));

    let alt = StrixHaloIdentity::new(0x1A, 0x70, 1, 0x1122).unwrap();
    assert_eq!(alt.pmc_info().unwrap().soc, Soc::Fam1ahM70);

    assert_eq!(
        StrixHaloIdentity::new(0x19, 0x70, 0, 0x1507),
        Err(StrixHaloError::UnsupportedFamily { family: 0x19 })
    );
    assert_eq!(
        StrixHaloIdentity::new(0x1A, 0x60, 0, 0x1507),
        Err(StrixHaloError::UnsupportedModel { model: 0x60 })
    );
    assert_eq!(
        StrixHaloIdentity::new(0x1A, 0x70, 0, 0x14E8),
        Err(StrixHaloError::UnsupportedRootComplex { device_id: 0x14E8 })
    );
}

#[test]
fn t02_profile_presets_satisfy_invariants_and_ac_exceeds_battery() {
    let profiles = [
        StrixHaloProfile::BatterySaver,
        StrixHaloProfile::Silent,
        StrixHaloProfile::Balanced,
        StrixHaloProfile::Performance,
    ];
    for p in profiles {
        let ac = p.envelope(true);
        let bat = p.envelope(false);
        assert!(ac.spl_mw() > 0 && ac.spl_mw() <= ac.sppt_mw() && ac.sppt_mw() <= ac.fppt_mw());
        assert!(bat.spl_mw() > 0 && bat.spl_mw() <= bat.sppt_mw() && bat.sppt_mw() <= bat.fppt_mw());
        assert!(ac.skin_temp_limit_mc() > 0 && ac.skin_temp_limit_mc() <= ac.tctl_limit_mc());
        assert!(bat.skin_temp_limit_mc() > 0 && bat.skin_temp_limit_mc() <= bat.tctl_limit_mc());
        assert!(ac.spl_mw() > bat.spl_mw());
        assert!(ac.fppt_mw() > bat.fppt_mw());
    }
}

#[test]
fn t03_envelope_rejects_zero_inverted_and_excessive_limits() {
    assert_eq!(
        StrixHaloEnvelope::new(StrixHaloProfile::Balanced, 0, 50_000, 60_000, 45_000, 90_000),
        Err(StrixHaloError::ZeroPowerLimit)
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Balanced,
            60_000,
            50_000,
            70_000,
            45_000,
            90_000
        ),
        Err(StrixHaloError::InvalidPowerOrdering {
            spl_mw: 60_000,
            sppt_mw: 50_000,
            fppt_mw: 70_000,
        })
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Balanced,
            50_000,
            60_000,
            55_000,
            45_000,
            90_000
        ),
        Err(StrixHaloError::InvalidPowerOrdering {
            spl_mw: 50_000,
            sppt_mw: 60_000,
            fppt_mw: 55_000,
        })
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Performance,
            50_000,
            60_000,
            MAX_PACKAGE_POWER_MW + 1,
            45_000,
            90_000
        ),
        Err(StrixHaloError::PowerCeilingExceeded {
            fppt_mw: MAX_PACKAGE_POWER_MW + 1,
            max_mw: MAX_PACKAGE_POWER_MW,
        })
    );
    assert_eq!(
        StrixHaloEnvelope::new(StrixHaloProfile::Silent, 30_000, 40_000, 50_000, 0, 80_000),
        Err(StrixHaloError::ZeroThermalLimit)
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Silent,
            30_000,
            40_000,
            50_000,
            MAX_SKIN_TEMP_MC + 1,
            90_000
        ),
        Err(StrixHaloError::SkinTempExceedsLimit {
            skin_mc: MAX_SKIN_TEMP_MC + 1,
            max_mc: MAX_SKIN_TEMP_MC,
        })
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Silent,
            30_000,
            40_000,
            50_000,
            45_000,
            MAX_TCTL_LIMIT_MC + 1
        ),
        Err(StrixHaloError::TctlExceedsLimit {
            tctl_mc: MAX_TCTL_LIMIT_MC + 1,
            max_mc: MAX_TCTL_LIMIT_MC,
        })
    );
    assert_eq!(
        StrixHaloEnvelope::new(
            StrixHaloProfile::Silent,
            30_000,
            40_000,
            50_000,
            60_000,
            55_000
        ),
        Err(StrixHaloError::SkinExceedsTctl {
            skin_mc: 60_000,
            tctl_mc: 55_000,
        })
    );
}

#[test]
fn t04_envelope_checked_setters_preserve_state_on_error() {
    let mut env = StrixHaloProfile::Balanced.envelope(true);
    let orig_spl = env.spl_mw();
    let orig_skin = env.skin_temp_limit_mc();
    assert!(env.set_power_limits(80_000, 70_000, 90_000).is_err());
    assert_eq!(env.spl_mw(), orig_spl);
    assert!(env.set_thermal_limits(50_000, 45_000).is_err());
    assert_eq!(env.skin_temp_limit_mc(), orig_skin);

    assert!(env.set_power_limits(40_000, 50_000, 65_000).is_ok());
    assert_eq!(env.spl_mw(), 40_000);
    assert!(env.headroom_mc(80_000, 48_000) < 0);
}

#[test]
fn t05_cppc_target_enforces_ordering_and_msr_packing() {
    assert_eq!(CppcTarget::new(0, 0, 0, 0), Err(StrixHaloError::ZeroHighestPerf));
    assert!(CppcTarget::new(50, 40, 100, 200).is_err());
    assert!(CppcTarget::new(50, 120, 100, 200).is_err());
    assert!(CppcTarget::new(50, 100, 210, 200).is_err());

    let mut t = CppcTarget::with_epp(20, 90, 160, 200, 0x40).unwrap();
    assert!(t.set_desired_perf(19).is_err());
    assert!(t.set_desired_perf(161).is_err());
    assert_eq!(t.desired_perf(), 90);
    t.set_desired_perf(120).unwrap();
    assert_eq!(t.desired_perf(), 120);
    let msr_val = t.to_msr_cppc_req();
    assert_eq!(
        msr_val,
        160u64 | (20u64 << 8) | (120u64 << 16) | (0x40u64 << 24)
    );
    assert_eq!(msr_val >> 32, 0);
}

#[test]
fn t06_cppc_selector_is_monotonic_in_utilization() {
    for profile in [
        StrixHaloProfile::BatterySaver,
        StrixHaloProfile::Silent,
        StrixHaloProfile::Balanced,
        StrixHaloProfile::Performance,
    ] {
        for on_ac in [false, true] {
            let mut prev = 0u8;
            for util in 0..=110 {
                let target = select_cppc_target(CppcGovernorInput {
                    utilization_pct: util,
                    thermal_headroom_mc: 25_000,
                    on_ac,
                    profile,
                    min_perf: 20,
                    highest_perf: 220,
                })
                .unwrap();
                assert!(target.min_perf() <= target.desired_perf());
                assert!(target.desired_perf() <= target.max_perf());
                assert!(target.max_perf() <= target.highest_perf());
                assert!(target.desired_perf() >= prev);
                prev = target.desired_perf();
            }
        }
    }
}

#[test]
fn t07_cppc_selector_throttles_monotonically_with_falling_thermal_headroom() {
    let headrooms = [25_000, 15_000, 10_000, 5_000, 0, -2_500, -5_000, -10_000];
    let mut prev_max = u8::MAX;
    let mut prev_desired = u8::MAX;
    for headroom in headrooms {
        let t = select_cppc_target(CppcGovernorInput {
            utilization_pct: 90,
            thermal_headroom_mc: headroom,
            on_ac: true,
            profile: StrixHaloProfile::Performance,
            min_perf: 20,
            highest_perf: 220,
        })
        .unwrap();
        assert!(t.max_perf() <= prev_max);
        assert!(t.desired_perf() <= prev_desired);
        prev_max = t.max_perf();
        prev_desired = t.desired_perf();
    }
    assert_eq!(prev_max, 20);
    assert_eq!(prev_desired, 20);
}

#[test]
fn t08_cppc_selector_battery_and_profile_capping() {
    let ordered = [
        StrixHaloProfile::BatterySaver,
        StrixHaloProfile::Silent,
        StrixHaloProfile::Balanced,
        StrixHaloProfile::Performance,
    ];
    let mut prev_ac_max = 0u8;
    for p in ordered {
        let ac = select_cppc_target(CppcGovernorInput {
            utilization_pct: 80,
            thermal_headroom_mc: 20_000,
            on_ac: true,
            profile: p,
            min_perf: 20,
            highest_perf: 220,
        })
        .unwrap();
        let bat = select_cppc_target(CppcGovernorInput {
            utilization_pct: 80,
            thermal_headroom_mc: 20_000,
            on_ac: false,
            profile: p,
            min_perf: 20,
            highest_perf: 220,
        })
        .unwrap();
        assert!(ac.max_perf() >= prev_ac_max);
        assert!(bat.max_perf() < ac.max_perf());
        assert!(bat.desired_perf() < ac.desired_perf());
        assert!(bat.epp() > ac.epp());
        prev_ac_max = ac.max_perf();
    }
}

#[test]
fn t09_s0ix_gate_happy_path_and_residency_accounting() {
    let mut gate = StrixS0ixGate::new(10_000).unwrap();
    assert_eq!(gate.state(), S0ixState::Active);

    gate.enter_display_off().unwrap();
    gate.record_display_off_dwell(3_000).unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(12_000).unwrap();
    gate.send_lps0_enter_hint().unwrap();
    gate.enter_s0ix_deep().unwrap();
    assert_eq!(gate.state(), S0ixState::S0ixDeep);
    assert_eq!(gate.s0ix_entry_count(), 1);

    gate.wake_to_resuming(45_000).unwrap();
    assert_eq!(gate.state(), S0ixState::Resuming);
    gate.send_lps0_exit_hint().unwrap();
    gate.finish_resume().unwrap();
    assert_eq!(gate.state(), S0ixState::Active);

    assert_eq!(gate.display_off_residency_us(), 3_000);
    assert_eq!(gate.low_power_idle_residency_us(), 12_000);
    assert_eq!(gate.s0ix_deep_residency_us(), 45_000);
    assert_eq!(gate.total_low_power_residency_us(), 60_000);
}

#[test]
fn t10_s0ix_gate_rejects_pcie_and_usb_blockers() {
    let mut gate = StrixS0ixGate::tuf_a14_default();
    gate.enter_display_off().unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(15_000).unwrap();
    gate.send_lps0_enter_hint().unwrap();

    gate.set_pcie_blockers(0x04);
    assert_eq!(
        gate.enter_s0ix_deep(),
        Err(StrixHaloError::PcieBlockerActive { mask: 0x04 })
    );
    gate.set_pcie_blockers(0);

    gate.set_usb_blockers(0x18);
    assert_eq!(
        gate.enter_s0ix_deep(),
        Err(StrixHaloError::UsbBlockerActive { mask: 0x18 })
    );
    gate.set_usb_blockers(0);

    gate.enter_s0ix_deep().unwrap();
    assert_eq!(gate.state(), S0ixState::S0ixDeep);
}

#[test]
fn t11_s0ix_gate_enforces_min_idle_dwell_and_hint_sequencing() {
    assert_eq!(StrixS0ixGate::new(0), Err(StrixHaloError::InvalidDwellThreshold));

    let mut gate = StrixS0ixGate::new(20_000).unwrap();
    gate.enter_display_off().unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(19_999).unwrap();
    gate.send_lps0_enter_hint().unwrap();

    assert_eq!(
        gate.enter_s0ix_deep(),
        Err(StrixHaloError::InsufficientIdleDwell {
            observed_us: 19_999,
            required_us: 20_000,
        })
    );

    // Without LPS0 hint it must also refuse S0ixDeep.
    let mut gate2 = StrixS0ixGate::new(5_000).unwrap();
    gate2.enter_display_off().unwrap();
    gate2.enter_low_power_idle().unwrap();
    gate2.record_idle_dwell(6_000).unwrap();
    assert_eq!(gate2.enter_s0ix_deep(), Err(StrixHaloError::Lps0HintNotSent));
}

#[test]
fn t12_s0ix_gate_rejects_illegal_state_jumps_and_un_cleared_resume_hint() {
    let mut gate = StrixS0ixGate::tuf_a14_default();
    assert_eq!(
        gate.enter_low_power_idle(),
        Err(StrixHaloError::InvalidTransition {
            from: S0ixState::Active,
            to: S0ixState::LowPowerIdle,
        })
    );
    assert_eq!(
        gate.enter_s0ix_deep(),
        Err(StrixHaloError::InvalidTransition {
            from: S0ixState::Active,
            to: S0ixState::S0ixDeep,
        })
    );

    gate.enter_display_off().unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(10_000).unwrap();
    gate.send_lps0_enter_hint().unwrap();
    assert_eq!(
        gate.send_lps0_enter_hint(),
        Err(StrixHaloError::Lps0HintAlreadySent)
    );
    // Cannot abort to Active while hint is still asserted.
    assert_eq!(gate.abort_to_active(), Err(StrixHaloError::Lps0HintStillActive));

    gate.enter_s0ix_deep().unwrap();
    gate.wake_to_resuming(5_000).unwrap();
    // Cannot finish resume before clearing hint.
    assert_eq!(gate.finish_resume(), Err(StrixHaloError::Lps0HintStillActive));
    gate.send_lps0_exit_hint().unwrap();
    gate.finish_resume().unwrap();
}

#[test]
fn t13_s0ix_gate_residency_counters_saturate_without_u64_overflow() {
    let mut gate = StrixS0ixGate::new(1).unwrap();
    gate.enter_display_off().unwrap();
    gate.record_display_off_dwell(u64::MAX - 5).unwrap();
    gate.record_display_off_dwell(100).unwrap();
    assert_eq!(gate.display_off_residency_us(), u64::MAX);

    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(u64::MAX - 2).unwrap();
    gate.record_idle_dwell(50).unwrap();
    assert_eq!(gate.idle_dwell_us(), u64::MAX);
    assert_eq!(gate.low_power_idle_residency_us(), u64::MAX);

    gate.send_lps0_enter_hint().unwrap();
    gate.enter_s0ix_deep().unwrap();
    gate.wake_to_resuming(u64::MAX - 10).unwrap();
    gate.send_lps0_exit_hint().unwrap();
    gate.finish_resume().unwrap();

    gate.enter_display_off().unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(10).unwrap();
    gate.send_lps0_enter_hint().unwrap();
    gate.enter_s0ix_deep().unwrap();
    gate.wake_to_resuming(1_000).unwrap();
    assert_eq!(gate.s0ix_deep_residency_us(), u64::MAX);
    assert_eq!(gate.total_low_power_residency_us(), u64::MAX);
}

#[test]
fn t14_smu_mailbox_req_round_trips_words_and_bytes() {
    let reqs = [
        SmuMailboxReq::pmc_os_hint(true),
        SmuMailboxReq::pmc_os_hint(false),
        SmuMailboxReq::new(MailboxDomain::Pmc, 0x02, 0).unwrap(),
        SmuMailboxReq::pmf_set_spl(55_000).unwrap(),
        SmuMailboxReq::pmf_set_sppt(65_000).unwrap(),
        SmuMailboxReq::pmf_set_fppt(75_000).unwrap(),
        SmuMailboxReq::pmf_set_stt_apu_mc(47_000).unwrap(),
    ];
    for req in reqs {
        let words = req.to_le_words();
        assert_eq!(SmuMailboxReq::from_le_words(words), Ok(req));
        let bytes = req.to_le_bytes();
        assert_eq!(SmuMailboxReq::from_le_bytes(bytes), Ok(req));
    }
}

#[test]
fn t15_smu_mailbox_req_rejects_bad_domain_opcode_and_param_bounds() {
    assert_eq!(
        SmuMailboxReq::from_le_words([2u32.to_le(), 0x03u32.to_le(), 1u32.to_le()]),
        Err(StrixHaloError::InvalidMailboxDomain { raw: 2 })
    );
    assert_eq!(
        SmuMailboxReq::from_le_words([0u32.to_le(), 0x100u32.to_le(), 0u32.to_le()]),
        Err(StrixHaloError::OpcodeOutOfRange { raw: 0x100 })
    );
    assert_eq!(
        SmuMailboxReq::new(MailboxDomain::Pmc, 0x7F, 0),
        Err(StrixHaloError::UnsupportedOpcode {
            domain: MailboxDomain::Pmc,
            opcode: 0x7F,
        })
    );
    assert_eq!(
        SmuMailboxReq::new(MailboxDomain::Pmc, 0x03, 2),
        Err(StrixHaloError::ParamOutOfBounds {
            domain: MailboxDomain::Pmc,
            opcode: 0x03,
            param: 2,
        })
    );
    assert_eq!(
        SmuMailboxReq::pmf_set_spl(0),
        Err(StrixHaloError::ParamOutOfBounds {
            domain: MailboxDomain::Pmf,
            opcode: 0x03,
            param: 0,
        })
    );
    assert_eq!(
        SmuMailboxReq::pmf_set_fppt(MAX_PACKAGE_POWER_MW + 1),
        Err(StrixHaloError::ParamOutOfBounds {
            domain: MailboxDomain::Pmf,
            opcode: 0x07,
            param: MAX_PACKAGE_POWER_MW + 1,
        })
    );
}

#[test]
fn t16_end_to_end_envelope_and_s0ix_drive_simulated_smu_mailbox() {
    let id = StrixHaloIdentity::tuf_a14_default();
    let pmc_info = id.pmc_info().unwrap();
    let pmf_layout = id.pmf_mailbox().unwrap();

    let mut smu_pmf = Smu::new(pmf_layout);
    let env = StrixHaloProfile::Balanced.envelope(true);
    for req in env.to_smu_requests().unwrap() {
        req.send(&mut smu_pmf, &pmf_layout).unwrap();
    }
    assert_eq!(
        SmuMailboxReq::new(MailboxDomain::Pmf, 0x0B, 0)
            .unwrap()
            .send(&mut smu_pmf, &pmf_layout)
            .unwrap(),
        Some(55_000)
    );

    let mut smu_pmc = Smu::new(pmc_info.mailbox);
    let mut gate = StrixS0ixGate::tuf_a14_default();
    gate.enter_display_off().unwrap();
    gate.enter_low_power_idle().unwrap();
    gate.record_idle_dwell(10_000).unwrap();
    gate.send_lps0_enter_hint_smu(&mut smu_pmc, &pmc_info.mailbox)
        .unwrap();
    gate.enter_s0ix_deep().unwrap();
    gate.wake_to_resuming(25_000).unwrap();
    gate.send_lps0_exit_hint_smu(&mut smu_pmc, &pmc_info.mailbox)
        .unwrap();
    gate.finish_resume().unwrap();

    assert_eq!(smu_pmc.messages, [(0x03, 1), (0x03, 0)]);
    assert_eq!(gate.s0ix_deep_residency_us(), 25_000);
}

#[test]
fn t17_cppc_selector_and_headroom_boundary_adversarial_inputs() {
    assert_eq!(
        select_cppc_target(CppcGovernorInput {
            utilization_pct: 50,
            thermal_headroom_mc: 10_000,
            on_ac: true,
            profile: StrixHaloProfile::Balanced,
            min_perf: 0,
            highest_perf: 0,
        }),
        Err(StrixHaloError::ZeroHighestPerf)
    );

    assert_eq!(
        select_cppc_target(CppcGovernorInput {
            utilization_pct: 50,
            thermal_headroom_mc: 10_000,
            on_ac: true,
            profile: StrixHaloProfile::Balanced,
            min_perf: 101,
            highest_perf: 100,
        }),
        Err(StrixHaloError::InvalidCppcOrdering {
            min: 101,
            desired: 101,
            max: 101,
            highest: 100,
        })
    );

    let equal_bounds = select_cppc_target(CppcGovernorInput {
        utilization_pct: u8::MAX,
        thermal_headroom_mc: i32::MIN,
        on_ac: false,
        profile: StrixHaloProfile::BatterySaver,
        min_perf: 42,
        highest_perf: 42,
    })
    .unwrap();
    assert_eq!(equal_bounds.min_perf(), 42);
    assert_eq!(equal_bounds.desired_perf(), 42);
    assert_eq!(equal_bounds.max_perf(), 42);
    assert_eq!(equal_bounds.highest_perf(), 42);

    let extreme = select_cppc_target(CppcGovernorInput {
        utilization_pct: u8::MAX,
        thermal_headroom_mc: i32::MIN,
        on_ac: true,
        profile: StrixHaloProfile::Performance,
        min_perf: 15,
        highest_perf: 255,
    })
    .unwrap();
    assert_eq!(extreme.max_perf(), 15);
    assert_eq!(extreme.desired_perf(), 15);

    let env = StrixHaloProfile::Balanced.envelope(true);
    assert_eq!(env.headroom_mc(u32::MAX, u32::MAX), i32::MIN);
}

#[test]
fn t18_sub_one_degree_skin_limit_clamps_to_valid_pmf_limits_and_smu_reqs() {
    let env = StrixHaloEnvelope::new(
        StrixHaloProfile::BatterySaver,
        15_000,
        20_000,
        25_000,
        500,
        75_000,
    )
    .unwrap();
    let limits = env.to_pmf_limits(0);
    assert!(limits.skin_apu >= limits.skin_hs2 && limits.skin_hs2 >= 1);
    assert_eq!(limits.skin_apu, 1);
    assert_eq!(limits.skin_hs2, 1);

    let reqs = env.to_smu_requests().unwrap();
    assert_eq!(reqs[4].param(), 1 << 8);
    assert_eq!(reqs[5].param(), 1 << 8);
}

#[test]
fn t19_s0ix_gate_abort_path_illegal_jump_and_smu_failure_atomicity() {
    let mut gate = StrixS0ixGate::tuf_a14_default();
    gate.enter_display_off().unwrap();
    assert_eq!(
        gate.enter_s0ix_deep(),
        Err(StrixHaloError::InvalidTransition {
            from: S0ixState::DisplayOff,
            to: S0ixState::S0ixDeep,
        })
    );

    gate.enter_low_power_idle().unwrap();
    let layout = StrixHaloIdentity::tuf_a14_default()
        .pmc_info()
        .unwrap()
        .mailbox;
    let mut failing_smu = Smu::new(layout);
    failing_smu.reply = mailbox::BUSY;
    assert_eq!(
        gate.send_lps0_enter_hint_smu(&mut failing_smu, &layout),
        Err(StrixHaloError::MailboxIo(mailbox::Error::Busy))
    );
    assert!(!gate.lps0_hint_asserted());

    gate.send_lps0_enter_hint().unwrap();
    assert!(gate.lps0_hint_asserted());
    gate.send_lps0_exit_hint().unwrap();
    assert!(!gate.lps0_hint_asserted());
    gate.abort_to_active().unwrap();
    assert_eq!(gate.state(), S0ixState::Active);
    assert_eq!(gate.s0ix_abort_count(), 1);
}

#[test]
fn t20_smu_mailbox_req_byte_rejections_and_stt_upper_bound() {
    let mut bad_domain = [0u8; 12];
    bad_domain[0..4].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(
        SmuMailboxReq::from_le_bytes(bad_domain),
        Err(StrixHaloError::InvalidMailboxDomain { raw: 9 })
    );

    let mut bad_opcode = [0u8; 12];
    bad_opcode[4..8].copy_from_slice(&0x1FFu32.to_le_bytes());
    assert_eq!(
        SmuMailboxReq::from_le_bytes(bad_opcode),
        Err(StrixHaloError::OpcodeOutOfRange { raw: 0x1FF })
    );

    let over_q88 = ((MAX_TCTL_LIMIT_MC / 1000) + 1) << 8;
    assert_eq!(
        SmuMailboxReq::new(MailboxDomain::Pmf, 0x19, over_q88),
        Err(StrixHaloError::ParamOutOfBounds {
            domain: MailboxDomain::Pmf,
            opcode: 0x19,
            param: over_q88,
        })
    );
    assert_eq!(
        SmuMailboxReq::new(MailboxDomain::Pmf, 0x1A, over_q88),
        Err(StrixHaloError::ParamOutOfBounds {
            domain: MailboxDomain::Pmf,
            opcode: 0x1A,
            param: over_q88,
        })
    );
}
