// SPDX-License-Identifier: GPL-3.0-only
//! Host tests and release micro-bench for `servers/soma::jepa_bus` (Slice S1).

use std::hint::black_box;
use std::time::Instant;

use soma::abi_layout::{
    AtomicPolicySlot, BurstClass, DvfsPhase, FallbackReason, JepaDomain, SurpriseEvent,
    SurpriseRing, TelepathyPacket, TelepathyRing, FAULT_ANCHOR, FAULT_CAPS, FAULT_PAYLOAD,
    FAULT_SERVICE, VERIFY_AUDIO_ECHOGRAM, VERIFY_AUDIO_PHASE_PLV, VERIFY_COMPILER_OR_KANI,
    VERIFY_NONE, VERIFY_PKU_BOUNDS, VERIFY_RAY_ENERGY_CONSERVED, VERIFY_SCHED_DEADLINE,
};
use soma::jepa_bus::{default_domain_mandatory_verifier, DEFAULT_MAX_EPOCH_JUMP};
use soma::{
    derive_domain_salt, dvfs_phase_from_thermal, AcpiPowerProfile, AcpiThermalTelemetry,
    AdvisoryHint, CompartmentSandbox, DispatchOutcome, JepaBusDispatcher, NightlyThermalPolicy,
    VerifierPriority, ADVISORY_FLAG_THERMAL_THROTTLE, CAP_BASE_WEIGHTS_READ,
    CAP_BASE_WEIGHTS_WRITE, CAP_IDENTITY_WRITE, CAP_NET, CAP_STAGING_SCRATCH_RW,
    ISOLATED_STAGING_CAPS, MAX_DOMAIN_SALT_LEN, STAGING_DENY_MASK, STRICT_ISOLATED_DENY_MASK,
};

const TEST_SALT: &[u8] = b"sexos-soma-jepa-bus-s1-v1";
const SVC_AUDIO: u8 = 10;
const SVC_VOICE: u8 = 11;
const SVC_KERNEL: u8 = 12;
const SVC_RAY: u8 = 13;
const PORT_AUDIO: u8 = 1;
const PORT_VOICE: u8 = 2;
const PORT_KERNEL: u8 = 3;
const PORT_RAY: u8 = 4;

fn make_packet(
    domain: JepaDomain,
    service_id: u8,
    caller_caps: u8,
    hyp_fp16: u16,
    master_salt: &[u8],
) -> TelepathyPacket {
    let salt = derive_domain_salt(master_salt, domain).expect("derive domain salt");
    TelepathyPacket::encode_quantized(
        [1, -2, 3, -4, 5, -6, 7, -8, 0, 2, -3, 4],
        0x3C00,
        service_id,
        caller_caps,
        hyp_fp16,
        &salt,
    )
    .expect("encode telepathy packet")
}

fn make_event(
    epoch: u64,
    domain: JepaDomain,
    pkt: TelepathyPacket,
    hyp_fp16: u16,
    surprise_q16: u32,
    confidence_q16: u16,
    verifier_flags: u16,
    energy_budget: u32,
) -> SurpriseEvent {
    SurpriseEvent {
        epoch,
        domain: domain as u16,
        tile_or_id: 7,
        surprise_q16,
        energy_budget,
        confidence_q16,
        verifier_flags,
        hyp_fp16,
        pad: 0,
        reserved: [0; 4],
        latent_hash: [0xAB; 8],
        telepathy: pkt.0,
        tail_reserved: [0; 8],
    }
}

fn make_dispatcher() -> JepaBusDispatcher {
    let sandbox = CompartmentSandbox::isolated(1, 2).expect("isolated staging sandbox");
    let mut d = JepaBusDispatcher::new_isolated_staging(TEST_SALT, 1000, &sandbox)
        .expect("construct isolated dispatcher");
    d.register_domain_service(
        SVC_AUDIO,
        JepaDomain::AudioPms,
        PORT_AUDIO,
        CAP_BASE_WEIGHTS_READ as u8,
    );
    d.register_domain_service(
        SVC_VOICE,
        JepaDomain::VoiceUrsula,
        PORT_VOICE,
        CAP_BASE_WEIGHTS_READ as u8,
    );
    d.register_domain_service(
        SVC_KERNEL,
        JepaDomain::OsKernel,
        PORT_KERNEL,
        (CAP_BASE_WEIGHTS_READ | CAP_STAGING_SCRATCH_RW) as u8,
    );
    d.register_service(SVC_RAY, PORT_RAY, CAP_BASE_WEIGHTS_READ as u8);
    d.set_service_max_energy_budget(SVC_RAY, 50_000);
    d
}

fn base_telemetry() -> AcpiThermalTelemetry {
    AcpiThermalTelemetry {
        on_ac: true,
        battery_percent: Some(95),
        user_active: true,
        idle_ms: 0,
        hottest_temp_mc: 60_000,
        thermal_critical: false,
        sleeping: false,
        power_profile: AcpiPowerProfile::Balanced,
        thermal_budget_mw: 30_000,
        current_package_mw: 12_000,
    }
}

#[test]
fn constructor_validates_salt_and_staging_sandbox() {
    assert!(JepaBusDispatcher::new(b"", STAGING_DENY_MASK, 100).is_err());
    let too_long = [0x5Au8; MAX_DOMAIN_SALT_LEN + 1];
    assert!(JepaBusDispatcher::new(&too_long, STAGING_DENY_MASK, 100).is_err());
    let exact_max = [0x5Au8; MAX_DOMAIN_SALT_LEN];
    assert!(JepaBusDispatcher::new(&exact_max, STAGING_DENY_MASK, 100).is_ok());

    let mut bad_sb = CompartmentSandbox::isolated(1, 2).expect("sandbox");
    bad_sb.caps_mask |= CAP_NET;
    assert!(JepaBusDispatcher::new_isolated_staging(TEST_SALT, 100, &bad_sb).is_err());

    // Dropping CAP_STAGING_SCRATCH_RW from the sandbox tightens deny_mask automatically.
    let mut ro_only_sb = CompartmentSandbox::isolated(1, 2).expect("sandbox");
    ro_only_sb.caps_mask = CAP_BASE_WEIGHTS_READ;
    let mut ro_d = JepaBusDispatcher::new_isolated_staging(TEST_SALT, 100, &ro_only_sb)
        .expect("ro-only dispatcher");
    ro_d.register_service(SVC_RAY, PORT_RAY, CAP_BASE_WEIGHTS_READ as u8);
    let pkt_scratch = make_packet(
        JepaDomain::RayHouse,
        SVC_RAY,
        (CAP_BASE_WEIGHTS_READ | CAP_STAGING_SCRATCH_RW) as u8,
        0x1,
        TEST_SALT,
    );
    assert!(matches!(
        ro_d.dispatch_telepathy(pkt_scratch, JepaDomain::RayHouse, 1, 0, 65_535, 1, VERIFY_NONE),
        DispatchOutcome::RejectedGate { fault_bits, .. } if fault_bits & FAULT_CAPS != 0
    ));
    let mut bad_pkt = pkt_scratch;
    bad_pkt.0[15] ^= 0x80;
    assert_eq!(
        ro_d.dispatch_telepathy(bad_pkt, JepaDomain::RayHouse, 2, 0, 65_535, 1, VERIFY_NONE),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::RayHouse
        }
    );

    assert_eq!(STAGING_DENY_MASK & (ISOLATED_STAGING_CAPS as u8), 0);
    assert_eq!(STRICT_ISOLATED_DENY_MASK & (ISOLATED_STAGING_CAPS as u8), 0);
}

#[test]
fn tamper_and_wrong_salt_rejected_without_poisoning_stats() {
    let mut d = make_dispatcher();
    let pkt = make_packet(
        JepaDomain::AudioPms,
        SVC_AUDIO,
        CAP_BASE_WEIGHTS_READ as u8,
        0x1234,
        TEST_SALT,
    );

    // Flip one bit in every byte position (payload, scale, service, caps, hyp, tag).
    for byte_idx in 0..16 {
        let mut tampered = pkt;
        tampered.0[byte_idx] ^= 0x01;
        let ev = make_event(
            99,
            JepaDomain::AudioPms,
            tampered,
            0x1234,
            u32::MAX,
            u16::MAX,
            VERIFY_NONE,
            10,
        );
        assert_eq!(
            d.dispatch_event(&ev),
            DispatchOutcome::RejectedAuth {
                domain: JepaDomain::AudioPms
            }
        );
    }

    // Wrong domain salt.
    let wrong_salt_pkt = make_packet(
        JepaDomain::AudioPms,
        SVC_AUDIO,
        CAP_BASE_WEIGHTS_READ as u8,
        0x1234,
        b"wrong-salt",
    );
    let ev_wrong = make_event(
        100,
        JepaDomain::AudioPms,
        wrong_salt_pkt,
        0x1234,
        999_999,
        65535,
        VERIFY_NONE,
        10,
    );
    assert_eq!(
        d.dispatch_event(&ev_wrong),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::AudioPms
        }
    );

    let st = d.domain_stats(JepaDomain::AudioPms);
    assert_eq!(st.rejected_auth, 17);
    assert_eq!(st.accepted, 0);
    assert_eq!(st.max_surprise_q16, 0);
    assert_eq!(d.max_epoch_seen(), 0);
}

#[test]
fn acl_deny_mask_domain_isolation_anchor_and_energy_budget() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;

    // Forbidden ambient staging caps rejected even when CAP_BASE_WEIGHTS_READ is also present.
    for forbidden in [
        CAP_NET as u8,
        CAP_IDENTITY_WRITE as u8,
        CAP_BASE_WEIGHTS_WRITE as u8,
        1 << 7,
    ] {
        let pkt = make_packet(JepaDomain::AudioPms, SVC_AUDIO, ro | forbidden, 0x0A0B, TEST_SALT);
        let ev = make_event(1, JepaDomain::AudioPms, pkt, 0x0A0B, 0, 65535, VERIFY_NONE, 1);
        match d.dispatch_event(&ev) {
            DispatchOutcome::RejectedGate { domain, fault_bits } => {
                assert_eq!(domain, JepaDomain::AudioPms);
                assert_ne!(fault_bits & FAULT_CAPS, 0);
            }
            other => panic!("expected FAULT_CAPS rejection, got {other:?}"),
        }
    }

    // Mask-only mode strips denied cap instead of rejecting ambient bit, but STILL blocks
    // any service that actually requires a denied capability bit.
    let mut mask_d = JepaBusDispatcher::new(TEST_SALT, STAGING_DENY_MASK, 1000)
        .expect("mask dispatcher")
        .with_strict_deny_caps(false);
    mask_d.register_service(1, 9, ro);
    mask_d.register_service(2, 10, CAP_NET as u8);
    let pkt_ro_net = make_packet(JepaDomain::CodeAst, 1, ro | CAP_NET as u8, 0x1, TEST_SALT);
    assert!(matches!(
        mask_d.dispatch_event(&make_event(
            1,
            JepaDomain::CodeAst,
            pkt_ro_net,
            0x1,
            0,
            100,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::CodeAst,
            flags: VERIFY_COMPILER_OR_KANI,
            route_port: 9,
            ..
        }
    ));
    let pkt_req_net = make_packet(JepaDomain::CodeAst, 2, CAP_NET as u8, 0x1, TEST_SALT);
    assert!(matches!(
        mask_d.dispatch_event(&make_event(
            2,
            JepaDomain::CodeAst,
            pkt_req_net,
            0x1,
            0,
            100,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::RejectedGate { fault_bits, .. } if fault_bits & FAULT_CAPS != 0
    ));

    // Missing required capability bit.
    let pkt_missing = make_packet(JepaDomain::OsKernel, SVC_KERNEL, ro, 0x0102, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            2,
            JepaDomain::OsKernel,
            pkt_missing,
            0x0102,
            0,
            65535,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::RejectedGate { fault_bits, .. } if fault_bits & FAULT_CAPS != 0
    ));

    // Strict Ursula <-> PMS isolation: VoiceUrsula event targeting AudioPms service rejected.
    let pkt_cross = make_packet(JepaDomain::VoiceUrsula, SVC_AUDIO, ro, 0x0505, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            3,
            JepaDomain::VoiceUrsula,
            pkt_cross,
            0x0505,
            0,
            65535,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::VoiceUrsula,
            fault_bits,
        } if fault_bits & FAULT_ANCHOR != 0
    ));

    // Forged SurpriseEvent::hyp_fp16 mismatching authenticated packet.
    let pkt_hyp = make_packet(JepaDomain::VoiceUrsula, SVC_VOICE, ro, 0x2222, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            4,
            JepaDomain::VoiceUrsula,
            pkt_hyp,
            0x3333,
            0,
            65535,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::VoiceUrsula,
            fault_bits,
        } if fault_bits & FAULT_ANCHOR != 0
    ));

    // Unregistered service & unknown domain discriminant (never panics).
    let pkt_unreg = make_packet(JepaDomain::CodeAst, 250, ro, 0x0101, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            5,
            JepaDomain::CodeAst,
            pkt_unreg,
            0x0101,
            0,
            65535,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::RejectedGate { fault_bits, .. } if fault_bits & FAULT_SERVICE != 0
    ));
    let mut bad_domain_ev =
        make_event(6, JepaDomain::CodeAst, pkt_unreg, 0x0101, 0, 65535, VERIFY_NONE, 1);
    bad_domain_ev.domain = 999;
    assert_eq!(
        d.dispatch_event(&bad_domain_ev),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::Unknown,
            fault_bits: FAULT_SERVICE
        }
    );

    // Energy budget exceeded trips FAULT_PAYLOAD via CsrRegluGate.
    let pkt_ray = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x4444, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            7,
            JepaDomain::RayHouse,
            pkt_ray,
            0x4444,
            0,
            65535,
            VERIFY_NONE,
            50_001
        )),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits,
        } if fault_bits & FAULT_PAYLOAD != 0
    ));

    // Disabled service stops accepting.
    d.disable_service(SVC_RAY);
    assert!(matches!(
        d.dispatch_event(&make_event(
            8,
            JepaDomain::RayHouse,
            pkt_ray,
            0x4444,
            0,
            65535,
            VERIFY_NONE,
            100
        )),
        DispatchOutcome::RejectedGate { fault_bits, .. } if fault_bits & FAULT_SERVICE != 0
    ));
}

#[test]
fn universal_hybrid_loss_law_never_bypasses_verifier() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x7777, TEST_SALT);

    // Even with surprise == 0 and confidence == 65535, EVERY verifier flag (plus future bit 15)
    // forces NeedsVerifier and never FastCommit.
    let cases = [
        (VERIFY_COMPILER_OR_KANI, VerifierPriority::Critical),
        (VERIFY_PKU_BOUNDS, VerifierPriority::Critical),
        (VERIFY_SCHED_DEADLINE, VerifierPriority::Critical),
        (VERIFY_AUDIO_ECHOGRAM, VerifierPriority::High),
        (VERIFY_AUDIO_PHASE_PLV, VerifierPriority::High),
        (VERIFY_RAY_ENERGY_CONSERVED, VerifierPriority::High),
        (1u16 << 15, VerifierPriority::High),
    ];

    for (idx, (flag, expected_priority)) in cases.into_iter().enumerate() {
        let ev = make_event(
            10 + idx as u64,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            0,
            u16::MAX,
            flag,
            100,
        );
        assert_eq!(
            d.dispatch_event(&ev),
            DispatchOutcome::NeedsVerifier {
                domain: JepaDomain::RayHouse,
                flags: flag,
                route_port: PORT_RAY,
                priority: expected_priority,
                surprise_q16: 0,
                confidence_q16: u16::MAX,
            }
        );
    }

    // Domain mandatory verifier cannot be bypassed by omitting flags in the event.
    d.set_domain_mandatory_verifier(JepaDomain::AudioPms, VERIFY_AUDIO_ECHOGRAM);
    let audio_pkt = make_packet(JepaDomain::AudioPms, SVC_AUDIO, ro, 0x1111, TEST_SALT);
    assert_eq!(
        d.dispatch_event(&make_event(
            20,
            JepaDomain::AudioPms,
            audio_pkt,
            0x1111,
            0,
            u16::MAX,
            VERIFY_NONE,
            100
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::AudioPms,
            flags: VERIFY_AUDIO_ECHOGRAM,
            route_port: PORT_AUDIO,
            priority: VerifierPriority::High,
            surprise_q16: 0,
            confidence_q16: u16::MAX,
        }
    );

    // Exact threshold boundary fast-commits; threshold + 1 escalates; 2x threshold is Critical.
    assert!(matches!(
        d.dispatch_event(&make_event(
            21,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            1000,
            u16::MAX,
            VERIFY_NONE,
            50_000
        )),
        DispatchOutcome::FastCommit {
            domain: JepaDomain::RayHouse,
            route_port: PORT_RAY,
            surprise_q16: 1000,
            ..
        }
    ));
    assert_eq!(
        d.dispatch_event(&make_event(
            22,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            1001,
            u16::MAX,
            VERIFY_NONE,
            100
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::RayHouse,
            flags: VERIFY_NONE,
            route_port: PORT_RAY,
            priority: VerifierPriority::Normal,
            surprise_q16: 1001,
            confidence_q16: u16::MAX,
        }
    );
    assert_eq!(
        d.dispatch_event(&make_event(
            23,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            1001,
            100,
            VERIFY_NONE,
            100
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::RayHouse,
            flags: VERIFY_NONE,
            route_port: PORT_RAY,
            priority: VerifierPriority::High,
            surprise_q16: 1001,
            confidence_q16: 100,
        }
    );
    assert_eq!(
        d.dispatch_event(&make_event(
            24,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            2000,
            u16::MAX,
            VERIFY_NONE,
            100
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::RayHouse,
            flags: VERIFY_NONE,
            route_port: PORT_RAY,
            priority: VerifierPriority::Critical,
            surprise_q16: 2000,
            confidence_q16: u16::MAX,
        }
    );

    // Even when surprise threshold is u32::MAX, mandatory verifier flags STILL cannot be bypassed.
    let sandbox = CompartmentSandbox::isolated(1, 2).expect("sandbox");
    let mut max_thresh = JepaBusDispatcher::new_isolated_staging(TEST_SALT, u32::MAX, &sandbox)
        .expect("dispatcher");
    max_thresh.register_service(SVC_RAY, PORT_RAY, ro);
    assert!(matches!(
        max_thresh.dispatch_event(&make_event(
            15,
            JepaDomain::RayHouse,
            pkt,
            0x7777,
            0,
            u16::MAX,
            VERIFY_RAY_ENERGY_CONSERVED,
            1
        )),
        DispatchOutcome::NeedsVerifier {
            flags: VERIFY_RAY_ENERGY_CONSERVED,
            ..
        }
    ));

    let ray_st = d.domain_stats(JepaDomain::RayHouse);
    assert_eq!(ray_st.accepted, 11);
    assert_eq!(ray_st.fast_commits, 1);
    assert_eq!(ray_st.verifier_escalations, 10);
    assert_eq!(ray_st.max_surprise_q16, 2000);
    assert_eq!(
        d.total_stats().accepted,
        d.total_stats().fast_commits + d.total_stats().verifier_escalations
    );
}

#[test]
fn ring_draining_respects_bounds_and_order() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x9999, TEST_SALT);

    let s_ring: SurpriseRing<8> = SurpriseRing::new();
    for i in 0..4u64 {
        let ev = make_event(
            100 + i,
            JepaDomain::RayHouse,
            pkt,
            0x9999,
            (i as u32) * 500,
            50_000,
            VERIFY_NONE,
            10,
        );
        assert!(s_ring.try_push(&ev));
    }

    let mut seen = Vec::new();
    let popped = d.drain_surprise_ring(&s_ring, 2, |out| seen.push(out));
    assert_eq!(popped, 2);
    assert!(matches!(seen[0], DispatchOutcome::FastCommit { surprise_q16: 0, .. }));
    assert!(matches!(seen[1], DispatchOutcome::FastCommit { surprise_q16: 500, .. }));

    let popped_rest = d.drain_surprise_ring(&s_ring, 8, |out| seen.push(out));
    assert_eq!(popped_rest, 2);
    assert!(matches!(seen[2], DispatchOutcome::FastCommit { surprise_q16: 1000, .. }));
    assert!(matches!(seen[3], DispatchOutcome::NeedsVerifier { surprise_q16: 1500, .. }));

    let t_ring: TelepathyRing<4> = TelepathyRing::new();
    assert!(t_ring.try_push(pkt));
    let mut t_seen = Vec::new();
    let t_popped = d.drain_telepathy_ring(
        &t_ring,
        JepaDomain::RayHouse,
        200,
        VERIFY_RAY_ENERGY_CONSERVED,
        4,
        |out| t_seen.push(out),
    );
    assert_eq!(t_popped, 1);
    assert!(matches!(
        t_seen[0],
        DispatchOutcome::NeedsVerifier {
            flags: VERIFY_RAY_ENERGY_CONSERVED,
            ..
        }
    ));
}

#[test]
fn thermal_dvfs_mapping_and_advisory_publish_validate_fallback() {
    let policy = NightlyThermalPolicy::default();

    // Burst: AC + active + Performance + >=10C margin + >=2x headroom.
    let mut t = base_telemetry();
    t.power_profile = AcpiPowerProfile::Performance;
    t.thermal_budget_mw = 45_000;
    t.current_package_mw = 15_000;
    t.hottest_temp_mc = 65_000;
    assert_eq!(dvfs_phase_from_thermal(&t, &policy), DvfsPhase::Burst);

    // Prefill: AC + active + Balanced + >=5C margin.
    t = base_telemetry();
    assert_eq!(dvfs_phase_from_thermal(&t, &policy), DvfsPhase::Prefill);

    // Decode: AC + active + hot (<5C margin) or BatterySaver or idle>=min_idle_ms.
    t.hottest_temp_mc = 75_000;
    assert_eq!(dvfs_phase_from_thermal(&t, &policy), DvfsPhase::Decode);
    t = base_telemetry();
    t.power_profile = AcpiPowerProfile::BatterySaver;
    assert_eq!(dvfs_phase_from_thermal(&t, &policy), DvfsPhase::Decode);
    t = base_telemetry();
    t.user_active = false;
    t.idle_ms = policy.min_idle_ms;
    assert_eq!(dvfs_phase_from_thermal(&t, &policy), DvfsPhase::Decode);

    // Idle: sleeping, critical, ceiling exceeded, low headroom, short idle, low battery.
    let mut t_sleep = base_telemetry();
    t_sleep.sleeping = true;
    assert_eq!(dvfs_phase_from_thermal(&t_sleep, &policy), DvfsPhase::Idle);

    let mut t_crit = base_telemetry();
    t_crit.thermal_critical = true;
    assert_eq!(dvfs_phase_from_thermal(&t_crit, &policy), DvfsPhase::Idle);

    let mut t_hot = base_telemetry();
    t_hot.hottest_temp_mc = policy.thermal_ceiling_mc + 1;
    assert_eq!(dvfs_phase_from_thermal(&t_hot, &policy), DvfsPhase::Idle);

    let mut t_headroom = base_telemetry();
    t_headroom.current_package_mw = t_headroom.thermal_budget_mw - 1000;
    assert_eq!(dvfs_phase_from_thermal(&t_headroom, &policy), DvfsPhase::Idle);

    let mut t_batt_low = base_telemetry();
    t_batt_low.on_ac = false;
    t_batt_low.battery_percent = Some(15);
    assert_eq!(dvfs_phase_from_thermal(&t_batt_low, &policy), DvfsPhase::Idle);

    // Battery active (>20%, Balanced) -> Decode.
    let mut t_batt_ok = base_telemetry();
    t_batt_ok.on_ac = false;
    t_batt_ok.battery_percent = Some(80);
    assert_eq!(dvfs_phase_from_thermal(&t_batt_ok, &policy), DvfsPhase::Decode);

    // Extreme integer boundary values never overflow.
    let mut t_min = base_telemetry();
    t_min.hottest_temp_mc = i32::MIN;
    t_min.thermal_budget_mw = u32::MAX;
    t_min.current_package_mw = 0;
    t_min.power_profile = AcpiPowerProfile::Performance;
    assert_eq!(dvfs_phase_from_thermal(&t_min, &policy), DvfsPhase::Burst);

    // Publish + atomic load + validate + stale/future/corrupt/disabled fallback.
    let d = make_dispatcher();
    let slot = AtomicPolicySlot::new();
    assert!(slot.try_load().is_none());

    let hint = AdvisoryHint {
        epoch: 42,
        core_hint: 3,
        max_staleness: 5,
        prefetch_lba: 0x1000,
        prefetch_pages: 8,
        ray_spp_budget: 4,
        burst_class: BurstClass::RealTimeMedia,
        confidence_q16: 60_000,
        flags: 0,
    };

    let published = d.publish_advisory(&slot, hint, &base_telemetry(), &policy);
    let loaded = slot.try_load().expect("atomic load published slot");
    assert_eq!(loaded, published);

    let decision = loaded
        .validate_or_fallback(47, 16, 40_000, 16, 16)
        .expect("valid within staleness window");
    assert_eq!(decision.dvfs_phase, DvfsPhase::Prefill);
    assert_eq!(decision.burst_class, BurstClass::RealTimeMedia);
    assert_eq!(decision.prefetch_pages, 8);
    assert_eq!(decision.ray_spp_budget, 4);

    assert_eq!(
        loaded.validate_or_fallback(48, 16, 40_000, 16, 16),
        Err(FallbackReason::StaleEpoch)
    );
    assert_eq!(
        loaded.validate_or_fallback(41, 16, 40_000, 16, 16),
        Err(FallbackReason::FutureEpoch)
    );
    let mut corrupt = loaded;
    corrupt.ray_spp_budget ^= 1;
    assert_eq!(
        corrupt.validate_or_fallback(42, 16, 40_000, 16, 16),
        Err(FallbackReason::ChecksumMismatch)
    );

    // Thermal critical and insufficient headroom both force Idle, clear prefetch/SPP, set flag.
    for throttled_tel in [&t_crit, &t_headroom] {
        let throttled = d.publish_advisory(&slot, hint, throttled_tel, &policy);
        let throttled_dec = throttled
            .validate_or_fallback(42, 16, 40_000, 16, 16)
            .expect("throttled slot still valid");
        assert_eq!(throttled_dec.dvfs_phase, DvfsPhase::Idle);
        assert_eq!(throttled_dec.prefetch_pages, 0);
        assert_eq!(throttled_dec.ray_spp_budget, 0);
        assert_ne!(throttled_dec.flags & ADVISORY_FLAG_THERMAL_THROTTLE, 0);
    }
}

#[test]
fn bench_s1_jepa_bus_100k_events() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x55AA, TEST_SALT);
    let mut fast_ev = make_event(1, JepaDomain::RayHouse, pkt, 0x55AA, 400, 62_000, VERIFY_NONE, 100);
    let mut ver_ev = make_event(
        2,
        JepaDomain::RayHouse,
        pkt,
        0x55AA,
        200,
        65_000,
        VERIFY_RAY_ENERGY_CONSERVED,
        100,
    );

    // Warmup (monotonic epochs through the real anti-replay window).
    let mut epoch = 1u64;
    for i in 0..1_000u64 {
        let ev = if i & 3 == 0 {
            ver_ev.epoch = epoch;
            &ver_ev
        } else {
            fast_ev.epoch = epoch;
            &fast_ev
        };
        epoch += 1;
        black_box(d.dispatch_event(black_box(ev)));
    }

    const N: usize = 100_000;
    let start = Instant::now();
    for i in 0..N {
        let ev = if i & 3 == 0 {
            ver_ev.epoch = epoch;
            &ver_ev
        } else {
            fast_ev.epoch = epoch;
            &fast_ev
        };
        epoch += 1;
        black_box(d.dispatch_event(black_box(ev)));
    }
    let elapsed = start.elapsed();
    let ns_per_event = elapsed.as_nanos() as f64 / N as f64;
    println!(
        "BENCH s1_jepa_bus: {ns_per_event:.1} ns/event ({N} events in {:.2} ms)",
        elapsed.as_secs_f64() * 1000.0
    );

    let st = d.domain_stats(JepaDomain::RayHouse);
    assert_eq!(st.accepted, (N + 1_000) as u64);
    assert_eq!(st.fast_commits + st.verifier_escalations, st.accepted);
}

#[test]
fn per_domain_salt_isolates_ursula_and_audio_even_unregistered() {
    // Boundary check on derive_domain_salt
    assert!(derive_domain_salt(b"", JepaDomain::AudioPms).is_none());
    assert!(derive_domain_salt(&[0x5Au8; MAX_DOMAIN_SALT_LEN + 1], JepaDomain::AudioPms).is_none());
    let s_audio = derive_domain_salt(TEST_SALT, JepaDomain::AudioPms).expect("audio salt");
    let s_voice = derive_domain_salt(TEST_SALT, JepaDomain::VoiceUrsula).expect("voice salt");
    assert_ne!(s_audio, s_voice);

    // Master-salt max length (52B) derives cleanly in a single BLAKE3 block.
    assert!(derive_domain_salt(&[0x33u8; MAX_DOMAIN_SALT_LEN], JepaDomain::VoiceUrsula).is_some());

    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;

    // Packet signed for VoiceUrsula on an UNREGISTERED service (240) replayed as AudioPms fails auth
    // (before gate routing is even consulted).
    let pkt_voice_unreg = make_packet(JepaDomain::VoiceUrsula, 240, ro, 0xCAFE, TEST_SALT);
    assert_eq!(
        d.dispatch_event(&make_event(
            1,
            JepaDomain::AudioPms,
            pkt_voice_unreg,
            0xCAFE,
            100,
            65_535,
            VERIFY_NONE,
            10,
        )),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::AudioPms
        }
    );

    // Same cross-domain replay on a wildcard-domain registered service (SVC_RAY) also fails auth.
    let pkt_audio_ray = make_packet(JepaDomain::AudioPms, SVC_RAY, ro, 0xBEEF, TEST_SALT);
    assert_eq!(
        d.dispatch_event(&make_event(
            2,
            JepaDomain::VoiceUrsula,
            pkt_audio_ray,
            0xBEEF,
            100,
            65_535,
            VERIFY_NONE,
            10,
        )),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::VoiceUrsula
        }
    );

    // Raw un-derived master salt is also rejected.
    let raw_pkt = TelepathyPacket::encode_quantized(
        [1, -2, 3, -4, 5, -6, 7, -8, 0, 2, -3, 4],
        0x3C00,
        SVC_AUDIO,
        ro,
        0x1111,
        TEST_SALT,
    )
    .expect("encode raw");
    assert_eq!(
        d.dispatch_event(&make_event(
            3,
            JepaDomain::AudioPms,
            raw_pkt,
            0x1111,
            0,
            65_535,
            VERIFY_NONE,
            10,
        )),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::AudioPms
        }
    );
}

#[test]
fn domain_stats_tracks_surprise_per_mj_watermark_safely() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x2468, TEST_SALT);

    // Zero energy_budget must not divide by zero or poison max_surprise_per_mj_q16.
    assert!(matches!(
        d.dispatch_event(&make_event(1, JepaDomain::RayHouse, pkt, 0x2468, 900, 65_535, VERIFY_NONE, 0)),
        DispatchOutcome::FastCommit { .. }
    ));
    let st0 = d.domain_stats(JepaDomain::RayHouse);
    assert_eq!(st0.max_surprise_q16, 900);
    assert_eq!(st0.max_surprise_per_mj_q16, 0);

    // Normal Q16.16 ratios:
    //   1000 / 4 == 250.0  -> 250 << 16 (16_384_000)
    //    800 / 2 == 400.0  -> 400 << 16 (26_214_400)
    let _ = d.dispatch_event(&make_event(
        2,
        JepaDomain::RayHouse,
        pkt,
        0x2468,
        1000,
        65_535,
        VERIFY_NONE,
        4,
    ));
    assert_eq!(
        d.domain_stats(JepaDomain::RayHouse).max_surprise_per_mj_q16,
        250 << 16
    );

    let _ = d.dispatch_event(&make_event(
        3,
        JepaDomain::RayHouse,
        pkt,
        0x2468,
        800,
        65_535,
        VERIFY_NONE,
        2,
    ));
    assert_eq!(
        d.domain_stats(JepaDomain::RayHouse).max_surprise_per_mj_q16,
        400 << 16
    );

    // Rejected event must not poison watermark.
    let mut bad_pkt = pkt;
    bad_pkt.0[0] ^= 0xFF;
    assert_eq!(
        d.dispatch_event(&make_event(
            4,
            JepaDomain::RayHouse,
            bad_pkt,
            0x2468,
            u32::MAX,
            65_535,
            VERIFY_NONE,
            1,
        )),
        DispatchOutcome::RejectedAuth {
            domain: JepaDomain::RayHouse
        }
    );
    assert_eq!(
        d.domain_stats(JepaDomain::RayHouse).max_surprise_per_mj_q16,
        400 << 16
    );
    assert_eq!(d.total_stats().max_surprise_per_mj_q16, 400 << 16);

    // G15: small fractional ratio (surprise_q16 < energy_budget) must preserve Q16.16 precision
    // instead of truncating to 0: (1 << 16) / 4 == 16_384 (0.25 in Q16.16).
    let mut frac_d = make_dispatcher();
    assert!(matches!(
        frac_d.dispatch_event(&make_event(1, JepaDomain::RayHouse, pkt, 0x2468, 1, 65_535, VERIFY_NONE, 4)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert_eq!(
        frac_d.domain_stats(JepaDomain::RayHouse).max_surprise_per_mj_q16,
        16_384
    );

    // G15: huge ratio saturates cleanly to u32::MAX instead of wrapping/overflowing.
    assert!(matches!(
        frac_d.dispatch_event(&make_event(
            2,
            JepaDomain::RayHouse,
            pkt,
            0x2468,
            u32::MAX,
            65_535,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::NeedsVerifier { .. }
    ));
    assert_eq!(
        frac_d.domain_stats(JepaDomain::RayHouse).max_surprise_per_mj_q16,
        u32::MAX
    );
}

#[test]
fn g1_anti_replay_and_max_epoch_poisoning_protection() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0x1357, TEST_SALT);

    // Poisoning attempt with u64::MAX as the VERY first event must be rejected without
    // poisoning max_epoch_seen or locking out subsequent normal epochs.
    assert_eq!(
        d.dispatch_event(&make_event(
            u64::MAX,
            JepaDomain::RayHouse,
            pkt,
            0x1357,
            100,
            65_535,
            VERIFY_NONE,
            10
        )),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );
    assert_eq!(d.max_epoch_seen(), 0);
    assert_eq!(d.domain_stats(JepaDomain::RayHouse).accepted, 0);
    assert_eq!(d.domain_stats(JepaDomain::RayHouse).rejected_gate, 1);

    // Valid initial epoch (100) succeeds after poisoning attempt.
    assert!(matches!(
        d.dispatch_event(&make_event(100, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert_eq!(d.max_epoch_seen(), 100);

    // Duplicate replay of epoch 100 is rejected.
    assert_eq!(
        d.dispatch_event(&make_event(100, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );

    // Advance to epoch 200; unseen out-of-order epoch 137 (diff=63) is accepted once then rejected.
    assert!(matches!(
        d.dispatch_event(&make_event(200, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert!(matches!(
        d.dispatch_event(&make_event(137, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert_eq!(
        d.dispatch_event(&make_event(137, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );

    // Stale epoch 136 (diff=64 >= REPLAY_WINDOW_BITS) is rejected.
    assert_eq!(
        d.dispatch_event(&make_event(136, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );

    // Out-of-window forward jump (u64::MAX and 200 + DEFAULT_MAX_EPOCH_JUMP + 1) cannot poison state.
    for poisoned in [u64::MAX, 200 + DEFAULT_MAX_EPOCH_JUMP + 1] {
        assert_eq!(
            d.dispatch_event(&make_event(
                poisoned,
                JepaDomain::RayHouse,
                pkt,
                0x1357,
                100,
                65_535,
                VERIFY_NONE,
                10
            )),
            DispatchOutcome::RejectedGate {
                domain: JepaDomain::RayHouse,
                fault_bits: FAULT_ANCHOR,
            }
        );
    }
    assert_eq!(d.max_epoch_seen(), 200);

    // Next valid epoch 201 still commits cleanly.
    assert!(matches!(
        d.dispatch_event(&make_event(201, JepaDomain::RayHouse, pkt, 0x1357, 100, 65_535, VERIFY_NONE, 10)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert_eq!(d.max_epoch_seen(), 201);

    // Explicit expected_epoch window admits high starting epochs (e.g. timestamp) while
    // rejecting jumps past max_epoch_jump and replays.
    let sandbox = CompartmentSandbox::isolated(1, 2).expect("sandbox");
    let mut win_d = JepaBusDispatcher::new_isolated_staging(TEST_SALT, 1000, &sandbox)
        .expect("dispatcher")
        .with_epoch_window(1_000_000, 32);
    win_d.register_service(SVC_RAY, PORT_RAY, ro);
    assert!(matches!(
        win_d.dispatch_event(&make_event(1_000_000, JepaDomain::RayHouse, pkt, 0x1357, 10, 65_535, VERIFY_NONE, 1)),
        DispatchOutcome::FastCommit { .. }
    ));
    assert_eq!(
        win_d.dispatch_event(&make_event(1_000_033, JepaDomain::RayHouse, pkt, 0x1357, 10, 65_535, VERIFY_NONE, 1)),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );
    assert_eq!(
        win_d.dispatch_event(&make_event(1_000_000 - 64, JepaDomain::RayHouse, pkt, 0x1357, 10, 65_535, VERIFY_NONE, 1)),
        DispatchOutcome::RejectedGate {
            domain: JepaDomain::RayHouse,
            fault_bits: FAULT_ANCHOR,
        }
    );
    win_d.set_expected_epoch(1_000_040);
    assert!(matches!(
        win_d.dispatch_event(&make_event(1_000_040, JepaDomain::RayHouse, pkt, 0x1357, 10, 65_535, VERIFY_NONE, 1)),
        DispatchOutcome::FastCommit { .. }
    ));

    // Multi-packet drain_telepathy_ring assigns sequential epochs so batch drain never self-replays.
    let t_ring: TelepathyRing<4> = TelepathyRing::new();
    assert!(t_ring.try_push(pkt));
    assert!(t_ring.try_push(pkt));
    assert!(t_ring.try_push(pkt));
    let mut batch_outcomes = Vec::new();
    let drained = d.drain_telepathy_ring(
        &t_ring,
        JepaDomain::RayHouse,
        300,
        VERIFY_NONE,
        4,
        |o| batch_outcomes.push(o),
    );
    assert_eq!(drained, 3);
    assert!(batch_outcomes
        .iter()
        .all(|o| matches!(o, DispatchOutcome::FastCommit { .. })));
    assert_eq!(d.max_epoch_seen(), 302);
}

#[test]
fn g2_tampered_zero_verifier_flags_cannot_bypass_domain_mandatory_verifier() {
    let mut d = make_dispatcher();
    let ro = CAP_BASE_WEIGHTS_READ as u8;
    let rw = (CAP_BASE_WEIGHTS_READ | CAP_STAGING_SCRATCH_RW) as u8;

    // Register services for all 5 high-integrity domains (OsKernel, CodeAst, AudioPms,
    // VoiceUrsula, ThermalDvfs) and verify default_domain_mandatory_verifier is non-zero
    // and tampering ev.verifier_flags = 0 / ev.surprise_q16 = 0 cannot downgrade to FastCommit.
    let high_integrity: [(JepaDomain, u8, u8, u8); 5] = [
        (JepaDomain::OsKernel, SVC_KERNEL, PORT_KERNEL, rw),
        (JepaDomain::CodeAst, 20, 20, ro),
        (JepaDomain::AudioPms, SVC_AUDIO, PORT_AUDIO, ro),
        (JepaDomain::VoiceUrsula, SVC_VOICE, PORT_VOICE, ro),
        (JepaDomain::ThermalDvfs, 21, 21, ro),
    ];
    d.register_domain_service(20, JepaDomain::CodeAst, 20, ro);
    d.register_domain_service(21, JepaDomain::ThermalDvfs, 21, ro);

    for (idx, (domain, svc, port, caps)) in high_integrity.into_iter().enumerate() {
        let want_flags = default_domain_mandatory_verifier(domain);
        assert_ne!(want_flags, VERIFY_NONE, "{domain:?} must fail closed by default");
        let pkt = make_packet(domain, svc, caps, 0xABCD, TEST_SALT);
        let tampered_ev = make_event(
            10 + idx as u64,
            domain,
            pkt,
            0xABCD,
            0,         // attacker zeroed outer surprise_q16
            u16::MAX,  // attacker maxed outer confidence_q16
            VERIFY_NONE, // attacker zeroed outer verifier_flags
            1,
        );
        match d.dispatch_event(&tampered_ev) {
            DispatchOutcome::NeedsVerifier {
                domain: got_dom,
                flags,
                route_port,
                ..
            } => {
                assert_eq!(got_dom, domain);
                assert_eq!(route_port, port);
                assert_ne!(flags & want_flags, 0);
                assert_eq!(flags, want_flags);
            }
            other => panic!("high-integrity domain {domain:?} downgraded: {other:?}"),
        }
    }

    // Even on RayHouse (no default mandatory verifier), registering domain_mandatory_verifier
    // prevents zeroed outer ev.verifier_flags / ev.surprise_q16 from downgrading to FastCommit.
    d.set_domain_mandatory_verifier(JepaDomain::RayHouse, VERIFY_RAY_ENERGY_CONSERVED);
    let ray_pkt = make_packet(JepaDomain::RayHouse, SVC_RAY, ro, 0xDEAD, TEST_SALT);
    assert!(matches!(
        d.dispatch_event(&make_event(
            50,
            JepaDomain::RayHouse,
            ray_pkt,
            0xDEAD,
            0,
            u16::MAX,
            VERIFY_NONE,
            1
        )),
        DispatchOutcome::NeedsVerifier {
            domain: JepaDomain::RayHouse,
            flags: VERIFY_RAY_ENERGY_CONSERVED,
            ..
        }
    ));
}
