// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use sex_kernel_rules::advisory::{
    AdvisoryMode, AdvisoryPolicySlot, AdvisorySlot, AdvisorySwitch, BurstClass, CoreAdvisoryState,
    DvfsPhase, FallbackReason, ADVISORY_SLOT_BYTES, DEFAULT_MAX_PREFETCH_PAGES, DEFAULT_MAX_SPP,
    DEFAULT_MIN_CONFIDENCE_Q16, MAX_ADVISORY_STREAK, MAX_BURST_CLASS, MAX_DVFS_PHASE,
};

fn make_valid_slot(epoch: u64, core_hint: u16) -> AdvisorySlot {
    AdvisorySlot {
        epoch,
        prefetch_lba: 0x1234_5678_9ABC_DEF0,
        core_hint,
        max_staleness: 8,
        prefetch_pages: 4,
        ray_spp_budget: 4,
        burst_class: 1,
        dvfs_phase: 1,
        confidence_q16: 50_000,
        flags: 0xA5A5_0001,
        checksum: 0,
        reserved: [0xFFu8; 28],
    }
    .seal()
}

/// Independent reference checksum formula transcribed from `crates/sex-soma-abi/src/policy.rs`.
fn soma_abi_reference_checksum(s: &AdvisorySlot) -> u32 {
    let mut h = 0x9E37_79B9u32;
    h ^= s.epoch as u32;
    h = h.rotate_left(7) ^ (s.epoch >> 32) as u32;
    h ^= s.prefetch_lba as u32;
    h = h.rotate_left(11) ^ (s.prefetch_lba >> 32) as u32;
    h ^= ((s.core_hint as u32) << 16) | (s.max_staleness as u32);
    h = h.rotate_left(5) ^ (((s.prefetch_pages as u32) << 16) | (s.ray_spp_budget as u32));
    h ^= ((s.burst_class as u32) << 24)
        | ((s.dvfs_phase as u32) << 16)
        | (s.confidence_q16 as u32);
    h = h.rotate_left(13) ^ s.flags;
    h ^ 0x5A5A_A5A5
}

#[test]
fn slot_layout_matches_soma_abi() {
    assert_eq!(ADVISORY_SLOT_BYTES, 64);
    assert_eq!(size_of::<AdvisorySlot>(), 64);
    assert_eq!(size_of::<AdvisoryPolicySlot>(), 64);
    assert_eq!(align_of::<AdvisorySlot>(), 64);
    assert_eq!(align_of::<AdvisoryPolicySlot>(), 64);
    assert_eq!(BurstClass::Unknown as u8, 0);
    assert_eq!(BurstClass::Interactive as u8, 1);
    assert_eq!(BurstClass::SteadyStream as u8, 2);
    assert_eq!(BurstClass::BatchCompute as u8, 3);
    assert_eq!(BurstClass::RealTimeMedia as u8, MAX_BURST_CLASS);
    assert_eq!(DvfsPhase::Idle as u8, 0);
    assert_eq!(DvfsPhase::Decode as u8, 1);
    assert_eq!(DvfsPhase::Prefill as u8, 2);
    assert_eq!(DvfsPhase::Burst as u8, MAX_DVFS_PHASE);
    assert_eq!(offset_of!(AdvisorySlot, epoch), 0);
    assert_eq!(offset_of!(AdvisorySlot, prefetch_lba), 8);
    assert_eq!(offset_of!(AdvisorySlot, core_hint), 16);
    assert_eq!(offset_of!(AdvisorySlot, max_staleness), 18);
    assert_eq!(offset_of!(AdvisorySlot, prefetch_pages), 20);
    assert_eq!(offset_of!(AdvisorySlot, ray_spp_budget), 22);
    assert_eq!(offset_of!(AdvisorySlot, burst_class), 24);
    assert_eq!(offset_of!(AdvisorySlot, dvfs_phase), 25);
    assert_eq!(offset_of!(AdvisorySlot, confidence_q16), 26);
    assert_eq!(offset_of!(AdvisorySlot, flags), 28);
    assert_eq!(offset_of!(AdvisorySlot, checksum), 32);
    assert_eq!(offset_of!(AdvisorySlot, reserved), 36);
    assert_eq!(make_valid_slot(42, 3).reserved, [0u8; 28]);
}

#[test]
fn checksum_bit_exact_parity_with_soma_abi() {
    let cases = [
        AdvisorySlot::disabled().seal(),
        make_valid_slot(1, 0),
        make_valid_slot(u64::MAX, u16::MAX),
        AdvisorySlot {
            epoch: 0xDEAD_BEEF_CAFE_BABE,
            prefetch_lba: 0x0123_4567_89AB_CDEF,
            core_hint: 7,
            max_staleness: 255,
            prefetch_pages: 16,
            ray_spp_budget: 8,
            burst_class: MAX_BURST_CLASS,
            dvfs_phase: MAX_DVFS_PHASE,
            confidence_q16: 65_535,
            flags: 0xFFFF_FFFF,
            checksum: 0,
            reserved: [0x5Au8; 28],
        }
        .seal(),
    ];
    for slot in cases {
        let want = soma_abi_reference_checksum(&slot);
        assert_eq!(slot.compute_checksum(), want);
        assert_eq!(slot.checksum, want);
        assert_eq!(slot.reserved, [0u8; 28]);
    }
    let base = make_valid_slot(10, 2);
    for s in [base; 10].into_iter().enumerate().map(|(i, mut s)| {
        match i {
            0 => s.epoch ^= 1,
            1 => s.prefetch_lba ^= 1,
            2 => s.core_hint ^= 1,
            3 => s.max_staleness ^= 1,
            4 => s.prefetch_pages ^= 1,
            5 => s.ray_spp_budget ^= 1,
            6 => s.burst_class ^= 1,
            7 => s.dvfs_phase ^= 1,
            8 => s.confidence_q16 ^= 1,
            _ => s.flags ^= 1,
        }
        s
    }) {
        assert_ne!(s.compute_checksum(), base.checksum);
    }
}

#[test]
fn validate_slot_covers_all_fallback_reasons_and_u64_max() {
    let valid = make_valid_slot(100, 1);
    assert_eq!(valid.validate_defaults(100, 8), Ok(1));
    assert_eq!(valid.validate_defaults(108, 8), Ok(1));
    assert_eq!(valid.validate_defaults(109, 8), Err(FallbackReason::StaleEpoch));
    assert_eq!(valid.validate_defaults(99, 8), Err(FallbackReason::FutureEpoch));
    assert_eq!(
        AdvisorySlot::disabled().validate_defaults(100, 8),
        Err(FallbackReason::ChecksumMismatch)
    );
    assert_eq!(
        AdvisorySlot::disabled().seal().validate_defaults(100, 8),
        Err(FallbackReason::Disabled)
    );
    let mut corrupt_disabled = AdvisorySlot::disabled().seal();
    corrupt_disabled.checksum ^= 1;
    assert_eq!(
        corrupt_disabled.validate_defaults(100, 8),
        Err(FallbackReason::ChecksumMismatch)
    );

    let mut bad_ck = valid;
    bad_ck.checksum ^= 0x0001_0000;
    assert_eq!(bad_ck.validate_defaults(100, 8), Err(FallbackReason::ChecksumMismatch));

    assert_eq!(valid.validate_defaults(100, 0), Err(FallbackReason::InvalidCore));
    assert_eq!(make_valid_slot(100, 8).validate_defaults(100, 8), Err(FallbackReason::InvalidCore));

    let mut bad_burst = valid;
    bad_burst.burst_class = MAX_BURST_CLASS + 1;
    assert_eq!(bad_burst.seal().validate_defaults(100, 8), Err(FallbackReason::InvalidEnum));

    let mut bad_dvfs = valid;
    bad_dvfs.dvfs_phase = MAX_DVFS_PHASE + 1;
    assert_eq!(bad_dvfs.seal().validate_defaults(100, 8), Err(FallbackReason::InvalidEnum));

    let mut low_conf = valid;
    low_conf.confidence_q16 = DEFAULT_MIN_CONFIDENCE_Q16 - 1;
    assert_eq!(low_conf.seal().validate_defaults(100, 8), Err(FallbackReason::LowConfidence));

    let mut bad_pf = valid;
    bad_pf.prefetch_pages = DEFAULT_MAX_PREFETCH_PAGES + 1;
    assert_eq!(
        bad_pf.seal().validate_defaults(100, 8),
        Err(FallbackReason::PrefetchOutOfBounds)
    );

    let mut bad_spp = valid;
    bad_spp.ray_spp_budget = DEFAULT_MAX_SPP + 1;
    assert_eq!(bad_spp.seal().validate_defaults(100, 8), Err(FallbackReason::InvalidSppBudget));

    let max_slot = make_valid_slot(u64::MAX, 2);
    assert_eq!(max_slot.validate_defaults(u64::MAX, 4), Ok(2));
    assert_eq!(max_slot.validate_defaults(0, 4), Err(FallbackReason::FutureEpoch));
    assert_eq!(
        make_valid_slot(0, 2).validate_defaults(u64::MAX, 4),
        Err(FallbackReason::StaleEpoch)
    );
}

#[test]
fn advisory_switch_tri_state_and_fail_closed() {
    let sw = AdvisorySwitch::default();
    assert_eq!(sw.mode(), AdvisoryMode::Off);
    assert!(!sw.should_evaluate());
    assert_eq!(size_of::<AdvisorySwitch>(), 1);

    assert_eq!(sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow), Ok(AdvisoryMode::Shadow));
    assert!(sw.should_evaluate());
    assert!(!sw.is_on());

    assert_eq!(sw.transition(AdvisoryMode::Shadow, AdvisoryMode::On), Ok(AdvisoryMode::On));
    assert!(sw.is_on());
    assert_eq!(sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow), Err(AdvisoryMode::On));
    assert_eq!(sw.mode(), AdvisoryMode::On);

    sw.kill();
    assert_eq!(sw.mode(), AdvisoryMode::Off);

    for raw in 3u8..=u8::MAX {
        sw.store_raw(raw);
        assert_eq!(sw.raw(), raw);
        assert_eq!(sw.mode(), AdvisoryMode::Off);
        assert!(!sw.should_evaluate());
    }
}

#[test]
fn core_advisory_state_enforces_max_streak_16_and_ticks() {
    assert_eq!(MAX_ADVISORY_STREAK, 16);
    let mut state = CoreAdvisoryState::new();
    let valid = make_valid_slot(50, 5);

    assert_eq!(state.record_tick(10, 1), None);
    assert_eq!(state.record_tick(17, 2), Some(7));
    assert_eq!(state.record_tick(3, 3), Some(3u64.wrapping_sub(17)));

    let mut overrides = 0u32;
    let mut yields = 0u32;
    for i in 0..(17 * 4) {
        match state.evaluate_slot(&valid, 50, 8) {
            Ok(core) => {
                assert_eq!(core, 5);
                assert_ne!(i % 17, 16);
                overrides += 1;
            }
            Err(FallbackReason::StarvationGuard) => {
                assert_eq!(i % 17, 16);
                yields += 1;
            }
            Err(other) => panic!("unexpected fallback {other:?}"),
        }
    }
    assert_eq!(overrides, 64);
    assert_eq!(yields, 4);
    assert_eq!(state.accepted, 64);
    assert_eq!(state.fallbacks, 4);
    assert_eq!(state.last_fallback, Some(FallbackReason::StarvationGuard));

    // Rejection resets streak without counting a StarvationGuard.
    assert_eq!(state.evaluate_slot(&valid, 99, 8), Err(FallbackReason::StaleEpoch));
    assert_eq!(state.streak, 0);
    assert_eq!(state.last_fallback, Some(FallbackReason::StaleEpoch));
}
