// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use std::hint::black_box;
use std::time::Instant;

use sex_kernel_rules::advisory::{
    bucket_index, classify_burst_q8, classify_burst_ticks, select_core, AdvisoryBounds,
    AdvisoryConsumer, AdvisoryMode, AdvisoryPolicySlot, AdvisorySlot, AdvisorySwitch, BurstClass,
    DvfsPhase, FallbackReason, JepaDomain, PromoteBlock, ShadowBurstPredictor, ShadowGateConfig,
    ShadowRegretTracker, SurpriseEvent, TelepathyPacket, ADVISORY_SLOT_BYTES,
    DEFAULT_COOLDOWN_EPOCHS, MAX_ADVISORY_STREAK, PREDICTOR_BUCKETS, SURPRISE_EVENT_BYTES,
    TELEPATHY_PACKET_BYTES, VERIFY_AUDIO_ECHOGRAM, VERIFY_AUDIO_PHASE_PLV,
    VERIFY_COMPILER_OR_KANI, VERIFY_NONE, VERIFY_PKU_BOUNDS, VERIFY_RAY_ENERGY_CONSERVED,
    VERIFY_SCHED_DEADLINE,
};

fn make_valid_slot(epoch: u64, core_hint: u16) -> AdvisorySlot {
    AdvisorySlot {
        epoch,
        prefetch_lba: 0x1234_5678_9ABC_DEF0,
        core_hint,
        max_staleness: 8,
        prefetch_pages: 4,
        ray_spp_budget: 4,
        burst_class: BurstClass::Interactive as u8,
        dvfs_phase: DvfsPhase::Decode as u8,
        confidence_q16: 50_000,
        flags: 0xA5A5_0001,
        checksum: 0,
        reserved: [0xFFu8; 28],
    }
    .seal()
}

/// Independent reference checksum formula transcribed verbatim from
/// `crates/sex-soma-abi/src/policy.rs`.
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
fn slot_layout_and_words_roundtrip() {
    assert_eq!(ADVISORY_SLOT_BYTES, 64);
    assert_eq!(TELEPATHY_PACKET_BYTES, 16);
    assert_eq!(SURPRISE_EVENT_BYTES, 64);
    assert_eq!(size_of::<AdvisoryPolicySlot>(), ADVISORY_SLOT_BYTES);
    assert_eq!(size_of::<AdvisorySlot>(), ADVISORY_SLOT_BYTES);
    assert_eq!(align_of::<AdvisorySlot>(), ADVISORY_SLOT_BYTES);
    assert_eq!(size_of::<TelepathyPacket>(), TELEPATHY_PACKET_BYTES);
    assert_eq!(size_of::<SurpriseEvent>(), SURPRISE_EVENT_BYTES);
    assert_eq!(align_of::<SurpriseEvent>(), 64);
    assert_eq!(offset_of!(SurpriseEvent, epoch), 0);
    assert_eq!(offset_of!(SurpriseEvent, domain), 8);
    assert_eq!(offset_of!(SurpriseEvent, tile_or_id), 10);
    assert_eq!(offset_of!(SurpriseEvent, surprise_q16), 12);
    assert_eq!(offset_of!(SurpriseEvent, energy_budget), 16);
    assert_eq!(offset_of!(SurpriseEvent, confidence_q16), 20);
    assert_eq!(offset_of!(SurpriseEvent, verifier_flags), 22);
    assert_eq!(offset_of!(SurpriseEvent, hyp_fp16), 24);
    assert_eq!(offset_of!(SurpriseEvent, pad), 26);
    assert_eq!(offset_of!(SurpriseEvent, reserved), 28);
    assert_eq!(offset_of!(SurpriseEvent, latent_hash), 32);
    assert_eq!(offset_of!(SurpriseEvent, telepathy), 40);
    assert_eq!(offset_of!(SurpriseEvent, tail_reserved), 56);
    assert_eq!(JepaDomain::Unknown as u16, 0);
    assert_eq!(JepaDomain::OsKernel as u16, 1);
    assert_eq!(JepaDomain::CodeAst as u16, 2);
    assert_eq!(JepaDomain::AudioPms as u16, 3);
    assert_eq!(JepaDomain::VoiceUrsula as u16, 4);
    assert_eq!(JepaDomain::FaceGenny as u16, 5);
    assert_eq!(JepaDomain::RayHouse as u16, 6);
    assert_eq!(JepaDomain::ThermalDvfs as u16, 7);
    assert_eq!(VERIFY_NONE, 0);
    assert_eq!(VERIFY_COMPILER_OR_KANI, 1 << 0);
    assert_eq!(VERIFY_AUDIO_ECHOGRAM, 1 << 1);
    assert_eq!(VERIFY_AUDIO_PHASE_PLV, 1 << 2);
    assert_eq!(VERIFY_RAY_ENERGY_CONSERVED, 1 << 3);
    assert_eq!(VERIFY_SCHED_DEADLINE, 1 << 4);
    assert_eq!(VERIFY_PKU_BOUNDS, 1 << 5);
    assert_eq!(DvfsPhase::Idle as u8, 0);
    assert_eq!(DvfsPhase::Decode as u8, 1);
    assert_eq!(DvfsPhase::Prefill as u8, 2);
    assert_eq!(DvfsPhase::Burst as u8, 3);
    assert_eq!(BurstClass::Unknown as u8, 0);
    assert_eq!(BurstClass::Interactive as u8, 1);
    assert_eq!(BurstClass::SteadyStream as u8, 2);
    assert_eq!(BurstClass::BatchCompute as u8, 3);
    assert_eq!(BurstClass::RealTimeMedia as u8, 4);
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

    let slot = make_valid_slot(42, 3);
    assert_eq!(slot.reserved, [0u8; 28]);
    let words = slot.to_words();
    assert_eq!(words[5..8], [0, 0, 0]);
    assert_eq!(AdvisorySlot::from_words(words), slot);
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
            burst_class: BurstClass::RealTimeMedia as u8,
            dvfs_phase: DvfsPhase::Burst as u8,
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

    // Every single active field must perturb the checksum.
    let base = make_valid_slot(10, 2);
    let mut s = base;
    s.epoch ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.prefetch_lba ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.core_hint ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.max_staleness ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.prefetch_pages ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.ray_spp_budget ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.burst_class ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.dvfs_phase ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.confidence_q16 ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
    s = base;
    s.flags ^= 1;
    assert_ne!(s.compute_checksum(), base.checksum);
}

#[test]
fn all_fallback_reasons_covered() {
    let bounds = AdvisoryBounds {
        max_cores: 8,
        min_confidence_q16: 32_768,
        max_prefetch_pages: 16,
        max_spp: 8,
    };
    let mut consumer = AdvisoryConsumer::new(bounds);

    // 1. Disabled
    let disabled = AdvisorySlot::disabled();
    assert_eq!(consumer.evaluate(&disabled, 100), Err(FallbackReason::Disabled));

    // 2. ChecksumMismatch
    let mut bad_ck = make_valid_slot(100, 1);
    bad_ck.checksum ^= 0x0001_0000;
    assert_eq!(consumer.evaluate(&bad_ck, 100), Err(FallbackReason::ChecksumMismatch));

    // 3. FutureEpoch
    let valid = make_valid_slot(100, 1);
    assert_eq!(consumer.evaluate(&valid, 99), Err(FallbackReason::FutureEpoch));

    // 4. StaleEpoch (exact boundary passes, +1 fails)
    assert!(consumer.evaluate(&valid, 108).is_ok());
    assert_eq!(consumer.evaluate(&valid, 109), Err(FallbackReason::StaleEpoch));

    // 5. InvalidCore (core_hint >= max_cores and max_cores == 0)
    let bad_core = make_valid_slot(100, 8);
    assert_eq!(consumer.evaluate(&bad_core, 100), Err(FallbackReason::InvalidCore));
    assert_eq!(
        valid.validate_or_fallback(100, 0, 0, 16, 8),
        Err(FallbackReason::InvalidCore)
    );

    // 6. InvalidEnum (burst_class and dvfs_phase)
    let mut bad_burst = make_valid_slot(100, 1);
    bad_burst.burst_class = 5;
    bad_burst = bad_burst.seal();
    assert_eq!(consumer.evaluate(&bad_burst, 100), Err(FallbackReason::InvalidEnum));

    let mut bad_dvfs = make_valid_slot(100, 1);
    bad_dvfs.dvfs_phase = 4;
    bad_dvfs = bad_dvfs.seal();
    assert_eq!(consumer.evaluate(&bad_dvfs, 100), Err(FallbackReason::InvalidEnum));

    // 7. LowConfidence
    let mut low_conf = make_valid_slot(100, 1);
    low_conf.confidence_q16 = 32_767;
    low_conf = low_conf.seal();
    assert_eq!(consumer.evaluate(&low_conf, 100), Err(FallbackReason::LowConfidence));

    // 8. PrefetchOutOfBounds
    let mut bad_pf = make_valid_slot(100, 1);
    bad_pf.prefetch_pages = 17;
    bad_pf = bad_pf.seal();
    assert_eq!(consumer.evaluate(&bad_pf, 100), Err(FallbackReason::PrefetchOutOfBounds));

    // 9. InvalidSppBudget
    let mut bad_spp = make_valid_slot(100, 1);
    bad_spp.ray_spp_budget = 9;
    bad_spp = bad_spp.seal();
    assert_eq!(consumer.evaluate(&bad_spp, 100), Err(FallbackReason::InvalidSppBudget));

    // 10. StarvationGuard
    let mut c2 = AdvisoryConsumer::new(bounds);
    for _ in 0..MAX_ADVISORY_STREAK {
        assert!(c2.evaluate(&valid, 100).is_ok());
    }
    assert_eq!(c2.evaluate(&valid, 100), Err(FallbackReason::StarvationGuard));

    // 11. CircuitTripped
    let mut predictor = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    assert_eq!(predictor.observe(1, 1, 0, 1), None);
    for step in 0..32u64 {
        let ticks = if step % 2 == 0 { 64 } else { 1 };
        let _ = predictor.observe(1, ticks, step.wrapping_mul(4), 2 + step);
    }
    assert!(predictor.is_tripped());
    assert_eq!(
        c2.evaluate_guarded(&valid, 100, &predictor),
        Err(FallbackReason::CircuitTripped)
    );
    assert_eq!(c2.stats().last_fallback, Some(FallbackReason::CircuitTripped));
}

#[test]
fn starvation_guard_enforces_max_streak_16() {
    assert_eq!(MAX_ADVISORY_STREAK, 16);
    let mut consumer = AdvisoryConsumer::with_defaults(8);
    let valid = make_valid_slot(50, 5);
    let default_core = 2;

    let mut overrides = 0u32;
    let mut yields = 0u32;
    for i in 0..(17 * 6) {
        let (core, used) = consumer.select_core(&valid, 50, 8, default_core);
        if i % 17 == 16 {
            assert!(!used, "iteration {i} must force deterministic fallback");
            assert_eq!(core, default_core);
            assert_eq!(consumer.stats().last_fallback, Some(FallbackReason::StarvationGuard));
            yields += 1;
        } else {
            assert!(used, "iteration {i} should allow advisory");
            assert_eq!(core, 5);
            overrides += 1;
        }
    }
    assert_eq!(overrides, 96);
    assert_eq!(yields, 6);
    assert_eq!(consumer.stats().starvation_yields, 6);

    // Mid-streak wire rejection resets streak without triggering StarvationGuard.
    let mut c2 = AdvisoryConsumer::with_defaults(8);
    for _ in 0..10 {
        assert!(c2.evaluate(&valid, 50).is_ok());
    }
    assert_eq!(c2.evaluate(&valid, 99), Err(FallbackReason::StaleEpoch));
    assert_eq!(c2.stats().starvation_yields, 0);
    for _ in 0..16 {
        assert!(c2.evaluate(&valid, 50).is_ok());
    }
    assert_eq!(c2.evaluate(&valid, 50), Err(FallbackReason::StarvationGuard));
    assert_eq!(c2.stats().starvation_yields, 1);
}

#[test]
fn stateless_select_core_fallback_semantics() {
    let valid = make_valid_slot(10, 6);
    assert_eq!(select_core(&valid, 10, 8, 1), (6, true));
    assert_eq!(select_core(&valid, 18, 8, 1), (6, true));
    assert_eq!(select_core(&valid, 19, 8, 1), (1, false));
    assert_eq!(select_core(&valid, 10, 6, 3), (3, false));
    assert_eq!(select_core(&valid, 10, 0, 3), (3, false));
    assert_eq!(select_core(&AdvisorySlot::disabled(), 10, 8, 3), (3, false));

    let mut corrupt = valid;
    corrupt.flags ^= 1;
    assert_eq!(select_core(&corrupt, 10, 8, 4), (4, false));
}

#[test]
fn circuit_breaker_trip_cooldown_ambiguous_and_recovery() {
    let cooldown = 100u64;
    let mut p = ShadowBurstPredictor::new(cooldown);
    assert!(!p.is_tripped());
    assert_eq!(p.predict(7).class, BurstClass::Unknown);
    assert!(!p.predict(7).valid);

    // Cold-start first observation establishes Interactive baseline without counting error.
    assert_eq!(p.observe(7, 1, 10, 1), None);
    assert_eq!(p.predict(7).class, BurstClass::Interactive);
    assert!(p.predict(7).valid);

    // Alternately spike between Interactive (1) and BatchCompute (64) to trigger misses > 40%.
    let mut epoch = 2u64;
    for i in 0..32u64 {
        let ticks = if i % 2 == 0 { 64 } else { 1 };
        let _ = p.observe(7, ticks, 10 + i * 2, epoch);
        epoch += 1;
    }
    assert!(p.is_tripped());
    let trip_epoch = p.stats().trip_epoch;
    assert_eq!(p.stats().trips, 1);
    assert_eq!(p.predict(7).class, BurstClass::Unknown);
    assert!(p.predict(7).tripped);
    assert!(p.is_in_cooldown(trip_epoch + cooldown - 1));
    assert!(!p.is_in_cooldown(trip_epoch + cooldown));

    // Guarded consumer rejects advisory while breaker is tripped.
    let mut consumer = AdvisoryConsumer::with_defaults(8);
    let slot = make_valid_slot(trip_epoch + 1, 4);
    assert_eq!(consumer.select_core_guarded(&slot, trip_epoch + 1, 8, 0, &p), (0, false));
    assert_eq!(consumer.stats().last_fallback, Some(FallbackReason::CircuitTripped));

    // Perfect shadow samples DURING cooldown must NOT clear tripped state early.
    for i in 0..40u64 {
        let _ = p.observe(7, 1, 100 + i, trip_epoch + (i % (cooldown - 1)));
    }
    assert!(p.is_tripped());
    assert_eq!(p.stats().recoveries, 0);

    // Post-cooldown still noisy (>40% misses over 16 samples) must re-trip and extend cooldown.
    let probe_start = trip_epoch + cooldown;
    for i in 0..16u64 {
        let ticks = if i % 2 == 0 { 64 } else { 1 };
        let _ = p.observe(7, ticks, 200 + i, probe_start + i);
    }
    assert!(p.is_tripped());
    assert_eq!(p.stats().trips, 2);
    let trip2 = p.stats().trip_epoch;
    assert_eq!(trip2, probe_start + 15);

    // After second cooldown, enter ambiguous zone (4 misses / 16 = 25%), which must stay
    // tripped past 16 samples and recover once 4 more clean hits bring it to 4/20 = 20%.
    let mut p2 = ShadowBurstPredictor::new(cooldown);
    assert_eq!(p2.observe(9, 1, 0, 1), None);
    for i in 0..32u64 {
        let ticks = if i % 2 == 0 { 64 } else { 1 };
        let _ = p2.observe(9, ticks, i, 2 + i);
    }
    assert!(p2.is_tripped());
    let t2 = p2.stats().trip_epoch;
    // Settle bucket 9 to Interactive during cooldown.
    for i in 0..20u64 {
        let _ = p2.observe(9, 1, 50 + i, t2 + 1 + i);
    }
    assert!(p2.is_tripped());
    assert_eq!(p2.predict(9).class, BurstClass::Unknown);

    // Post-cooldown: 4 misses (1 miss per pair of spikes? Wait: 64 shifts EWMA, so use 3 ticks -> 1 tick boundary):
    // Check predictable class flips: from 1 (Interactive), 3 -> RealTimeMedia (miss), back to 1 -> (EWMA=(768*1+256)/4=384 -> 1.5 -> Interactive hit!).
    let start = t2 + cooldown;
    // 4 guaranteed misses on fresh tasks that stay calibrated, or task 9 with controlled 4-sample bursts:
    let mut ep = start;
    // Use 4 separate tasks where we induce exactly 1 miss each:
    assert_eq!(p2.observe(101, 1, 0, ep), None);
    assert_eq!(p2.observe(102, 1, 0, ep), None);
    assert_eq!(p2.observe(103, 1, 0, ep), None);
    assert_eq!(p2.observe(104, 1, 0, ep), None);
    // 12 hits on task 9 + 4 misses on tasks 101..=104 = 16 samples, 4 misses = 25% (ambiguous zone).
    for i in 0..12u64 {
        assert_eq!(p2.observe(9, 1, 100 + i, ep), Some(true));
        ep += 1;
    }
    for tid in 101..=104u64 {
        assert_eq!(p2.observe(tid, 64, 10, ep), Some(false));
        ep += 1;
    }
    assert!(p2.is_tripped(), "25% probe error must stay tripped past 16 samples");
    assert_eq!(p2.stats().probe_count, 16);
    assert_eq!(p2.stats().probe_misses, 4);

    // 4 more clean hits -> 4 misses / 20 samples = 20% <= recovery threshold -> recovers!
    for i in 0..4u64 {
        assert_eq!(p2.observe(9, 1, 200 + i, ep), Some(true));
        ep += 1;
    }
    assert!(!p2.is_tripped(), "20% probe error over 20 samples must recover");
    assert_eq!(p2.stats().recoveries, 1);
    assert_eq!(p2.predict(9).class, BurstClass::Interactive);
    assert_eq!(consumer.select_core_guarded(&make_valid_slot(ep, 4), ep, 8, 0, &p2), (4, true));
}

#[test]
fn zero_drift_and_u64_max_overflow_resistance() {
    // AdvisorySlot epoch math at u64::MAX.
    let slot_max = make_valid_slot(u64::MAX, 2);
    assert!(slot_max.validate_or_fallback(u64::MAX, 4, 0, 16, 8).is_ok());
    let slot_zero = make_valid_slot(0, 2);
    assert_eq!(
        slot_zero.validate_or_fallback(u64::MAX, 4, 0, 16, 8),
        Err(FallbackReason::StaleEpoch)
    );
    assert_eq!(
        slot_max.validate_or_fallback(0, 4, 0, 16, 8),
        Err(FallbackReason::FutureEpoch)
    );

    // Zero drift at fixed points across all active BurstClasses.
    let mut p = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    for (tid, ticks, expected_class) in [
        (10u64, 0u64, BurstClass::Interactive),
        (11, 2, BurstClass::Interactive),
        (12, 5, BurstClass::RealTimeMedia),
        (13, 16, BurstClass::SteadyStream),
        (14, 64, BurstClass::BatchCompute),
    ] {
        assert_eq!(p.observe(tid, ticks, 0, 1), None);
        for step in 1..=200u64 {
            assert_eq!(p.observe(tid, ticks, step * 4, step + 1), Some(true));
        }
        let pred = p.predict(tid);
        assert_eq!(pred.class, expected_class);
        assert_eq!(pred.ewma_burst_q8, (ticks as u32) << 8);
        assert_eq!(pred.ewma_stride_q8, 4u32 << 8);
    }

    // Decay to exact zero (no sticky floor).
    for step in 1..=200u64 {
        let _ = p.observe(14, 0, 0, 1000 + step);
    }
    assert_eq!(p.predict(14).ewma_burst_q8, 0);
    assert_eq!(p.predict(14).class, BurstClass::Interactive);

    // Extreme u64::MAX inputs across task_id, burst_ticks, page, and current_epoch.
    let max_q8 = (u32::MAX >> 8) << 8;
    let mut p_ext = ShadowBurstPredictor::new(10);
    assert_eq!(p_ext.observe(u64::MAX, u64::MAX, 0, u64::MAX), None);
    assert_eq!(p_ext.observe(u64::MAX, u64::MAX, u64::MAX, u64::MAX), Some(true));
    let pred = p_ext.predict(u64::MAX);
    assert_eq!(pred.class, BurstClass::BatchCompute);
    assert_eq!(pred.ewma_burst_q8, max_q8);
    assert_eq!(pred.ewma_stride_q8, (max_q8 + 3) >> 2);
    // Repeated max strides converge cleanly to exact max_q8 with zero overflow.
    for step in 0..200u64 {
        let page = if step % 2 == 0 { 0 } else { u64::MAX };
        assert_eq!(p_ext.observe(u64::MAX, u64::MAX, page, u64::MAX), Some(true));
    }
    assert_eq!(p_ext.predict(u64::MAX).ewma_stride_q8, max_q8);
    assert_eq!(classify_burst_ticks(u64::MAX), BurstClass::BatchCompute);
    assert_eq!(classify_burst_q8(u32::MAX), BurstClass::BatchCompute);
    assert!(!p_ext.is_in_cooldown(u64::MAX));
    // Verify trip at u64::MAX stays safely in cooldown without wrapping.
    assert_eq!(p_ext.observe(0, 1, 0, u64::MAX), None);
    for i in 0..32u64 {
        let t = if i % 2 == 0 { 1 } else { u64::MAX };
        let _ = p_ext.observe(0, t, if i % 2 == 0 { 0 } else { u64::MAX }, u64::MAX);
    }
    assert!(p_ext.is_tripped());
    assert!(p_ext.is_in_cooldown(u64::MAX));
    assert!(p_ext.is_in_cooldown(0));
}

#[test]
fn predictor_footprint_under_4kib() {
    let bytes = size_of::<ShadowBurstPredictor>();
    assert!(bytes < 4096, "ShadowBurstPredictor exceeded 4 KiB budget: {bytes} bytes");
}

#[test]
fn predict_stride_q8_healthy_tripped_and_u64_max() {
    let cooldown = 16u64;
    let mut p = ShadowBurstPredictor::new(cooldown);
    let tid = 42u64;
    let bucket = bucket_index(tid);

    // Cold bucket and out-of-range bucket indices return None safely.
    assert_eq!(p.predict_stride_q8(bucket), None);
    assert_eq!(p.predict_stride_q8(PREDICTOR_BUCKETS), None);
    assert_eq!(p.predict_stride_q8(usize::MAX), None);

    // First sample warms bucket (valid = true, stride = 0); steady stride converges to 4 << 8.
    assert_eq!(p.observe(tid, 2, 10, 1), None);
    assert_eq!(p.predict_stride_q8(bucket), Some(0));
    assert_eq!(p.observe(tid, 2, 14, 2), Some(true));
    assert_eq!(p.predict_stride_q8(bucket), Some(256));
    for step in 2..=100u64 {
        assert_eq!(p.observe(tid, 2, 10 + step * 4, step + 1), Some(true));
    }
    assert_eq!(p.predict_stride_q8(bucket), Some(4 << 8));

    // Extreme u64::MAX page deltas never overflow or wrap negative (clamped to i32::MAX).
    let ext_tid = u64::MAX;
    let ext_bucket = bucket_index(ext_tid);
    assert_eq!(p.observe(ext_tid, u64::MAX, 0, u64::MAX), None);
    assert_eq!(p.observe(ext_tid, u64::MAX, u64::MAX, u64::MAX), Some(true));
    let first_ext = p.predict_stride_q8(ext_bucket).expect("healthy extreme bucket");
    assert!(first_ext > 0);
    for step in 0..200u64 {
        let page = if step % 2 == 0 { 0 } else { u64::MAX };
        assert_eq!(p.observe(ext_tid, u64::MAX, page, u64::MAX), Some(true));
    }
    assert!(p.predict(ext_tid).ewma_stride_q8 > i32::MAX as u32);
    assert_eq!(p.predict_stride_q8(ext_bucket), Some(i32::MAX));

    // Trip the circuit breaker: healthy stride hints must immediately turn into None.
    let trip_tid = 7u64;
    assert_eq!(p.observe(trip_tid, 1, 0, 1), None);
    for step in 0..32u64 {
        let ticks = if step % 2 == 0 { 64 } else { 1 };
        let _ = p.observe(trip_tid, ticks, step.wrapping_mul(4), 2 + step);
    }
    assert!(p.is_tripped());
    assert_eq!(p.predict_stride_q8(bucket), None);
    assert_eq!(p.predict_stride_q8(ext_bucket), None);
    assert_eq!(p.predict_stride_q8(bucket_index(trip_tid)), None);

    // Recover cleanly post-cooldown: bounded stride hints resume without losing learned state.
    let rec_start = p.stats().trip_epoch + cooldown;
    for step in 0..16u64 {
        let _ = p.observe(tid, 2, 10 + (101 + step) * 4, rec_start + step);
    }
    assert!(!p.is_tripped());
    assert_eq!(p.predict_stride_q8(bucket), Some(4 << 8));
    assert_eq!(p.predict_stride_q8(ext_bucket), Some(i32::MAX));
}

#[test]
fn bench_s2_advisory_release() {
    const ITERS: u64 = 1_000_000;
    let slot = make_valid_slot(100, 3);
    let mut consumer = AdvisoryConsumer::with_defaults(8);
    let mut predictor = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    let _ = predictor.observe(42, 2, 100, 100);

    let start = Instant::now();
    let mut acc = 0u64;
    for i in 0..ITERS {
        let s = black_box(&slot);
        let (core, used) = consumer.select_core_guarded(s, black_box(100), 8, 1, &predictor);
        let pred = predictor.predict(black_box(i & 0x3F));
        let _ = predictor.observe(black_box(i & 0x3F), black_box(2), black_box(i.wrapping_mul(4)), black_box(100));
        acc = acc.wrapping_add(core as u64 + used as u64 + pred.class as u64);
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    black_box(acc);
    let ns_per_decision = elapsed_ns / (ITERS as f64);

    let start_slot = Instant::now();
    let mut acc_slot = 0u64;
    for _ in 0..ITERS {
        let (core, used) = select_core(black_box(&slot), black_box(100), 8, 1);
        acc_slot = acc_slot.wrapping_add(core as u64 + used as u64);
    }
    let slot_ns = start_slot.elapsed().as_nanos() as f64 / (ITERS as f64);
    black_box(acc_slot);

    let predictor_bytes = size_of::<ShadowBurstPredictor>();
    println!(
        "BENCH s2_advisory: {ns_per_decision:.2} ns/decision (select_core_only={slot_ns:.2} ns) predictor_bytes={predictor_bytes}"
    );
}

#[test]
fn advisory_switch_tri_state_and_fail_closed() {
    let sw = AdvisorySwitch::off();
    assert_eq!(sw.mode(), AdvisoryMode::Off);
    assert!(sw.is_off());
    assert!(!sw.should_evaluate());
    assert_eq!(size_of::<AdvisorySwitch>(), 1);

    assert_eq!(
        sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
        Ok(AdvisoryMode::Shadow)
    );
    assert!(sw.is_shadow());
    assert!(sw.should_evaluate());

    assert_eq!(
        sw.transition(AdvisoryMode::Shadow, AdvisoryMode::On),
        Ok(AdvisoryMode::On)
    );
    assert!(sw.is_on());
    assert!(sw.should_evaluate());

    assert_eq!(
        sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
        Err(AdvisoryMode::On)
    );
    assert_eq!(sw.mode(), AdvisoryMode::On);

    sw.kill();
    assert_eq!(sw.mode(), AdvisoryMode::Off);

    for raw in 3u8..=u8::MAX {
        sw.store_raw(raw);
        assert_eq!(sw.raw(), raw);
        assert_eq!(sw.mode(), AdvisoryMode::Off, "raw={raw} must fail closed");
        assert!(!sw.should_evaluate());
    }
}

#[test]
fn shadow_regret_tracker_overflow_safe_and_auto_kill() {
    // Exact boundary: mean regret == -margin must fail InsufficientMargin.
    let mut t = ShadowRegretTracker::new(ShadowGateConfig::new(4, 10, 3));
    for _ in 0..4 {
        t.record(100, 90, false);
    }
    assert_eq!(t.promote_check(), Err(PromoteBlock::InsufficientMargin));
    t.record(100, 89, false);
    assert_eq!(t.promote_check(), Ok(()));
    assert!(t.promote_ready());

    // Extreme u64::MAX margin * pairs and i128::MIN regret must NEVER overflow.
    let mut ext = ShadowRegretTracker::new(ShadowGateConfig::new(2, u64::MAX, 2));
    ext.record(i64::MAX, i64::MIN, false);
    ext.record(i64::MAX, i64::MIN, false);
    assert_eq!(ext.regret_sum(), 2 * ((i64::MIN as i128) - (i64::MAX as i128)));
    // Exact boundary: |total| == 2 * u64::MAX == req_abs (not strictly greater).
    assert_eq!(ext.promote_check(), Err(PromoteBlock::InsufficientMargin));

    let mut huge_margin = ShadowRegretTracker {
        config: ShadowGateConfig::new(u64::MAX, u64::MAX, 2),
        pairs: u64::MAX,
        wins: u64::MAX,
        regressions: 0,
        soma_violations: 0,
        regret_sum_lo: 0,
        regret_sum_hi: i64::MIN,
        consecutive_regressions: 0,
        kill_tripped: 0,
        regret_overflowed: 0,
        reserved: [0; 2],
    };
    assert_eq!(huge_margin.regret_sum(), i128::MIN);
    assert_eq!(
        huge_margin.promote_check(),
        Err(PromoteBlock::InsufficientMargin)
    );
    huge_margin.record(0, 1, false);
    huge_margin.record(0, 1, false);
    assert!(huge_margin.should_kill());

    // Auto-kill via enforce_switch reverts On -> Off.
    let sw = AdvisorySwitch::new(AdvisoryMode::On);
    let mut reg = ShadowRegretTracker::new(ShadowGateConfig::new(4, 1, 3));
    reg.record(100, 110, false);
    reg.record(100, 110, false);
    assert!(!reg.enforce_switch(&sw));
    assert_eq!(sw.mode(), AdvisoryMode::On);
    reg.record(100, 110, false);
    assert!(reg.enforce_switch(&sw));
    assert_eq!(sw.mode(), AdvisoryMode::Off);
    assert_eq!(reg.promote_check(), Err(PromoteBlock::KilledByRegressions));

    // Violation blocks promotion even when regret is negative.
    let mut v = ShadowRegretTracker::new(ShadowGateConfig::new(2, 1, 5));
    v.record(100, 10, true);
    v.record(100, 10, false);
    assert_eq!(v.promote_check(), Err(PromoteBlock::SomaViolation));

    // Higher-is-better polarity.
    let mut hib = ShadowRegretTracker::new(ShadowGateConfig::new(2, 5, 3));
    hib.record_higher_is_better(100, 106, false);
    hib.record_higher_is_better(100, 106, false);
    assert!(hib.promote_ready());
    assert_eq!(hib.mean_regret(), Some(-6));

    // Layout checks matching sex-soma-abi (exact 80-byte ABI preserved).
    assert_eq!(size_of::<ShadowGateConfig>(), 24);
    assert_eq!(size_of::<ShadowRegretTracker>(), 80);
    assert_eq!(offset_of!(ShadowRegretTracker, kill_tripped), 76);
    assert_eq!(offset_of!(ShadowRegretTracker, regret_overflowed), 77);
    assert_eq!(offset_of!(ShadowRegretTracker, reserved), 78);
}

#[test]
fn shadow_regret_tracker_overflow_latch_fails_closed() {
    // Negative overflow: regret_sum near i128::MIN minus huge winning regret must latch
    // regret_overflowed = 1 and remain permanently fail-closed even after huge regressions.
    let mut neg = ShadowRegretTracker {
        config: ShadowGateConfig::new(4, 1, 5),
        pairs: 64,
        wins: 64,
        regressions: 0,
        soma_violations: 0,
        regret_sum_lo: 1,
        regret_sum_hi: i64::MIN,
        consecutive_regressions: 0,
        kill_tripped: 0,
        regret_overflowed: 0,
        reserved: [0; 2],
    };
    assert_eq!(neg.regret_sum(), i128::MIN + 1);
    assert_eq!(neg.promote_check(), Ok(()));
    assert_eq!(neg.regret_overflowed, 0);

    // Trigger checked_add overflow in the negative direction.
    neg.record(i64::MAX, i64::MIN, false);
    assert_eq!(neg.regret_overflowed, 1);
    assert_eq!(neg.regret_sum(), i128::MIN);
    assert_eq!(neg.promote_check(), Err(PromoteBlock::InsufficientMargin));
    assert!(!neg.promote_ready());
    assert_eq!(neg.mean_regret(), None);

    // Subsequent opposite-sign regression must NOT clear the overflow latch.
    neg.record(i64::MIN, i64::MAX, false);
    assert_eq!(neg.regret_overflowed, 1);
    assert_eq!(neg.promote_check(), Err(PromoteBlock::InsufficientMargin));
    assert_eq!(neg.mean_regret(), None);

    // enforce_switch fails closed in On mode when regret_overflowed is latched.
    let sw = AdvisorySwitch::new(AdvisoryMode::On);
    assert!(neg.enforce_switch(&sw));
    assert_eq!(sw.mode(), AdvisoryMode::Off);

    // reset() clears the overflow latch.
    neg.reset();
    assert_eq!(neg.regret_overflowed, 0);
    assert_eq!(neg.promote_check(), Err(PromoteBlock::Underpowered));

    // Positive overflow also latches and fails closed.
    let mut pos = ShadowRegretTracker {
        config: ShadowGateConfig::new(4, 1, 5),
        pairs: 64,
        wins: 0,
        regressions: 64,
        soma_violations: 0,
        regret_sum_lo: u64::MAX - 1,
        regret_sum_hi: i64::MAX,
        consecutive_regressions: 0,
        kill_tripped: 0,
        regret_overflowed: 0,
        reserved: [0; 2],
    };
    pos.record(i64::MIN, i64::MAX, false);
    assert_eq!(pos.regret_overflowed, 1);
    assert_eq!(pos.regret_sum(), i128::MAX);
    assert_eq!(pos.promote_check(), Err(PromoteBlock::InsufficientMargin));
    assert_eq!(pos.mean_regret(), None);
}

#[test]
fn shadow_regret_tracker_violation_auto_kills_on_mode() {
    let mut t = ShadowRegretTracker::new(ShadowGateConfig::new(2, 1, 5));
    let sw_shadow = AdvisorySwitch::new(AdvisoryMode::Shadow);
    t.record(100, 10, true);
    assert_eq!(t.soma_violations, 1);
    assert_eq!(t.promote_check(), Err(PromoteBlock::SomaViolation));
    // In Shadow mode, a single violation blocks promotion without halting telemetry.
    assert!(!t.enforce_switch(&sw_shadow));
    assert_eq!(sw_shadow.mode(), AdvisoryMode::Shadow);

    // In On mode, a single violation immediately fails closed to Off.
    let sw_on = AdvisorySwitch::new(AdvisoryMode::On);
    assert!(t.enforce_switch(&sw_on));
    assert_eq!(sw_on.mode(), AdvisoryMode::Off);

    // Latching kill_tripped ensures even re-arming On fails closed immediately.
    t.trip_kill();
    assert!(t.should_kill());
    sw_on.set_mode(AdvisoryMode::On);
    assert!(t.enforce_switch(&sw_on));
    assert_eq!(sw_on.mode(), AdvisoryMode::Off);
    assert_eq!(t.promote_check(), Err(PromoteBlock::SomaViolation));
}

#[test]
fn smp_per_core_predictors_do_not_cross_contaminate() {
    // Reproduces the cross-core last_tick bug vs independent per-core state.
    let mut shared_pred = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    let mut shared_last_tick = 0u64;
    let mut shared_has_last = false;

    let mut c0_pred = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    let mut c0_last_tick = 0u64;
    let mut c0_has_last = false;

    let mut c1_pred = ShadowBurstPredictor::new(DEFAULT_COOLDOWN_EPOCHS);
    let mut c1_last_tick = 0u64;
    let mut c1_has_last = false;

    const TASK_INTERACTIVE: u64 = 11;
    const TASK_BATCH: u64 = 22;

    // Interleave core 0 (steady 1-tick interactive bursts) and core 1 (steady 64-tick batch bursts).
    for i in 0..40u64 {
        let t0 = 10 + i;
        let t1 = 100 + i * 64;

        // Per-core independent updates (matches fixed Scheduler): page = 0 honestly.
        if c0_has_last {
            let _ = c0_pred.observe(TASK_INTERACTIVE, t0.wrapping_sub(c0_last_tick), 0, t0);
        }
        c0_last_tick = t0;
        c0_has_last = true;

        if c1_has_last {
            let _ = c1_pred.observe(TASK_BATCH, t1.wrapping_sub(c1_last_tick), 0, t1);
        }
        c1_last_tick = t1;
        c1_has_last = true;

        // Shared global state (old buggy design): alternating ticks corrupt bursts.
        if shared_has_last {
            let _ = shared_pred.observe(TASK_INTERACTIVE, t0.wrapping_sub(shared_last_tick), 0, t0);
        }
        shared_last_tick = t0;
        shared_has_last = true;
        let _ = shared_pred.observe(TASK_BATCH, t1.wrapping_sub(shared_last_tick), 0, t1);
        shared_last_tick = t1;
    }

    // Per-core predictors stay exact, healthy, and free of bogus page strides.
    assert!(!c0_pred.is_tripped());
    assert!(!c1_pred.is_tripped());
    let p0 = c0_pred.predict(TASK_INTERACTIVE);
    let p1 = c1_pred.predict(TASK_BATCH);
    assert_eq!(p0.class, BurstClass::Interactive);
    assert_eq!(p0.ewma_burst_q8, 1 << 8);
    assert_eq!(p0.ewma_stride_q8, 0);
    assert_eq!(p1.class, BurstClass::BatchCompute);
    assert_eq!(p1.ewma_burst_q8, 64 << 8);
    assert_eq!(p1.ewma_stride_q8, 0);

    // By contrast, the shared state saw garbage cross-core deltas and misclassified TASK_INTERACTIVE.
    assert_ne!(shared_pred.predict(TASK_INTERACTIVE).class, BurstClass::Interactive);
}

#[test]
fn bench_default_off_switch_release() {
    const ITERS: u64 = 10_000_000;
    let sw = AdvisorySwitch::off();
    let start = Instant::now();
    let mut hits = 0u64;
    for _ in 0..ITERS {
        if black_box(&sw).mode() != AdvisoryMode::Off {
            hits += 1;
        }
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    assert_eq!(hits, 0);
    println!(
        "BENCH advisory_switch_off: {:.3} ns/check ({ITERS} iters)",
        elapsed_ns / (ITERS as f64)
    );
}
