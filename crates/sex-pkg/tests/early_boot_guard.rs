// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive integration tests for `sex_pkg::early_boot_guard`, including a real
//! counting `GlobalAlloc` proof that every hot-path operation performs **zero heap
//! allocations (`alloc_calls == 0`)**.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sex_pkg::early_boot_guard::{
    crc32_ieee, load_or_fail_closed, parse_sector, parse_sector_slice, serialize_sector,
    EarlyBootGuard, GuardAction, GuardError, GuardState, LoadDisposition, SectorError, Slot,
    DEFAULT_EARLY_ATTEMPTS, DEFAULT_WATCHDOG_TIMEOUT_TICKS, FORMAT_VERSION, MAGIC, SECTOR_SIZE,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Measures heap allocations performed on the current thread during `f`, isolating
/// the measurement from parallel test-harness threads.
fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let allocs = THREAD_ALLOCS.with(|c| c.get());
    let reallocs = THREAD_REALLOCS.with(|c| c.get());
    (out, allocs, reallocs)
}

#[test]
fn counting_allocator_detects_heap_allocation() {
    let (val, allocs, _) = measure_allocs(|| {
        let b = Box::new(0xDEAD_BEEFu64);
        *b
    });
    assert_eq!(val, 0xDEAD_BEEF);
    assert!(
        allocs >= 1,
        "CountingAlloc must observe Box::new allocation, got {allocs}"
    );
}

#[test]
fn zero_heap_allocations_across_full_lifecycle() {
    // Exercise arm, tick (Continue, DecrementAndReboot, RollbackToStable),
    // serialize_sector, parse_sector, load_or_fail_closed, and disarm_on_healthy_boot
    // and prove ZERO heap allocations (alloc_calls == 0, realloc_calls == 0).
    let ((), alloc_calls, realloc_calls) = measure_allocs(|| {
        let staged = GuardState::staged_trial(
            Slot::A,
            Slot::B,
            42,
            43,
            DEFAULT_EARLY_ATTEMPTS,
        )
        .expect("valid staged trial");

        // 1. Serialize & parse roundtrip on stack buffer.
        let mut sector = [0u8; SECTOR_SIZE];
        serialize_sector(&staged, &mut sector);
        let parsed = parse_sector(&sector).expect("valid sector");
        assert_eq!(parsed, staged);

        // 2. Arm and tick before deadline -> Continue.
        let mut guard = EarlyBootGuard::arm(parsed, 1_000, DEFAULT_WATCHDOG_TIMEOUT_TICKS);
        assert_eq!(guard.tick(1_000), GuardAction::Continue);
        assert_eq!(guard.tick(300_999), GuardAction::Continue);

        // 3. Watchdog expires on attempt 1 -> DecrementAndReboot.
        assert_eq!(guard.tick(301_000), GuardAction::DecrementAndReboot);
        assert_eq!(guard.state().remaining_attempts, 1);
        guard.serialize_into(&mut sector);

        // 4. Reload from sector (boot 2), arm, expire -> RollbackToStable.
        let (mut guard2, disp) = load_or_fail_closed(
            &sector,
            Slot::B,
            42,
            5_000,
            DEFAULT_WATCHDOG_TIMEOUT_TICKS,
        );
        assert_eq!(disp, LoadDisposition::Valid);
        assert_eq!(guard2.tick(304_999), GuardAction::Continue);
        assert_eq!(guard2.tick(305_000), GuardAction::RollbackToStable);
        assert!(!guard2.state().trial_active);
        assert_eq!(guard2.state().active_slot, Slot::A);
        assert_eq!(guard2.state().anti_rollback_epoch, 42);
        guard2.serialize_into(&mut sector);

        // 5. Healthy boot disarm path on a fresh trial.
        let mut guard3 = EarlyBootGuard::arm(staged, 10_000, DEFAULT_WATCHDOG_TIMEOUT_TICKS);
        guard3.disarm_on_healthy_boot();
        assert!(!guard3.state().trial_active);
        assert_eq!(guard3.state().stable_slot, Slot::B);
        assert_eq!(guard3.state().anti_rollback_epoch, 43);
        assert_eq!(guard3.tick(u64::MAX), GuardAction::Continue);
        guard3.serialize_into(&mut sector);

        // 6. Corrupt / blank sector fail-closed path.
        let blank = [0u8; SECTOR_SIZE];
        let (mut guard4, disp4) = load_or_fail_closed(&blank, Slot::A, 43, 0, 100);
        assert_eq!(disp4, LoadDisposition::FailClosed(SectorError::BlankSector));
        assert_eq!(guard4.tick(u64::MAX), GuardAction::Continue);
    });

    assert_eq!(
        alloc_calls, 0,
        "early_boot_guard must perform ZERO heap allocations, got {alloc_calls}"
    );
    assert_eq!(
        realloc_calls, 0,
        "early_boot_guard must perform ZERO heap reallocations, got {realloc_calls}"
    );
}

#[test]
fn crc32_ieee_matches_standard_check_vector() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
}

#[test]
fn two_attempt_hang_triggers_decrement_then_rollback_preserving_epoch() {
    let staged = GuardState::staged_trial(Slot::A, Slot::B, 100, 101, 2).unwrap();

    // Boot 1: hangs past deadline -> DecrementAndReboot (attempts 2 -> 1).
    let mut g1 = EarlyBootGuard::arm(staged, 10_000, 300_000);
    assert_eq!(g1.tick(309_999), GuardAction::Continue);
    assert_eq!(g1.tick(310_000), GuardAction::DecrementAndReboot);
    let s1 = g1.state();
    assert!(s1.trial_active);
    assert_eq!(s1.remaining_attempts, 1);
    assert_eq!(s1.active_slot, Slot::B);
    assert_eq!(s1.stable_slot, Slot::A);
    assert_eq!(s1.anti_rollback_epoch, 100);
    assert_eq!(s1.boot_sequence, 1);

    // Boot 2: persists & reloads, hangs past deadline -> RollbackToStable (attempts 1 -> 0).
    let sector = s1.to_sector();
    let reloaded = parse_sector(&sector).unwrap();
    let mut g2 = EarlyBootGuard::arm(reloaded, 20_000, 300_000);
    assert_eq!(g2.tick(319_999), GuardAction::Continue);
    assert_eq!(g2.tick(320_000), GuardAction::RollbackToStable);
    let s2 = g2.state();
    assert!(!s2.trial_active);
    assert_eq!(s2.remaining_attempts, 0);
    assert_eq!(s2.active_slot, Slot::A);
    assert_eq!(s2.stable_slot, Slot::A);
    assert_eq!(s2.anti_rollback_epoch, 100);
    assert_eq!(s2.candidate_epoch, 100);
    assert_eq!(s2.watchdog_deadline_ticks, 0);
    assert_eq!(s2.boot_sequence, 2);

    // Subsequent ticks after rollback are always Continue (never loops or underflows).
    assert_eq!(g2.tick(u64::MAX), GuardAction::Continue);
}

#[test]
fn healthy_boot_disarms_and_promotes_slot_and_epoch_monotonically() {
    let staged = GuardState::staged_trial(Slot::A, Slot::B, 50, 55, 2).unwrap();
    let mut guard = EarlyBootGuard::arm(staged, 500, 300_000);
    assert_eq!(guard.tick(100_000), GuardAction::Continue);

    guard.disarm_on_healthy_boot();
    let st = guard.state();
    assert!(!st.trial_active);
    assert_eq!(st.active_slot, Slot::B);
    assert_eq!(st.stable_slot, Slot::B);
    assert_eq!(st.anti_rollback_epoch, 55);
    assert_eq!(st.candidate_epoch, 55);
    assert_eq!(st.remaining_attempts, 0);
    assert_eq!(st.watchdog_deadline_ticks, 0);

    // Watchdog never fires after disarm, even at u64::MAX.
    assert_eq!(guard.tick(u64::MAX), GuardAction::Continue);

    // Disarming again is idempotent and does not change boot_sequence or epoch.
    let seq_before = guard.state().boot_sequence;
    guard.disarm_on_healthy_boot();
    assert_eq!(guard.state().boot_sequence, seq_before);
    assert_eq!(guard.state().anti_rollback_epoch, 55);
}

#[test]
fn anti_rollback_epoch_cannot_be_downgraded() {
    // 1. Staging a candidate with lower epoch is rejected.
    let err = GuardState::staged_trial(Slot::A, Slot::B, 200, 199, 2).unwrap_err();
    assert_eq!(
        err,
        GuardError::AntiRollbackViolation {
            current_epoch: 200,
            candidate_epoch: 199,
        }
    );

    // 2. Same epoch is allowed (e.g., hotfix / same security epoch).
    let same = GuardState::staged_trial(Slot::A, Slot::B, 200, 200, 2).unwrap();
    assert_eq!(same.anti_rollback_epoch, 200);
    assert_eq!(same.candidate_epoch, 200);

    // 3. If a tampered/stale sector has candidate_epoch < anti_rollback_epoch while
    //    trial_active, tick immediately rolls back without lowering anti_rollback_epoch.
    let mut tampered = same;
    tampered.candidate_epoch = 150;
    let sector = tampered.to_sector();
    let (mut guard, disp) = load_or_fail_closed(&sector, Slot::B, 200, 1_000, 300_000);
    assert_eq!(disp, LoadDisposition::Valid);
    assert_eq!(guard.tick(1_000), GuardAction::RollbackToStable);
    assert_eq!(guard.state().active_slot, Slot::A);
    assert_eq!(guard.state().anti_rollback_epoch, 200);

    // 4. If on-disk anti_rollback_epoch is lower than caller's known_epoch,
    //    load_or_fail_closed raises it to known_epoch and triggers rollback if candidate < known_epoch.
    let stale_trial = GuardState::staged_trial(Slot::A, Slot::B, 10, 12, 2).unwrap();
    let stale_sector = stale_trial.to_sector();
    let (mut guard2, disp2) = load_or_fail_closed(&stale_sector, Slot::B, 50, 1_000, 300_000);
    assert_eq!(disp2, LoadDisposition::Valid);
    assert_eq!(guard2.state().anti_rollback_epoch, 50);
    assert_eq!(guard2.tick(1_000), GuardAction::RollbackToStable);
    assert_eq!(guard2.state().anti_rollback_epoch, 50);
}

#[test]
fn staging_validation_rejects_same_slot_and_zero_attempts() {
    assert_eq!(
        GuardState::staged_trial(Slot::A, Slot::A, 10, 11, 2),
        Err(GuardError::SameSlot)
    );
    assert_eq!(
        GuardState::staged_trial(Slot::A, Slot::B, 10, 11, 0),
        Err(GuardError::ZeroAttempts)
    );
}

#[test]
fn tick_and_attempt_arithmetic_never_overflows_or_underflows() {
    // 1. Tick overflow: now_ticks near u64::MAX + large timeout saturates to u64::MAX.
    let staged = GuardState::staged_trial(Slot::A, Slot::B, 1, 2, 2).unwrap();
    let mut g = EarlyBootGuard::arm(staged, u64::MAX - 10, 1_000);
    assert_eq!(g.state().watchdog_deadline_ticks, u64::MAX);
    assert_eq!(g.tick(u64::MAX - 1), GuardAction::Continue);
    assert_eq!(g.tick(u64::MAX), GuardAction::DecrementAndReboot);
    assert_eq!(g.state().remaining_attempts, 1);

    // 2. Zero remaining_attempts on active trial never underflows and rolls back cleanly.
    let mut zero_att = staged;
    zero_att.remaining_attempts = 0;
    zero_att.boot_sequence = u64::MAX;
    let mut g_zero = EarlyBootGuard::arm(zero_att, 100, 50);
    assert_eq!(g_zero.tick(150), GuardAction::RollbackToStable);
    assert_eq!(g_zero.state().remaining_attempts, 0);
    assert_eq!(g_zero.state().boot_sequence, u64::MAX); // saturated, no panic

    // 3. Single-slot system (has_fallback == false) never bricks itself.
    let mut single_slot = staged;
    single_slot.has_fallback = false;
    let mut g_single = EarlyBootGuard::arm(single_slot, 0, 10);
    assert_eq!(g_single.state().watchdog_deadline_ticks, 0);
    assert_eq!(g_single.tick(u64::MAX), GuardAction::Continue);
}

#[test]
fn corrupt_and_zeroed_sectors_fail_closed_without_bricking_healthy_boot() {
    // 1. All-zeroed (blank) sector.
    let blank = [0u8; SECTOR_SIZE];
    assert_eq!(parse_sector(&blank), Err(SectorError::BlankSector));
    let (mut g, disp) = load_or_fail_closed(&blank, Slot::A, 77, 1_000, 300_000);
    assert_eq!(disp, LoadDisposition::FailClosed(SectorError::BlankSector));
    assert!(!g.state().trial_active);
    assert_eq!(g.state().active_slot, Slot::A);
    assert_eq!(g.state().stable_slot, Slot::A);
    assert_eq!(g.state().anti_rollback_epoch, 77);
    assert_eq!(g.tick(u64::MAX), GuardAction::Continue);

    // 2. Bad magic.
    let mut bad_magic = GuardState::healthy(Slot::A, 10).to_sector();
    bad_magic[0] ^= 0xFF;
    assert_eq!(parse_sector(&bad_magic), Err(SectorError::BadMagic));
    let (mut g_bm, disp_bm) = load_or_fail_closed(&bad_magic, Slot::B, 88, 1_000, 300_000);
    assert_eq!(disp_bm, LoadDisposition::FailClosed(SectorError::BadMagic));
    assert!(!g_bm.state().trial_active);
    assert_eq!(g_bm.state().anti_rollback_epoch, 88);
    assert_eq!(g_bm.tick(u64::MAX), GuardAction::Continue);

    // 3. Bitflip anywhere in payload or padding triggers ChecksumMismatch.
    let valid = GuardState::staged_trial(Slot::A, Slot::B, 10, 11, 2)
        .unwrap()
        .to_sector();
    let mut flipped_payload = valid;
    flipped_payload[20] ^= 0x01;
    assert!(matches!(
        parse_sector(&flipped_payload),
        Err(SectorError::ChecksumMismatch { .. })
    ));
    let (mut g_fp, disp_fp) = load_or_fail_closed(&flipped_payload, Slot::A, 10, 0, 100);
    assert!(matches!(
        disp_fp,
        LoadDisposition::FailClosed(SectorError::ChecksumMismatch { .. })
    ));
    assert!(!g_fp.state().trial_active);
    assert_eq!(g_fp.tick(u64::MAX), GuardAction::Continue);

    let mut flipped_padding = valid;
    flipped_padding[300] ^= 0x80;
    assert!(matches!(
        parse_sector(&flipped_padding),
        Err(SectorError::ChecksumMismatch { .. })
    ));

    // 4. Unsupported format version.
    let mut bad_ver = valid;
    bad_ver[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    let crc = crc32_ieee(&bad_ver[..SECTOR_SIZE - 4]);
    bad_ver[SECTOR_SIZE - 4..].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        parse_sector(&bad_ver),
        Err(SectorError::UnsupportedVersion(FORMAT_VERSION + 1))
    );

    // 5. Reserved flag bits set (even with valid CRC32).
    let mut bad_flags = valid;
    bad_flags[10] |= 0x80;
    let crc = crc32_ieee(&bad_flags[..SECTOR_SIZE - 4]);
    bad_flags[SECTOR_SIZE - 4..].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(parse_sector(&bad_flags), Err(SectorError::ReservedBits));

    // 6. Invalid slot encoding (even with valid CRC32).
    let mut bad_slot = valid;
    bad_slot[12] = 2;
    let crc = crc32_ieee(&bad_slot[..SECTOR_SIZE - 4]);
    bad_slot[SECTOR_SIZE - 4..].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(parse_sector(&bad_slot), Err(SectorError::InvalidSlot));

    // 7. Short slice.
    assert_eq!(parse_sector_slice(&valid[..100]), Err(SectorError::TooShort));
    assert_eq!(parse_sector_slice(&valid).unwrap().active_slot, Slot::B);
    assert_eq!(&valid[0..8], &MAGIC);
}

#[test]
fn healthy_non_trial_boot_never_arms_watchdog() {
    let healthy = GuardState::healthy(Slot::A, 99);
    let mut guard = EarlyBootGuard::arm(healthy, 1_000, 10);
    assert_eq!(guard.state().watchdog_deadline_ticks, 0);
    assert_eq!(guard.tick(0), GuardAction::Continue);
    assert_eq!(guard.tick(1_010), GuardAction::Continue);
    assert_eq!(guard.tick(u64::MAX), GuardAction::Continue);
}
