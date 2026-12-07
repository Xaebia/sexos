// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests of `crates/sex-kernel-rules/src/app_quotas.rs`, included there under `cfg(test)`.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TestPage {
    va: u64,
    leaf: u64,
    expected: u64,
}

impl TestPage {
    const EMPTY: Self = Self { va: 0, leaf: 0, expected: 0 };
}

struct TestPageOps;

impl PageOps<TestPage> for TestPageOps {
    fn from_parts(va: u64, leaf: u64, expected: u64) -> TestPage {
        TestPage { va, leaf, expected }
    }
    fn va(page: &TestPage) -> u64 {
        page.va
    }
    fn leaf(page: &TestPage) -> u64 {
        page.leaf
    }
    fn expected(page: &TestPage) -> u64 {
        page.expected
    }
    fn set_expected(page: &mut TestPage, value: u64) {
        page.expected = value;
    }
}

type TestRow = AppRow<TestPage, u32, TestPageOps>;

fn new_row(target: u32, pkey: u8) -> TestRow {
    let mut row = AppRow::new_with(TestPage::EMPTY, 0);
    row.target = target;
    row.task = target;
    row.boot_task = target;
    row.pkey = pkey;
    row.ready = true;
    row
}

fn live_reusable_row(target: u32, pkey: u8, arena: u64, arena_pages: usize) -> TestRow {
    let mut row = new_row(target, pkey);
    row.reusable = true;
    row.activated = true;
    row.arena = arena;
    row.arena_pages = arena_pages;
    row.image_pages = 2;
    row.stack_pages = 4;
    row
}

#[test]
fn gap_doubles_and_caps_at_128_ticks() {
    assert_eq!(gap(0), 16);
    assert_eq!(gap(1), 32);
    assert_eq!(gap(2), 64);
    assert_eq!(gap(3), 128);
    assert_eq!(gap(4), 128);
    assert_eq!(gap(255), 128);
    assert!(should_log_exit_notice(0));
    assert!(should_log_exit_notice(1));
    assert!(should_log_exit_notice(2));
    assert!(!should_log_exit_notice(3));
    assert!(should_log_exit_notice(4));
    assert!(!should_log_exit_notice(5));
    assert!(should_log_exit_notice(8));
}

#[test]
fn capture_range_validates_pkey_dedups_and_rejects_physical_aliases() {
    let mut row = new_row(15, 5);
    let make_pte = |pa: u64, key: u8| pa | 5 | 0x60 | ((key as u64) << 59);

    // Valid two-page range strips A/D bits (0x60).
    row.capture_range(0x4000_0010, 0x1500, 64, |va| {
        let pa = if va == 0x4000_0000 { 0x10000 } else { 0x11000 };
        Some((va + 1, make_pte(pa, 5)))
    })
    .unwrap();
    assert_eq!(row.count, 2);
    assert_eq!(row.pages[0].expected & 0x60, 0);

    // Overlapping VA is deduplicated without adding a third entry.
    row.capture_range(0x4000_0000, 4096, 64, |va| Some((va + 1, make_pte(0x10000, 5))))
        .unwrap();
    assert_eq!(row.count, 2);

    // Wrong PKU key is rejected.
    assert_eq!(
        row.capture_range(0x4000_2000, 4096, 64, |va| Some((va + 1, make_pte(0x12000, 6)))),
        Err("APP_PRIVATE_PKEY_OR_ACCESS")
    );

    // Duplicate physical frame at a different VA is rejected.
    assert_eq!(
        row.capture_range(0x4000_2000, 4096, 64, |va| Some((va + 1, make_pte(0x10000, 5)))),
        Err("APP_PRIVATE_PHYSICAL_ALIAS")
    );

    // Capacity limit is enforced.
    assert_eq!(
        row.capture_range(0x4000_2000, 4096, 2, |va| Some((va + 1, make_pte(0x13000, 5)))),
        Err("APP_MANIFEST_CAPACITY")
    );
}

#[test]
fn verify_no_cross_image_alias_passes_disjoint_and_panics_on_shared_frame() {
    let mut a = new_row(10, 3);
    let mut b = new_row(11, 4);
    a.put(0, TestPageOps::from_parts(0x1000, 1, 0x20000 | 5));
    a.count = 1;
    b.put(0, TestPageOps::from_parts(0x2000, 2, 0x30000 | 5));
    b.count = 1;
    verify_no_cross_image_alias(&[&a, &b]);
}

#[test]
#[should_panic(expected = "APP_CROSS_IMAGE_ALIAS")]
fn verify_no_cross_image_alias_detects_shared_frame() {
    let mut a = new_row(10, 3);
    let mut b = new_row(11, 4);
    a.put(0, TestPageOps::from_parts(0x1000, 1, 0x20000 | 5));
    a.count = 1;
    b.put(0, TestPageOps::from_parts(0x2000, 2, 0x20000 | 5));
    b.count = 1;
    verify_no_cross_image_alias(&[&a, &b]);
}

#[test]
fn decide_activation_handles_non_reusable_and_reusable_transitions() {
    let mut old = new_row(15, 5);
    let mut new = new_row(16, 5);
    new.predecessor = 15;

    // Invalid kind rejected.
    assert_eq!(decide_activation(&old, &new, 4, 0, false, || Ok(())), Err(INVALID));

    // Predecessor not retired yet -> query returns 0, commit returns RETRY.
    assert_eq!(decide_activation(&old, &new, 0, 0, false, || Ok(())), Ok(ActivationAction::Reply(0)));
    assert_eq!(decide_activation(&old, &new, 1, 0, false, || Ok(())), Err(RETRY));
    assert_eq!(decide_activation(&old, &new, 2, 0, false, || Ok(())), Err(DENIED));
    assert_eq!(decide_activation(&old, &new, 3, 512, false, || Ok(())), Err(DENIED));

    // Predecessor retired & acked & dead -> query returns 1, commit returns CommitFirst.
    old.retired = true;
    old.acked = REQUIRED;
    assert_eq!(decide_activation(&old, &new, 0, 0, false, || Ok(())), Ok(ActivationAction::Reply(1)));
    assert_eq!(decide_activation(&old, &new, 1, 0, false, || Ok(())), Ok(ActivationAction::CommitFirst));

    // Already activated -> replay returns 2 (live) or 3 (terminal).
    new.activated = true;
    assert_eq!(decide_activation(&old, &new, 1, 0, false, || Ok(())), Ok(ActivationAction::Reply(2)));
    assert_eq!(decide_activation(&old, &new, 1, 0, true, || Ok(())), Ok(ActivationAction::Reply(3)));

    // Reusable row transitions: kind 3 loads first, then kind 2/3 trigger rebirth.
    let mut old_prog = new_row(41, 10);
    old_prog.reusable = true;
    old_prog.activated = true;
    let mut new_prog = new_row(42, 11);
    new_prog.reusable = true;
    new_prog.predecessor = 41;
    assert_eq!(decide_activation(&old_prog, &new_prog, 3, 1024, false, || Ok(())), Ok(ActivationAction::LoadFirst(1024)));

    new_prog.activated = true;
    new_prog.retired = true;
    assert_eq!(decide_activation(&old_prog, &new_prog, 0, 0, false, || Ok(())), Ok(ActivationAction::Reply(4)));
    assert_eq!(decide_activation(&old_prog, &new_prog, 2, 0, false, || Ok(())), Ok(ActivationAction::Rebirth(None)));
    assert_eq!(decide_activation(&old_prog, &new_prog, 3, 2048, false, || Ok(())), Ok(ActivationAction::Rebirth(Some(2048))));

    new_prog.rebirthing = true;
    assert_eq!(decide_activation(&old_prog, &new_prog, 0, 0, false, || Ok(())), Ok(ActivationAction::Reply(5)));
    assert_eq!(decide_activation(&old_prog, &new_prog, 3, 2048, false, || Ok(())), Err(RETRY));
}

#[test]
fn grow_enforces_guard_page_and_stack_quota_and_commits_manifest() {
    let codes = GrowCodes { invalid: 1, denied: 3, full: 4 };
    // Arena: 10 pages total, 2 image pages, 4 stack pages, 1 guard page -> 3 heap pages max.
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 10);

    // Zero-page grow succeeds with heap base.
    let plan0 = row.validate_grow(0, 64, codes).unwrap();
    assert_eq!(plan0, GrowPlan { base: 0x8000_2000, first: 2, want: 0 });

    // Requesting 4 pages would encroach on the guard page -> FULL.
    assert_eq!(row.validate_grow(4, 64, codes), Err(codes.full));
    // Requesting over MAX_PAGES_PER_CALL -> INVALID.
    assert_eq!(row.validate_grow(65, 64, codes), Err(codes.invalid));

    // Requesting 3 pages fits exactly.
    let plan = row.validate_grow(3, 64, codes).unwrap();
    assert_eq!(plan, GrowPlan { base: 0x8000_2000, first: 2, want: 3 });

    let mut granted = Vec::new();
    let logged = row.commit_grow(plan.first, &[101, 102, 103], &[0x10000, 0x11000, 0x12000], |p| granted.push(p));
    assert!(logged);
    assert_eq!(row.grown, 3);
    assert_eq!(row.count, 3);
    assert_eq!(granted.len(), 3);
    assert_eq!(granted[0].va, 0x8000_2000);
    assert_eq!(granted[2].va, 0x8000_4000);

    // Any further growth is FULL.
    assert_eq!(row.validate_grow(1, 64, codes), Err(codes.full));
}

#[test]
fn stack_fault_distinguishes_guard_overflow_commit_and_out_of_range() {
    // Arena [0x8000_0000, 0x8001_0000) = 16 pages; stack_pages = 4 -> [0x8000_C000, 0x8001_0000).
    // Guard page is 0x8000_B000.
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 16);
    assert_eq!(row.classify_stack_fault(0x8000_B123), StackFault::GuardOverflow);
    assert_eq!(row.classify_stack_fault(0x8000_AFFF), StackFault::OutOfRange);
    assert_eq!(row.classify_stack_fault(0x8001_0000), StackFault::OutOfRange);
    assert_eq!(row.classify_stack_fault(0x8000_C777), StackFault::Commit(0x8000_C000));

    let page = row.push_stack_page(0x8000_C000, 999, 0x50000);
    assert_eq!(page.va, 0x8000_C000);
    assert_eq!(row.stack.len(), 1);
    assert_eq!(row.held_page_count(), 1);
}

#[test]
fn code_range_validation_neighbors_and_flag_updates() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 32);
    // 1 executable image page directly below heap at 0x8000_1000.
    row.put(0, TestPageOps::from_parts(0x8000_1000, 10, arena_page_flags(0x10000, 7, false, true)));
    row.count = 1;
    // Grow 3 heap pages: 0x8000_2000, 0x8000_3000, 0x8000_4000.
    row.commit_grow(2, &[20, 21, 22], &[0x20000, 0x21000, 0x22000], |_| {});

    // Out-of-bounds or unaligned range denied.
    assert_eq!(row.validate_code_range(0x8000_1000, 1, DENIED, 0xDE_0001), Err((DENIED, 0)));
    assert_eq!(row.validate_code_range(0x8000_2000, 4, DENIED, 0xDE_0001), Err((DENIED, 0)));

    // Compressed pages out -> RECALL.
    row.out = 1;
    assert_eq!(row.validate_code_range(0x8000_2000, 1, DENIED, 0xDE_0001), Err((0xDE_0001, 0)));
    row.out = 0;

    // Valid range [0x8000_2000, 0x8000_3000) has executable image page below and data page above.
    let (at, want) = row.validate_code_range(0x8000_2000, 1, DENIED, 0xDE_0001).unwrap();
    assert_eq!((at, want), (1, 1));
    let (below, above) = row.code_seal_neighbors(at, want, 0x8000_2000);
    assert_eq!(below.map(|p| p.va), Some(0x8000_1000));
    assert!(above.is_none());

    // Seal clears WRITABLE and NX; open restores both.
    row.apply_code_flags(at, want, true, |_, _| {});
    assert_eq!(row.pages[at].expected & (WRITABLE | NX), 0);
    row.apply_code_flags(at, want, false, |_, _| {});
    assert_eq!(row.pages[at].expected & (WRITABLE | NX), WRITABLE | NX);
}

#[test]
fn watch_registration_capacity_idempotence_and_unwatch() {
    let mut row = new_row(15, 5);
    assert_eq!(row.register_watch(53), Ok(15));
    // Re-registering for the same run is idempotent.
    assert_eq!(row.register_watch(53), Ok(15));
    // Second distinct watcher succeeds; third is denied (capacity 2).
    assert_eq!(row.register_watch(54), Ok(15));
    assert_eq!(row.register_watch(55), Err(DENIED));

    // Unwatch while live returns LIVE; unknown watcher returns 0.
    assert_eq!(row.remove_watch(53, 15, false), LIVE);
    assert_eq!(row.remove_watch(55, 15, false), 0);

    // Next run: watcher still holding previous run's watch gets RETRY until it unwatches.
    row.task = 100;
    assert_eq!(row.register_watch(53), Err(RETRY));
    assert_eq!(row.remove_watch(53, 15, true), 0);
    assert_eq!(row.register_watch(53), Ok(100));
}

#[test]
fn loan_slots_take_back_and_bulk_revoke() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 32);
    // Cannot lend unless watching the current run.
    assert!(!row.can_lend(53));
    row.register_watch(53).unwrap();
    assert!(row.can_lend(53));

    let (slot0, va0) = row.reserve_loan_slot().unwrap();
    assert_eq!((slot0, va0), (0, 0x8000_0000 + 32 * 4096));
    row.commit_loan(slot0, 53, 1);

    let (slot1, va1) = row.reserve_loan_slot().unwrap();
    assert_eq!((slot1, va1), (1, va0 + 4096));
    row.commit_loan(slot1, 54, 2);

    // Wrong lender cannot take back slot 0; unaligned or out-of-range VA is INVALID.
    assert_eq!(row.validate_take_back(54, va0), Err(DENIED));
    assert_eq!(row.validate_take_back(53, va0 + 1), Err(INVALID));
    assert_eq!(row.validate_take_back(53, va0 - 4096), Err(INVALID));
    assert_eq!(row.validate_take_back(53, va0), Ok(Some(0)));

    // Revoking lender 53 clears only slot 0.
    let (ended, count) = row.take_ended_loans(|l, _| l.lender == 53);
    assert_eq!(count, 1);
    assert_eq!(ended[0], va0);
    assert_eq!(row.loans[0], Lent::NONE);
    assert_eq!(row.loans[1].lender, 54);

    // Taking back an already-empty slot is a no-op (`Ok(None)`).
    assert_eq!(row.validate_take_back(53, va0), Ok(None));
    let _ = va1;
}

#[test]
fn step_watchers_and_exit_hints_enforce_backoff_and_gone_services() {
    let mut row = new_row(15, 5);
    row.services = [3, 1, 11, 13, 10];
    row.pager = 14;
    row.coordinator = 3;
    row.register_watch(53).unwrap();

    let mut watcher_notifies = Vec::new();
    // First poll at t=100 notifies immediately (tries stays 0 after first send).
    assert!(row.step_watchers(100, |_| false, |_, _| true, |_, _| {}, |h, t, tk| {
        watcher_notifies.push((h, t, tk));
        true
    }));
    assert_eq!(watcher_notifies.len(), 1);

    // Polling at t=110 (< 16 ticks later) is suppressed by backoff.
    row.step_watchers(110, |_| false, |_, _| true, |_, _| {}, |h, t, tk| {
        watcher_notifies.push((h, t, tk));
        true
    });
    assert_eq!(watcher_notifies.len(), 1);

    // Polling at t=116 (>= 16 ticks later) re-sends and bumps tries to 1.
    row.step_watchers(116, |_| false, |_, _| true, |_, _| {}, |h, t, tk| {
        watcher_notifies.push((h, t, tk));
        true
    });
    assert_eq!(watcher_notifies.len(), 2);
    assert_eq!(row.watch[0].tries, 1);

    // Exit hints: service 11 (role 2) is gone -> auto-acked; others notified once at t=200.
    let mut gone_logged = Vec::new();
    let mut exit_notifies = Vec::new();
    row.step_exit_hints(
        200,
        |pd| pd == 11,
        |_, _, holder, bit, acked| gone_logged.push((holder, bit, acked)),
        |holder, _, _, tries, _| {
            exit_notifies.push((holder, tries));
            true
        },
    );
    assert_eq!(gone_logged, vec![(11, 1 << 2, 1 << 2)]);
    assert_eq!(exit_notifies, vec![(3, 0), (1, 0), (13, 0), (10, 0), (14, 0)]);
}

#[test]
fn reclaim_reusable_manifest_separates_arena_boot_stack_and_denim_out() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 16);
    const OUT_MARKER: u64 = 0xDEAD_0000_0000_0000;
    // Page 0: boot frame (outside arena).
    row.put(0, TestPageOps::from_parts(0x6400_0000, 1, 0x10000 | 5));
    // Page 1: arena frame (inside arena).
    row.put(1, TestPageOps::from_parts(0x8000_0000, 2, 0x20000 | 5));
    // Page 2: Denim-compressed page (must not be freed again).
    row.put(2, TestPageOps::from_parts(0x8000_1000, 3, OUT_MARKER));
    row.count = 3;
    row.out = 1;
    // Demand-committed stack page (always returned to arena frame pool).
    row.push_stack_page(0x8000_F000, 4, 0x30000);

    let mut arena_freed = Vec::new();
    let mut boot_zeroed = Vec::new();
    row.reclaim_reusable_manifest(
        |exp| exp == OUT_MARKER,
        |f| arena_freed.push(f),
        |f| boot_zeroed.push(f),
    );
    assert_eq!(boot_zeroed, vec![0x10000]);
    assert_eq!(arena_freed, vec![0x20000, 0x30000]);
    assert_eq!(row.count, 0);
    assert_eq!(row.out, 0);
    assert!(row.pages.is_empty());
    assert!(row.stack.is_empty());
}

#[test]
fn denim_scan_window_and_packed_pages_accounting() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 32);
    row.task = 99;
    row.commit_grow(2, &[1, 2, 3], &[0x10000, 0x11000, 0x12000], |_| {});
    // Bit 0: accessed + heap_data; bit 1: out; bit 2: not accessed + heap_data.
    let vals = [0x10000 | 0x27, 0xBAD0, 0x12000 | 0x07];
    let reply = row
        .denim_scan_window(
            0,
            |p| vals[(p.leaf - 1) as usize],
            |v| v == 0xBAD0,
            |v, _| v & 7 == 7,
        )
        .unwrap();
    assert_eq!(reply[0], 0);
    assert_eq!(reply[1], 0b001); // seen
    assert_eq!(reply[2], 0b101); // held
    assert_eq!(reply[3], 3 | (99u64 << 32));
    assert_eq!(reply[4], 0x8000_2000);

    // Out-of-bounds scan start rejected.
    assert_eq!(row.denim_scan_window(3, |_| 0, |_| false, |_, _| false), Err(INVALID));

    row.out = 5;
    let mut retired = live_reusable_row(43, 8, 0x9000_0000, 32);
    retired.out = 9;
    retired.retired = true;
    assert_eq!(packed_pages_for(&[&row, &retired], 0), 5);
}

#[test]
fn allocate_and_commit_grow_rolls_back_all_frames_on_exhaustion() {
    let codes = GrowCodes { invalid: 1, denied: 3, full: 4 };
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 16);
    let plan = row.validate_grow(3, 64, codes).unwrap();
    let mut pool = vec![0x30000u64, 0x20000u64]; // Only 2 frames available for a 3-page request.
    let mut returned = Vec::new();

    let res = row.allocate_and_commit_grow::<64>(
        plan,
        codes,
        |va| Some((va + 1, 0)),
        || pool.pop(),
        |f| returned.push(f),
        |_| panic!("must not grant pages on rollback"),
    );
    assert_eq!(res, Err(codes.full));
    assert_eq!(returned, vec![0x20000, 0x30000]);
    assert_eq!(row.grown, 0);
    assert_eq!(row.count, 0);
}

#[test]
fn load_program_transaction_rolls_back_frames_on_scan_or_stack_failure() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 8);
    row.stack_top = 0x7001_0000;
    let segments = [(0u64, 8192u64, 8192u64, false, true)];
    let mut next_frame = 0x10000u64;
    let mut freed = Vec::new();

    // Scan failure rolls back both segment frames.
    let err = row.load_program_transaction(
        &segments,
        4096,
        |va, _| {
            let f = next_frame;
            next_frame += 0x1000;
            Some((va + 1, f))
        },
        |_| panic!("should not reach stack mapping"),
        |f| freed.push(f),
        |_| Ok(()),
        |_, _| Err("key_instruction"),
    );
    assert_eq!(err, Err("key_instruction"));
    assert_eq!(freed, vec![0x10000, 0x11000]);
    assert_eq!(row.count, 0);
}

#[test]
fn retire_wait_state_reports_changes_once_per_reason() {
    let mut row = new_row(15, 5);
    // Still live -> why=3, changed=true first time, false second time.
    assert_eq!(row.retire_wait_state(Err(LIVE), || Ok(false)), Ok(Some((3, LIVE, true))));
    assert_eq!(row.retire_wait_state(Err(LIVE), || Ok(false)), Ok(Some((3, LIVE, false))));
    // Dead, waiting for acks -> why=1, changed=true.
    assert_eq!(row.retire_wait_state(Ok(()), || Ok(false)), Ok(Some((1, RETRY, true))));
    // Acked, waiting for pager cleanup -> why=2, changed=true.
    row.acked = REQUIRED;
    assert_eq!(row.retire_wait_state(Ok(()), || Ok(false)), Ok(Some((2, RETRY, true))));
    // All barriers met -> ready to retire.
    assert_eq!(row.retire_wait_state(Ok(()), || Ok(true)), Ok(None));
}

#[test]
fn lend_page_and_has_lent_frame_track_pte_and_revocation() {
    let mut row = live_reusable_row(42, 7, 0x8000_0000, 32);
    row.register_watch(53).unwrap();
    let mut written = (0u64, 0u64);
    let va = row
        .lend_page(
            53,
            1,
            0x90000,
            true,
            |va| Some((va + 8, 0)),
            |leaf, pte| written = (leaf, pte),
        )
        .unwrap();
    assert_eq!(va, row.loan_va(0));
    assert_eq!(written.0, va + 8);
    assert_eq!(written.1 & PHYSICAL_MASK, 0x90000);
    assert_eq!(written.1 & WRITABLE, WRITABLE);
    assert_eq!(written.1 & NX, NX);
    assert!(row.has_lent_frame(53, 0x90000, |addr| (addr == va).then_some(written.1)));
    assert!(!row.has_lent_frame(54, 0x90000, |addr| (addr == va).then_some(written.1)));
}

