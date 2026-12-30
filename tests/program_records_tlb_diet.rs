// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for Wave 8 `kernel/src/program_records.rs` TLB & diet cuts:
//! 1. `set_present` skips `views::invalidate` strictly on `P=0 -> P=1` (Intel SDM Vol. 3A §4.10.2.3)
//!    and always invalidates on `P=1 -> P=0`, `P=0 -> P=0`, and `P=1 -> P=1`.
//! 2. `reap` skips `set_present(false)` on non-tenant records (single-tenant invariant).
//! 3. TTAS `lock()` / `try_lock()` spin on `load(Relaxed)` before `swap(Acquire)` while
//!    servicing `smp::tlb::service()` under contention.
//! 4. `poll()` deadline rescan covers `1..WHEEL_SLOTS` (all 64 future buckets once, zero wrap).
//! 5. Word-wide `u64` `note_kernel_stack` matches byte-by-byte high-water depth at every byte offset.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

const PAGE: u64 = 4096;
const SLICE: u64 = 2 * 1024 * 1024;
const ARENA: u64 = 0x6000_0000_0000;
const WINDOW_PAGES: usize = 256;
const STACK_FIRST: usize = WINDOW_PAGES + 1;
const STACK_PAGES: usize = 4;
const KSTACK_BYTES: usize = 16 * 1024;
const PRESENT: u64 = 1;
const MAX_TICKS: u64 = 64;
const WHEEL_SLOTS: usize = MAX_TICKS as usize + 1;

const SRC: &str = include_str!("../kernel/src/program_records.rs");

fn virtual_page(index: usize, page: usize) -> u64 {
    ARENA + index as u64 * SLICE + page as u64 * PAGE
}

fn model_set_present(
    index: usize,
    image_pages: usize,
    leaves: &mut [u64; 512],
    present: bool,
    invalidated: &mut Vec<u64>,
) {
    for page in (0..image_pages).chain(STACK_FIRST..STACK_FIRST + STACK_PAGES) {
        let entry = &mut leaves[page] as *mut u64;
        unsafe {
            let value = entry.read_volatile();
            if value == 0 {
                continue;
            }
            let next = if present { value | PRESENT } else { value & !PRESENT };
            entry.write_volatile(next);
            if !present || value & PRESENT != 0 {
                invalidated.push(virtual_page(index, page));
            }
        }
    }
}

#[test]
fn set_present_invalidation_matrix_all_transitions() {
    let base_pte = 0x0012_3000u64 | 4 | (10u64 << 59); // U=1, PKEY=10, P=0

    // Case 0: empty PTE (value == 0) never mutates or invalidates.
    let mut leaves = [0u64; 512];
    let mut inv = Vec::new();
    model_set_present(3, 2, &mut leaves, true, &mut inv);
    model_set_present(3, 2, &mut leaves, false, &mut inv);
    assert!(inv.is_empty());
    assert!(leaves.iter().all(|&e| e == 0));

    // Populate 2 image pages + 4 stack pages with P=0.
    leaves[0] = base_pte;
    leaves[1] = base_pte + PAGE;
    for s in 0..STACK_PAGES {
        leaves[STACK_FIRST + s] = base_pte + ((s as u64 + 2) * PAGE) | 2 | (1 << 63);
    }

    // Case 1: P=0 -> P=1 skips all invalidations while setting P=1.
    inv.clear();
    model_set_present(3, 2, &mut leaves, true, &mut inv);
    assert!(inv.is_empty(), "P=0 -> P=1 must issue 0 invlpgs");
    for p in [0, 1, STACK_FIRST, STACK_FIRST + 1, STACK_FIRST + 2, STACK_FIRST + 3] {
        assert_eq!(leaves[p] & PRESENT, PRESENT);
    }

    // Case 2: P=1 -> P=1 (old PTE already present) keeps defensive invalidations.
    inv.clear();
    model_set_present(3, 2, &mut leaves, true, &mut inv);
    assert_eq!(inv.len(), 6, "P=1 -> P=1 must still invalidate");
    assert_eq!(inv[0], virtual_page(3, 0));
    assert_eq!(inv[5], virtual_page(3, STACK_FIRST + 3));

    // Case 3: P=1 -> P=0 clears P and invalidates every page.
    inv.clear();
    model_set_present(3, 2, &mut leaves, false, &mut inv);
    assert_eq!(inv.len(), 6, "P=1 -> P=0 must invalidate every page");
    for p in [0, 1, STACK_FIRST, STACK_FIRST + 1, STACK_FIRST + 2, STACK_FIRST + 3] {
        assert_eq!(leaves[p] & PRESENT, 0);
    }

    // Case 4: P=0 -> P=0 (present == false) still invalidates conservatively.
    inv.clear();
    model_set_present(3, 2, &mut leaves, false, &mut inv);
    assert_eq!(inv.len(), 6, "present == false must always invalidate");
}

#[test]
fn record_switch_halves_tlb_invalidations() {
    let mut rec_a = [0u64; 512];
    let mut rec_b = [0u64; 512];
    for p in (0..WINDOW_PAGES).chain(STACK_FIRST..STACK_FIRST + STACK_PAGES) {
        rec_a[p] = ((p as u64 + 1) * PAGE) | 4;
        rec_b[p] = ((p as u64 + 1000) * PAGE) | 4;
    }
    let pages_per_record = WINDOW_PAGES + STACK_PAGES; // 260

    // First dispatch from idle (tenant == 0 -> A): 0 invalidations!
    let mut inv = Vec::new();
    model_set_present(0, WINDOW_PAGES, &mut rec_a, true, &mut inv);
    assert_eq!(inv.len(), 0);

    // Switch A -> B: only A's P=1 -> P=0 invalidates (260, down from 520).
    inv.clear();
    model_set_present(0, WINDOW_PAGES, &mut rec_a, false, &mut inv);
    model_set_present(1, WINDOW_PAGES, &mut rec_b, true, &mut inv);
    assert_eq!(inv.len(), pages_per_record);
    assert!(inv.iter().all(|&va| va >= ARENA && va < ARENA + SLICE));
}

#[test]
fn ttas_lock_avoids_rfo_swaps_and_services_shootdowns() {
    let locked = Arc::new(AtomicBool::new(true));
    let shootdown_pending = Arc::new(AtomicBool::new(true));
    let shootdown_serviced = Arc::new(AtomicUsize::new(0));
    let swap_attempts = Arc::new(AtomicUsize::new(0));

    let l = locked.clone();
    let sp = shootdown_pending.clone();
    let ss = shootdown_serviced.clone();
    let sa = swap_attempts.clone();

    // Contender simulates guest_core spinning in TTAS `lock()` while core 0 holds lock
    // and waits for a TLB shootdown ack.
    let waiter = thread::spawn(move || {
        while l.load(Ordering::Relaxed) || {
            sa.fetch_add(1, Ordering::Relaxed);
            l.swap(true, Ordering::Acquire)
        } {
            if sp.swap(false, Ordering::AcqRel) {
                ss.fetch_add(1, Ordering::Release);
            }
            core::hint::spin_loop();
        }
        // Release acquired lock.
        l.store(false, Ordering::Release);
    });

    // Holder waits until contender services the shootdown (proves zero deadlock).
    while shootdown_serviced.load(Ordering::Acquire) == 0 {
        core::hint::spin_loop();
    }
    // While locked was true, contender must have issued ZERO atomic swaps!
    assert_eq!(swap_attempts.load(Ordering::Relaxed), 0);

    // Release lock; contender should acquire in exactly 1 swap.
    locked.store(false, Ordering::Release);
    waiter.join().unwrap();
    assert_eq!(swap_attempts.load(Ordering::Relaxed), 1);
    assert!(!locked.load(Ordering::Acquire));

    // TTAS try_lock while held also issues 0 swaps.
    locked.store(true, Ordering::Release);
    let mut try_swaps = 0usize;
    let acquired = !locked.load(Ordering::Relaxed) && {
        try_swaps += 1;
        !locked.swap(true, Ordering::Acquire)
    };
    assert!(!acquired);
    assert_eq!(try_swaps, 0);
}

#[test]
fn deadline_wheel_scan_visits_all_future_buckets_exactly_once() {
    for now in 0u64..200 {
        let mut visits = [0usize; WHEEL_SLOTS];
        for d in 1..WHEEL_SLOTS as u64 {
            visits[(now + d) as usize % WHEEL_SLOTS] += 1;
        }
        let now_slot = now as usize % WHEEL_SLOTS;
        assert_eq!(visits[now_slot], 0, "now={now} slot must not be rescanned");
        for (slot, &count) in visits.iter().enumerate() {
            if slot != now_slot {
                assert_eq!(count, 1, "now={now} slot={slot} visited {count} times");
            }
        }
    }

    // Exhaustive earliest-deadline accuracy for every valid armed offset d in 1..=MAX_TICKS.
    let wheel: [[AtomicU64; 2]; WHEEL_SLOTS] =
        [const { [const { AtomicU64::new(0) }; 2] }; WHEEL_SLOTS];
    for now in [0u64, 1, 60, 64, 65, 129, 10_000] {
        // Empty wheel -> u64::MAX
        let mut earliest = u64::MAX;
        for d in 1..WHEEL_SLOTS as u64 {
            if wheel[(now + d) as usize % WHEEL_SLOTS]
                .iter()
                .any(|w| w.load(Ordering::Relaxed) != 0)
            {
                earliest = earliest.min(now + d);
                break;
            }
        }
        assert_eq!(earliest, u64::MAX);

        // Single armed bucket at every d in 1..=MAX_TICKS
        for target_d in 1..=MAX_TICKS {
            let slot = (now + target_d) as usize % WHEEL_SLOTS;
            wheel[slot][1].store(1 << 7, Ordering::Relaxed);
            let mut found = u64::MAX;
            for d in 1..WHEEL_SLOTS as u64 {
                if wheel[(now + d) as usize % WHEEL_SLOTS]
                    .iter()
                    .any(|w| w.load(Ordering::Relaxed) != 0)
                {
                    found = found.min(now + d);
                    break;
                }
            }
            assert_eq!(found, now + target_d);
            wheel[slot][1].store(0, Ordering::Relaxed);
        }
    }
}

fn note_kernel_stack_words(buf: &[u64; KSTACK_BYTES / 8]) -> usize {
    let i = buf.iter().position(|&w| w != 0);
    let untouched =
        i.map_or(KSTACK_BYTES, |i| i * 8 + buf[i].to_le().trailing_zeros() as usize / 8);
    KSTACK_BYTES - untouched
}

fn note_kernel_stack_bytes_ref(bytes: &[u8; KSTACK_BYTES]) -> usize {
    let untouched = bytes.iter().take_while(|b| **b == 0).count();
    KSTACK_BYTES - untouched
}

#[test]
fn word_wide_kstack_scan_matches_byte_scan_at_every_offset() {
    let mut stack = vec![0u64; KSTACK_BYTES / 8].into_boxed_slice();
    let words: &mut [u64; KSTACK_BYTES / 8] = (&mut *stack).try_into().unwrap();

    // All-zero stack -> depth 0.
    assert_eq!(note_kernel_stack_words(words), 0);

    // Exhaustively test every single byte offset 0..16384 with multiple non-zero byte values.
    for &marker in &[0x01u8, 0x80u8, 0x42u8, 0xFFu8] {
        for offset in 0..KSTACK_BYTES {
            words.fill(0);
            let bytes = unsafe {
                core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, KSTACK_BYTES)
            };
            bytes[offset] = marker;
            // Also dirty higher bytes to ensure only the lowest non-zero byte determines depth.
            if offset + 13 < KSTACK_BYTES {
                bytes[offset + 13] = 0xAA;
            }
            let bytes_ref: &[u8; KSTACK_BYTES] = (&*bytes).try_into().unwrap();
            let got = note_kernel_stack_words(words);
            let want = note_kernel_stack_bytes_ref(bytes_ref);
            assert_eq!(got, want, "mismatch at offset={offset} marker={marker:#x}");
            assert_eq!(got, KSTACK_BYTES - offset);
        }
    }
}

#[test]
fn production_source_keeps_all_wave8_invariants() {
    // 1. P=0 -> P=1 skip in set_present.
    let set_present = SRC.split("fn set_present(").nth(1).expect("set_present");
    let set_present = &set_present[..set_present.find("\n/// Called before").expect("end")];
    assert!(
        set_present.contains("if !present||value&PRESENT!=0{crate::views::invalidate("),
        "set_present must skip invalidate only on P=0 -> P=1: {set_present}"
    );

    // 2. Non-tenant skip in reap.
    let reap = SRC.split("fn reap(){").nth(1).expect("reap");
    let reap = &reap[..reap.find("\n/// How deep").expect("end")];
    assert!(reap.contains("if TENANT.load(Ordering::Relaxed)==cursor+1{evict();}"));
    assert!(!reap.contains("set_present("), "reap must not call set_present on non-tenants");

    // 3. TTAS lock + try_lock with shootdown servicing.
    let lock = SRC.split("pub fn lock()->Held{").nth(1).expect("lock");
    let lock = &lock[..lock.find("\npub fn count(").expect("end")];
    assert!(lock.contains("LOCKED.load(Ordering::Relaxed)||LOCKED.swap(true,Ordering::Acquire)"));
    assert!(lock.contains("crate::smp::tlb::service();"));
    assert!(lock.contains("!LOCKED.load(Ordering::Relaxed)&&!LOCKED.swap(true,Ordering::Acquire)"));

    // 4. Bounded wheel scan in poll (no 1..=100 wrap).
    let poll = SRC.split("pub fn poll(now:u64){").nth(1).expect("poll");
    let poll = &poll[..poll.find("\nfn reap()").expect("end")];
    assert!(poll.contains("for d in 1..WHEEL_SLOTS as u64{"));
    assert!(!poll.contains("1..=100"));

    // 5. Word-wide u64 kstack high-water scan.
    let kstack = SRC.split("fn note_kernel_stack(").nth(1).expect("note_kernel_stack");
    let kstack = &kstack[..kstack.find("\n/// Reserves").expect("end")];
    assert!(kstack.contains("*const u64") && kstack.contains("KSTACK_BYTES/8"));
    assert!(kstack.contains("trailing_zeros()"));
}
