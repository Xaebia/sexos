// SPDX-License-Identifier: GPL-3.0-only
//! Host regression tests for `kernel/src/scheduler.rs` hot-path & cache-line invariants:
//! 1. `#[repr(align(64))]` per-core isolation (zero inter-core false sharing).
//! 2. `smp::ONLINE`-bounded, read-first `purge_handoff` and FPU-loaded clear.
//! 3. `ADMISSION_BACKLOG`-gated `retry_admission` with concurrent multi-core drain and re-arm.
//! 4. `note_dispatch` dirty-checked bitmasks, single-winner tick rollover, and zero-budget exit.
//! 5. Single-writer `last_domain` IBPB transitions and core-private flag/counter semantics.
//! 6. Source-level invariant anchors on `kernel/src/scheduler.rs` (Dekker SeqCst, dead-code deletion).
#![allow(dead_code)]

#[path = "../crates/sex-kernel-rules/src/task_ownership.rs"]
mod task_ownership;
#[path = "../crates/sex-kernel-rules/src/scheduler_queue.rs"]
mod scheduler_queue;

use scheduler_queue::{BoundedQueue, PushError};
use std::mem::{align_of, size_of};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use task_ownership::{Admission, Phase, TaskOwnership};

const R: Ordering = Ordering::Relaxed;
const A: Ordering = Ordering::Acquire;
const L: Ordering = Ordering::Release;
const AR: Ordering = Ordering::AcqRel;

struct MockTask {
    pd_id: u64,
    state: TaskOwnership,
}

impl MockTask {
    fn new(pd_id: u64) -> Self {
        Self { pd_id, state: TaskOwnership::new() }
    }
}

#[repr(align(64))]
struct AlignedCore {
    core_id: u32,
    handoff: AtomicPtr<MockTask>,
    fpu_loaded: AtomicPtr<MockTask>,
    last_domain: AtomicU64,
    switch_at: AtomicU64,
    polling: AtomicBool,
    slot_reads: AtomicUsize,
    slot_cas: AtomicUsize,
}

impl AlignedCore {
    const fn new(core_id: u32) -> Self {
        Self {
            core_id,
            handoff: AtomicPtr::new(ptr::null_mut()),
            fpu_loaded: AtomicPtr::new(ptr::null_mut()),
            last_domain: AtomicU64::new(0),
            switch_at: AtomicU64::new(0),
            polling: AtomicBool::new(false),
            slot_reads: AtomicUsize::new(0),
            slot_cas: AtomicUsize::new(0),
        }
    }
}

const fn make_cores() -> [AlignedCore; 128] {
    let mut arr = [const { AlignedCore::new(0) }; 128];
    let mut i = 0;
    while i < 128 {
        arr[i].core_id = i as u32;
        i += 1;
    }
    arr
}

fn online_slice<'a>(cores: &'a [AlignedCore; 128], online: &AtomicU32) -> &'a [AlignedCore] {
    &cores[..(online.load(A) as usize).clamp(1, cores.len())]
}

fn purge_handoff_model(
    cores: &[AlignedCore; 128],
    online: &AtomicU32,
    task: *mut MockTask,
    pd: u32,
    heap: std::ops::Range<usize>,
    mut retire: impl FnMut(*mut MockTask, u32) -> bool,
) -> usize {
    if task.is_null() && pd == 0 {
        return 0;
    }
    let mut purged = 0;
    for s in online_slice(cores, online) {
        s.slot_reads.fetch_add(1, R);
        let t = s.handoff.load(A);
        let hit = if pd == 0 {
            t == task
        } else {
            heap.contains(&(t as usize)) && unsafe { (*t).pd_id } == pd as u64
        };
        if hit {
            s.slot_cas.fetch_add(1, R);
            if s.handoff.compare_exchange(t, ptr::null_mut(), AR, A).is_ok() {
                purged += 1;
                let st = unsafe { (*t).state.snapshot() };
                if st.exited && st.phase == Phase::Queued {
                    retire(t, s.core_id);
                }
            }
        }
    }
    purged
}

#[test]
fn scheduler_cacheline_alignment_prevents_cross_core_false_sharing() {
    assert_eq!(align_of::<AlignedCore>(), 64);
    assert_eq!(size_of::<AlignedCore>() % 64, 0);
    let cores = make_cores();
    for i in 0..cores.len() {
        let base = (&cores[i] as *const AlignedCore) as usize;
        assert_eq!(base % 64, 0, "core {i} not 64-byte aligned");
        if i + 1 < cores.len() {
            let next = (&cores[i + 1] as *const AlignedCore) as usize;
            assert!(next - base >= 64, "cores {i} and {} share a cache line", i + 1);
            let p_a = (&cores[i].polling as *const AtomicBool) as usize / 64;
            let p_b = (&cores[i + 1].polling as *const AtomicBool) as usize / 64;
            assert_ne!(p_a, p_b, "polling flags share cache line across adjacent cores");
            let f_a = (&cores[i].fpu_loaded as *const AtomicPtr<MockTask>) as usize / 64;
            let f_b = (&cores[i + 1].fpu_loaded as *const AtomicPtr<MockTask>) as usize / 64;
            assert_ne!(f_a, f_b, "fpu_loaded shares cache line across adjacent cores");
            let l_a = (&cores[i].last_domain as *const AtomicU64) as usize / 64;
            let l_b = (&cores[i + 1].last_domain as *const AtomicU64) as usize / 64;
            assert_ne!(l_a, l_b, "last_domain shares cache line across adjacent cores");
            let s_a = (&cores[i].switch_at as *const AtomicU64) as usize / 64;
            let s_b = (&cores[i + 1].switch_at as *const AtomicU64) as usize / 64;
            assert_ne!(s_a, s_b, "switch_at shares cache line across adjacent cores");
        }
    }
}

#[test]
fn online_bounded_purge_handoff_and_fpu_clear_skip_offline_cores() {
    let cores = make_cores();
    let online = AtomicU32::new(4);

    // Clamp checks: 0 -> 1, 256 -> 128.
    assert_eq!(online_slice(&cores, &AtomicU32::new(0)).len(), 1);
    assert_eq!(online_slice(&cores, &AtomicU32::new(256)).len(), 128);
    assert_eq!(online_slice(&cores, &online).len(), 4);

    let mut t1 = Box::new(MockTask::new(11));
    let mut t2 = Box::new(MockTask::new(22));
    let mut t_off = Box::new(MockTask::new(11));
    let p1 = &mut *t1 as *mut MockTask;
    let p2 = &mut *t2 as *mut MockTask;
    let p_off = &mut *t_off as *mut MockTask;
    let lo = (p1 as usize).min(p2 as usize).min(p_off as usize);
    let hi = (p1 as usize).max(p2 as usize).max(p_off as usize) + size_of::<MockTask>();
    let heap = lo..hi;

    // Put t1 in Queued + Exited state on core 2's handoff; t2 on core 1; t_off on offline core 7.
    assert!(t1.state.activate());
    assert_eq!(t1.state.try_admit(|| { cores[2].handoff.store(p1, L); Ok::<(), ()>(()) }), Admission::Published);
    assert!(t1.state.exit());
    assert_eq!(t1.state.snapshot().phase, Phase::Queued);
    cores[1].handoff.store(p2, L);
    cores[7].handoff.store(p_off, L);
    // Bogus non-heap pointer on core 3 must not be dereferenced by purge_handoff_for_pd.
    cores[3].handoff.store(0x1234usize as *mut MockTask, L);

    // Null task / zero pd short-circuit with zero core reads.
    assert_eq!(purge_handoff_model(&cores, &online, ptr::null_mut(), 0, heap.clone(), |_, _| false), 0);
    assert_eq!(cores[0].slot_reads.load(R), 0);

    // Task purge scans only 4 online cores and issues only 1 CAS (on core 2), retiring t1 -> Dead.
    let n = purge_handoff_model(&cores, &online, p1, 0, heap.clone(), |t, c| unsafe { (*t).state.begin_dispatch(c) });
    assert_eq!(n, 1);
    assert!(cores[2].handoff.load(A).is_null());
    assert_eq!(t1.state.snapshot().phase, Phase::Dead);
    assert_eq!(cores[1].handoff.load(A), p2);
    assert_eq!(cores[7].handoff.load(A), p_off, "offline core 7 must remain untouched");
    for c in 0..4 {
        assert_eq!(cores[c].slot_reads.load(R), 1, "online core {c} scanned once");
        assert_eq!(cores[c].slot_cas.load(R), usize::from(c == 2), "only matching core {c} CASed");
    }
    for c in 4..128 {
        assert_eq!(cores[c].slot_reads.load(R), 0, "offline core {c} must not be touched");
    }

    // PD purge clears pd=22 on core 1, skips non-heap pointer on core 3 and offline core 7.
    let n_pd = purge_handoff_model(&cores, &online, ptr::null_mut(), 22, heap.clone(), |t, c| unsafe { (*t).state.begin_dispatch(c) });
    assert_eq!(n_pd, 1);
    assert!(cores[1].handoff.load(A).is_null());
    assert_eq!(cores[3].handoff.load(A), 0x1234usize as *mut MockTask);
    assert_eq!(cores[7].handoff.load(A), p_off);

    // Rearm FPU clear: bounded to online cores, CAS only where fpu_loaded == me.
    cores[2].fpu_loaded.store(p1, L);
    cores[9].fpu_loaded.store(p1, L);
    let mut fpu_reads = 0usize;
    let mut fpu_cas = 0usize;
    for s in online_slice(&cores, &online) {
        fpu_reads += 1;
        if s.fpu_loaded.load(A) == p1 {
            fpu_cas += 1;
            let _ = s.fpu_loaded.compare_exchange(p1, ptr::null_mut(), AR, A);
        }
    }
    assert_eq!(fpu_reads, 4);
    assert_eq!(fpu_cas, 1);
    assert!(cores[2].fpu_loaded.load(A).is_null());
    assert_eq!(cores[9].fpu_loaded.load(A), p1, "offline core 9 FPU slot untouched");
}

#[test]
fn admission_backlog_gates_idle_scan_and_drains_deferred_tasks_under_concurrency() {
    const TOTAL: usize = 96;
    const BATCH: u32 = 32;
    let queue: BoundedQueue<MockTask, 8> = BoundedQueue::new();
    let backlog = AtomicU32::new(0);
    let cursor = AtomicU32::new(0);
    let registry_lookups = AtomicUsize::new(0);

    let mut tasks: Vec<Box<MockTask>> = (0..TOTAL).map(|i| Box::new(MockTask::new(i as u64 + 1))).collect();
    let ptrs: Vec<AtomicPtr<MockTask>> = tasks.iter_mut().map(|t| AtomicPtr::new(&mut **t as *mut MockTask)).collect();
    for slot in &ptrs[0..16] {
        assert!(unsafe { (*slot.load(R)).state.activate() });
    }

    let admit = |p: *mut MockTask| -> Admission {
        let mut deferred = false;
        let adm = unsafe {
            (*p).state.try_admit(|| {
                queue.try_push(p).inspect_err(|_| deferred = true)
            })
        };
        if deferred {
            backlog.fetch_max((TOTAL as u32).saturating_add(BATCH), AR);
        }
        adm
    };

    let retry = || {
        if backlog.load(A) == 0 {
            return;
        }
        if backlog.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(BATCH))).is_err() {
            return;
        }
        let start = cursor.fetch_add(BATCH, R);
        for off in 0..BATCH {
            let id = start.wrapping_add(off) % (TOTAL as u32);
            registry_lookups.fetch_add(1, R);
            let p = ptrs[id as usize].load(A);
            if unsafe { (*p).state.needs_admission() } {
                let _ = admit(p);
            }
        }
    };

    // 1. With backlog == 0, retry_admission performs zero registry scans.
    for _ in 0..100 {
        retry();
    }
    assert_eq!(registry_lookups.load(R), 0);

    // 2. Fill all 8 slots of queue; 9th..16th tasks hit QueueFull -> Deferred and arm backlog.
    for slot in &ptrs[0..8] {
        assert_eq!(admit(slot.load(R)), Admission::Published);
    }
    assert_eq!(backlog.load(A), 0);
    for slot in &ptrs[8..16] {
        let p = slot.load(R);
        assert_eq!(admit(p), Admission::Deferred);
        assert!(unsafe { (*p).state.needs_admission() });
    }
    assert_eq!(backlog.load(A), TOTAL as u32 + BATCH);

    // 3. Run 4 concurrent workers retrying + consuming until all 16 complete.
    let consumed = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while consumed.load(A) < 16 {
                    retry();
                    let t = queue.steal();
                    if !t.is_null() {
                        assert!(unsafe { (*t).state.begin_dispatch(0) });
                        assert!(unsafe { (*t).state.attach(0) });
                        assert!(unsafe { (*t).state.exit() });
                        assert!(unsafe { (*t).state.begin_switch_out(0) });
                        assert!(unsafe { (*t).state.release_after_stack_switch(0) });
                        consumed.fetch_add(1, AR);
                    } else {
                        thread::yield_now();
                    }
                }
            });
        }
    });
    assert_eq!(consumed.load(A), 16);
    for slot in &ptrs[0..16] {
        assert_eq!(unsafe { (*slot.load(R)).state.snapshot().phase }, Phase::Dead);
    }

    // 4. Exit remaining tasks (16..TOTAL) so backlog drains cleanly to 0.
    for slot in &ptrs[16..TOTAL] {
        assert!(unsafe { (*slot.load(R)).state.exit() });
    }
    for _ in 0..10 {
        retry();
    }
    assert_eq!(backlog.load(A), 0, "backlog must drain to 0 once no deferred tasks remain");
    let after_drain = registry_lookups.load(R);
    for _ in 0..50 {
        retry();
    }
    assert_eq!(registry_lookups.load(R), after_drain, "zero scans after backlog reaches 0");
    let _ = PushError::Full;
}

#[test]
fn persistently_full_high_id_queue_never_starves_low_id_domain() {
    // Regression test for top-down cursor starvation: a persistently full high-ID core
    // (e.g. guest_core running program_records >= 1024) re-arms ADMISSION_BACKLOG on every
    // retry; a low-ID service (e.g. Core 0, id=5) on an empty queue MUST still be admitted
    // within one round-robin lap (ceil(TOTAL / BATCH) ticks).
    const TOTAL: usize = 96;
    const BATCH: u32 = 32;
    const LOW_ID: usize = 5;
    const HIGH_ID: usize = 90;

    // 1. Negative control: demonstrate the old coupled top-down cursor permanently starves id=5.
    {
        let q_low: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let q_high: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let mut fillers_hi: Vec<Box<MockTask>> = (0..4).map(|i| Box::new(MockTask::new(200 + i))).collect();
        for f in &mut fillers_hi {
            q_high.try_push(&mut **f as *mut MockTask).unwrap();
        }
        let mut tasks: Vec<Box<MockTask>> = (0..TOTAL).map(|i| Box::new(MockTask::new(i as u64))).collect();
        let ptrs: Vec<*mut MockTask> = tasks.iter_mut().map(|t| &mut **t as *mut MockTask).collect();
        assert!(unsafe { (*ptrs[LOW_ID]).state.activate() });
        assert!(unsafe { (*ptrs[HIGH_ID]).state.activate() });

        let backlog = AtomicU32::new(0);
        let old_admit = |id: usize| -> Admission {
            let p = ptrs[id];
            let q = if id < 32 { &q_low } else { &q_high };
            let mut deferred = false;
            let adm = unsafe { (*p).state.try_admit(|| q.try_push(p).inspect_err(|_| deferred = true)) };
            if deferred {
                backlog.fetch_max(TOTAL as u32, AR);
            }
            adm
        };
        // Both id=5 (temporarily full) and id=90 (persistently full) are Deferred; then q_low empties.
        let mut fillers_lo: Vec<Box<MockTask>> = (0..4).map(|i| Box::new(MockTask::new(300 + i))).collect();
        for f in &mut fillers_lo {
            q_low.try_push(&mut **f as *mut MockTask).unwrap();
        }
        assert_eq!(old_admit(LOW_ID), Admission::Deferred);
        assert_eq!(old_admit(HIGH_ID), Admission::Deferred);
        for _ in 0..4 {
            assert!(!q_low.steal().is_null());
        }
        // Under the old top-down scan, 64 ticks keep bouncing in [64..96) and never reach id=5.
        for _ in 0..64 {
            let Ok(cur) = backlog.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(BATCH))) else {
                continue;
            };
            for id in cur.saturating_sub(BATCH)..cur {
                if unsafe { (*ptrs[id as usize]).state.needs_admission() } {
                    let _ = old_admit(id as usize);
                }
            }
        }
        assert!(
            unsafe { (*ptrs[LOW_ID]).state.needs_admission() },
            "negative control: old top-down cursor must starve id=5 when id=90 stays full"
        );
    }

    // 2. Fixed round-robin RETRY_CURSOR + ADMISSION_BACKLOG admits id=5 in <= 3 ticks from any cursor.
    for init_cursor in [0u32, 32, 64, 80, u32::MAX - 15] {
        let q_low: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let q_high: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let mut fillers_hi: Vec<Box<MockTask>> = (0..4).map(|i| Box::new(MockTask::new(200 + i))).collect();
        for f in &mut fillers_hi {
            q_high.try_push(&mut **f as *mut MockTask).unwrap();
        }
        let mut tasks: Vec<Box<MockTask>> = (0..TOTAL).map(|i| Box::new(MockTask::new(i as u64))).collect();
        let ptrs: Vec<*mut MockTask> = tasks.iter_mut().map(|t| &mut **t as *mut MockTask).collect();
        assert!(unsafe { (*ptrs[LOW_ID]).state.activate() });
        assert!(unsafe { (*ptrs[HIGH_ID]).state.activate() });

        let backlog = AtomicU32::new(0);
        let cursor = AtomicU32::new(init_cursor);
        let admit = |id: usize| -> Admission {
            let p = ptrs[id];
            let q = if id < 32 { &q_low } else { &q_high };
            let mut deferred = false;
            let adm = unsafe { (*p).state.try_admit(|| q.try_push(p).inspect_err(|_| deferred = true)) };
            if deferred {
                backlog.fetch_max((TOTAL as u32).saturating_add(BATCH), AR);
            }
            adm
        };

        let mut fillers_lo: Vec<Box<MockTask>> = (0..4).map(|i| Box::new(MockTask::new(300 + i))).collect();
        for f in &mut fillers_lo {
            q_low.try_push(&mut **f as *mut MockTask).unwrap();
        }
        assert_eq!(admit(LOW_ID), Admission::Deferred);
        assert_eq!(admit(HIGH_ID), Admission::Deferred);
        for _ in 0..4 {
            assert!(!q_low.steal().is_null());
        }

        let mut steps = 0u32;
        while unsafe { (*ptrs[LOW_ID]).state.needs_admission() } {
            steps += 1;
            assert!(steps <= 4, "id=5 starved past one lap from init_cursor={init_cursor}");
            if backlog.load(A) == 0 {
                break;
            }
            if backlog.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(BATCH))).is_err() {
                continue;
            }
            let start = cursor.fetch_add(BATCH, R);
            for off in 0..BATCH {
                let id = start.wrapping_add(off) as usize % TOTAL;
                if unsafe { (*ptrs[id]).state.needs_admission() } {
                    let _ = admit(id);
                }
            }
        }
        assert_eq!(unsafe { (*ptrs[LOW_ID]).state.snapshot().phase }, Phase::Queued);
        assert_eq!(q_low.steal(), ptrs[LOW_ID]);
        assert!(
            unsafe { (*ptrs[HIGH_ID]).state.needs_admission() },
            "id=90 stays deferred on permanently full queue B"
        );
    }
}

#[test]
fn retry_cursor_u64_never_skips_domains_across_u32_max_boundary() {
    // Regression test for u32 wrap discontinuity: when TOTAL does not divide 2^32
    // (e.g. TOTAL=96, 2^32 % 96 == 64), wrapping AtomicU32 across u32::MAX jumps
    // from residue 63 straight to 0 and skips domains 64..96 (stranding id=95 while
    // backlog drains to 0). AtomicU64 remains continuous across u32::MAX.
    const TOTAL: usize = 96;
    const BATCH: u32 = 32;
    const TARGET: usize = 95;
    const INIT_U32: u32 = u32::MAX - 63;

    // 1. Negative control: AtomicU32 skips id=95 across the u32::MAX boundary and drains to 0.
    {
        let queue: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let mut task = Box::new(MockTask::new(TARGET as u64));
        let ptr = &mut *task as *mut MockTask;
        assert!(task.state.activate());
        let backlog = AtomicU32::new(TOTAL as u32 + BATCH);
        let cursor = AtomicU32::new(INIT_U32);
        while backlog.load(A) != 0 {
            if backlog.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(BATCH))).is_err() {
                continue;
            }
            let start = cursor.fetch_add(BATCH, R);
            for off in 0..BATCH {
                let id = (start.wrapping_add(off) % TOTAL as u32) as usize;
                if id == TARGET && unsafe { (*ptr).state.needs_admission() } {
                    assert_eq!(unsafe { (*ptr).state.try_admit(|| queue.try_push(ptr)) }, Admission::Published);
                }
            }
        }
        assert_eq!(backlog.load(A), 0);
        assert!(
            unsafe { (*ptr).state.needs_admission() },
            "negative control: u32 cursor wrap must skip id=95 when TOTAL=96"
        );
    }

    // 2. Fixed AtomicU64 cursor visits all 96 domains continuously across u32::MAX and admits id=95.
    {
        let queue: BoundedQueue<MockTask, 4> = BoundedQueue::new();
        let mut task = Box::new(MockTask::new(TARGET as u64));
        let ptr = &mut *task as *mut MockTask;
        assert!(task.state.activate());
        let backlog = AtomicU32::new(TOTAL as u32 + BATCH);
        let cursor = AtomicU64::new(INIT_U32 as u64);
        let mut visited = [false; TOTAL];
        while backlog.load(A) != 0 {
            if backlog.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(BATCH))).is_err() {
                continue;
            }
            let start = cursor.fetch_add(BATCH as u64, R);
            for off in 0..BATCH {
                let id = (start.wrapping_add(off as u64) % TOTAL as u64) as usize;
                visited[id] = true;
                if id == TARGET && unsafe { (*ptr).state.needs_admission() } {
                    assert_eq!(unsafe { (*ptr).state.try_admit(|| queue.try_push(ptr)) }, Admission::Published);
                }
            }
        }
        assert!(visited.iter().all(|&v| v), "every domain 0..96 must be visited across u32::MAX");
        assert_eq!(unsafe { (*ptr).state.snapshot().phase }, Phase::Queued);
        assert_eq!(queue.steal(), ptr);
        assert_eq!(backlog.load(A), 0);
    }
}

#[test]
fn note_dispatch_dirty_check_idempotence_and_budget_zero_fast_path() {
    struct ActiveTracker {
        win_mask: AtomicU64,
        sec_mask: AtomicU64,
        win_start: AtomicU64,
        sec_start: AtomicU64,
        win_peak: AtomicU64,
        switches_prev: AtomicU64,
        budget: AtomicU64,
        rmw_ops: AtomicUsize,
        logs: AtomicUsize,
        last_log: AtomicU64,
    }
    impl ActiveTracker {
        fn new(budget: u64) -> Self {
            Self {
                win_mask: AtomicU64::new(0),
                sec_mask: AtomicU64::new(0),
                win_start: AtomicU64::new(0),
                sec_start: AtomicU64::new(0),
                win_peak: AtomicU64::new(0),
                switches_prev: AtomicU64::new(0),
                budget: AtomicU64::new(budget),
                rmw_ops: AtomicUsize::new(0),
                logs: AtomicUsize::new(0),
                last_log: AtomicU64::new(0),
            }
        }
        fn tick_elapsed(&self, start: &AtomicU64, now: u64, period: u64) -> bool {
            let s = start.load(R);
            if now.saturating_sub(s) >= period {
                self.rmw_ops.fetch_add(1, R);
                start.compare_exchange(s, now, R, R).is_ok()
            } else {
                false
            }
        }
        fn note_dispatch(&self, pd: u64, now: u64, cores: &[AlignedCore]) {
            if self.budget.load(R) == 0 {
                return;
            }
            let bit = 1u64 << (pd & 63);
            for m in [&self.win_mask, &self.sec_mask] {
                if m.load(R) & bit == 0 {
                    self.rmw_ops.fetch_add(1, R);
                    m.fetch_or(bit, R);
                }
            }
            if self.tick_elapsed(&self.win_start, now, 10) {
                self.rmw_ops.fetch_add(2, R);
                self.win_peak.fetch_max(self.win_mask.swap(0, R).count_ones() as u64, R);
            }
            if self.tick_elapsed(&self.sec_start, now, 1000)
                && self.budget.load(R) != 0
                && self.budget.try_update(AR, A, |v| v.checked_sub(1)).is_ok()
            {
                let (mask, peak) = (self.sec_mask.swap(0, R), self.win_peak.swap(0, R));
                let tot: u64 = cores.iter().map(|s| s.switch_at.load(R)).sum();
                let sw = tot.saturating_sub(self.switches_prev.swap(tot, R));
                self.logs.fetch_add(1, R);
                self.last_log.store((mask.count_ones() as u64) << 48 | (peak << 32) | sw, R);
            }
        }
    }

    let cores = [AlignedCore::new(0), AlignedCore::new(1)];
    let tracker = ActiveTracker::new(2);

    // 1,000 switches across 3 domains in ticks 1..9 -> only 3*2 = 6 bitmask RMWs (not 3,000!).
    for i in 0..1000u64 {
        let c = &cores[(i & 1) as usize];
        let n = c.switch_at.load(R);
        c.switch_at.store(n + 1, R);
        tracker.note_dispatch((i % 3) + 1, 5, &cores);
    }
    assert_eq!(tracker.rmw_ops.load(R), 6, "dirty-check must eliminate repeat fetch_or RMWs");

    // Window rollover at tick 10 includes pd=4 (peak=4); second rollover at tick 1000 logs 1st line.
    tracker.note_dispatch(4, 10, &cores);
    tracker.note_dispatch(5, 1000, &cores);
    assert_eq!(tracker.logs.load(R), 1);
    let packed = tracker.last_log.load(R);
    assert_eq!(packed >> 48, 5, "5 distinct domains (1,2,3,4,5) in first second");
    assert_eq!((packed >> 32) & 0xFFFF, 4, "window peak was 4 (domains 1..=4)");
    assert_eq!(packed & 0xFFFF_FFFF, 1000, "exact sum of per-core switch_at");

    // Cross-core stale `now < start` (e.g. now=999 after win_start/sec_start=1000) must not wrap or double-log.
    let rmw_after_log1 = tracker.rmw_ops.load(R);
    assert!(!tracker.tick_elapsed(&tracker.win_start, 999, 10));
    assert!(!tracker.tick_elapsed(&tracker.sec_start, 999, 1000));
    assert_eq!(tracker.rmw_ops.load(R), rmw_after_log1, "stale now < start must perform zero CAS");
    tracker.note_dispatch(5, 999, &cores);
    assert_eq!(tracker.logs.load(R), 1, "stale now < start must never double-log");
    assert_eq!(tracker.win_start.load(R), 1000);
    assert_eq!(tracker.sec_start.load(R), 1000);

    // Second 1-second rollover exhausts budget (2 -> 1 -> 0).
    for _ in 0..25 {
        let n = cores[0].switch_at.load(R);
        cores[0].switch_at.store(n + 1, R);
        tracker.note_dispatch(1, 2000, &cores);
    }
    assert_eq!(tracker.logs.load(R), 2);
    assert_eq!(tracker.budget.load(R), 0);

    // After budget hits 0, 10,000 dispatches perform ZERO RMWs and ZERO logs.
    let rmw_before = tracker.rmw_ops.load(R);
    for i in 0..10_000u64 {
        tracker.note_dispatch(i, 3000 + i * 1000, &cores);
    }
    assert_eq!(tracker.rmw_ops.load(R), rmw_before, "zero RMWs once ACTIVE_LOG_BUDGET == 0");
    assert_eq!(tracker.logs.load(R), 2);
}

#[test]
fn branch_barrier_and_local_flags_skip_redundant_writes_and_preserve_ibpb() {
    let core = AlignedCore::new(0);
    let untrusted = |pd: u64| pd >= 100;
    let barrier = |next: u64| -> bool {
        let last = core.last_domain.load(R);
        if last != next {
            core.last_domain.store(next, R);
            last != 0 && untrusted(last)
        } else {
            false
        }
    };
    assert!(!barrier(1));   // 0 -> trusted: no IBPB
    assert!(!barrier(1));   // same domain: no store, no IBPB
    assert!(!barrier(100)); // trusted -> untrusted: no IBPB
    assert!(!barrier(100)); // same untrusted: no IBPB
    assert!(barrier(1));    // leaving untrusted -> trusted: IBPB!
    assert!(!barrier(101)); // trusted -> untrusted: no IBPB
    assert!(barrier(102));  // untrusted -> different untrusted: IBPB!

    // Core-private flag take matches swap(false) semantics.
    let flag = AtomicBool::new(false);
    let take_flag = |f: &AtomicBool| f.load(R).then(|| f.store(false, R)).is_some();
    assert!(!take_flag(&flag));
    flag.store(true, R);
    assert!(take_flag(&flag));
    assert!(!take_flag(&flag));
}

#[test]
fn kernel_scheduler_source_preserves_cacheline_diet_and_dekker_invariants() {
    let here = Path::new(file!());
    let path = here
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("kernel/src/scheduler.rs"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| Path::new("kernel/src/scheduler.rs").to_path_buf());
    let src = std::fs::read_to_string(&path).expect("read kernel/src/scheduler.rs");

    // 1. Aligned per-core struct, zero global false-sharing arrays.
    assert!(src.contains("#[repr(align(64))]\npub struct Scheduler"), "Scheduler must be 64B aligned");
    for old_global in [
        "static POLLING:",
        "static LAST_DOMAIN:",
        "static SWITCH_AT:",
        "static FPU_LOADED:",
    ] {
        assert!(!src.contains(old_global), "false-sharing global `{old_global}` must stay removed");
    }

    // 2. Dekker SeqCst preserved on polling and kick.
    assert!(src.contains("let polling = &sched.polling;"));
    assert!(src.contains("polling.store(true, Ordering::SeqCst);"));
    assert!(src.contains("polling.store(false, Ordering::SeqCst);"));
    assert!(src.contains("if !SCHEDULERS[core as usize].polling.load(Ordering::SeqCst)"));
    assert!(src.matches("core::sync::atomic::fence(Ordering::SeqCst);").count() >= 3);

    // 3. note_dispatch zero-budget early return, saturating tick_elapsed & dirty-check before fetch_or.
    assert!(src.contains("if ACTIVE_LOG_BUDGET.load(R) == 0 { return; }"));
    assert!(src.contains("if m.load(R) & bit == 0 { m.fetch_or(bit, R); }"));
    assert!(src.contains("now.saturating_sub(s) >= period"));

    // 4. Online-bounded purge_handoff & rearm.
    assert!(src.contains("fn online_schedulers() -> &'static [Scheduler]"));
    assert!(src.contains("for s in online_schedulers()"));
    assert!(!src.contains("for s in SCHEDULERS.iter()"), "unbounded 128-core scan must not return");

    // 5. Admission backlog gate & independent 64-bit round-robin cursor on retry_admission.
    assert!(src.contains("static ADMISSION_BACKLOG: AtomicU32 = AtomicU32::new(0);"));
    assert!(src.contains("static RETRY_CURSOR: AtomicU64 = AtomicU64::new(0);"));
    assert!(src.contains("if ADMISSION_BACKLOG.load(A) == 0 { return; }"));
    assert!(src.contains("ADMISSION_BACKLOG.fetch_max(total.saturating_add(RETRY_BATCH), AR);"));
    assert!(src.contains("let start = RETRY_CURSOR.fetch_add(RETRY_BATCH as u64, R);"));

    // 6. Verified-dead bring-up code stays deleted; required anchors stay intact.
    for dead in [
        "fn is_canonical(",
        "fn debug_dump_iret_frame(",
        "fn debug_dump_user_entry_bytes(",
        "fn yield_now(",
    ] {
        assert!(!src.contains(dead), "dead bring-up symbol `{dead}` must stay deleted");
    }
    assert!(src.contains("pub fn bootstrap_enqueue_all_domains()"));
}
