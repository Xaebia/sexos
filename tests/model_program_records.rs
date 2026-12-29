// SPDX-License-Identifier: GPL-3.0-only
use proptest::prelude::*;
use sexos_kernel_models::program_records_model::{Wheel, SLOTS};

#[test]
fn production_wheel_still_uses_deadline_check_after_bucket_swap() {
    let source = include_str!("../kernel/src/program_records.rs");
    let arm = source
        .split("pub fn armed(pd:u64,at:u64){")
        .nth(1)
        .expect("armed entry");
    assert!(arm.contains("WHEEL[at as usize%WHEEL_SLOTS][index/64].fetch_or"));
    let poll = source
        .split("pub fn poll(now:u64){")
        .nth(1)
        .expect("poll entry");
    for part in [
        "LAST_POLLED.swap(now",
        "word.swap(0",
        "bits.trailing_zeros()",
        "record(index).state==State::Live",
        "wake_record_if_due(record(index).task,now)",
    ] {
        assert!(poll.contains(part), "record wheel protocol changed: {part}");
    }
    let wait = include_str!("../crates/sex-kernel-rules/src/self_wait.rs");
    assert!(wait.contains("pub const MAX_TICKS:u64=64;"));
    assert_eq!(SLOTS, 65);
}

#[test]
fn a_stale_bucket_never_wakes_a_reused_record_early() {
    let mut w = Wheel::default();
    w.arm(0, 0, 10);
    w.end(0);
    w.arm(0, 1, 20);
    w.poll(10);
    assert_eq!(w.wakes[0], 0);
    w.poll(21);
    assert_eq!(w.wakes[0], 1);
}

#[test]
fn a_long_timer_gap_checks_the_actual_deadline() {
    let mut w = Wheel::default();
    w.arm(0, 0, 64);
    w.poll(100);
    assert_eq!(w.wakes[0], 1);
    assert_eq!(w.deadline[0], None);
}

proptest! {
    #[test]
    fn short_wheel_histories_never_wake_before_deadline(
        ops in prop::collection::vec((0u8..4, 0usize..4, 1u64..65, 0u64..8), 0..50)
    ) {
        let mut w = Wheel::default();
        let mut now = 0;
        for (op, index, ticks, delta) in ops {
            match op {
                0 => w.arm(index, now, ticks),
                1 => w.cancel(index),
                2 => w.end(index),
                _ => {
                    now += delta;
                    let old_wakes = w.wakes;
                    let deadlines = w.deadline;
                    w.poll(now);
                    for i in 0..4 {
                        if w.wakes[i] > old_wakes[i] {
                            prop_assert!(w.live[i]);
                            prop_assert!(deadlines[i].is_some_and(|at| at <= now));
                            prop_assert_eq!(w.wakes[i], old_wakes[i] + 1);
                        }
                    }
                }
            }
        }
    }
}

/// `start` holds the records lock while it copies the program file, and the copy asks
/// every core to drop translations and waits for them. The core that runs records waits
/// for the same lock with interrupts off, so it must answer while it waits (nightly soak,
/// 2 cores: `spawn hum 10` stopped both cores from 2026-11-22).
#[test]
fn a_core_waiting_for_the_records_lock_answers_shootdowns() {
    let source = include_str!("../kernel/src/program_records.rs");
    let lock = source.split("fn lock()->Held{").nth(1).expect("lock entry");
    let lock = &lock[..lock.find("}Held}").expect("lock end")];
    assert!(lock.contains("crate::smp::tlb::service();"), "a waiter must answer shootdowns: {lock}");
}

#[test]
fn boot_init_defers_page_tables_to_first_start() {
    let source = include_str!("../kernel/src/program_records.rs");
    let init = source.split("pub fn init(").nth(1).expect("init entry");
    let init = &init[..init.find("\npub fn pool_take(").expect("init end")];
    assert!(source.contains("pub struct UnzeroedFrame(u64);") && source.contains("pub fn pool_take()->Option<UnzeroedFrame>"), "pool_take must return linear UnzeroedFrame");
    assert!(!init.contains("reserve_table"), "init must not eagerly call reserve_table");
    assert!(init.contains("(index%512==0).then(||crate::boot_memory::arena_leaf(virtual_page(index,0),RECORD_KEY)"), "init makes only the tables above the leaves");
    assert!(init.contains("let tables=count as u64*PAGE;") && init.contains("crate::boot_memory::try_backing(tables)"), "init sets one leaf frame per record aside");
    let start_one = source.split("fn start_one(").nth(1).expect("start_one entry");
    let start_one = &start_one[..start_one.find("\nfn start(").expect("start_one end")];
    assert!(start_one.contains("crate::boot_memory::arena_leaf_from(base,RECORD_KEY,table_take)"), "start_one links a leaf from the frames set aside at boot");
    assert!(!start_one.contains("GLOBAL_ALLOCATOR") && !start_one.contains("arena_leaf(base"), "a first start must not take a free frame");
    let memory = include_str!("../kernel/src/boot_memory.rs");
    let from = memory.split("pub fn arena_leaf_from(").nth(1).expect("arena_leaf_from entry");
    let from = &from[..from.find("\npub(crate) fn write_frames(").expect("arena_leaf_from end")];
    assert!(from.contains("let frame = frame()?;") && !from.contains("GLOBAL_ALLOCATOR"), "tables come only from the caller's frames");
    let free_pages = source.split("fn free_pages(").nth(1).expect("free_pages entry");
    let free_pages = &free_pages[..free_pages.find("\nfn start_one(").expect("free_pages end")];
    assert!(free_pages.contains("if rec.leaves.is_null(){return}"), "free_pages must guard null leaves");
}

// Host fixture compiling production `free_pages` and `start_one` directly.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

const RECORD_KEY: u8 = 10;
const POOL_SLOTS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State { Free, Live }
struct Pd { id: u32 }
struct Task { armed: u32, entry: u64, sp: u64 }
impl Task {
    fn rearm(&mut self, id: u32, entry: u64, sp: u64, _pd: &Pd) {
        self.armed = id;
        self.entry = entry;
        self.sp = sp;
    }
}
struct Record {
    pd: *const Pd,
    task: *mut Task,
    leaves: *mut u64,
    image_pages: u32,
    state: State,
    killed: bool,
}

static mut RECORDS: *mut Record = std::ptr::null_mut();
static mut POOL: *mut u32 = std::ptr::null_mut();
static POOL_FREE: AtomicUsize = AtomicUsize::new(0);
static POOL_TOTAL: AtomicUsize = AtomicUsize::new(0);
static TABLE_NEXT: AtomicU64 = AtomicU64::new(0);
static TABLE_END: AtomicU64 = AtomicU64::new(0);
const TABLE_FIRST: u64 = 0x10_0000;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicU64 = AtomicU64::new(0);
static NEXT_TASK: AtomicU32 = AtomicU32::new(0x8000_0000);

fn record(index: usize) -> &'static mut Record { unsafe { &mut *RECORDS.add(index) } }

#[macro_export]
macro_rules! serial_println { ($($t:tt)*) => { let _ = format_args!($($t)*); }; }

struct HhdmResp { offset: u64 }
struct HhdmReq;
impl HhdmReq {
    fn response(&self) -> Option<HhdmResp> {
        Some(HhdmResp { offset: STATE.with(|s| s.borrow().pool_mem_base) })
    }
}
static HHDM_REQUEST: HhdmReq = HhdmReq;

struct Sched;
impl Sched {
    fn activate_task(&self, _task: *mut Task) -> bool {
        STATE.with(|s| s.borrow_mut().activated += 1);
        true
    }
}
mod scheduler {
    pub static SCHEDULERS: [super::Sched; 1] = [super::Sched];
}
mod world_snapshot {
    pub fn release(_pd: u32, leaves: *mut u64) { assert!(!leaves.is_null()); }
}
mod program_image {
    #[derive(Clone, Copy)]
    pub struct Seg { pub window: u64, pub memory: u64, pub writable: bool, pub executable: bool }
    pub struct Image { pub segments: [Seg; 1], pub count: usize, pub entry: u64 }
    impl Image { pub fn executable(&self, page: u64) -> bool { self.segments[..self.count].iter().any(|s| s.executable && page >= s.window / super::PAGE && page < (s.window + s.memory).div_ceil(super::PAGE)) } }
    pub fn fill(elf: &[u8], _image: &Image, _base: u64, mut write: impl FnMut(u64, usize, &[u8]) -> bool) -> Result<(), ()> {
        if state_fail_fill() { return Err(()); }
        assert!(write(0, 0, elf));
        Ok(())
    }
    fn state_fail_fill() -> bool { super::STATE.with(|s| s.borrow().fail_fill) }
}
mod sex_pdx {
    pub mod program_code {
        pub fn scan_pages(_pages: u64, _code: impl FnMut(u64) -> Option<&'static [u8]>) -> Option<(u64, usize)> {
            super::super::STATE.with(|s| s.borrow().fail_scan.then_some((0, 0)))
        }
    }
}
mod boot_memory {
    pub fn arena_leaf_from(va: u64, pkey: u8, mut frame: impl FnMut() -> Option<u64>) -> Option<u64> {
        assert_eq!(va % super::SLICE, 0, "table base must be 2 MiB-aligned: {va:#x}");
        assert_eq!(pkey, super::RECORD_KEY);
        super::STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.arena_calls += 1;
            if let Some(&ptr) = st.tables.get(&va) {
                return Some(ptr);
            }
            if st.table_budget == 0 {
                return None;
            }
            st.table_budget -= 1;
            st.table_frames.push(frame()?);
            let raw = Box::into_raw(Box::new([0u64; 512]));
            let ptr = raw as *mut u64 as u64;
            st.backing_pts.push(raw);
            st.tables.insert(va, ptr);
            Some(ptr)
        })
    }
    pub fn zero_frame(frame: u64) {
        let base = super::STATE.with(|s| s.borrow().pool_mem_base);
        unsafe { std::ptr::write_bytes((frame + base) as *mut u8, 0, 4096); }
    }
    pub fn write_frames(phys: u64, bytes: &[u8]) {
        let base = super::STATE.with(|s| s.borrow().pool_mem_base);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (phys + base) as *mut u8, bytes.len()); }
    }
}

impl Drop for FixtureState {
    fn drop(&mut self) {
        for raw in self.backing_pts.drain(..) {
            unsafe { drop(Box::from_raw(raw)); }
        }
    }
}
struct FixtureState {
    pool_mem_base: u64,
    tables: BTreeMap<u64, u64>,
    backing_pts: Vec<*mut [u64; 512]>,
    arena_calls: usize,
    table_frames: Vec<u64>,
    table_budget: usize,
    fail_fill: bool,
    fail_scan: bool,
    activated: usize,
}
thread_local! {
    static STATE: RefCell<FixtureState> = RefCell::new(FixtureState {
        pool_mem_base: 0,
        tables: BTreeMap::new(),
        backing_pts: Vec::new(),
        arena_calls: 0,
        table_frames: Vec::new(),
        table_budget: 0,
        fail_fill: false,
        fail_scan: false,
        activated: 0,
    });
}

include!(concat!(env!("OUT_DIR"), "/program_records_lazy.rs"));

fn with_fixture(table_budget: usize, pool_pages: usize, f: impl FnOnce()) {
    let _guard = TEST_LOCK.lock().unwrap();
    let mut mem = vec![0u8; (POOL_SLOTS + 1) * PAGE as usize];
    let mut pds: Vec<Pd> = (0..CAPACITY).map(|i| Pd { id: BASE + i as u32 }).collect();
    let mut tasks: Vec<Task> = (0..CAPACITY).map(|_| Task { armed: 0, entry: 0, sp: 0 }).collect();
    let mut records: Vec<Record> = (0..CAPACITY).map(|i| Record {
        pd: &pds[i],
        task: &mut tasks[i],
        leaves: std::ptr::null_mut(),
        image_pages: 0,
        state: State::Free,
        killed: false,
    }).collect();
    let mut pool: Vec<u32> = (1..=pool_pages as u32).collect();
    unsafe {
        RECORDS = records.as_mut_ptr();
        POOL = pool.as_mut_ptr();
    }
    POOL_FREE.store(pool_pages, Ordering::Relaxed);
    POOL_TOTAL.store(pool_pages, Ordering::Relaxed);
    TABLE_NEXT.store(TABLE_FIRST, Ordering::Relaxed);
    TABLE_END.store(TABLE_FIRST + CAPACITY as u64 * PAGE, Ordering::Relaxed);
    LIVE.store(0, Ordering::Relaxed);
    STARTED.store(0, Ordering::Relaxed);
    STATE.with(|s| {
        *s.borrow_mut() = FixtureState {
            pool_mem_base: mem.as_mut_ptr() as u64,
            tables: BTreeMap::new(),
            backing_pts: Vec::new(),
            arena_calls: 0,
            table_frames: Vec::new(),
            table_budget,
            fail_fill: false,
            fail_scan: false,
            activated: 0,
        };
    });
    f();
    unsafe { RECORDS = std::ptr::null_mut(); POOL = std::ptr::null_mut(); }
    let _ = (&mut records, &mut pds, &mut tasks, &mut pool, &mut mem);
}
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn valid_image(pages: u64) -> program_image::Image {
    program_image::Image {
        segments: [program_image::Seg { window: 0, memory: pages * PAGE, writable: false, executable: true }],
        count: 1,
        entry: 0,
    }
}

#[test]
fn lazy_tables_handle_bounds_oom_rollback_and_reuse() {
    with_fixture(3, 16, || {
        // 0 tables at init; free_pages on null leaves is a safe no-op.
        assert_eq!(STATE.with(|s| s.borrow().tables.len()), 0);
        free_pages(record(0));
        assert!(record(0).leaves.is_null());

        // Bounds failure (too big) and pool shortage never allocate a table or take frames.
        assert_eq!(start_one(0, b"hi", &valid_image(WINDOW_PAGES as u64 + 1)), Err(1));
        assert_eq!(start_one(0, b"hi", &valid_image(13)), Err(2)); // 13 + 4 stack > 16
        assert_eq!(STATE.with(|s| (s.borrow().tables.len(), s.borrow().arena_calls)), (0, 0));
        assert_eq!(POOL_FREE.load(Ordering::Relaxed), 16);

        // Start slot 0 and highest slot CAPACITY - 1: exact count == 2, non-present with RECORD_KEY.
        assert_eq!(start_one(0, b"ok", &valid_image(1)), Ok(()));
        assert_eq!(start_one(CAPACITY - 1, b"ok", &valid_image(1)), Ok(()));
        assert_eq!(STATE.with(|s| (s.borrow().tables.len(), s.borrow().arena_calls)), (2, 2));
        assert_eq!(POOL_FREE.load(Ordering::Relaxed), 6); // 16 - 2 * (1 + 4)
        // Each new table took one frame set aside for tables, in order, and none of the pool's.
        assert_eq!(STATE.with(|s| s.borrow().table_frames.clone()), [TABLE_FIRST, TABLE_FIRST + PAGE]);
        for &idx in &[0, CAPACITY - 1] {
            let pte = unsafe { std::ptr::read_volatile(record(idx).leaves) };
            assert_eq!(pte & 1, 0, "new record page must stay non-present until dispatch");
            assert_eq!(pte >> 59, RECORD_KEY as u64);
        }

        // Reap both and restart slot 0: reuses existing table (no new arena_leaf call).
        free_pages(record(0));
        record(0).state = State::Free;
        free_pages(record(CAPACITY - 1));
        record(CAPACITY - 1).state = State::Free;
        assert_eq!(POOL_FREE.load(Ordering::Relaxed), 16);
        assert_eq!(start_one(0, b"ok", &valid_image(1)), Ok(()));
        assert_eq!(STATE.with(|s| (s.borrow().tables.len(), s.borrow().arena_calls)), (2, 2));
        free_pages(record(0));
        record(0).state = State::Free;

        // Post-table fill/scan failures roll back all pool frames and retain the table.
        STATE.with(|s| s.borrow_mut().fail_fill = true);
        assert_eq!(start_one(1, b"bad", &valid_image(1)), Err(3));
        free_pages(record(1));
        STATE.with(|s| { let mut st = s.borrow_mut(); st.fail_fill = false; st.fail_scan = true; });
        assert_eq!(start_one(1, b"key", &valid_image(1)), Err(3));
        free_pages(record(1));
        STATE.with(|s| s.borrow_mut().fail_scan = false);
        assert_eq!(POOL_FREE.load(Ordering::Relaxed), 16);
        assert_eq!(record(1).image_pages, 0);
        assert!(!record(1).leaves.is_null());
        assert_eq!(STATE.with(|s| s.borrow().tables.len()), 3);

        // Table-allocator OOM on a fresh slot returns Err(2), keeps leaves null, loses 0 frames.
        assert_eq!(start_one(2, b"oom", &valid_image(1)), Err(2));
        free_pages(record(2));
        assert!(record(2).leaves.is_null());
        assert_eq!(record(2).image_pages, 0);
        assert_eq!(POOL_FREE.load(Ordering::Relaxed), 16);
        assert_eq!(STATE.with(|s| s.borrow().tables.len()), 3);
        assert_eq!(unsafe { std::slice::from_raw_parts(record(1).leaves, 512) }.iter().all(|&e| e == 0), true);
    });
}
