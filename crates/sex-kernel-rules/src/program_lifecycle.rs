// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free program lifecycle state machines and tables shared by the kernel's
//! Ring-0 wiring (`program_records`, `program_workers`, `program_tenancy`) and host unit tests:
//!
//! - `records`: record sizing, frame-pool stack, page/PTE layout planning, single-tenant
//!   dispatch switching, batch start/stop/reap cursors, and kernel-stack depth accounting.
//! - `workers`: worker slot table, dead-task reuse cooldown, per-row S9 task cap, and
//!   core-placement selection.
//! - `tenancy`: per-row 2 MiB span ownership, BOOT-span isolation checks, region claiming,
//!   and view adoption.

use alloc::vec::Vec;

pub mod records {
    use super::Vec;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    /// Spinlock guard that services TLB shootdowns while contending.
    pub struct LockGuard<'a>(&'a AtomicBool);
    impl Drop for LockGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    /// Spinlock used by `program_records` where waiters must answer TLB shootdowns.
    pub struct RecordLock(AtomicBool);
    impl RecordLock {
        pub const fn new() -> Self {
            Self(AtomicBool::new(false))
        }

        pub fn lock(&self, mut service: impl FnMut()) -> LockGuard<'_> {
            while self.0.swap(true, Ordering::Acquire) {
                service();
                core::hint::spin_loop();
            }
            LockGuard(&self.0)
        }

        pub fn try_lock(&self) -> Option<LockGuard<'_>> {
            if self.0.swap(true, Ordering::Acquire) { None } else { Some(LockGuard(&self.0)) }
        }
    }

    pub const BASE: u32 = 1024;
    pub const CAPACITY: usize = 4096;
    pub const ARENA: u64 = 0x6000_0000_0000;
    pub const SLICE: u64 = 2 * 1024 * 1024;
    pub const PAGE: u64 = 4096;
    pub const WINDOW_PAGES: usize = 256;
    /// A guard page, then the stack, then nothing up to the next record's window.
    pub const STACK_FIRST: usize = WINDOW_PAGES + 1;
    pub const STACK_PAGES: usize = 4;
    pub const KSTACK_BYTES: usize = 16 * 1024;
    pub const PRESENT: u64 = 1;
    pub const PTE_FRAME: u64 = 0x000f_ffff_ffff_f000;
    /// Most records one start call makes: this runs with interrupts off.
    pub const START_BATCH: u64 = 16;
    pub const REAP_PER_TICK: usize = 4;
    pub const REAP_SCAN_PER_TICK: usize = 64;
    pub const WHEEL_SLOTS: usize = crate::self_wait::MAX_TICKS as usize + 1;
    pub const WHEEL_WORDS: usize = CAPACITY / 64;
    pub const NEXT_TASK_START: u32 = 0x8000_0000;

    /// How many records and how much memory this machine can spare. Small machines keep
    /// a token pool, so the same code runs everywhere.
    pub const fn sizing(free_bytes: u64) -> (usize, u64) {
        let mib = 1024 * 1024;
        if free_bytes < 768 * mib {
            return (16, 4 * mib);
        }
        let spare = free_bytes - 512 * mib;
        let pool = if spare >= 1024 * mib {
            1024 * mib
        } else if spare >= 512 * mib {
            512 * mib
        } else {
            256 * mib
        };
        let records = pool / (128 * 1024);
        (if records > CAPACITY as u64 { CAPACITY } else { records as usize }, pool)
    }

    pub const fn is_record(pd: u64, count: usize) -> bool {
        pd >= BASE as u64 && pd < BASE as u64 + count as u64
    }

    pub const fn record_index(pd: u64) -> usize {
        (pd - BASE as u64) as usize
    }

    pub const fn virtual_page(index: usize, page: usize) -> u64 {
        ARENA + index as u64 * SLICE + page as u64 * PAGE
    }

    pub const fn stack_top(index: usize) -> u64 {
        virtual_page(index, STACK_FIRST + STACK_PAGES) - 16
    }

    /// Every present-able page of a record, in the page table that already records them.
    pub fn for_each_page(image_pages: u32, mut f: impl FnMut(usize)) {
        for page in (0..image_pages as usize).chain(STACK_FIRST..STACK_FIRST + STACK_PAGES) {
            f(page);
        }
    }

    pub const fn toggle_present_pte(value: u64, present: bool) -> Option<u64> {
        if value == 0 {
            None
        } else if present {
            Some(value | PRESENT)
        } else {
            Some(value & !PRESENT)
        }
    }

    pub const fn segment_pte(frame: u64, key: u8, writable: bool, executable: bool) -> u64 {
        let mut value = frame | 4 | ((key as u64) << 59);
        if writable {
            value |= 2;
        }
        if !executable {
            value |= 1 << 63;
        }
        value
    }

    pub const fn stack_pte(frame: u64, key: u8) -> u64 {
        frame | 4 | 2 | ((key as u64) << 59) | (1 << 63)
    }

    /// How deep a record's kernel stack has ever gone: bytes past the low end stay zero.
    pub fn kstack_depth(bytes: &[u8]) -> usize {
        let untouched = bytes.iter().take_while(|b| **b == 0).count();
        bytes.len() - untouched
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SegmentSpan {
        pub window: u64,
        pub memory: u64,
        pub writable: bool,
        pub executable: bool,
    }

    /// Validates a parsed program image's segments against the record window and free pool.
    /// Returns `(last_page, needed_frames)` or `Err(1)` (window overflow / empty) / `Err(2)` (OOM).
    pub fn plan_image_pages_iter(
        segments: impl Iterator<Item = SegmentSpan> + Clone,
        free_frames: usize,
    ) -> Result<(usize, usize), u64> {
        let last = segments
            .clone()
            .map(|s| (s.window + s.memory).div_ceil(PAGE))
            .max()
            .ok_or(1u64)? as usize;
        if last > WINDOW_PAGES {
            return Err(1);
        }
        let needed = segments
            .map(|s| (s.window + s.memory).div_ceil(PAGE) - s.window / PAGE)
            .sum::<u64>() as usize
            + STACK_PAGES;
        if free_frames < needed {
            return Err(2);
        }
        Ok((last, needed))
    }

    pub fn plan_image_pages(segments: &[SegmentSpan], free_frames: usize) -> Result<(usize, usize), u64> {
        plan_image_pages_iter(segments.iter().copied(), free_frames)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RecordState {
        Free,
        Live,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RecordSlot {
        pub image_pages: u32,
        pub state: RecordState,
        pub killed: bool,
    }

    impl RecordSlot {
        pub const fn empty() -> Self {
            Self { image_pages: 0, state: RecordState::Free, killed: false }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DispatchAction {
        Evict(Option<usize>),
        Keep,
        Switch { evict: Option<usize>, enter: usize },
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RecordCensus {
        pub live: usize,
        pub started: u64,
        pub ended: u64,
        pub capacity: usize,
        pub pool_free: usize,
        pub pool_total: usize,
        pub switches: u64,
        pub switch_cycles: u64,
        pub kstack_peak: usize,
    }

    pub struct FramePool {
        frames: Vec<u32>,
        total: usize,
    }

    impl FramePool {
        pub const fn new() -> Self {
            Self { frames: Vec::new(), total: 0 }
        }

        /// The pool is a stack of frames, so it need not be one block: a 2 GiB machine may
        /// have no 512 MiB block left whole. Take the largest blocks there are, each a BOOT region.
        pub fn init_from_chunks(
            &mut self,
            pool_bytes: u64,
            mut try_backing: impl FnMut(u64) -> Option<u64>,
        ) -> (u64, usize) {
            let frames = (pool_bytes / PAGE) as usize;
            let mut pool = Vec::<u32>::with_capacity(frames);
            let (mut chunk, mut physical, mut blocks) = (pool_bytes, 0u64, 0usize);
            while pool.len() < frames {
                let want = chunk.min((frames - pool.len()) as u64 * PAGE);
                let Some(p) = try_backing(want) else {
                    assert!(chunk > 2 * 1024 * 1024, "RECORDS_POOL_NO_FRAMES");
                    chunk /= 2;
                    continue;
                };
                if physical == 0 {
                    physical = p;
                }
                blocks += 1;
                for i in 0..want / PAGE {
                    pool.push(((p + i * PAGE) / PAGE) as u32);
                }
            }
            self.frames = pool;
            self.total = frames;
            (physical, blocks)
        }

        pub fn take(&mut self) -> Option<u64> {
            self.frames.pop().map(|f| f as u64 * PAGE)
        }

        pub fn give(&mut self, frame: u64) {
            assert!(self.frames.len() < self.total, "RECORD_POOL_DOUBLE_FREE");
            self.frames.push((frame / PAGE) as u32);
        }

        pub fn free(&self) -> usize {
            self.frames.len()
        }

        pub fn total(&self) -> usize {
            self.total
        }
    }

    pub struct RecordTable {
        pub slots: Vec<RecordSlot>,
        pub pool: FramePool,
        pub wheel: RecordWheel,
        count: AtomicUsize,
        /// Index + 1 of the record whose pages are present.
        tenant: usize,
        live: AtomicUsize,
        started: u64,
        ended: u64,
        stop: AtomicBool,
        switches: u64,
        switch_cycles: u64,
        kstack_peak: usize,
        reap_cursor: usize,
        start_cursor: usize,
        next_task: u32,
    }

    impl RecordTable {
        pub const fn new() -> Self {
            Self {
                slots: Vec::new(),
                pool: FramePool::new(),
                wheel: RecordWheel::new(),
                count: AtomicUsize::new(0),
                tenant: 0,
                live: AtomicUsize::new(0),
                started: 0,
                ended: 0,
                stop: AtomicBool::new(false),
                switches: 0,
                switch_cycles: 0,
                kstack_peak: 0,
                reap_cursor: 0,
                start_cursor: 0,
                next_task: NEXT_TASK_START,
            }
        }

        pub fn init(
            &mut self,
            free_bytes: u64,
            try_backing: impl FnMut(u64) -> Option<u64>,
        ) -> (usize, u64, u64, usize) {
            let (count, pool_bytes) = sizing(free_bytes);
            let (physical, blocks) = self.pool.init_from_chunks(pool_bytes, try_backing);
            self.slots.clear();
            self.slots.resize(count, RecordSlot::empty());
            self.count.store(count, Ordering::Release);
            (count, pool_bytes, physical, blocks)
        }

        pub fn count(&self) -> u32 {
            self.count.load(Ordering::Relaxed) as u32
        }

        pub fn is_record_id(&self, pd: u64) -> bool {
            is_record(pd, self.count.load(Ordering::Relaxed))
        }

        pub fn capacity(&self) -> usize {
            self.slots.len()
        }

        pub fn tenant(&self) -> usize {
            self.tenant
        }

        pub fn live(&self) -> usize {
            self.live.load(Ordering::Relaxed)
        }

        pub fn stop_requested(&self) -> bool {
            self.stop.load(Ordering::Relaxed)
        }

        pub fn is_stop_requested_for(&self, pd: u64) -> bool {
            self.is_record_id(pd) && self.stop_requested()
        }

        pub fn arm_sleep(&self, pd: u64, at: u64) {
            self.wheel.arm(pd, at);
        }

        pub fn is_live(&self, index: usize) -> bool {
            self.slots[index].state == RecordState::Live
        }

        pub fn is_killed(&self, index: usize) -> bool {
            self.slots[index].killed
        }

        pub fn evict_tenant(&mut self) -> Option<usize> {
            let t = self.tenant;
            self.tenant = 0;
            if t != 0 { Some(t - 1) } else { None }
        }

        pub fn before_dispatch(&mut self, index: usize) -> DispatchAction {
            if self.slots[index].killed {
                return DispatchAction::Evict(self.evict_tenant());
            }
            if self.tenant == index + 1 {
                return DispatchAction::Keep;
            }
            let evict = if self.tenant != 0 { Some(self.tenant - 1) } else { None };
            self.tenant = index + 1;
            DispatchAction::Switch { evict, enter: index }
        }

        pub fn record_switch(&mut self, cycles: u64) {
            self.switches += 1;
            self.switch_cycles += cycles;
        }

        pub fn evict(&mut self, mut set_present: impl FnMut(usize, u32, bool)) {
            if let Some(old) = self.evict_tenant() {
                set_present(old, self.slots[old].image_pages, false);
            }
        }

        pub fn evict_if_killed(&mut self, set_present: impl FnMut(usize, u32, bool)) {
            if self.tenant != 0 && self.slots[self.tenant - 1].killed {
                self.evict(set_present);
            }
        }

        pub fn dispatch(
            &mut self,
            index: usize,
            rdtsc: impl Fn() -> u64,
            mut set_present: impl FnMut(usize, u32, bool),
        ) {
            match self.before_dispatch(index) {
                DispatchAction::Keep | DispatchAction::Evict(None) => {}
                DispatchAction::Evict(Some(old)) => {
                    set_present(old, self.slots[old].image_pages, false);
                }
                DispatchAction::Switch { evict, enter } => {
                    let began = rdtsc();
                    if let Some(old) = evict {
                        set_present(old, self.slots[old].image_pages, false);
                    }
                    set_present(enter, self.slots[enter].image_pages, true);
                    self.record_switch(rdtsc().wrapping_sub(began));
                }
            }
        }

        /// Allocates segment and stack frames for record `index` and emits `(page, frame, pte)`
        /// for each leaf to zero and map.
        pub fn allocate_pages(
            &mut self,
            index: usize,
            segments: impl Iterator<Item = SegmentSpan> + Clone,
            key: u8,
            mut on_page: impl FnMut(usize, u64, u64),
        ) -> Result<usize, u64> {
            let (last, _needed) = plan_image_pages_iter(segments.clone(), self.pool.free())?;
            self.slots[index].image_pages = last as u32;
            for segment in segments {
                for page in (segment.window / PAGE)..(segment.window + segment.memory).div_ceil(PAGE)
                {
                    let frame = self.pool.take().expect("RECORD_POOL_COUNTED");
                    let pte = segment_pte(frame, key, segment.writable, segment.executable);
                    on_page(page as usize, frame, pte);
                }
            }
            for page in STACK_FIRST..STACK_FIRST + STACK_PAGES {
                let frame = self.pool.take().expect("RECORD_POOL_COUNTED");
                let pte = stack_pte(frame, key);
                on_page(page, frame, pte);
            }
            Ok(last)
        }

        pub fn mark_started(&mut self, index: usize) -> u32 {
            let id = self.next_task;
            self.next_task = self.next_task.wrapping_add(1);
            self.slots[index].state = RecordState::Live;
            self.slots[index].killed = false;
            self.live.fetch_add(1, Ordering::Relaxed);
            self.started += 1;
            id
        }

        pub fn free_pages(&mut self, index: usize, mut take_leaf: impl FnMut(usize) -> u64) {
            let image_pages = self.slots[index].image_pages;
            for_each_page(image_pages, |page| {
                let value = take_leaf(page);
                if value != 0 {
                    self.pool.give(value & PTE_FRAME);
                }
            });
            self.slots[index].image_pages = 0;
        }

        pub fn start_batch(
            &mut self,
            count: u64,
            mut start_one: impl FnMut(&mut Self, usize) -> Result<(), u64>,
            mut on_fail: impl FnMut(&mut Self, usize),
        ) -> [u64; 3] {
            let total = self.slots.len();
            let mut made = 0u64;
            let mut cursor = self.start_cursor;
            for _ in 0..total {
                if made == count.min(START_BATCH) {
                    break;
                }
                cursor = (cursor + 1) % total;
                if self.slots[cursor].state != RecordState::Free {
                    continue;
                }
                match start_one(self, cursor) {
                    Ok(()) => made += 1,
                    Err(_) => {
                        on_fail(self, cursor);
                        break;
                    }
                }
            }
            self.start_cursor = cursor;
            self.stop.store(false, Ordering::Relaxed);
            [0, made, self.live() as u64]
        }

        pub fn stop_all(&mut self, force: bool, mut on_live: impl FnMut(usize)) -> [u64; 3] {
            self.stop.store(true, Ordering::Relaxed);
            let mut marked = 0u64;
            for index in 0..self.slots.len() {
                if self.slots[index].state == RecordState::Live {
                    self.slots[index].killed = force;
                    marked += 1;
                    on_live(index);
                }
            }
            [0, marked, self.live() as u64]
        }

        pub fn reap_tick(
            &mut self,
            mut is_dead: impl FnMut(usize) -> bool,
            mut on_reap: impl FnMut(&mut Self, usize, bool),
        ) -> usize {
            let total = self.slots.len();
            let mut cursor = self.reap_cursor;
            let mut freed = 0usize;
            for _ in 0..REAP_SCAN_PER_TICK.min(total) {
                cursor = (cursor + 1) % total;
                if self.slots[cursor].state != RecordState::Live || !is_dead(cursor) {
                    continue;
                }
                let was_tenant = self.tenant == cursor + 1;
                if was_tenant {
                    self.tenant = 0;
                }
                on_reap(self, cursor, was_tenant);
                self.slots[cursor].state = RecordState::Free;
                self.slots[cursor].killed = false;
                self.live.fetch_sub(1, Ordering::Relaxed);
                self.ended += 1;
                freed += 1;
                if freed == REAP_PER_TICK {
                    break;
                }
            }
            self.reap_cursor = cursor;
            freed
        }

        pub fn note_kstack(&mut self, bytes: &[u8]) {
            let depth = kstack_depth(bytes);
            if depth > self.kstack_peak {
                self.kstack_peak = depth;
            }
        }

        pub fn census(&self) -> RecordCensus {
            RecordCensus {
                live: self.live(),
                started: self.started,
                ended: self.ended,
                capacity: self.slots.len(),
                pool_free: self.pool.free(),
                pool_total: self.pool.total(),
                switches: self.switches,
                switch_cycles: self.switch_cycles,
                kstack_peak: self.kstack_peak,
            }
        }

        /// Runs one timer tick over the record wheel and reap cursor.
        pub fn poll_tick(
            &mut self,
            now: u64,
            set_present: impl FnMut(usize, u32, bool),
            mut wake_if_due: impl FnMut(usize, u64),
            is_dead: impl FnMut(usize) -> bool,
            on_reap: impl FnMut(&mut Self, usize, bool),
        ) {
            self.evict_if_killed(set_present);
            let slots = &self.slots;
            self.wheel.drain_due(now, |index| {
                if slots[index].state == RecordState::Live {
                    wake_if_due(index, now);
                }
            });
            self.reap_tick(is_dead, on_reap);
        }
    }

    /// Per-tick atomic bitmap wheel for record sleep deadlines: wake by bucket, never by
    /// scanning every record.
    pub struct RecordWheel {
        slots: [[AtomicU64; WHEEL_WORDS]; WHEEL_SLOTS],
        last_polled: AtomicU64,
    }

    impl RecordWheel {
        pub const fn new() -> Self {
            Self {
                slots: [const { [const { AtomicU64::new(0) }; WHEEL_WORDS] }; WHEEL_SLOTS],
                last_polled: AtomicU64::new(0),
            }
        }

        pub fn arm(&self, pd: u64, at: u64) {
            let index = record_index(pd);
            self.slots[at as usize % WHEEL_SLOTS][index / 64]
                .fetch_or(1 << (index % 64), Ordering::Relaxed);
        }

        pub fn sync_idle(&self, now: u64) {
            self.last_polled.store(now, Ordering::Relaxed);
        }

        pub fn drain_due(&self, now: u64, mut on_index: impl FnMut(usize)) {
            let last = self.last_polled.swap(now, Ordering::Relaxed);
            let from = if now.wrapping_sub(last) > WHEEL_SLOTS as u64 {
                now - WHEEL_SLOTS as u64 + 1
            } else {
                last + 1
            };
            for tick in from..=now {
                for (word_index, word) in self.slots[tick as usize % WHEEL_SLOTS].iter().enumerate()
                {
                    let mut bits = word.swap(0, Ordering::Relaxed);
                    while bits != 0 {
                        let index = word_index * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        on_index(index);
                    }
                }
            }
        }
    }
}

pub mod workers {
    use super::Vec;
    use core::sync::atomic::{AtomicU32, Ordering};

    pub const REUSE_TICKS: u64 = 4;
    /// A driver service's workers belong to this run: the service's whole life.
    pub const SERVICE_RUN: u32 = u32::MAX;
    pub const SERVICE_TASK_BASE: u32 = 0x3F00_0000;
    pub const SERVICE_TASK_LIMIT: u32 = 0x4000_0000;
    pub const USER_CANONICAL_LIMIT: u64 = 0x0000_8000_0000_0000;
    pub const WORKER_KSTACK_BYTES: usize = 65536;

    pub const fn service_core(core: u64, online: u64) -> u32 {
        let denom = if online == 0 { 1 } else { online };
        (core % denom) as u32
    }

    pub const fn is_valid_service_task_id(id: u32) -> bool {
        id < SERVICE_TASK_LIMIT
    }

    pub const fn is_valid_exit_notify(addr: u64) -> bool {
        addr != 0 && addr % 4 == 0
    }

    pub const fn is_valid_tls_base(addr: u64) -> bool {
        addr < USER_CANONICAL_LIMIT
    }

    pub const fn is_valid_wait_addr(addr: u64) -> bool {
        addr % 4 == 0
    }

    pub const fn wait_value_matches(actual: u32, expected: u64) -> bool {
        actual as u64 == expected & 0xFFFF_FFFF
    }

    pub fn clamp_wait_ticks(ticks: u64) -> u64 {
        ticks.min(crate::self_wait::MAX_TICKS)
    }

    /// Prefer a free core, then the least occupied one. Break ties in ranked order
    /// starting after the main task.
    pub fn choose_core(home: u32, spare: u32, loads: &[u8], physical: impl Fn(u32) -> u32) -> u32 {
        if spare <= 1 || home < 2 {
            return physical(home);
        }
        let mut best = physical(home);
        for offset in 1..=spare {
            let candidate = physical(2 + (home - 2 + offset) % spare);
            let load = loads[candidate as usize];
            if load == 0 {
                return candidate;
            }
            if offset == 1 || load < loads[best as usize] {
                best = candidate;
            }
        }
        best
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SpawnError {
        Invalid,
        Full,
        Retry,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SpawnPlan<T> {
        Reuse { task: T, home: u32 },
        Create { home: u32 },
    }

    /// `dead_since`: the tick a spawn first saw the task Dead, 0 if not seen. A task is
    /// reused only a few ticks after that, past the moment the core that released it
    /// last touches it.
    pub struct WorkerEntry<T> {
        pub target: u32,
        pub run: u32,
        pub task: T,
        pub dead_since: u64,
    }

    pub struct WorkerPool<T> {
        entries: Vec<WorkerEntry<T>>,
    }

    impl<T: Copy + PartialEq> WorkerPool<T> {
        pub const fn new() -> Self {
            Self { entries: Vec::new() }
        }

        pub fn prepare_spawn<const CORES: usize>(
            &mut self,
            target: u32,
            run: u32,
            entry: u64,
            stack: u64,
            now: u64,
            max_workers: usize,
            core: Option<u32>,
            is_dead: impl Fn(T) -> bool,
            home_of: impl Fn(T) -> u32,
            choose_core: impl FnOnce(&[u8]) -> u32,
        ) -> Result<SpawnPlan<T>, SpawnError> {
            if entry == 0 || stack < 16 {
                return Err(SpawnError::Invalid);
            }
            // Count only live workers. Short-lived threads leave reusable task records behind.
            let mut loads = [0u8; CORES];
            let mut live = 0usize;
            let now = now.max(1);
            for w in self.entries.iter_mut().filter(|w| w.target == target) {
                if is_dead(w.task) {
                    if w.dead_since == 0 {
                        w.dead_since = now;
                    }
                } else {
                    w.dead_since = 0;
                    if w.run == run {
                        live += 1;
                        loads[home_of(w.task) as usize] += 1;
                    }
                }
            }
            if live >= max_workers {
                return Err(SpawnError::Full);
            }
            let home = core.unwrap_or_else(|| choose_core(&loads));
            // Reuse a task of this row that has been Dead for a while, or make one.
            if let Some(w) = self
                .entries
                .iter_mut()
                .find(|w| w.target == target && w.dead_since != 0 && now - w.dead_since >= REUSE_TICKS)
            {
                w.run = run;
                w.dead_since = 0;
                return Ok(SpawnPlan::Reuse { task: w.task, home });
            }
            // A row keeps at most twice MAX_WORKERS tasks, live and dead. Starting workers
            // that exit at once would otherwise leak a 64 KiB kernel stack per start
            // (audit S9). Past the cap some task is Dead and soon reusable: try again.
            if self.entries.iter().filter(|w| w.target == target).count() >= 2 * max_workers {
                return Err(SpawnError::Retry);
            }
            Ok(SpawnPlan::Create { home })
        }

        pub fn spawn_slot<const CORES: usize>(
            &mut self,
            target: u32,
            run: u32,
            entry: u64,
            stack: u64,
            now: u64,
            max_workers: usize,
            core: Option<u32>,
            codes: (u64, u64, u64),
            is_dead: impl Fn(T) -> bool,
            home_of: impl Fn(T) -> u32,
            choose_core: impl FnOnce(&[u8]) -> u32,
            create_task: impl FnOnce() -> T,
        ) -> Result<(T, u32), u64> {
            let plan = self
                .prepare_spawn::<CORES>(
                    target, run, entry, stack, now, max_workers, core, is_dead, home_of, choose_core,
                )
                .map_err(|e| match e {
                    SpawnError::Invalid => codes.0,
                    SpawnError::Full => codes.1,
                    SpawnError::Retry => codes.2,
                })?;
            Ok(match plan {
                SpawnPlan::Reuse { task, home } => (task, home),
                SpawnPlan::Create { home } => {
                    let task = create_task();
                    self.push(target, run, task);
                    (task, home)
                }
            })
        }

        pub fn push(&mut self, target: u32, run: u32, task: T) {
            self.entries.push(WorkerEntry { target, run, task, dead_since: 0 });
        }

        pub fn worker_row(&self, task: T) -> Option<u32> {
            self.entries.iter().find(|w| w.task == task).map(|w| w.target)
        }

        pub fn find_live(
            &self,
            target: u32,
            is_dead: impl Fn(T) -> bool,
            pick: impl Fn(T) -> bool,
        ) -> Option<T> {
            self.entries
                .iter()
                .find(|w| w.target == target && !is_dead(w.task) && pick(w.task))
                .map(|w| w.task)
        }

        pub fn all_dead(&self, target: u32, is_dead: impl Fn(T) -> bool) -> bool {
            self.entries.iter().filter(|w| w.target == target).all(|w| is_dead(w.task))
        }

        pub fn for_each_target(&self, target: u32, mut f: impl FnMut(u32, T)) {
            for w in self.entries.iter().filter(|w| w.target == target) {
                f(w.run, w.task);
            }
        }
    }

    pub struct Waiter<T> {
        pub target: u32,
        pub task: T,
        pub at: u64,
    }

    /// Combined worker-slot pool, service task-id counter, and futex waiter queue.
    pub struct WorkerState<T> {
        pub workers: WorkerPool<T>,
        waiters: Vec<Waiter<T>>,
        next_service_task: AtomicU32,
    }

    impl<T: Copy + PartialEq> WorkerState<T> {
        pub const fn new() -> Self {
            Self {
                workers: WorkerPool::new(),
                waiters: Vec::new(),
                next_service_task: AtomicU32::new(SERVICE_TASK_BASE),
            }
        }

        /// Allocates the next driver-service worker task ID and wraps `core` onto `online` cores.
        pub fn alloc_service_task(&self, core: u64, online: u64) -> Option<(u32, u32)> {
            let id = self.next_service_task.fetch_add(1, Ordering::Relaxed);
            is_valid_service_task_id(id).then(|| (id, service_core(core, online)))
        }

        pub fn register_wait(&mut self, target: u32, task: T, at: u64) {
            self.waiters.retain(|w| w.task != task);
            self.waiters.push(Waiter { target, task, at });
        }

        /// Under the table lock: checks `actual == expected & 0xFFFF_FFFF`, registers the waiter,
        /// and calls `arm_deadline(Some(clamped))` or `arm_deadline(None)`.
        pub fn try_register_wait(
            &mut self,
            target: u32,
            task: T,
            at: u64,
            actual: u32,
            expected: u64,
            ticks: u64,
            arm_deadline: impl FnOnce(Option<u64>),
        ) -> bool {
            if !wait_value_matches(actual, expected) {
                return false;
            }
            self.register_wait(target, task, at);
            arm_deadline((ticks != 0).then(|| clamp_wait_ticks(ticks)));
            true
        }

        pub fn remove_waiter(&mut self, task: T) {
            self.waiters.retain(|w| w.task != task);
        }

        pub fn clear_target_waiters(&mut self, target: u32) {
            self.waiters.retain(|w| w.target != target);
        }

        pub fn wake_at(
            &mut self,
            target: u32,
            at: u64,
            most: u64,
            mut on_wake: impl FnMut(T),
        ) -> u64 {
            let mut woken = 0u64;
            let mut i = 0usize;
            while i < self.waiters.len() && woken < most {
                let w = &self.waiters[i];
                if w.target == target && w.at == at {
                    let task = self.waiters.swap_remove(i).task;
                    on_wake(task);
                    woken += 1;
                } else {
                    i += 1;
                }
            }
            woken
        }

        pub fn poll_waiters(
            &mut self,
            mut take_due: impl FnMut(T) -> bool,
            mut on_wake: impl FnMut(T),
        ) {
            let mut i = 0usize;
            while i < self.waiters.len() {
                let task = self.waiters[i].task;
                if take_due(task) {
                    self.waiters.swap_remove(i);
                    on_wake(task);
                } else {
                    i += 1;
                }
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ThreadOps {
        pub ok: u64,
        pub invalid: u64,
        pub denied: u64,
        pub again: u64,
        pub retry: u64,
        pub recall_err: u64,
        pub spawn: u64,
        pub cores: u64,
        pub exit: u64,
        pub wait: u64,
        pub tls: u64,
        pub wake: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ParkOutcome {
        WakeConsumed,
        BlockedOrExited,
        NotOwner,
    }

    pub trait WorkerCallHost<T: Copy + PartialEq> {
        fn pd_id(&self) -> u32;
        fn current_task(&self) -> Option<T>;
        fn with_table<R>(&self, f: impl FnOnce(&mut WorkerState<T>) -> R) -> R;
        fn spawn_or_recall(&mut self, a: u64, b: u64, c: u64, recall_err: u64, ok: u64, retry: u64) -> (u64, u64);
        fn live_cores(&self) -> Option<u64>;
        fn exit_and_notify(&self, task: T, addr: u64) -> bool;
        fn read_user_word(&self, addr: u64) -> Option<u32>;
        fn arm_or_cancel_deadline(&self, task: T, ticks: Option<u64>);
        fn wake_task(&self, task: T);
        fn park_or_yield(&mut self, task: T, ok_status: u64) -> Option<u64>;
        fn finish_current(&mut self) -> u64;
        fn set_tls(&self, task: T, base: u64);
    }

    /// Pure syscall-83 state machine over `WorkerCallHost`. Returns `(status, rsi_out)`.
    pub fn dispatch_call<T: Copy + PartialEq>(
        host: &mut impl WorkerCallHost<T>,
        ops: &ThreadOps,
        op: u64,
        a: u64,
        b: u64,
        c: u64,
    ) -> (u64, u64) {
        let pd_id = host.pd_id();
        let current = host.current_task();
        if op == ops.spawn {
            return host.spawn_or_recall(a, b, c, ops.recall_err, ops.ok, ops.retry);
        }
        if op == ops.cores {
            return match host.live_cores() {
                Some(n) => (ops.ok, n),
                None => (ops.denied, 0),
            };
        }
        if op == ops.exit {
            let Some(task) = current else { return (ops.denied, 0) };
            if !host.with_table(|t| t.workers.worker_row(task) == Some(pd_id)) {
                return (ops.denied, 0);
            }
            if host.exit_and_notify(task, a) {
                host.with_table(|t| t.wake_at(pd_id, a, u64::MAX, |w| host.wake_task(w)));
            }
            return (host.finish_current(), 0);
        }
        if op == ops.wait {
            let Some(task) = current else { return (ops.invalid, 0) };
            if !is_valid_wait_addr(a) {
                return (ops.invalid, 0);
            }
            let Some(_) = host.read_user_word(a) else { return (ops.invalid, 0) };
            if host.live_cores().is_none() {
                return (ops.denied, 0);
            }
            let matched = host.with_table(|t| {
                // Checked under the table lock, which every WAKE takes: a value changed
                // and woken after this read finds the waiter registered.
                let Some(val) = host.read_user_word(a) else { return false };
                if !wait_value_matches(val, b) {
                    return false;
                }
                t.register_wait(pd_id, task, a);
                // A timed wait: `poll` wakes it once the deadline passes. Long waits wake
                // early at the deadline cap; the caller checks its clock and waits again.
                host.arm_or_cancel_deadline(task, (c != 0).then(|| clamp_wait_ticks(c)));
                true
            });
            if !matched {
                return (ops.again, 0);
            }
            return match host.park_or_yield(task, ops.ok) {
                Some(status) => (status, 0),
                None => {
                    host.arm_or_cancel_deadline(task, None);
                    host.with_table(|t| t.remove_waiter(task));
                    (ops.ok, 0)
                }
            };
        }
        if op == ops.tls {
            let Some(task) = current else { return (ops.invalid, 0) };
            if !is_valid_tls_base(a) {
                return (ops.invalid, 0);
            }
            if host.live_cores().is_none() {
                return (ops.denied, 0);
            }
            host.set_tls(task, a);
            return (ops.ok, 0);
        }
        if op == ops.wake {
            if !is_valid_wait_addr(a) {
                return (ops.invalid, 0);
            }
            let n = host.with_table(|t| t.wake_at(pd_id, a, b, |w| host.wake_task(w)));
            return (ops.ok, n);
        }
        (ops.invalid, 0)
    }
}

pub mod tenancy {
    use super::Vec;

    pub const SPAN: u64 = 2 * 1024 * 1024;

    pub const fn align_span(va: u64) -> u64 {
        va & !(SPAN - 1)
    }

    pub const fn view_index(table: &[u8; 256], target: u32) -> Option<usize> {
        let idx = target as usize;
        if idx < table.len() && table[idx] != 0 {
            Some(table[idx] as usize)
        } else {
            None
        }
    }

    /// A span's page table carries only zero entries or entries tagged with `shared_key`.
    pub fn leaf_table_all_shared_key(
        mut entries: impl Iterator<Item = u64>,
        shared_key: u8,
    ) -> bool {
        entries.all(|v| v == 0 || ((v >> 59) & 15) == shared_key as u64)
    }

    /// `spans`: every span the row has used, sorted; tables are never taken back, so a span
    /// stays the row's. `owned`: where its spans may lie. `boot`: BOOT's page VAs for the row
    /// before it had an arena, whose spans join at `claim_regions`.
    pub struct TenancyRow {
        spans: Vec<u64>,
        owned: Vec<(u64, u64)>,
        boot: Vec<u64>,
    }

    impl TenancyRow {
        pub const fn new() -> Self {
            Self { spans: Vec::new(), owned: Vec::new(), boot: Vec::new() }
        }

        pub fn spans_len(&self) -> usize {
            self.spans.len()
        }

        pub fn is_owned(&self, va: u64) -> bool {
            self.owned.iter().any(|&(base, end)| va >= base && va < end)
        }
    }

    pub struct TenancyPool<const ROWS: usize> {
        rows: [TenancyRow; ROWS],
    }

    impl<const ROWS: usize> TenancyPool<ROWS> {
        pub const fn new() -> Self {
            Self { rows: [const { TenancyRow::new() }; ROWS] }
        }

        /// The span over `va` joins the row's view. True when cores must flush
        /// (`views::flush_everywhere`) once the pool is unlocked.
        pub fn note(
            &mut self,
            view: usize,
            va: u64,
            open: impl FnOnce(usize, u64) -> bool,
        ) -> bool {
            let row = &mut self.rows[view - 1];
            assert!(row.is_owned(va), "PROGRAM_POOL_SPAN_NOT_OWNED");
            let span = align_span(va);
            match row.spans.binary_search(&span) {
                Ok(_) => false,
                Err(i) => {
                    row.spans.insert(i, span);
                    open(view, span)
                }
            }
        }

        /// At BOOT: the row's arena, which no one else maps into.
        pub fn register_arena(&mut self, view: usize, base: u64, bytes: u64) {
            assert!(base % SPAN == 0 && bytes % SPAN == 0, "PROGRAM_POOL_ARENA_SPAN");
            self.rows[view - 1].owned.push((base, base + bytes));
        }

        /// Record BOOT page VAs for a shared row.
        pub fn add_boot_vas(&mut self, view: usize, vas: impl IntoIterator<Item = u64>) {
            self.rows[view - 1].boot.extend(vas);
        }

        /// True if no other shared row has a BOOT page inside `span`.
        pub fn boot_span_unshared(&self, me: usize, span: u64) -> bool {
            !self
                .rows
                .iter()
                .enumerate()
                .any(|(i, r)| i != me && r.boot.iter().any(|&va| align_span(va) == span))
        }

        /// The spans of the row's BOOT pages not yet its own become its own: closed everywhere
        /// but in its view. Returns how many.
        pub fn claim_boot(
            &mut self,
            view: usize,
            mut check_leaf_key: impl FnMut(u64) -> bool,
            mut close: impl FnMut(usize, u64),
            mut open: impl FnMut(usize, u64) -> bool,
        ) -> usize {
            let mut boot: Vec<u64> = self.rows[view - 1].boot.iter().map(|&va| align_span(va)).collect();
            boot.sort_unstable();
            boot.dedup();
            boot.retain(|&span| !self.rows[view - 1].is_owned(span));
            for &span in &boot {
                assert!(
                    check_leaf_key(span) && self.boot_span_unshared(view - 1, span),
                    "PROGRAM_POOL_BOOT_SPAN_SHARED"
                );
                self.rows[view - 1].owned.push((span, span + SPAN));
                close(view, span);
                let _ = self.note(view, span, &mut open);
            }
            boot.len()
        }

        /// Records BOOT page VAs and, if views are ready, claims their spans immediately.
        /// Returns true when cores must flush after unlocking.
        pub fn boot_pages(
            &mut self,
            view: usize,
            vas: impl IntoIterator<Item = u64>,
            ready: bool,
            check_leaf_key: impl FnMut(u64) -> bool,
            close: impl FnMut(usize, u64),
            open: impl FnMut(usize, u64) -> bool,
        ) -> bool {
            self.add_boot_vas(view, vas);
            ready && self.claim_boot(view, check_leaf_key, close, open) != 0
        }

        /// Claims BOOT pages and region capabilities for `view`.
        /// Returns `(boot_spans, total_spans, region_pages)`.
        pub fn claim_regions(
            &mut self,
            view: usize,
            regions: impl IntoIterator<Item = (u64, u64)>,
            check_leaf_key: impl FnMut(u64) -> bool,
            mut close: impl FnMut(usize, u64),
            mut open: impl FnMut(usize, u64) -> bool,
        ) -> (usize, usize, u64) {
            let mut pages = 0u64;
            let mut owned = Vec::new();
            for (virtual_base, length) in regions {
                assert!(virtual_base % SPAN == 0, "PROGRAM_POOL_REGION_SPAN");
                owned.push((virtual_base, virtual_base + length.next_multiple_of(SPAN)));
                pages += length / 4096;
            }
            let boot = self.claim_boot(view, check_leaf_key, &mut close, &mut open);
            self.rows[view - 1].owned.extend_from_slice(&owned);
            for &(base, end) in &owned {
                for va in (base..end).step_by(SPAN as usize) {
                    close(view, va);
                    let _ = self.note(view, va, &mut open);
                }
            }
            (boot, self.rows[view - 1].spans_len(), pages)
        }

        /// Adopts restored page VAs into the row's view; returns true if cores must flush.
        pub fn adopt_vas(
            &mut self,
            view: usize,
            vas: impl IntoIterator<Item = u64>,
            mut open: impl FnMut(usize, u64) -> bool,
        ) -> bool {
            vas.into_iter().fold(false, |flush, va| self.note(view, va, &mut open) | flush)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{records, tenancy, workers};

    #[test]
    fn record_sizing_tiers() {
        let mib = 1024 * 1024;
        assert_eq!(records::sizing(512 * mib), (16, 4 * mib));
        assert_eq!(records::sizing(768 * mib), (2048, 256 * mib));
        assert_eq!(records::sizing(1024 * mib), (4096, 512 * mib));
        assert_eq!(records::sizing(2048 * mib), (4096, 1024 * mib));
    }

    #[test]
    fn record_frame_pool_chunks_take_and_give() {
        let mut pool = records::FramePool::new();
        let mut next_phys = 0x1000_0000u64;
        // Force one halving before succeeding on 2 MiB chunks.
        let (first, blocks) = pool.init_from_chunks(4 * 1024 * 1024, |want| {
            if want > 2 * 1024 * 1024 {
                None
            } else {
                let p = next_phys;
                next_phys += want;
                Some(p)
            }
        });
        assert_eq!(first, 0x1000_0000);
        assert_eq!(blocks, 2);
        assert_eq!(pool.total(), 1024);
        assert_eq!(pool.free(), 1024);
        let f = pool.take().unwrap();
        assert_eq!(pool.free(), 1023);
        pool.give(f);
        assert_eq!(pool.free(), 1024);
    }

    #[test]
    fn record_plan_image_pages_checks_window_and_oom() {
        let segs = [records::SegmentSpan {
            window: 0,
            memory: 3 * records::PAGE,
            writable: true,
            executable: false,
        }];
        assert_eq!(records::plan_image_pages(&segs, 7), Ok((3, 7)));
        assert_eq!(records::plan_image_pages(&segs, 6), Err(2));
        assert_eq!(records::plan_image_pages(&[], 100), Err(1));
        let too_big = [records::SegmentSpan {
            window: (records::WINDOW_PAGES as u64) * records::PAGE,
            memory: records::PAGE,
            writable: false,
            executable: true,
        }];
        assert_eq!(records::plan_image_pages(&too_big, 1000), Err(1));
    }

    #[test]
    fn record_pte_encoding_and_present_toggle() {
        let rw = records::segment_pte(0x2000, 3, true, false);
        assert_eq!(rw & records::PTE_FRAME, 0x2000);
        assert_ne!(rw & 2, 0);
        assert_ne!(rw & (1 << 63), 0);
        assert_eq!((rw >> 59) & 15, 3);

        let rx = records::segment_pte(0x4000, 3, false, true);
        assert_eq!(rx & 2, 0);
        assert_eq!(rx & (1 << 63), 0);

        assert_eq!(records::toggle_present_pte(0, true), None);
        assert_eq!(records::toggle_present_pte(rx, true), Some(rx | records::PRESENT));
        assert_eq!(records::toggle_present_pte(rx | records::PRESENT, false), Some(rx));
    }

    #[test]
    fn record_dispatch_switching_and_eviction() {
        let mut tbl = records::RecordTable::new();
        let mut phys = 0x2000_0000u64;
        tbl.init(512 * 1024 * 1024, |w| {
            let p = phys;
            phys += w;
            Some(p)
        });
        assert_eq!(
            tbl.before_dispatch(2),
            records::DispatchAction::Switch { evict: None, enter: 2 }
        );
        assert_eq!(tbl.before_dispatch(2), records::DispatchAction::Keep);
        assert_eq!(
            tbl.before_dispatch(5),
            records::DispatchAction::Switch { evict: Some(2), enter: 5 }
        );
        tbl.slots[5].killed = true;
        assert_eq!(tbl.before_dispatch(5), records::DispatchAction::Evict(Some(5)));
        assert_eq!(tbl.tenant(), 0);
    }

    #[test]
    fn record_start_stop_reap_and_kstack_peak() {
        let mut tbl = records::RecordTable::new();
        let mut phys = 0x3000_0000u64;
        tbl.init(512 * 1024 * 1024, |w| {
            let p = phys;
            phys += w;
            Some(p)
        });
        let segs = [records::SegmentSpan {
            window: 0,
            memory: records::PAGE,
            writable: false,
            executable: true,
        }];
        let mut leaves = alloc::vec![alloc::vec![0u64; records::STACK_FIRST + records::STACK_PAGES]; tbl.capacity()];
        let res = tbl.start_batch(
            3,
            |t, idx| {
                t.allocate_pages(idx, segs.iter().copied(), 5, |page, _frame, pte| {
                    leaves[idx][page] = pte;
                })?;
                let _id = t.mark_started(idx);
                Ok(())
            },
            |_, _| unreachable!(),
        );
        assert_eq!(res, [0, 3, 3]);
        let initial_free = tbl.pool.free();

        let mut woken = alloc::vec::Vec::new();
        let stop_res = tbl.stop_all(true, |idx| woken.push(idx));
        assert_eq!(stop_res, [0, 3, 3]);
        assert_eq!(woken.len(), 3);
        assert!(tbl.stop_requested());

        let mut stack = [0u8; 64];
        stack[40] = 0xAA;
        tbl.note_kstack(&stack);
        assert_eq!(tbl.census().kstack_peak, 24);

        let freed = tbl.reap_tick(
            |_| true,
            |t, idx, _was_tenant| {
                t.free_pages(idx, |page| {
                    let v = leaves[idx][page];
                    leaves[idx][page] = 0;
                    v
                });
            },
        );
        assert_eq!(freed, 3);
        assert_eq!(tbl.live(), 0);
        assert_eq!(tbl.pool.free(), initial_free + 3 * (1 + records::STACK_PAGES));
    }

    #[test]
    fn worker_spawn_validation_and_limits() {
        let mut pool = workers::WorkerPool::<usize>::new();
        assert_eq!(
            pool.prepare_spawn::<4>(10, 1, 0, 4096, 10, 2, Some(0), |_| false, |_| 0, |_| 0),
            Err(workers::SpawnError::Invalid)
        );
        assert_eq!(
            pool.prepare_spawn::<4>(10, 1, 0x1000, 8, 10, 2, Some(0), |_| false, |_| 0, |_| 0),
            Err(workers::SpawnError::Invalid)
        );
        assert_eq!(
            pool.prepare_spawn::<4>(10, 1, 0x1000, 4096, 10, 2, Some(1), |_| false, |_| 1, |_| 0),
            Ok(workers::SpawnPlan::Create { home: 1 })
        );
        pool.push(10, 1, 100);
        assert_eq!(
            pool.prepare_spawn::<4>(10, 1, 0x1000, 4096, 10, 2, Some(2), |_| false, |_| 1, |_| 0),
            Ok(workers::SpawnPlan::Create { home: 2 })
        );
        pool.push(10, 1, 101);
        assert_eq!(
            pool.prepare_spawn::<4>(10, 1, 0x1000, 4096, 10, 2, Some(2), |_| false, |_| 1, |_| 0),
            Err(workers::SpawnError::Full)
        );
    }

    #[test]
    fn worker_cooldown_reuse_and_s9_cap() {
        let mut pool = workers::WorkerPool::<usize>::new();
        pool.push(7, 1, 1);
        pool.push(7, 1, 2);
        // Both tasks die at tick 10; before REUSE_TICKS, cap (2 * max_workers = 2) triggers Retry.
        assert_eq!(
            pool.prepare_spawn::<4>(7, 2, 0x1000, 4096, 10, 1, Some(0), |_| true, |_| 0, |_| 0),
            Err(workers::SpawnError::Retry)
        );
        assert_eq!(
            pool.prepare_spawn::<4>(7, 2, 0x1000, 4096, 13, 1, Some(0), |_| true, |_| 0, |_| 0),
            Err(workers::SpawnError::Retry)
        );
        // At tick 14 (10 + REUSE_TICKS), task 1 is eligible for reuse.
        assert_eq!(
            pool.prepare_spawn::<4>(7, 2, 0x1000, 4096, 14, 1, Some(3), |_| true, |_| 0, |_| 0),
            Ok(workers::SpawnPlan::Reuse { task: 1, home: 3 })
        );
        assert_eq!(pool.worker_row(1), Some(7));
        assert_eq!(pool.worker_row(99), None);
    }

    #[test]
    fn worker_queries_and_service_helpers() {
        let mut pool = workers::WorkerPool::<usize>::new();
        pool.push(5, 1, 10);
        pool.push(5, 1, 11);
        pool.push(6, 1, 20);
        assert_eq!(pool.find_live(5, |t| t == 10, |t| t > 5), Some(11));
        assert!(!pool.all_dead(5, |t| t == 10));
        assert!(pool.all_dead(5, |_| true));
        assert_eq!(workers::service_core(7, 4), 3);
        assert_eq!(workers::service_core(7, 0), 0);
        assert!(workers::is_valid_service_task_id(workers::SERVICE_TASK_BASE));
        assert!(!workers::is_valid_service_task_id(workers::SERVICE_TASK_LIMIT));
        assert!(workers::is_valid_exit_notify(0x1000));
        assert!(!workers::is_valid_exit_notify(0));
        assert!(!workers::is_valid_exit_notify(0x1002));
        assert!(workers::is_valid_tls_base(0x7fff_ffff_f000));
        assert!(!workers::is_valid_tls_base(workers::USER_CANONICAL_LIMIT));
    }

    #[test]
    fn tenancy_arena_note_and_adopt() {
        let mut pool = tenancy::TenancyPool::<2>::new();
        let base = 0x1000_0000u64;
        pool.register_arena(1, base, 2 * tenancy::SPAN);
        let mut opened = alloc::vec::Vec::new();
        let flush1 = pool.note(1, base + 0x1000, |v, s| {
            opened.push((v, s));
            true
        });
        assert!(flush1);
        // Same span again is already recorded: no open callback and no flush.
        let flush2 = pool.note(1, base + 0x2000, |_, _| panic!("should not reopen"));
        assert!(!flush2);
        let flush3 = pool.adopt_vas(1, [base + 0x3000, base + tenancy::SPAN + 0x4000], |v, s| {
            opened.push((v, s));
            true
        });
        assert!(flush3);
        assert_eq!(opened, alloc::vec![(1, base), (1, base + tenancy::SPAN)]);
    }

    #[test]
    fn tenancy_claim_boot_and_regions() {
        let mut pool = tenancy::TenancyPool::<2>::new();
        let boot_va = 0x0200_0000u64 + 0x3000;
        let reg_base = 0x0400_0000u64;
        pool.add_boot_vas(1, [boot_va, boot_va + 0x1000]);
        let mut closed = alloc::vec::Vec::new();
        let mut opened = alloc::vec::Vec::new();
        let (boot_cnt, total_spans, pages) = pool.claim_regions(
            1,
            [(reg_base, 3 * 4096)],
            |_| true,
            |v, s| closed.push((v, s)),
            |v, s| {
                opened.push((v, s));
                true
            },
        );
        assert_eq!(boot_cnt, 1);
        assert_eq!(total_spans, 2);
        assert_eq!(pages, 3);
        assert_eq!(closed, alloc::vec![(1, 0x0200_0000), (1, reg_base)]);
        assert_eq!(opened, alloc::vec![(1, 0x0200_0000), (1, reg_base)]);
    }

    #[test]
    fn tenancy_leaf_key_and_view_index() {
        let mut table = [0u8; 256];
        table[42] = 3;
        assert_eq!(tenancy::view_index(&table, 42), Some(3));
        assert_eq!(tenancy::view_index(&table, 41), None);
        assert_eq!(tenancy::view_index(&table, 300), None);

        let key = 7u8;
        let ok = [0u64, (key as u64) << 59 | 0x1003, (key as u64) << 59 | 0x2003];
        assert!(tenancy::leaf_table_all_shared_key(ok.into_iter(), key));
        let bad = [0u64, ((key + 1) as u64) << 59 | 0x1003];
        assert!(!tenancy::leaf_table_all_shared_key(bad.into_iter(), key));
    }

    #[test]
    #[should_panic(expected = "PROGRAM_POOL_BOOT_SPAN_SHARED")]
    fn tenancy_rejects_shared_boot_span() {
        let mut pool = tenancy::TenancyPool::<2>::new();
        pool.add_boot_vas(1, [0x0200_1000]);
        pool.add_boot_vas(2, [0x0200_2000]);
        let _ = pool.claim_boot(1, |_| true, |_, _| {}, |_, _| false);
    }

    #[test]
    #[should_panic(expected = "PROGRAM_POOL_SPAN_NOT_OWNED")]
    fn tenancy_rejects_unowned_span() {
        let mut pool = tenancy::TenancyPool::<1>::new();
        let _ = pool.note(1, 0x0800_1000, |_, _| false);
    }

    #[test]
    fn record_wheel_arms_and_drains_across_ticks() {
        let wheel = records::RecordWheel::new();
        wheel.sync_idle(10);
        wheel.arm(records::BASE as u64 + 1, 12);
        wheel.arm(records::BASE as u64 + 65, 12);
        wheel.arm(records::BASE as u64 + 3, 15);
        let mut woken = alloc::vec::Vec::new();
        wheel.drain_due(12, |idx| woken.push(idx));
        assert_eq!(woken, alloc::vec![1, 65]);
        woken.clear();
        wheel.drain_due(100, |idx| woken.push(idx));
        assert_eq!(woken, alloc::vec![3]);
    }

    #[test]
    fn worker_state_waiters_and_core_choice() {
        let mut state = workers::WorkerState::<usize>::new();
        state.register_wait(1, 10, 0x100);
        state.register_wait(1, 11, 0x100);
        state.register_wait(2, 20, 0x100);
        let mut woken = alloc::vec::Vec::new();
        assert_eq!(state.wake_at(1, 0x100, 1, |t| woken.push(t)), 1);
        assert_eq!(woken, alloc::vec![10]);
        state.poll_waiters(|t| t == 11, |t| woken.push(t));
        assert_eq!(woken, alloc::vec![10, 11]);
        state.clear_target_waiters(2);
        assert_eq!(state.wake_at(2, 0x100, 4, |_| panic!("cleared")), 0);

        let loads = [0u8, 0, 2, 1, 0];
        assert_eq!(workers::choose_core(2, 3, &loads, |c| c), 4);
        let loads_busy = [0u8, 0, 2, 1, 3];
        assert_eq!(workers::choose_core(2, 3, &loads_busy, |c| c), 3);
    }

    #[test]
    fn tenancy_boot_pages_claims_when_ready() {
        let mut pool = tenancy::TenancyPool::<1>::new();
        assert!(!pool.boot_pages(1, [0x0200_1000], false, |_| true, |_, _| {}, |_, _| false));
        assert!(pool.boot_pages(1, [0x0200_2000], true, |_| true, |_, _| {}, |_, _| false));
    }

    #[test]
    fn worker_dispatch_call_covers_spawn_cores_wait_wake_tls_exit() {
        use core::cell::{Cell, RefCell};
        struct MockHost {
            pd: u32,
            task: Option<usize>,
            state: RefCell<workers::WorkerState<usize>>,
            live: bool,
            recalled: bool,
            futex: Cell<u32>,
            park: workers::ParkOutcome,
            tls: Cell<u64>,
            armed: Cell<u64>,
            unparked: RefCell<alloc::vec::Vec<usize>>,
        }
        impl workers::WorkerCallHost<usize> for MockHost {
            fn pd_id(&self) -> u32 { self.pd }
            fn current_task(&self) -> Option<usize> { self.task }
            fn with_table<R>(&self, f: impl FnOnce(&mut workers::WorkerState<usize>) -> R) -> R {
                f(&mut self.state.borrow_mut())
            }
            fn spawn_or_recall(&mut self, a: u64, _: u64, _: u64, recall_err: u64, ok: u64, retry: u64) -> (u64, u64) {
                if a == recall_err { self.recalled = true; (retry, 0) } else { (ok, a + 1) }
            }
            fn live_cores(&self) -> Option<u64> { self.live.then_some(4) }
            fn exit_and_notify(&self, _: usize, addr: u64) -> bool {
                if workers::is_valid_exit_notify(addr) { self.futex.set(1); true } else { false }
            }
            fn read_user_word(&self, _: u64) -> Option<u32> { Some(self.futex.get()) }
            fn arm_or_cancel_deadline(&self, _: usize, ticks: Option<u64>) {
                self.armed.set(ticks.unwrap_or(0));
            }
            fn wake_task(&self, task: usize) { self.unparked.borrow_mut().push(task); }
            fn park_or_yield(&mut self, _: usize, ok_status: u64) -> Option<u64> {
                match self.park {
                    workers::ParkOutcome::WakeConsumed => None,
                    workers::ParkOutcome::BlockedOrExited => Some(ok_status),
                    workers::ParkOutcome::NotOwner => panic!("PROGRAM_WAIT_WITHOUT_OWNER"),
                }
            }
            fn finish_current(&mut self) -> u64 { 0 }
            fn set_tls(&self, _: usize, base: u64) { self.tls.set(base); }
        }
        let ops = workers::ThreadOps {
            ok: 0, invalid: 1, denied: 2, again: 3, retry: 4, recall_err: 77,
            spawn: 10, cores: 11, exit: 12, wait: 13, tls: 14, wake: 15,
        };
        let mut host = MockHost {
            pd: 7, task: Some(42), state: RefCell::new(workers::WorkerState::new()),
            live: true, recalled: false, futex: Cell::new(5),
            park: workers::ParkOutcome::WakeConsumed, tls: Cell::new(0),
            armed: Cell::new(0), unparked: RefCell::new(alloc::vec::Vec::new()),
        };
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.spawn, 77, 0, 0), (ops.retry, 0));
        assert!(host.recalled);
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.cores, 0, 0, 0), (ops.ok, 4));
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.tls, 0x1000, 0, 0), (ops.ok, 0));
        assert_eq!(host.tls.get(), 0x1000);
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.wait, 0x100, 6, 10), (ops.again, 0));
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.wait, 0x100, 5, 1000), (ops.ok, 0));
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.exit, 0x100, 0, 0), (ops.denied, 0));
        host.state.borrow_mut().workers.push(7, 1, 42);
        host.state.borrow_mut().register_wait(7, 55, 0x100);
        assert_eq!(workers::dispatch_call(&mut host, &ops, ops.exit, 0x100, 0, 0), (ops.ok, 0));
        assert_eq!(host.futex.get(), 1);
        assert_eq!(*host.unparked.borrow(), alloc::vec![55]);
    }
}
