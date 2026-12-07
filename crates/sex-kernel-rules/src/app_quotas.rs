// SPDX-License-Identifier: GPL-3.0-only
//! Pure app resource tables, arena/heap/stack quota state machines, watch/loan
//! bookkeeping, activation/rebirth decisions, and exit-notification backoff.
//!
//! Nothing here touches hardware, takes a kernel lock, or knows a kernel type:
//! plain data over `core` and `alloc`. The kernel (`kernel/src/app_resources.rs`)
//! keeps Ring-0 page-table/frame/PD/IPC wiring and static locks.

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

const INVALID: u64 = 1;
const RETRY: u64 = 2;
const DENIED: u64 = 3;
const LIVE: u64 = 5;
const REQUIRED: u8 = 31;
const PHYSICAL_MASK: u64 = 0x000f_ffff_ffff_f000;
const WRITABLE: u64 = 1 << 1;
const NX: u64 = 1 << 63;

/// Maximum pages a service may lend concurrently to one program run.
pub const LOANS: usize = 16;

/// A run's stack when its file names none, and the most one may ask for.
pub const STACK_DEFAULT: u64 = 1 << 20;
pub const STACK_MAX: u64 = 256 << 20;

/// Stack pages a run starts with (64 KiB); the rest of its stack is committed on touch.
pub const STACK_COMMIT: usize = 16;

/// Adapter trait abstracting a manifest page entry (`PrivatePage` in the kernel) so
/// `AppRow` stays independent of `sex-program-rules` and `sex-pdx` without orphan-rule conflicts.
pub trait PageOps<P: Copy> {
    fn from_parts(va: u64, leaf: u64, expected: u64) -> P;
    fn va(page: &P) -> u64;
    fn leaf(page: &P) -> u64;
    fn expected(page: &P) -> u64;
    fn set_expected(page: &mut P, value: u64);
}

/// A lender's own page a run may use until the lender takes it back or the run ends.
/// The frame stays the lender's: nothing here ever frees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lent {
    pub lender: u32,
    pub restarts: u32,
}

impl Lent {
    pub const NONE: Self = Self { lender: 0, restarts: 0 };
}

/// One service's watch on one run. The row's fixed holders gate the row's reuse; a
/// watcher never does: it is told, with the same backoff, until it answers or is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watch {
    pub holder: u32,
    pub task: u32,
    pub last: u64,
    pub tries: u8,
    pub sent: bool,
}

impl Watch {
    pub const NONE: Self = Self { holder: 0, task: 0, last: 0, tries: 0, sent: false };
}

/// Pure per-app resource row: manifest, arena/heap/stack accounting, watchers,
/// service loans, and lifecycle/exit-hint backoff state.
pub struct AppRow<P, I, O> {
    pub target: u32,
    pub task: u32,
    pub main: usize,
    pub trampoline: usize,
    pub pkey: u8,
    pub surface: u64,
    pub pages: Vec<P>,
    pub count: usize,
    pub captured: bool,
    pub ready: bool,
    pub pool: u64,
    pub coordinator: u32,
    pub pager: u32,
    pub services: [u32; 5],
    pub acked: u8,
    pub identity: I,
    pub predecessor: u32,
    pub activated: bool,
    pub retired: bool,
    pub last_hint: [u64; 6],
    pub hinted: u8,
    pub kicked: bool,
    pub waits: u8,
    /// Hints re-sent to each recipient this run: the gap doubles (16..128 ticks), so a
    /// holder busy cleaning up is not flooded (the exit-notice storms).
    pub tries: [u8; 6],
    /// Program rows run again. The grants name boot_task; `task` is the current run.
    pub reusable: bool,
    pub boot_task: u32,
    pub generation: u32,
    pub rebirthing: bool,
    pub pristine: u64,
    pub entry: u64,
    pub stack_top: u64,
    /// Shell took this run's pages because it ignored Close; retire need not find them.
    pub forced: bool,
    /// The BOOT image's manifest, and the arena a disk program and every run's heap use:
    /// a span of address space only this row maps, with page tables made at BOOT and
    /// frames lent per run.
    pub boot_pages: [P; 64],
    pub boot_count: usize,
    pub arena: u64,
    pub arena_pages: usize,
    /// Arena pages the run's image spans (none for the BOOT image, which lives in its
    /// own slot), and pages it was given past them since it started.
    pub image_pages: usize,
    pub grown: usize,
    pub stack_pages: usize,
    /// Heap pages Denim holds compressed (their leaves are its marker).
    pub out: usize,
    /// Stack pages committed on the run's first touch, below the `STACK_COMMIT` it
    /// starts with (`stack_fault`). Kept apart so heap pages stay the manifest's last.
    pub stack: Vec<P>,
    /// Services that asked to hear when a run of this row ends (`watch`).
    pub watch: [Watch; 2],
    /// Pages services lend this run (`lend`): slot `i` is page `arena_pages+i` of the
    /// arena's address space, past the stack, in spans only this row's view opens.
    pub loans: [Lent; LOANS],
    _ops: PhantomData<O>,
}

impl<P: Copy, I: Copy, O> AppRow<P, I, O> {
    pub const fn new_with(empty_page: P, empty_identity: I) -> Self {
        Self {
            target: 0,
            task: 0,
            main: 0,
            trampoline: 0,
            pkey: 0,
            surface: 0,
            pages: Vec::new(),
            count: 0,
            captured: false,
            ready: false,
            pool: 0,
            coordinator: 0,
            pager: 0,
            services: [0; 5],
            acked: 0,
            identity: empty_identity,
            predecessor: 0,
            activated: false,
            retired: false,
            reusable: false,
            boot_task: 0,
            generation: 0,
            rebirthing: false,
            pristine: 0,
            entry: 0,
            forced: false,
            stack_top: 0,
            boot_pages: [empty_page; 64],
            boot_count: 0,
            arena: 0,
            arena_pages: 0,
            image_pages: 0,
            grown: 0,
            stack_pages: 0,
            out: 0,
            stack: Vec::new(),
            last_hint: [0; 6],
            hinted: 0,
            kicked: false,
            waits: 0,
            tries: [0; 6],
            watch: [Watch::NONE; 2],
            loans: [Lent::NONE; LOANS],
            _ops: PhantomData,
        }
    }
}

/// Action decided by the pure activation state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationAction {
    /// Immediate reply with the given state word (source-pinned bit added by caller).
    Reply(u64),
    /// First-time disk program load on a reusable row (`kind == 3`, not yet activated).
    LoadFirst(usize),
    /// Rebirth of an already-activated reusable row (`Some(len)` for disk image, `None` for BOOT).
    Rebirth(Option<usize>),
    /// First-time commit of a non-disk (or pre-loaded) successor (`kind == 1`).
    CommitFirst,
}

/// Classification of a user fault address relative to a live run's stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackFault {
    /// Touch on the unmapped guard page directly below the stack: overflow.
    GuardOverflow,
    /// Address is outside the run's stack and guard page.
    OutOfRange,
    /// Page-aligned stack VA eligible for demand commit.
    Commit(u64),
}

/// Validated heap growth plan returned before any frame allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrowPlan {
    pub base: u64,
    pub first: usize,
    pub want: usize,
}

/// Error codes for `grow`, supplied by the caller (`sex_pdx::program_memory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrowCodes {
    pub invalid: u64,
    pub denied: u64,
    pub full: u64,
}

/// Ticks before a hint is sent again, after `tries` earlier re-sends.
pub fn gap(tries: u8) -> u64 {
    16 << tries.min(3)
}

/// Whether an exit notice with `tries` attempts should be logged (first three, then powers of two).
pub fn should_log_exit_notice(tries: u8) -> bool {
    tries < 3 || tries.is_power_of_two()
}

/// Validate a BOOT app target plan: non-zero, unique, and into empty slots.
pub fn validate_boot_plan(targets: &[u32], existing_targets: &[u32]) {
    assert!(targets.len() <= existing_targets.len());
    for (index, &target) in targets.iter().enumerate() {
        assert!(
            target != 0 && !targets[..index].contains(&target) && existing_targets[index] == 0,
            "APP_PLAN_IDENTITY"
        );
    }
}

/// Validate that the five lifecycle service PDs are non-zero, distinct, and not `target`.
pub fn validate_service_identities(target: u32, services: &[u32; 5]) {
    for (role, &holder) in services.iter().enumerate() {
        assert!(
            holder != 0 && holder != target && !services[..role].contains(&holder),
            "APP_SERVICE_IDENTITY"
        );
    }
}

/// Verify that no physical frame appears in more than one app's captured manifest.
pub fn verify_no_cross_image_alias<P: Copy, I, O: PageOps<P>>(
    apps: &[impl core::ops::Deref<Target = AppRow<P, I, O>>],
) {
    for i in 0..apps.len() {
        for j in 0..i {
            for page in &apps[i].pages[..apps[i].count] {
                let frame = O::expected(page) & PHYSICAL_MASK;
                assert!(
                    !apps[j].pages[..apps[j].count]
                        .iter()
                        .any(|p| O::expected(p) & PHYSICAL_MASK == frame),
                    "APP_CROSS_IMAGE_ALIAS"
                );
            }
        }
    }
}

/// Compute page-table flags for a program arena page.
pub fn arena_page_flags(frame: u64, pkey: u8, writable: bool, executable: bool) -> u64 {
    let mut flags = frame | 5 | ((pkey as u64) << 59);
    if writable {
        flags |= WRITABLE;
    }
    if !executable {
        flags |= NX;
    }
    flags
}

/// Compute the updated leaf flags for SEAL (RX) or OPEN (RW+NX).
pub fn code_flags_update(value: u64, seal: bool) -> u64 {
    if seal {
        (value & !WRITABLE) & !NX
    } else {
        value | WRITABLE | NX
    }
}

/// Pure activation state machine deciding the next action for `activation(kind, len)`.
pub fn decide_activation<P, I, O>(
    old: &AppRow<P, I, O>,
    new: &AppRow<P, I, O>,
    kind: u64,
    len: u64,
    new_terminal: bool,
    old_dead: impl FnOnce() -> Result<(), u64>,
) -> Result<ActivationAction, u64> {
    if kind > 3 {
        return Err(INVALID);
    }
    if new.predecessor != old.target {
        return Err(DENIED);
    }
    if kind == 3 {
        if !new.reusable {
            return Err(DENIED);
        }
        if new.rebirthing {
            return Err(RETRY);
        }
        let len = usize::try_from(len).map_err(|_| INVALID)?;
        if !new.activated {
            let ready = if old.reusable {
                old.activated
            } else {
                old.retired && old.acked == REQUIRED && old_dead().is_ok()
            };
            if !ready {
                return Err(RETRY);
            }
            return Ok(ActivationAction::LoadFirst(len));
        }
        return Ok(ActivationAction::Rebirth(Some(len)));
    }
    if new.reusable && new.activated {
        if new.rebirthing && kind != 2 {
            return Ok(ActivationAction::Reply(5));
        }
        if new.retired && !new.rebirthing && kind != 2 {
            return Ok(ActivationAction::Reply(4));
        }
        if kind == 2 {
            return Ok(ActivationAction::Rebirth(None));
        }
    }
    // Once consumed, replay never revalidates or restores retired leaves.
    if new.activated {
        return Ok(ActivationAction::Reply(if new_terminal { 3 } else { 2 }));
    }
    // A program row can start once the row before it has started; it need not have ended.
    let ready = if old.reusable {
        old.activated
    } else {
        old.retired && old.acked == REQUIRED && old_dead().is_ok()
    };
    if kind == 0 {
        return Ok(ActivationAction::Reply(if ready { 1 } else { 0 }));
    }
    if kind == 2 {
        return Err(DENIED);
    }
    if !ready {
        return Err(RETRY);
    }
    Ok(ActivationAction::CommitFirst)
}

impl<P: Copy, I, O: PageOps<P>> AppRow<P, I, O> {
    /// Sets manifest entry `i`, growing the manifest by one when `i` is its end.
    pub fn put(&mut self, i: usize, page: P) {
        if i < self.pages.len() {
            self.pages[i] = page;
        } else {
            assert_eq!(i, self.pages.len(), "APP_MANIFEST_GAP");
            self.pages.push(page);
        }
    }

    pub fn in_arena(&self, va: u64) -> bool {
        self.arena != 0 && va >= self.arena && va < self.arena + (self.arena_pages * 4096) as u64
    }

    pub fn held_page_count(&self) -> u64 {
        (self.count + self.stack.len()) as u64
    }

    pub fn heap_base(&self) -> u64 {
        self.arena + (self.image_pages * 4096) as u64
    }

    pub fn loan_va(&self, at: usize) -> u64 {
        self.arena + ((self.arena_pages + at) * 4096) as u64
    }

    /// Whether the row's pure lifecycle flags permit a live run operation.
    pub fn is_live_flags(&self) -> bool {
        self.reusable
            && self.activated
            && self.arena != 0
            && !self.retired
            && !self.rebirthing
            && !self.forced
    }

    /// The heap page at `va`: its manifest index.
    pub fn heap_index(&self, va: u64) -> Result<usize, u64> {
        let heap = self.heap_base();
        let i = (va.checked_sub(heap).ok_or(DENIED)? / 4096) as usize;
        if va & 0xFFF != 0 || i >= self.grown {
            return Err(DENIED);
        }
        Ok(self.count - self.grown + i)
    }

    /// Capture a virtual address range `[start, start+length)` into the manifest.
    pub fn capture_range(
        &mut self,
        start: u64,
        length: u64,
        max_pages: usize,
        mut read_leaf: impl FnMut(u64) -> Option<(u64, u64)>,
    ) -> Result<(), &'static str> {
        if length == 0 {
            return Ok(());
        }
        let first = start & !4095;
        let end = start.checked_add(length - 1).ok_or("APP_RANGE_OVERFLOW")? & !4095;
        let mut va = first;
        loop {
            if !self.pages[..self.count].iter().any(|p| O::va(p) == va) {
                if self.count == max_pages {
                    return Err("APP_MANIFEST_CAPACITY");
                }
                let (leaf, expected) = read_leaf(va).ok_or("APP_PRIVATE_LEAF_MISSING")?;
                if expected & 5 != 5 || (expected >> 59) & 15 != self.pkey as u64 {
                    return Err("APP_PRIVATE_PKEY_OR_ACCESS");
                }
                if self.pages[..self.count]
                    .iter()
                    .any(|p| O::expected(p) & PHYSICAL_MASK == expected & PHYSICAL_MASK)
                {
                    return Err("APP_PRIVATE_PHYSICAL_ALIAS");
                }
                let at = self.count;
                self.put(at, O::from_parts(va, leaf, expected & !0x60));
                self.count += 1;
            }
            if va == end {
                break;
            }
            va = va.checked_add(4096).ok_or("APP_RANGE_OVERFLOW")?;
        }
        Ok(())
    }

    /// Validate ELF program headers and capture all PT_LOAD ranges plus the 64 KiB boot stack.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_elf_image(
        &mut self,
        elf_len: usize,
        phoff: u64,
        phentsize: u16,
        min_phsize: usize,
        phnum: u16,
        base: u64,
        stack_top: u64,
        max_pages: usize,
        read_ph: impl Fn(usize) -> (bool, u64, u64),
        mut read_leaf: impl FnMut(u64) -> Option<(u64, u64)>,
    ) -> Result<(), &'static str> {
        let phsize = phentsize as usize;
        if phsize < min_phsize {
            return Err("APP_ELF_PH_SIZE");
        }
        let phstart = usize::try_from(phoff).map_err(|_| "APP_ELF_PH_OFFSET")?;
        let phend = phstart
            .checked_add(
                phsize
                    .checked_mul(phnum as usize)
                    .ok_or("APP_ELF_PH_OVERFLOW")?,
            )
            .ok_or("APP_ELF_PH_OVERFLOW")?;
        if phend > elf_len {
            return Err("APP_ELF_PH_BOUNDS");
        }
        let bias = (0..phnum as usize)
            .map(&read_ph)
            .filter(|&(is_load, _, memsz)| is_load && memsz != 0)
            .map(|(_, vaddr, _)| vaddr)
            .min()
            .ok_or("APP_ELF_EMPTY")?;
        for index in 0..phnum as usize {
            let (is_load, vaddr, memsz) = read_ph(index);
            if is_load && memsz != 0 {
                let va = base
                    .checked_add(vaddr.checked_sub(bias).ok_or("APP_ELF_BIAS")?)
                    .ok_or("APP_ELF_VA")?;
                self.capture_range(va, memsz, max_pages, &mut read_leaf)?;
            }
        }
        let stack_low = stack_top.checked_sub(65536).ok_or("APP_STACK_RANGE")?;
        self.capture_range(stack_low, 65536, max_pages, &mut read_leaf)?;
        self.captured = true;
        Ok(())
    }

    /// Validate `reserve_successor_from` preconditions and bind `predecessor` + `identity`.
    pub fn bind_successor(
        &mut self,
        predecessor: u32,
        successor: u32,
        old_key: u8,
        is_program: bool,
        task_constructed: bool,
        next_identity: I,
    ) {
        assert!(self.predecessor == 0 && successor != predecessor, "SUCCESSOR_BIND");
        assert!(is_program || self.pkey == old_key, "SUCCESSOR_KEY");
        assert!(task_constructed, "SUCCESSOR_ALREADY_ACTIVE");
        self.predecessor = predecessor;
        self.identity = next_identity;
    }

    /// Validate `code(SEAL | OPEN)` arguments, check VM loans and neighbour-primed scan
    /// during SEAL, and apply updated page flags.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_code_op(
        &mut self,
        op: u64,
        seal_op: u64,
        open_op: u64,
        max_pages: u64,
        va: u64,
        want: u64,
        invalid: u64,
        denied: u64,
        recall: u64,
        mut is_vm_lent: impl FnMut(u64) -> bool,
        mut scan_seal: impl FnMut(Option<P>, &[P], Option<P>) -> Result<(), (u64, u64)>,
        mut update_leaf: impl FnMut(&P, bool),
    ) -> Result<usize, (u64, u64)> {
        if (op != seal_op && op != open_op) || want == 0 || want > max_pages || va & 0xFFF != 0 {
            return Err((invalid, 0));
        }
        let (at, want) = self.validate_code_range(va, want, denied, recall)?;
        let seal = op == seal_op;
        if seal {
            let pages = &self.pages[at..at + want];
            if pages.iter().any(|p| is_vm_lent(O::expected(p) & PHYSICAL_MASK)) {
                return Err((denied, 0));
            }
            let (below, above) = self.code_seal_neighbors(at, want, va);
            scan_seal(below, pages, above)?;
        }
        self.apply_code_flags(at, want, seal, &mut update_leaf);
        Ok(at)
    }

    /// Collect physical frames for a VM heap loan `[va, va + pages * 4096)` via `classify`.
    pub fn collect_heap_loan_frames(
        &self,
        va: u64,
        pages: usize,
        denied: u64,
        out: &mut Vec<u64>,
        mut classify: impl FnMut(&P) -> Result<u64, u64>,
    ) -> Result<(), u64> {
        let at = self.validate_heap_loan_range(va, pages, denied)?;
        for p in &self.pages[at..at + pages] {
            out.push(classify(p)?);
        }
        Ok(())
    }

    /// Whether any active loan slot for `pd` currently maps `frame`.
    pub fn has_lent_frame(&self, pd: u32, frame: u64, mut read_leaf: impl FnMut(u64) -> Option<u64>) -> bool {
        self.arena != 0
            && (0..LOANS).any(|i| {
                self.loans[i].lender == pd
                    && read_leaf(self.loan_va(i)).is_some_and(|v| v & PHYSICAL_MASK == frame)
            })
    }

    /// Clear every loan matching `which`, invoke `on_clear(va)` for each, and `on_flush(&vas)` once.
    pub fn revoke_loans(
        &mut self,
        which: impl FnMut(&Lent, usize) -> bool,
        mut on_clear: impl FnMut(u64),
        mut on_flush: impl FnMut(&[u64]),
    ) {
        let (ended, count) = self.take_ended_loans(which);
        for &va in &ended[..count] {
            on_clear(va);
        }
        if count != 0 {
            on_flush(&ended[..count]);
        }
    }

    /// Full per-row lifecycle notification step (watchers, rebirth hints, kick, exit hints).
    /// Returns whether this row still has lifecycle work in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn poll_lifecycle_step(
        &mut self,
        now: u64,
        is_exited: bool,
        is_dead: bool,
        mut is_gone: impl FnMut(u32) -> bool,
        mut on_gone: impl FnMut(u32, u32, u32, u8, u8),
        mut on_end_loans_restarted: impl FnMut(&mut Self),
        mut on_end_loans_holder: impl FnMut(&mut Self, u32),
        mut on_end_all_loans: impl FnMut(&mut Self),
        mut notify_watcher: impl FnMut(u32, u32, u32) -> bool,
        mut notify_reborn_coord: impl FnMut(u32, u32, u32) -> bool,
        mut notify_reborn_service: impl FnMut(u32, u32, u32) -> bool,
        mut on_end_workers: impl FnMut(u32),
        mut on_kick: impl FnMut([u32; 5], u32),
        mut on_mark_terminal: impl FnMut(),
        mut notify_exit: impl FnMut(u32, u32, u32, u8, u8) -> bool,
    ) -> bool {
        let mut busy = false;
        if self.ready {
            on_end_loans_restarted(self);
            let mut gone_holders = [0u32; 2];
            let mut gone_n = 0;
            busy |= self.step_watchers(
                now,
                &mut is_gone,
                |row, task| task != row.task || is_dead,
                |_, holder| {
                    gone_holders[gone_n] = holder;
                    gone_n += 1;
                },
                &mut notify_watcher,
            );
            for &holder in &gone_holders[..gone_n] {
                on_end_loans_holder(self, holder);
            }
        }
        if self.ready && self.rebirthing {
            self.step_rebirth_hints(
                now,
                &mut is_gone,
                &mut on_gone,
                &mut notify_reborn_coord,
                &mut notify_reborn_service,
            );
            return true;
        }
        if !self.ready || self.retired || !is_exited {
            return busy;
        }
        if self.reusable {
            on_end_workers(self.target);
        }
        if !self.kicked {
            on_kick(self.services, self.pager);
            self.kicked = true;
        }
        if !is_dead {
            return true;
        }
        on_mark_terminal();
        on_end_all_loans(self);
        self.step_exit_hints(now, &mut is_gone, &mut on_gone, &mut notify_exit);
        true
    }

    /// Initialize a planned row's identity, service wiring, and alias pool at BOOT.
    #[allow(clippy::too_many_arguments)]
    pub fn init_metadata(
        &mut self,
        main: usize,
        task: u32,
        trampoline: usize,
        surface: u64,
        pager: u32,
        coordinator: u32,
        services: [u32; 5],
        pool: u64,
    ) {
        self.main = main;
        self.task = task;
        self.boot_task = task;
        self.trampoline = trampoline;
        self.surface = surface;
        self.pager = pager;
        self.coordinator = coordinator;
        self.services = services;
        self.pool = pool;
    }

    /// Validate that a successor row's main and trampoline tasks are Constructed and unowned
    /// before first-time activation commit.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_commit_first_task(
        &self,
        main_matches: bool,
        tramp_matches: bool,
        task_id: u32,
        pd_id: u64,
        pd_ptr_matches: bool,
        rip: u64,
        main_constructed: bool,
        main_unowned: bool,
        main_exited: bool,
        tramp_ok: bool,
    ) -> Result<(), u64> {
        if !main_matches
            || !tramp_matches
            || task_id != self.task
            || pd_id != self.target as u64
            || !pd_ptr_matches
            || rip == 0
            || !main_constructed
            || !main_unowned
            || main_exited
            || !tramp_ok
        {
            return Err(DENIED);
        }
        Ok(())
    }

    /// Pure dead-state check for a row's main task, trampoline, and workers.
    #[allow(clippy::too_many_arguments)]
    pub fn check_dead_state(
        &self,
        main_matches: bool,
        main_id: u32,
        main_exited: bool,
        main_phase_dead: bool,
        main_unowned: bool,
        tramp_matches: bool,
        tramp_idle: bool,
        workers_dead: bool,
    ) -> Result<(), u64> {
        if !main_matches || main_id != self.task {
            return Err(DENIED);
        }
        if !main_exited {
            return Err(LIVE);
        }
        if !main_phase_dead || !main_unowned {
            return Err(RETRY);
        }
        if !tramp_matches {
            return Err(DENIED);
        }
        if !tramp_idle || !workers_dead {
            return Err(RETRY);
        }
        Ok(())
    }

    /// Transactional disk-program load: copies boot stack pages, maps arena segments,
    /// fills bytes/relocations, scans executable pages, and maps the initial stack.
    /// Rolls back all newly allocated frames on any failure.
    #[allow(clippy::too_many_arguments)]
    pub fn load_program_transaction(
        &mut self,
        segments: &[(u64, u64, u64, bool, bool)],
        requested_stack: u64,
        mut alloc_seg_page: impl FnMut(u64, bool) -> Option<(u64, u64)>,
        mut alloc_stack_page: impl FnMut(u64) -> Option<(u64, u64)>,
        mut give_frame: impl FnMut(u64),
        mut fill_image: impl FnMut(&[u64]) -> Result<(), &'static str>,
        mut scan_code: impl FnMut(&[u64], usize) -> Result<(), &'static str>,
    ) -> Result<(usize, usize, u64), &'static str> {
        let stack = self.copy_boot_stack_pages().map_err(|_| "stack_top")?;
        let rollback = |row: &mut Self, count: usize, give: &mut dyn FnMut(u64)| {
            for page in &row.pages[stack..count] {
                give(O::expected(page) & PHYSICAL_MASK);
            }
            row.count = 0;
        };
        let (count, image_pages) = match self.map_arena_segments(stack, segments, &mut alloc_seg_page) {
            Ok(res) => res,
            Err(count) => {
                rollback(self, count, &mut give_frame);
                return Err("no_memory");
            }
        };
        let frames = self.build_frame_map(stack, count, image_pages);
        if let Err(why) = fill_image(&frames) {
            rollback(self, count, &mut give_frame);
            return Err(why);
        }
        if let Err(why) = scan_code(&frames, image_pages) {
            rollback(self, count, &mut give_frame);
            return Err(why);
        }
        match self.plan_and_map_initial_stack(count, image_pages, requested_stack, &mut alloc_stack_page) {
            Ok(res) => Ok(res),
            Err((count, why)) => {
                rollback(self, count, &mut give_frame);
                Err(why)
            }
        }
    }

    /// All-or-none heap growth transaction: verifies every target leaf is empty, reserves
    /// all frames (returning partial frames on exhaustion), and commits the manifest.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_and_commit_grow<const MAX: usize>(
        &mut self,
        plan: GrowPlan,
        codes: GrowCodes,
        mut read_leaf: impl FnMut(u64) -> Option<(u64, u64)>,
        mut take_frame: impl FnMut() -> Option<u64>,
        mut give_frame: impl FnMut(u64),
        on_page: impl FnMut(P),
    ) -> Result<bool, u64> {
        let mut leaves = [0u64; MAX];
        for (i, index) in (plan.first..plan.first + plan.want).enumerate() {
            let (leaf, val) = read_leaf(self.arena + (index * 4096) as u64).ok_or(codes.full)?;
            if val != 0 {
                return Err(codes.denied);
            }
            leaves[i] = leaf;
        }
        let mut frames = [0u64; MAX];
        for i in 0..plan.want {
            match take_frame() {
                Some(f) => frames[i] = f,
                None => {
                    for &f in &frames[..i] {
                        give_frame(f);
                    }
                    return Err(codes.full);
                }
            }
        }
        Ok(self.commit_grow(plan.first, &leaves[..plan.want], &frames[..plan.want], on_page))
    }

    /// Validate a rebirth start preconditions and return the next generation number.
    pub fn validate_rebirth_begin(
        &self,
        dead_res: Result<(), u64>,
        bsp_shootdown_ok: bool,
    ) -> Result<u32, u64> {
        if !self.retired || self.acked != REQUIRED {
            return Err(RETRY);
        }
        dead_res?;
        if !bsp_shootdown_ok {
            return Err(DENIED);
        }
        self.generation.checked_add(1).ok_or(DENIED)
    }

    /// Validate `force_end` authorization; returns `Ok(true)` if the row must be force-ended.
    pub fn validate_force_end(&self, caller: u32) -> Result<bool, u64> {
        if caller != self.coordinator || !self.reusable {
            return Err(DENIED);
        }
        Ok(!(self.forced || self.retired || self.rebirthing))
    }

    /// Validate `ack(task)` and record `ack_bit`; returns `Ok(true)` if newly acknowledged.
    pub fn validate_and_record_ack(
        &mut self,
        task: u64,
        dead_check: impl FnOnce() -> Result<(), u64>,
        ack_bit: u8,
    ) -> Result<bool, u64> {
        if task != self.task as u64 {
            return Err(DENIED);
        }
        if !self.rebirthing {
            dead_check()?;
        }
        Ok(self.record_ack(ack_bit))
    }

    /// Validate liveness and register `holder` as a watcher on the current run.
    pub fn validate_and_register_watch(
        &mut self,
        holder: u32,
        main_non_null: bool,
        main_id: u32,
        main_exited: bool,
    ) -> Result<u32, u64> {
        if self.retired || self.rebirthing || self.forced || !main_non_null || main_id != self.task || main_exited {
            return Err(DENIED);
        }
        self.register_watch(holder)
    }

    /// Reserve a loan slot, check its leaf is clear, write the loan PTE, and record the loan.
    #[allow(clippy::too_many_arguments)]
    pub fn lend_page(
        &mut self,
        lender: u32,
        restarts: u32,
        frame: u64,
        write: bool,
        mut read_leaf: impl FnMut(u64) -> Option<(u64, u64)>,
        mut write_leaf: impl FnMut(u64, u64),
    ) -> Result<u64, u64> {
        let (at, va) = self.reserve_loan_slot()?;
        let (leaf, val) = read_leaf(va).ok_or(DENIED)?;
        if val != 0 {
            return Err(DENIED);
        }
        let pte = frame | 5 | ((write as u64) << 1) | ((self.pkey as u64) << 59) | NX;
        write_leaf(leaf, pte);
        self.commit_loan(at, lender, restarts);
        Ok(va)
    }

    /// Classify what `retire` is still waiting for and track once-per-reason logging.
    /// Returns `Ok(None)` when ready to retire, or `Ok(Some((why, status, changed)))`.
    pub fn retire_wait_state(
        &mut self,
        dead_res: Result<(), u64>,
        cleanup_complete: impl FnOnce() -> Result<bool, u64>,
    ) -> Result<Option<(u8, u64, bool)>, u64> {
        let waits = match dead_res {
            Err(e) => Some((3, e)),
            Ok(()) => {
                if self.acked != REQUIRED {
                    Some((1, RETRY))
                } else if !cleanup_complete()? {
                    Some((2, RETRY))
                } else {
                    None
                }
            }
        };
        if let Some((why, status)) = waits {
            let changed = self.waits != why;
            if changed {
                self.waits = why;
            }
            return Ok(Some((why, status, changed)));
        }
        Ok(None)
    }

    /// Validate a `denim_in` leaf and manifest entry against `marker`, returning the manifest index.
    pub fn validate_denim_in(
        &self,
        va: u64,
        marker: u64,
        read_leaf: impl FnOnce(&P) -> u64,
    ) -> Result<(usize, u64), u64> {
        let at = self.heap_index(va)?;
        let leaf = read_leaf(&self.pages[at]);
        if leaf != marker || O::expected(&self.pages[at]) != leaf {
            return Err(DENIED);
        }
        Ok((at, leaf))
    }

    /// Snapshot the BOOT manifest into `boot_pages` for a reusable program row.
    pub fn snapshot_boot_manifest(&mut self, pristine: u64, entry: u64, stack_top: u64) {
        self.pristine = pristine;
        self.reusable = true;
        self.entry = entry;
        self.stack_top = stack_top;
        assert!(self.count <= self.boot_pages.len(), "PROGRAM_BOOT_MANIFEST");
        self.boot_pages[..self.count].copy_from_slice(&self.pages[..self.count]);
        self.boot_count = self.count;
        self.image_pages = 0;
        self.grown = 0;
        self.out = 0;
    }

    /// Record the arena bounds reserved for a reusable program row.
    pub fn set_arena(&mut self, arena: u64, total_pages: usize) {
        self.arena = arena;
        self.arena_pages = total_pages.saturating_sub(LOANS);
    }

    /// Build the 5-word reply for `status(kind)`.
    pub fn status_reply(
        &self,
        kind: u64,
        dead_check: impl FnOnce() -> Result<(), u64>,
    ) -> Result<[u64; 5], u64> {
        if kind == 1 {
            return Ok([
                0,
                self.target as u64,
                self.task as u64,
                self.surface,
                self.coordinator as u64,
            ]);
        }
        if kind != 0 {
            return Err(INVALID);
        }
        dead_check()?;
        Ok([
            0,
            self.target as u64,
            self.task as u64,
            REQUIRED as u64,
            self.acked as u64,
        ])
    }

    /// Build the 5-word reply for `activation(...)`.
    pub fn activation_reply(&self, state: u64, source_pinned_flag: u64) -> [u64; 5] {
        [
            0,
            self.target as u64,
            self.task as u64,
            self.surface,
            state | source_pinned_flag,
        ]
    }

    /// Copy the BOOT stack pages into the start of the manifest before loading a disk image.
    pub fn copy_boot_stack_pages(&mut self) -> Result<usize, u64> {
        let stack_low = self.stack_top.checked_sub(65536).ok_or(DENIED)?;
        let mut count = 0;
        for i in 0..self.boot_count {
            let page = self.boot_pages[i];
            if O::va(&page) >= stack_low && O::va(&page) < self.stack_top {
                self.put(count, page);
                count += 1;
            }
        }
        Ok(count)
    }

    /// Populate manifest entries for parsed ELF segments `(window, memory, file, writable, executable)`.
    /// On failure, returns `Err(count_so_far)` so the caller can return allocated frames.
    pub fn map_arena_segments(
        &mut self,
        start_count: usize,
        segments: &[(u64, u64, u64, bool, bool)],
        mut alloc_page: impl FnMut(u64, bool) -> Option<(u64, u64)>,
    ) -> Result<(usize, usize), usize> {
        let mut count = start_count;
        let mut image_pages = 0usize;
        for &(window, memory, file, writable, executable) in segments {
            let first = window / 4096;
            let last = (window + memory - 1) / 4096;
            for index in first..=last {
                let va = self.arena + index * 4096;
                // A page the file fills completely is overwritten below: no need to zero it first.
                let full = index * 4096 >= window && (index + 1) * 4096 <= window + file;
                let Some((leaf, frame)) = alloc_page(va, full) else {
                    return Err(count);
                };
                let flags = arena_page_flags(frame, self.pkey, writable, executable);
                self.put(count, O::from_parts(va, leaf, flags));
                count += 1;
            }
            image_pages = image_pages.max(last as usize + 1);
        }
        Ok((count, image_pages))
    }

    /// Build the arena page-index -> physical-frame table for `image::fill` and code scanning.
    pub fn build_frame_map(&self, stack: usize, count: usize, image_pages: usize) -> Vec<u64> {
        let mut frames = vec![0u64; image_pages];
        for page in &self.pages[stack..count] {
            frames[((O::va(page) - self.arena) / 4096) as usize] = O::expected(page) & PHYSICAL_MASK;
        }
        frames
    }

    /// Validate stack room against the arena, map the initial `STACK_COMMIT` pages, and
    /// finalize the manifest counts. Returns `Ok((count, stack_pages, rsp))` or `Err((count, why))`.
    pub fn plan_and_map_initial_stack(
        &mut self,
        mut count: usize,
        image_pages: usize,
        requested_stack: u64,
        mut alloc_page: impl FnMut(u64) -> Option<(u64, u64)>,
    ) -> Result<(usize, usize, u64), (usize, &'static str)> {
        let stack_pages = (if requested_stack == 0 {
            STACK_DEFAULT
        } else {
            requested_stack.min(STACK_MAX)
        })
        .div_ceil(4096) as usize;
        if image_pages + stack_pages + 1 > self.arena_pages {
            return Err((count, "stack_room"));
        }
        self.stack = Vec::new();
        for index in self.arena_pages - stack_pages.min(STACK_COMMIT)..self.arena_pages {
            let va = self.arena + (index * 4096) as u64;
            let Some((leaf, frame)) = alloc_page(va) else {
                return Err((count, "no_memory"));
            };
            let flags = frame | 7 | ((self.pkey as u64) << 59) | NX;
            self.put(count, O::from_parts(va, leaf, flags));
            count += 1;
        }
        let rsp = self.arena + (self.arena_pages * 4096) as u64 - 16 + (self.stack_top & 15);
        self.count = count;
        self.image_pages = image_pages;
        self.grown = 0;
        self.out = 0;
        self.stack_pages = stack_pages;
        Ok((count, stack_pages, rsp))
    }

    /// Validate a heap `grow(want)` request against the arena's guard page and stack.
    pub fn validate_grow(&self, want: u64, max_per_call: u64, codes: GrowCodes) -> Result<GrowPlan, u64> {
        if want > max_per_call {
            return Err(codes.invalid);
        }
        if !self.is_live_flags() {
            return Err(codes.denied);
        }
        let base = self.heap_base();
        let first = self.image_pages + self.grown;
        let want = want as usize;
        if want != 0 && first + want + 1 + self.stack_pages > self.arena_pages {
            return Err(codes.full);
        }
        Ok(GrowPlan { base, first, want })
    }

    /// Commit newly allocated heap pages into the manifest and update `grown`.
    /// Returns `true` if a 64 MiB milestone or low-window threshold was crossed.
    pub fn commit_grow(
        &mut self,
        first: usize,
        leaves: &[u64],
        frames: &[u64],
        mut on_page: impl FnMut(P),
    ) -> bool {
        let want = frames.len();
        self.pages.reserve(want);
        for (i, index) in (first..first + want).enumerate() {
            let page = O::from_parts(
                self.arena + (index * 4096) as u64,
                leaves[i],
                frames[i] | 7 | ((self.pkey as u64) << 59) | NX,
            );
            let at = self.count;
            self.put(at, page);
            self.count += 1;
            on_page(page);
        }
        self.grown += want;
        (self.grown - want) >> 14 != self.grown >> 14
            || self.grown == want
            || first + want + self.stack_pages + 4096 >= self.arena_pages
    }

    /// Validate a heap range `[va, va + pages * 4096)` for a VM loan and return its manifest slice bounds.
    pub fn validate_heap_loan_range(&self, va: u64, pages: usize, denied: u64) -> Result<usize, u64> {
        let heap = self.heap_base();
        let first = (va.checked_sub(heap).ok_or(denied)? / 4096) as usize;
        if va & 0xFFF != 0 || first.checked_add(pages).map_or(true, |end| end > self.grown) {
            return Err(denied);
        }
        let at = self.count - self.grown + first;
        for (i, p) in self.pages[at..at + pages].iter().enumerate() {
            if O::va(p) != va + (i * 4096) as u64 {
                return Err(denied);
            }
        }
        Ok(at)
    }

    /// Classify a fault address against the run's stack and guard page.
    pub fn classify_stack_fault(&self, va: u64) -> StackFault {
        let va = va & !0xFFF;
        let top = self.arena + (self.arena_pages * 4096) as u64;
        let low = top - (self.stack_pages * 4096) as u64;
        if va == low - 4096 {
            StackFault::GuardOverflow
        } else if va < low || va >= top {
            StackFault::OutOfRange
        } else {
            StackFault::Commit(va)
        }
    }

    /// Record a newly committed demand-stack page in `self.stack`.
    pub fn push_stack_page(&mut self, va: u64, leaf: u64, frame: u64) -> P {
        let page = O::from_parts(va, leaf, frame | 7 | ((self.pkey as u64) << 59) | NX);
        self.stack.push(page);
        page
    }

    /// Validate a `code(SEAL | OPEN)` heap range and return `(at, want)`.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_code_range(
        &self,
        va: u64,
        want: u64,
        denied: u64,
        recall: u64,
    ) -> Result<(usize, usize), (u64, u64)> {
        let heap = self.heap_base();
        let first = va.checked_sub(heap).ok_or((denied, 0))? / 4096;
        let want = want as usize;
        if first as usize + want > self.grown {
            return Err((denied, 0));
        }
        let at = self.count - self.grown + first as usize;
        let pages = &self.pages[at..at + want];
        if pages
            .iter()
            .enumerate()
            .any(|(i, p)| O::va(p) != va + (i * 4096) as u64)
        {
            return Err((denied, 0));
        }
        if self.out > 0 {
            return Err((recall, 0));
        }
        Ok((at, want))
    }

    /// Find adjacent executable pages immediately below and above `[at..at+want)` for
    /// cross-page instruction boundary scanning during `code(SEAL)`.
    pub fn code_seal_neighbors(&self, at: usize, want: usize, va: u64) -> (Option<P>, Option<P>) {
        let heap_from = self.count - self.grown;
        let is_code = |p: &P| O::expected(p) & NX == 0;
        let first = at - heap_from;
        let below = if first == 0 {
            self.pages[..heap_from]
                .iter()
                .find(|p| O::va(p) == va - 4096)
        } else {
            self.pages.get(at - 1)
        }
        .copied()
        .filter(is_code);
        let above = self.pages[..self.count]
            .get(at + want)
            .copied()
            .filter(|p| is_code(p) && O::va(p) == va + (want * 4096) as u64);
        (below, above)
    }

    /// Update `expected` flags for `[at..at+want)` and invoke `update_leaf` for each page.
    pub fn apply_code_flags(
        &mut self,
        at: usize,
        want: usize,
        seal: bool,
        mut update_leaf: impl FnMut(&P, bool),
    ) {
        for i in at..at + want {
            let page = &mut self.pages[i];
            let updated = code_flags_update(O::expected(page), seal);
            O::set_expected(page, updated);
            update_leaf(page, seal);
        }
    }

    /// Restore the BOOT manifest into `self.pages` for a non-disk rebirth.
    pub fn restore_boot_manifest(&mut self) -> usize {
        let count = self.boot_count;
        self.pages.clear();
        self.pages.extend_from_slice(&self.boot_pages[..count]);
        self.count = count;
        self.image_pages = 0;
        self.grown = 0;
        self.out = 0;
        count
    }

    /// Transition row bookkeeping into the `rebirthing` phase for a fresh run.
    pub fn begin_rebirth_state(&mut self, task: u32, generation: u32) {
        self.generation = generation;
        self.task = task;
        self.acked = 0;
        self.hinted = 0;
        self.kicked = false;
        self.waits = 0;
        self.retired = false;
        self.rebirthing = true;
        self.forced = false;
    }

    /// Complete the `rebirthing` phase once all holders have acknowledged.
    pub fn finish_rebirth_state(&mut self) {
        self.rebirthing = false;
        self.acked = 0;
    }

    /// Whether this row has compressed pages out in Denim and must be ended on Denim reset.
    pub fn is_denim_lost_candidate(&self) -> bool {
        self.ready && self.reusable && self.out > 0 && !self.forced && !self.retired && !self.rebirthing
    }

    /// Record a service ACK bit; returns `true` if the bit was newly set.
    pub fn record_ack(&mut self, ack_bit: u8) -> bool {
        let old = self.acked;
        self.acked |= ack_bit;
        self.acked != old
    }

    /// Register `holder` as a watcher on the current live run.
    pub fn register_watch(&mut self, holder: u32) -> Result<u32, u64> {
        if let Some(w) = self.watch.iter().find(|w| w.holder == holder) {
            return if w.task == self.task {
                Ok(self.task)
            } else {
                Err(RETRY)
            };
        }
        *self
            .watch
            .iter_mut()
            .find(|w| w.holder == 0)
            .ok_or(DENIED)? = Watch {
            holder,
            task: self.task,
            ..Watch::NONE
        };
        Ok(self.task)
    }

    /// Remove `holder`'s watch on `task` once that run has ended.
    pub fn remove_watch(&mut self, holder: u32, task: u64, is_ended: bool) -> u64 {
        let Some(at) = self
            .watch
            .iter()
            .position(|w| w.holder == holder && w.task as u64 == task)
        else {
            return 0;
        };
        if !is_ended {
            return LIVE;
        }
        self.watch[at] = Watch::NONE;
        0
    }

    /// Validate that `holder` is watching the current live run and may lend a page.
    pub fn can_lend(&self, holder: u32) -> bool {
        self.arena != 0
            && !self.retired
            && !self.rebirthing
            && !self.forced
            && self
                .watch
                .iter()
                .any(|w| w.holder == holder && w.task == self.task)
    }

    /// Find a free loan slot and its virtual address in the row's loan span.
    pub fn reserve_loan_slot(&self) -> Result<(usize, u64), u64> {
        let at = self.loans.iter().position(|l| l.lender == 0).ok_or(DENIED)?;
        Ok((at, self.loan_va(at)))
    }

    /// Record a completed loan in slot `at`.
    pub fn commit_loan(&mut self, at: usize, lender: u32, restarts: u32) {
        self.loans[at] = Lent { lender, restarts };
    }

    /// Validate a lender's `take_back(va)` request. Returns `Ok(Some(slot))` to revoke,
    /// `Ok(None)` if the slot is already empty, or `Err(INVALID | DENIED)`.
    pub fn validate_take_back(&self, holder: u32, va: u64) -> Result<Option<usize>, u64> {
        let base = self.loan_va(0);
        let at = (va.wrapping_sub(base) / 4096) as usize;
        if self.arena == 0 || va & 0xFFF != 0 || va < base || at >= LOANS {
            return Err(INVALID);
        }
        if self.loans[at].lender == 0 {
            return Ok(None);
        }
        if self.loans[at].lender != holder {
            return Err(DENIED);
        }
        Ok(Some(at))
    }

    /// Clear every loan matching `which` and return the list of VAs to unmap and shoot down.
    pub fn take_ended_loans(&mut self, mut which: impl FnMut(&Lent, usize) -> bool) -> ([u64; LOANS], usize) {
        let mut ended = [0u64; LOANS];
        let mut count = 0;
        for at in 0..LOANS {
            if self.loans[at].lender == 0 || !which(&self.loans[at], at) {
                continue;
            }
            let va = self.loan_va(at);
            self.loans[at] = Lent::NONE;
            ended[count] = va;
            count += 1;
        }
        (ended, count)
    }

    /// Step watcher notifications for an ended run with doubling backoff.
    /// Returns whether any watcher is still in its initial fast-poll window (`tries < 4`).
    pub fn step_watchers(
        &mut self,
        now: u64,
        mut is_gone: impl FnMut(u32) -> bool,
        mut is_ended: impl FnMut(&Self, u32) -> bool,
        mut on_gone_holder: impl FnMut(&mut Self, u32),
        mut on_notify: impl FnMut(u32, u32, u32) -> bool,
    ) -> bool {
        let mut busy = false;
        for at in 0..self.watch.len() {
            let w = self.watch[at];
            if w.holder == 0 {
                continue;
            }
            if is_gone(w.holder) {
                self.watch[at] = Watch::NONE;
                on_gone_holder(self, w.holder);
                continue;
            }
            if !is_ended(self, w.task) {
                continue;
            }
            busy |= w.tries < 4;
            if w.sent && now.wrapping_sub(w.last) < gap(w.tries) {
                continue;
            }
            if on_notify(w.holder, self.target, w.task) {
                self.watch[at] = Watch {
                    last: now,
                    sent: true,
                    tries: if w.sent { w.tries.saturating_add(1) } else { 0 },
                    ..w
                };
            }
        }
        busy
    }

    /// Mark a gone service as implicitly acknowledged; returns `true` if newly marked.
    pub fn mark_gone_service(&mut self, recipient: usize, is_gone: bool) -> bool {
        if !is_gone {
            return false;
        }
        let bit = 1u8 << recipient;
        if self.acked & bit != 0 {
            return false;
        }
        self.acked |= bit;
        true
    }

    /// Step rebirth notifications for a row in `rebirthing` state.
    pub fn step_rebirth_hints(
        &mut self,
        now: u64,
        mut is_gone: impl FnMut(u32) -> bool,
        mut on_gone: impl FnMut(u32, u32, u32, u8, u8),
        mut notify_coordinator: impl FnMut(u32, u32, u32) -> bool,
        mut notify_service: impl FnMut(u32, u32, u32) -> bool,
    ) {
        if self.acked == REQUIRED && self.hinted & 32 == 0 {
            if notify_coordinator(self.coordinator, self.target, self.task) {
                self.hinted |= 32;
            }
            return;
        }
        for recipient in 0..5 {
            let bit = 1u8 << recipient;
            if self.acked & bit == 0 && self.mark_gone_service(recipient, is_gone(self.services[recipient])) {
                on_gone(self.target, self.task, self.services[recipient], bit, self.acked);
            }
            if self.acked & bit != 0
                || (self.hinted & bit != 0 && now.wrapping_sub(self.last_hint[recipient]) < gap(self.tries[recipient]))
            {
                continue;
            }
            if notify_service(self.services[recipient], self.target, self.task) {
                self.tries[recipient] = if self.hinted & bit != 0 {
                    self.tries[recipient].saturating_add(1)
                } else {
                    0
                };
                self.hinted |= bit;
                self.last_hint[recipient] = now;
            }
        }
    }

    /// Step exit notifications for a dead, unretired row across the 5 services + pager.
    pub fn step_exit_hints(
        &mut self,
        now: u64,
        mut is_gone: impl FnMut(u32) -> bool,
        mut on_gone: impl FnMut(u32, u32, u32, u8, u8),
        mut notify_holder: impl FnMut(u32, u32, u32, u8, u8) -> bool,
    ) {
        for recipient in 0..6 {
            let bit = 1u8 << recipient;
            if recipient < 5
                && self.acked & bit == 0
                && self.mark_gone_service(recipient, is_gone(self.services[recipient]))
            {
                on_gone(self.target, self.task, self.services[recipient], bit, self.acked);
            }
            if recipient < 5 && self.acked & bit != 0 {
                continue;
            }
            if self.hinted & bit != 0
                && now.wrapping_sub(self.last_hint[recipient]) < gap(self.tries[recipient])
            {
                continue;
            }
            let holder = if recipient == 5 {
                self.pager
            } else {
                self.services[recipient]
            };
            let next_tries = if self.hinted & bit != 0 {
                self.tries[recipient].saturating_add(1)
            } else {
                0
            };
            if notify_holder(holder, self.target, self.task, next_tries, self.acked) {
                self.tries[recipient] = next_tries;
                self.hinted |= bit;
                self.last_hint[recipient] = now;
            }
        }
    }

    /// Build the 4-word reply for `retire`.
    pub fn retire_reply(&self, reusable: bool) -> [u64; 4] {
        [
            0,
            self.pool,
            if reusable { 0 } else { self.count as u64 * 4096 },
            self.task as u64,
        ]
    }

    /// Reclaim a reusable row's manifest and stack frames on retirement, releasing heap capacity.
    pub fn reclaim_reusable_manifest(
        &mut self,
        mut is_out: impl FnMut(u64) -> bool,
        mut give_arena_frame: impl FnMut(u64),
        mut zero_boot_frame: impl FnMut(u64),
    ) {
        for i in 0..self.count {
            let va = O::va(&self.pages[i]);
            let expected = O::expected(&self.pages[i]);
            let frame = expected & PHYSICAL_MASK;
            // A page Denim held has no frame here: it went back when the page went out.
            if is_out(expected) {
                continue;
            }
            if self.in_arena(va) {
                give_arena_frame(frame);
            } else {
                zero_boot_frame(frame);
            }
        }
        for page in core::mem::take(&mut self.stack) {
            give_arena_frame(O::expected(&page) & PHYSICAL_MASK);
        }
        self.count = 0;
        self.out = 0;
        // Release the manifest's capacity too: a large run must not pin its heap after it ends.
        self.pages = Vec::new();
    }

    /// Scan up to 64 heap pages from `first`, collecting `seen` (accessed) and `held` bitmasks.
    pub fn denim_scan_window(
        &self,
        first: u64,
        mut fetch_and_clear_accessed: impl FnMut(&P) -> u64,
        mut is_out: impl FnMut(u64) -> bool,
        mut is_heap_data: impl FnMut(u64, u8) -> bool,
    ) -> Result<[u64; 5], u64> {
        let first = usize::try_from(first).map_err(|_| INVALID)?;
        if first >= self.grown {
            return Err(INVALID);
        }
        let from = self.count - self.grown + first;
        let (mut seen, mut held) = (0u64, 0u64);
        for (bit, page) in self.pages[from..self.count].iter().take(64).enumerate() {
            let v = fetch_and_clear_accessed(page);
            if is_out(v) {
                continue;
            }
            if is_heap_data(v, self.pkey) {
                held |= 1 << bit;
            }
            if v & 0x20 != 0 {
                seen |= 1 << bit;
            }
        }
        Ok([
            0,
            seen,
            held,
            self.grown as u64 | ((self.task as u64) << 32),
            self.heap_base(),
        ])
    }
}

/// Find the index of the ready app row for `target`.
pub fn find_ready_index<P, I, O>(
    apps: &[impl core::ops::Deref<Target = AppRow<P, I, O>>],
    target: u32,
) -> Option<usize> {
    apps.iter().position(|a| a.ready && a.target == target)
}

/// Find the ready indices of `(predecessor, successor)` for activation.
pub fn find_ready_pair<P, I, O>(
    apps: &[impl core::ops::Deref<Target = AppRow<P, I, O>>],
    predecessor: u32,
    successor: u32,
) -> Result<(usize, usize), u64> {
    let oi = find_ready_index(apps, predecessor).ok_or(DENIED)?;
    let ni = find_ready_index(apps, successor).ok_or(DENIED)?;
    Ok((oi, ni))
}

/// Count pages currently compressed out in Denim for `target` (or all rows if `target == 0`).
pub fn packed_pages_for<P, I, O>(
    apps: &[impl core::ops::Deref<Target = AppRow<P, I, O>>],
    target: u32,
) -> u64 {
    apps.iter()
        .filter(|a| a.ready && (target == 0 || a.target == target) && !a.retired)
        .map(|a| a.out as u64)
        .sum()
}

#[cfg(test)]
#[path = "../tests/unit/app_quotas.rs"]
mod tests;
