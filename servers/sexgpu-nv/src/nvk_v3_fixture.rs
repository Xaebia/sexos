// SPDX-License-Identifier: GPL-3.0-only
//! NVK contract v3, first hardware steps: one program, one compute context
//! and one bind context, driven through the agreed request rings on the
//! channel that just ran the fixture add-one. The service appends its own
//! release (Nouveau gv100_fence words) after every sealed compute batch and
//! raises `completed` only from that release word.
//!
//! Step B (kernel GPU memory loan, PR 1169): MemPin takes the program's
//! kernel offer with `dma_lend::lend_self`; a BIND record maps the pinned
//! pages, SYSTEM_COHERENT, into a fixture bind window of the channel's VAS;
//! EXEC may then name the program's own pushbuffer there. When the program's
//! run ends with pins out, the service waits for its sealed work, unmaps,
//! invalidates the GPU TLB and gives every loan back.
//!
//! Fixture limits (not the contract's): EXEC only in the fixture push span or
//! the bind window, which sits in the fixture's 2 MiB table window (the
//! contract's usable range starts at 0x1_2000_0000 once programs get their
//! own VAS).
//!
//! Receipt lines: `[nvidia.nvk.v3] ...`.

use super::{
    vtd_guard::{check_events, GuardClock},
    Bar0,
};
use core::ops::Range;
use core::ptr::{addr_of, addr_of_mut};
use sex_gpu_nv::{
    compute_owned::V3FixtureChannel,
    nvk_queue::{push, Drain, Gpu, Op, Queues, Ranges, Rings},
    pramin, pte, rm::{self, Session}, tlb,
};
use sex_pdx::{
    dma_lend,
    nvidia_gpu::{ring_v3 as ring, v3},
    serial_record as log,
    PdxMessage,
};

const LABEL: &str = "[nvidia.nvk.v3]";
const MAX_CONTEXTS: usize = 3;
const MAIN_CTX: usize = 0;
const COPY_CTX: usize = 1;
const BIND_CTX: usize = 2;
/// WaitPoint holds its reply at most this long before WAIT_AGAIN.
const WAIT_BOUND_MS: u64 = 200;
/// A departed owner's sealed work gets this long before its pins go anyway.
const EXIT_DRAIN_MS: u64 = 1_000;

const PAGE: u64 = 4096;
const WINDOW: u64 = 1 << 21;
/// Fixture bind window: starts in the fixture's 2 MiB table window
/// (0x0060_0000), above its eight command pages. Every slot must read zero
/// before a bind writes it.
pub const BIND_VA: u64 = 0x0070_0000;
pub const BIND_PAGES: u64 = 512;
const BIND_END: u64 = BIND_VA + BIND_PAGES * PAGE;
const MAX_PINS: usize = 16;
const PENDING_POINTS: usize = 32;

use core::sync::atomic::{AtomicU64, Ordering};

/// Base of the pages grown from this service's arena (only arena pages can
/// be lent to a program): ring then status for each of the 3 context slots
/// (main, copy, bind). A restarted run adopts them.
static PAGES: AtomicU64 = AtomicU64::new(0);
const ARENA_PAGES: u64 = (MAX_CONTEXTS as u64) * 2;

fn context_slot(engines: u64) -> Option<usize> {
    if engines == v3::ENGINE_COMPUTE
        || engines == (v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE)
    {
        Some(MAIN_CTX)
    } else if engines == v3::ENGINE_COPY {
        Some(COPY_CTX)
    } else if engines == v3::ENGINE_BIND {
        Some(BIND_CTX)
    } else {
        None
    }
}

fn arena_pages() -> Result<u64, u64> {
    let base = PAGES.load(Ordering::Relaxed);
    if base != 0 { return Ok(base); }
    let held = sex_pdx::program_memory::grow(0)?;
    let memory = if held.pages >= ARENA_PAGES { held } else { sex_pdx::program_memory::grow(ARENA_PAGES - held.pages)? };
    PAGES.store(memory.base, Ordering::Relaxed);
    Ok(memory.base)
}

fn ring_page(k: usize) -> *mut ring::Ring {
    (PAGES.load(Ordering::Relaxed) + 2 * k as u64 * PAGE) as *mut ring::Ring
}
fn status_page(k: usize) -> *mut ring::Status {
    (PAGES.load(Ordering::Relaxed) + (2 * k as u64 + 1) * PAGE) as *mut ring::Status
}

/// Where the fixture VAS keeps its leaf tables (local VRAM) and its root.
pub(super) struct Tables {
    pub local: Range<u64>,
    pub root: u64,
}

impl Tables {
    /// The leaf entry for `va`: the table of its 2 MiB window, as the R535
    /// image lays them out (window index from VA 0, one page each).
    fn entry(&self, va: u64) -> Option<u64> {
        if va < BIND_VA || va >= BIND_END || va % PAGE != 0 { return None; }
        let table = self.local.start + (va / WINDOW) * PAGE;
        let at = table + (va % WINDOW) / PAGE * 8;
        (at + 8 <= self.local.end).then_some(at)
    }
}

#[derive(Clone, Copy)]
struct Context {
    token: u64,
    slot: usize,
    ring_va: u64,
    status_va: u64,
    is_bind: bool,
    completed: u64,
    /// In-flight (point, channel_release_payload) pairs for hardware contexts.
    /// The shared channel release word outlives contexts (x17 nvk-loan-run2),
    /// so every hardware seal allocates the next monotonic channel payload and
    /// maps each context's timeline points against it.
    pending: [(u64, u32); PENDING_POINTS],
    pending_len: usize,
}

impl Context {
    fn advance(&mut self, hw_word: u32) -> u64 {
        if self.is_bind {
            return self.completed;
        }
        let mut retired = 0;
        while retired < self.pending_len
            && hw_word.wrapping_sub(self.pending[retired].1) < (1u32 << 31)
        {
            self.completed = self.completed.max(self.pending[retired].0);
            retired += 1;
        }
        if retired > 0 {
            self.pending.copy_within(retired..self.pending_len, 0);
            self.pending_len -= retired;
        }
        self.completed
    }

    fn peek_completed(&self, hw_word: u32) -> u64 {
        if self.is_bind {
            return self.completed;
        }
        let mut done = self.completed;
        for &(point, payload) in &self.pending[..self.pending_len] {
            if hw_word.wrapping_sub(payload) < (1u32 << 31) {
                done = done.max(point);
            } else {
                break;
            }
        }
        done
    }

    fn payload_for(&self, point: u64) -> Option<u32> {
        self.pending[..self.pending_len]
            .iter()
            .find(|&&(p, _)| p >= point)
            .map(|&(_, payload)| payload)
    }
}

#[derive(Clone, Copy)]
struct Pin {
    caller: u32,
    object: u64,
    device_address: u64,
    pages: u64,
    bound: Option<(u64, u64)>,
}

pub(super) struct Service<'a> {
    channel: V3FixtureChannel<'a>,
    queues: Queues,
    epoch: u64,
    owner: Option<u32>,
    task: Option<u32>,
    contexts: [Option<Context>; MAX_CONTEXTS],
    next_ctx_id: u64,
    pins: [Option<Pin>; MAX_PINS],
    next_object: u64,
    tables: Tables,
    /// The last release payload staged on the channel, across every context.
    released: u32,
    /// Whether GA104 perf boost (`BOOST_TO_MAX | CUDA`) is currently asserted.
    boosted: bool,
}

#[derive(Clone, Copy)]
struct FixtureRings {
    slots: [Option<usize>; MAX_CONTEXTS],
}

impl FixtureRings {
    fn from_contexts(contexts: &[Option<Context>; MAX_CONTEXTS]) -> Self {
        Self { slots: core::array::from_fn(|k| contexts[k].map(|c| c.slot)) }
    }

    fn kind(&self, slot: usize) -> usize {
        self.slots.iter().position(|&s| s == Some(slot)).unwrap_or(0)
    }
}

impl Rings for FixtureRings {
    fn tail(&self, slot: usize) -> u32 {
        // SAFETY: the page is this service's; the program writes it through its loan.
        unsafe { addr_of!((*ring_page(self.kind(slot))).tail).read_volatile() }
    }

    fn copy(&self, slot: usize, index: u32) -> Option<Op> {
        let at = index as usize % ring::RECORDS;
        // SAFETY: one volatile copy; the record is checked only after it.
        let record = unsafe { addr_of!((*ring_page(self.kind(slot))).records[at]).read_volatile() };
        Some(match record.request()? {
            ring::Request::Exec { va, bytes, no_prefetch } => Op::Exec { va, bytes, no_prefetch },
            ring::Request::Bind { va, object, offset, bytes, kind } => Op::Bind { va, object, offset, bytes, kind },
            ring::Request::Unbind { va, bytes } => Op::Unbind { va, bytes },
            ring::Request::Sparse { va, bytes, on } => Op::Sparse { va, bytes, on },
            ring::Request::Wait { context, point } => Op::Wait { context, point },
            ring::Request::Seal { point } => Op::Seal { point },
        })
    }
}

/// Write `pages` leaf entries from `va` (None: clear them), then invalidate
/// the fixture VAS. A new entry needs its slot empty; on any refusal the
/// entries written so far are cleared again.
fn map_entries(
    bar0: &mut Bar0, clock: &mut GuardClock, tables: &Tables, va: u64, pages: u64,
    target: Option<(u64, Range<u64>)>,
) -> Result<(), &'static str> {
    let mut written = 0;
    let mut result = Ok(());
    for i in 0..pages {
        let Some(at) = tables.entry(va + i * PAGE) else { result = Err("outside_window"); break };
        let value = match &target {
            Some((first, owned)) => match pte::copy_leaf(pte::Aperture::CoherentSystem, owned.clone(), first + i * PAGE, pte::Access::ReadWrite) {
                Some(v) => v,
                None => { result = Err("leaf"); break }
            },
            None => 0,
        };
        // SAFETY: the fixture's own leaf table in local VRAM; this loop is the
        // only PRAMIN user while serving; a cleared entry's work has completed.
        match unsafe { pramin::replace_entry(bar0, tables.local.clone(), at, value) } {
            Ok(old) if target.is_some() && old != 0 => {
                // Put the foreign entry back untouched and refuse.
                let _ = unsafe { pramin::replace_entry(bar0, tables.local.clone(), at, old) };
                result = Err("slot_in_use");
                break;
            }
            Ok(_) => written += 1,
            Err(_) => { result = Err("pramin"); break }
        }
    }
    if result.is_err() && target.is_some() {
        for i in 0..written {
            if let Some(at) = tables.entry(va + i * PAGE) {
                let _ = unsafe { pramin::replace_entry(bar0, tables.local.clone(), at, 0) };
            }
        }
    }
    // SAFETY: the root is the live fixture VAS; table writes went through
    // PRAMIN reads-back above; nothing else uses the invalidate registers here.
    let flushed = unsafe { tlb::invalidate_new(bar0, clock, tables.root, tlb::Aperture::LocalVram) };
    result?;
    flushed.map_err(|_| "tlb")
}

struct FixtureGpu<'s, 'a> {
    channel: &'s mut V3FixtureChannel<'a>,
    bar0: &'s mut Bar0,
    clock: &'s mut GuardClock,
    tables: &'s Tables,
    pins: &'s mut [Option<Pin>; MAX_PINS],
    contexts: &'s mut [Option<Context>; MAX_CONTEXTS],
    released: &'s mut u32,
    published: bool,
}

impl FixtureGpu<'_, '_> {
    fn pin(&mut self, object: u64) -> Option<&mut Pin> {
        self.pins.iter_mut().flatten().find(|p| p.object == object)
    }

    fn ctx(&self, slot: usize) -> Option<&Context> {
        self.contexts.iter().flatten().find(|c| c.slot == slot)
    }

    fn ctx_mut(&mut self, slot: usize) -> Option<&mut Context> {
        self.contexts.iter_mut().flatten().find(|c| c.slot == slot)
    }
}

impl Gpu for FixtureGpu<'_, '_> {
    fn exec(&mut self, _: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()> {
        let entry = push::exec_entry(va, bytes, no_prefetch).ok_or(())?;
        self.channel.stage_entry(self.bar0, entry).map_err(|_| ())
    }

    fn acquire(&mut self, _slot: usize, waited: usize, point: u64) -> Result<(), ()> {
        let hw = self.channel.release_word();
        let Some(w) = self.ctx_mut(waited) else { return Err(()) };
        if w.advance(hw) >= point {
            return Ok(());
        }
        if w.is_bind {
            return Err(());
        }
        let payload = w.payload_for(point).ok_or(())?;
        let words = push::acquire(self.channel.release_va(), u64::from(payload)).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())
    }

    fn release(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let hw = self.channel.release_word();
        {
            let ctx = self.ctx_mut(slot).ok_or(())?;
            if ctx.is_bind { return Err(()); }
            ctx.advance(hw);
            if ctx.pending_len >= PENDING_POINTS { return Err(()); }
        }
        let payload = self.released.wrapping_add(1);
        let words = push::release(self.channel.release_va(), u64::from(payload)).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        // SAFETY: every staged entry names the fixture's own mapped pages or
        // a bound pin, whose entries stay until its work has completed.
        unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
        *self.released = payload;
        if let Some(ctx) = self.ctx_mut(slot) {
            ctx.pending[ctx.pending_len] = (point, payload);
            ctx.pending_len += 1;
        }
        self.published = true;
        Ok(())
    }

    /// Bind contexts: their table writes are done when the record ran.
    fn release_now(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let ctx = self.ctx_mut(slot).ok_or(())?;
        if !ctx.is_bind { return Err(()); }
        ctx.completed = point;
        Ok(())
    }

    fn completed(&self, slot: usize) -> u64 {
        let hw = self.channel.release_word();
        self.ctx(slot).map_or(0, |c| c.peek_completed(hw))
    }

    fn object_bytes(&self, object: u64) -> Option<u64> {
        self.pins.iter().flatten().find(|p| p.object == object).map(|p| p.pages * PAGE)
    }

    fn bind(&mut self, va: u64, object: u64, offset: u64, bytes: u64, kind: u32) -> Result<(), ()> {
        if kind != 0 || va < BIND_VA || va + bytes > BIND_END { return Err(()); }
        let pin = *self.pin(object).ok_or(())?;
        if pin.bound.is_some() { return Err(()); }
        let owned = pin.device_address..pin.device_address + pin.pages * PAGE;
        let result = map_entries(self.bar0, self.clock, self.tables, va, bytes / PAGE,
            Some((pin.device_address + offset, owned)));
        log!("{} phase=bind object={} va={:#x} bytes={:#x} device={:#x} result={:?}",
            LABEL, object, va, bytes, pin.device_address + offset, result);
        result.map_err(|_| ())?;
        if let Some(p) = self.pin(object) { p.bound = Some((va, bytes)); }
        Ok(())
    }

    fn unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        let Some(p) = self.pins.iter_mut().flatten().find(|p| p.bound == Some((va, bytes))) else { return Err(()) };
        p.bound = None;
        let result = map_entries(self.bar0, self.clock, self.tables, va, bytes / PAGE, None);
        log!("{} phase=unbind va={:#x} bytes={:#x} result={:?}", LABEL, va, bytes, result);
        result.map_err(|_| ())
    }

    fn sparse(&mut self, _: u64, _: u64, _: bool) -> Result<(), ()> { Err(()) }
}

impl<'a> Service<'a> {
    pub(super) fn new(channel: V3FixtureChannel<'a>, epoch: u64, tables: Tables) -> Self {
        let (start, end) = channel.exec_span();
        log!("{} phase=ready epoch={} exec={:#x}..{:#x} bind={:#x}..{:#x} release_va={:#x} put={} tables={:#x}..{:#x} root={:#x} large_window={}",
            LABEL, epoch, start, end, BIND_VA, BIND_END, channel.release_va(), channel.put(),
            tables.local.start, tables.local.end, tables.root, dma_lend::LARGE_PDS.contains(&sex_pdx::nvidia_gpu::GPU_PD) as u8);
        Self {
            // The fixture names its two EXEC places in the two range slots.
            queues: Queues::new(Ranges { usable: (start, end), replay: (BIND_VA, BIND_END) }),
            channel, epoch, owner: None, task: None, contexts: [None; MAX_CONTEXTS],
            next_ctx_id: 1,
            pins: [None; MAX_PINS], next_object: 1, tables,
            released: 0,
            boosted: false,
        }
    }

    fn slot(&self, k: usize) -> Option<usize> { self.contexts[k].map(|c| c.slot) }

    fn completed(&self, k: usize) -> u64 {
        let hw = self.channel.release_word();
        self.contexts[k].map_or(0, |c| c.peek_completed(hw))
    }

    fn advance_completed(&mut self) {
        let hw = self.channel.release_word();
        for c in self.contexts.iter_mut().flatten() {
            c.advance(hw);
        }
    }

    fn publish_status(&self) {
        for k in 0..MAX_CONTEXTS {
            let Some(c) = &self.contexts[k] else { continue };
            let s = status_page(k);
            // SAFETY: the status page is written only here; the program's alias is read-only.
            unsafe {
                addr_of_mut!((*s).head).write_volatile(self.queues.head(c.slot).unwrap_or(0));
                addr_of_mut!((*s).completed).write_volatile(self.completed(k));
                addr_of_mut!((*s).lost).write_volatile(self.queues.lost(c.slot).unwrap_or(0));
                addr_of_mut!((*s).awake).write_volatile(0);
            }
        }
    }

    fn context_for(&self, m: &PdxMessage, token: u64) -> Option<(usize, Context)> {
        if self.owner != Some(m.caller_pd) { return None; }
        (0..MAX_CONTEXTS).find_map(|k| self.contexts[k].filter(|c| c.token == token).map(|c| (k, c)))
    }

    fn ensure_watch(&mut self, caller: u32) -> Result<(), u64> {
        if self.task.is_none() {
            self.task = Some(sex_pdx::app_lifecycle::watch(caller)?);
        }
        Ok(())
    }

    /// One v3 call. The caller is the PDX envelope's sender.
    pub(super) fn handle(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, m: PdxMessage,
    ) -> u64 {
        let call = match v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] }) {
            Ok(call) => call,
            Err(error) => return error,
        };
        let mine = |epoch: u64| self.owner == Some(m.caller_pd) && epoch == self.epoch;
        match call {
            v3::Call::Open => match self.owner {
                None => { self.owner = Some(m.caller_pd); self.epoch }
                Some(pd) if pd == m.caller_pd => self.epoch,
                Some(_) => v3::BUSY,
            },
            v3::Call::Close { epoch } => {
                if !mine(epoch) { return v3::STALE; }
                self.close(session, bar0, clock, m.caller_pd)
            }
            v3::Call::CtxCreate { epoch, engines } => {
                if !mine(epoch) { return v3::STALE; }
                let Some(k) = context_slot(engines) else { return v3::UNSUPPORTED };
                if self.contexts[k].is_some() { return v3::BUSY; }
                self.create_context(m.caller_pd, k, engines)
            }
            v3::Call::CtxPage { context, which } => match self.context_for(&m, context) {
                Some((_, c)) if which == v3::PAGE_RING => c.ring_va,
                Some((_, c)) => c.status_va,
                None => v3::STALE,
            },
            v3::Call::CtxDestroy { context } => {
                let Some((k, c)) = self.context_for(&m, context) else { return v3::STALE };
                self.destroy_context(session, bar0, clock, k, c)
            }
            v3::Call::Kick { context } => {
                let Some((_, c)) = self.context_for(&m, context) else { return v3::STALE };
                if !c.is_bind && !self.boosted {
                    if session
                        .set_perf_boost(
                            bar0,
                            clock,
                            rm::PERF_BOOST_FLAG_BOOST_TO_MAX | rm::PERF_BOOST_FLAG_CUDA,
                            30,
                        )
                        .is_ok()
                    {
                        self.boosted = true;
                        log!("{} phase=perf_boost on=1 flags=0x12 dur=30", LABEL);
                    }
                }
                self.kick(session, bar0, clock, c.slot)
            }
            v3::Call::WaitPoint { context, point } => {
                let Some((k, _)) = self.context_for(&m, context) else { return v3::STALE };
                self.wait(session, bar0, clock, k, point)
            }
            v3::Call::MemPin { epoch, address, pages } => {
                if !mine(epoch) { return v3::STALE; }
                self.pin(m.caller_pd, address, pages)
            }
            v3::Call::MemUnpin { epoch, object } => {
                if !mine(epoch) { return v3::STALE; }
                self.unpin(object)
            }
            v3::Call::Timestamp { epoch } => {
                if !mine(epoch) { return v3::STALE; }
                sex_pdx::get_ticks().saturating_mul(1_000_000) & ((1u64 << 63) - 1)
            }
        }
    }

    fn create_context(&mut self, caller: u32, k: usize, engines: u64) -> u64 {
        let ctx_id = self.next_ctx_id;
        let token = (self.epoch << 32) | ((ctx_id & 0x0fff_ffff) << 4) | (k as u64 + 1);
        if let Err(status) = arena_pages() {
            log!("{} phase=context_refused step=grow caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let Some(slot) = self.queues.create(token, engines) else { return v3::BUSY };
        let is_bind = engines == v3::ENGINE_BIND;
        let s = status_page(k);
        // SAFETY: two arena pages of this service; neither is lent yet.
        unsafe {
            (ring_page(k) as *mut u8).write_bytes(0, ring::PAGE);
            (s as *mut u8).write_bytes(0, ring::PAGE);
            addr_of_mut!((*s).magic).write_volatile(ring::MAGIC);
            addr_of_mut!((*s).version).write_volatile(ring::VERSION);
            addr_of_mut!((*s).epoch).write_volatile(self.epoch);
            addr_of_mut!((*s).context).write_volatile(token);
            addr_of_mut!((*s).release_va).write_volatile(if !is_bind { self.channel.release_va() } else { 0 });
        }
        use sex_pdx::app_lifecycle as life;
        let lent = self.ensure_watch(caller).map_err(|e| ("watch", e)).and_then(|()| {
            let ring_va = life::lend(caller, ring_page(k) as u64, true).map_err(|e| ("lend_ring", e))?;
            let status_va = life::lend(caller, status_page(k) as u64, false).map_err(|e| ("lend_status", e))?;
            Ok((ring_va, status_va))
        });
        match lent {
            Ok((ring_va, status_va)) => {
                self.next_ctx_id = self.next_ctx_id.wrapping_add(1).max(1);
                log!("{} phase=context token={:#x} engines={:#x} caller={} task={:?} ring={:#x} status={:#x}",
                    LABEL, token, engines, caller, self.task, ring_va, status_va);
                log!("{} phase=context_base token={:#x} released={:#x} release_word={:#x}",
                    LABEL, token, self.released, self.channel.release_word());
                self.contexts[k] = Some(Context {
                    token, slot, ring_va, status_va, is_bind,
                    completed: 0, pending: [(0, 0); PENDING_POINTS], pending_len: 0,
                });
                token
            }
            Err((step, status)) => {
                log!("{} phase=context_refused step={} caller={} status={:#x}", LABEL, step, caller, status);
                self.queues.destroy(slot);
                v3::DENIED
            }
        }
    }

    fn destroy_context(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, k: usize, c: Context,
    ) -> u64 {
        let sealed = self.queues.sealed(c.slot).unwrap_or(0);
        let lost = self.queues.lost(c.slot).unwrap_or(0) != 0;
        if !c.is_bind && !lost {
            let started = sex_pdx::get_ticks();
            while self.completed(k) < sealed && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS {
                let _ = check_events(session, bar0, clock);
                if clock.wait().is_err() { break; }
            }
            if self.completed(k) < sealed {
                return v3::BUSY;
            }
        }
        self.contexts[k] = None;
        self.queues.destroy(c.slot);
        log!("{} phase=ctx_destroy token={:#x} slot={}", LABEL, c.token, k);
        0
    }

    /// MemPin: take the caller's kernel offer (it names PD 53, read and
    /// write) with the large-window self-loan, in one step for the fixture.
    fn pin(&mut self, caller: u32, address: u64, pages: u64) -> u64 {
        if pages == 0 || pages > BIND_PAGES { return v3::UNSUPPORTED; }
        let Some(free) = self.pins.iter().position(Option::is_none) else { return v3::BUSY };
        if let Err(status) = self.ensure_watch(caller) {
            log!("{} phase=pin_refused step=watch caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let access = dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE;
        match dma_lend::lend_self(caller, address, pages * PAGE, access) {
            Ok(loan) if loan.pages == pages => {
                let object = self.next_object;
                self.next_object += 1;
                self.pins[free] = Some(Pin { caller, object, device_address: loan.device_address, pages, bound: None });
                log!("{} phase=pin object={} caller={} va={:#x} pages={} device={:#x}",
                    LABEL, object, caller, address, pages, loan.device_address);
                object
            }
            Ok(loan) => {
                let back = dma_lend::give_back(loan.device_address);
                log!("{} phase=pin_refused step=pages caller={} want={} got={} give_back={:?}",
                    LABEL, caller, pages, loan.pages, back);
                v3::DENIED
            }
            Err(status) => {
                log!("{} phase=pin_refused step=lend_self caller={} va={:#x} pages={} status={:#x}",
                    LABEL, caller, address, pages, status);
                v3::DENIED
            }
        }
    }

    fn unpin(&mut self, object: u64) -> u64 {
        let Some(i) = self.pins.iter().position(|p| p.is_some_and(|p| p.object == object)) else { return v3::STALE };
        let Some(pin) = self.pins[i] else { return v3::STALE };
        if pin.bound.is_some() { return v3::BUSY; }
        let back = dma_lend::give_back(pin.device_address);
        log!("{} phase=give_back object={} device={:#x} pages={} result={:?} why=unpin",
            LABEL, object, pin.device_address, pin.pages, back);
        if back.is_err() { return v3::BUSY; }
        self.pins[i] = None;
        0
    }

    fn drain_slot(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, slot: usize) -> (Drain, bool) {
        let rings = FixtureRings::from_contexts(&self.contexts);
        let mut gpu = FixtureGpu {
            channel: &mut self.channel, bar0, clock, tables: &self.tables, pins: &mut self.pins,
            contexts: &mut self.contexts, released: &mut self.released, published: false,
        };
        let drained = self.queues.drain(slot, &rings, &mut gpu);
        (drained, gpu.published)
    }

    fn kick(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, slot: usize) -> u64 {
        if let Err(error) = check_events(session, bar0, clock) {
            log!("{} phase=kick_events reason={:?}", LABEL, error);
            return v3::LOST;
        }
        let (drained, published) = self.drain_slot(bar0, clock, slot);
        log!("{} phase=kick slot={} drained={:?} head={:?} sealed={:?} put={} published={}",
            LABEL, slot, drained, self.queues.head(slot), self.queues.sealed(slot), self.channel.put(), published as u8);
        self.advance_completed();
        self.publish_status();
        match drained {
            Drain::Lost(_) => v3::LOST,
            _ => 0,
        }
    }

    fn wait(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, k: usize, point: u64) -> u64 {
        let Some(slot) = self.slot(k) else { return v3::STALE };
        let is_bind = self.contexts[k].is_some_and(|c| c.is_bind);
        let started = sex_pdx::get_ticks();
        loop {
            if self.queues.lost(slot).unwrap_or(0) != 0 { return v3::LOST; }
            if let Err(error) = check_events(session, bar0, clock) {
                log!("{} phase=wait_events point={} reason={:?}", LABEL, point, error);
                return v3::LOST;
            }
            self.advance_completed();
            if is_bind && self.completed(k) < point {
                let (drained, _) = self.drain_slot(bar0, clock, slot);
                if let Drain::Lost(_) = drained {
                    self.publish_status();
                    return v3::LOST;
                }
            }
            let completed = self.completed(k);
            let sealed = self.queues.sealed(slot).unwrap_or(0);
            self.publish_status();
            if completed >= point {
                log!("{} phase=completed context={} point={} release_word={:#x} pending={:?} ms={}",
                    LABEL, k, point, self.channel.release_word(), self.channel.pending(bar0),
                    sex_pdx::get_ticks().wrapping_sub(started));
                return v3::WAIT_DONE;
            }
            if (!is_bind && point > sealed) || sex_pdx::get_ticks().wrapping_sub(started) >= WAIT_BOUND_MS {
                log!("{} phase=wait_again context={} point={} completed={} sealed={} pending={:?}",
                    LABEL, k, point, completed, sealed, self.channel.pending(bar0));
                return v3::WAIT_AGAIN;
            }
            if clock.wait().is_err() { return v3::LOST; }
        }
    }

    fn hw_drained(&self) -> bool {
        (0..MAX_CONTEXTS).all(|k| {
            let Some(c) = self.contexts[k] else { return true };
            if c.is_bind || self.queues.lost(c.slot).unwrap_or(0) != 0 { return true; }
            self.completed(k) >= self.queues.sealed(c.slot).unwrap_or(0)
        })
    }

    fn teardown_owner(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
        target: u32, task: Option<u32>, why: &str,
    ) {
        let started = sex_pdx::get_ticks();
        while !self.hw_drained() && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS {
            let _ = check_events(session, bar0, clock);
            if clock.wait().is_err() { break; }
        }
        self.advance_completed();
        let drained = self.hw_drained();
        log!("{} phase=teardown why={} caller={} task={:?} drained={} pins={}",
            LABEL, why, target, task, drained as u8,
            self.pins.iter().flatten().filter(|p| p.caller == target).count());
        for i in 0..MAX_PINS {
            let Some(pin) = self.pins[i].filter(|p| p.caller == target) else { continue };
            if let Some((va, bytes)) = pin.bound {
                if !drained {
                    // Its work may still read the pages: keep the loan (the
                    // kernel's spare page catches writes) rather than free it.
                    log!("{} phase=give_back object={} device={:#x} kept=1 reason=work_not_drained", LABEL, pin.object, pin.device_address);
                    continue;
                }
                let result = map_entries(bar0, clock, &self.tables, va, bytes / PAGE, None);
                log!("{} phase=unbind va={:#x} bytes={:#x} result={:?} why={}", LABEL, va, bytes, result, why);
                if result.is_err() { continue; }
            }
            let back = dma_lend::give_back(pin.device_address);
            log!("{} phase=give_back object={} device={:#x} pages={} result={:?} why={}",
                LABEL, pin.object, pin.device_address, pin.pages, back, why);
            if back.is_ok() { self.pins[i] = None; }
        }
        for k in 0..MAX_CONTEXTS {
            if let Some(c) = self.contexts[k].take() { self.queues.destroy(c.slot); }
        }
        if self.boosted {
            let _ = session.set_perf_boost(bar0, clock, rm::PERF_BOOST_FLAG_CLEAR, 0);
            self.boosted = false;
            log!("{} phase=perf_boost on=0", LABEL);
        }
        self.owner = None;
        self.task = None;
        let unwatched = task.map(|t| sex_pdx::app_lifecycle::unwatch(target, t));
        log!("{} phase=owner_gone why={} caller={} pins_left={} unwatch={:?} ms={}", LABEL, why, target,
            self.pins.iter().flatten().count(), unwatched, sex_pdx::get_ticks().wrapping_sub(started));
    }

    fn close(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, caller: u32) -> u64 {
        let task = self.task.take();
        self.teardown_owner(session, bar0, clock, caller, task, "close");
        0
    }

    /// The owner's run ended (OP_APP_EXIT to this watcher). Let its sealed
    /// hardware work finish, unmap and give back every pin, drop its contexts
    /// and wait for the next program.
    fn owner_exit(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, target: u32, task: u32) {
        if self.owner != Some(target) || self.task != Some(task) {
            log!("{} phase=exit_other target={} task={}", LABEL, target, task);
            let _ = sex_pdx::app_lifecycle::unwatch(target, task);
            return;
        }
        self.teardown_owner(session, bar0, clock, target, Some(task), "exit");
    }
}

/// Answers both the v1 queue's terminal polls and v3 calls, forever.
pub(super) fn serve(
    mut service: Service<'_>, queue: &super::nvk_submit::Queue,
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
) -> ! {
    use sex_pdx::app_lifecycle as life;
    loop {
        queue.retry_ack();
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            if m.type_id == sex_pdx::nvidia_gpu::submit::OP {
                queue.answer(m);
            } else if m.type_id == v3::OP {
                let value = service.handle(session, bar0, clock, m);
                let _ = sex_pdx::pdx_reply(m.caller_pd, value);
            } else if m.type_id == life::OP_APP_EXIT && m.caller_pd == 0 && m.arg2 == life::EXIT_WATCHED
                && m.arg0 != 0 && m.arg0 <= u64::from(u32::MAX) && m.arg1 != 0 && m.arg1 <= u64::from(u32::MAX)
            {
                service.owner_exit(session, bar0, clock, m.arg0 as u32, m.arg1 as u32);
            } else {
                super::reply_or_reject(m);
            }
        }
        queue.wait_for_activity();
    }
}
