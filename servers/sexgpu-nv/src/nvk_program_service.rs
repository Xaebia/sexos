// SPDX-License-Identifier: GPL-3.0-only
//! NVK contract v3 on a program's own GPU address space, shaped for Mesa's
//! NVK client (ports/mesa/winsys/sexos_nvk_pdx.c, PR 1471):
//!
//! - device facts offer engines 0x3f (queue set + BIND) and timeline sync;
//!   Open answers the same service epoch the facts carry;
//! - four contexts per session: up to `V3_LANES` hardware contexts (queue,
//!   copy-only upload), each with its own release word on the program
//!   channel, and bind contexts whose points complete when their table
//!   writes are done;
//! - MemPin takes up to 4096 pages per call from the caller's kernel offer;
//!   many pins;
//! - BIND/UNBIND anywhere in the client range (selectors 13/14) of the
//!   program's own VAS, page tables grown from a local VRAM pool
//!   (`sex_gpu_nv::program_vas`);
//! - WAIT across contexts of the session: a GPU acquire on the waited
//!   context's release word (a bind context's points are already done when
//!   its records ran);
//! - WaitPoint holds its reply up to `WAIT_BOUND_MS`.
//!
//! Every hardware context shares the one program channel, so work runs in
//! submission order; WAIT drains the waited context first (nvk_queue rule),
//! so an acquire never waits for a release staged after it.
//!
//! Receipt lines: `[nvidia.nvk.svc] ...`.

use super::{
    vtd_guard::{check_events, GuardClock},
    Bar0,
};
use core::ops::Range;
use core::ptr::{addr_of, addr_of_mut};
use core::sync::atomic::{AtomicU64, Ordering};
use sex_gpu_nv::{
    compute_owned::{V3Channel, V3_LANES},
    nvk_queue::{push, Drain, Gpu, Op, Queues, Ranges, Rings},
    pramin,
    program_vas::{GrowVas, TableMemory},
    pte, rm::Session, tlb, Error,
};
use sex_pdx::{
    dma_lend,
    nvidia_gpu::{ring_v3 as ring, v3},
    serial_record as log,
    PdxMessage,
};

const LABEL: &str = "[nvidia.nvk.svc]";
const MAX_CONTEXTS: usize = 4;
const MAX_PINS: usize = 256;
const MAX_BINDS: usize = 512;
const WAIT_BOUND_MS: u64 = 200;
const EXIT_DRAIN_MS: u64 = 1_000;
const PAGE: u64 = 4096;

static PAGES: AtomicU64 = AtomicU64::new(0);
const ARENA_PAGES: u64 = 2 * MAX_CONTEXTS as u64;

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

/// The program VAS: its root, PD1 page, and the local VRAM pool new
/// directory and table pages come from.
pub(super) struct Vas {
    pub root: u64,
    pub pd1: u64,
    pub pool: Range<u64>,
}

/// Table pages from the pool, zeroed through PRAMIN before first use.
struct Tables<'s> {
    bar0: &'s mut Bar0,
    pool: Range<u64>,
    next: &'s mut u64,
}

impl TableMemory for Tables<'_> {
    fn alloc_table(&mut self) -> Result<u64, Error> {
        let at = *self.next;
        if at + PAGE > self.pool.end { return Err(Error::Gsp("program table pool full")); }
        static ZERO: [u8; 4096] = [0; 4096];
        // SAFETY: an unused page of this service's pool; no walker sees it yet.
        unsafe { pramin::stage_page(self.bar0, self.pool.clone(), at, &ZERO)? };
        *self.next = at + PAGE;
        Ok(at)
    }
    fn read(&mut self, address: u64) -> Result<u64, Error> {
        let mut page = [0u8; 4096];
        let base = address & !(PAGE - 1);
        let owned = self.owned(base);
        // SAFETY: a table page of this VAS (pool or the image's PD1).
        unsafe { pramin::read_page(self.bar0, owned, base, &mut page)? };
        let at = (address - base) as usize;
        Ok(u64::from_le_bytes(page[at..at + 8].try_into().unwrap()))
    }
    fn write(&mut self, address: u64, value: u64) -> Result<u64, Error> {
        let owned = self.owned(address & !(PAGE - 1));
        // SAFETY: as read; old targets stay alive until the caller invalidates.
        unsafe { pramin::replace_entry(self.bar0, owned, address, value) }
    }
    fn pool(&self) -> Range<u64> { self.pool.clone() }
}

impl Tables<'_> {
    fn owned(&self, page: u64) -> Range<u64> {
        if self.pool.contains(&page) { self.pool.clone() } else { page..page + PAGE }
    }
}

#[derive(Clone, Copy)]
struct Context {
    token: u64,
    slot: usize,
    ring_va: u64,
    status_va: u64,
    /// Hardware lane (release word), or None for a bind context.
    lane: Option<usize>,
    /// Lane payload when made: the GPU writes base + point.
    base: u32,
}

#[derive(Clone, Copy)]
struct Pin { caller: u32, object: u64, device_address: u64, pages: u64 }

#[derive(Clone, Copy)]
struct Binding { va: u64, bytes: u64, object: u64 }

pub(super) struct Service<'a> {
    channel: V3Channel<'a>,
    queues: Queues,
    epoch: u64,
    owner: Option<u32>,
    task: Option<u32>,
    contexts: [Option<Context>; MAX_CONTEXTS],
    pins: [Option<Pin>; MAX_PINS],
    binds: [Option<Binding>; MAX_BINDS],
    next_object: u64,
    vas: Vas,
    next_table: u64,
    hardware: u64,
    /// Last payload staged per lane, across contexts.
    released: [u32; V3_LANES],
}

struct ServiceRings<'s> { contexts: &'s [Option<Context>; MAX_CONTEXTS] }

impl ServiceRings<'_> {
    fn k(&self, slot: usize) -> usize {
        self.contexts.iter().position(|c| c.is_some_and(|c| c.slot == slot)).unwrap_or(0)
    }
}

impl Rings for ServiceRings<'_> {
    fn tail(&self, slot: usize) -> u32 {
        // SAFETY: this service's page; the program writes it through its loan.
        unsafe { addr_of!((*ring_page(self.k(slot))).tail).read_volatile() }
    }
    fn copy(&self, slot: usize, index: u32) -> Option<Op> {
        let at = index as usize % ring::RECORDS;
        // SAFETY: one volatile copy, checked after.
        let record = unsafe { addr_of!((*ring_page(self.k(slot))).records[at]).read_volatile() };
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

/// Map (`target` Some) or clear `pages` leaves from `va`, then invalidate.
/// A failed map clears what it wrote.
fn map_pages(bar0: &mut Bar0, clock: &mut GuardClock, vas: &Vas, next: &mut u64,
    va: u64, pages: u64, target: Option<(u64, Range<u64>)>) -> Result<(), &'static str> {
    let grow = GrowVas::new(vas.pd1);
    let mut written = 0;
    let mut result = Ok(());
    {
        let mut t = Tables { bar0: &mut *bar0, pool: vas.pool.clone(), next: &mut *next };
        for i in 0..pages {
            let at = va + i * PAGE;
            let r = match &target {
                Some((first, owned)) => match pte::copy_leaf(pte::Aperture::CoherentSystem, owned.clone(),
                    first + i * PAGE, pte::Access::ReadWrite) {
                    Some(leaf) => grow.map(&mut t, at, leaf).map_err(|_| "map"),
                    None => Err("leaf"),
                },
                None => grow.unmap(&mut t, at).map(|_| ()).map_err(|_| "unmap"),
            };
            if let Err(e) = r { result = Err(e); break; }
            written += 1;
        }
        if result.is_err() && target.is_some() {
            for i in 0..written { let _ = grow.unmap(&mut t, va + i * PAGE); }
        }
    }
    // SAFETY: the live program VAS root; table writes were read back.
    let flushed = unsafe { tlb::invalidate_new(bar0, clock, vas.root, tlb::Aperture::LocalVram) };
    result?;
    flushed.map_err(|_| "tlb")
}

struct ServiceGpu<'s, 'a> {
    channel: &'s mut V3Channel<'a>,
    bar0: &'s mut Bar0,
    clock: &'s mut GuardClock,
    vas: &'s Vas,
    next_table: &'s mut u64,
    pins: &'s [Option<Pin>; MAX_PINS],
    binds: &'s mut [Option<Binding>; MAX_BINDS],
    contexts: &'s [Option<Context>; MAX_CONTEXTS],
    /// Per slot: sealed hardware point, or a bind context's done point.
    sealed: [u64; sex_gpu_nv::nvk_queue::MAX_CONTEXTS],
    staged: bool,
}

impl ServiceGpu<'_, '_> {
    fn ctx(&self, slot: usize) -> Option<Context> {
        self.contexts.iter().flatten().find(|c| c.slot == slot).copied()
    }
}

impl Gpu for ServiceGpu<'_, '_> {
    fn exec(&mut self, _: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()> {
        let entry = push::exec_entry(va, bytes, no_prefetch).ok_or(())?;
        self.channel.stage_entry(self.bar0, entry).map_err(|_| ())?;
        self.staged = true;
        Ok(())
    }

    fn acquire(&mut self, _: usize, waited: usize, point: u64) -> Result<(), ()> {
        let w = self.ctx(waited).ok_or(())?;
        let Some(lane) = w.lane else {
            // Bind points are done when their records ran (drained first).
            return if self.sealed[waited] >= point { Ok(()) } else { Err(()) };
        };
        let va = self.channel.lane_release_va(lane).ok_or(())?;
        let words = push::acquire(va, u64::from(w.base.wrapping_add(point as u32))).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        self.staged = true;
        Ok(())
    }

    fn release(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let c = self.ctx(slot).ok_or(())?;
        let lane = c.lane.ok_or(())?;
        let va = self.channel.lane_release_va(lane).ok_or(())?;
        let words = push::release(va, u64::from(c.base.wrapping_add(point as u32))).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        // SAFETY: every staged entry names program memory bound in this VAS
        // (or the channel's own pages); bindings stay until work completes.
        unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
        self.sealed[slot] = point;
        self.staged = false;
        Ok(())
    }

    fn release_now(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        if self.ctx(slot).is_none_or(|c| c.lane.is_some()) { return Err(()); }
        self.sealed[slot] = point;
        Ok(())
    }

    fn completed(&self, slot: usize) -> u64 {
        match self.ctx(slot) {
            Some(Context { lane: Some(lane), base, .. }) => push::extend(self.sealed[slot],
                self.channel.lane_release_word(lane).unwrap_or(0).wrapping_sub(base)),
            _ => self.sealed[slot],
        }
    }

    fn object_bytes(&self, object: u64) -> Option<u64> {
        self.pins.iter().flatten().find(|p| p.object == object).map(|p| p.pages * PAGE)
    }

    fn bind(&mut self, va: u64, object: u64, offset: u64, bytes: u64, kind: u32) -> Result<(), ()> {
        if kind != 0 || !GrowVas::contains(va, bytes) || offset % PAGE != 0 { return Err(()); }
        let pin = *self.pins.iter().flatten().find(|p| p.object == object).ok_or(())?;
        if offset.checked_add(bytes).is_none_or(|end| end > pin.pages * PAGE) { return Err(()); }
        let free = self.binds.iter().position(Option::is_none).ok_or(())?;
        let owned = pin.device_address..pin.device_address + pin.pages * PAGE;
        let result = map_pages(self.bar0, self.clock, self.vas, self.next_table, va, bytes / PAGE,
            Some((pin.device_address + offset, owned)));
        if result.is_err() || BIND_LOGS.fetch_add(1, Ordering::Relaxed) < 8 {
            log!("{} phase=bind object={} va={:#x} bytes={:#x} offset={:#x} result={:?} tables_used={}",
                LABEL, object, va, bytes, offset, result, (*self.next_table - self.vas.pool.start) / PAGE);
        }
        result.map_err(|_| ())?;
        self.binds[free] = Some(Binding { va, bytes, object });
        Ok(())
    }

    fn unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        if !GrowVas::contains(va, bytes) { return Err(()); }
        let end = va + bytes;
        // Whole bindings only: a range that cuts one is refused.
        if self.binds.iter().flatten().any(|b| b.va < end && va < b.va + b.bytes
            && (b.va < va || b.va + b.bytes > end)) {
            log!("{} phase=unbind_refused va={:#x} bytes={:#x} reason=partial", LABEL, va, bytes);
            return Err(());
        }
        let result = map_pages(self.bar0, self.clock, self.vas, self.next_table, va, bytes / PAGE, None);
        for b in self.binds.iter_mut() {
            if b.is_some_and(|b| b.va >= va && b.va + b.bytes <= end) { *b = None; }
        }
        if result.is_err() { log!("{} phase=unbind va={:#x} bytes={:#x} result={:?}", LABEL, va, bytes, result); }
        result.map_err(|_| ())
    }

    fn sparse(&mut self, _: u64, _: u64, _: bool) -> Result<(), ()> { Err(()) }
}

static BIND_LOGS: AtomicU64 = AtomicU64::new(0);

impl<'a> Service<'a> {
    pub(super) fn new(channel: V3Channel<'a>, epoch: u64, vas: Vas, hardware: u64) -> Self {
        log!("{} phase=ready epoch={} usable={:#x}..{:#x} lanes={} root={:#x} pd1={:#x} pool={:#x}..{:#x} engines={:#x}",
            LABEL, epoch, super::nvk_device_info::VA_USABLE.0, super::nvk_device_info::VA_USABLE.1,
            V3_LANES, vas.root, vas.pd1, vas.pool.start, vas.pool.end, hardware | v3::ENGINE_BIND);
        let (u, r) = (super::nvk_device_info::VA_USABLE, super::nvk_device_info::VA_REPLAY);
        Self {
            queues: Queues::new(Ranges { usable: u, replay: r }),
            channel, epoch, owner: None, task: None, contexts: [None; MAX_CONTEXTS],
            pins: [None; MAX_PINS], binds: [None; MAX_BINDS], next_object: 1,
            next_table: vas.pool.start, vas, hardware, released: [0; V3_LANES],
        }
    }

    fn sealed_now(&self) -> [u64; sex_gpu_nv::nvk_queue::MAX_CONTEXTS] {
        let mut sealed = [0; sex_gpu_nv::nvk_queue::MAX_CONTEXTS];
        for c in self.contexts.iter().flatten() { sealed[c.slot] = self.queues.sealed(c.slot).unwrap_or(0); }
        sealed
    }

    fn completed(&self, k: usize) -> u64 {
        let Some(c) = self.contexts[k] else { return 0 };
        let sealed = self.queues.sealed(c.slot).unwrap_or(0);
        match c.lane {
            Some(lane) => push::extend(sealed, self.channel.lane_release_word(lane).unwrap_or(0).wrapping_sub(c.base)),
            None => sealed,
        }
    }

    fn publish_status(&self) {
        for k in 0..MAX_CONTEXTS {
            let Some(c) = &self.contexts[k] else { continue };
            let s = status_page(k);
            // SAFETY: written only here; the program's alias is read-only.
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
        if self.task.is_none() { self.task = Some(sex_pdx::app_lifecycle::watch(caller)?); }
        Ok(())
    }

    pub(super) fn handle(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, m: PdxMessage) -> u64 {
        let call = match v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] }) {
            Ok(call) => call,
            Err(error) => return error,
        };
        let mine = |epoch: u64| self.owner == Some(m.caller_pd) && epoch == self.epoch;
        match call {
            v3::Call::Open => match self.owner {
                None => { self.owner = Some(m.caller_pd); log!("{} phase=open caller={}", LABEL, m.caller_pd); self.epoch }
                Some(pd) if pd == m.caller_pd => self.epoch,
                Some(_) => v3::BUSY,
            },
            v3::Call::Close { epoch } => {
                if !mine(epoch) { return v3::STALE; }
                for k in 0..MAX_CONTEXTS { self.destroy_idle(k); }
                0
            }
            v3::Call::CtxCreate { epoch, engines } => {
                if !mine(epoch) { return v3::STALE; }
                self.create_context(m.caller_pd, engines)
            }
            v3::Call::CtxPage { context, which } => match self.context_for(&m, context) {
                Some((_, c)) if which == v3::PAGE_RING => c.ring_va,
                Some((_, c)) => c.status_va,
                None => v3::STALE,
            },
            v3::Call::CtxDestroy { context } => {
                let Some((k, _)) = self.context_for(&m, context) else { return v3::STALE };
                if self.destroy_idle(k) { 0 } else { v3::BUSY }
            }
            v3::Call::Kick { context } => {
                let Some((_, c)) = self.context_for(&m, context) else { return v3::STALE };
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
                sex_pdx::get_ticks().saturating_mul(1_000_000)
            }
            #[allow(unreachable_patterns)]
            _ => v3::UNSUPPORTED,
        }
    }

    /// Drop a context whose sealed work is done; false if work is pending.
    fn destroy_idle(&mut self, k: usize) -> bool {
        let Some(c) = self.contexts[k] else { return true };
        if self.completed(k) < self.queues.sealed(c.slot).unwrap_or(0) { return false; }
        if let Some(lane) = c.lane {
            self.released[lane] = c.base.wrapping_add(self.queues.sealed(c.slot).unwrap_or(0) as u32);
        }
        self.queues.destroy(c.slot);
        self.contexts[k] = None;
        log!("{} phase=context_destroyed token={:#x}", LABEL, c.token);
        true
    }

    fn create_context(&mut self, caller: u32, engines: u64) -> u64 {
        let bind = engines == v3::ENGINE_BIND;
        if !bind && (engines == 0 || engines & !self.hardware != 0) { return v3::UNSUPPORTED; }
        let Some(k) = (0..MAX_CONTEXTS).find(|&k| self.contexts[k].is_none()) else { return v3::BUSY };
        let lane = if bind { None } else {
            match (0..V3_LANES).find(|l| !self.contexts.iter().flatten().any(|c| c.lane == Some(*l))) {
                Some(l) => Some(l),
                None => return v3::BUSY,
            }
        };
        if let Err(status) = arena_pages() {
            log!("{} phase=context_refused step=grow caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let token = (self.epoch << 32) | ((k as u64 + 1) << 20) | (self.next_object & 0xfffff);
        let Some(slot) = self.queues.create(token, engines) else { return v3::BUSY };
        let release_va = lane.and_then(|l| self.channel.lane_release_va(l)).unwrap_or(0);
        let s = status_page(k);
        // SAFETY: this service's arena pages; neither is lent now.
        unsafe {
            (ring_page(k) as *mut u8).write_bytes(0, ring::PAGE);
            (s as *mut u8).write_bytes(0, ring::PAGE);
            addr_of_mut!((*s).magic).write_volatile(ring::MAGIC);
            addr_of_mut!((*s).version).write_volatile(ring::VERSION);
            addr_of_mut!((*s).epoch).write_volatile(self.epoch);
            addr_of_mut!((*s).context).write_volatile(token);
            addr_of_mut!((*s).release_va).write_volatile(release_va);
        }
        use sex_pdx::app_lifecycle as life;
        let lent = self.ensure_watch(caller).map_err(|e| ("watch", e)).and_then(|()| {
            let ring_va = life::lend(caller, ring_page(k) as u64, true).map_err(|e| ("lend_ring", e))?;
            let status_va = life::lend(caller, status_page(k) as u64, false).map_err(|e| ("lend_status", e))?;
            Ok((ring_va, status_va))
        });
        match lent {
            Ok((ring_va, status_va)) => {
                let base = lane.map_or(0, |l| self.released[l]);
                log!("{} phase=context token={:#x} engines={:#x} lane={:?} base={:#x} caller={} ring={:#x} status={:#x}",
                    LABEL, token, engines, lane, base, caller, ring_va, status_va);
                self.contexts[k] = Some(Context { token, slot, ring_va, status_va, lane, base });
                self.next_object += 1;
                token
            }
            Err((step, status)) => {
                log!("{} phase=context_refused step={} caller={} status={:#x}", LABEL, step, caller, status);
                self.queues.destroy(slot);
                v3::DENIED
            }
        }
    }

    fn pin(&mut self, caller: u32, address: u64, pages: u64) -> u64 {
        if pages == 0 || pages > v3::PIN_MAX_PAGES { return v3::UNSUPPORTED; }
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
                self.pins[free] = Some(Pin { caller, object, device_address: loan.device_address, pages });
                log!("{} phase=pin object={} va={:#x} pages={} device={:#x} pins={}", LABEL, object, address, pages,
                    loan.device_address, self.pins.iter().flatten().count());
                object
            }
            Ok(loan) => {
                let back = dma_lend::give_back(loan.device_address);
                log!("{} phase=pin_refused step=pages want={} got={} give_back={:?}", LABEL, pages, loan.pages, back);
                v3::DENIED
            }
            Err(status) => {
                log!("{} phase=pin_refused step=lend_self va={:#x} pages={} status={:#x}", LABEL, address, pages, status);
                v3::DENIED
            }
        }
    }

    fn unpin(&mut self, object: u64) -> u64 {
        let Some(i) = self.pins.iter().position(|p| p.is_some_and(|p| p.object == object)) else { return v3::STALE };
        if self.binds.iter().flatten().any(|b| b.object == object) { return v3::BUSY; }
        let Some(pin) = self.pins[i] else { return v3::STALE };
        if dma_lend::give_back(pin.device_address).is_err() {
            log!("{} phase=give_back object={} result=err why=unpin", LABEL, object);
            return v3::BUSY;
        }
        self.pins[i] = None;
        0
    }

    fn kick(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, slot: usize) -> u64 {
        if let Err(error) = check_events(session, bar0, clock) {
            log!("{} phase=kick_events reason={:?}", LABEL, error);
            return v3::LOST;
        }
        let sealed = self.sealed_now();
        let mut gpu = ServiceGpu {
            channel: &mut self.channel, bar0, clock, vas: &self.vas, next_table: &mut self.next_table,
            pins: &self.pins, binds: &mut self.binds, contexts: &self.contexts, sealed, staged: false,
        };
        let drained = self.queues.drain(slot, &ServiceRings { contexts: &self.contexts }, &mut gpu);
        let staged = gpu.staged;
        if staged {
            // Work without a seal yet: publish it so it runs, as NVK expects.
            // SAFETY: as release(); entries name bound memory only.
            let _ = unsafe { gpu.channel.publish(gpu.bar0) };
        }
        if KICK_LOGS.fetch_add(1, Ordering::Relaxed) < 16 || matches!(drained, Drain::Lost(_)) {
            log!("{} phase=kick slot={} drained={:?} head={:?} sealed={:?} put={}", LABEL, slot, drained,
                self.queues.head(slot), self.queues.sealed(slot), self.channel.put());
        }
        self.publish_status();
        match drained { Drain::Lost(_) => v3::LOST, _ => 0 }
    }

    fn wait(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, k: usize, point: u64) -> u64 {
        let Some(c) = self.contexts[k] else { return v3::STALE };
        let started = sex_pdx::get_ticks();
        loop {
            if self.queues.lost(c.slot).unwrap_or(0) != 0 { return v3::LOST; }
            if let Err(error) = check_events(session, bar0, clock) {
                log!("{} phase=wait_events point={} reason={:?}", LABEL, point, error);
                return v3::LOST;
            }
            self.publish_status();
            if self.completed(k) >= point { return v3::WAIT_DONE; }
            let sealed = self.queues.sealed(c.slot).unwrap_or(0);
            if point > sealed || sex_pdx::get_ticks().wrapping_sub(started) >= WAIT_BOUND_MS {
                if WAIT_LOGS.fetch_add(1, Ordering::Relaxed) < 16 {
                    log!("{} phase=wait_again token={:#x} point={} completed={} sealed={} pending={:?}",
                        LABEL, c.token, point, self.completed(k), sealed, self.channel.pending(bar0));
                }
                return v3::WAIT_AGAIN;
            }
            if clock.wait().is_err() { return v3::LOST; }
        }
    }

    fn owner_exit(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, target: u32, task: u32) {
        if self.owner != Some(target) || self.task != Some(task) {
            let _ = sex_pdx::app_lifecycle::unwatch(target, task);
            return;
        }
        let started = sex_pdx::get_ticks();
        let busy = |s: &Self| (0..MAX_CONTEXTS).any(|k| s.contexts[k]
            .is_some_and(|c| s.completed(k) < s.queues.sealed(c.slot).unwrap_or(0)));
        while busy(self) && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS {
            let _ = check_events(session, bar0, clock);
            if clock.wait().is_err() { break; }
        }
        let drained = !busy(self);
        let mut unbound = 0;
        if drained {
            for i in 0..MAX_BINDS {
                let Some(b) = self.binds[i] else { continue };
                if map_pages(bar0, clock, &self.vas, &mut self.next_table, b.va, b.bytes / PAGE, None).is_ok() {
                    self.binds[i] = None;
                    unbound += 1;
                }
            }
        }
        let mut given = 0;
        for i in 0..MAX_PINS {
            let Some(pin) = self.pins[i].filter(|p| p.caller == target) else { continue };
            if self.binds.iter().flatten().any(|b| b.object == pin.object) { continue; }
            if dma_lend::give_back(pin.device_address).is_ok() { self.pins[i] = None; given += 1; }
        }
        for k in 0..MAX_CONTEXTS {
            if let Some(c) = self.contexts[k].take() {
                if let Some(lane) = c.lane {
                    self.released[lane] = c.base.wrapping_add(self.queues.sealed(c.slot).unwrap_or(0) as u32);
                }
                self.queues.destroy(c.slot);
            }
        }
        self.owner = None;
        self.task = None;
        let unwatched = sex_pdx::app_lifecycle::unwatch(target, task);
        log!("{} phase=owner_gone caller={} drained={} unbound={} given_back={} pins_left={} binds_left={} tables_used={} unwatch={:?} ms={}",
            LABEL, target, drained as u8, unbound, given, self.pins.iter().flatten().count(),
            self.binds.iter().flatten().count(), (self.next_table - self.vas.pool.start) / PAGE,
            unwatched, sex_pdx::get_ticks().wrapping_sub(started));
    }
}

static KICK_LOGS: AtomicU64 = AtomicU64::new(0);
static WAIT_LOGS: AtomicU64 = AtomicU64::new(0);

/// Serve v3 calls (and device facts, release asks) forever.
pub(super) fn serve(mut service: Service<'_>, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock) -> ! {
    use sex_pdx::app_lifecycle as life;
    loop {
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            if m.type_id == v3::OP {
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
        sex_pdx::sys_wait_self();
    }
}
