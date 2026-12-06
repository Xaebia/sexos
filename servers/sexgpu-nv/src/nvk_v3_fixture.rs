// SPDX-License-Identifier: GPL-3.0-only
//! NVK contract v3, first hardware step: one program, one compute context,
//! driven through the agreed request ring on the channel that just ran the
//! fixture add-one. The program may EXEC only the fixture's push words; the
//! service appends its own release (Nouveau gv100_fence words) after every
//! sealed batch and raises `completed` only from that release word.
//!
//! Receipt lines: `[nvidia.nvk.v3] ...`.

use super::{
    vtd_guard::{check_events, GuardClock},
    Bar0,
};
use core::ptr::{addr_of, addr_of_mut};
use sex_gpu_nv::{
    compute_owned::V3FixtureChannel,
    nvk_queue::{push, Drain, Gpu, Op, Queues, Ranges, Rings},
    rm::Session,
};
use sex_pdx::{
    nvidia_gpu::{ring_v3 as ring, v3},
    serial_record as log,
    PdxMessage,
};

const LABEL: &str = "[nvidia.nvk.v3]";
/// The fixture channel is a compute channel: it offers compute only.
const ENGINES: u64 = v3::ENGINE_COMPUTE;
/// WaitPoint holds its reply at most this long before WAIT_AGAIN.
const WAIT_BOUND_MS: u64 = 200;

use core::sync::atomic::{AtomicU64, Ordering};

/// Base of the two pages grown from this service's arena (only arena pages can
/// be lent to a program): ring, then status. A restarted run adopts them.
static PAGES: AtomicU64 = AtomicU64::new(0);

fn arena_pages() -> Result<u64, u64> {
    let base = PAGES.load(Ordering::Relaxed);
    if base != 0 { return Ok(base); }
    let held = sex_pdx::program_memory::grow(0)?;
    let memory = if held.pages >= 2 { held } else { sex_pdx::program_memory::grow(2 - held.pages)? };
    PAGES.store(memory.base, Ordering::Relaxed);
    Ok(memory.base)
}

fn ring_page() -> *mut ring::Ring { PAGES.load(Ordering::Relaxed) as *mut ring::Ring }
fn status_page() -> *mut ring::Status { (PAGES.load(Ordering::Relaxed) + ring::PAGE as u64) as *mut ring::Status }

struct Context {
    token: u64,
    slot: usize,
    ring_va: u64,
    status_va: u64,
}

pub(super) struct Service<'a> {
    channel: V3FixtureChannel<'a>,
    queues: Queues,
    epoch: u64,
    owner: Option<u32>,
    context: Option<Context>,
}

struct FixtureRings;

impl Rings for FixtureRings {
    fn tail(&self, _: usize) -> u32 {
        // SAFETY: the page is this service's; the program writes it through its loan.
        unsafe { addr_of!((*ring_page()).tail).read_volatile() }
    }

    fn copy(&self, _: usize, index: u32) -> Option<Op> {
        let at = index as usize % ring::RECORDS;
        // SAFETY: one volatile copy; the record is checked only after it.
        let record = unsafe { addr_of!((*ring_page()).records[at]).read_volatile() };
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

struct FixtureGpu<'s, 'a> {
    channel: &'s mut V3FixtureChannel<'a>,
    bar0: &'s mut Bar0,
    sealed: u64,
    published: bool,
}

impl Gpu for FixtureGpu<'_, '_> {
    fn exec(&mut self, _: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()> {
        let entry = push::exec_entry(va, bytes, no_prefetch).ok_or(())?;
        self.channel.stage_entry(self.bar0, entry).map_err(|_| ())
    }

    fn acquire(&mut self, _: usize, _: usize, _: u64) -> Result<(), ()> { Err(()) }

    fn release(&mut self, _: usize, point: u64) -> Result<(), ()> {
        let words = push::release(self.channel.release_va(), point).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        // SAFETY: every staged entry names the fixture's own mapped pages.
        unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
        self.sealed = point;
        self.published = true;
        Ok(())
    }

    fn release_now(&mut self, _: usize, _: u64) -> Result<(), ()> { Err(()) }

    fn completed(&self, _: usize) -> u64 { push::extend(self.sealed, self.channel.release_word()) }

    fn object_bytes(&self, _: u64) -> Option<u64> { None }
    fn bind(&mut self, _: u64, _: u64, _: u64, _: u64, _: u32) -> Result<(), ()> { Err(()) }
    fn unbind(&mut self, _: u64, _: u64) -> Result<(), ()> { Err(()) }
    fn sparse(&mut self, _: u64, _: u64, _: bool) -> Result<(), ()> { Err(()) }
}

impl<'a> Service<'a> {
    pub(super) fn new(channel: V3FixtureChannel<'a>, epoch: u64) -> Self {
        let (start, end) = channel.exec_span();
        log!("{} phase=ready epoch={} exec={:#x}..{:#x} release_va={:#x} put={} engines={:#x}",
            LABEL, epoch, start, end, channel.release_va(), channel.put(), ENGINES);
        Self {
            queues: Queues::new(Ranges { usable: (start, end), replay: (0, 0) }),
            channel, epoch, owner: None, context: None,
        }
    }

    fn sealed(&self) -> u64 {
        self.context.as_ref().and_then(|c| self.queues.sealed(c.slot)).unwrap_or(0)
    }

    fn completed(&self) -> u64 { push::extend(self.sealed(), self.channel.release_word()) }

    fn publish_status(&self) {
        let Some(c) = &self.context else { return };
        let s = status_page();
        // SAFETY: the status page is written only here; the program's alias is read-only.
        unsafe {
            addr_of_mut!((*s).head).write_volatile(self.queues.head(c.slot).unwrap_or(0));
            addr_of_mut!((*s).completed).write_volatile(self.completed());
            addr_of_mut!((*s).lost).write_volatile(self.queues.lost(c.slot).unwrap_or(0));
            addr_of_mut!((*s).awake).write_volatile(0);
        }
    }

    fn context_for(&self, m: &PdxMessage, token: u64) -> Option<&Context> {
        self.context.as_ref().filter(|c| c.token == token && self.owner == Some(m.caller_pd))
    }

    /// One v3 call. The caller is the PDX envelope's sender.
    pub(super) fn handle(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, m: PdxMessage,
    ) -> u64 {
        let call = match v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] }) {
            Ok(call) => call,
            Err(error) => return error,
        };
        match call {
            v3::Call::Open => match self.owner {
                None => { self.owner = Some(m.caller_pd); self.epoch }
                Some(pd) if pd == m.caller_pd => self.epoch,
                Some(_) => v3::BUSY,
            },
            v3::Call::CtxCreate { epoch, engines } => {
                if self.owner != Some(m.caller_pd) || epoch != self.epoch { return v3::STALE; }
                if engines != ENGINES { return v3::UNSUPPORTED; }
                if self.context.is_some() { return v3::BUSY; }
                self.create_context(m.caller_pd)
            }
            v3::Call::CtxPage { context, which } => match self.context_for(&m, context) {
                Some(c) if which == v3::PAGE_RING => c.ring_va,
                Some(c) => c.status_va,
                None => v3::STALE,
            },
            v3::Call::Kick { context } => {
                let Some(slot) = self.context_for(&m, context).map(|c| c.slot) else { return v3::STALE };
                self.kick(session, bar0, clock, slot)
            }
            v3::Call::WaitPoint { context, point } => {
                let Some(slot) = self.context_for(&m, context).map(|c| c.slot) else { return v3::STALE };
                self.wait(session, bar0, clock, slot, point)
            }
            v3::Call::Close { .. } | v3::Call::CtxDestroy { .. } => v3::BUSY,
            _ => v3::UNSUPPORTED,
        }
    }

    fn create_context(&mut self, caller: u32) -> u64 {
        let token = (self.epoch << 32) | (1 << 20);
        if let Err(status) = arena_pages() {
            log!("{} phase=context_refused step=grow caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let Some(slot) = self.queues.create(token, ENGINES) else { return v3::BUSY };
        let s = status_page();
        // SAFETY: two arena pages of this service; neither is lent yet.
        unsafe {
            (ring_page() as *mut u8).write_bytes(0, ring::PAGE);
            (s as *mut u8).write_bytes(0, ring::PAGE);
            addr_of_mut!((*s).magic).write_volatile(ring::MAGIC);
            addr_of_mut!((*s).version).write_volatile(ring::VERSION);
            addr_of_mut!((*s).epoch).write_volatile(self.epoch);
            addr_of_mut!((*s).context).write_volatile(token);
            addr_of_mut!((*s).release_va).write_volatile(self.channel.release_va());
        }
        use sex_pdx::app_lifecycle as life;
        let lent = life::watch(caller).map_err(|e| ("watch", e)).and_then(|task| {
            let ring_va = life::lend(caller, ring_page() as u64, true).map_err(|e| ("lend_ring", e))?;
            let status_va = life::lend(caller, status_page() as u64, false).map_err(|e| ("lend_status", e))?;
            Ok((task, ring_va, status_va))
        });
        match lent {
            Ok((task, ring_va, status_va)) => {
                log!("{} phase=context token={:#x} caller={} task={} ring={:#x} status={:#x}",
                    LABEL, token, caller, task, ring_va, status_va);
                self.context = Some(Context { token, slot, ring_va, status_va });
                token
            }
            Err((step, status)) => {
                log!("{} phase=context_refused step={} caller={} status={:#x}", LABEL, step, caller, status);
                self.queues.destroy(slot);
                v3::DENIED
            }
        }
    }

    fn kick(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, slot: usize) -> u64 {
        if let Err(error) = check_events(session, bar0, clock) {
            log!("{} phase=kick_events reason={:?}", LABEL, error);
            return v3::LOST;
        }
        let sealed = self.sealed();
        let mut gpu = FixtureGpu { channel: &mut self.channel, bar0, sealed, published: false };
        let drained = self.queues.drain(slot, &FixtureRings, &mut gpu);
        let published = gpu.published;
        log!("{} phase=kick drained={:?} head={:?} sealed={} put={} published={}",
            LABEL, drained, self.queues.head(slot), self.sealed(), self.channel.put(), published as u8);
        self.publish_status();
        match drained {
            Drain::Lost(_) => v3::LOST,
            _ => 0,
        }
    }

    fn wait(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock, slot: usize, point: u64) -> u64 {
        let started = sex_pdx::get_ticks();
        loop {
            if self.queues.lost(slot).unwrap_or(0) != 0 { return v3::LOST; }
            if let Err(error) = check_events(session, bar0, clock) {
                log!("{} phase=wait_events point={} reason={:?}", LABEL, point, error);
                return v3::LOST;
            }
            let completed = self.completed();
            self.publish_status();
            if completed >= point {
                log!("{} phase=completed point={} release_word={:#x} pending={:?} ms={}",
                    LABEL, point, self.channel.release_word(), self.channel.pending(bar0),
                    sex_pdx::get_ticks().wrapping_sub(started));
                return v3::WAIT_DONE;
            }
            if point > self.sealed() || sex_pdx::get_ticks().wrapping_sub(started) >= WAIT_BOUND_MS {
                log!("{} phase=wait_again point={} completed={} sealed={} pending={:?}",
                    LABEL, point, completed, self.sealed(), self.channel.pending(bar0));
                return v3::WAIT_AGAIN;
            }
            if clock.wait().is_err() { return v3::LOST; }
        }
    }
}

/// Answers both the v1 queue's terminal polls and v3 calls, forever.
pub(super) fn serve(
    mut service: Service<'_>, queue: &super::nvk_submit::Queue,
    session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
) -> ! {
    loop {
        queue.retry_ack();
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            if m.type_id == sex_pdx::nvidia_gpu::submit::OP {
                queue.answer(m);
            } else if m.type_id == v3::OP {
                let value = service.handle(session, bar0, clock, m);
                let _ = sex_pdx::pdx_reply(m.caller_pd, value);
            } else {
                super::reply_or_reject(m);
            }
        }
        queue.wait_for_activity();
    }
}
