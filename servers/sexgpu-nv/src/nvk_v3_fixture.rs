// SPDX-License-Identifier: GPL-3.0-only
//! NVK contract v3 GPU service (full Mesa NVK spec on a program channel, plus
//! backwards-compatible fixture support for `nvkpin` and the compute fixture).
//!
//! Serves up to `MAX_CONTEXTS = 8` concurrent per-program contexts (Mesa NVK
//! opens `upload` COPY, `queue` COPY|3D|COMPUTE, and `bind` BIND), each with
//! lent ring (RW) and status (RO) pages and its own release word in the
//! channel's fence page. Supports:
//! - Dynamic multi-level GA104 page tables over `VA_USABLE` (`0x1_2000_0000..1<<38`)
//!   and `VA_REPLAY` (`1<<38..1<<39`), plus the legacy `nvkpin` window
//!   (`0x0070_0000..0x0071_0000`).
//! - Reference-counted `PinTable` (up to 64 pins × 16 MiB) with sub-range
//!   `BIND`, partial/full `UNBIND`, 8-bit GP100 PTE `kind`, and `SPARSE` on/off.
//! - Cross-context GPU semaphore `acquire()` (`push::acquire`) and per-context
//!   `release()` (`push::release` + non-stall interrupt).
//! - MSI-backed `WaitPoint` (5–8 µs wake on Graphics non-stall MSI, with
//!   clean fallback to polling when no MSI vector is armed).
//! - Race-free GA104 PTIMER `Timestamp`, `CtxDestroy`, `Close`, and kernel
//!   `OP_APP_EXIT` owner-exit cleanup.
//!
//! Receipt lines: `[nvidia.nvk.v3] ...`.

use super::{
    vtd_guard::{lane_events, GuardClock},
    Bar0,
};
use core::ops::Range;
use core::ptr::{addr_of, addr_of_mut};
use alloc::rc::Rc;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use sex_gpu_nv::{
    compute_owned::V3FixtureChannel,
    interrupts::{EngineNonstall, NonstallService},
    nvk_queue::{push, Drain, Gpu, Op, Queues, Ranges, Rings, LOST_FAULT, MAX_CONTEXTS},
    program_slot::ProgramSlot,
    program_vram::ProgramVram,
    regs,
    rm::Session,
    vas_map::{
        DynamicVas, PageTablePool, PinTable, UnpinError, LEGACY_BIND_END, LEGACY_BIND_START,
        MAX_PIN_PAGES, PAGE, VA_OWN_END, VA_OWN_START, VA_REPLAY_END, VA_REPLAY_START, VA_USABLE_END, VA_USABLE_START,
    },
};
use sex_io_ring::WaitDoorbell;
use sex_pdx::{
    device, dma_lend,
    nvidia_gpu::{self as n, ring_v3 as ring, v3},
    serial_record as log,
    PdxMessage,
};

const LABEL: &str = "[nvidia.nvk.v3]";
/// WaitPoint holds its reply at most this long before WAIT_AGAIN.
const WAIT_BOUND_MS: u64 = 200;
/// A departed or closing owner's sealed work gets this long before teardown.
const EXIT_DRAIN_MS: u64 = 1_000;
/// Address ranges remembered after they were taken off a lane.
const UNBOUND_KEPT: usize = 128;

struct Unbound {
    ranges: [(u64, u64, u64); UNBOUND_KEPT],
    next: usize,
}

impl Unbound {
    fn note(&mut self, start: u64, end: u64) {
        self.ranges[self.next % UNBOUND_KEPT] = (start, end, sex_pdx::get_ticks());
        self.next = self.next.wrapping_add(1);
    }
}

/// Maximum number of concurrent independent Vulkan client sessions.
const MAX_CLIENTS: usize = 8;

/// Legacy fixture bind window (kept public for `nvkpin` and callers).
#[allow(dead_code)]
pub const BIND_VA: u64 = LEGACY_BIND_START;
#[allow(dead_code)]
pub const BIND_PAGES: u64 = (LEGACY_BIND_END - LEGACY_BIND_START) / PAGE;

/// Base of the pages grown from this service's arena (only arena pages can
/// be lent to a program): 2 pages (ring + status) per context × MAX_CONTEXTS.
static PAGES: AtomicU64 = AtomicU64::new(0);
/// Service lanes (one program channel + VAS each) sharing this arena.
pub(super) const MAX_LANES: usize = 7;
/// The service itself as a client: Organza composing for Display on a lane no
/// program is given. Its ring and status pages stay in PD53.
#[cfg_attr(not(feature = "organza-service"), allow(dead_code))]
pub(super) const INTERNAL: u32 = n::GPU_PD;
/// A frame that was not lent but may be partly in reach: the lane has to go.
#[cfg_attr(not(feature = "organza-service"), allow(dead_code))]
pub(super) const FRAME_STUCK: &str = "frame_stuck";
const ARENA_PAGES: u64 = 2 * (MAX_CONTEXTS * MAX_LANES) as u64;

/// Client sessions on all lanes holding the GSP performance boost: the clocks
/// belong to the whole GPU, so the last one out turns it off.
static BOOSTS: AtomicU32 = AtomicU32::new(0);

/// One VRAM pool for every lane: a program takes what it needs, tagged with its
/// lane's slot, instead of a fixed share.
pub(super) type SharedVram = Rc<RefCell<alloc::boxed::Box<ProgramVram>>>;

fn arena_pages() -> Result<u64, u64> {
    let base = PAGES.load(Ordering::Relaxed);
    if base != 0 {
        return Ok(base);
    }
    let held = sex_pdx::program_memory::grow(0)?;
    let memory = if held.pages >= ARENA_PAGES {
        held
    } else {
        sex_pdx::program_memory::grow(ARENA_PAGES - held.pages)?
    };
    PAGES.store(memory.base, Ordering::Relaxed);
    Ok(memory.base)
}

fn ring_page(k: usize) -> *mut ring::Ring {
    (PAGES.load(Ordering::Relaxed) + 2 * k as u64 * PAGE) as *mut ring::Ring
}

fn status_page(k: usize) -> *mut ring::Status {
    (PAGES.load(Ordering::Relaxed) + (2 * k as u64 + 1) * PAGE) as *mut ring::Status
}

/// Where the program VAS keeps its base tables (local VRAM) and its root.
pub(super) struct Tables {
    pub local: Range<u64>,
    pub root: u64,
}

/// Armed Graphics non-stall MSI interrupt route for low-latency WaitPoint wakes.
#[derive(Clone, Copy)]
pub(super) struct NonstallIrq {
    pub route: EngineNonstall,
    pub bits: u64,
}

#[derive(Clone, Copy)]
struct ClientSession {
    pd: u32,
    task: Option<u32>,
    active_contexts: u8,
    boosted: bool,
}

#[derive(Clone, Copy)]
struct Context {
    owner_pd: u32,
    token: u64,
    slot: usize,
    ring_va: u64,
    status_va: u64,
    is_bind: bool,
    /// The release payload written to slot `k`'s fence word when this context
    /// was created, so points are always read back relative to `base`.
    base: u32,
}

/// A WAIT_POINT whose reply is owed: the serve loop answers it, so one program's
/// wait never keeps the others' calls waiting.
#[derive(Clone, Copy)]
struct Waiter {
    caller: u32,
    token: u64,
    point: u64,
    since: u64,
}

#[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
mod wash;
pub(super) mod dekker;
mod wait_poll;

pub(super) struct Service<'a> {
    channel: V3FixtureChannel<'a>,
    queues: Queues,
    epoch: u64,
    clients: [Option<ClientSession>; MAX_CLIENTS],
    contexts: [Option<Context>; MAX_CONTEXTS],
    /// At most one owed WAIT_POINT reply per client.
    waiters: [Option<Waiter>; MAX_CLIENTS],
    /// The serve loop keeps status pages current (ring::STATUS_LIVE).
    live: bool,
    /// Whether this service currently advertises `Status.awake = 1` on active,
    /// non-lost contexts (cleared under the SeqCst Dekker handshake before sleep).
    awake: bool,
    /// Last unconsumed `Ring.tail` observed on context `k` when a drain returned
    /// `Consumed(0)` (unsealed partial batch) or `Parked`, so Dekker sleep checks
    /// do not spin on the same tail until new records arrive or parked work resumes.
    stalled_tail: [Option<u32>; MAX_CONTEXTS],
    /// The last sleep ran out without a completion interrupt.
    slept_out: bool,
    /// Some context has work that could not go to the GPU yet; `resume_parked` retries.
    behind: bool,
    /// Fetch index last seen while work was parked, and since when it stands still.
    park_get: u32,
    park_since: u64,
    pins: alloc::boxed::Box<PinTable>,
    vas: alloc::boxed::Box<DynamicVas>,
    /// The program has bound memory with [`ring::BIND_CACHED`], so its batches are wrapped
    /// in L2 cache operations and pages it gives back leave that cache first.
    caching: bool,
    /// Engines the channel's objects serve (v3::ENGINE_* bits).
    hardware: u64,
    /// Last release payload staged on each context index `k`, across sessions.
    released: [u32; MAX_CONTEXTS],
    /// Monotonic token counter so reused context slots never alias old tokens.
    next_ctx_seq: u32,
    /// Optional armed Graphics non-stall MSI for `WaitPoint`.
    irq: Option<NonstallIrq>,
    /// Cached Ring-3 low-power wait HAL (`TPAUSE` C0.1 on Intel WAITPKG,
    /// `MONITORX`/`MWAITX` on AMD Zen, bounded `PAUSE` fallback on QEMU).
    /// Probed once via `CPUID` in `Service::boxed` so `WaitPoint` never runs `CPUID`.
    wait_doorbell: WaitDoorbell,
    /// Optional local GDDR6 VRAM pool for `DEVICE_LOCAL` allocations.
    vram: Option<(SharedVram, ProgramSlot)>,
    /// The lane's program slot, once it serves programs: faults are attributed by it.
    slot: Option<ProgramSlot>,
    /// The channel faulted; its programs are told they are lost.
    dead: bool,
    /// `dead`, and the channel is verified gone: nothing on the GPU uses its memory.
    stopped: bool,
    /// Optional direct-map VA window + dedicated fence slot for CE2 (`0xC7B5`) async VRAM zeroing.
    /// Set on the one lane that clears free video memory.
    wash: Option<wash::Wash>,
    /// First arena context page of this lane (lane * MAX_CONTEXTS).
    page_base: usize,
    /// Hotpath counters for rate-limiting serial logs.
    kick_count: u64,
    wait_done_count: u64,
    /// GPFIFO fetch index last seen with work pending, and since when (ticks).
    stall_get: u32,
    stall_since: u64,
    /// Work owed at the last pass, and since when the GPU has not moved on with it.
    stuck_at: (u32, u64),
    stuck_since: u64,
    wait_agains: u32,
    probe_at: u64,
    /// Per-second totals for the phase=time line: ms in drain for bind and
    /// queue contexts, ms of that spent waiting for ring room, kicks.
    time_bind_ms: u64,
    time_queue_ms: u64,
    time_room_ms: u64,
    time_kicks: u64,
    /// TSC ticks spent answering kicks, start to end.
    time_kick_tsc: u64,
    /// ms with a batch handed to the GPU and not finished, and since when that has been so.
    time_gpu_ms: u64,
    gpu_since: Option<u64>,
    /// ms of that with entries on the ring that the GPU had not fetched, and the longest
    /// time between two finished batches while one was owed.
    time_unfetched_ms: u64,
    unfetched: bool,
    time_batch_ms: u64,
    /// ms with a batch begun that stood still at a full ring, how often one stopped there,
    /// and the most entries the GPU still had to fetch.
    time_parked_ms: u64,
    parked_since: Option<u64>,
    time_parks: u64,
    most_pending: u32,
    /// Parks because no slot for the service's own methods was free.
    time_no_slot: u64,
    trace: Trace,
    /// Batches finished at the last pass, and since when.
    batch_at: (u64, u64),
    /// The newest address ranges taken off this lane (start, end, tick), for a fault's line.
    unbound: Unbound,
    time_wait_ms: u64,
    time_waits: u64,
    time_late_wakes: u64,
    behind_since: u64,
    behind_mark: u64,
}

struct ServiceRings<'s> {
    contexts: &'s [Option<Context>; MAX_CONTEXTS],
    page_base: usize,
}

impl ServiceRings<'_> {
    fn index_for_slot(&self, slot: usize) -> Option<usize> {
        self.contexts.iter().position(|c| c.is_some_and(|c| c.slot == slot))
    }
}

impl Rings for ServiceRings<'_> {
    fn tail(&self, slot: usize) -> u32 {
        let Some(k) = self.index_for_slot(slot) else { return 0 };
        // SAFETY: the page is this service's; the program writes it through its loan.
        unsafe { dekker::load_tail(addr_of!((*ring_page(self.page_base + k)).tail)) }
    }

    fn copy(&self, slot: usize, index: u32) -> Option<Op> {
        let k = self.index_for_slot(slot)?;
        let at = index as usize % ring::RECORDS;
        // SAFETY: one volatile copy; the record is checked only after it.
        let record = unsafe { addr_of!((*ring_page(self.page_base + k)).records[at]).read_volatile() };
        Some(match record.request()? {
            ring::Request::Exec { va, bytes, no_prefetch } => Op::Exec { va, bytes, no_prefetch },
            ring::Request::Bind { va, object, offset, bytes, kind } => {
                Op::Bind { va, object, offset, bytes, kind }
            }
            ring::Request::Unbind { va, bytes } => Op::Unbind { va, bytes },
            ring::Request::Sparse { va, bytes, on } => Op::Sparse { va, bytes, on },
            ring::Request::Wait { context, point } => Op::Wait { context, point },
            ring::Request::Seal { point } => Op::Seal { point },
        })
    }
}

struct ServiceGpu<'s, 'a, 'x, 'y> {
    caller_pd: u32,
    session: &'s mut Session<'x, 'y>,
    channel: &'s mut V3FixtureChannel<'a>,
    lane: Option<ProgramSlot>,
    bar0: &'s mut Bar0,
    clock: &'s mut GuardClock,
    vas: &'s mut DynamicVas,
    pins: &'s mut PinTable,
    contexts: &'s [Option<Context>; MAX_CONTEXTS],
    sealed: [u64; MAX_CONTEXTS],
    published: [bool; MAX_CONTEXTS],
    /// Milliseconds this kick spent waiting in room() for the GPU to fetch.
    room_ms: u64,
    /// See [`Service::caching`].
    caching: &'s mut bool,
    unbound: &'s mut Unbound,
    /// The serve loop resumes parked batches (`resume_parked`).
    may_park: bool,
}

impl ServiceGpu<'_, '_, '_, '_> {
    fn index_for_slot(&self, slot: usize) -> Option<usize> {
        self.contexts.iter().position(|c| c.is_some_and(|c| c.slot == slot))
    }

    /// Makes room for one entry plus the batch's release. A batch longer than the
    /// ring (x17 v607: a wgpu frame, then `drained=Lost(2)`) used to lose its
    /// context; now what is staged is published and the GPU is given up to a
    /// second to fetch it.
    fn room(&mut self) -> Result<(), ()> {
        let first = sex_pdx::get_ticks();
        let mut since = first;
        let mut said = first;
        let mut last_get = u32::MAX;
        loop {
            match self.channel.has_room(self.bar0, 2) {
                Ok(true) => {
                    self.room_ms += sex_pdx::get_ticks().wrapping_sub(first);
                    return Ok(());
                }
                Ok(false) => {}
                Err(e) => {
                    log!("{} phase=ring_room reason={:?}", LABEL, e);
                    return Err(());
                }
            }
            // SAFETY: every staged entry names pages whose bindings stay live until
            // the channel's work has completed (as for `release`).
            unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
            if let Err(error) = lane_events(self.session, self.bar0, self.clock, self.lane) {
                log!("{} phase=ring_wait_events reason={:?} waited_ms={}", LABEL, error,
                    sex_pdx::get_ticks().wrapping_sub(first));
                return Err(());
            }
            let now = sex_pdx::get_ticks();
            let state = self.channel.fifo_state(self.bar0);
            // The deadline restarts whenever the GPU fetches: a slow frame is not a hang.
            if let Ok((get, _, _)) = state {
                if get != last_get {
                    last_get = get;
                    since = now;
                }
            }
            if now.wrapping_sub(said) >= PROBE_MS {
                said = now;
                self.say_ring("ring_wait", state, now.wrapping_sub(first), now.wrapping_sub(since));
            }
            if now.wrapping_sub(since) > ROOM_MS {
                self.say_ring("ring_full", state, now.wrapping_sub(first), now.wrapping_sub(since));
                return Err(());
            }
            sex_pdx::sys_yield();
        }
    }

    /// One line on a ring the service is waiting for: fetch indices, the entry the
    /// GPU is in, PGRAPH status and every context's completed/sealed point.
    fn say_ring(&mut self, phase: &str, state: Result<(u32, u32, u64), sex_gpu_nv::Error>, waited: u64, still: u64) {
        let mut line = alloc::string::String::new();
        for k in 0..MAX_CONTEXTS {
            let Some(c) = self.contexts[k] else { continue };
            if c.is_bind { continue; }
            let word = self.channel.release_word_for(k).unwrap_or(0);
            let done = push::extend(self.sealed[k], word.wrapping_sub(c.base));
            let _ = core::fmt::Write::write_fmt(&mut line, format_args!(" ctx{}={}/{}", k, done, self.sealed[k]));
        }
        let pgraph = sex_gpu_nv::Mmio::read(&mut *self.bar0, PGRAPH_STATUS);
        match state {
            Ok((get, put, entry)) => log!(
                "{} phase={} get={} put={} staged_put={} entry={:#018x} va={:#x} dwords={} pgraph_status={:#010x} waited_ms={} unmoved_ms={}{}",
                LABEL, phase, get, put, self.channel.put(), entry,
                (entry & 0xffff_fffc) | (((entry >> 32) & 0xff) << 32), (entry >> 42) & 0x1f_ffff,
                pgraph, waited, still, line.as_str()
            ),
            Err(error) => log!(
                "{} phase={} fifo_state=Err({:?}) staged_put={} pgraph_status={:#010x} waited_ms={}{}",
                LABEL, phase, error, self.channel.put(), pgraph, waited, line.as_str()
            ),
        }
    }
}

/// Events of [`Trace`]: about two of Fernbank's frames.
const TRACE_KEPT: usize = 48;

/// The newest events of a lane, for one line a second: `s` a batch handed over whole and
/// `d` a batch seen done (with the count of both), `p` a batch stopped at a full ring and
/// `g` it went on (with the entries the GPU still had to fetch).
struct Trace {
    events: [(u64, char, u64); TRACE_KEPT],
    next: usize,
}

impl Trace {
    fn add(&mut self, tick: u64, what: char, value: u64) {
        self.events[self.next % TRACE_KEPT] = (tick, what, value);
        self.next = self.next.wrapping_add(1);
    }

    fn oldest_first(&self) -> impl DoubleEndedIterator<Item = &(u64, char, u64)> {
        let (new, old) = self.events.split_at(self.next % TRACE_KEPT);
        old.iter().chain(new).filter(|event| event.1 != ' ')
    }

    fn last_park(&self) -> char {
        self.oldest_first().rev().map(|event| event.1).find(|what| matches!(what, 'p' | 'g')).unwrap_or('g')
    }

    fn line(&self, now: u64) -> alloc::string::String {
        let mut line = alloc::string::String::new();
        for (tick, what, value) in self.oldest_first() {
            let _ = core::fmt::Write::write_fmt(&mut line, format_args!(" {}:{}{}", now.wrapping_sub(*tick), what, value));
        }
        line
    }
}

/// How long a full ring may go without the GPU fetching an entry before the
/// batch's context is lost (restarts whenever GPFIFO get moves).
const ROOM_MS: u64 = 10_000;
/// NV_PGRAPH_STATUS (Nouveau gf100_gr_status): bit 0 busy, rest per unit.
const PGRAPH_STATUS: u32 = 0x400700;
/// How long the GPU may fetch nothing while work is published before the channel is lost.
const STALL_MS: u64 = 5_000;
/// How often kick() looks at the channel's fetch state and every context's progress.
const PROBE_MS: u64 = 1_000;
/// Longest single sleep of a held wait or drain; the completion interrupt
/// normally ends it sooner.
const WAIT_SLEEP_MS: u64 = 2;

impl Gpu for ServiceGpu<'_, '_, '_, '_> {
    /// One entry and what goes around a batch fit. If not, what is staged goes to the GPU so
    /// that it makes room, and the batch goes on when the serve loop comes round again:
    /// the other programs' calls are not kept waiting for this one's full ring.
    fn has_room(&mut self) -> bool {
        if !self.may_park || !matches!(self.channel.has_room(self.bar0, 4), Ok(false)) {
            return true; // room, or an error that room() reports
        }
        // SAFETY: as in `room`.
        unsafe { self.channel.publish(self.bar0) }.is_err()
    }

    fn begin(&mut self) -> Result<(), ()> {
        if *self.caching {
            // The program wrote its data before it handed the batch over.
            self.room()?;
            self.channel.stage_service(self.bar0, &push::forget_cpu_memory()).map_err(|_| ())?;
        }
        Ok(())
    }

    fn exec(&mut self, _: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()> {
        // The GPU would fault fetching it, and GSP-RM's recovery from that has taken a long
        // job of another program with it (Fernbank, x17 v627 to v631).
        if self.vas.has_dynamic_pool() && !self.pins.covers(self.caller_pd, va, u64::from(bytes)) {
            log!("{} phase=exec_refused caller={} va={:#x} bytes={:#x} why=not_bound", LABEL, self.caller_pd, va, bytes);
            return Err(());
        }
        let entry = push::exec_entry(va, bytes, no_prefetch).ok_or(())?;
        self.room()?;
        self.channel.stage_entry(self.bar0, entry).map_err(|_| ())
    }

    fn acquire(&mut self, slot: usize, waited: usize, point: u64) -> Result<(), ()> {
        let k_self = self.index_for_slot(slot).ok_or(())?;
        let self_ctx = self.contexts[k_self].ok_or(())?;
        let k = self.index_for_slot(waited).ok_or(())?;
        let ctx = self.contexts[k].ok_or(())?;
        if ctx.owner_pd != self_ctx.owner_pd {
            return Err(());
        }
        // Bind contexts finish synchronously on CPU before SEAL completes.
        if ctx.is_bind {
            return Ok(());
        }
        let va = self.channel.release_va_for(k).ok_or(())?;
        let payload = ctx.base.wrapping_add(point as u32);
        let words = push::acquire(va, u64::from(payload)).ok_or(())?;
        self.room()?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())
    }

    fn release(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let k = self.index_for_slot(slot).ok_or(())?;
        let ctx = self.contexts[k].ok_or(())?;
        let va = self.channel.release_va_for(k).ok_or(())?;
        let payload = ctx.base.wrapping_add(point as u32);
        let words = push::release(va, u64::from(payload)).ok_or(())?;
        if *self.caching {
            self.room()?;
            self.channel.stage_service(self.bar0, &push::write_back()).map_err(|_| ())?;
        }
        self.room()?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        // SAFETY: every staged entry names mapped pages whose bindings stay
        // live until the channel's work has completed.
        unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
        self.sealed[k] = point;
        self.published[k] = true;
        Ok(())
    }

    /// Bind contexts: their table writes and TLB flush completed synchronously.
    fn release_now(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let k = self.index_for_slot(slot).ok_or(())?;
        let ctx = self.contexts[k].ok_or(())?;
        if !ctx.is_bind {
            return Err(());
        }
        self.sealed[k] = point;
        Ok(())
    }

    fn completed(&self, slot: usize) -> u64 {
        let Some(k) = self.index_for_slot(slot) else { return 0 };
        let Some(ctx) = self.contexts[k] else { return 0 };
        if ctx.is_bind {
            self.sealed[k]
        } else {
            let word = self.channel.release_word_for(k).unwrap_or(0);
            push::extend(self.sealed[k], word.wrapping_sub(ctx.base))
        }
    }

    fn object_bytes(&self, object: u64) -> Option<u64> {
        self.pins
            .get(object)
            .filter(|p| p.caller == self.caller_pd)
            .map(|p| p.pages * PAGE)
    }

    fn bind(&mut self, va: u64, object: u64, offset: u64, bytes: u64, kind: u32) -> Result<(), ()> {
        let cached = kind & ring::BIND_CACHED != 0;
        let kind = u8::try_from(kind & !ring::BIND_CACHED).map_err(|_| ())?;
        let pin = self
            .pins
            .get(object)
            .filter(|p| p.caller == self.caller_pd)
            .ok_or(())?;
        if !self.pins.may_bind(object, va, offset) {
            log!("{} phase=bind_refused object={} va={:#x} offset={:#x} why=not_its_address", LABEL, object, va, offset);
            return Err(());
        }
        let owned = pin.device_address..pin.device_address + pin.pages * PAGE;
        // Record metadata first (validates range & capacity); roll back on HW error.
        let result = if pin.is_vram {
            unsafe {
                self.vas.map_vram(
                    self.bar0,
                    self.clock,
                    va,
                    bytes / PAGE,
                    pin.device_address + offset,
                    owned,
                    kind,
                )
            }
        } else if cached {
            *self.caching = true;
            unsafe {
                self.vas.map_cached(
                    self.bar0,
                    self.clock,
                    va,
                    bytes / PAGE,
                    pin.device_address + offset,
                    owned,
                    kind,
                )
            }
        } else {
            unsafe {
                self.vas.map_coherent(
                    self.bar0,
                    self.clock,
                    va,
                    bytes / PAGE,
                    pin.device_address + offset,
                    owned,
                    kind,
                )
            }
        };
        log!(
            "{} phase=bind object={} va={:#x} bytes={:#x} kind={} aperture={} cached={} addr={:#x} result={:?}",
            LABEL,
            object,
            va,
            bytes,
            kind,
            if pin.is_vram { "vram" } else { "sysmem" },
            (cached && !pin.is_vram) as u8,
            pin.device_address + offset,
            result
        );
        result.map_err(|_| ())?;
        self.pins.record_bind(va, bytes, object).inspect_err(|()| {
            log!("{} phase=bind_refused object={} va={:#x} bytes={:#x} mappings={}", LABEL, object, va, bytes,
                self.pins.mapping_count());
        })
    }

    fn unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        if self.pins.record_unbind_for(self.caller_pd, va, bytes).is_err() {
            log!("{} phase=unbind_refused va={:#x} bytes={:#x} mappings={}", LABEL, va, bytes, self.pins.mapping_count());
            return Err(());
        }
        self.unbound.note(va, va + bytes);
        let pins = &self.pins;
        let result = unsafe {
            self.vas
                .unmap_range(self.bar0, self.clock, va, bytes / PAGE, |p| pins.is_sparse(p))
        };
        log!(
            "{} phase=unbind va={:#x} bytes={:#x} result={:?}",
            LABEL,
            va,
            bytes,
            result
        );
        result.map_err(|_| ())?;
        if *self.caching {
            super::program_channel::empty_l2(self.bar0, self.clock).map_err(|_| ())?;
        }
        Ok(())
    }

    fn sparse(&mut self, va: u64, bytes: u64, on: bool) -> Result<(), ()> {
        if self.pins.record_sparse_for(self.caller_pd, va, bytes, on).is_err() {
            log!("{} phase=sparse_refused va={:#x} bytes={:#x} on={}", LABEL, va, bytes, on as u8);
            return Err(());
        }
        let pins = &self.pins;
        let result = unsafe {
            self.vas
                .apply_sparse(self.bar0, self.clock, va, bytes / PAGE, on, |p| pins.is_mapped(p))
        };
        log!(
            "{} phase=sparse va={:#x} bytes={:#x} on={} result={:?}",
            LABEL,
            va,
            bytes,
            on as u8,
            result
        );
        result.map_err(|_| ())
    }
}

impl<'a> Service<'a> {
    pub(super) fn boxed(
        channel: V3FixtureChannel<'a>,
        epoch: u64,
        tables: Tables,
        hardware: u64,
        pool: Option<alloc::boxed::Box<PageTablePool>>,
        irq: Option<NonstallIrq>,
    ) -> alloc::boxed::Box<Self> {
        let vas = DynamicVas::boxed(tables.local.clone(), tables.root, pool);
        let queues = if vas.has_dynamic_pool() {
            Queues::new(Ranges {
                usable: (VA_USABLE_START, VA_USABLE_END),
                replay: (VA_REPLAY_START, VA_REPLAY_END),
                own: (VA_OWN_START, VA_OWN_END),
            })
            .with_extra_range((LEGACY_BIND_START, LEGACY_BIND_END))
        } else {
            let (start, end) = channel.exec_span().unwrap_or((LEGACY_BIND_START, LEGACY_BIND_END));
            Queues::new(Ranges {
                usable: (start, end),
                replay: (LEGACY_BIND_START, LEGACY_BIND_END),
                own: (0, 0),
            })
        };
        // Advertise ENGINE_BIND in NVK_DEVICE_INFO so Mesa NVK admits the device.
        super::NVK_DEVICE_INFO.enable_bind_engine();
        let wait_doorbell = WaitDoorbell::detect();
        log!(
            "{} phase=ready epoch={} usable={:#x}..{:#x} bind={:#x}..{:#x} release_va={:#x} put={} tables={:#x}..{:#x} root={:#x} dynamic_vas={} msi={} large_window={}",
            LABEL,
            epoch,
            if vas.has_dynamic_pool() { VA_USABLE_START } else { LEGACY_BIND_START },
            if vas.has_dynamic_pool() { VA_USABLE_END } else { LEGACY_BIND_END },
            LEGACY_BIND_START,
            LEGACY_BIND_END,
            channel.release_va(),
            channel.put(),
            tables.local.start,
            tables.local.end,
            tables.root,
            vas.has_dynamic_pool() as u8,
            irq.is_some() as u8,
            dma_lend::LARGE_PDS.contains(&n::GPU_PD) as u8
        );
        log!(
            "{} phase=engines hardware={:#x} bind=1 max_contexts={} max_clients={} wait_backend={:?}",
            LABEL, hardware, MAX_CONTEXTS, MAX_CLIENTS, wait_doorbell.backend()
        );
        alloc::boxed::Box::new(Self {
            channel,
            queues,
            epoch,
            clients: [None; MAX_CLIENTS],
            contexts: [None; MAX_CONTEXTS],
            pins: PinTable::boxed(),
            vas,
            hardware,
            released: [0; MAX_CONTEXTS],
            next_ctx_seq: 1,
            irq,
            wait_doorbell,
            vram: None,
            wash: None,
            caching: false,
            slot: None,
            dead: false,
            stopped: false,
            page_base: 0,
            kick_count: 0,
            wait_done_count: 0,
            stall_get: u32::MAX,
            stall_since: 0,
            stuck_at: (u32::MAX, 0),
            stuck_since: 0,
            wait_agains: 0,
            probe_at: 0,
            time_bind_ms: 0,
            time_queue_ms: 0,
            time_room_ms: 0,
            time_kicks: 0,
            time_kick_tsc: 0,
            time_gpu_ms: 0,
            gpu_since: None,
            time_unfetched_ms: 0,
            unfetched: false,
            time_batch_ms: 0,
            time_parked_ms: 0,
            parked_since: None,
            time_parks: 0,
            most_pending: 0,
            time_no_slot: 0,
            trace: Trace { events: [(0, ' ', 0); TRACE_KEPT], next: 0 },
            batch_at: (0, 0),
            unbound: Unbound { ranges: [(0, 0, 0); UNBOUND_KEPT], next: 0 },
            waiters: [None; MAX_CLIENTS],
            live: false,
            awake: false,
            stalled_tail: [None; MAX_CONTEXTS],
            slept_out: false,
            behind: false,
            park_get: u32::MAX,
            park_since: 0,
            time_wait_ms: 0,
            time_waits: 0,
            time_late_wakes: 0,
            behind_since: 0,
            behind_mark: u64::MAX,
        })
    }

    /// Put this service on arena lane `lane` (its own ring/status pages).
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn on_lane(mut self: alloc::boxed::Box<Self>, lane: usize) -> alloc::boxed::Box<Self> {
        assert!(lane < MAX_LANES);
        self.page_base = lane * MAX_CONTEXTS;
        self
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn attach_vram_pool(&mut self, pool: SharedVram, slot: ProgramSlot) {
        log!(
            "{} phase=vram_pool slot={} base={:#x} bytes={:#x}",
            LABEL,
            slot.index(),
            pool.borrow().pool().start,
            pool.borrow().total_bytes()
        );
        self.slot = Some(slot);
        self.vram = Some((pool, slot));
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn set_irq_masked(&mut self, bar0: &mut Bar0, masked: bool) {
        if let Some(irq) = self.irq {
            if masked {
                irq.route.quiesce(bar0);
                let _ = device::irq_mask(n::SLOT, 0);
            } else {
                let _ = irq.route.prepare(bar0);
                let _ = device::irq_take();
                irq.route.arm(bar0);
                let _ = device::irq_unmask(n::SLOT, 0);
            }
        }
    }

    fn completed(&self, k: usize) -> u64 {
        let Some(c) = self.contexts[k] else { return 0 };
        let sealed = self.queues.sealed(c.slot).unwrap_or(0);
        if c.is_bind {
            sealed
        } else {
            let word = self.channel.release_word_for(k).unwrap_or(0);
            push::extend(sealed, word.wrapping_sub(c.base))
        }
    }

    fn publish_status(&self) {
        for k in 0..MAX_CONTEXTS {
            let Some(c) = &self.contexts[k] else { continue };
            let s = status_page(self.page_base + k);
            let lost = if self.dead { LOST_FAULT } else { self.queues.lost(c.slot).unwrap_or(0) };
            let awake = if lost == 0 && self.awake {
                dekker::AWAKE_ACTIVE
            } else {
                dekker::AWAKE_SLEEPING
            };
            // SAFETY: the status page is written only here; the program's alias is read-only.
            unsafe {
                addr_of_mut!((*s).head).write_volatile(self.queues.head(c.slot).unwrap_or(0));
                addr_of_mut!((*s).completed).write_volatile(self.completed(k));
                addr_of_mut!((*s).lost).write_volatile(lost);
                dekker::store_awake(addr_of_mut!((*s).awake), awake);
            }
        }
    }

    fn ring_tail(&self, k: usize) -> u32 {
        // SAFETY: the ring page belongs to this service's arena; the program writes `tail` via its loan.
        unsafe { dekker::load_tail(addr_of!((*ring_page(self.page_base + k)).tail)) }
    }

    fn expected_tail(&self, k: usize, slot: usize) -> u32 {
        self.stalled_tail[k].unwrap_or_else(|| self.queues.head(slot).unwrap_or(0))
    }

    /// Appends every active context's Dekker ring/status descriptor on this lane to
    /// `out[used..]` and returns the new length.
    pub(super) fn push_dekker_slots(&self, out: &mut [dekker::DekkerSlot], mut used: usize) -> usize {
        for k in 0..MAX_CONTEXTS {
            let Some(c) = &self.contexts[k] else { continue };
            if used >= out.len() {
                break;
            }
            let alive = !self.dead && self.queues.lost(c.slot).unwrap_or(1) == 0;
            // SAFETY: ring_page and status_page derive non-null aligned pointers
            // into this service's owned arena pages for active slot `self.page_base + k`.
            let (ring_tail, status_awake) = unsafe {
                (
                    addr_of!((*ring_page(self.page_base + k)).tail),
                    addr_of_mut!((*status_page(self.page_base + k)).awake),
                )
            };
            out[used] = dekker::DekkerSlot {
                ring_tail,
                status_awake,
                expected_tail: self.expected_tail(k, c.slot),
                alive,
            };
            used += 1;
        }
        used
    }

    pub(super) fn set_awake_flag(&mut self, awake: bool) {
        self.awake = awake && !self.dead;
    }

    /// Publish `Status.awake = 1` (`SeqCst`) on every live context of this lane
    /// (and `0` on any dead/lost context).
    pub(super) fn mark_awake(&mut self) {
        self.set_awake_flag(true);
        let mut slots = [dekker::DekkerSlot::EMPTY; MAX_CONTEXTS];
        let n = self.push_dekker_slots(&mut slots, 0);
        // SAFETY: every slot points to this lane's owned arena ring/status pages.
        unsafe { dekker::dekker_mark_awake(&slots[..n]) };
    }

    /// Clear `Status.awake = 0` (`SeqCst`) + `fence(SeqCst)` before an internal
    /// blocking wait (e.g. `wait_step` during `WaitPoint` or `CtxDestroy`).
    pub(super) fn disarm_awake(&mut self) {
        if !self.awake {
            return;
        }
        self.set_awake_flag(false);
        let mut slots = [dekker::DekkerSlot::EMPTY; MAX_CONTEXTS];
        let n = self.push_dekker_slots(&mut slots, 0);
        // SAFETY: every slot points to this lane's owned arena ring/status pages.
        unsafe { dekker::dekker_arm_sleep(&slots[..n]) };
    }

    /// Single-lane `SeqCst` Dekker sleep handshake. Returns `SleepDecision::HasWork`
    /// (with `Status.awake = 1` restored) if any live context has new ring records.
    pub(super) fn prepare_sleep(&mut self) -> dekker::SleepDecision {
        let mut slots = [dekker::DekkerSlot::EMPTY; MAX_CONTEXTS];
        let n = self.push_dekker_slots(&mut slots, 0);
        // SAFETY: every slot points to this lane's owned arena ring/status pages.
        let decision = unsafe { dekker::dekker_prepare_sleep(&slots[..n]) };
        self.set_awake_flag(decision == dekker::SleepDecision::HasWork);
        decision
    }

    #[cfg_attr(all(feature = "nvk-submit-service", not(feature = "nvk-program-service")), allow(dead_code))]
    pub(super) fn is_caching(&self) -> bool {
        self.caching
    }

    /// Whether any active, non-lost context on this lane has unconsumed ring records.
    #[cfg_attr(all(feature = "nvk-submit-service", not(feature = "nvk-program-service")), allow(dead_code))]
    pub(super) fn has_pending_ring(&self) -> bool {
        if self.dead {
            return false;
        }
        (0..MAX_CONTEXTS).any(|k| {
            self.contexts[k].is_some_and(|c| {
                self.queues.lost(c.slot).unwrap_or(1) == 0
                    && self.ring_tail(k) != self.expected_tail(k, c.slot)
            })
        })
    }

    /// Poll and drain every active, non-lost context whose `Ring.tail` advanced past
    /// its last consumed/observed index (handling 0-`Kick` submissions while `awake == 1`).
    pub(super) fn poll_rings(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
    ) -> bool {
        if self.dead {
            return false;
        }
        let mut drained_any = false;
        for k in 0..MAX_CONTEXTS {
            let Some(c) = self.contexts[k] else { continue };
            if self.queues.lost(c.slot).unwrap_or(1) != 0 {
                continue;
            }
            let tail = self.ring_tail(k);
            let expected = self.expected_tail(k, c.slot);
            if tail != expected {
                drained_any = true;
                let _ = self.kick(session, bar0, clock, c.owner_pd, c.slot);
            }
        }
        drained_any
    }

    /// Republishes every context's status page from the GPU's release words, for
    /// clients that only poll it (vkGetFenceStatus, zero-timeout waits: DXVK and
    /// VKD3D) and never kick or WAIT_POINT again. Returns whether any hardware
    /// context still has work in flight, so the serve loop can look again soon.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn refresh_status(&self) -> bool {
        self.publish_status();
        !self.dead && (0..MAX_CONTEXTS).any(|k| {
            self.contexts[k].is_some_and(|c| {
                !c.is_bind && self.completed(k) < self.queues.sealed(c.slot).unwrap_or(0)
            })
        })
    }

    /// [`Self::refresh_status`], and adds up how long the GPU has owed this lane work. A
    /// program that waits long while `gpu_ms` stays well below the window's length leaves
    /// the GPU idle between its batches.
    ///
    /// `unfetched_ms` is the part of it in which the GPU had not even fetched all entries:
    /// near `gpu_ms` with short batches means that it did not hear the doorbell.
    pub(super) fn count_gpu_time(&mut self, bar0: &mut Bar0) -> bool {
        let owes = self.refresh_status();
        let now = sex_pdx::get_ticks();
        let done = (0..MAX_CONTEXTS).fold(0u64, |sum, k| sum.wrapping_add(self.completed(k)));
        if let Some(since) = self.gpu_since {
            let ms = now.wrapping_sub(since);
            self.time_gpu_ms += ms;
            if self.unfetched {
                self.time_unfetched_ms += ms;
            }
            self.time_batch_ms = self.time_batch_ms.max(now.wrapping_sub(self.batch_at.1));
        }
        if done != self.batch_at.0 {
            self.trace.add(now, 'd', done);
        }
        if done != self.batch_at.0 || self.gpu_since.is_none() {
            self.batch_at = (done, now);
        }
        if let Some(since) = self.parked_since {
            self.time_parked_ms += now.wrapping_sub(since);
        }
        self.parked_since = self.queues.midway().map(|_| now);
        self.gpu_since = owes.then_some(now);
        self.unfetched = owes && self.fifo(bar0).is_some_and(|(get, put, _)| get != put);
        owes
    }

    /// What this lane knows about the address a fault names: whether it is mapped, and how
    /// long ago it was taken off, if that is among the last [`UNBOUND_KEPT`] times.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn say_address(&self, va: u64) {
        let page = va & !(PAGE - 1);
        let ago = self.unbound.ranges.iter().filter(|(start, end, _)| (*start..*end).contains(&page))
            .map(|(.., tick)| sex_pdx::get_ticks().wrapping_sub(*tick)).min();
        log!("{} phase=fault_at va={:#x} mapped={} unbound_ms_ago={:?}", LABEL, va, self.pins.is_mapped(page) as u8, ago);
    }

    /// Called once by a serve loop that runs [`Self::finish_waits`] and
    /// [`Self::idle`] on every pass: contexts made from here on tell their
    /// program it may watch the status page instead of calling WAIT_POINT.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn set_live(&mut self) {
        self.live = true;
    }

    /// Takes a WAIT_POINT that must wait; `finish_waits` replies to it. False:
    /// not such a call, or it can be answered now, so [`Self::handle`] takes it.
    /// Drains any unconsumed 0-`Kick` ring records for the target context first so
    /// sealed work submitted while `awake == 1` is deferred cleanly without a false
    /// `kick_missed` or spurious `WAIT_AGAIN`.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn defer_wait(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        m: &PdxMessage,
    ) -> bool {
        let Ok(call) = v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] }) else {
            return false;
        };
        let v3::Call::WaitPoint { context, point } = call else { return false };
        if !self.live || self.dead || !v3::pd_may(&call, m.caller_pd) {
            return false;
        }
        let Some((k, c)) = self.context_for(m, context) else { return false };
        if self.queues.lost(c.slot).unwrap_or(1) == 0
            && point > self.queues.sealed(c.slot).unwrap_or(0)
            && self.ring_tail(k) != self.expected_tail(k, c.slot)
        {
            let _ = self.kick(session, bar0, clock, c.owner_pd, c.slot);
        }
        if self.queues.lost(c.slot).unwrap_or(1) != 0
            || (point > self.queues.sealed(c.slot).unwrap_or(0) && !self.behind)
            || self.completed(k) >= point
            || self.waiters.iter().flatten().any(|w| w.caller == m.caller_pd)
        {
            return false;
        }
        let Some(free) = self.waiters.iter_mut().find(|w| w.is_none()) else { return false };
        *free = Some(Waiter { caller: m.caller_pd, token: context, point, since: sex_pdx::get_ticks() });
        true
    }

    /// Goes on with batches that stopped at a full ring, then with contexts that had to
    /// stand behind them. Returns whether some work is still parked.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn resume_parked(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
    ) -> bool {
        if self.dead || !self.behind {
            return false;
        }
        let now = sex_pdx::get_ticks();
        // The deadline restarts whenever the GPU fetches: a slow frame is not a hang.
        if let Ok((get, put, _)) = self.channel.fifo_state(bar0) {
            if get == put || get != self.park_get {
                self.park_get = get;
                self.park_since = now;
            }
        }
        let first = self.queues.midway();
        if now.wrapping_sub(self.park_since) > ROOM_MS {
            if let Some(slot) = first {
                log!("{} phase=ring_full parked=1 slot={} unmoved_ms={}", LABEL, slot, now.wrapping_sub(self.park_since));
                self.queues.give_up(slot);
            }
            self.park_since = now;
        }
        let mut order = [None; MAX_CONTEXTS + 1];
        order[0] = first;
        for (at, c) in order[1..].iter_mut().zip(&self.contexts) {
            *at = c.map(|c| c.slot).filter(|slot| Some(*slot) != first);
        }
        self.behind = false;
        for slot in order.into_iter().flatten() {
            let Some((k, c)) = (0..MAX_CONTEXTS).find_map(|k| self.contexts[k].filter(|c| c.slot == slot).map(|c| (k, c))) else {
                continue;
            };
            if self.queues.lost(slot).unwrap_or(1) == 0 {
                self.stalled_tail[k] = None;
                self.drain_slot(session, bar0, clock, c.owner_pd, slot);
            }
        }
        self.publish_status();
        self.behind
    }

    /// Answers every owed WAIT_POINT that is done, lost or past its bound.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn finish_waits(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
    ) {
        if self.waiters.iter().all(Option::is_none) {
            return;
        }
        let faulted = if self.dead { None } else { lane_events(session, bar0, clock, self.slot).err() };
        if let Some(error) = &faulted {
            log!("{} phase=wait_events reason={:?}", LABEL, error);
        }
        self.publish_status();
        for i in 0..MAX_CLIENTS {
            let Some(w) = self.waiters[i] else { continue };
            let waited = sex_pdx::get_ticks().wrapping_sub(w.since);
            let at = (0..MAX_CONTEXTS)
                .find_map(|k| self.contexts[k].filter(|c| c.token == w.token).map(|c| (k, c.slot)));
            let answer = match at {
                None => v3::STALE,
                Some(_) if self.dead || faulted.is_some() => v3::LOST,
                Some((_, slot)) if self.queues.lost(slot).unwrap_or(1) != 0 => v3::LOST,
                Some((k, _)) if self.completed(k) >= w.point => {
                    self.time_late_wakes += u64::from(self.slept_out);
                    v3::WAIT_DONE
                }
                Some(_) if waited >= WAIT_BOUND_MS => v3::WAIT_AGAIN,
                Some(_) => continue,
            };
            self.waiters[i] = None;
            self.time_wait_ms += waited;
            self.time_waits += 1;
            let _ = sex_pdx::pdx_reply(w.caller, answer);
        }
    }

    /// This lane's channel faulted. Every program on it learns that it is lost, now,
    /// from its status page; other lanes are not touched.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn mark_dead(&mut self) {
        self.dead = true;
        self.awake = false;
        self.publish_status();
    }

    /// The faulted channel is verified stopped and freed: its programs' memory can go back.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn mark_stopped(&mut self) {
        self.stopped = true;
    }

    /// Program memory still lent to the GPU through this lane.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn loans(&self) -> usize {
        self.pins.pin_count()
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn fifo(&self, bar0: &mut Bar0) -> Option<(u32, u32, u64)> {
        self.channel.fifo_state(bar0).ok()
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn ring_again(&mut self, bar0: &mut Bar0) -> Result<(), sex_gpu_nv::Error> {
        // SAFETY: names only entries that are already published.
        unsafe { self.channel.ring_again(bar0) }
    }

    /// How long this lane has owed work without the GPU fetching an entry or finishing a
    /// point; 0 when it owes nothing.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn stuck_ms(&mut self, bar0: &mut Bar0) -> u64 {
        let owes = self.refresh_status();
        let done = (0..MAX_CONTEXTS).fold(0u64, |sum, k| sum.wrapping_add(self.completed(k)));
        let at = (self.fifo(bar0).map_or(u32::MAX, |(get, ..)| get), done);
        let now = sex_pdx::get_ticks();
        if !owes || at != self.stuck_at {
            self.stuck_at = at;
            self.stuck_since = now;
        }
        now.wrapping_sub(self.stuck_since)
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn is_behind(&self) -> bool {
        self.behind && !self.dead
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn has_waiters(&self) -> bool {
        self.waiters.iter().any(Option::is_some)
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn serves(&self, pd: u32) -> bool {
        self.client_idx(pd).is_some()
    }

    /// The serve loop's sleep while the GPU owes work: up to 1 ms, ended early by
    /// a message or the completion interrupt. Some(true): it ran out. None: the
    /// clock or timer failed.
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn doze(&mut self, bar0: &mut Bar0, clock: &mut GuardClock) -> Option<bool> {
        self.wait_step(bar0, clock, 1)
    }

    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn set_slept_out(&mut self, slept_out: bool) {
        self.slept_out = slept_out;
    }

    fn client_idx(&self, caller: u32) -> Option<usize> {
        self.clients.iter().position(|c| c.is_some_and(|c| c.pd == caller))
    }

    /// Any program with a session here; not PD53's own (the desktop's).
    pub(super) fn any_client(&self) -> Option<u32> {
        self.clients.iter().flatten().map(|c| c.pd).find(|&pd| pd != INTERNAL)
    }

    /// Ends one program's session: its contexts drain for at most EXIT_DRAIN_MS each,
    /// then pins, binds and the boost go.
    pub(super) fn close_client(&mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0,
        clock: &mut GuardClock, pd: u32, why: &str) {
        self.close_session(session, bar0, clock, pd, why);
    }

    /// App clients only: PD53's own internal session (Organza) never keeps the GPU
    /// wanted or a release busy (x17 v530: every off refused with holds=1).
    pub(super) fn active_client_count(&self) -> usize {
        self.clients.iter().flatten().filter(|c| c.pd != INTERNAL).count()
    }

    fn context_for(&self, m: &PdxMessage, token: u64) -> Option<(usize, Context)> {
        if self.client_idx(m.caller_pd).is_none() {
            return None;
        }
        (0..MAX_CONTEXTS).find_map(|k| {
            self.contexts[k]
                .filter(|c| c.token == token && c.owner_pd == m.caller_pd)
                .map(|c| (k, c))
        })
    }

    fn ensure_watch(&mut self, caller: u32) -> Result<Option<u32>, u64> {
        // The service's own session (Organza for Display) has no run to watch.
        if caller == INTERNAL && self.client_idx(caller).is_some() {
            return Ok(None);
        }
        let Some(idx) = self.client_idx(caller) else {
            return Err(v3::STALE);
        };
        if let Some(client) = self.clients[idx].as_mut() {
            if client.task.is_none() {
                client.task = Some(sex_pdx::app_lifecycle::watch(caller)?);
            }
            Ok(client.task)
        } else {
            Err(v3::STALE)
        }
    }

    pub(super) fn max_pin_pages(&self) -> u64 {
        if self.vas.has_dynamic_pool() {
            MAX_PIN_PAGES
        } else {
            BIND_PAGES
        }
    }

    /// One v3 call. The caller is the PDX envelope's sender.
    pub(super) fn handle(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        m: PdxMessage,
    ) -> u64 {
        let call = match v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] }) {
            Ok(call) => call,
            Err(error) => return error,
        };
        if !v3::pd_may(&call, m.caller_pd) {
            log!("{} refused caller={} reason=sender", LABEL, m.caller_pd);
            return v3::DENIED;
        }
        let is_client = self.client_idx(m.caller_pd).is_some();
        let mine = |epoch: u64| is_client && epoch == self.epoch;
        if self.dead && is_client && matches!(call, v3::Call::CtxCreate { .. } | v3::Call::Kick { .. }
            | v3::Call::WaitPoint { .. } | v3::Call::VramAlloc { .. } | v3::Call::MemPin { .. })
        {
            return v3::LOST;
        }
        match call {
            v3::Call::Open => {
                if is_client {
                    self.epoch
                } else if let Some(idx) = self.clients.iter().position(Option::is_none) {
                    self.clients[idx] = Some(ClientSession {
                        pd: m.caller_pd,
                        task: None,
                        active_contexts: 0,
                        boosted: false,
                    });
                    log!(
                        "{} phase=client_open caller={} slot={} active_clients={}",
                        LABEL,
                        m.caller_pd,
                        idx,
                        self.active_client_count()
                    );
                    self.epoch
                } else {
                    v3::BUSY
                }
            }
            v3::Call::Close { epoch } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.close_session(session, bar0, clock, m.caller_pd, "close");
                0
            }
            v3::Call::CtxCreate { epoch, engines } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                let is_bind = engines == v3::ENGINE_BIND;
                if !is_bind && (engines == 0 || engines & !self.hardware != 0) {
                    return v3::UNSUPPORTED;
                }
                let Some(k) = self.contexts.iter().position(Option::is_none) else {
                    return v3::BUSY;
                };
                let token = self.create_context(m.caller_pd, k, engines, is_bind);
                if token != v3::DENIED && token != v3::BUSY && !is_bind {
                    if let Some(idx) = self.client_idx(m.caller_pd) {
                        let already_boosted = self.clients[idx].is_some_and(|c| c.boosted);
                        if !already_boosted {
                            let ok = if BOOSTS.load(Ordering::Relaxed) == 0 {
                                // NVIDIA's driver tells GSP-RM AC or battery at init on
                                // laptops; GSP picks its clock and power policy from it.
                                // The ACPI service reports it (POWER_SOURCE_OP). Not told
                                // yet: leave GSP's own default.
                                let source = crate::POWER_SOURCE.load(core::sync::atomic::Ordering::Relaxed);
                                if source != crate::POWER_UNKNOWN {
                                    let on_ac = source == crate::POWER_AC;
                                    let src = session.set_power_source(bar0, clock, on_ac);
                                    log!(
                                        "{} phase=power_source ac={} caller={} result={:?}",
                                        LABEL, on_ac as u8, m.caller_pd, src
                                    );
                                } else {
                                    log!("{} phase=power_source unknown caller={}", LABEL, m.caller_pd);
                                }
                                let res = session.set_perf_boost(
                                    bar0,
                                    clock,
                                    sex_gpu_nv::rm::PERF_BOOST_FLAG_BOOST,
                                    sex_gpu_nv::rm::PERF_BOOST_DURATION_INFINITE,
                                );
                                log!(
                                    "{} phase=perf_boost state=on caller={} result={:?}",
                                    LABEL, m.caller_pd, res
                                );
                                res.is_ok()
                            } else {
                                true
                            };
                            if ok {
                                if let Some(c) = self.clients[idx].as_mut() {
                                    c.boosted = true;
                                }
                                BOOSTS.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                token
            }
            v3::Call::CtxPage { context, which } => match self.context_for(&m, context) {
                Some((_, c)) if which == v3::PAGE_RING => c.ring_va,
                Some((_, c)) => c.status_va,
                None => v3::STALE,
            },
            v3::Call::CtxDestroy { context } => {
                let Some((k, c)) = self.context_for(&m, context) else {
                    return v3::STALE;
                };
                self.destroy_context(session, bar0, clock, k, c);
                0
            }
            v3::Call::Kick { context } => {
                let Some((_, c)) = self.context_for(&m, context) else {
                    return v3::STALE;
                };
                self.kick(session, bar0, clock, c.owner_pd, c.slot)
            }
            v3::Call::WaitPoint { context, point } => {
                let Some((k, c)) = self.context_for(&m, context) else {
                    return v3::STALE;
                };
                // Drain any unconsumed 0-Kick records waiting in this context's ring
                // before waiting or reporting WAIT_AGAIN, so submissions made while
                // `Status.awake == 1` are never misclassified as `kick_missed`.
                if !self.dead
                    && self.queues.lost(c.slot).unwrap_or(1) == 0
                    && self.ring_tail(k) != self.expected_tail(k, c.slot)
                {
                    let kicked = self.kick(session, bar0, clock, c.owner_pd, c.slot);
                    if kicked != 0 {
                        return kicked;
                    }
                }
                let started = sex_pdx::get_ticks();
                let answer = self.wait(session, bar0, clock, k, point);
                self.time_wait_ms += sex_pdx::get_ticks().wrapping_sub(started);
                self.time_waits += 1;
                answer
            }
            v3::Call::MemPin { epoch, address, pages } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.pin(m.caller_pd, address, pages)
            }
            v3::Call::MemUnpin { epoch, object } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.unpin(m.caller_pd, object)
            }
            v3::Call::Timestamp { epoch } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                match regs::read_ptimer_ns(bar0) {
                    Some(ns) => ns,
                    None => v3::LOST,
                }
            }
            v3::Call::VramAlloc { epoch, pages } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.vram_alloc(bar0, m.caller_pd, pages)
            }
            v3::Call::VramFree { epoch, object } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.vram_free(m.caller_pd, object)
            }
            v3::Call::VramUsed { epoch } => {
                if !mine(epoch) {
                    return v3::STALE;
                }
                self.vram.as_ref().map_or(0, |(pool, _)| pool.borrow().used_bytes())
            }
            v3::Call::Reset { .. } => {
                // The forced-reset test: end as a service that died holding the GPU
                // (the kernel parks the lease dirty and restarts this service, which
                // waits for the broker's power cycle). Answer first, so Spindle knows.
                // A driver_held GPU (NVIDIA entry, no broker) would stay dirty until the
                // next boot, so refuse there and change nothing.
                if !crate::BROKER_MANAGED.load(Ordering::Relaxed) {
                    log!("[nvidia.reset] phase=refused by={} reason=driver_held", m.caller_pd);
                    return v3::UNSUPPORTED;
                }
                log!("[nvidia.reset] phase=forced by={} lanes_open={}", m.caller_pd, (self.epoch != 0) as u8);
                self.disarm_awake();
                let _ = sex_pdx::pdx_reply(m.caller_pd, 0);
                sex_pdx::task_finish(9)
            }
            v3::Call::Telemetry { epoch } => {
                if epoch != 0 && epoch != self.epoch {
                    return v3::STALE;
                }
                let temp_c = regs::read_die_temp_mc(bar0)
                    .map(|mc| (mc / 1000).clamp(0, i32::from(u16::MAX)) as u16)
                    .unwrap_or(0);
                let (vram_used_mib, vram_total_mib) = match self.vram.as_ref() {
                    Some((pool, _)) => (
                        (pool.borrow().used_bytes() >> 20).min(u64::from(u16::MAX)) as u16,
                        (pool.borrow().total_bytes() >> 20).min(u64::from(u16::MAX)) as u16,
                    ),
                    None => (0, 0),
                };
                let (nvdec, nvenc, ofa) = super::video_engines();
                v3::Telemetry {
                    temp_c,
                    boosted: (BOOSTS.load(Ordering::Relaxed) > 0) as u8,
                    nvdec: nvdec as u8,
                    nvenc: nvenc as u8,
                    ofa: ofa as u8,
                    vram_used_mib,
                    vram_total_mib,
                }
                .pack()
            }
        }
    }

    fn create_context(&mut self, caller: u32, k: usize, engines: u64, is_bind: bool) -> u64 {
        let seq = u64::from(self.next_ctx_seq);
        self.next_ctx_seq = self.next_ctx_seq.wrapping_add(1).max(1);
        let token = (self.epoch << 32) | ((seq & 0xfff) << 20) | ((k as u64 + 1) << 8);
        if let Err(status) = arena_pages() {
            log!("{} phase=context_refused step=grow caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let Some(slot) = self.queues.create(token, engines) else {
            return v3::BUSY;
        };
        let release_va = if is_bind {
            0
        } else {
            self.channel.release_va_for(k).unwrap_or(0)
        };
        let page = self.page_base + k;
        let s = status_page(page);
        // SAFETY: two arena pages of this service; neither is lent to `caller` yet.
        unsafe {
            (ring_page(page) as *mut u8).write_bytes(0, ring::PAGE);
            (s as *mut u8).write_bytes(0, ring::PAGE);
            addr_of_mut!((*s).magic).write_volatile(ring::MAGIC);
            addr_of_mut!((*s).version).write_volatile(ring::VERSION);
            addr_of_mut!((*s).epoch).write_volatile(self.epoch);
            addr_of_mut!((*s).context).write_volatile(token);
            addr_of_mut!((*s).reserved).write_volatile(ring::STATUS_CACHED_BINDS | if self.live { ring::STATUS_LIVE } else { 0 });
            addr_of_mut!((*s).release_va).write_volatile(release_va);
            dekker::store_awake(
                addr_of_mut!((*s).awake),
                if self.awake && !self.dead { dekker::AWAKE_ACTIVE } else { dekker::AWAKE_SLEEPING },
            );
        }
        use sex_pdx::app_lifecycle as life;
        let lent = self.ensure_watch(caller).map_err(|e| ("watch", e)).and_then(|task| {
            if caller == INTERNAL {
                return Ok((task, ring_page(page) as u64, status_page(page) as u64));
            }
            let ring_va = life::lend(caller, ring_page(page) as u64, true).map_err(|e| ("lend_ring", e))?;
            let status_va = life::lend(caller, status_page(page) as u64, false).map_err(|e| {
                take_page_back(caller, ring_va);
                ("lend_status", e)
            })?;
            Ok((task, ring_va, status_va))
        });
        match lent {
            Ok((task, ring_va, status_va)) => {
                let base = if is_bind { 0 } else { self.released[k] };
                log!(
                    "{} phase=context idx={} token={:#x} engines={:#x} caller={} task={:?} ring={:#x} status={:#x} release_va={:#x} base={:#x}",
                    LABEL, k, token, engines, caller, task, ring_va, status_va, release_va, base
                );
                self.contexts[k] = Some(Context {
                    owner_pd: caller,
                    token,
                    slot,
                    ring_va,
                    status_va,
                    is_bind,
                    base,
                });
                self.stalled_tail[k] = None;
                if let Some(idx) = self.client_idx(caller) {
                    if let Some(client) = self.clients[idx].as_mut() {
                        client.active_contexts = client.active_contexts.saturating_add(1);
                    }
                }
                token
            }
            Err((step, status)) => {
                log!("{} phase=context_refused step={} caller={} status={:#x}", LABEL, step, caller, status);
                self.queues.destroy(slot);
                v3::DENIED
            }
        }
    }

    fn drain_context_idx(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        k: usize,
        limit_ms: u64,
    ) -> bool {
        let Some(c) = self.contexts[k] else { return true };
        if c.is_bind || self.stopped {
            return true;
        }
        if self.dead {
            return false;
        }
        let sealed = self.queues.sealed(c.slot).unwrap_or(0);
        let started = sex_pdx::get_ticks();
        while self.completed(k) < sealed && sex_pdx::get_ticks().wrapping_sub(started) < limit_ms {
            let _ = lane_events(session, bar0, clock, self.slot);
            let _ = self.wait_step(bar0, clock, WAIT_SLEEP_MS);
        }
        self.completed(k) >= sealed
    }

    fn destroy_context(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        k: usize,
        c: Context,
    ) {
        self.disarm_awake();
        // Flush any 0-Kick sealed batches sitting in this context's ring before
        // draining GPU completion, so work submitted while `awake == 1` is never lost.
        if !self.dead
            && self.queues.lost(c.slot).unwrap_or(1) == 0
            && self.ring_tail(k) != self.expected_tail(k, c.slot)
        {
            let _ = self.kick(session, bar0, clock, c.owner_pd, c.slot);
        }
        let drained = self.drain_context_idx(session, bar0, clock, k, EXIT_DRAIN_MS);
        self.publish_status();
        // SAFETY: status page belongs to this lane's arena; clear awake before revoking the loan.
        unsafe { dekker::store_awake(addr_of_mut!((*status_page(self.page_base + k)).awake), dekker::AWAKE_SLEEPING) };
        self.queues.destroy(c.slot);
        self.contexts[k] = None;
        self.stalled_tail[k] = None;
        take_context_back(&c);
        if let Some(idx) = self.client_idx(c.owner_pd) {
            if let Some(client) = self.clients[idx].as_mut() {
                client.active_contexts = client.active_contexts.saturating_sub(1);
            }
        }
        log!(
            "{} phase=ctx_destroy idx={} caller={} token={:#x} drained={}",
            LABEL,
            k,
            c.owner_pd,
            c.token,
            drained as u8
        );
    }

    fn pin(&mut self, caller: u32, address: u64, pages: u64) -> u64 {
        if pages == 0 || pages > self.max_pin_pages() {
            return v3::UNSUPPORTED;
        }
        if self.pins.pin_count() >= sex_gpu_nv::vas_map::MAX_PINS {
            return v3::BUSY;
        }
        if let Err(status) = self.ensure_watch(caller) {
            log!("{} phase=pin_refused step=watch caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let access = dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE;
        match dma_lend::lend_self(caller, address, pages * PAGE, access) {
            Ok(loan) if loan.pages == pages => {
                let Some(object) = self.pins.insert(caller, address, loan.device_address, pages) else {
                    let _ = dma_lend::give_back(loan.device_address);
                    return v3::BUSY;
                };
                log!(
                    "{} phase=pin object={} caller={} va={:#x} pages={} device={:#x}",
                    LABEL, object, caller, address, pages, loan.device_address
                );
                object
            }
            Ok(loan) => {
                let back = dma_lend::give_back(loan.device_address);
                log!(
                    "{} phase=pin_refused step=pages caller={} want={} got={} give_back={:?}",
                    LABEL, caller, pages, loan.pages, back
                );
                v3::DENIED
            }
            Err(status) => {
                log!(
                    "{} phase=pin_refused step=lend_self caller={} va={:#x} pages={} status={:#x}",
                    LABEL, caller, address, pages, status
                );
                v3::DENIED
            }
        }
    }

    fn unpin(&mut self, caller: u32, object: u64) -> u64 {
        match self.pins.get(object) {
            Some(p) if p.caller != caller => return v3::STALE,
            Some(p) if p.is_vram => return v3::INVALID,
            None => return v3::STALE,
            Some(_) => {}
        }
        let pin = match self.pins.remove_if_unbound(object) {
            Ok(p) => p,
            Err(UnpinError::Stale) => return v3::STALE,
            Err(UnpinError::Busy) => return v3::BUSY,
        };
        let back = dma_lend::give_back(pin.device_address);
        log!(
            "{} phase=give_back object={} device={:#x} pages={} result={:?} why=unpin",
            LABEL, object, pin.device_address, pin.pages, back
        );
        if back.is_err() {
            // Re-insert so the service never loses track of a retained loan.
            let _ = self.pins.insert(pin.caller, pin.address, pin.device_address, pin.pages);
            return v3::BUSY;
        }
        0
    }

    fn vram_alloc(&mut self, bar0: &mut Bar0, caller: u32, pages: u64) -> u64 {
        if pages == 0 || pages > self.max_pin_pages() {
            return v3::UNSUPPORTED;
        }
        if self.pins.pin_count() >= sex_gpu_nv::vas_map::MAX_PINS {
            return v3::BUSY;
        }
        if let Err(status) = self.ensure_watch(caller) {
            log!("{} phase=vram_refused step=watch caller={} status={:#x}", LABEL, caller, status);
            return v3::DENIED;
        }
        let Some((pool, slot)) = self.vram.as_ref().map(|(pool, slot)| (pool.clone(), *slot)) else {
            return v3::UNSUPPORTED;
        };
        let clean = pool.borrow_mut().alloc_clean(slot, pages * PAGE);
        let washed = clean.is_some();
        let alloc = match clean {
            Some(alloc) => alloc,
            // The washing lane is lost or was never opened: clear it by hand.
            None => {
                let Ok(dirty) = pool.borrow_mut().alloc(slot, pages * PAGE) else { return v3::BUSY };
                let extent = dirty.extent();
                // SAFETY: the serve loop owns PRAMIN, and nothing maps these chunks yet.
                match unsafe { dirty.clear(bar0) } {
                    Ok(alloc) => alloc,
                    Err(error) => {
                        pool.borrow_mut().free_extent(slot, extent.start, extent.end - extent.start);
                        log!("{} phase=vram_refused step=clear caller={} bytes={:#x} err={:?}", LABEL, caller,
                            extent.end - extent.start, error);
                        return v3::LOST;
                    }
                }
            }
        };
        let extent = alloc.extent();
        let alloc_pages = alloc.pages();
        let Some(object) = self.pins.insert_vram(caller, extent.start, alloc_pages) else {
            pool.borrow_mut().free_extent(slot, extent.start, extent.end - extent.start);
            return v3::BUSY;
        };
        let used = self.vram.as_ref().map_or(0, |(pool, _)| pool.borrow().used_bytes());
        log!(
            "{} phase=vram_alloc object={} caller={} phys={:#x} pages={} used={:#x} clear={}",
            LABEL,
            object,
            caller,
            extent.start,
            alloc_pages,
            used,
            if washed { "before" } else { "pramin" }
        );
        object
    }

    fn vram_free(&mut self, caller: u32, object: u64) -> u64 {
        match self.pins.get(object) {
            Some(p) if p.caller != caller => return v3::STALE,
            Some(p) if !p.is_vram => return v3::INVALID,
            None => return v3::STALE,
            Some(_) => {}
        }
        let pin = match self.pins.remove_if_unbound(object) {
            Ok(p) => p,
            Err(UnpinError::Stale) => return v3::STALE,
            Err(UnpinError::Busy) => return v3::BUSY,
        };
        if let Some((pool, slot)) = self.vram.as_ref() {
            let freed = pool.borrow_mut().free_extent(*slot, pin.device_address, pin.pages * PAGE);
            log!(
                "{} phase=vram_free object={} phys={:#x} pages={} chunks={} used={:#x}",
                LABEL, object, pin.device_address, pin.pages, freed, pool.borrow().used_bytes()
            );
        }
        0
    }

    /// Once a second while work is outstanding: the channel's fetch state (or why
    /// it could not be read) and each context's completed/sealed point. When the
    /// GPU has fetched everything (get == put) yet a context's release word has
    /// not moved for STALL_MS, the engine is stuck inside the last fetched entry:
    /// that entry is named and the channel is lost (x17 v613: Fernbank frames=0,
    /// queue head 106, no channel_stalled line).
    fn probe(&mut self, bar0: &mut Bar0, now: u64, caller_pd: u32, slot: usize) -> Option<u64> {
        let mut behind = 0u64;
        let mut line = alloc::string::String::new();
        for k in 0..MAX_CONTEXTS {
            let Some(c) = self.contexts[k] else { continue };
            let sealed = self.queues.sealed(c.slot).unwrap_or(0);
            let done = self.completed(k);
            if done < sealed {
                behind = behind.wrapping_add(sealed - done).wrapping_add((done & 0xffff) << 16 | k as u64);
                let _ = core::fmt::Write::write_fmt(&mut line, format_args!(" ctx{}={}/{}", k, done, sealed));
            }
        }
        if behind == 0 {
            self.behind_mark = u64::MAX;
            return None;
        }
        let state = self.channel.fifo_state(bar0);
        let fetched_all = matches!(state, Ok((get, put, _)) if get == put);
        if behind != self.behind_mark || !fetched_all {
            self.behind_mark = behind;
            self.behind_since = now;
        }
        let ms = now.wrapping_sub(self.behind_since);
        match state {
            Ok((get, put, _)) => {
                let last = self.channel.entry_at(get.wrapping_sub(1));
                log!(
                    "{} phase=progress get={} put={} staged_put={} last_entry={:#018x} va={:#x} dwords={} behind_ms={}{} caller={} slot={}",
                    LABEL, get, put, self.channel.put(), last,
                    (last & 0xffff_fffc) | (((last >> 32) & 0xff) << 32), (last >> 42) & 0x1f_ffff,
                    ms, line.as_str(), caller_pd, slot
                );
            }
            Err(error) => log!(
                "{} phase=progress fifo_state=Err({:?}) staged_put={} behind_ms={}{} caller={} slot={}",
                LABEL, error, self.channel.put(), ms, line.as_str(), caller_pd, slot
            ),
        }
        if fetched_all && ms > STALL_MS {
            log!("{} phase=engine_stalled ms={}{} caller={} slot={}", LABEL, ms, line.as_str(), caller_pd, slot);
            self.behind_mark = u64::MAX;
            return Some(v3::LOST);
        }
        None
    }

    fn kick(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        caller_pd: u32,
        slot: usize,
    ) -> u64 {
        // Cached-bind unbinds invoke `empty_l2`, which may call `clock.pause_for(1)`.
        if self.caching {
            self.disarm_awake();
        }
        if let Err(error) = lane_events(session, bar0, clock, self.slot) {
            log!("{} phase=kick_events reason={:?}", LABEL, error);
            return v3::LOST;
        }
        // A channel whose GPU fetch index stops with work published (x17 v611: head
        // 106 for 60 s, 4.3 million kicks) is lost after STALL_MS rather than waited
        // on for good; the line names the entry it is stuck behind.
        let now = sex_pdx::get_ticks();
        self.count_gpu_time(bar0);
        if now.wrapping_sub(self.probe_at) >= PROBE_MS {
            if self.time_kicks != 0 {
                log!(
                    "{} phase=time window_ms={} bind_ms={} queue_ms={} room_ms={} kicks={} kick_us={} wait_ms={} waits={} late_wakes={} gpu_ms={} unfetched_ms={} longest_batch_ms={} parked_ms={} parks={} no_slot={} most_entries={}/{}",
                    LABEL, now.wrapping_sub(self.probe_at), self.time_bind_ms, self.time_queue_ms,
                    self.time_room_ms, self.time_kicks,
                    self.time_kick_tsc / super::TSC_PER_US.load(super::Ordering::Relaxed).max(1),
                    self.time_wait_ms, self.time_waits, self.time_late_wakes, self.time_gpu_ms,
                    self.time_unfetched_ms, self.time_batch_ms, self.time_parked_ms, self.time_parks,
                    self.time_no_slot, self.most_pending, self.channel.entries()
                );
                (self.time_bind_ms, self.time_queue_ms, self.time_room_ms, self.time_kicks) = (0, 0, 0, 0);
                (self.time_wait_ms, self.time_waits, self.time_late_wakes, self.time_kick_tsc) = (0, 0, 0, 0);
                (self.time_gpu_ms, self.time_unfetched_ms, self.time_batch_ms) = (0, 0, 0);
                log!("{} phase=trace ms_ago:event={}", LABEL, self.trace.line(now).as_str());
                (self.time_parked_ms, self.time_parks, self.most_pending) = (0, 0, 0);
                self.time_no_slot = 0;
            }
            self.probe_at = now;
            // A program lane is judged by `watch_stalls`, which tells its programs through
            // the status page. Refusing the batch here told nobody: Mesa does not read a
            // KICK's answer, so the program waited for a point that was never queued.
            if let Some(lost) = self.probe(bar0, now, caller_pd, slot) {
                if !self.live {
                    return lost;
                }
            }
        }
        if let Ok((get, put, entry)) = self.channel.fifo_state(bar0) {
            if get == put || get != self.stall_get {
                self.stall_get = if get == put { u32::MAX } else { get };
                self.stall_since = now;
            } else if now.wrapping_sub(self.stall_since) > STALL_MS {
                log!(
                    "{} phase=channel_stalled get={} put={} entry={:#018x} va={:#x} dwords={} ms={} caller={} slot={}",
                    LABEL, get, put, entry, (entry & 0xffff_fffc) | (((entry >> 32) & 0xff) << 32),
                    (entry >> 42) & 0x1f_ffff, now.wrapping_sub(self.stall_since), caller_pd, slot
                );
                self.stall_since = now;
                if !self.live {
                    return v3::LOST;
                }
            }
        }
        let began = super::rdtsc();
        let (drained, any_published) = self.drain_slot(session, bar0, clock, caller_pd, slot);
        self.time_kick_tsc += super::rdtsc().wrapping_sub(began);
        self.kick_count = self.kick_count.wrapping_add(1);
        if self.kick_count <= 4 || self.kick_count % 65_536 == 0 || matches!(drained, Drain::Lost(_)) {
            log!(
                "{} phase=kick slot={} drained={:?} head={:?} sealed={:?} put={} published={} n={}",
                LABEL,
                slot,
                drained,
                self.queues.head(slot),
                self.queues.sealed(slot),
                self.channel.put(),
                any_published as u8,
                self.kick_count
            );
        }
        self.count_gpu_time(bar0);
        match drained {
            Drain::Lost(_) => v3::LOST,
            _ => 0,
        }
    }

    /// Hands one context's sealed batches to the GPU, then the caller's bind contexts
    /// that waited for them. Returns the drain's result and whether work was published.
    fn drain_slot(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        caller_pd: u32,
        slot: usize,
    ) -> (Drain, bool) {
        let mut sealed = [0u64; MAX_CONTEXTS];
        for k in 0..MAX_CONTEXTS {
            if let Some(c) = self.contexts[k] {
                sealed[k] = self.queues.sealed(c.slot).unwrap_or(0);
            }
        }
        let ctx_idx = self.contexts.iter().position(|c| c.is_some_and(|c| c.slot == slot));
        let tail_before = ctx_idx.map(|k| self.ring_tail(k));
        let head_before = ctx_idx.map(|_| self.queues.head(slot).unwrap_or(0));
        let mut gpu = ServiceGpu {
            caller_pd,
            session,
            channel: &mut self.channel,
            lane: self.slot,
            bar0,
            clock,
            vas: &mut self.vas,
            pins: &mut self.pins,
            contexts: &self.contexts,
            sealed,
            published: [false; MAX_CONTEXTS],
            room_ms: 0,
            caching: &mut self.caching,
            unbound: &mut self.unbound,
            may_park: self.live,
        };
        let started = sex_pdx::get_ticks();
        let drained = self.queues.drain(slot, &ServiceRings { contexts: &self.contexts, page_base: self.page_base }, &mut gpu);
        if let Some(k) = ctx_idx {
            let head_after = self.queues.head(slot).unwrap_or(0);
            if matches!(drained, Drain::Consumed(0) | Drain::Parked)
                && head_before == Some(head_after)
                && tail_before.is_some_and(|tail| tail != head_after)
            {
                self.stalled_tail[k] = tail_before;
            } else {
                self.stalled_tail[k] = None;
            }
        }
        let spent = sex_pdx::get_ticks().wrapping_sub(started);
        if self.contexts.iter().flatten().any(|c| c.slot == slot && c.is_bind) {
            self.time_bind_ms += spent;
        } else {
            self.time_queue_ms += spent;
        }
        self.time_room_ms += gpu.room_ms;
        self.time_kicks += 1;
        let mut any_published = false;
        for k in 0..MAX_CONTEXTS {
            if gpu.published[k] {
                if let Some(c) = self.contexts[k] {
                    self.released[k] = c.base.wrapping_add(gpu.sealed[k] as u32);
                }
                any_published = true;
            }
        }
        // The GPU starts on a long batch while its program still writes the rest of it.
        if self.live && gpu.channel.has_staged() {
            // SAFETY: as in `room`.
            let _ = unsafe { gpu.channel.publish(gpu.bar0) };
        }
        self.most_pending = self.most_pending.max(gpu.channel.pending(gpu.bar0).unwrap_or(0));
        let no_slot = gpu.channel.lacks_slot(gpu.bar0);
        let parked = matches!(drained, Drain::Parked);
        self.time_parks += u64::from(parked);
        self.time_no_slot += u64::from(parked && no_slot);
        let now = sex_pdx::get_ticks();
        if any_published {
            let sealed = self.contexts.iter().flatten()
                .fold(0u64, |sum, c| sum.wrapping_add(self.queues.sealed(c.slot).unwrap_or(0)));
            self.trace.add(now, 's', sealed);
        }
        if parked != (self.trace.last_park() == 'p') {
            self.trace.add(now, if parked { 'p' } else { 'g' }, u64::from(gpu.channel.pending(gpu.bar0).unwrap_or(0)));
        }
        // Resume any parked bind contexts belonging to this client.
        for k in 0..MAX_CONTEXTS {
            let Some(c) = self.contexts[k] else { continue };
            if c.is_bind && c.slot != slot && c.owner_pd == caller_pd {
                let bind_tail_before = unsafe { dekker::load_tail(addr_of!((*ring_page(self.page_base + k)).tail)) };
                let bind_head_before = self.queues.head(c.slot).unwrap_or(0);
                let bind_drained = self.queues.drain(c.slot, &ServiceRings { contexts: &self.contexts, page_base: self.page_base }, &mut gpu);
                let bind_head = self.queues.head(c.slot).unwrap_or(0);
                if matches!(bind_drained, Drain::Consumed(0) | Drain::Parked)
                    && bind_head == bind_head_before
                    && bind_tail_before != bind_head
                {
                    self.stalled_tail[k] = Some(bind_tail_before);
                } else {
                    self.stalled_tail[k] = None;
                }
            }
        }
        self.behind |= matches!(drained, Drain::Parked)
            || self.contexts.iter().flatten().any(|c| self.queues.is_parked(c.slot));
        (drained, any_published)
    }

    /// Sleep briefly for GPU completion: uses the armed Graphics non-stall MSI
    /// interrupt (5–8 µs wake) when available, otherwise `clock.wait()`.
    /// One step of a held wait: Some(timed_out) to look again, None when the
    /// channel is unusable. An interrupt already pending is serviced without
    /// sleeping (a completion MSI between the caller's completed() check and the
    /// sleep used to be slept through: x17 v618, a steady 20 ms in Doom's
    /// vkQueuePresentKHR and Fernbank's waits), and no sleep lasts longer than
    /// WAIT_SLEEP_MS, so a lost wakeup costs at most that.
    fn wait_step(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, max_ms: u64) -> Option<bool> {
        self.disarm_awake();
        let Some(irq) = self.irq else {
            // Lanes without an MSI poll; GuardClock::wait's 10 ms slice made two
            // of them a 20 ms present (x17 v618).
            let slept = sex_pdx::sys_wait_self_ticks(max_ms.clamp(1, WAIT_SLEEP_MS)).is_ok();
            return (slept && clock.check().is_ok()).then_some(true);
        };
        let early = device::irq_take();
        if early & irq.bits != 0 {
            self.service_irq(bar0);
            return Some(false);
        }
        let _ = sex_pdx::sys_wait_self_ticks(max_ms.clamp(1, WAIT_SLEEP_MS));
        let taken = device::irq_take();
        if taken & irq.bits != 0 {
            self.service_irq(bar0);
            return Some(false);
        }
        Some(true)
    }

    /// Interrupt bits the serve loop took: a completion MSI among them is serviced
    /// (acked and re-armed). Dropping it instead left the GPU unable to raise the
    /// next one, so held waits slept until their timeout (x17 v619: late_wakes
    /// on nearly every wait).
    #[cfg_attr(not(feature = "nvk-program-service"), allow(dead_code))]
    pub(super) fn take_irq(&mut self, bar0: &mut Bar0, taken: u64) {
        if self.irq.is_some_and(|irq| taken & irq.bits != 0) {
            self.service_irq(bar0);
        }
    }

    fn service_irq(&mut self, bar0: &mut Bar0) {
        let Some(irq) = self.irq else { return };
        match irq.route.service(bar0) {
            Ok(NonstallService::Completed | NonstallService::Spurious) => {}
            Ok(NonstallService::Unexpected { top, leaves }) => {
                log!(
                    "{} phase=irq_unexpected top={:#x} leaves={:#x},{:#x}; falling back to poll",
                    LABEL, top, leaves[0], leaves[1]
                );
                let _ = device::irq_mask(n::SLOT, 0);
                irq.route.quiesce(bar0);
                self.irq = None;
            }
            Err(e) => {
                log!("{} phase=irq_err reason={:?}; falling back to poll", LABEL, e);
                let _ = device::irq_mask(n::SLOT, 0);
                irq.route.quiesce(bar0);
                self.irq = None;
            }
        }
    }

    fn wait(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        k: usize,
        point: u64,
    ) -> u64 {
        let Some(c) = self.contexts[k] else { return v3::STALE };
        let slot = c.slot;
        let started = sex_pdx::get_ticks();
        // Two-tier adaptive sub-millisecond wait (~130 us @ 3 GHz) before entering
        // kernel MSI sleep: RTX 3070 frames at P0 boost typically retire in 15-50 us.
        // Tier 1 runs a short PAUSE burst for immediate (<2 us) hits; Tier 2 issues
        // bounded WaitDoorbell::timed_pause quanta (TPAUSE C0.1 on Intel WAITPKG,
        // stack-local MONITORX/MWAITX on AMD Zen, bounded PAUSE fallback on QEMU).
        // Uses timed_pause rather than UMONITOR on the release semaphore because GPU
        // semaphores may live in WC/uncacheable BAR or PCIe-coherent DMA memory, where
        // TPAUSE works identically on any memory type with zero missed-snoop or #GP risk.
        if self.queues.lost(slot).unwrap_or(0) == 0 {
            if let Some(steps) = wait_poll::poll_until_done(
                wait_poll::DEFAULT_BUDGET,
                || self.completed(k) >= point,
                |delta| self.wait_doorbell.timed_pause(delta),
            ) {
                self.publish_status();
                self.wait_done_count = self.wait_done_count.wrapping_add(1);
                if self.wait_done_count <= 4 || self.wait_done_count % 256 == 0 {
                    let word = self.channel.release_word_for(k).unwrap_or(0);
                    log!(
                        "{} phase=completed context={} point={} word={:#x} fast_spin={} n={}",
                        LABEL, k, point, word, steps, self.wait_done_count
                    );
                }
                return v3::WAIT_DONE;
            }
        }
        loop {
            if self.queues.lost(slot).unwrap_or(0) != 0 {
                return v3::LOST;
            }
            if let Err(error) = lane_events(session, bar0, clock, self.slot) {
                log!("{} phase=wait_events point={} reason={:?}", LABEL, point, error);
                return v3::LOST;
            }
            let completed = self.completed(k);
            let sealed = self.queues.sealed(slot).unwrap_or(0);
            self.publish_status();
            if completed >= point {
                self.wait_done_count = self.wait_done_count.wrapping_add(1);
                if self.wait_done_count <= 4 || self.wait_done_count % 256 == 0 {
                    let word = self.channel.release_word_for(k).unwrap_or(0);
                    log!(
                        "{} phase=completed context={} point={} word={:#x} pending={:?} ms={} n={}",
                        LABEL,
                        k,
                        point,
                        word,
                        self.channel.pending(bar0),
                        sex_pdx::get_ticks().wrapping_sub(started),
                        self.wait_done_count
                    );
                }
                return v3::WAIT_DONE;
            }
            let elapsed = sex_pdx::get_ticks().wrapping_sub(started);
            if point > sealed || elapsed >= WAIT_BOUND_MS {
                // Said ever more rarely: 17,000 of these once filled the whole log (x17 v625).
                self.wait_agains = self.wait_agains.wrapping_add(1);
                if self.wait_agains.is_power_of_two() {
                    log!(
                        "{} phase=wait_again context={} point={} completed={} sealed={} pending={:?} n={}",
                        LABEL,
                        k,
                        point,
                        completed,
                        sealed,
                        self.channel.pending(bar0),
                        self.wait_agains
                    );
                }
                return v3::WAIT_AGAIN;
            }
            let rem = WAIT_BOUND_MS.saturating_sub(elapsed).min(WAIT_SLEEP_MS);
            match self.wait_step(bar0, clock, rem) {
                None => return v3::LOST,
                // A sleep that ran out with the point already done: the
                // completion interrupt did not wake us (counted in phase=time).
                Some(true) if self.completed(k) >= point => self.time_late_wakes += 1,
                Some(_) => {}
            }
        }
    }

    fn close_session(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        caller: u32,
        why: &str,
    ) {
        self.disarm_awake();
        for w in &mut self.waiters {
            if w.is_some_and(|w| w.caller == caller) {
                *w = None;
            }
        }
        // Flush any 0-Kick sealed batches submitted before Close/owner_exit so
        // they are never silently dropped before draining and unmapping.
        if !self.dead {
            for k in 0..MAX_CONTEXTS {
                let Some(c) = self.contexts[k].filter(|c| c.owner_pd == caller) else { continue };
                if self.queues.lost(c.slot).unwrap_or(1) == 0
                    && self.ring_tail(k) != self.expected_tail(k, c.slot)
                {
                    let _ = self.kick(session, bar0, clock, c.owner_pd, c.slot);
                }
            }
        }
        let started = sex_pdx::get_ticks();
        let mut all_drained = true;
        for k in 0..MAX_CONTEXTS {
            if self.contexts[k].is_some_and(|c| c.owner_pd == caller) {
                all_drained &= self.drain_context_idx(session, bar0, clock, k, EXIT_DRAIN_MS);
            }
        }
        let pin_count = self.pins.caller_pin_count(caller);
        let (task, was_boosted) = self
            .client_idx(caller)
            .and_then(|idx| self.clients[idx])
            .map_or((None, false), |c| (c.task, c.boosted));
        if was_boosted {
            if let Some(idx) = self.client_idx(caller) {
                if let Some(c) = self.clients[idx].as_mut() {
                    c.boosted = false;
                }
            }
            if BOOSTS.fetch_sub(1, Ordering::Relaxed) == 1 {
                let res = session.set_perf_boost(
                    bar0,
                    clock,
                    sex_gpu_nv::rm::PERF_BOOST_FLAG_CLEAR,
                    0,
                );
                log!(
                    "{} phase=perf_boost state=off caller={} result={:?}",
                    LABEL, caller, res
                );
            }
        }
        log!(
            "{} phase={} caller={} task={:?} drained={} pins={}",
            LABEL, why, caller, task, all_drained as u8, pin_count
        );

        let mut unmap_ok = all_drained;
        #[cfg(feature = "organza-service")]
        if all_drained {
            unmap_ok = self.end_frames(bar0, clock);
        }
        if all_drained {
            while let Some((start, end)) = self.pins.pop_caller_sparse(caller) {
                let pins = &self.pins;
                let result = unsafe {
                    self.vas.apply_sparse(
                        bar0,
                        clock,
                        start,
                        (end - start) / PAGE,
                        false,
                        |p| pins.is_mapped(p),
                    )
                };
                log!(
                    "{} phase=sparse_clear va={:#x} bytes={:#x} caller={} result={:?} why={}",
                    LABEL, start, end - start, caller, result, why
                );
                if result.is_err() {
                    unmap_ok = false;
                }
            }
            while let Some((start, end)) = self.pins.pop_caller_mapping(caller) {
                let pins = &self.pins;
                let result = unsafe {
                    self.vas.unmap_range(
                        bar0,
                        clock,
                        start,
                        (end - start) / PAGE,
                        |p| pins.is_sparse(p),
                    )
                };
                log!(
                    "{} phase=unbind va={:#x} bytes={:#x} caller={} result={:?} why={}",
                    LABEL, start, end - start, caller, result, why
                );
                self.unbound.note(start, end);
                if result.is_err() {
                    unmap_ok = false;
                }
            }
        }

        if unmap_ok && self.caching {
            // Another program may get these pages next.
            match super::program_channel::empty_l2(bar0, clock) {
                Ok(()) => self.caching = false,
                Err(error) => {
                    log!("{} phase=l2_kept caller={} reason={:?}", LABEL, caller, error);
                    unmap_ok = false;
                }
            }
        }
        if unmap_ok {
            // The caller still counts. Its work has drained and its mappings are gone.
            if self.active_client_count() <= 1 {
                // SAFETY: as above, and nobody else has anything mapped here.
                if let Err(error) = unsafe { self.vas.forget_all(bar0, clock) } {
                    log!("{} phase=tables_kept caller={} reason={}", LABEL, caller, error);
                }
            }
            let objects: alloc::vec::Vec<u64> = self.pins.caller_pins(caller).map(|p| p.object).collect();
            for obj in objects {
                if let Some(pin) = self.pins.get(obj) {
                    if pin.is_vram {
                        if let Some((pool, slot)) = self.vram.as_ref() {
                            let freed = pool.borrow_mut().free_extent(*slot, pin.device_address, pin.pages * PAGE);
                            log!(
                                "{} phase=vram_free object={} phys={:#x} pages={} chunks={} why={}",
                                LABEL, pin.object, pin.device_address, pin.pages, freed, why
                            );
                        }
                        let _ = self.pins.force_remove(obj);
                    } else {
                        let back = dma_lend::give_back(pin.device_address);
                        log!(
                            "{} phase=give_back object={} device={:#x} pages={} result={:?} why={}",
                            LABEL, pin.object, pin.device_address, pin.pages, back, why
                        );
                        if back.is_ok() {
                            let _ = self.pins.force_remove(obj);
                        }
                    }
                }
            }
        } else {
            for pin in self.pins.caller_pins(caller) {
                log!(
                    "{} phase=give_back object={} device={:#x} kept=1 reason=work_not_drained",
                    LABEL, pin.object, pin.device_address
                );
            }
        }

        for k in 0..MAX_CONTEXTS {
            if self.contexts[k].is_some_and(|c| c.owner_pd == caller) {
                if let Some(c) = self.contexts[k].take() {
                    // SAFETY: status page belongs to this lane's arena; clear awake before revoking.
                    unsafe { dekker::store_awake(addr_of_mut!((*status_page(self.page_base + k)).awake), dekker::AWAKE_SLEEPING) };
                    self.stalled_tail[k] = None;
                    self.queues.destroy(c.slot);
                    take_context_back(&c);
                }
            }
        }
        let unwatched = if let Some(idx) = self.client_idx(caller) {
            self.clients[idx]
                .take()
                .and_then(|c| c.task)
                .map(|t| sex_pdx::app_lifecycle::unwatch(caller, t))
        } else {
            None
        };
        log!(
            "{} phase=owner_gone caller={} pins_left={} active_clients={} boost_clients={} unwatch={:?} ms={}",
            LABEL,
            caller,
            self.pins.pin_count(),
            self.active_client_count(),
            BOOSTS.load(Ordering::Relaxed),
            unwatched,
            sex_pdx::get_ticks().wrapping_sub(started)
        );
    }

    /// A watched client's run ended (OP_APP_EXIT to this watcher).
    pub(super) fn owner_exit(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        target: u32,
        task: u32,
    ) {
        let matching = self
            .clients
            .iter()
            .any(|c| c.is_some_and(|c| c.pd == target && c.task == Some(task)));
        if !matching {
            log!("{} phase=exit_other target={} task={}", LABEL, target, task);
            let _ = sex_pdx::app_lifecycle::unwatch(target, task);
            return;
        }
        self.close_session(session, bar0, clock, target, "owner_exit");
    }
}

/// Ends the loans of a context's ring and status page. A program has only
/// `app_lifecycle::LOANS` of them, and the lane's next program gets the same two pages.
/// After the program's exit the kernel has ended them already; its refusal is fine.
fn take_context_back(c: &Context) {
    take_page_back(c.owner_pd, c.ring_va);
    take_page_back(c.owner_pd, c.status_va);
}

fn take_page_back(caller: u32, va: u64) {
    use sex_pdx::app_lifecycle as life;
    for _ in 0..64 {
        // RETRY: the kernel's table was in use.
        if life::take_back(caller, va) != Err(life::RETRY) {
            return;
        }
        sex_pdx::sys_yield();
    }
    log!("{} phase=loan_kept caller={} va={:#x}", LABEL, caller, va);
}

/// Which lane takes a v3 call: the caller's own lane; an Open goes to the
/// first lane with no client (None = all busy); anything else to lane 0.
#[cfg(not(feature = "nvk-submit-service"))]
fn lane_for(lanes: &[Option<alloc::boxed::Box<Service<'_>>>], m: &PdxMessage) -> Option<usize> {
    let live = |i: usize| lanes[i].as_ref();
    if let Some(i) = (0..lanes.len()).find(|&i| live(i).is_some_and(|s| s.client_idx(m.caller_pd).is_some())) {
        return Some(i);
    }
    let call = v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] });
    if matches!(call, Ok(v3::Call::Open)) {
        return (0..lanes.len()).find(|&i| live(i).is_some_and(|s| s.active_client_count() == 0));
    }
    Some(0)
}

/// Serve v3 calls over several program lanes: each Vulkan program gets its
/// own lane (channel + VAS), so programs are isolated from each other.
#[cfg(not(feature = "nvk-submit-service"))]
pub(super) fn serve_lanes(
    lanes: &mut [Option<alloc::boxed::Box<Service<'_>>>],
    session: &mut Session<'_, '_>,
    bar0: &mut Bar0,
    clock: &mut GuardClock,
) -> ! {
    use sex_pdx::app_lifecycle as life;
    loop {
        let mut slots = [dekker::DekkerSlot::EMPTY; MAX_LANES * MAX_CONTEXTS];
        let mut n = 0;
        for service in lanes.iter_mut().flatten() {
            service.set_awake_flag(true);
            n = service.push_dekker_slots(&mut slots, n);
        }
        // SAFETY: every slot points to owned arena ring/status pages.
        unsafe { dekker::dekker_mark_awake(&slots[..n]) };

        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            if m.type_id == v3::OP {
                let call = v3::Call::decode(v3::Wire { opcode: m.type_id, args: [m.arg0, m.arg1, m.arg2] });
                let may_block = matches!(
                    call,
                    Ok(v3::Call::Close { .. }
                        | v3::Call::CtxDestroy { .. }
                        | v3::Call::WaitPoint { .. }
                        | v3::Call::MemUnpin { .. }
                        | v3::Call::VramFree { .. }
                        | v3::Call::Reset { .. })
                ) || (matches!(call, Ok(v3::Call::Kick { .. }))
                    && lanes.iter().flatten().any(|s| s.is_caching()));
                if may_block {
                    let mut disarm_n = 0;
                    for service in lanes.iter_mut().flatten() {
                        service.set_awake_flag(false);
                        disarm_n = service.push_dekker_slots(&mut slots, disarm_n);
                    }
                    // SAFETY: every slot points to owned arena ring/status pages.
                    unsafe { dekker::dekker_arm_sleep(&slots[..disarm_n]) };
                }
                let value = match lane_for(lanes, &m) {
                    Some(i) => match lanes[i].as_mut() {
                        Some(service) => service.handle(session, bar0, clock, m),
                        None => v3::BUSY,
                    },
                    None => {
                        log!("{} phase=lanes_full caller={}", LABEL, m.caller_pd);
                        v3::BUSY
                    }
                };
                let _ = sex_pdx::pdx_reply(m.caller_pd, value);
            } else if m.type_id == life::OP_APP_EXIT
                && m.caller_pd == 0
                && m.arg2 == life::EXIT_WATCHED
                && m.arg0 != 0
                && m.arg0 <= u64::from(u32::MAX)
                && m.arg1 != 0
                && m.arg1 <= u64::from(u32::MAX)
            {
                let mut disarm_n = 0;
                for service in lanes.iter_mut().flatten() {
                    service.set_awake_flag(false);
                    disarm_n = service.push_dekker_slots(&mut slots, disarm_n);
                }
                // SAFETY: every slot points to owned arena ring/status pages.
                unsafe { dekker::dekker_arm_sleep(&slots[..disarm_n]) };
                let target = m.arg0 as u32;
                let i = (0..lanes.len())
                    .find(|&i| lanes[i].as_ref().is_some_and(|s| s.client_idx(target).is_some()))
                    .unwrap_or(0);
                if let Some(service) = lanes[i].as_mut() {
                    service.owner_exit(session, bar0, clock, target, m.arg1 as u32);
                }
            } else {
                super::reply_or_reject(m);
            }
        }
        if lanes.iter().flatten().any(|s| s.is_caching() && s.has_pending_ring()) {
            let mut disarm_n = 0;
            for service in lanes.iter_mut().flatten() {
                service.set_awake_flag(false);
                disarm_n = service.push_dekker_slots(&mut slots, disarm_n);
            }
            // SAFETY: every slot points to owned arena ring/status pages.
            unsafe { dekker::dekker_arm_sleep(&slots[..disarm_n]) };
        }
        for service in lanes.iter_mut().flatten() {
            service.poll_rings(session, bar0, clock);
        }
        n = 0;
        for service in lanes.iter().flatten() {
            n = service.push_dekker_slots(&mut slots, n);
        }
        // SAFETY: every slot points to owned arena ring/status pages.
        let decision = unsafe { dekker::dekker_prepare_sleep(&slots[..n]) };
        let has_work = decision == dekker::SleepDecision::HasWork;
        for service in lanes.iter_mut().flatten() {
            service.set_awake_flag(has_work);
        }
        if has_work {
            continue;
        }
        sex_pdx::sys_wait_self();
    }
}

/// Serve v3 calls (and, on the fixture path, the old submit queue's).
#[inline(never)]
pub(super) fn serve(
    service: &mut Service<'_>,
    #[cfg(feature = "nvk-submit-service")] queue: &super::nvk_submit::Queue,
    session: &mut Session<'_, '_>,
    bar0: &mut Bar0,
    clock: &mut GuardClock,
) -> ! {
    use sex_pdx::app_lifecycle as life;
    loop {
        if !super::reset::check_bar0_health(bar0) {
            service.disarm_awake();
            let _ = super::reset::handle_device_fault(super::reset::FaultKind::Bar0Lost, bar0);
            super::park();
        }
        service.mark_awake();
        #[cfg(feature = "nvk-submit-service")]
        queue.retry_ack();
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            #[cfg(feature = "nvk-submit-service")]
            if m.type_id == sex_pdx::nvidia_gpu::submit::OP {
                queue.answer(m);
                continue;
            }
            if m.type_id == sex_pdx::power::OP_DEVICE_SLEEP && m.caller_pd == 0 {
                service.set_irq_masked(bar0, m.arg0 == 1);
                continue;
            }
            if m.type_id == v3::OP {
                let value = service.handle(session, bar0, clock, m);
                let _ = sex_pdx::pdx_reply(m.caller_pd, value);
            } else if m.type_id == life::OP_APP_EXIT
                && m.caller_pd == 0
                && m.arg2 == life::EXIT_WATCHED
                && m.arg0 != 0
                && m.arg0 <= u64::from(u32::MAX)
                && m.arg1 != 0
                && m.arg1 <= u64::from(u32::MAX)
            {
                service.owner_exit(session, bar0, clock, m.arg0 as u32, m.arg1 as u32);
            } else {
                super::reply_or_reject(m);
            }
        }
        service.poll_rings(session, bar0, clock);
        if service.prepare_sleep() == dekker::SleepDecision::HasWork {
            continue;
        }
        #[cfg(feature = "nvk-submit-service")]
        queue.wait_for_activity();
        #[cfg(not(feature = "nvk-submit-service"))]
        sex_pdx::sys_wait_self();
    }
}

/// A context of the service's own session: its index and queue token.
#[cfg_attr(not(feature = "organza-service"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(super) struct InternalCtx {
    k: usize,
    token: u64,
}

#[cfg_attr(not(feature = "organza-service"), allow(dead_code))]
impl Service<'_> {
    /// Opens the service's own session on this lane with a context for
    /// `engines` and a bind context. None when the lane is in use.
    pub(super) fn open_internal(&mut self, engines: u64) -> Option<(InternalCtx, InternalCtx)> {
        if self.client_idx(INTERNAL).is_none() {
            let idx = self.clients.iter().position(Option::is_none)?;
            self.clients[idx] = Some(ClientSession { pd: INTERNAL, task: None, active_contexts: 0, boosted: false });
        }
        let make = |s: &mut Self, engines: u64, is_bind: bool| -> Option<InternalCtx> {
            let k = s.contexts.iter().position(Option::is_none)?;
            let token = s.create_context(INTERNAL, k, engines, is_bind);
            (!v3::is_error(token)).then_some(InternalCtx { k, token })
        };
        let draw = make(self, engines, false)?;
        let bind = make(self, v3::ENGINE_BIND, true)?;
        log!("{} phase=internal_open draw={:#x} bind={:#x} engines={:#x}", LABEL, draw.token, bind.token, engines);
        Some((draw, bind))
    }

    /// Makes `pages` at `device_address`, memory PD53's devices already reach
    /// (its DMA pool, an OP_LEND or OP_LEND_SELF result), a BIND object.
    pub(super) fn pin_device(&mut self, device_address: u64, pages: u64) -> Option<u64> {
        if pages == 0 || pages > self.max_pin_pages() || self.pins.pin_count() >= sex_gpu_nv::vas_map::MAX_PINS {
            return None;
        }
        self.pins.insert(INTERNAL, 0, device_address, pages)
    }

    #[allow(dead_code)]
    /// Forgets a [`Service::pin_device`] object once it is unbound; the caller
    /// gives the loan back itself.
    pub(super) fn unpin_device(&mut self, object: u64) -> bool {
        self.pins.remove_if_unbound(object).is_ok()
    }

    /// Zeroed DEVICE_LOCAL VRAM from this lane's pool.
    pub(super) fn vram_internal(&mut self, bar0: &mut Bar0, pages: u64) -> Option<u64> {
        let object = self.vram_alloc(bar0, INTERNAL, pages);
        (!v3::is_error(object)).then_some(object)
    }

    /// Queues `records` and a seal on `c`, runs them, returns the seal point.
    pub(super) fn submit_internal(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
        c: InternalCtx, records: &[ring::Record],
    ) -> Option<u64> {
        let ctx = self.contexts[c.k].filter(|x| x.token == c.token)?;
        let page = self.page_base + c.k;
        let r = ring_page(page);
        let point = self.queues.sealed(ctx.slot).unwrap_or(0) + 1;
        // SAFETY: the service's own ring page; no program holds a loan of it.
        unsafe {
            let tail = addr_of!((*r).tail).read_volatile();
            let head = self.queues.head(ctx.slot).unwrap_or(tail);
            if tail.wrapping_sub(head) as usize + records.len() + 1 > ring::RECORDS {
                return None;
            }
            let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
            for (i, rec) in records.iter().chain(core::iter::once(&seal)).enumerate() {
                addr_of_mut!((*r).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*rec);
            }
            addr_of_mut!((*r).tail).write_volatile(tail.wrapping_add(records.len() as u32 + 1));
        }
        if self.kick(session, bar0, clock, INTERNAL, ctx.slot) != 0 {
            return None;
        }
        Some(point)
    }

    /// Waits until `c` has passed `point`, at most `max_ms`.
    pub(super) fn wait_internal(
        &mut self, session: &mut Session<'_, '_>, bar0: &mut Bar0, clock: &mut GuardClock,
        c: InternalCtx, point: u64, max_ms: u64,
    ) -> bool {
        let started = sex_pdx::get_ticks();
        loop {
            match self.wait(session, bar0, clock, c.k, point) {
                v3::WAIT_DONE => return true,
                v3::WAIT_AGAIN if sex_pdx::get_ticks().wrapping_sub(started) < max_ms => {}
                _ => return false,
            }
        }
    }

    /// `pd`'s object by the number the service gave it.
    pub(super) fn pin_of(&self, pd: u32, object: u64) -> Option<sex_gpu_nv::vas_map::Pin> {
        self.pins.get(object).filter(|pin| pin.caller == pd)
    }

    /// Whether `point` of `pd`'s context is done; None when the context is gone or lost.
    pub(super) fn rendered(&self, pd: u32, token: u64, point: u64) -> Option<bool> {
        let (k, slot) = (0..MAX_CONTEXTS).find_map(|k| {
            self.contexts[k].filter(|c| c.token == token && c.owner_pd == pd).map(|c| (k, c.slot))
        })?;
        if self.dead || self.queues.lost(slot).unwrap_or(1) != 0 {
            return None;
        }
        Some(self.completed(k) >= point)
    }

    /// Lets this lane's program draw into `memory`, a loan PD53 holds (Display's frame
    /// spans), at `va`, an address the program left free. The answer names it for
    /// [`Self::frame_back`]; PD53 keeps the loan until [`Self::frame_lent`] is false.
    pub(super) fn lend_frame(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, pd: u32, va: u64,
        memory: core::ops::Range<u64>) -> Result<u64, &'static str> {
        if self.dead || !self.serves(pd) {
            return Err("no_program");
        }
        let bytes = memory.end.checked_sub(memory.start).ok_or("range")?;
        self.pins.free_for_frame(va, bytes)?;
        let object = self.pins.insert(INTERNAL, va, memory.start, bytes / PAGE).ok_or("full")?;
        if self.pins.record_bind(va, bytes, object).is_err() {
            let _ = self.pins.remove_if_unbound(object);
            return Err("full");
        }
        // SAFETY: the serve loop owns PRAMIN; the loan stays until the frame is back.
        let mapped = unsafe { self.vas.map_coherent(bar0, clock, va, bytes / PAGE, memory.start, memory, 0) };
        if let Err(error) = mapped {
            // Part of it may be mapped. If that can't be undone, the frame stays lent.
            let undone = self.frame_back(bar0, clock, object);
            log!("{} phase=frame_refused pd={} va={:#x} reason={} undone={:?}", LABEL, pd, va, error, undone);
            return Err(if undone.is_ok() { error } else { FRAME_STUCK });
        }
        Ok(object)
    }

    /// Takes a frame out of the program's address space. Only once the program's work on
    /// it is done ([`Self::rendered`]): a later write faults this lane, and only this one.
    pub(super) fn frame_back(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, object: u64)
        -> Result<(), &'static str> {
        let Some(pin) = self.lent_frame(object) else { return Ok(()) };
        let bytes = pin.pages * PAGE;
        let pins = &self.pins;
        // SAFETY: the serve loop owns PRAMIN; the invalidate ends before the loan does.
        unsafe { self.vas.unmap_range(bar0, clock, pin.address, pin.pages, |page| pins.is_sparse(page)) }?;
        self.pins.record_unbind_for(INTERNAL, pin.address, bytes).map_err(|()| "table")?;
        self.pins.remove_if_unbound(object).map(|_| ()).map_err(|_| "bound")
    }

    pub(super) fn frame_lent(&self, object: u64) -> bool {
        self.lent_frame(object).is_some()
    }

    fn lent_frame(&self, object: u64) -> Option<sex_gpu_nv::vas_map::Pin> {
        self.pin_of(INTERNAL, object).filter(|pin| pin.address != 0)
    }

    /// The program is leaving and its work has drained: every frame comes back.
    fn end_frames(&mut self, bar0: &mut Bar0, clock: &mut GuardClock) -> bool {
        loop {
            let Some(pin) = self.pins.caller_pins(INTERNAL).find(|pin| pin.address != 0) else { return true };
            if let Err(error) = self.frame_back(bar0, clock, pin.object) {
                log!("{} phase=frame_kept object={} va={:#x} reason={}", LABEL, pin.object, pin.address, error);
                return false;
            }
        }
    }

    /// Maps memory another lane's program owns, read only. The caller keeps the list and
    /// unmaps it before that memory goes back.
    pub(super) fn map_shared(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, va: u64,
        memory: core::ops::Range<u64>, vram: bool, kind: u8) -> Result<(), &'static str> {
        let pages = (memory.end - memory.start) / PAGE;
        // SAFETY: the serve loop owns PRAMIN; the memory stays the program's until unmapped.
        unsafe { self.vas.map_read_only(bar0, clock, va, pages, memory.start, memory, vram, kind) }
    }

    pub(super) fn unmap_shared(&mut self, bar0: &mut Bar0, clock: &mut GuardClock, va: u64, bytes: u64)
        -> Result<(), &'static str> {
        // SAFETY: the desktop waits for each of its submits, so none reads this now.
        unsafe { self.vas.unmap_range(bar0, clock, va, bytes / PAGE, |_| false) }
    }
}
