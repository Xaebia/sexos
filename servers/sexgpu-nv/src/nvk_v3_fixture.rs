// SPDX-License-Identifier: GPL-3.0-only
//! NVK contract v3, multi-client isolated sessions: up to `MAX_CLIENTS` (8)
//! concurrent programs, each with its own epoch, up to 3 contexts (main,
//! copy, bind), isolated pin table, and disjoint 256 KiB GPU VA bind slice
//! inside the 2 MiB `BIND_VA..BIND_END` window.
//!
//! Slot 0 occupies `0x0070_0000..0x0074_0000` so single-client probes such as
//! `nvkpin` and `nvk_sexos_probe` continue working unchanged at `0x0070_0000`.
//!
//! Non-fatal per-client fault containment (`fault_client`): malformed ring
//! records, out-of-bounds binds, timeouts, or abrupt client exits mark ONLY
//! that client's contexts `LOST`, unbind ONLY its GPU VA pages, call
//! `dma_lend::give_back` on ONLY its loaned pages, and leave all other active
//! clients and `sexdisplay` undisturbed.
//!
//! Reference-counted GA104 P-State boost: engages `BOOST_TO_MAX | CUDA`
//! (`flags=0x12, dur=30`) on `0 -> 1` active compute/3D clients, and clears
//! boost only on `1 -> 0` when the last boosted client closes, exits, or
//! faults.
//!
//! Live `USERD` direct-doorbell fast-path (`direct_doorbell_fastpath`):
//! - Batched multi-kick submission (`batch_kick`) drains up to
//!   `BATCH_KICK_MAX_RECORDS` (32) ring records per `USERD` doorbell write.
//! - Sub-millisecond TSC spin-then-yield completion polls coherent `release_word`
//!   before yielding or falling back to timer sleep, eliminating the 1–10 ms
//!   `sys_wait_self_ticks` floor on short compute dispatches.
//! - Per-client microsecond latency counters (`total_kicks`,
//!   `sub_ms_completions`, `last_tsc_cycles`) exposed via `QueryDoorbellInfo`
//!   and `[nvidia.nvk.v3] phase=bench kicks=<n> total_ms=<ms> avg_us=<us>`.
//!
//! Receipt lines: `[nvidia.nvk.v3] ...`.

#[cfg(not(test))]
use super::{
    vtd_guard::{check_events, GuardClock},
    Bar0,
};
#[cfg(not(test))]
use core::ops::Range;
#[cfg(not(test))]
use core::ptr::{addr_of, addr_of_mut};
#[cfg(not(test))]
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(test))]
use sex_gpu_nv::{
    compute_owned::V3FixtureChannel,
    nvk_queue::{push, Drain, Gpu, Op, Queues, Ranges, Rings},
    pramin, pte, rm::{self, Session}, tlb,
};
#[cfg(not(test))]
use sex_pdx::{
    dma_lend,
    nvidia_gpu::{ring_v3 as ring, v3},
    serial_record as log,
    PdxMessage,
};

#[cfg(not(test))]
const LABEL: &str = "[nvidia.nvk.v3]";
pub const MAX_CLIENTS: usize = 8;
const MAX_CONTEXTS: usize = 3;
#[cfg(not(test))]
const MAIN_CTX: usize = 0;
#[cfg(not(test))]
const COPY_CTX: usize = 1;
#[cfg(not(test))]
const BIND_CTX: usize = 2;
/// WaitPoint holds its reply at most this long before WAIT_AGAIN.
#[cfg(not(test))]
const WAIT_BOUND_MS: u64 = 200;
/// A departed owner's sealed work gets this long before its pins go anyway.
#[cfg(not(test))]
const EXIT_DRAIN_MS: u64 = 1_000;

const PAGE: u64 = 4096;
#[cfg(not(test))]
const WINDOW: u64 = 1 << 21;
/// Fixture bind window: starts in the fixture's 2 MiB table window
/// (0x0060_0000), above its eight command pages. Every slot must read zero
/// before a bind writes it.
pub const BIND_VA: u64 = 0x0070_0000;
pub const BIND_PAGES: u64 = 512;
const BIND_END: u64 = BIND_VA + BIND_PAGES * PAGE;
/// Disjoint per-client slice inside `BIND_VA..BIND_END`: 64 pages (256 KiB)
/// per client across `MAX_CLIENTS` (8) concurrent sessions.
pub const CLIENT_BIND_PAGES: u64 = BIND_PAGES / (MAX_CLIENTS as u64);
pub const CLIENT_BIND_BYTES: u64 = CLIENT_BIND_PAGES * PAGE;
const MAX_PINS: usize = 16;
const PENDING_POINTS: usize = 32;
/// Maximum ring records drained per `USERD` doorbell write in `batch_kick`.
pub const BATCH_KICK_MAX_RECORDS: usize = 32;
/// Sub-millisecond TSC spin window before cooperative yield in `direct_doorbell_fastpath`.
const FASTPATH_SPIN_US: u64 = 500;
/// Cooperative yield budget after TSC spin before falling back to `clock.wait()`.
const FASTPATH_YIELD_LIMIT: u32 = 32;
/// Periodic hardware benchmark telemetry interval (in kicks).
#[cfg(not(test))]
const BENCH_LOG_INTERVAL: u64 = 64;
/// Safe GPFIFO staging watermark below `V3_SLOTS` (32) before an intermediate doorbell flush.
#[cfg(not(test))]
const V3_SAFE_STAGE_LIMIT: u32 = 30;

/// Returns the disjoint `[start, end)` GPU VA bind slice for `client_slot`
/// (`0..MAX_CLIENTS`). Slot 0 is `0x0070_0000..0x0074_0000`.
pub const fn client_bind_range(client_slot: usize) -> (u64, u64) {
    let start = BIND_VA + (client_slot as u64) * CLIENT_BIND_BYTES;
    (start, start + CLIENT_BIND_BYTES)
}

#[derive(Clone, Copy)]
struct Context {
    token: u64,
    slot: usize,
    ring_va: u64,
    status_va: u64,
    is_bind: bool,
    completed: u64,
    /// Non-zero when fault containment has marked this context `LOST`.
    lost: u32,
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

    #[cfg(not(test))]
    fn payload_for(&self, point: u64) -> Option<u32> {
        self.pending[..self.pending_len]
            .iter()
            .find(|&&(p, _)| p >= point)
            .map(|&(_, payload)| payload)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pin {
    caller: u32,
    object: u64,
    device_address: u64,
    pages: u64,
    bound: Option<(u64, u64)>,
}

/// Hardware P-State boost transition produced by reference-counted tracking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoostAction {
    /// No RM call needed (refcount stayed > 0 or was unchanged).
    None,
    /// `0 -> 1` active boosted clients: engage GA104 P-State boost.
    Engage,
    /// `1 -> 0` active boosted clients: clear GA104 P-State boost.
    Clear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RemovePinError {
    Stale,
    Busy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FaultReport {
    slot: usize,
    reason: u32,
    contexts_lost: usize,
    unbound: usize,
    given_back: usize,
    pins_left: usize,
    boost_action: BoostAction,
    boosted_clients: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TeardownReport {
    owner_pd: u32,
    slot: usize,
    task: Option<u32>,
    unbound: usize,
    given_back: usize,
    kept_undrained: usize,
    pins_left: usize,
    boost_action: BoostAction,
    boosted_clients: u8,
}

/// Snapshot returned by the `QueryDoorbellInfo` helper for live hardware
/// latency telemetry (`[nvidia.nvk.v3] phase=bench ...`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DoorbellInfo {
    pub slot: usize,
    pub fastpath_enabled: bool,
    pub gp_put: u32,
    pub release_word: u32,
    pub total_kicks: u64,
    pub total_batched_records: u64,
    pub doorbell_writes: u64,
    pub sub_ms_completions: u64,
    pub last_tsc_cycles: u64,
    pub total_ms: u64,
    pub avg_us: u64,
}

/// Completion polling action chosen by `direct_doorbell_fastpath`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PollAction {
    /// Hardware `release_word` has reached or passed the waited timeline point.
    Complete,
    /// Stay in a zero-syscall coherent RAM poll loop using `spin_loop()`.
    Spin,
    /// Cooperatively yield CPU without entering the 1–10 ms timer sleep path.
    Yield,
    /// Fall back to `clock.wait()` / RM event check for long-running dispatches.
    Sleep,
}

/// Spin-then-yield completion policy for `direct_doorbell_fastpath`.
fn fastpath_poll_action(
    fastpath_enabled: bool,
    completed: u64,
    target: u64,
    elapsed_cycles: u64,
    spin_budget_cycles: u64,
    yields_done: u32,
) -> PollAction {
    if completed >= target {
        return PollAction::Complete;
    }
    if !fastpath_enabled {
        return PollAction::Sleep;
    }
    if elapsed_cycles < spin_budget_cycles {
        PollAction::Spin
    } else if yields_done < FASTPATH_YIELD_LIMIT {
        PollAction::Yield
    } else {
        PollAction::Sleep
    }
}

/// Caps a ring drain chunk to at most `max_records` (32) records per doorbell write.
/// Returns `(capped_tail, batch_count)` using modular `u32` ring arithmetic.
fn plan_batch_drain(head: u32, tail: u32, max_records: usize) -> (u32, u32) {
    let pending = tail.wrapping_sub(head);
    let cap = (max_records as u32).min(pending);
    (head.wrapping_add(cap), cap)
}

struct ClientSession {
    slot: usize,
    owner_pd: u32,
    epoch: u64,
    task: Option<u32>,
    contexts: [Option<Context>; MAX_CONTEXTS],
    pins: [Option<Pin>; MAX_PINS],
    /// Whether this client is currently counted in `SessionTable::boosted_clients`.
    boosted: bool,
    /// Set by `fault_client_state`; blocks further kicks/binds/pins until close or re-open.
    faulted: bool,
    fault_reason: u32,
    /// Enables batched multi-kick doorbell coalescing and TSC spin-then-yield completion.
    direct_doorbell_fastpath: bool,
    /// Last hardware `GP_PUT` observed/published for this client.
    last_gp_put: u32,
    /// Last hardware `release_word` observed for this client.
    last_release_word: u32,
    /// Total hardware kicks submitted by this client.
    total_kicks: u64,
    /// Total ring records drained across batched kicks.
    total_batched_records: u64,
    /// Total hardware `USERD` doorbell writes issued for this client.
    doorbell_writes: u64,
    /// Completions finished in under 1 ms (via sub-ms TSC spin-then-yield).
    sub_ms_completions: u64,
    /// TSC cycles measured on the most recent completed dispatch.
    last_tsc_cycles: u64,
    /// Cumulative TSC cycles across completed dispatches.
    total_tsc_cycles: u64,
    /// TSC timestamp of the most recent doorbell kick (0 if already accounted).
    last_kick_tsc: u64,
}

impl ClientSession {
    fn new(slot: usize, owner_pd: u32, epoch: u64, task: Option<u32>) -> Self {
        Self {
            slot,
            owner_pd,
            epoch,
            task,
            contexts: [None; MAX_CONTEXTS],
            pins: [None; MAX_PINS],
            boosted: false,
            faulted: false,
            fault_reason: 0,
            direct_doorbell_fastpath: true,
            last_gp_put: 0,
            last_release_word: 0,
            total_kicks: 0,
            total_batched_records: 0,
            doorbell_writes: 0,
            sub_ms_completions: 0,
            last_tsc_cycles: 0,
            total_tsc_cycles: 0,
            last_kick_tsc: 0,
        }
    }

    #[cfg(test)]
    fn set_direct_doorbell_fastpath(&mut self, enabled: bool) {
        self.direct_doorbell_fastpath = enabled;
    }

    fn record_kick(
        &mut self,
        gp_put: u32,
        release_word: u32,
        records_drained: u32,
        doorbell_writes: u64,
        now_tsc: u64,
    ) {
        self.last_gp_put = gp_put;
        self.last_release_word = release_word;
        self.total_batched_records = self.total_batched_records.saturating_add(u64::from(records_drained));
        if doorbell_writes > 0 {
            self.total_kicks = self.total_kicks.saturating_add(1);
            self.doorbell_writes = self.doorbell_writes.saturating_add(doorbell_writes);
            self.last_kick_tsc = now_tsc;
        }
    }

    fn record_completion(
        &mut self,
        gp_put: u32,
        release_word: u32,
        elapsed_cycles: u64,
        tsc_per_us: u64,
    ) -> (u64, bool) {
        self.last_gp_put = gp_put;
        self.last_release_word = release_word;
        self.last_tsc_cycles = elapsed_cycles;
        self.total_tsc_cycles = self.total_tsc_cycles.saturating_add(elapsed_cycles);
        self.last_kick_tsc = 0;
        let elapsed_us = elapsed_cycles / tsc_per_us.max(1);
        let sub_ms = elapsed_us < 1_000;
        if sub_ms {
            self.sub_ms_completions = self.sub_ms_completions.saturating_add(1);
        }
        (elapsed_us, sub_ms)
    }

    fn query_doorbell_info(&self, tsc_per_us: u64) -> DoorbellInfo {
        let total_us = self.total_tsc_cycles / tsc_per_us.max(1);
        let total_ms = total_us / 1_000;
        let avg_us = if self.total_kicks > 0 {
            total_us / self.total_kicks
        } else {
            0
        };
        DoorbellInfo {
            slot: self.slot,
            fastpath_enabled: self.direct_doorbell_fastpath,
            gp_put: self.last_gp_put,
            release_word: self.last_release_word,
            total_kicks: self.total_kicks,
            total_batched_records: self.total_batched_records,
            doorbell_writes: self.doorbell_writes,
            sub_ms_completions: self.sub_ms_completions,
            last_tsc_cycles: self.last_tsc_cycles,
            total_ms,
            avg_us,
        }
    }

    const fn bind_range(&self) -> (u64, u64) {
        client_bind_range(self.slot)
    }

    fn contains_bind(&self, va: u64, bytes: u64) -> bool {
        let (start, end) = self.bind_range();
        bytes != 0
            && va % PAGE == 0
            && bytes % PAGE == 0
            && va >= start
            && va.checked_add(bytes).is_some_and(|e| e <= end)
    }

    fn overlaps_existing_bind(&self, va: u64, bytes: u64) -> bool {
        let Some(end) = va.checked_add(bytes) else { return true };
        self.pins.iter().flatten().any(|p| {
            p.bound.is_some_and(|(b_va, b_bytes)| {
                let b_end = b_va.saturating_add(b_bytes);
                va < b_end && b_va < end
            })
        })
    }

    fn validate_bind(
        &self,
        va: u64,
        object: u64,
        offset: u64,
        bytes: u64,
        kind: u32,
    ) -> Result<Pin, &'static str> {
        if self.faulted {
            return Err("client_faulted");
        }
        if kind != 0 {
            return Err("unsupported_kind");
        }
        if !self.contains_bind(va, bytes) {
            return Err("outside_client_slice");
        }
        if offset % PAGE != 0 {
            return Err("unaligned_offset");
        }
        let pin = self
            .pins
            .iter()
            .flatten()
            .copied()
            .find(|p| p.object == object)
            .ok_or("unknown_object")?;
        if pin.bound.is_some() {
            return Err("already_bound");
        }
        if offset.checked_add(bytes).is_none_or(|e| e > pin.pages * PAGE) {
            return Err("offset_out_of_range");
        }
        if self.overlaps_existing_bind(va, bytes) {
            return Err("va_overlap");
        }
        Ok(pin)
    }

    fn mark_all_contexts_lost(&mut self, reason: u32) -> usize {
        self.faulted = true;
        if self.fault_reason == 0 {
            self.fault_reason = reason;
        }
        let mut count = 0;
        for ctx in self.contexts.iter_mut().flatten() {
            if ctx.lost == 0 {
                ctx.lost = reason;
            }
            count += 1;
        }
        count
    }

    fn find_context(&self, token: u64) -> Option<(usize, Context)> {
        (0..MAX_CONTEXTS)
            .find_map(|k| self.contexts[k].filter(|c| c.token == token).map(|c| (k, c)))
    }
}

/// Pure multi-client session, VA-slice isolation, fault-containment, and
/// reference-counted GA104 P-State boost state machine.
struct SessionTable {
    clients: [Option<ClientSession>; MAX_CLIENTS],
    next_epoch: u64,
    next_ctx_id: u64,
    next_object: u64,
    /// Number of currently active clients holding GA104 P-State boost.
    boosted_clients: u8,
}

impl SessionTable {
    fn new(initial_epoch: u64) -> Self {
        Self {
            clients: [const { None }; MAX_CLIENTS],
            next_epoch: initial_epoch.max(1),
            next_ctx_id: 1,
            next_object: 1,
            boosted_clients: 0,
        }
    }

    fn alloc_epoch(&mut self) -> u64 {
        let epoch = self.next_epoch;
        let next = self.next_epoch.wrapping_add(1) & ((1u64 << 48) - 1);
        self.next_epoch = next.max(1);
        epoch
    }

    fn alloc_ctx_token(&mut self, epoch: u64, k: usize) -> u64 {
        let ctx_id = self.next_ctx_id;
        self.next_ctx_id = self.next_ctx_id.wrapping_add(1).max(1);
        (epoch << 32) | ((ctx_id & 0x0fff_ffff) << 4) | (k as u64 + 1)
    }

    fn find_slot_by_pd(&self, owner_pd: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|c| c.as_ref().is_some_and(|s| s.owner_pd == owner_pd))
    }

    fn find_slot_by_pd_epoch(&self, owner_pd: u32, epoch: u64) -> Option<usize> {
        self.clients
            .iter()
            .position(|c| c.as_ref().is_some_and(|s| s.owner_pd == owner_pd && s.epoch == epoch))
    }

    fn find_slot_by_pd_task(&self, owner_pd: u32, task: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|c| c.as_ref().is_some_and(|s| s.owner_pd == owner_pd && s.task == Some(task)))
    }

    /// Open (or re-open) an isolated session for `owner_pd`.
    /// Returns `Ok((slot, epoch, reset_queue))` where `reset_queue` is true when
    /// a new or recovered session was created in `slot`.
    fn open(&mut self, owner_pd: u32) -> Result<(usize, u64, bool), ()> {
        if let Some(slot) = self.find_slot_by_pd(owner_pd) {
            let existing = self.clients[slot].as_ref().expect("slot occupied");
            if !existing.faulted {
                return Ok((slot, existing.epoch, false));
            }
            // Recovering after a previous fault: reuse the slot with a fresh epoch.
            let task = existing.task;
            let epoch = self.alloc_epoch();
            self.clients[slot] = Some(ClientSession::new(slot, owner_pd, epoch, task));
            return Ok((slot, epoch, true));
        }
        let slot = self.clients.iter().position(Option::is_none).ok_or(())?;
        let epoch = self.alloc_epoch();
        self.clients[slot] = Some(ClientSession::new(slot, owner_pd, epoch, None));
        Ok((slot, epoch, true))
    }

    fn context_for(&self, caller_pd: u32, token: u64) -> Option<(usize, usize, Context)> {
        let slot = self.find_slot_by_pd(caller_pd)?;
        let (k, ctx) = self.clients[slot].as_ref()?.find_context(token)?;
        Some((slot, k, ctx))
    }

    fn add_pin(
        &mut self,
        client_slot: usize,
        caller: u32,
        device_address: u64,
        pages: u64,
    ) -> Result<u64, ()> {
        let client = self.clients[client_slot].as_mut().ok_or(())?;
        if client.faulted || pages == 0 || pages > CLIENT_BIND_PAGES {
            return Err(());
        }
        let free = client.pins.iter().position(Option::is_none).ok_or(())?;
        let object = self.next_object;
        self.next_object += 1;
        client.pins[free] = Some(Pin {
            caller,
            object,
            device_address,
            pages,
            bound: None,
        });
        Ok(object)
    }

    #[cfg(test)]
    fn bind_pin(
        &mut self,
        client_slot: usize,
        va: u64,
        object: u64,
        offset: u64,
        bytes: u64,
        kind: u32,
    ) -> Result<Pin, &'static str> {
        let client = self.clients[client_slot].as_mut().ok_or("no_client")?;
        let pin = client.validate_bind(va, object, offset, bytes, kind)?;
        if let Some(p) = client.pins.iter_mut().flatten().find(|p| p.object == object) {
            p.bound = Some((va, bytes));
        }
        Ok(pin)
    }

    #[cfg(test)]
    fn unbind_pin(&mut self, client_slot: usize, va: u64, bytes: u64) -> Result<Pin, &'static str> {
        let client = self.clients[client_slot].as_mut().ok_or("no_client")?;
        if !client.contains_bind(va, bytes) {
            return Err("outside_client_slice");
        }
        let p = client
            .pins
            .iter_mut()
            .flatten()
            .find(|p| p.bound == Some((va, bytes)))
            .ok_or("not_bound")?;
        p.bound = None;
        Ok(*p)
    }

    fn take_unpinned(&mut self, client_slot: usize, object: u64) -> Result<(usize, Pin), RemovePinError> {
        let Some(client) = self.clients[client_slot].as_ref() else {
            return Err(RemovePinError::Stale);
        };
        let Some(i) = client.pins.iter().position(|p| p.is_some_and(|p| p.object == object)) else {
            return Err(RemovePinError::Stale);
        };
        let Some(pin) = client.pins[i] else {
            return Err(RemovePinError::Stale);
        };
        if pin.bound.is_some() {
            return Err(RemovePinError::Busy);
        }
        Ok((i, pin))
    }

    /// Reference-counted boost engage on compute/3D kick.
    /// Calls `hw_engage` ONLY on the `0 -> 1` transition.
    fn engage_boost_with<F, E>(&mut self, client_slot: usize, hw_engage: F) -> Result<BoostAction, E>
    where
        F: FnOnce() -> Result<(), E>,
    {
        let Some(client) = self.clients[client_slot].as_ref() else {
            return Ok(BoostAction::None);
        };
        if client.boosted || client.faulted {
            return Ok(BoostAction::None);
        }
        if self.boosted_clients == 0 {
            hw_engage()?;
            if let Some(client) = self.clients[client_slot].as_mut() {
                client.boosted = true;
            }
            self.boosted_clients = 1;
            Ok(BoostAction::Engage)
        } else {
            if let Some(client) = self.clients[client_slot].as_mut() {
                client.boosted = true;
            }
            self.boosted_clients = self.boosted_clients.saturating_add(1);
            Ok(BoostAction::None)
        }
    }

    /// Decrements `boosted_clients` if `client_slot` held boost.
    /// Returns `BoostAction::Clear` ONLY on the `1 -> 0` transition.
    fn release_boost(&mut self, client_slot: usize) -> BoostAction {
        let was_boosted = self.clients[client_slot]
            .as_mut()
            .is_some_and(|c| core::mem::replace(&mut c.boosted, false));
        if !was_boosted {
            return BoostAction::None;
        }
        self.boosted_clients = self.boosted_clients.saturating_sub(1);
        if self.boosted_clients == 0 {
            BoostAction::Clear
        } else {
            BoostAction::None
        }
    }

    /// Non-fatal per-client fault containment:
    /// marks ONLY `owner_pd`'s contexts `LOST`, unbinds ONLY its GPU VA pages,
    /// calls `give_back` on ONLY its loaned pages, and releases its boost ref.
    fn fault_client_state<U, G>(
        &mut self,
        owner_pd: u32,
        reason: u32,
        mut unbind_va: U,
        mut give_back: G,
    ) -> Option<FaultReport>
    where
        U: FnMut(u64, u64) -> Result<(), &'static str>,
        G: FnMut(u64) -> Result<(), u64>,
    {
        let slot = self.find_slot_by_pd(owner_pd)?;
        let (contexts_lost, unbound, given_back, pins_left) = {
            let client = self.clients[slot].as_mut()?;
            let contexts_lost = client.mark_all_contexts_lost(reason);
            let mut unbound = 0usize;
            let mut given_back = 0usize;
            for i in 0..MAX_PINS {
                let Some(mut pin) = client.pins[i] else { continue };
                if let Some((va, bytes)) = pin.bound {
                    if unbind_va(va, bytes / PAGE).is_err() {
                        continue;
                    }
                    pin.bound = None;
                    client.pins[i] = Some(pin);
                    unbound += 1;
                }
                if give_back(pin.device_address).is_ok() {
                    client.pins[i] = None;
                    given_back += 1;
                }
            }
            let pins_left = client.pins.iter().flatten().count();
            (contexts_lost, unbound, given_back, pins_left)
        };
        let boost_action = self.release_boost(slot);
        Some(FaultReport {
            slot,
            reason,
            contexts_lost,
            unbound,
            given_back,
            pins_left,
            boost_action,
            boosted_clients: self.boosted_clients,
        })
    }

    /// Cleanly tears down ONLY `client_slot` (on `Close` or `OP_APP_EXIT`),
    /// freeing its slot while leaving all other active clients undisturbed.
    fn teardown_client_state<U, G>(
        &mut self,
        client_slot: usize,
        drained: bool,
        mut unbind_va: U,
        mut give_back: G,
    ) -> Option<TeardownReport>
    where
        U: FnMut(u64, u64) -> Result<(), &'static str>,
        G: FnMut(u64) -> Result<(), u64>,
    {
        let (owner_pd, task, unbound, given_back, kept_undrained, pins_left) = {
            let client = self.clients[client_slot].as_mut()?;
            let owner_pd = client.owner_pd;
            let task = client.task;
            let mut unbound = 0usize;
            let mut given_back = 0usize;
            let mut kept_undrained = 0usize;
            for i in 0..MAX_PINS {
                let Some(mut pin) = client.pins[i] else { continue };
                if let Some((va, bytes)) = pin.bound {
                    if !drained {
                        kept_undrained += 1;
                        continue;
                    }
                    if unbind_va(va, bytes / PAGE).is_err() {
                        continue;
                    }
                    pin.bound = None;
                    client.pins[i] = Some(pin);
                    unbound += 1;
                }
                if give_back(pin.device_address).is_ok() {
                    client.pins[i] = None;
                    given_back += 1;
                }
            }
            let pins_left = client.pins.iter().flatten().count();
            (owner_pd, task, unbound, given_back, kept_undrained, pins_left)
        };
        let boost_action = self.release_boost(client_slot);
        self.clients[client_slot] = None;
        Some(TeardownReport {
            owner_pd,
            slot: client_slot,
            task,
            unbound,
            given_back,
            kept_undrained,
            pins_left,
            boost_action,
            boosted_clients: self.boosted_clients,
        })
    }

    /// `QueryDoorbellInfo` helper: returns a client's current fast-path
    /// `USERD` doorbell tracking and microsecond latency counters.
    fn query_doorbell_info(&self, client_slot: usize, tsc_per_us: u64) -> Option<DoorbellInfo> {
        self.clients
            .get(client_slot)?
            .as_ref()
            .map(|c| c.query_doorbell_info(tsc_per_us))
    }
}

// ============================================================================
// SexOS Hardware / PDX Service Implementation
// ============================================================================

#[cfg(not(test))]
/// Base of the pages grown from this service's arena (only arena pages can
/// be lent to a program): ring then status for each `(client_slot, ctx_k)`
/// pair (`MAX_CLIENTS * MAX_CONTEXTS * 2` = 48 pages).
static PAGES: AtomicU64 = AtomicU64::new(0);
#[cfg(not(test))]
const ARENA_PAGES: u64 = (MAX_CLIENTS * MAX_CONTEXTS * 2) as u64;

/// Per-client `Queues` state stored in static BSS to avoid consuming the
/// service's 64 KiB heap or stack. Exclusively accessed by `Service` on the
/// single-threaded serve loop.
#[cfg(not(test))]
static mut CLIENT_QUEUES: [Queues; MAX_CLIENTS] = [const {
    Queues::new(Ranges { usable: (0, 0), replay: (0, 0) })
}; MAX_CLIENTS];

#[cfg(not(test))]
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

#[cfg(not(test))]
fn arena_pages() -> Result<u64, u64> {
    let base = PAGES.load(Ordering::Relaxed);
    if base != 0 { return Ok(base); }
    let held = sex_pdx::program_memory::grow(0)?;
    let memory = if held.pages >= ARENA_PAGES {
        held
    } else {
        sex_pdx::program_memory::grow(ARENA_PAGES - held.pages)?
    };
    PAGES.store(memory.base, Ordering::Relaxed);
    Ok(memory.base)
}

#[cfg(not(test))]
fn ring_page(client_slot: usize, k: usize) -> *mut ring::Ring {
    let idx = (client_slot * MAX_CONTEXTS + k) as u64;
    (PAGES.load(Ordering::Relaxed) + 2 * idx * PAGE) as *mut ring::Ring
}

#[cfg(not(test))]
fn status_page(client_slot: usize, k: usize) -> *mut ring::Status {
    let idx = (client_slot * MAX_CONTEXTS + k) as u64;
    (PAGES.load(Ordering::Relaxed) + (2 * idx + 1) * PAGE) as *mut ring::Status
}

/// Where the fixture VAS keeps its leaf tables (local VRAM) and its root.
#[cfg(not(test))]
pub(super) struct Tables {
    pub local: Range<u64>,
    pub root: u64,
}

#[cfg(not(test))]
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

#[cfg(not(test))]
pub(super) struct Service<'a> {
    channel: V3FixtureChannel<'a>,
    exec_span: (u64, u64),
    sessions: SessionTable,
    tables: Tables,
    /// The last release payload staged on the channel, across every client/context.
    released: u32,
}

#[cfg(not(test))]
#[derive(Clone, Copy)]
struct FixtureRings {
    client_slot: usize,
    slots: [Option<usize>; MAX_CONTEXTS],
    /// Optional `(q_slot, capped_tail)` limit so `batch_kick` drains at most
    /// `BATCH_KICK_MAX_RECORDS` (32) records per doorbell write.
    batch_cap: Option<(usize, u32)>,
}

#[cfg(not(test))]
impl FixtureRings {
    fn from_contexts(
        client_slot: usize,
        contexts: &[Option<Context>; MAX_CONTEXTS],
        batch_cap: Option<(usize, u32)>,
    ) -> Self {
        Self {
            client_slot,
            slots: core::array::from_fn(|k| contexts[k].map(|c| c.slot)),
            batch_cap,
        }
    }

    fn kind(&self, slot: usize) -> usize {
        self.slots.iter().position(|&s| s == Some(slot)).unwrap_or(0)
    }

    fn raw_tail(&self, slot: usize) -> u32 {
        // SAFETY: the page is this service's; the program writes it through its loan.
        unsafe { addr_of!((*ring_page(self.client_slot, self.kind(slot))).tail).read_volatile() }
    }
}

#[cfg(not(test))]
impl Rings for FixtureRings {
    fn tail(&self, slot: usize) -> u32 {
        if let Some((capped_slot, capped_tail)) = self.batch_cap {
            if capped_slot == slot {
                return capped_tail;
            }
        }
        self.raw_tail(slot)
    }

    fn copy(&self, slot: usize, index: u32) -> Option<Op> {
        let at = index as usize % ring::RECORDS;
        // SAFETY: one volatile copy; the record is checked only after it.
        let record = unsafe {
            addr_of!((*ring_page(self.client_slot, self.kind(slot))).records[at]).read_volatile()
        };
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
#[cfg(not(test))]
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

#[cfg(not(test))]
struct FixtureGpu<'s, 'a> {
    channel: &'s mut V3FixtureChannel<'a>,
    bar0: &'s mut Bar0,
    clock: &'s mut GuardClock,
    tables: &'s Tables,
    client: &'s mut ClientSession,
    released: &'s mut u32,
    published: bool,
    /// When true (`direct_doorbell_fastpath`), `release()` stages GPFIFO entries
    /// without ringing `USERD` immediately; `flush_pending_doorbell()` commits
    /// the whole batch with a single doorbell write.
    defer_publish: bool,
    staged_uncommitted: bool,
    staged_entries: u32,
    doorbell_writes: u64,
}

#[cfg(not(test))]
impl FixtureGpu<'_, '_> {
    fn pin(&mut self, object: u64) -> Option<&mut Pin> {
        self.client.pins.iter_mut().flatten().find(|p| p.object == object)
    }

    fn ctx(&self, slot: usize) -> Option<&Context> {
        self.client.contexts.iter().flatten().find(|c| c.slot == slot)
    }

    fn ctx_mut(&mut self, slot: usize) -> Option<&mut Context> {
        self.client.contexts.iter_mut().flatten().find(|c| c.slot == slot)
    }

    /// Commits all staged GPFIFO entries with a single `USERD` doorbell write.
    fn flush_pending_doorbell(&mut self) -> Result<(), ()> {
        if !self.staged_uncommitted {
            return Ok(());
        }
        // SAFETY: every staged entry names the fixture's own mapped pages or
        // a bound pin, whose entries stay until its work has completed.
        unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
        self.staged_uncommitted = false;
        self.staged_entries = 0;
        self.published = true;
        self.doorbell_writes = self.doorbell_writes.saturating_add(1);
        Ok(())
    }

    fn flush_if_near_full(&mut self) -> Result<(), ()> {
        if self.defer_publish && self.staged_uncommitted && self.staged_entries >= V3_SAFE_STAGE_LIMIT {
            self.flush_pending_doorbell()?;
        }
        Ok(())
    }
}

#[cfg(not(test))]
impl Gpu for FixtureGpu<'_, '_> {
    fn exec(&mut self, _: usize, va: u64, bytes: u32, no_prefetch: bool) -> Result<(), ()> {
        self.flush_if_near_full()?;
        let entry = push::exec_entry(va, bytes, no_prefetch).ok_or(())?;
        self.channel.stage_entry(self.bar0, entry).map_err(|_| ())?;
        self.staged_entries = self.staged_entries.saturating_add(1);
        Ok(())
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
        self.flush_if_near_full()?;
        let words = push::acquire(self.channel.release_va(), u64::from(payload)).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        self.staged_entries = self.staged_entries.saturating_add(1);
        Ok(())
    }

    fn release(&mut self, slot: usize, point: u64) -> Result<(), ()> {
        let hw = self.channel.release_word();
        {
            let ctx = self.ctx_mut(slot).ok_or(())?;
            if ctx.is_bind { return Err(()); }
            ctx.advance(hw);
            if ctx.pending_len >= PENDING_POINTS { return Err(()); }
        }
        self.flush_if_near_full()?;
        let payload = self.released.wrapping_add(1);
        let words = push::release(self.channel.release_va(), u64::from(payload)).ok_or(())?;
        self.channel.stage_service(self.bar0, &words).map_err(|_| ())?;
        self.staged_entries = self.staged_entries.saturating_add(1);
        *self.released = payload;
        if let Some(ctx) = self.ctx_mut(slot) {
            ctx.pending[ctx.pending_len] = (point, payload);
            ctx.pending_len += 1;
        }
        if self.defer_publish {
            self.staged_uncommitted = true;
        } else {
            // SAFETY: every staged entry names the fixture's own mapped pages or
            // a bound pin, whose entries stay until its work has completed.
            unsafe { self.channel.publish(self.bar0) }.map_err(|_| ())?;
            self.staged_entries = 0;
            self.published = true;
            self.doorbell_writes = self.doorbell_writes.saturating_add(1);
        }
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
        self.client.pins.iter().flatten().find(|p| p.object == object).map(|p| p.pages * PAGE)
    }

    fn bind(&mut self, va: u64, object: u64, offset: u64, bytes: u64, kind: u32) -> Result<(), ()> {
        let pin = match self.client.validate_bind(va, object, offset, bytes, kind) {
            Ok(pin) => pin,
            Err(why) => {
                log!("{} phase=bind_refused slot={} caller={} object={} va={:#x} bytes={:#x} reason={}",
                    LABEL, self.client.slot, self.client.owner_pd, object, va, bytes, why);
                return Err(());
            }
        };
        let owned = pin.device_address..pin.device_address + pin.pages * PAGE;
        let result = map_entries(self.bar0, self.clock, self.tables, va, bytes / PAGE,
            Some((pin.device_address + offset, owned)));
        log!("{} phase=bind slot={} caller={} object={} va={:#x} bytes={:#x} device={:#x} result={:?}",
            LABEL, self.client.slot, self.client.owner_pd, object, va, bytes, pin.device_address + offset, result);
        result.map_err(|_| ())?;
        if let Some(p) = self.pin(object) { p.bound = Some((va, bytes)); }
        Ok(())
    }

    fn unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        if !self.client.contains_bind(va, bytes) {
            log!("{} phase=unbind_refused slot={} caller={} va={:#x} bytes={:#x} reason=outside_client_slice",
                LABEL, self.client.slot, self.client.owner_pd, va, bytes);
            return Err(());
        }
        let Some(p) = self.client.pins.iter_mut().flatten().find(|p| p.bound == Some((va, bytes))) else {
            return Err(());
        };
        p.bound = None;
        let result = map_entries(self.bar0, self.clock, self.tables, va, bytes / PAGE, None);
        log!("{} phase=unbind slot={} caller={} va={:#x} bytes={:#x} result={:?}",
            LABEL, self.client.slot, self.client.owner_pd, va, bytes, result);
        result.map_err(|_| ())
    }

    fn sparse(&mut self, _: u64, _: u64, _: bool) -> Result<(), ()> { Err(()) }
}

#[cfg(not(test))]
impl<'a> Service<'a> {
    pub(super) fn new(channel: V3FixtureChannel<'a>, epoch: u64, tables: Tables) -> Self {
        let (start, end) = channel.exec_span();
        for slot in 0..MAX_CLIENTS {
            // SAFETY: `Service` is constructed once on the single-threaded serve loop.
            unsafe {
                (*addr_of_mut!(CLIENT_QUEUES))[slot] = Queues::new(Ranges {
                    usable: (start, end),
                    replay: client_bind_range(slot),
                });
            }
        }
        log!("{} phase=ready epoch={} max_clients={} slice_bytes={:#x} exec={:#x}..{:#x} bind={:#x}..{:#x} release_va={:#x} put={} tables={:#x}..{:#x} root={:#x} large_window={}",
            LABEL, epoch, MAX_CLIENTS, CLIENT_BIND_BYTES, start, end, BIND_VA, BIND_END,
            channel.release_va(), channel.put(), tables.local.start, tables.local.end, tables.root,
            dma_lend::LARGE_PDS.contains(&sex_pdx::nvidia_gpu::GPU_PD) as u8);
        Self {
            channel,
            exec_span: (start, end),
            sessions: SessionTable::new(epoch),
            tables,
            released: 0,
        }
    }

    fn queues(&self, client_slot: usize) -> &Queues {
        // SAFETY: `Service` owns exclusive access to `CLIENT_QUEUES` on the serve loop.
        unsafe { &(*addr_of!(CLIENT_QUEUES))[client_slot] }
    }

    fn queues_mut(&mut self, client_slot: usize) -> &mut Queues {
        // SAFETY: `Service` owns exclusive access to `CLIENT_QUEUES` on the serve loop.
        unsafe { &mut (*addr_of_mut!(CLIENT_QUEUES))[client_slot] }
    }

    fn reset_client_queue(&mut self, client_slot: usize) {
        let usable = self.exec_span;
        let replay = client_bind_range(client_slot);
        *self.queues_mut(client_slot) = Queues::new(Ranges { usable, replay });
    }

    fn completed(&self, client_slot: usize, k: usize) -> u64 {
        let hw = self.channel.release_word();
        self.sessions.clients[client_slot]
            .as_ref()
            .and_then(|c| c.contexts[k])
            .map_or(0, |c| c.peek_completed(hw))
    }

    fn advance_completed(&mut self) {
        let hw = self.channel.release_word();
        for client in self.sessions.clients.iter_mut().flatten() {
            for c in client.contexts.iter_mut().flatten() {
                c.advance(hw);
            }
        }
    }

    fn publish_status(&self, client_slot: usize) {
        let Some(client) = self.sessions.clients[client_slot].as_ref() else { return };
        let hw = self.channel.release_word();
        let queues = self.queues(client_slot);
        for k in 0..MAX_CONTEXTS {
            let Some(c) = &client.contexts[k] else { continue };
            let s = status_page(client_slot, k);
            let q_lost = queues.lost(c.slot).unwrap_or(0);
            let lost = if c.lost != 0 { c.lost } else { q_lost };
            // SAFETY: the status page is written only here; the program's alias is read-only.
            unsafe {
                addr_of_mut!((*s).head).write_volatile(queues.head(c.slot).unwrap_or(0));
                addr_of_mut!((*s).completed).write_volatile(c.peek_completed(hw));
                addr_of_mut!((*s).lost).write_volatile(lost);
                addr_of_mut!((*s).awake).write_volatile(0);
            }
        }
    }

    fn ensure_watch(&mut self, client_slot: usize, caller: u32) -> Result<(), u64> {
        let Some(client) = self.sessions.clients[client_slot].as_mut() else {
            return Err(v3::STALE);
        };
        if client.task.is_none() {
            client.task = Some(sex_pdx::app_lifecycle::watch(caller)?);
        }
        Ok(())
    }

    fn apply_boost_clear(
        &self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        action: BoostAction,
        caller: u32,
    ) {
        if action == BoostAction::Clear {
            let _ = session.set_perf_boost(bar0, clock, rm::PERF_BOOST_FLAG_CLEAR, 0);
            log!("{} phase=perf_boost on=0 boosted_clients=0 caller={}", LABEL, caller);
        }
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
            v3::Call::Open => match self.sessions.open(m.caller_pd) {
                Ok((slot, epoch, reset_queue)) => {
                    if reset_queue {
                        self.reset_client_queue(slot);
                        let (va_start, va_end) = client_bind_range(slot);
                        log!("{} phase=open caller={} slot={} epoch={} bind={:#x}..{:#x}",
                            LABEL, m.caller_pd, slot, epoch, va_start, va_end);
                    }
                    epoch
                }
                Err(()) => v3::BUSY,
            },
            v3::Call::Close { epoch } => {
                let Some(slot) = self.sessions.find_slot_by_pd_epoch(m.caller_pd, epoch) else {
                    return v3::STALE;
                };
                self.close(session, bar0, clock, slot)
            }
            v3::Call::CtxCreate { epoch, engines } => {
                let Some(slot) = self.sessions.find_slot_by_pd_epoch(m.caller_pd, epoch) else {
                    return v3::STALE;
                };
                if self.sessions.clients[slot].as_ref().is_none_or(|c| c.faulted) {
                    return v3::LOST;
                }
                let Some(k) = context_slot(engines) else { return v3::UNSUPPORTED };
                if self.sessions.clients[slot].as_ref().is_some_and(|c| c.contexts[k].is_some()) {
                    return v3::BUSY;
                }
                self.create_context(slot, m.caller_pd, k, engines)
            }
            v3::Call::CtxPage { context, which } => match self.sessions.context_for(m.caller_pd, context) {
                Some((_, _, c)) if which == v3::PAGE_RING => c.ring_va,
                Some((_, _, c)) => c.status_va,
                None => v3::STALE,
            },
            v3::Call::CtxDestroy { context } => {
                let Some((client_slot, k, c)) = self.sessions.context_for(m.caller_pd, context) else {
                    return v3::STALE;
                };
                self.destroy_context(session, bar0, clock, client_slot, m.caller_pd, k, c)
            }
            v3::Call::Kick { context } => {
                let Some((client_slot, _, c)) = self.sessions.context_for(m.caller_pd, context) else {
                    return v3::STALE;
                };
                if self.sessions.clients[client_slot].as_ref().is_none_or(|s| s.faulted) || c.lost != 0 {
                    return v3::LOST;
                }
                if !c.is_bind {
                    let res = self.sessions.engage_boost_with(client_slot, || {
                        session.set_perf_boost(
                            bar0,
                            clock,
                            rm::PERF_BOOST_FLAG_BOOST_TO_MAX | rm::PERF_BOOST_FLAG_CUDA,
                            30,
                        )
                    });
                    if let Ok(BoostAction::Engage) = res {
                        log!("{} phase=perf_boost on=1 flags=0x12 dur=30 boosted_clients={} caller={}",
                            LABEL, self.sessions.boosted_clients, m.caller_pd);
                    }
                }
                self.kick(session, bar0, clock, client_slot, m.caller_pd, c.slot)
            }
            v3::Call::WaitPoint { context, point } => {
                let Some((client_slot, k, c)) = self.sessions.context_for(m.caller_pd, context) else {
                    return v3::STALE;
                };
                if self.sessions.clients[client_slot].as_ref().is_none_or(|s| s.faulted) || c.lost != 0 {
                    return v3::LOST;
                }
                self.wait(session, bar0, clock, client_slot, m.caller_pd, k, point)
            }
            v3::Call::MemPin { epoch, address, pages } => {
                let Some(slot) = self.sessions.find_slot_by_pd_epoch(m.caller_pd, epoch) else {
                    return v3::STALE;
                };
                if self.sessions.clients[slot].as_ref().is_none_or(|c| c.faulted) {
                    return v3::LOST;
                }
                self.pin(slot, m.caller_pd, address, pages)
            }
            v3::Call::MemUnpin { epoch, object } => {
                let Some(slot) = self.sessions.find_slot_by_pd_epoch(m.caller_pd, epoch) else {
                    return v3::STALE;
                };
                if self.sessions.clients[slot].as_ref().is_none_or(|c| c.faulted) {
                    return v3::LOST;
                }
                self.unpin(slot, object)
            }
            v3::Call::Timestamp { epoch } => {
                let Some(slot) = self.sessions.find_slot_by_pd_epoch(m.caller_pd, epoch) else {
                    return v3::STALE;
                };
                if self.sessions.clients[slot].as_ref().is_none_or(|c| c.faulted) {
                    return v3::LOST;
                }
                sex_pdx::get_ticks().saturating_mul(1_000_000) & ((1u64 << 63) - 1)
            }
        }
    }

    fn create_context(&mut self, client_slot: usize, caller: u32, k: usize, engines: u64) -> u64 {
        let Some(epoch) = self.sessions.clients[client_slot].as_ref().map(|c| c.epoch) else {
            return v3::STALE;
        };
        let token = self.sessions.alloc_ctx_token(epoch, k);
        if let Err(status) = arena_pages() {
            log!("{} phase=context_refused step=grow caller={} slot={} status={:#x}",
                LABEL, caller, client_slot, status);
            return v3::DENIED;
        }
        let Some(q_slot) = self.queues_mut(client_slot).create(token, engines) else {
            return v3::BUSY;
        };
        let is_bind = engines == v3::ENGINE_BIND;
        let s = status_page(client_slot, k);
        // SAFETY: two arena pages of this service dedicated to `(client_slot, k)`; neither is lent yet.
        unsafe {
            (ring_page(client_slot, k) as *mut u8).write_bytes(0, ring::PAGE);
            (s as *mut u8).write_bytes(0, ring::PAGE);
            addr_of_mut!((*s).magic).write_volatile(ring::MAGIC);
            addr_of_mut!((*s).version).write_volatile(ring::VERSION);
            addr_of_mut!((*s).epoch).write_volatile(epoch);
            addr_of_mut!((*s).context).write_volatile(token);
            addr_of_mut!((*s).release_va).write_volatile(if !is_bind { self.channel.release_va() } else { 0 });
        }
        use sex_pdx::app_lifecycle as life;
        let lent = self.ensure_watch(client_slot, caller).map_err(|e| ("watch", e)).and_then(|()| {
            let ring_va = life::lend(caller, ring_page(client_slot, k) as u64, true).map_err(|e| ("lend_ring", e))?;
            let status_va = life::lend(caller, status_page(client_slot, k) as u64, false).map_err(|e| ("lend_status", e))?;
            Ok((ring_va, status_va))
        });
        match lent {
            Ok((ring_va, status_va)) => {
                let task = self.sessions.clients[client_slot].as_ref().and_then(|c| c.task);
                log!("{} phase=context slot={} token={:#x} engines={:#x} caller={} task={:?} ring={:#x} status={:#x}",
                    LABEL, client_slot, token, engines, caller, task, ring_va, status_va);
                log!("{} phase=context_base slot={} token={:#x} released={:#x} release_word={:#x}",
                    LABEL, client_slot, token, self.released, self.channel.release_word());
                if let Some(client) = self.sessions.clients[client_slot].as_mut() {
                    client.contexts[k] = Some(Context {
                        token,
                        slot: q_slot,
                        ring_va,
                        status_va,
                        is_bind,
                        completed: 0,
                        lost: 0,
                        pending: [(0, 0); PENDING_POINTS],
                        pending_len: 0,
                    });
                }
                token
            }
            Err((step, status)) => {
                log!("{} phase=context_refused step={} caller={} slot={} status={:#x}",
                    LABEL, step, caller, client_slot, status);
                self.queues_mut(client_slot).destroy(q_slot);
                v3::DENIED
            }
        }
    }

    fn destroy_context(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        caller: u32,
        k: usize,
        c: Context,
    ) -> u64 {
        let sealed = self.queues(client_slot).sealed(c.slot).unwrap_or(0);
        let lost = c.lost != 0 || self.queues(client_slot).lost(c.slot).unwrap_or(0) != 0;
        if !c.is_bind && !lost {
            let started = sex_pdx::get_ticks();
            while self.completed(client_slot, k) < sealed
                && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS
            {
                let _ = check_events(session, bar0, clock);
                if clock.wait().is_err() { break; }
            }
            if self.completed(client_slot, k) < sealed {
                self.fault_client(session, bar0, clock, caller, ring::LOST_TIMEOUT);
                return v3::LOST;
            }
        }
        if let Some(client) = self.sessions.clients[client_slot].as_mut() {
            client.contexts[k] = None;
        }
        self.queues_mut(client_slot).destroy(c.slot);
        log!("{} phase=ctx_destroy client_slot={} token={:#x} ctx_k={}", LABEL, client_slot, c.token, k);
        0
    }

    /// MemPin: take the caller's kernel offer (it names PD 53, read and
    /// write) with the large-window self-loan, bounded to the client's slice.
    fn pin(&mut self, client_slot: usize, caller: u32, address: u64, pages: u64) -> u64 {
        if pages == 0 || pages > CLIENT_BIND_PAGES { return v3::UNSUPPORTED; }
        let has_free = self.sessions.clients[client_slot]
            .as_ref()
            .is_some_and(|c| c.pins.iter().any(Option::is_none));
        if !has_free { return v3::BUSY; }
        if let Err(status) = self.ensure_watch(client_slot, caller) {
            log!("{} phase=pin_refused step=watch caller={} slot={} status={:#x}",
                LABEL, caller, client_slot, status);
            return v3::DENIED;
        }
        let access = dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE;
        match dma_lend::lend_self(caller, address, pages * PAGE, access) {
            Ok(loan) if loan.pages == pages => {
                match self.sessions.add_pin(client_slot, caller, loan.device_address, pages) {
                    Ok(object) => {
                        log!("{} phase=pin slot={} object={} caller={} va={:#x} pages={} device={:#x}",
                            LABEL, client_slot, object, caller, address, pages, loan.device_address);
                        object
                    }
                    Err(()) => {
                        let _ = dma_lend::give_back(loan.device_address);
                        v3::BUSY
                    }
                }
            }
            Ok(loan) => {
                let back = dma_lend::give_back(loan.device_address);
                log!("{} phase=pin_refused step=pages caller={} slot={} want={} got={} give_back={:?}",
                    LABEL, caller, client_slot, pages, loan.pages, back);
                v3::DENIED
            }
            Err(status) => {
                log!("{} phase=pin_refused step=lend_self caller={} slot={} va={:#x} pages={} status={:#x}",
                    LABEL, caller, client_slot, address, pages, status);
                v3::DENIED
            }
        }
    }

    fn unpin(&mut self, client_slot: usize, object: u64) -> u64 {
        let (i, pin) = match self.sessions.take_unpinned(client_slot, object) {
            Ok(pair) => pair,
            Err(RemovePinError::Stale) => return v3::STALE,
            Err(RemovePinError::Busy) => return v3::BUSY,
        };
        let back = dma_lend::give_back(pin.device_address);
        log!("{} phase=give_back slot={} object={} device={:#x} pages={} result={:?} why=unpin",
            LABEL, client_slot, object, pin.device_address, pin.pages, back);
        if back.is_err() { return v3::BUSY; }
        if let Some(client) = self.sessions.clients[client_slot].as_mut() {
            client.pins[i] = None;
        }
        0
    }

    /// `QueryDoorbellInfo` v3 helper: returns a client's live `USERD` doorbell
    /// state and microsecond latency counters.
    pub(super) fn query_doorbell_info(&self, client_slot: usize) -> Option<DoorbellInfo> {
        let tsc_per_us = super::TSC_PER_US.load(Ordering::Relaxed).max(1);
        self.sessions.query_doorbell_info(client_slot, tsc_per_us)
    }

    /// Emits `[nvidia.nvk.v3] phase=bench kicks=<n> total_ms=<ms> avg_us=<us>`
    /// hardware telemetry for `client_slot`.
    fn log_doorbell_bench(&self, client_slot: usize) {
        if let Some(info) = self.query_doorbell_info(client_slot) {
            if info.total_kicks > 0 {
                log!(
                    "{} phase=bench kicks={} total_ms={} avg_us={} sub_ms={} doorbells={} gp_put={} release_word={:#x}",
                    LABEL,
                    info.total_kicks,
                    info.total_ms,
                    info.avg_us,
                    info.sub_ms_completions,
                    info.doorbell_writes,
                    info.gp_put,
                    info.release_word
                );
            }
        }
    }

    fn drain_slot_batched(
        &mut self,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        q_slot: usize,
        defer_publish: bool,
    ) -> (Drain, bool, u64, u32) {
        let q_head = self.queues(client_slot).head(q_slot).unwrap_or(0);
        let Some(client) = self.sessions.clients[client_slot].as_mut() else {
            return (Drain::Lost(ring::LOST_RECORD), false, 0, 0);
        };
        let probe_rings = FixtureRings::from_contexts(client_slot, &client.contexts, None);
        let raw_tail = probe_rings.raw_tail(q_slot);
        let (capped_tail, _planned) = plan_batch_drain(q_head, raw_tail, BATCH_KICK_MAX_RECORDS);
        let batch_cap = if defer_publish {
            Some((q_slot, capped_tail))
        } else {
            None
        };
        let rings = FixtureRings::from_contexts(client_slot, &client.contexts, batch_cap);
        let mut gpu = FixtureGpu {
            channel: &mut self.channel,
            bar0,
            clock,
            tables: &self.tables,
            client,
            released: &mut self.released,
            published: false,
            defer_publish,
            staged_uncommitted: false,
            staged_entries: 0,
            doorbell_writes: 0,
        };
        // SAFETY: `CLIENT_QUEUES[client_slot]` is disjoint from `self.sessions` and `self.channel`.
        let queues = unsafe { &mut (*addr_of_mut!(CLIENT_QUEUES))[client_slot] };
        let mut drained = queues.drain(q_slot, &rings, &mut gpu);
        if !matches!(drained, Drain::Lost(_)) && gpu.flush_pending_doorbell().is_err() {
            drained = Drain::Lost(ring::LOST_FAULT);
        }
        let remaining = raw_tail.wrapping_sub(queues.head(q_slot).unwrap_or(q_head));
        (drained, gpu.published, gpu.doorbell_writes, remaining)
    }

    fn drain_slot(
        &mut self,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        q_slot: usize,
    ) -> (Drain, bool) {
        let (drained, published, _, _) =
            self.drain_slot_batched(bar0, clock, client_slot, q_slot, false);
        (drained, published)
    }

    /// Batched multi-kick submission: drains up to `BATCH_KICK_MAX_RECORDS` (32)
    /// ring records per `USERD` doorbell write and updates per-client kick/latency
    /// counters (`total_kicks`, `doorbell_writes`, `last_gp_put`, `last_release_word`).
    fn batch_kick(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        caller: u32,
        q_slot: usize,
    ) -> u64 {
        if let Err(error) = check_events(session, bar0, clock) {
            log!("{} phase=kick_events caller={} slot={} reason={:?}", LABEL, caller, client_slot, error);
            self.fault_client(session, bar0, clock, caller, ring::LOST_FAULT);
            return v3::LOST;
        }
        let fastpath = self.sessions.clients[client_slot]
            .as_ref()
            .is_some_and(|c| c.direct_doorbell_fastpath);
        let mut total_consumed = 0u32;
        let mut any_published = false;
        let mut total_doorbells = 0u64;
        let mut last_drain = Drain::Consumed(0);
        // Drain in batches of up to BATCH_KICK_MAX_RECORDS (32) per doorbell write.
        for _ in 0..4 {
            let (drained, published, doorbells, remaining) =
                self.drain_slot_batched(bar0, clock, client_slot, q_slot, fastpath);
            any_published |= published;
            total_doorbells = total_doorbells.saturating_add(doorbells);
            last_drain = drained;
            match drained {
                Drain::Consumed(n) => {
                    total_consumed = total_consumed.saturating_add(n);
                    if n == 0 || remaining == 0 || !fastpath {
                        break;
                    }
                }
                Drain::Parked | Drain::Lost(_) => break,
            }
        }
        let now_tsc = super::rdtsc();
        let gp_put = self.channel.put();
        let release_word = self.channel.release_word();
        if let Some(client) = self.sessions.clients[client_slot].as_mut() {
            client.record_kick(gp_put, release_word, total_consumed, total_doorbells, now_tsc);
        }
        let head = self.queues(client_slot).head(q_slot);
        let sealed = self.queues(client_slot).sealed(q_slot);
        let total_kicks = self.sessions.clients[client_slot]
            .as_ref()
            .map_or(0, |c| c.total_kicks);
        // Log initial kick and non-fastpath kicks; suppress per-kick UART chatter during fastpath bursts.
        if !fastpath || total_kicks <= 1 || matches!(last_drain, Drain::Lost(_)) {
            log!(
                "{} phase=kick client_slot={} q_slot={} drained={:?} head={:?} sealed={:?} put={} published={} doorbells={}",
                LABEL, client_slot, q_slot, last_drain, head, sealed, gp_put, any_published as u8, total_doorbells
            );
        }
        self.advance_completed();
        self.publish_status(client_slot);
        match last_drain {
            Drain::Lost(why) => {
                self.fault_client(session, bar0, clock, caller, why);
                v3::LOST
            }
            _ => 0,
        }
    }

    fn kick(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        caller: u32,
        q_slot: usize,
    ) -> u64 {
        self.batch_kick(session, bar0, clock, client_slot, caller, q_slot)
    }

    fn wait(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        caller: u32,
        k: usize,
        point: u64,
    ) -> u64 {
        let Some((q_slot, is_bind, fastpath, kick_tsc)) = self.sessions.clients[client_slot]
            .as_ref()
            .and_then(|s| s.contexts[k].map(|c| (c.slot, c.is_bind, s.direct_doorbell_fastpath, s.last_kick_tsc)))
        else {
            return v3::STALE;
        };
        let started = sex_pdx::get_ticks();
        let wait_start_tsc = super::rdtsc();
        let tsc_per_us = super::TSC_PER_US.load(Ordering::Relaxed).max(1);
        let spin_budget_cycles = FASTPATH_SPIN_US.saturating_mul(tsc_per_us);
        let mut yields_done = 0u32;

        loop {
            let client_lost = self.sessions.clients[client_slot]
                .as_ref()
                .is_none_or(|s| s.faulted || s.contexts[k].is_none_or(|c| c.lost != 0));
            if client_lost || self.queues(client_slot).lost(q_slot).unwrap_or(0) != 0 {
                return v3::LOST;
            }
            if is_bind && self.completed(client_slot, k) < point {
                let (drained, _) = self.drain_slot(bar0, clock, client_slot, q_slot);
                if let Drain::Lost(why) = drained {
                    self.fault_client(session, bar0, clock, caller, why);
                    return v3::LOST;
                }
            }
            let completed = self.completed(client_slot, k);
            let sealed = self.queues(client_slot).sealed(q_slot).unwrap_or(0);
            if !is_bind && point > sealed && completed < point {
                self.publish_status(client_slot);
                log!(
                    "{} phase=wait_again client_slot={} context={} point={} completed={} sealed={} pending={:?}",
                    LABEL, client_slot, k, point, completed, sealed, self.channel.pending(bar0)
                );
                return v3::WAIT_AGAIN;
            }

            let now_tsc = super::rdtsc();
            let action = fastpath_poll_action(
                fastpath && !is_bind,
                completed,
                point,
                now_tsc.saturating_sub(wait_start_tsc),
                spin_budget_cycles,
                yields_done,
            );
            match action {
                PollAction::Complete => {
                    self.advance_completed();
                    self.publish_status(client_slot);
                    let gp_put = self.channel.put();
                    let hw = self.channel.release_word();
                    let ref_tsc = if kick_tsc != 0 { kick_tsc } else { wait_start_tsc };
                    let elapsed_cycles = now_tsc.saturating_sub(ref_tsc);
                    let (elapsed_us, total_kicks) = if !is_bind {
                        if let Some(client) = self.sessions.clients[client_slot].as_mut() {
                            let (us, _) = client.record_completion(gp_put, hw, elapsed_cycles, tsc_per_us);
                            (us, client.total_kicks)
                        } else {
                            (elapsed_cycles / tsc_per_us, 0)
                        }
                    } else {
                        (elapsed_cycles / tsc_per_us, 0)
                    };
                    if !fastpath || is_bind || total_kicks <= 1 {
                        log!(
                            "{} phase=completed client_slot={} context={} point={} release_word={:#x} pending={:?} ms={} us={}",
                            LABEL, client_slot, k, point, hw, self.channel.pending(bar0),
                            sex_pdx::get_ticks().wrapping_sub(started), elapsed_us
                        );
                    }
                    if !is_bind && total_kicks > 0 && total_kicks % BENCH_LOG_INTERVAL == 0 {
                        self.log_doorbell_bench(client_slot);
                    }
                    return v3::WAIT_DONE;
                }
                PollAction::Spin => {
                    core::hint::spin_loop();
                }
                PollAction::Yield => {
                    yields_done = yields_done.saturating_add(1);
                    sex_pdx::sys_yield();
                }
                PollAction::Sleep => {
                    if let Err(error) = check_events(session, bar0, clock) {
                        log!(
                            "{} phase=wait_events caller={} slot={} point={} reason={:?}",
                            LABEL, caller, client_slot, point, error
                        );
                        self.fault_client(session, bar0, clock, caller, ring::LOST_FAULT);
                        return v3::LOST;
                    }
                    self.advance_completed();
                    self.publish_status(client_slot);
                    if self.completed(client_slot, k) >= point {
                        continue;
                    }
                    if sex_pdx::get_ticks().wrapping_sub(started) >= WAIT_BOUND_MS {
                        log!(
                            "{} phase=wait_again client_slot={} context={} point={} completed={} sealed={} pending={:?}",
                            LABEL, client_slot, k, point, self.completed(client_slot, k), sealed, self.channel.pending(bar0)
                        );
                        return v3::WAIT_AGAIN;
                    }
                    if clock.wait().is_err() {
                        self.fault_client(session, bar0, clock, caller, ring::LOST_TIMEOUT);
                        return v3::LOST;
                    }
                }
            }
        }
    }

    fn client_hw_drained(&self, client_slot: usize) -> bool {
        let Some(client) = self.sessions.clients[client_slot].as_ref() else { return true };
        let queues = self.queues(client_slot);
        (0..MAX_CONTEXTS).all(|k| {
            let Some(c) = client.contexts[k] else { return true };
            if c.is_bind || c.lost != 0 || queues.lost(c.slot).unwrap_or(0) != 0 {
                return true;
            }
            self.completed(client_slot, k) >= queues.sealed(c.slot).unwrap_or(0)
        })
    }

    /// Non-fatal per-client fault containment & recovery:
    /// Marks ONLY `owner_pd`'s contexts `LOST`, unbinds ONLY its GPU VA pages,
    /// returns ONLY its `dma_lend` pages via `give_back`, and releases its
    /// P-State boost refcount without disturbing any other client or `sexdisplay`.
    pub(super) fn fault_client(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        owner_pd: u32,
        reason: u32,
    ) -> bool {
        let Some(client_slot) = self.sessions.find_slot_by_pd(owner_pd) else {
            return false;
        };
        // Wait for any already-sealed hardware work of THIS client to drain
        // before unmapping its pages (unless we are already handling a timeout).
        if reason != ring::LOST_TIMEOUT {
            let started = sex_pdx::get_ticks();
            while !self.client_hw_drained(client_slot)
                && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS
            {
                let _ = check_events(session, bar0, clock);
                if clock.wait().is_err() { break; }
            }
        }
        self.advance_completed();

        let tables = &self.tables;
        let report = self.sessions.fault_client_state(
            owner_pd,
            reason,
            |va, pages| {
                let res = map_entries(bar0, clock, tables, va, pages, None);
                log!("{} phase=unbind slot={} caller={} va={:#x} bytes={:#x} result={:?} why=fault",
                    LABEL, client_slot, owner_pd, va, pages * PAGE, res);
                res
            },
            |device_address| {
                let res = dma_lend::give_back(device_address);
                log!("{} phase=give_back slot={} caller={} device={:#x} result={:?} why=fault",
                    LABEL, client_slot, owner_pd, device_address, res);
                res.map(|_| ())
            },
        );
        let Some(report) = report else { return false };

        // Destroy ONLY this client's queue slots while retaining Context status
        // entries (with `lost = reason`) so `publish_status` reports `LOST`.
        let mut q_slots = [None; MAX_CONTEXTS];
        if let Some(client) = self.sessions.clients[client_slot].as_ref() {
            for k in 0..MAX_CONTEXTS {
                q_slots[k] = client.contexts[k].map(|c| c.slot);
            }
        }
        for q_slot in q_slots.into_iter().flatten() {
            self.queues_mut(client_slot).destroy(q_slot);
        }
        self.publish_status(client_slot);
        self.apply_boost_clear(session, bar0, clock, report.boost_action, owner_pd);

        log!("{} phase=fault_client owner_pd={} slot={} reason={} contexts_lost={} unbound={} given_back={} pins_left={} boosted_clients={}",
            LABEL, owner_pd, report.slot, report.reason, report.contexts_lost,
            report.unbound, report.given_back, report.pins_left, report.boosted_clients);
        true
    }

    fn teardown_client(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
        task_override: Option<u32>,
        why: &str,
    ) {
        let Some(target) = self.sessions.clients[client_slot].as_ref().map(|c| c.owner_pd) else {
            return;
        };
        let started = sex_pdx::get_ticks();
        while !self.client_hw_drained(client_slot)
            && sex_pdx::get_ticks().wrapping_sub(started) < EXIT_DRAIN_MS
        {
            let _ = check_events(session, bar0, clock);
            if clock.wait().is_err() { break; }
        }
        self.advance_completed();
        let drained = self.client_hw_drained(client_slot);
        let pin_count = self.sessions.clients[client_slot]
            .as_ref()
            .map_or(0, |c| c.pins.iter().flatten().count());
        let task = task_override.or_else(|| self.sessions.clients[client_slot].as_ref().and_then(|c| c.task));
        self.log_doorbell_bench(client_slot);
        log!("{} phase=teardown why={} slot={} caller={} task={:?} drained={} pins={}",
            LABEL, why, client_slot, target, task, drained as u8, pin_count);

        let tables = &self.tables;
        let report = self.sessions.teardown_client_state(
            client_slot,
            drained,
            |va, pages| {
                let res = map_entries(bar0, clock, tables, va, pages, None);
                log!("{} phase=unbind slot={} caller={} va={:#x} bytes={:#x} result={:?} why={}",
                    LABEL, client_slot, target, va, pages * PAGE, res, why);
                res
            },
            |device_address| {
                let res = dma_lend::give_back(device_address);
                log!("{} phase=give_back slot={} caller={} device={:#x} result={:?} why={}",
                    LABEL, client_slot, target, device_address, res, why);
                res.map(|_| ())
            },
        );
        self.reset_client_queue(client_slot);
        if let Some(report) = report {
            self.apply_boost_clear(session, bar0, clock, report.boost_action, report.owner_pd);
            let unwatched = task.or(report.task).map(|t| sex_pdx::app_lifecycle::unwatch(report.owner_pd, t));
            log!("{} phase=owner_gone why={} slot={} caller={} unbound={} given_back={} kept={} pins_left={} boosted_clients={} unwatch={:?} ms={}",
                LABEL, why, report.slot, report.owner_pd, report.unbound, report.given_back,
                report.kept_undrained, report.pins_left, report.boosted_clients, unwatched,
                sex_pdx::get_ticks().wrapping_sub(started));
        }
    }

    fn close(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        client_slot: usize,
    ) -> u64 {
        let task = self.sessions.clients[client_slot].as_mut().and_then(|c| c.task.take());
        self.teardown_client(session, bar0, clock, client_slot, task, "close");
        0
    }

    /// A watched client's run ended (`OP_APP_EXIT` to this watcher). Drain ONLY
    /// its sealed hardware work, unmap and give back ONLY its pins, drop ONLY
    /// its contexts, and leave all other active clients undisturbed.
    fn owner_exit(
        &mut self,
        session: &mut Session<'_, '_>,
        bar0: &mut Bar0,
        clock: &mut GuardClock,
        target: u32,
        task: u32,
    ) {
        let Some(client_slot) = self.sessions.find_slot_by_pd_task(target, task) else {
            log!("{} phase=exit_other target={} task={}", LABEL, target, task);
            let _ = sex_pdx::app_lifecycle::unwatch(target, task);
            return;
        };
        self.teardown_client(session, bar0, clock, client_slot, Some(task), "exit");
    }
}

/// Answers both the v1 queue's terminal polls and v3 calls, forever.
#[cfg(not(test))]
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

// ============================================================================
// Host Unit Tests (`rustc --test --edition 2021 servers/sexgpu-nv/src/nvk_v3_fixture.rs`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const LOST_FAULT: u32 = 2;
    const LOST_RECORD: u32 = 3;
    const LOST_TIMEOUT: u32 = 4;

    fn make_ctx(table: &mut SessionTable, slot: usize, k: usize, is_bind: bool) -> u64 {
        let epoch = table.clients[slot].as_ref().unwrap().epoch;
        let token = table.alloc_ctx_token(epoch, k);
        table.clients[slot].as_mut().unwrap().contexts[k] = Some(Context {
            token,
            slot: k,
            ring_va: 0x1000_0000 + (slot as u64) * 0x10000 + (k as u64) * 0x2000,
            status_va: 0x1000_1000 + (slot as u64) * 0x10000 + (k as u64) * 0x2000,
            is_bind,
            completed: 0,
            lost: 0,
            pending: [(0, 0); PENDING_POINTS],
            pending_len: 0,
        });
        token
    }

    #[test]
    fn eight_concurrent_clients_open_pin_bind_without_collision() {
        let mut table = SessionTable::new(1);
        let mut objects = [0u64; MAX_CLIENTS];
        let mut tokens = [0u64; MAX_CLIENTS];

        // Open 8 concurrent clients; verify disjoint 256 KiB VA slices and slot 0 backwards compat.
        for i in 0..MAX_CLIENTS {
            let pd = 100 + i as u32;
            let (slot, epoch, reset) = table.open(pd).expect("slot available");
            assert_eq!(slot, i);
            assert_eq!(epoch, (i + 1) as u64);
            assert!(reset);

            // Idempotent re-open returns same slot & epoch without reset.
            let (slot2, epoch2, reset2) = table.open(pd).expect("idempotent open");
            assert_eq!((slot2, epoch2, reset2), (slot, epoch, false));

            let (va_start, va_end) = client_bind_range(slot);
            assert_eq!(va_start, BIND_VA + (i as u64) * 0x4_0000);
            assert_eq!(va_end - va_start, 0x4_0000);

            tokens[i] = make_ctx(&mut table, slot, 0, false);
            let dev_addr = 0x8000_0000 + (i as u64) * 0x10_0000;
            let obj = table.add_pin(slot, pd, dev_addr, 4).expect("pin succeeds");
            objects[i] = obj;

            // Bind at the start of this client's disjoint VA slice.
            let bound = table
                .bind_pin(slot, va_start, obj, 0, 4 * PAGE, 0)
                .expect("bind within own slice succeeds");
            assert_eq!(bound.device_address, dev_addr);
        }

        // Slot 0 keeps exact backwards-compatible `0x0070_0000..0x0074_0000` range.
        assert_eq!(client_bind_range(0), (0x0070_0000, 0x0074_0000));
        assert_eq!(client_bind_range(7), (0x008c_0000, 0x0090_0000));
        assert_eq!(client_bind_range(7).1, BIND_END);

        // 9th concurrent client is refused with BUSY (Err(())).
        assert_eq!(table.open(999), Err(()));

        // Cross-client isolation checks:
        // Client 0 cannot bind into Client 1's VA slice.
        let obj0_b = table.add_pin(0, 100, 0x9000_0000, 2).unwrap();
        assert_eq!(
            table.bind_pin(0, client_bind_range(1).0, obj0_b, 0, 2 * PAGE, 0),
            Err("outside_client_slice")
        );
        // Client 0 cannot bind Client 1's pinned object into Client 0's VA slice.
        assert_eq!(
            table.bind_pin(0, client_bind_range(0).0 + 4 * PAGE, objects[1], 0, 4 * PAGE, 0),
            Err("unknown_object")
        );
        // Client 0 cannot unbind Client 1's VA slice.
        assert_eq!(
            table.unbind_pin(0, client_bind_range(1).0, 4 * PAGE),
            Err("outside_client_slice")
        );
        // Client 0 cannot look up Client 1's context token.
        assert!(table.context_for(100, tokens[1]).is_none());
        assert!(table.context_for(101, tokens[1]).is_some());
    }

    #[test]
    fn fault_client_reclaims_client_a_while_client_b_continues_undisturbed() {
        let mut table = SessionTable::new(1);
        let pd_a = 200;
        let pd_b = 201;

        let (slot_a, _epoch_a, _) = table.open(pd_a).unwrap();
        let (slot_b, _epoch_b, _) = table.open(pd_b).unwrap();

        let ctx_a_compute = make_ctx(&mut table, slot_a, 0, false);
        let ctx_a_bind = make_ctx(&mut table, slot_a, 2, true);
        let ctx_b_compute = make_ctx(&mut table, slot_b, 0, false);
        let ctx_b_bind = make_ctx(&mut table, slot_b, 2, true);

        // Pin and bind 2 buffers for Client A, 1 buffer for Client B.
        let obj_a1 = table.add_pin(slot_a, pd_a, 0xa000_0000, 4).unwrap();
        let _obj_a2 = table.add_pin(slot_a, pd_a, 0xa001_0000, 2).unwrap(); // pinned, unbound
        let obj_b1 = table.add_pin(slot_b, pd_b, 0xb000_0000, 8).unwrap();

        let va_a = client_bind_range(slot_a).0;
        let va_b = client_bind_range(slot_b).0;
        table.bind_pin(slot_a, va_a, obj_a1, 0, 4 * PAGE, 0).unwrap();
        table.bind_pin(slot_b, va_b, obj_b1, 0, 8 * PAGE, 0).unwrap();

        // Both clients engage boost (0 -> 1 -> 2).
        assert_eq!(table.engage_boost_with(slot_a, || Ok::<(), ()>(())).unwrap(), BoostAction::Engage);
        assert_eq!(table.engage_boost_with(slot_b, || Ok::<(), ()>(())).unwrap(), BoostAction::None);
        assert_eq!(table.boosted_clients, 2);

        // Fault ONLY Client A (e.g. malformed ring record / out-of-bounds bind).
        let mut unbound_vas = Vec::new();
        let mut given_back_devs = Vec::new();
        let report = table
            .fault_client_state(
                pd_a,
                LOST_RECORD,
                |va, pages| {
                    unbound_vas.push((va, pages));
                    Ok(())
                },
                |dev| {
                    given_back_devs.push(dev);
                    Ok(())
                },
            )
            .expect("client A faulted");

        assert_eq!(report.slot, slot_a);
        assert_eq!(report.reason, LOST_RECORD);
        assert_eq!(report.contexts_lost, 2);
        assert_eq!(report.unbound, 1);
        assert_eq!(report.given_back, 2);
        assert_eq!(report.pins_left, 0);
        // Boost stays ON because Client B is still active (2 -> 1)!
        assert_eq!(report.boost_action, BoostAction::None);
        assert_eq!(report.boosted_clients, 1);

        // Exact VA and DMA loans reclaimed: ONLY Client A's.
        assert_eq!(unbound_vas, vec![(va_a, 4)]);
        assert_eq!(given_back_devs, vec![0xa000_0000, 0xa001_0000]);

        // Client A's contexts are both LOST; Client A is faulted.
        assert!(table.clients[slot_a].as_ref().unwrap().faulted);
        assert_eq!(table.context_for(pd_a, ctx_a_compute).unwrap().2.lost, LOST_RECORD);
        assert_eq!(table.context_for(pd_a, ctx_a_bind).unwrap().2.lost, LOST_RECORD);

        // Client B is 100% undisturbed!
        let client_b = table.clients[slot_b].as_ref().unwrap();
        assert!(!client_b.faulted);
        assert!(client_b.boosted);
        assert_eq!(table.context_for(pd_b, ctx_b_compute).unwrap().2.lost, 0);
        assert_eq!(table.context_for(pd_b, ctx_b_bind).unwrap().2.lost, 0);
        assert_eq!(client_b.pins.iter().flatten().count(), 1);
        assert_eq!(client_b.pins[0].unwrap().bound, Some((va_b, 8 * PAGE)));

        // Client B can still pin and bind additional pages cleanly.
        let obj_b2 = table.add_pin(slot_b, pd_b, 0xb002_0000, 4).unwrap();
        table.bind_pin(slot_b, va_b + 8 * PAGE, obj_b2, 0, 4 * PAGE, 0).unwrap();

        // Client A can recover by re-opening with a fresh epoch on its slot.
        let (recovered_slot, recovered_epoch, reset) = table.open(pd_a).unwrap();
        assert_eq!(recovered_slot, slot_a);
        assert!(recovered_epoch > 2);
        assert!(reset);
        assert!(!table.clients[slot_a].as_ref().unwrap().faulted);
    }

    #[test]
    fn client_exit_teardown_reclaims_only_departed_client_and_frees_slot() {
        let mut table = SessionTable::new(1);
        let (slot_a, _, _) = table.open(300).unwrap();
        let (slot_b, _, _) = table.open(301).unwrap();
        table.clients[slot_a].as_mut().unwrap().task = Some(77);
        table.clients[slot_b].as_mut().unwrap().task = Some(88);

        let obj_a = table.add_pin(slot_a, 300, 0xc000_0000, 4).unwrap();
        let obj_b = table.add_pin(slot_b, 301, 0xd000_0000, 4).unwrap();
        table.bind_pin(slot_a, client_bind_range(slot_a).0, obj_a, 0, 4 * PAGE, 0).unwrap();
        table.bind_pin(slot_b, client_bind_range(slot_b).0, obj_b, 0, 4 * PAGE, 0).unwrap();

        // Simulate OP_APP_EXIT for Client A (target=300, task=77).
        assert_eq!(table.find_slot_by_pd_task(300, 77), Some(slot_a));
        let mut unbound = Vec::new();
        let mut given_back = Vec::new();
        let report = table
            .teardown_client_state(
                slot_a,
                true,
                |va, pages| {
                    unbound.push((va, pages));
                    Ok(())
                },
                |dev| {
                    given_back.push(dev);
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(report.owner_pd, 300);
        assert_eq!(report.unbound, 1);
        assert_eq!(report.given_back, 1);
        assert_eq!(unbound, vec![(client_bind_range(slot_a).0, 4)]);
        assert_eq!(given_back, vec![0xc000_0000]);
        assert!(table.clients[slot_a].is_none());

        // Client B stays intact.
        assert!(table.clients[slot_b].is_some());
        assert_eq!(table.clients[slot_b].as_ref().unwrap().pins.iter().flatten().count(), 1);

        // New Client C reuses freed slot 0!
        let (slot_c, _, _) = table.open(302).unwrap();
        assert_eq!(slot_c, 0);
    }

    #[test]
    fn reference_counted_pstate_boost_transitions_0_1_2_1_0() {
        let mut table = SessionTable::new(1);
        let (slot_a, _, _) = table.open(400).unwrap();
        let (slot_b, _, _) = table.open(401).unwrap();

        let mut hw_engage_calls = 0u32;
        let mut hw_clear_calls = 0u32;
        let mut hw_boost_on = false;

        // Failed RM call on 0 -> 1 leaves refcount at 0 so a later kick retries.
        let failed = table.engage_boost_with(slot_a, || Err("rm_busy"));
        assert_eq!(failed, Err("rm_busy"));
        assert_eq!(table.boosted_clients, 0);
        assert!(!hw_boost_on);

        // 0 -> 1: Client A kicks compute -> engages hardware boost.
        let act = table
            .engage_boost_with(slot_a, || {
                hw_engage_calls += 1;
                hw_boost_on = true;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(act, BoostAction::Engage);
        assert_eq!(table.boosted_clients, 1);
        assert_eq!(hw_engage_calls, 1);
        assert!(hw_boost_on);

        // Repeated kick by Client A: stays at 1, no duplicate RM call.
        let act = table
            .engage_boost_with(slot_a, || {
                hw_engage_calls += 1;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(act, BoostAction::None);
        assert_eq!(table.boosted_clients, 1);
        assert_eq!(hw_engage_calls, 1);

        // 1 -> 2: Client B kicks compute -> refcount increments, no redundant RM call.
        let act = table
            .engage_boost_with(slot_b, || {
                hw_engage_calls += 1;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(act, BoostAction::None);
        assert_eq!(table.boosted_clients, 2);
        assert_eq!(hw_engage_calls, 1);
        assert!(hw_boost_on);

        // 2 -> 1: Client A faults -> boost NOT cleared yet!
        let fault_a = table
            .fault_client_state(400, LOST_TIMEOUT, |_, _| Ok(()), |_| Ok(()))
            .unwrap();
        assert_eq!(fault_a.boost_action, BoostAction::None);
        assert_eq!(table.boosted_clients, 1);
        assert_eq!(hw_clear_calls, 0);
        assert!(hw_boost_on);

        // Idempotent second fault on Client A: refcount stays 1, no underflow.
        let fault_a2 = table
            .fault_client_state(400, LOST_FAULT, |_, _| Ok(()), |_| Ok(()))
            .unwrap();
        assert_eq!(fault_a2.boost_action, BoostAction::None);
        assert_eq!(table.boosted_clients, 1);
        assert!(hw_boost_on);

        // 1 -> 0: Client B closes -> clears hardware boost!
        let teardown_b = table
            .teardown_client_state(slot_b, true, |_, _| Ok(()), |_| Ok(()))
            .unwrap();
        assert_eq!(teardown_b.boost_action, BoostAction::Clear);
        if teardown_b.boost_action == BoostAction::Clear {
            hw_clear_calls += 1;
            hw_boost_on = false;
        }
        assert_eq!(table.boosted_clients, 0);
        assert_eq!(hw_clear_calls, 1);
        assert!(!hw_boost_on);
    }

    #[test]
    fn oob_bind_and_overlap_rejected() {
        let mut table = SessionTable::new(1);
        let (slot, _, _) = table.open(500).unwrap();
        let obj1 = table.add_pin(slot, 500, 0xe000_0000, 4).unwrap();
        let obj2 = table.add_pin(slot, 500, 0xe001_0000, 4).unwrap();
        let (va_start, va_end) = client_bind_range(slot);

        // Below window, above client slice, and straddling client slice boundary all rejected.
        assert_eq!(table.bind_pin(slot, va_start - PAGE, obj1, 0, PAGE, 0), Err("outside_client_slice"));
        assert_eq!(table.bind_pin(slot, va_end, obj1, 0, PAGE, 0), Err("outside_client_slice"));
        assert_eq!(table.bind_pin(slot, va_end - PAGE, obj1, 0, 2 * PAGE, 0), Err("outside_client_slice"));

        // Valid bind succeeds; overlapping bind with obj2 is rejected.
        table.bind_pin(slot, va_start, obj1, 0, 4 * PAGE, 0).unwrap();
        assert_eq!(table.bind_pin(slot, va_start + 2 * PAGE, obj2, 0, 4 * PAGE, 0), Err("va_overlap"));
        // Adjacent non-overlapping bind succeeds.
        table.bind_pin(slot, va_start + 4 * PAGE, obj2, 0, 4 * PAGE, 0).unwrap();

        // Bound pin cannot be unpinned; unbound pin can be taken; unknown pin is Stale.
        assert_eq!(table.take_unpinned(slot, obj1), Err(RemovePinError::Busy));
        assert_eq!(table.take_unpinned(slot, 9999), Err(RemovePinError::Stale));
        table.unbind_pin(slot, va_start, 4 * PAGE).unwrap();
        let (idx, pin) = table.take_unpinned(slot, obj1).unwrap();
        assert_eq!(pin.object, obj1);
        table.clients[slot].as_mut().unwrap().pins[idx] = None;
    }

    #[test]
    fn epoch_lookup_and_context_timeline_advance() {
        let mut table = SessionTable::new(1);
        let (slot, epoch, _) = table.open(600).unwrap();
        assert_eq!(table.find_slot_by_pd_epoch(600, epoch), Some(slot));
        assert_eq!(table.find_slot_by_pd_epoch(600, epoch + 1), None);
        assert_eq!(table.find_slot_by_pd_epoch(601, epoch), None);

        let token = make_ctx(&mut table, slot, 0, false);
        let ctx = table.clients[slot].as_mut().unwrap().contexts[0].as_mut().unwrap();
        assert_eq!(ctx.token, token);
        assert_eq!(ctx.slot, 0);
        assert!(ctx.ring_va != 0 && ctx.status_va != 0);
        ctx.pending[0] = (1, 10);
        ctx.pending[1] = (2, 11);
        ctx.pending_len = 2;
        assert_eq!(ctx.peek_completed(9), 0);
        assert_eq!(ctx.peek_completed(10), 1);
        assert_eq!(ctx.advance(10), 1);
        assert_eq!(ctx.pending_len, 1);
        assert_eq!(ctx.advance(11), 2);
        assert_eq!(ctx.pending_len, 0);
    }

    #[test]
    fn direct_doorbell_fastpath_spin_then_yield_policy() {
        let spin_budget = FASTPATH_SPIN_US * 3_000; // 500 us @ 3 GHz

        // Already completed always returns Complete immediately regardless of mode.
        assert_eq!(fastpath_poll_action(true, 5, 5, 0, spin_budget, 0), PollAction::Complete);
        assert_eq!(fastpath_poll_action(true, 6, 5, spin_budget * 2, spin_budget, 99), PollAction::Complete);
        assert_eq!(fastpath_poll_action(false, 5, 5, 0, spin_budget, 0), PollAction::Complete);

        // Fastpath disabled goes straight to legacy timer Sleep.
        assert_eq!(fastpath_poll_action(false, 4, 5, 0, spin_budget, 0), PollAction::Sleep);

        // Fastpath enabled: sub-ms TSC spin while elapsed < spin_budget.
        assert_eq!(fastpath_poll_action(true, 4, 5, 0, spin_budget, 0), PollAction::Spin);
        assert_eq!(fastpath_poll_action(true, 4, 5, spin_budget - 1, spin_budget, 0), PollAction::Spin);

        // Once spin budget elapses, cooperatively yield up to FASTPATH_YIELD_LIMIT.
        assert_eq!(fastpath_poll_action(true, 4, 5, spin_budget, spin_budget, 0), PollAction::Yield);
        assert_eq!(
            fastpath_poll_action(true, 4, 5, spin_budget + 1000, spin_budget, FASTPATH_YIELD_LIMIT - 1),
            PollAction::Yield
        );

        // After exhausting yield budget, fall back to Sleep.
        assert_eq!(
            fastpath_poll_action(true, 4, 5, spin_budget + 1000, spin_budget, FASTPATH_YIELD_LIMIT),
            PollAction::Sleep
        );
    }

    #[test]
    fn batch_kick_plan_drains_up_to_32_records_and_wraps_u32() {
        // Empty ring.
        assert_eq!(plan_batch_drain(10, 10, BATCH_KICK_MAX_RECORDS), (10, 0));
        // Small batch (2 records: EXEC + SEAL) drained in full.
        assert_eq!(plan_batch_drain(0, 2, BATCH_KICK_MAX_RECORDS), (2, 2));
        // Exact 32-record batch drained in one doorbell write.
        assert_eq!(plan_batch_drain(4, 36, BATCH_KICK_MAX_RECORDS), (36, 32));
        // Oversized 60-record burst capped to 32 records per doorbell write.
        assert_eq!(plan_batch_drain(100, 160, BATCH_KICK_MAX_RECORDS), (132, 32));
        // Modular u32 wraparound across u32::MAX.
        let head = u32::MAX - 9;
        let tail = head.wrapping_add(48);
        let (capped, count) = plan_batch_drain(head, tail, BATCH_KICK_MAX_RECORDS);
        assert_eq!(count, 32);
        assert_eq!(capped, head.wrapping_add(32));
    }

    #[test]
    fn doorbell_info_and_microsecond_latency_counters() {
        let mut table = SessionTable::new(1);
        let (slot, _, _) = table.open(700).unwrap();
        let tsc_per_us = 3_000u64; // 3.0 GHz

        // Fastpath enabled by default with zeroed counters.
        let info0 = table.query_doorbell_info(slot, tsc_per_us).unwrap();
        assert!(info0.fastpath_enabled);
        assert_eq!(info0.total_kicks, 0);
        assert_eq!(info0.sub_ms_completions, 0);
        assert_eq!(info0.avg_us, 0);

        // Simulate 64 micro-dispatches: 63 sub-ms (25 us each) + 1 longer (1500 us).
        {
            let client = table.clients[slot].as_mut().unwrap();
            for i in 1..=64u32 {
                client.record_kick(i * 2, i - 1, 2, 1, u64::from(i) * 100_000);
                let elapsed_us = if i < 64 { 25 } else { 1_500 };
                let (us, sub_ms) =
                    client.record_completion(i * 2, i, elapsed_us * tsc_per_us, tsc_per_us);
                assert_eq!(us, elapsed_us);
                assert_eq!(sub_ms, i < 64);
            }
        }

        let info = table.query_doorbell_info(slot, tsc_per_us).unwrap();
        assert_eq!(info.slot, slot);
        assert_eq!(info.gp_put, 128);
        assert_eq!(info.release_word, 64);
        assert_eq!(info.total_kicks, 64);
        assert_eq!(info.total_batched_records, 128);
        assert_eq!(info.doorbell_writes, 64);
        assert_eq!(info.sub_ms_completions, 63);
        assert_eq!(info.last_tsc_cycles, 1_500 * tsc_per_us);
        // Total us = 63 * 25 + 1500 = 3075 us => total_ms = 3, avg_us = 3075 / 64 = 48.
        assert_eq!(info.total_ms, 3);
        assert_eq!(info.avg_us, 48);

        // Toggle fastpath off and verify QueryDoorbellInfo reflects it.
        table.clients[slot].as_mut().unwrap().set_direct_doorbell_fastpath(false);
        assert!(!table.query_doorbell_info(slot, tsc_per_us).unwrap().fastpath_enabled);
    }
}
