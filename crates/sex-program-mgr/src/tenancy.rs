// SPDX-License-Identifier: GPL-3.0-only
//! Program-slot tenancy allocation (2 MiB protection-view spans) and worker thread
//! placement (P-core interactive vs E-core background) with clean teardown.
//!
//! Replaces the policy halves of `kernel/src/program_tenancy.rs`,
//! `kernel/src/program_workers.rs`, and `kernel/src/worker_placement.rs`.

use alloc::vec::Vec;

use crate::records::ProgramInstanceId;

/// 2 MiB protection-view span granularity (matches `program_tenancy::SPAN`).
pub const SPAN_BYTES: u64 = 2 * 1024 * 1024;
/// Live workers a single program incarnation may run at once (`sex_pdx::program_threads::MAX_WORKERS`).
pub const MAX_WORKERS_PER_PROGRAM: usize = 63;
/// Ticks a dead worker slot cools down before reuse (`program_workers::REUSE_TICKS`).
pub const WORKER_REUSE_TICKS: u64 = 4;
/// First worker task ID assigned by the planner.
pub const WORKER_ID_START: u32 = 0x5000_0000;

/// Hardware core class on hybrid CPUs (e.g. Intel Alder/Raptor/Arrow Lake).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreClass {
    /// Performance core (low latency, high IPC — interactive foreground).
    Performance,
    /// Efficiency core (throughput per watt — background / batch).
    Efficiency,
}

/// Scheduling hint for a program worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadClass {
    Interactive,
    Background,
}

/// Static description of one logical CPU core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreInfo {
    pub core_id: u32,
    pub class: CoreClass,
    pub online: bool,
}

/// Topology of available CPU cores used for P-core vs E-core placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreTopology {
    cores: Vec<CoreInfo>,
}

impl CoreTopology {
    pub fn new(cores: Vec<CoreInfo>) -> Self {
        Self { cores }
    }

    /// Builds a hybrid P-core + E-core topology where all listed cores are online.
    pub fn hybrid(p_cores: &[u32], e_cores: &[u32]) -> Self {
        let mut cores = Vec::with_capacity(p_cores.len() + e_cores.len());
        for &core_id in p_cores {
            cores.push(CoreInfo {
                core_id,
                class: CoreClass::Performance,
                online: true,
            });
        }
        for &core_id in e_cores {
            cores.push(CoreInfo {
                core_id,
                class: CoreClass::Efficiency,
                online: true,
            });
        }
        Self { cores }
    }

    /// Builds a uniform topology of `count` performance cores (`0..count`).
    pub fn uniform(count: u32) -> Self {
        let mut cores = Vec::with_capacity(count as usize);
        for core_id in 0..count {
            cores.push(CoreInfo {
                core_id,
                class: CoreClass::Performance,
                online: true,
            });
        }
        Self { cores }
    }

    pub fn cores(&self) -> &[CoreInfo] {
        &self.cores
    }

    pub fn is_online(&self, core_id: u32) -> bool {
        self.cores.iter().any(|c| c.core_id == core_id && c.online)
    }

    pub fn class_of(&self, core_id: u32) -> Option<CoreClass> {
        self.cores
            .iter()
            .find(|c| c.core_id == core_id)
            .map(|c| c.class)
    }
}

/// Grant returned when a program claims a tenancy slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenancyGrant {
    pub slot_index: u16,
    pub slot_generation: u32,
    pub view_id: u16,
    pub protection_key: u8,
    pub arena_base: u64,
    pub arena_bytes: u64,
}

/// Summary returned when a tenancy slot is released back to the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenancyRelease {
    pub slot_index: u16,
    pub slot_generation: u32,
    pub spans_closed: usize,
}

/// Worker thread lifecycle state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerState {
    Live,
    Exiting,
    Dead { dead_since_tick: u64 },
}

/// Result of spawning/placing a worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerPlacement {
    pub worker_id: u32,
    pub home_core: u32,
    pub core_class: CoreClass,
    pub reused_slot: bool,
}

/// Errors returned by `TenancyAndWorkerPlanner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TenancyError {
    NoFreeTenancySlot,
    AlreadyHasTenancy,
    TenancyNotFound,
    SpanOutOfBounds,
    WorkersStillAlive,
    NoOnlineCore,
    InvalidPinnedCore,
    WorkerLimitReached,
    WorkerCooldownRetry,
    WorkerNotFound,
}

struct TenancySlot {
    slot_index: u16,
    view_id: u16,
    generation: u32,
    arena_base: u64,
    arena_bytes: u64,
    protection_key: u8,
    owner: Option<ProgramInstanceId>,
    opened_spans: Vec<u64>,
    rotation_cursor: usize,
}

struct WorkerSlot {
    worker_id: u32,
    owner: ProgramInstanceId,
    home_core: u32,
    workload: WorkloadClass,
    state: WorkerState,
}

/// Manages protection-view tenancy slots and worker placement/teardown.
pub struct TenancyAndWorkerPlanner {
    slots: Vec<TenancySlot>,
    topology: CoreTopology,
    workers: Vec<WorkerSlot>,
    next_worker_id: u32,
}

impl TenancyAndWorkerPlanner {
    /// Creates a planner with `slot_count` tenancy slots, each owning an aligned
    /// 2 MiB-multiple arena starting at `arena_base_start` spaced by `arena_stride_bytes`.
    pub fn new(
        slot_count: u16,
        arena_stride_bytes: u64,
        arena_base_start: u64,
        topology: CoreTopology,
    ) -> Self {
        let aligned_stride = if arena_stride_bytes == 0 {
            SPAN_BYTES
        } else {
            arena_stride_bytes.div_ceil(SPAN_BYTES) * SPAN_BYTES
        };
        let aligned_base = arena_base_start.div_ceil(SPAN_BYTES) * SPAN_BYTES;

        let mut slots = Vec::with_capacity(slot_count as usize);
        for idx in 0..slot_count {
            slots.push(TenancySlot {
                slot_index: idx,
                view_id: idx + 1,
                generation: 0,
                arena_base: aligned_base + (idx as u64) * aligned_stride,
                arena_bytes: aligned_stride,
                protection_key: 0,
                owner: None,
                opened_spans: Vec::new(),
                rotation_cursor: 0,
            });
        }
        Self {
            slots,
            topology,
            workers: Vec::new(),
            next_worker_id: WORKER_ID_START,
        }
    }

    pub fn tenancy_capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn active_tenancies(&self) -> usize {
        self.slots.iter().filter(|s| s.owner.is_some()).count()
    }

    /// Allocates a free tenancy slot for `owner`, incrementing its slot generation.
    pub fn allocate_tenancy(
        &mut self,
        owner: ProgramInstanceId,
        protection_key: u8,
    ) -> Result<TenancyGrant, TenancyError> {
        if self.slots.iter().any(|s| s.owner == Some(owner)) {
            return Err(TenancyError::AlreadyHasTenancy);
        }
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.owner.is_none() && s.generation < u32::MAX)
            .ok_or(TenancyError::NoFreeTenancySlot)?;
        slot.generation += 1;
        slot.owner = Some(owner);
        slot.protection_key = protection_key;
        slot.opened_spans.clear();
        slot.rotation_cursor = 0;
        Ok(TenancyGrant {
            slot_index: slot.slot_index,
            slot_generation: slot.generation,
            view_id: slot.view_id,
            protection_key,
            arena_base: slot.arena_base,
            arena_bytes: slot.arena_bytes,
        })
    }

    /// Records that virtual address `va` has been mapped inside `owner`'s tenancy arena.
    ///
    /// Returns `Ok(true)` if the enclosing 2 MiB span is newly opened in the view
    /// (requiring a cross-core view flush), or `Ok(false)` if already open.
    pub fn note_span(&mut self, owner: ProgramInstanceId, va: u64) -> Result<bool, TenancyError> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.owner == Some(owner))
            .ok_or(TenancyError::TenancyNotFound)?;
        let arena_end = slot.arena_base.saturating_add(slot.arena_bytes);
        if va < slot.arena_base || va >= arena_end {
            return Err(TenancyError::SpanOutOfBounds);
        }
        let span = va & !(SPAN_BYTES - 1);
        match slot.opened_spans.binary_search(&span) {
            Ok(_) => Ok(false),
            Err(pos) => {
                slot.opened_spans.insert(pos, span);
                Ok(true)
            }
        }
    }

    /// Releases `owner`'s tenancy slot back to the pool.
    ///
    /// Refuses with `WorkersStillAlive` if any worker belonging to `owner` has not
    /// yet reached `WorkerState::Dead` (matches `program_workers::all_dead`).
    pub fn release_tenancy(
        &mut self,
        owner: ProgramInstanceId,
    ) -> Result<TenancyRelease, TenancyError> {
        if !self.all_workers_dead(owner) {
            return Err(TenancyError::WorkersStillAlive);
        }
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.owner == Some(owner))
            .ok_or(TenancyError::TenancyNotFound)?;
        let spans_closed = slot.opened_spans.len();
        let slot_index = slot.slot_index;
        let slot_generation = slot.generation;
        slot.opened_spans.clear();
        slot.owner = None;
        slot.protection_key = 0;

        // Purge dead worker records owned by this finished incarnation.
        self.workers.retain(|w| w.owner != owner);

        Ok(TenancyRelease {
            slot_index,
            slot_generation,
            spans_closed,
        })
    }

    /// Returns the tenancy grant currently held by `owner`, if any.
    pub fn tenancy_of(&self, owner: ProgramInstanceId) -> Option<TenancyGrant> {
        self.slots
            .iter()
            .find(|s| s.owner == Some(owner))
            .map(|s| TenancyGrant {
                slot_index: s.slot_index,
                slot_generation: s.generation,
                view_id: s.view_id,
                protection_key: s.protection_key,
                arena_base: s.arena_base,
                arena_bytes: s.arena_bytes,
            })
    }

    /// Spawns and places a worker thread for `owner`.
    ///
    /// Interactive workloads are placed on the least-loaded online P-core;
    /// background workloads are placed on the least-loaded online E-core
    /// (falling back to any online core if the preferred class is absent).
    pub fn spawn_worker(
        &mut self,
        owner: ProgramInstanceId,
        workload: WorkloadClass,
        pinned_core: Option<u32>,
        now_tick: u64,
    ) -> Result<WorkerPlacement, TenancyError> {
        let slot_idx = self
            .slots
            .iter()
            .position(|s| s.owner == Some(owner))
            .ok_or(TenancyError::TenancyNotFound)?;

        let live = self
            .workers
            .iter()
            .filter(|w| w.owner == owner && !matches!(w.state, WorkerState::Dead { .. }))
            .count();
        if live >= MAX_WORKERS_PER_PROGRAM {
            return Err(TenancyError::WorkerLimitReached);
        }

        let rotation = self.slots[slot_idx].rotation_cursor;
        let (home_core, core_class) = self.choose_core(owner, workload, pinned_core, rotation)?;
        self.slots[slot_idx].rotation_cursor = rotation.wrapping_add(1);

        let worker_id = self.next_worker_id;
        self.next_worker_id = self.next_worker_id.wrapping_add(1);

        // Reuse a Dead worker slot of this owner after WORKER_REUSE_TICKS cooldown.
        if let Some(reusable) = self.workers.iter_mut().find(|w| {
            w.owner == owner
                && matches!(
                    w.state,
                    WorkerState::Dead { dead_since_tick }
                        if now_tick.saturating_sub(dead_since_tick) >= WORKER_REUSE_TICKS
                )
        }) {
            reusable.worker_id = worker_id;
            reusable.home_core = home_core;
            reusable.workload = workload;
            reusable.state = WorkerState::Live;
            return Ok(WorkerPlacement {
                worker_id,
                home_core,
                core_class,
                reused_slot: true,
            });
        }

        // Enforce audit S9 cap: at most 2 * MAX_WORKERS_PER_PROGRAM total slots per owner.
        let total_for_owner = self.workers.iter().filter(|w| w.owner == owner).count();
        if total_for_owner >= 2 * MAX_WORKERS_PER_PROGRAM {
            return Err(TenancyError::WorkerCooldownRetry);
        }

        self.workers.push(WorkerSlot {
            worker_id,
            owner,
            home_core,
            workload,
            state: WorkerState::Live,
        });

        Ok(WorkerPlacement {
            worker_id,
            home_core,
            core_class,
            reused_slot: false,
        })
    }

    /// Marks every live worker of `owner` as `Exiting` and returns their IDs.
    pub fn begin_worker_teardown(&mut self, owner: ProgramInstanceId) -> Vec<u32> {
        let mut signalled = Vec::new();
        for w in &mut self.workers {
            if w.owner == owner && w.state == WorkerState::Live {
                w.state = WorkerState::Exiting;
                signalled.push(w.worker_id);
            }
        }
        signalled
    }

    /// Marks a specific worker as `Dead` at `now_tick`.
    pub fn mark_worker_dead(
        &mut self,
        worker_id: u32,
        now_tick: u64,
    ) -> Result<(), TenancyError> {
        let w = self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker_id)
            .ok_or(TenancyError::WorkerNotFound)?;
        if !matches!(w.state, WorkerState::Dead { .. }) {
            w.state = WorkerState::Dead {
                dead_since_tick: now_tick,
            };
        }
        Ok(())
    }

    /// Immediately marks all live/exiting workers of `owner` as `Dead`.
    /// Returns the number of workers transitioned to `Dead`.
    pub fn teardown_all_workers_immediate(
        &mut self,
        owner: ProgramInstanceId,
        now_tick: u64,
    ) -> usize {
        let mut count = 0;
        for w in &mut self.workers {
            if w.owner == owner && !matches!(w.state, WorkerState::Dead { .. }) {
                w.state = WorkerState::Dead {
                    dead_since_tick: now_tick,
                };
                count += 1;
            }
        }
        count
    }

    pub fn all_workers_dead(&self, owner: ProgramInstanceId) -> bool {
        self.workers
            .iter()
            .filter(|w| w.owner == owner)
            .all(|w| matches!(w.state, WorkerState::Dead { .. }))
    }

    pub fn live_worker_count(&self, owner: ProgramInstanceId) -> usize {
        self.workers
            .iter()
            .filter(|w| w.owner == owner && w.state == WorkerState::Live)
            .count()
    }

    pub fn worker_workload(&self, worker_id: u32) -> Option<WorkloadClass> {
        self.workers
            .iter()
            .find(|w| w.worker_id == worker_id)
            .map(|w| w.workload)
    }

    fn choose_core(
        &self,
        owner: ProgramInstanceId,
        workload: WorkloadClass,
        pinned_core: Option<u32>,
        rotation: usize,
    ) -> Result<(u32, CoreClass), TenancyError> {
        if let Some(core_id) = pinned_core {
            let info = self
                .topology
                .cores()
                .iter()
                .find(|c| c.core_id == core_id && c.online)
                .ok_or(TenancyError::InvalidPinnedCore)?;
            return Ok((info.core_id, info.class));
        }

        let preferred = match workload {
            WorkloadClass::Interactive => CoreClass::Performance,
            WorkloadClass::Background => CoreClass::Efficiency,
        };

        let candidates: Vec<CoreInfo> = {
            let matching: Vec<CoreInfo> = self
                .topology
                .cores()
                .iter()
                .copied()
                .filter(|c| c.online && c.class == preferred)
                .collect();
            if !matching.is_empty() {
                matching
            } else {
                self.topology
                    .cores()
                    .iter()
                    .copied()
                    .filter(|c| c.online)
                    .collect()
            }
        };

        if candidates.is_empty() {
            return Err(TenancyError::NoOnlineCore);
        }

        let n = candidates.len();
        let mut best = candidates[rotation % n];
        let mut best_load = usize::MAX;

        for offset in 0..n {
            let cand = candidates[(rotation + offset) % n];
            let load = self
                .workers
                .iter()
                .filter(|w| {
                    w.owner == owner
                        && !matches!(w.state, WorkerState::Dead { .. })
                        && w.home_core == cand.core_id
                })
                .count();
            if load == 0 {
                return Ok((cand.core_id, cand.class));
            }
            if load < best_load {
                best_load = load;
                best = cand;
            }
        }

        Ok((best.core_id, best.class))
    }
}
