// SPDX-License-Identifier: GPL-3.0-only
//! Bounded program registry with generation-tagged instance IDs, lifecycle state
//! machine, parent-child tracking, and exit status recording.
//!
//! Replaces the ring-0 lifecycle and record tables in `kernel/src/app_resources.rs`
//! and `kernel/src/program_records.rs`.

use alloc::vec;
use alloc::vec::Vec;

/// First dynamically assigned run task ID (matches `kernel/src/app_resources.rs`).
pub const RUN_TASK_START: u32 = 0x4000_0000;
/// Exclusive upper bound for run task IDs (above this are boot trampolines and records).
pub const RUN_TASK_END: u32 = 0x8000_0000;
/// Hard ceiling on slots in a single `ProgramRecordTable` (matches `program_records::CAPACITY`).
pub const MAX_TABLE_CAPACITY: usize = 4096;

/// Generation-tagged handle identifying one specific program incarnation in a slot.
///
/// Reusing a slot always increments `generation`, so stale handles from an earlier
/// incarnation can never alias a newly launched program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProgramInstanceId {
    pub slot: u16,
    pub generation: u32,
}

impl ProgramInstanceId {
    /// Packs `(slot, generation)` into a 64-bit IPC wire token.
    pub const fn pack(self) -> u64 {
        ((self.generation as u64) << 16) | (self.slot as u64)
    }

    /// Unpacks a 64-bit IPC wire token. Returns `None` if `generation == 0`.
    pub const fn unpack(raw: u64) -> Option<Self> {
        let generation = (raw >> 16) as u32;
        if generation == 0 {
            return None;
        }
        let slot = (raw & 0xFFFF) as u16;
        Some(Self { slot, generation })
    }
}

/// Program lifecycle states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleState {
    Launching,
    Running,
    Exiting,
    Reaped,
}

/// Why a program incarnation exited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitReason {
    Normal(i32),
    ForcedClose,
    WorkerFault { worker_id: u32, fault_code: u32 },
    DenimLost { pages_out: u32 },
    KilledByParent,
}

/// Recorded exit metadata for a program incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitStatus {
    pub reason: ExitReason,
    pub exited_at_tick: u64,
}

/// Outcome of `ProgramRecordTable::begin_exit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitDisposition {
    /// First exit transition (`Launching`/`Running` -> `Exiting`).
    Transitioned,
    /// Idempotent duplicate exit; original exit status was preserved.
    AlreadyExiting(ExitStatus),
}

/// Errors returned by `ProgramRecordTable` operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordError {
    TableFull,
    TaskIdExhausted,
    InvalidTargetPd,
    DuplicateTargetPd,
    InvalidParent,
    NotFound,
    StaleGeneration,
    InvalidTransition,
}

/// Live or exiting program record stored in `ProgramRecordTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramRecord {
    pub id: ProgramInstanceId,
    pub target_pd: u32,
    pub task_id: u32,
    pub surface_id: u64,
    pub parent: Option<ProgramInstanceId>,
    pub reusable: bool,
    pub state: LifecycleState,
    pub launched_at_tick: u64,
    pub exit_status: Option<ExitStatus>,
}

struct SlotEntry {
    generation: u32,
    retired_forever: bool,
    record: Option<ProgramRecord>,
}

impl SlotEntry {
    const fn empty() -> Self {
        Self {
            generation: 0,
            retired_forever: false,
            record: None,
        }
    }
}

/// Bounded registry of program incarnations with generation-safe slot reuse.
pub struct ProgramRecordTable {
    slots: Vec<SlotEntry>,
    alloc_cursor: usize,
    next_task_id: u32,
    live_count: usize,
    total_launched: u64,
    total_reaped: u64,
}

impl ProgramRecordTable {
    /// Creates a bounded table with `capacity` slots (clamped to `1..=MAX_TABLE_CAPACITY`).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.clamp(1, MAX_TABLE_CAPACITY);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(SlotEntry::empty());
        }
        Self {
            slots,
            alloc_cursor: 0,
            next_task_id: RUN_TASK_START,
            live_count: 0,
            total_launched: 0,
            total_reaped: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn live_count(&self) -> usize {
        self.live_count
    }

    pub fn total_launched(&self) -> u64 {
        self.total_launched
    }

    pub fn total_reaped(&self) -> u64 {
        self.total_reaped
    }

    /// Launches a new program record in `Launching` state.
    pub fn launch(
        &mut self,
        target_pd: u32,
        surface_id: u64,
        parent: Option<ProgramInstanceId>,
        reusable: bool,
        now_tick: u64,
    ) -> Result<ProgramRecord, RecordError> {
        if target_pd == 0 {
            return Err(RecordError::InvalidTargetPd);
        }
        if self.find_by_pd(target_pd).is_some() {
            return Err(RecordError::DuplicateTargetPd);
        }
        if let Some(parent_id) = parent {
            match self.get(parent_id) {
                Some(p) if matches!(p.state, LifecycleState::Launching | LifecycleState::Running) => {}
                _ => return Err(RecordError::InvalidParent),
            }
        }
        if self.next_task_id >= RUN_TASK_END {
            return Err(RecordError::TaskIdExhausted);
        }

        let cap = self.slots.len();
        let mut chosen = None;
        for step in 0..cap {
            let idx = (self.alloc_cursor + step) % cap;
            let entry = &self.slots[idx];
            if entry.record.is_none() && !entry.retired_forever {
                chosen = Some(idx);
                break;
            }
        }
        let idx = chosen.ok_or(RecordError::TableFull)?;
        let next_gen = self.slots[idx]
            .generation
            .checked_add(1)
            .ok_or(RecordError::TableFull)?;

        let task_id = self.next_task_id;
        self.next_task_id += 1;
        self.alloc_cursor = (idx + 1) % cap;

        let id = ProgramInstanceId {
            slot: idx as u16,
            generation: next_gen,
        };
        let record = ProgramRecord {
            id,
            target_pd,
            task_id,
            surface_id,
            parent,
            reusable,
            state: LifecycleState::Launching,
            launched_at_tick: now_tick,
            exit_status: None,
        };

        let entry = &mut self.slots[idx];
        entry.generation = next_gen;
        if next_gen == u32::MAX {
            entry.retired_forever = true;
        }
        entry.record = Some(record);

        self.live_count += 1;
        self.total_launched += 1;
        Ok(record)
    }

    /// Transitions a program from `Launching` to `Running`.
    pub fn mark_running(&mut self, id: ProgramInstanceId) -> Result<(), RecordError> {
        let rec = self.get_mut_checked(id)?;
        if rec.state != LifecycleState::Launching {
            return Err(RecordError::InvalidTransition);
        }
        rec.state = LifecycleState::Running;
        Ok(())
    }

    /// Transitions a program to `Exiting` and records its exit status.
    ///
    /// Idempotent: calling `begin_exit` again on an already-`Exiting` program
    /// preserves the first recorded `ExitStatus` and returns
    /// `Ok(ExitDisposition::AlreadyExiting(original_status))`.
    pub fn begin_exit(
        &mut self,
        id: ProgramInstanceId,
        status: ExitStatus,
    ) -> Result<ExitDisposition, RecordError> {
        let rec = self.get_mut_checked(id)?;
        match rec.state {
            LifecycleState::Launching | LifecycleState::Running => {
                rec.state = LifecycleState::Exiting;
                rec.exit_status = Some(status);
                Ok(ExitDisposition::Transitioned)
            }
            LifecycleState::Exiting => {
                let existing = rec.exit_status.unwrap_or(status);
                Ok(ExitDisposition::AlreadyExiting(existing))
            }
            LifecycleState::Reaped => Err(RecordError::InvalidTransition),
        }
    }

    /// Reaps an `Exiting` program, freeing its slot for reuse with a higher generation.
    pub fn reap(&mut self, id: ProgramInstanceId) -> Result<ExitStatus, RecordError> {
        let idx = id.slot as usize;
        let entry = self.slots.get_mut(idx).ok_or(RecordError::NotFound)?;
        if entry.generation != id.generation {
            return Err(RecordError::StaleGeneration);
        }
        let rec = entry.record.as_ref().ok_or(RecordError::StaleGeneration)?;
        if rec.state != LifecycleState::Exiting {
            return Err(RecordError::InvalidTransition);
        }
        let status = rec.exit_status.ok_or(RecordError::InvalidTransition)?;
        entry.record = None;
        self.live_count = self.live_count.saturating_sub(1);
        self.total_reaped += 1;
        Ok(status)
    }

    /// Looks up a live or exiting program by its generation-tagged ID.
    pub fn get(&self, id: ProgramInstanceId) -> Option<&ProgramRecord> {
        let entry = self.slots.get(id.slot as usize)?;
        if entry.generation != id.generation {
            return None;
        }
        entry.record.as_ref()
    }

    /// Looks up a live or exiting program by its protection domain ID.
    pub fn find_by_pd(&self, target_pd: u32) -> Option<&ProgramRecord> {
        self.slots
            .iter()
            .filter_map(|e| e.record.as_ref())
            .find(|r| r.target_pd == target_pd)
    }

    /// Returns all currently active (non-reaped) children of `parent`.
    pub fn live_children(&self, parent: ProgramInstanceId) -> Vec<ProgramInstanceId> {
        let mut out = vec![];
        for entry in &self.slots {
            if let Some(rec) = &entry.record {
                if rec.parent == Some(parent) {
                    out.push(rec.id);
                }
            }
        }
        out
    }

    fn get_mut_checked(&mut self, id: ProgramInstanceId) -> Result<&mut ProgramRecord, RecordError> {
        let entry = self
            .slots
            .get_mut(id.slot as usize)
            .ok_or(RecordError::NotFound)?;
        if entry.generation != id.generation {
            return Err(RecordError::StaleGeneration);
        }
        entry.record.as_mut().ok_or(RecordError::StaleGeneration)
    }
}
