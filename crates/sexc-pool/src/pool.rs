// SPDX-License-Identifier: GPL-3.0-only
//! Resident PKU-isolated compiler worker pool (`CompilerPool`).
//!
//! Keeps one resident compiler image in `GLOBAL_VAS` and manages `N` persistent
//! workers pinned to physical P-cores (while reserving dedicated I/O & UI cores
//! for SexOS desktop responsiveness). Each worker owns:
//! - a distinct Intel PKU protection key (`1..=15`),
//! - a non-overlapping 2 MiB-aligned `GLOBAL_VAS` [`HugePageArena`] reset in
//!   O(1) between crate compilations, and
//! - zero-copy read-only [`SlabLease`] handles into the shared [`SharedMetaSlab`].
//!
//! Completing [`JobKind::EmitMeta`] immediately publishes `.rmeta` into
//! [`SharedMetaSlab`] and wakes dependent downstream crates while
//! [`JobKind::CodegenCranelift`] / [`JobKind::CodegenLlvm`] continues in
//! parallel.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::arena::{
    ArenaConfig, ArenaError, ColdObjectTag, ColdRange, HugePageArena, DEFAULT_ALIGN,
};
use crate::meta_slab::{
    fnv1a_64, ContentDigest, ParsedMetaHeader, SharedMetaSlab, SlabKind, SlabLease,
};

const PRIORITY_COUNT: usize = 5;
const NONE_U32: u32 = u32::MAX;
const FIB_HASH_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Unique identifier for a compile job in the DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JobId(pub u32);

/// Unique identifier for a crate being compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrateId(pub u32);

/// Unique identifier for a resident worker slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(pub u16);

/// Compilation stage executed by a resident worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JobKind {
    /// Front-end typecheck + `.rmeta` emission; unblocks downstream crates immediately.
    EmitMeta,
    /// Fast Cranelift codegen backend emitting `.rcgu.o`.
    CodegenCranelift,
    /// Optimizing LLVM codegen backend emitting `.rcgu.o`.
    CodegenLlvm,
    /// Parallel incremental Wild linker stage consuming `.rcgu.o` objects.
    WildLink,
    /// Sandboxed Wasm proc-macro expansion.
    WasmProcMacro,
}

impl JobKind {
    /// Scheduling priority (lower number = higher priority on critical path).
    #[inline]
    const fn priority(self) -> usize {
        match self {
            Self::WasmProcMacro => 0,
            Self::EmitMeta => 1,
            Self::CodegenCranelift => 2,
            Self::CodegenLlvm => 3,
            Self::WildLink => 4,
        }
    }
}

/// Configuration for [`CompilerPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    /// Total hardware cores on the machine.
    pub total_cores: u16,
    /// Dedicated cores reserved for SexOS I/O & UI servers (never assigned to compiler workers).
    pub reserved_io_ui_cores: u16,
    /// Number of resident compiler workers pinned to P-cores.
    pub worker_count: usize,
    /// Template configuration for each worker's [`HugePageArena`].
    pub arena_template: ArenaConfig,
    /// Immutable read-only `GLOBAL_VAS` base address for [`SharedMetaSlab`].
    pub slab_base_vaddr: u64,
    /// Single resident compiler text/rodata image address in `GLOBAL_VAS`.
    pub compiler_image_vaddr: u64,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            total_cores: 16,
            reserved_io_ui_cores: 2,
            worker_count: 12,
            arena_template: ArenaConfig::default(),
            slab_base_vaddr: 0x0000_4000_0000_0000,
            compiler_image_vaddr: 0x0000_1000_0000_0000,
        }
    }
}

impl PoolConfig {
    /// Validates core reservation, worker count, and arena geometry.
    pub fn validate(&self) -> Result<(), PoolError> {
        if self.total_cores < 2 {
            return Err(PoolError::InvalidConfig("total_cores must be >= 2"));
        }
        if self.reserved_io_ui_cores == 0 || self.reserved_io_ui_cores >= self.total_cores {
            return Err(PoolError::InvalidConfig(
                "reserved_io_ui_cores must be in 1..total_cores",
            ));
        }
        let available_p_cores = (self.total_cores - self.reserved_io_ui_cores) as usize;
        if self.worker_count == 0 || self.worker_count > available_p_cores {
            return Err(PoolError::InvalidConfig(
                "worker_count must be in 1..=(total_cores - reserved_io_ui_cores)",
            ));
        }
        self.arena_template
            .validate()
            .map_err(PoolError::ArenaError)?;
        Ok(())
    }
}

/// Errors returned by [`CompilerPool`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    InvalidConfig(&'static str),
    ArenaError(ArenaError),
    DuplicateJobId(JobId),
    UnknownJob(JobId),
    UnknownDependency { job: JobId, dep: JobId },
    JobNotRunning(JobId),
    DependencyCycle,
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid pool config: {msg}"),
            Self::ArenaError(e) => write!(f, "arena error: {e}"),
            Self::DuplicateJobId(id) => write!(f, "duplicate job id {}", id.0),
            Self::UnknownJob(id) => write!(f, "unknown job id {}", id.0),
            Self::UnknownDependency { job, dep } => {
                write!(f, "job {} depends on unknown job {}", job.0, dep.0)
            }
            Self::JobNotRunning(id) => write!(f, "job {} is not currently running", id.0),
            Self::DependencyCycle => write!(f, "build DAG contains a dependency cycle"),
        }
    }
}

/// Specification of a single job submitted to [`CompilerPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileJob {
    pub id: JobId,
    pub crate_id: CrateId,
    pub crate_name: String,
    pub kind: JobKind,
    /// Upstream jobs that must complete before this job can start.
    pub deps: Vec<JobId>,
    /// Upstream crates whose `.rmeta` leases this job acquires zero-copy from `SharedMetaSlab`.
    pub dep_meta_crates: Vec<CrateId>,
    /// Scratch arena bytes allocated during compilation.
    pub estimated_arena_bytes: usize,
    /// Size of `.rmeta` published on `EmitMeta` completion.
    pub output_meta_bytes: usize,
    /// Size of `.rcgu.o` emitted and hinted cold to Denim on `Codegen*` completion.
    pub output_object_bytes: usize,
    /// Simulated execution time in nanoseconds for deterministic simulation.
    pub estimated_work_ns: u64,
}

/// Convenience descriptor for submitting a full pipelined crate (`EmitMeta` + `Codegen*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CratePipelineSpec {
    pub crate_id: CrateId,
    pub crate_name: String,
    pub upstream_crates: Vec<CrateId>,
    pub codegen_kind: JobKind,
    pub arena_bytes: usize,
    pub meta_bytes: usize,
    pub object_bytes: usize,
    pub emit_meta_work_ns: u64,
    pub codegen_work_ns: u64,
}

/// Lifecycle state of a job in [`CompilerPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Pending,
    Ready,
    Running {
        worker_id: WorkerId,
        start_ns: u64,
        finish_ns: u64,
    },
    Completed {
        worker_id: WorkerId,
        finish_ns: u64,
        meta_digest: Option<ContentDigest>,
    },
}

/// Result of dispatching a single job to a resident worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchedJob {
    pub job_id: JobId,
    pub worker_id: WorkerId,
    pub pinned_core: u16,
    pub pku_key: u8,
    pub leases_acquired: usize,
    pub dispatch_overhead_ns: u64,
    pub finish_ns: u64,
}

/// Report returned when a job completes on a resident worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionReport {
    pub job_id: JobId,
    pub worker_id: WorkerId,
    pub published_meta: Option<ContentDigest>,
    pub cold_hint: Option<ColdRange>,
    pub woken_jobs: Vec<JobId>,
    pub pipelined_wakeups: u64,
}

/// A single resident compiler worker pinned to a physical P-core with its own
/// PKU key and 2 MiB huge-page bump arena.
#[derive(Debug)]
pub struct ResidentWorker {
    pub id: WorkerId,
    pub pinned_core: u16,
    pub pku_key: u8,
    pub arena: HugePageArena,
    pub active_job: Option<JobId>,
    pub active_leases: Vec<SlabLease>,
    pub jobs_completed: u64,
    pub total_busy_ns: u64,
}

impl ResidentWorker {
    /// Returns true if this worker is idle and ready for immediate dispatch.
    #[inline]
    pub fn is_idle(&self) -> bool {
        self.active_job.is_none()
    }
}

/// Aggregate pool telemetry and SASOS speedup metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolMetrics {
    /// Total POSIX `fork` + `execve` + page-table teardowns avoided.
    pub execve_avoided: u64,
    /// Total O(1) huge-page arena resets executed between crate compiles.
    pub arena_resets: u64,
    /// Exact bytes saved via zero-copy `SharedMetaSlab` leases & dedup vs. POSIX copies.
    pub bytes_saved_zero_copy: u64,
    /// Total `.rcgu.o` bytes hinted cold to Denim for in-RAM compression.
    pub cold_rcgu_bytes_hinted: u64,
    pub jobs_submitted: u64,
    pub jobs_completed: u64,
    /// Downstream jobs woken immediately upon upstream `EmitMeta` while upstream `Codegen*` was still in flight.
    pub pipelined_wakeups: u64,
    /// Median (p50) resident dispatch overhead in nanoseconds.
    pub dispatch_overhead_p50_ns: u64,
    /// 99th-percentile (p99) resident dispatch overhead in nanoseconds.
    pub dispatch_overhead_p99_ns: u64,
    /// Maximum per-worker arena high-water mark observed across the pool.
    pub peak_arena_high_water_bytes: usize,
    /// Total simulated wall-clock duration in nanoseconds.
    pub total_simulated_wall_ns: u64,
    /// Sum of busy time across all resident workers in nanoseconds.
    pub total_worker_busy_ns: u64,
    /// Effective parallelism factor * 100 (e.g. `850` = `8.50x` speedup).
    pub parallelism_factor_x100: u64,
    /// Number of distinct PKU protection keys assigned across workers.
    pub unique_pku_keys_used: usize,
}

/// O(1) open-addressing hash index mapping arbitrary `u32` IDs to dense `Vec` slots.
#[derive(Clone, Debug, Default)]
struct U32IndexMap {
    /// `0` = empty, `slot + 1` = dense index into backing `Vec`.
    buckets: Vec<u32>,
    len: usize,
}

impl U32IndexMap {
    #[inline]
    fn hash_slot(key: u32, mask: usize) -> usize {
        (((key as u64).wrapping_mul(FIB_HASH_MULT)) >> 32) as usize & mask
    }

    #[inline]
    fn get<F: Fn(usize) -> u32>(&self, key: u32, key_at: F) -> Option<usize> {
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = Self::hash_slot(key, mask);
        loop {
            let bucket = self.buckets[pos];
            if bucket == 0 {
                return None;
            }
            let idx = (bucket - 1) as usize;
            if key_at(idx) == key {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert<F: Fn(usize) -> u32>(&mut self, key: u32, idx: usize, total_items: usize, key_at: F) {
        self.len += 1;
        if self.len.saturating_mul(2) >= self.buckets.len() {
            let new_cap = (self.buckets.len() * 2).max(16);
            let mut new_buckets = vec![0u32; new_cap];
            let mask = new_cap - 1;
            for item_idx in 0..total_items {
                let k = key_at(item_idx);
                let mut pos = Self::hash_slot(k, mask);
                while new_buckets[pos] != 0 {
                    pos = (pos + 1) & mask;
                }
                new_buckets[pos] = (item_idx as u32) + 1;
            }
            self.buckets = new_buckets;
            return;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = Self::hash_slot(key, mask);
        while self.buckets[pos] != 0 {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = (idx as u32) + 1;
    }
}

#[derive(Debug)]
struct JobRecord {
    spec: CompileJob,
    state: JobState,
    remaining_deps: usize,
    /// Dense indices into `CompilerPool::jobs` for zero-lookup wakeup.
    dependents: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct CrateRecord {
    crate_id: CrateId,
    emit_meta_slot: u32,
    codegen_slot: u32,
    meta_slab_idx: u32,
}

/// Resident SASOS compiler worker pool with pipelined DAG scheduling.
#[derive(Debug)]
pub struct CompilerPool {
    config: PoolConfig,
    workers: Vec<ResidentWorker>,
    /// Bitset of currently idle workers (bit `w` set iff worker `w` is idle).
    idle_worker_bits: Vec<u64>,
    /// Bitset of currently busy workers (bit `w` set iff worker `w` is running a job).
    busy_worker_bits: Vec<u64>,
    /// Running finish timestamp per worker (`u64::MAX` when idle).
    worker_finish_ns: Vec<u64>,
    /// Dense job slot currently executing on each worker (`NONE_U32` when idle).
    worker_active_slot: Vec<u32>,
    /// Stable `SharedMetaSlab` entry indices parallel to `worker.active_leases`.
    worker_lease_indices: Vec<Vec<u32>>,
    meta_slab: SharedMetaSlab,
    jobs: Vec<JobRecord>,
    job_index: U32IndexMap,
    /// O(1) 5-priority FIFO ready queues + non-empty bitmask (bit `p` = priority `p`).
    ready_queues: [VecDeque<u32>; PRIORITY_COUNT],
    ready_mask: u8,
    crates: Vec<CrateRecord>,
    crate_index: U32IndexMap,
    cold_object_hints: Vec<ColdRange>,
    /// Exact sorted `(overhead_ns, count)` frequency histogram for O(D) zero-alloc p50/p99.
    overhead_hist: Vec<(u64, u64)>,
    overhead_total: u64,
    next_job_id: u32,
    clock_ns: u64,
    execve_avoided: u64,
    arena_resets: u64,
    pipelined_wakeups: u64,
    jobs_completed: u64,
}

impl CompilerPool {
    /// Creates a resident compiler worker pool with `config.worker_count`
    /// P-core-pinned, PKU-isolated workers sharing one `SharedMetaSlab`.
    pub fn new(config: PoolConfig) -> Result<Self, PoolError> {
        config.validate()?;

        let worker_count = config.worker_count;
        let mut workers = Vec::with_capacity(worker_count);
        let mut worker_lease_indices = Vec::with_capacity(worker_count);
        let worker_va_stride = (config.arena_template.max_chunks as u64)
            .saturating_mul(config.arena_template.logical_page_size as u64);

        for idx in 0..worker_count {
            let pinned_core = config.reserved_io_ui_cores + (idx as u16);
            // Intel PKU offers 15 non-zero protection keys (1..=15).
            let pku_key = 1 + ((idx % 15) as u8);
            let mut arena_cfg = config.arena_template;
            arena_cfg.pku_key = pku_key;
            arena_cfg.base_vaddr = config
                .arena_template
                .base_vaddr
                .saturating_add((idx as u64).saturating_mul(worker_va_stride));

            let arena = HugePageArena::new(arena_cfg).map_err(PoolError::ArenaError)?;
            workers.push(ResidentWorker {
                id: WorkerId(idx as u16),
                pinned_core,
                pku_key,
                arena,
                active_job: None,
                active_leases: Vec::new(),
                jobs_completed: 0,
                total_busy_ns: 0,
            });
            worker_lease_indices.push(Vec::new());
        }

        let words = worker_count.div_ceil(64);
        let mut idle_worker_bits = vec![0u64; words];
        for idx in 0..worker_count {
            idle_worker_bits[idx >> 6] |= 1u64 << (idx & 63);
        }

        Ok(Self {
            meta_slab: SharedMetaSlab::new(config.slab_base_vaddr),
            config,
            workers,
            idle_worker_bits,
            busy_worker_bits: vec![0u64; words],
            worker_finish_ns: vec![u64::MAX; worker_count],
            worker_active_slot: vec![NONE_U32; worker_count],
            worker_lease_indices,
            jobs: Vec::new(),
            job_index: U32IndexMap::default(),
            ready_queues: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
            ready_mask: 0,
            crates: Vec::new(),
            crate_index: U32IndexMap::default(),
            cold_object_hints: Vec::new(),
            overhead_hist: Vec::with_capacity(16),
            overhead_total: 0,
            next_job_id: 1,
            clock_ns: 0,
            execve_avoided: 0,
            arena_resets: 0,
            pipelined_wakeups: 0,
            jobs_completed: 0,
        })
    }

    /// Returns the pool configuration.
    #[inline]
    pub fn config(&self) -> &PoolConfig {
        &self.config
    }

    /// Returns the slice of resident workers.
    #[inline]
    pub fn workers(&self) -> &[ResidentWorker] {
        &self.workers
    }

    /// Returns the shared read-only `.rmeta`/source slab.
    #[inline]
    pub fn meta_slab(&self) -> &SharedMetaSlab {
        &self.meta_slab
    }

    /// Returns a mutable reference to the shared slab (e.g., to pre-seed source slices).
    #[inline]
    pub fn meta_slab_mut(&mut self) -> &mut SharedMetaSlab {
        &mut self.meta_slab
    }

    /// Returns all Denim cold-object hints accumulated from completed `.rcgu.o` codegen jobs.
    #[inline]
    pub fn cold_object_hints(&self) -> &[ColdRange] {
        &self.cold_object_hints
    }

    /// Allocates the next monotonically increasing [`JobId`].
    #[inline]
    pub fn alloc_job_id(&mut self) -> JobId {
        let id = JobId(self.next_job_id);
        self.next_job_id = self.next_job_id.saturating_add(1);
        id
    }

    #[inline]
    fn find_job_slot(&self, id: JobId) -> Option<usize> {
        let jobs = &self.jobs;
        self.job_index.get(id.0, |i| jobs[i].spec.id.0)
    }

    #[inline]
    fn find_crate_slot(&self, cid: CrateId) -> Option<usize> {
        let crates = &self.crates;
        self.crate_index.get(cid.0, |i| crates[i].crate_id.0)
    }

    fn get_or_create_crate_slot(&mut self, cid: CrateId) -> usize {
        if let Some(slot) = self.find_crate_slot(cid) {
            return slot;
        }
        let slot = self.crates.len();
        self.crates.push(CrateRecord {
            crate_id: cid,
            emit_meta_slot: NONE_U32,
            codegen_slot: NONE_U32,
            meta_slab_idx: NONE_U32,
        });
        let crates = &self.crates;
        self.crate_index
            .insert(cid.0, slot, crates.len(), |i| crates[i].crate_id.0);
        slot
    }

    #[inline]
    fn enqueue_ready_slot(&mut self, slot: u32, kind: JobKind) {
        let prio = kind.priority();
        self.ready_queues[prio].push_back(slot);
        self.ready_mask |= 1u8 << prio;
    }

    #[inline]
    fn peek_ready_slot(&self) -> Option<(usize, u32)> {
        if self.ready_mask == 0 {
            return None;
        }
        let prio = self.ready_mask.trailing_zeros() as usize;
        self.ready_queues[prio].front().copied().map(|s| (prio, s))
    }

    #[inline]
    fn pop_ready_from(&mut self, prio: usize) {
        let _ = self.ready_queues[prio].pop_front();
        if self.ready_queues[prio].is_empty() {
            self.ready_mask &= !(1u8 << prio);
        }
    }

    #[inline]
    fn record_overhead(&mut self, ns: u64) {
        self.overhead_total = self.overhead_total.saturating_add(1);
        match self.overhead_hist.binary_search_by_key(&ns, |&(v, _)| v) {
            Ok(i) => self.overhead_hist[i].1 = self.overhead_hist[i].1.saturating_add(1),
            Err(i) => self.overhead_hist.insert(i, (ns, 1)),
        }
    }

    /// Submits a single compile job into the build DAG.
    pub fn submit_job(&mut self, job: CompileJob) -> Result<JobId, PoolError> {
        let id = job.id;
        if self.find_job_slot(id).is_some() {
            return Err(PoolError::DuplicateJobId(id));
        }

        // Validate all dependencies up front before mutating any state,
        // caching up to 8 resolved slots on the stack to skip a second lookup.
        let mut remaining_deps = 0usize;
        let mut stack_dep_slots = [0u32; 8];
        let use_stack_cache = job.deps.len() <= stack_dep_slots.len();
        for (i, &dep) in job.deps.iter().enumerate() {
            let dep_slot = self
                .find_job_slot(dep)
                .ok_or(PoolError::UnknownDependency { job: id, dep })?;
            if use_stack_cache {
                stack_dep_slots[i] = dep_slot as u32;
            }
            if !matches!(self.jobs[dep_slot].state, JobState::Completed { .. }) {
                remaining_deps += 1;
            }
        }

        if id.0 >= self.next_job_id {
            self.next_job_id = id.0.saturating_add(1);
        }

        let new_slot = self.jobs.len();
        let new_slot_u32 = new_slot as u32;

        // Wire reverse edges using dense job slots for O(1) wakeup.
        if use_stack_cache {
            for &dep_slot in &stack_dep_slots[..job.deps.len()] {
                self.jobs[dep_slot as usize].dependents.push(new_slot_u32);
            }
        } else {
            for &dep in &job.deps {
                if let Some(dep_slot) = self.find_job_slot(dep) {
                    self.jobs[dep_slot].dependents.push(new_slot_u32);
                }
            }
        }

        let crate_id = job.crate_id;
        let kind = job.kind;
        match kind {
            JobKind::EmitMeta => {
                let cslot = self.get_or_create_crate_slot(crate_id);
                self.crates[cslot].emit_meta_slot = new_slot_u32;
            }
            JobKind::CodegenCranelift | JobKind::CodegenLlvm => {
                let cslot = self.get_or_create_crate_slot(crate_id);
                self.crates[cslot].codegen_slot = new_slot_u32;
            }
            _ => {}
        }

        let state = if remaining_deps == 0 {
            self.enqueue_ready_slot(new_slot_u32, kind);
            JobState::Ready
        } else {
            JobState::Pending
        };

        self.jobs.push(JobRecord {
            spec: job,
            state,
            remaining_deps,
            dependents: Vec::new(),
        });
        let jobs = &self.jobs;
        self.job_index
            .insert(id.0, new_slot, jobs.len(), |i| jobs[i].spec.id.0);

        Ok(id)
    }

    /// Submits a crate as a pipelined `(EmitMeta, Codegen*)` pair.
    ///
    /// `EmitMeta` depends ONLY on upstream crates' `EmitMeta` jobs so this crate
    /// starts typechecking as soon as upstream `.rmeta` hits `SharedMetaSlab`,
    /// while upstream `Codegen*` runs concurrently on other P-cores.
    pub fn submit_crate_pipeline(
        &mut self,
        spec: CratePipelineSpec,
    ) -> Result<(JobId, JobId), PoolError> {
        let mut emit_deps = Vec::with_capacity(spec.upstream_crates.len());
        for &up in &spec.upstream_crates {
            if let Some(cslot) = self.find_crate_slot(up) {
                let emit_slot = self.crates[cslot].emit_meta_slot;
                if emit_slot != NONE_U32 {
                    emit_deps.push(self.jobs[emit_slot as usize].spec.id);
                }
            }
        }

        let emit_id = self.alloc_job_id();
        let emit_job = CompileJob {
            id: emit_id,
            crate_id: spec.crate_id,
            crate_name: spec.crate_name.clone(),
            kind: JobKind::EmitMeta,
            deps: emit_deps,
            dep_meta_crates: spec.upstream_crates.clone(),
            estimated_arena_bytes: spec.arena_bytes / 2,
            output_meta_bytes: spec.meta_bytes,
            output_object_bytes: 0,
            estimated_work_ns: spec.emit_meta_work_ns,
        };
        self.submit_job(emit_job)?;

        let codegen_id = self.alloc_job_id();
        let codegen_job = CompileJob {
            id: codegen_id,
            crate_id: spec.crate_id,
            crate_name: spec.crate_name,
            kind: spec.codegen_kind,
            deps: vec![emit_id],
            dep_meta_crates: spec.upstream_crates,
            estimated_arena_bytes: spec.arena_bytes,
            output_meta_bytes: 0,
            output_object_bytes: spec.object_bytes,
            estimated_work_ns: spec.codegen_work_ns,
        };
        self.submit_job(codegen_job)?;

        Ok((emit_id, codegen_id))
    }

    /// Dispatches as many ready jobs as there are idle PKU-isolated workers.
    pub fn dispatch_ready(&mut self, now_ns: u64) -> Result<Vec<DispatchedJob>, PoolError> {
        let mut dispatched = Vec::new();
        self.dispatch_ready_inner(now_ns, Some(&mut dispatched))?;
        Ok(dispatched)
    }

    fn dispatch_ready_inner(
        &mut self,
        now_ns: u64,
        mut out: Option<&mut Vec<DispatchedJob>>,
    ) -> Result<(), PoolError> {
        self.clock_ns = self.clock_ns.max(now_ns);
        if self.ready_mask == 0 {
            return Ok(());
        }

        for word_idx in 0..self.idle_worker_bits.len() {
            while self.ready_mask != 0 {
                let word = self.idle_worker_bits[word_idx];
                if word == 0 {
                    break;
                }
                let bit = word.trailing_zeros() as usize;
                let w_idx = (word_idx << 6) + bit;

                let Some((prio, job_slot_u32)) = self.peek_ready_slot() else {
                    break;
                };
                let job_slot = job_slot_u32 as usize;

                let (job_id, arena_bytes, work_ns, kind) = {
                    let rec = &self.jobs[job_slot];
                    (
                        rec.spec.id,
                        rec.spec.estimated_arena_bytes,
                        rec.spec.estimated_work_ns,
                        rec.spec.kind,
                    )
                };

                // Failure-atomicity check: validate arena capacity BEFORE popping
                // from the ready queue or acquiring any SharedMetaSlab leases.
                if !self.workers[w_idx].arena.can_fit_fresh_bytes(arena_bytes) {
                    return Err(PoolError::ArenaError(ArenaError::CapacityExhausted {
                        max_chunks: self.workers[w_idx].arena.config().max_chunks,
                    }));
                }

                // Commit dequeue now that allocation is guaranteed to succeed.
                self.pop_ready_from(prio);

                // Acquire zero-copy SlabLease handles directly into the worker's
                // reused Vec (zero per-dispatch heap allocation after warm-up).
                let worker = &mut self.workers[w_idx];
                let lease_indices = &mut self.worker_lease_indices[w_idx];
                worker.active_leases.clear();
                lease_indices.clear();

                let dep_meta_crates = &self.jobs[job_slot].spec.dep_meta_crates;
                let crates = &self.crates;
                let crate_index = &self.crate_index;
                for &up_crate in dep_meta_crates {
                    if let Some(cslot) = crate_index.get(up_crate.0, |i| crates[i].crate_id.0) {
                        let slab_idx = crates[cslot].meta_slab_idx;
                        if slab_idx != NONE_U32 {
                            if let Some(lease) = self.meta_slab.acquire_by_index(slab_idx) {
                                worker.active_leases.push(lease);
                                lease_indices.push(slab_idx);
                            }
                        }
                    }
                }

                // Deterministic SASOS resident dispatch overhead:
                //   - PKU WRPKRU domain switch: ~20 ns
                //   - Lock-free ring dequeue + worker wake: ~110 ns
                //   - Zero-copy SlabLease bind per upstream crate: ~18 ns each
                //   - Kind-specific context bind (Wasm sandbox / Wild linker): +40..80 ns
                let kind_overhead = match kind {
                    JobKind::EmitMeta => 30,
                    JobKind::CodegenCranelift => 40,
                    JobKind::CodegenLlvm => 55,
                    JobKind::WildLink => 80,
                    JobKind::WasmProcMacro => 65,
                };
                let leases_acquired = worker.active_leases.len();
                let dispatch_overhead_ns = 130u64
                    .saturating_add((leases_acquired as u64).saturating_mul(18))
                    .saturating_add(kind_overhead);
                let finish_ns = now_ns
                    .saturating_add(dispatch_overhead_ns)
                    .saturating_add(work_ns);

                // Allocate scratch memory in the worker's PKU-isolated 2 MiB bump arena.
                let chunk_cap = worker.arena.config().backing_chunk_size;
                let mut remaining = arena_bytes;
                while remaining > 0 {
                    let slice_len = remaining.min(chunk_cap);
                    let _ = worker
                        .arena
                        .alloc_raw(slice_len, DEFAULT_ALIGN)
                        .map_err(PoolError::ArenaError)?;
                    remaining -= slice_len;
                }

                worker.active_job = Some(job_id);
                let worker_id = worker.id;
                let pinned_core = worker.pinned_core;
                let pku_key = worker.pku_key;

                // Flip worker state from idle -> busy in O(1) bitsets.
                let bit_mask = 1u64 << bit;
                self.idle_worker_bits[word_idx] &= !bit_mask;
                self.busy_worker_bits[word_idx] |= bit_mask;
                self.worker_finish_ns[w_idx] = finish_ns;
                self.worker_active_slot[w_idx] = job_slot_u32;

                self.jobs[job_slot].state = JobState::Running {
                    worker_id,
                    start_ns: now_ns,
                    finish_ns,
                };

                self.execve_avoided = self.execve_avoided.saturating_add(1);
                self.record_overhead(dispatch_overhead_ns);

                if let Some(ref mut list) = out {
                    list.push(DispatchedJob {
                        job_id,
                        worker_id,
                        pinned_core,
                        pku_key,
                        leases_acquired,
                        dispatch_overhead_ns,
                        finish_ns,
                    });
                }
            }
        }

        Ok(())
    }

    /// Completes a running job, publishing `.rmeta` or hinting `.rcgu.o` cold
    /// to Denim, waking dependent jobs, and executing O(1) `arena.reset()`.
    pub fn complete_job(
        &mut self,
        job_id: JobId,
        now_ns: u64,
        meta_payload: Option<&[u8]>,
        object_payload: Option<&[u8]>,
    ) -> Result<CompletionReport, PoolError> {
        let slot = self
            .find_job_slot(job_id)
            .ok_or(PoolError::UnknownJob(job_id))?;
        let mut woken_jobs = Vec::new();
        let (worker_id, published_meta, cold_hint, pipelined_wakeups) = self.complete_job_slot(
            slot,
            now_ns,
            meta_payload,
            object_payload,
            Some(&mut woken_jobs),
        )?;
        Ok(CompletionReport {
            job_id,
            worker_id,
            published_meta,
            cold_hint,
            woken_jobs,
            pipelined_wakeups,
        })
    }

    fn complete_job_slot(
        &mut self,
        job_slot: usize,
        now_ns: u64,
        meta_payload: Option<&[u8]>,
        object_payload: Option<&[u8]>,
        mut out_woken: Option<&mut Vec<JobId>>,
    ) -> Result<(WorkerId, Option<ContentDigest>, Option<ColdRange>, u64), PoolError> {
        self.clock_ns = self.clock_ns.max(now_ns);

        let (job_id, worker_id, start_ns, crate_id, kind, dep_count) = {
            let rec = &self.jobs[job_slot];
            let (worker_id, start_ns) = match rec.state {
                JobState::Running {
                    worker_id,
                    start_ns,
                    ..
                } => (worker_id, start_ns),
                _ => return Err(PoolError::JobNotRunning(rec.spec.id)),
            };
            (
                rec.spec.id,
                worker_id,
                start_ns,
                rec.spec.crate_id,
                rec.spec.kind,
                rec.spec.dep_meta_crates.len() as u32,
            )
        };
        let _ = job_id;
        let w_idx = worker_id.0 as usize;

        // 1. If EmitMeta: publish immutable `.rmeta` into SharedMetaSlab immediately.
        let published_meta = if kind == JobKind::EmitMeta {
            let bytes = meta_payload.unwrap_or(&[]);
            let crate_name = self.jobs[job_slot].spec.crate_name.clone();
            let crate_hash = fnv1a_64(bytes);
            let header = ParsedMetaHeader {
                crate_name,
                crate_hash,
                symbol_count: (bytes.len() / 32).max(1).min(u32::MAX as usize) as u32,
                dep_count,
                abi_version: 1,
            };
            let (lease, slab_idx) = self.meta_slab.publish_indexed_with_fnv1a(
                SlabKind::CrateRmeta,
                bytes,
                crate_hash,
                Some(header),
            );
            // Release publisher's transient lease; immutable bytes stay resident.
            self.meta_slab.release_by_index(slab_idx);
            let cslot = self.get_or_create_crate_slot(crate_id);
            self.crates[cslot].meta_slab_idx = slab_idx;
            Some(lease.digest)
        } else {
            None
        };

        // 2. If Codegen*: write `.rcgu.o` to worker arena and hint cold to Denim.
        let cold_hint = match kind {
            JobKind::CodegenCranelift | JobKind::CodegenLlvm => {
                if let Some(obj) = object_payload {
                    if !obj.is_empty() {
                        let worker = &mut self.workers[w_idx];
                        let chunk_cap = worker.arena.config().backing_chunk_size;
                        let store_len = obj.len().min(chunk_cap);
                        if let Ok(alloc) = worker.arena.alloc_slice(&obj[..store_len], DEFAULT_ALIGN)
                        {
                            let range = worker.arena.mark_cold_completed(
                                alloc,
                                crate_id.0,
                                0,
                                ColdObjectTag::RcguObject,
                            );
                            self.cold_object_hints.push(range);
                            Some(range)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        // 3. Release worker's zero-copy SlabLeases in O(1) and perform O(1) HugePageArena::reset().
        {
            let worker = &mut self.workers[w_idx];
            let lease_indices = &mut self.worker_lease_indices[w_idx];
            for &slab_idx in lease_indices.iter() {
                self.meta_slab.release_by_index(slab_idx);
            }
            lease_indices.clear();
            worker.active_leases.clear();
            worker.arena.reset();
            worker.active_job = None;
            worker.jobs_completed = worker.jobs_completed.saturating_add(1);
            worker.total_busy_ns = worker
                .total_busy_ns
                .saturating_add(now_ns.saturating_sub(start_ns));
        }
        let word_idx = w_idx >> 6;
        let bit_mask = 1u64 << (w_idx & 63);
        self.busy_worker_bits[word_idx] &= !bit_mask;
        self.idle_worker_bits[word_idx] |= bit_mask;
        self.worker_finish_ns[w_idx] = u64::MAX;
        self.worker_active_slot[w_idx] = NONE_U32;
        self.arena_resets = self.arena_resets.saturating_add(1);

        // 4. Mark job completed.
        self.jobs[job_slot].state = JobState::Completed {
            worker_id,
            finish_ns: now_ns,
            meta_digest: published_meta,
        };
        self.jobs_completed = self.jobs_completed.saturating_add(1);

        // Check whether this crate's own Codegen* is still not completed (for pipelined wakeup telemetry).
        let own_codegen_still_incomplete = if kind == JobKind::EmitMeta {
            self.find_crate_slot(crate_id).is_some_and(|cslot| {
                let cg_slot = self.crates[cslot].codegen_slot;
                cg_slot != NONE_U32
                    && !matches!(self.jobs[cg_slot as usize].state, JobState::Completed { .. })
            })
        } else {
            false
        };

        // 5. Wake dependent jobs directly via dense job slots (zero Vec clone, zero map lookup).
        let dep_len = self.jobs[job_slot].dependents.len();
        let mut new_pipelined = 0u64;
        for i in 0..dep_len {
            let dep_slot_u32 = self.jobs[job_slot].dependents[i];
            let dep_slot = dep_slot_u32 as usize;
            let dep_rec = &mut self.jobs[dep_slot];
            dep_rec.remaining_deps = dep_rec.remaining_deps.saturating_sub(1);
            if dep_rec.remaining_deps == 0 && dep_rec.state == JobState::Pending {
                dep_rec.state = JobState::Ready;
                let dep_kind = dep_rec.spec.kind;
                let dep_crate = dep_rec.spec.crate_id;
                let dep_job_id = dep_rec.spec.id;
                self.enqueue_ready_slot(dep_slot_u32, dep_kind);
                if let Some(ref mut woken) = out_woken {
                    woken.push(dep_job_id);
                }
                if own_codegen_still_incomplete && dep_crate != crate_id {
                    new_pipelined += 1;
                }
            }
        }
        self.pipelined_wakeups = self.pipelined_wakeups.saturating_add(new_pipelined);

        Ok((worker_id, published_meta, cold_hint, new_pipelined))
    }

    /// Runs a deterministic discrete-event simulation until all submitted jobs
    /// complete, returning full pool telemetry.
    pub fn run_simulation(&mut self) -> Result<PoolMetrics, PoolError> {
        let total_jobs = self.jobs.len() as u64;
        let mut finishing: Vec<(JobId, usize)> = Vec::with_capacity(self.workers.len());
        let mut payload_scratch: Vec<u8> = Vec::new();

        while self.jobs_completed < total_jobs {
            let now = self.clock_ns;
            self.dispatch_ready_inner(now, None)?;

            // Find earliest finishing active worker via O(W_busy) bitset scan.
            // Use Option<u64> so saturated `finish_ns == u64::MAX` is never
            // confused with an idle/cycled pool.
            let mut next_finish: Option<u64> = None;
            for (word_idx, &word_val) in self.busy_worker_bits.iter().enumerate() {
                let mut bits = word_val;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let w_idx = (word_idx << 6) + bit;
                    let t = self.worker_finish_ns[w_idx];
                    next_finish = Some(match next_finish {
                        Some(cur) => cur.min(t),
                        None => t,
                    });
                }
            }

            let Some(finish_time) = next_finish else {
                return Err(PoolError::DependencyCycle);
            };
            self.clock_ns = finish_time;

            // Collect all workers finishing at `finish_time` into the reused scratch Vec.
            finishing.clear();
            for (word_idx, &word_val) in self.busy_worker_bits.iter().enumerate() {
                let mut bits = word_val;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let w_idx = (word_idx << 6) + bit;
                    if self.worker_finish_ns[w_idx] == finish_time {
                        let slot = self.worker_active_slot[w_idx] as usize;
                        finishing.push((self.jobs[slot].spec.id, slot));
                    }
                }
            }

            // Preserve deterministic JobId completion order when multiple workers tie.
            if finishing.len() > 1 {
                finishing.sort_unstable_by_key(|&(jid, _)| jid);
            }

            for &(_, slot) in &finishing {
                let (cid, kind, meta_len, obj_len) = {
                    let spec = &self.jobs[slot].spec;
                    (
                        spec.crate_id,
                        spec.kind,
                        spec.output_meta_bytes,
                        spec.output_object_bytes,
                    )
                };
                match kind {
                    JobKind::EmitMeta => {
                        let payload =
                            synthesize_deterministic_payload_into(&mut payload_scratch, cid.0, 0xA5, meta_len);
                        let _ = self.complete_job_slot(slot, finish_time, Some(payload), None, None)?;
                    }
                    JobKind::CodegenCranelift | JobKind::CodegenLlvm => {
                        let payload =
                            synthesize_deterministic_payload_into(&mut payload_scratch, cid.0, 0x5A, obj_len);
                        let _ = self.complete_job_slot(slot, finish_time, None, Some(payload), None)?;
                    }
                    _ => {
                        let _ = self.complete_job_slot(slot, finish_time, None, None, None)?;
                    }
                }
            }
        }

        Ok(self.metrics())
    }

    /// Computes a complete snapshot of pool metrics including exact p50/p99
    /// dispatch overhead and zero-copy slab savings.
    pub fn metrics(&self) -> PoolMetrics {
        let slab_stats = self.meta_slab.stats();
        let (p50, p99) = percentiles_from_hist(&self.overhead_hist, self.overhead_total);

        let mut peak_hwm = 0usize;
        let mut total_busy = 0u64;
        let mut cold_bytes = 0u64;
        let mut pku_mask = 0u16;

        for w in &self.workers {
            let st = w.arena.stats();
            if st.high_water_mark_bytes > peak_hwm {
                peak_hwm = st.high_water_mark_bytes;
            }
            cold_bytes = cold_bytes.saturating_add(st.cold_bytes_hinted);
            total_busy = total_busy.saturating_add(w.total_busy_ns);
            pku_mask |= 1u16 << (w.pku_key as u16);
        }

        let parallelism_factor_x100 = if self.clock_ns > 0 {
            (((total_busy as u128) * 100) / (self.clock_ns as u128)).min(u64::MAX as u128) as u64
        } else {
            0
        };

        PoolMetrics {
            execve_avoided: self.execve_avoided,
            arena_resets: self.arena_resets,
            bytes_saved_zero_copy: slab_stats.bytes_saved_zero_copy,
            cold_rcgu_bytes_hinted: cold_bytes,
            jobs_submitted: self.jobs.len() as u64,
            jobs_completed: self.jobs_completed,
            pipelined_wakeups: self.pipelined_wakeups,
            dispatch_overhead_p50_ns: p50,
            dispatch_overhead_p99_ns: p99,
            peak_arena_high_water_bytes: peak_hwm,
            total_simulated_wall_ns: self.clock_ns,
            total_worker_busy_ns: total_busy,
            parallelism_factor_x100,
            unique_pku_keys_used: pku_mask.count_ones() as usize,
        }
    }
}

const LCG_A: u64 = 6364136223846793005;

const fn lcg_jump(steps: u32) -> (u64, u64) {
    let mut mul = 1u64;
    let mut add = 0u64;
    let mut i = 0;
    while i < steps {
        mul = mul.wrapping_mul(LCG_A);
        add = add.wrapping_mul(LCG_A).wrapping_add(1);
        i += 1;
    }
    (mul, add)
}

const LCG_JUMP8: (u64, u64) = lcg_jump(8);

/// Fills `buf[..len]` with deterministic pseudo-random bytes (reusing allocation
/// and using 8-lane jump-ahead ILP for bit-exact LCG generation).
fn synthesize_deterministic_payload_into(
    buf: &mut Vec<u8>,
    crate_id: u32,
    salt: u8,
    len: usize,
) -> &[u8] {
    if buf.len() < len {
        buf.resize(len, 0);
    }
    let slice = &mut buf[..len];
    let id_bytes = crate_id.to_le_bytes();
    let head = len.min(4);
    slice[..head].copy_from_slice(&id_bytes[..head]);
    if len <= 4 {
        return slice;
    }

    let mut state = (crate_id as u64).wrapping_mul(FIB_HASH_MULT) ^ (salt as u64);
    let tail = &mut slice[4..];
    if tail.len() >= 8 {
        let mut s0 = state.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s1 = s0.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s2 = s1.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s3 = s2.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s4 = s3.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s5 = s4.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s6 = s5.wrapping_mul(LCG_A).wrapping_add(1);
        let mut s7 = s6.wrapping_mul(LCG_A).wrapping_add(1);
        let (a8, c8) = LCG_JUMP8;
        let mut chunks = tail.chunks_exact_mut(8);
        for c in &mut chunks {
            c[0] = (s0 >> 56) as u8;
            c[1] = (s1 >> 56) as u8;
            c[2] = (s2 >> 56) as u8;
            c[3] = (s3 >> 56) as u8;
            c[4] = (s4 >> 56) as u8;
            c[5] = (s5 >> 56) as u8;
            c[6] = (s6 >> 56) as u8;
            c[7] = (s7 >> 56) as u8;
            state = s7;
            s0 = s0.wrapping_mul(a8).wrapping_add(c8);
            s1 = s1.wrapping_mul(a8).wrapping_add(c8);
            s2 = s2.wrapping_mul(a8).wrapping_add(c8);
            s3 = s3.wrapping_mul(a8).wrapping_add(c8);
            s4 = s4.wrapping_mul(a8).wrapping_add(c8);
            s5 = s5.wrapping_mul(a8).wrapping_add(c8);
            s6 = s6.wrapping_mul(a8).wrapping_add(c8);
            s7 = s7.wrapping_mul(a8).wrapping_add(c8);
        }
        for byte in chunks.into_remainder() {
            state = state.wrapping_mul(LCG_A).wrapping_add(1);
            *byte = (state >> 56) as u8;
        }
    } else {
        for byte in tail {
            state = state.wrapping_mul(LCG_A).wrapping_add(1);
            *byte = (state >> 56) as u8;
        }
    }
    slice
}

#[inline]
fn percentiles_from_hist(hist: &[(u64, u64)], total: u64) -> (u64, u64) {
    if total == 0 || hist.is_empty() {
        return (0, 0);
    }
    let n_minus_1 = total - 1;
    let target_p50 = ((n_minus_1 as u128) * 50 / 100) as u64;
    let target_p99 = ((n_minus_1 as u128) * 99 / 100) as u64;

    let mut acc = 0u64;
    let mut p50 = hist[0].0;
    let mut found_p50 = false;
    let mut p99 = hist[hist.len() - 1].0;

    for &(val, count) in hist {
        acc = acc.saturating_add(count);
        if !found_p50 && acc > target_p50 {
            p50 = val;
            found_p50 = true;
        }
        if acc > target_p99 {
            p99 = val;
            break;
        }
    }
    (p50, p99)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::HUGE_PAGE_SIZE;
    use alloc::format;

    fn host_pool_config(worker_count: usize) -> PoolConfig {
        PoolConfig {
            total_cores: (worker_count as u16) + 2,
            reserved_io_ui_cores: 2,
            worker_count,
            arena_template: ArenaConfig::for_host_tests(64 * 1024, 16, 1),
            slab_base_vaddr: 0x0000_4000_0000_0000,
            compiler_image_vaddr: 0x0000_1000_0000_0000,
        }
    }

    #[test]
    fn workers_pin_to_p_cores_with_reserved_io_ui_and_unique_pku_keys() {
        let cfg = host_pool_config(12);
        let pool = CompilerPool::new(cfg).unwrap();
        assert_eq!(pool.workers().len(), 12);

        for (i, w) in pool.workers().iter().enumerate() {
            // Cores 0 and 1 are reserved for I/O & UI.
            assert!(w.pinned_core >= 2);
            assert_eq!(w.pinned_core, 2 + i as u16);
            assert_eq!(w.pku_key, 1 + i as u8);
            assert_eq!(w.arena.base_vaddr() % (HUGE_PAGE_SIZE as u64), 0);
        }

        // Verify worker GLOBAL_VAS arena windows are strictly non-overlapping.
        for pair in pool.workers().windows(2) {
            let end_a = pair[0].arena.base_vaddr()
                + (pair[0].arena.config().max_chunks as u64) * (HUGE_PAGE_SIZE as u64);
            assert!(end_a <= pair[1].arena.base_vaddr());
        }
    }

    #[test]
    fn emit_meta_immediately_wakes_downstream_while_codegen_runs_in_parallel() {
        let mut pool = CompilerPool::new(host_pool_config(4)).unwrap();

        let (a_emit, a_cg) = pool
            .submit_crate_pipeline(CratePipelineSpec {
                crate_id: CrateId(1),
                crate_name: String::from("crate_a"),
                upstream_crates: Vec::new(),
                codegen_kind: JobKind::CodegenCranelift,
                arena_bytes: 32 * 1024,
                meta_bytes: 8 * 1024,
                object_bytes: 24 * 1024,
                emit_meta_work_ns: 1_000_000, // 1 ms
                codegen_work_ns: 5_000_000,   // 5 ms
            })
            .unwrap();

        let (b_emit, _b_cg) = pool
            .submit_crate_pipeline(CratePipelineSpec {
                crate_id: CrateId(2),
                crate_name: String::from("crate_b"),
                upstream_crates: vec![CrateId(1)],
                codegen_kind: JobKind::CodegenLlvm,
                arena_bytes: 48 * 1024,
                meta_bytes: 12 * 1024,
                object_bytes: 36 * 1024,
                emit_meta_work_ns: 1_500_000,
                codegen_work_ns: 4_000_000,
            })
            .unwrap();

        // Dispatch crate_a EmitMeta
        let d1 = pool.dispatch_ready(0).unwrap();
        assert_eq!(d1.len(), 1);
        assert_eq!(d1[0].job_id, a_emit);

        // Complete crate_a EmitMeta -> wakes BOTH crate_a Codegen AND crate_b EmitMeta!
        let rmeta = vec![0x11u8; 8 * 1024];
        let rep = pool
            .complete_job(a_emit, 1_000_160, Some(&rmeta), None)
            .unwrap();
        assert!(rep.published_meta.is_some());
        assert_eq!(rep.pipelined_wakeups, 1);
        assert!(rep.woken_jobs.contains(&a_cg));
        assert!(rep.woken_jobs.contains(&b_emit));

        // Dispatch both in parallel on separate resident workers!
        let d2 = pool.dispatch_ready(1_000_160).unwrap();
        assert_eq!(d2.len(), 2);
        // Priority queue schedules EmitMeta (crate_b) alongside Codegen (crate_a).
        assert_eq!(d2[0].job_id, b_emit);
        assert_eq!(d2[0].leases_acquired, 1); // Zero-copy lease to crate_a .rmeta!
        assert_eq!(d2[1].job_id, a_cg);
        assert_ne!(d2[0].worker_id, d2[1].worker_id);
        assert_ne!(d2[0].pku_key, d2[1].pku_key);

        // Finish full simulation
        let metrics = pool.run_simulation().unwrap();
        assert_eq!(metrics.jobs_completed, 4);
        assert_eq!(metrics.execve_avoided, 4);
        assert_eq!(metrics.arena_resets, 4);
        assert!(metrics.bytes_saved_zero_copy >= 16 * 1024); // b_emit + b_cg both leased crate_a .rmeta
        assert_eq!(metrics.cold_rcgu_bytes_hinted, (24 + 36) * 1024);
        assert_eq!(pool.meta_slab().stats().active_leases, 0);
    }

    #[test]
    fn stress_72_crate_pipelined_dag_with_proc_macros_and_wild_link() {
        // 12 resident P-core workers (cores 2..14, cores 0..2 reserved for I/O & UI).
        let mut pool = CompilerPool::new(host_pool_config(12)).unwrap();

        // Pre-seed shared source slices in SharedMetaSlab.
        let mut scratch = Vec::new();
        for i in 0..8u32 {
            let src = synthesize_deterministic_payload_into(&mut scratch, 1000 + i, 0x33, 4096);
            let lease = pool
                .meta_slab_mut()
                .publish(SlabKind::SourceSlice, src, None);
            pool.meta_slab_mut().release(&lease);
        }

        // Layer 0: 4 Wasm proc-macro crates
        let mut proc_macro_jobs = Vec::new();
        for m in 0..4u32 {
            let jid = pool.alloc_job_id();
            pool.submit_job(CompileJob {
                id: jid,
                crate_id: CrateId(900 + m),
                crate_name: format!("proc_macro_{m}"),
                kind: JobKind::WasmProcMacro,
                deps: Vec::new(),
                dep_meta_crates: Vec::new(),
                estimated_arena_bytes: 16 * 1024,
                output_meta_bytes: 0,
                output_object_bytes: 0,
                estimated_work_ns: 800_000,
            })
            .unwrap();
            proc_macro_jobs.push(jid);
        }

        // 72 crates arranged in 6 layers of 12 crates each (diamond fan-out/fan-in).
        let mut all_codegen_jobs = Vec::with_capacity(72);
        for layer in 0..6u32 {
            for col in 0..12u32 {
                let cid = CrateId(layer * 12 + col + 1);
                let mut upstream = Vec::new();
                if layer > 0 {
                    // Depend on 3 crates from the previous layer (creates heavy .rmeta sharing).
                    let prev_base = (layer - 1) * 12 + 1;
                    upstream.push(CrateId(prev_base + col));
                    upstream.push(CrateId(prev_base + ((col + 1) % 12)));
                    upstream.push(CrateId(prev_base + ((col + 5) % 12)));
                }
                let codegen_kind = if layer % 2 == 0 {
                    JobKind::CodegenCranelift
                } else {
                    JobKind::CodegenLlvm
                };

                let (emit_id, cg_id) = pool
                    .submit_crate_pipeline(CratePipelineSpec {
                        crate_id: cid,
                        crate_name: format!("sex_crate_l{layer}_c{col}"),
                        upstream_crates: upstream,
                        codegen_kind,
                        arena_bytes: 48 * 1024 + ((col as usize) * 4096),
                        meta_bytes: 16 * 1024,
                        object_bytes: 32 * 1024,
                        emit_meta_work_ns: 600_000 + (col as u64) * 50_000,
                        codegen_work_ns: 2_500_000 + (col as u64) * 100_000,
                    })
                    .unwrap();

                // Wire layer 0 crates to depend on a proc-macro expansion.
                if layer == 0 {
                    let pm_job = proc_macro_jobs[(col % 4) as usize];
                    // Add explicit dependency from pm_job -> emit_id
                    if let (Some(pm_slot), Some(em_slot)) =
                        (pool.find_job_slot(pm_job), pool.find_job_slot(emit_id))
                    {
                        let em_slot_u32 = em_slot as u32;
                        pool.jobs[pm_slot].dependents.push(em_slot_u32);
                        pool.jobs[em_slot].spec.deps.push(pm_job);
                        pool.jobs[em_slot].remaining_deps += 1;
                        pool.jobs[em_slot].state = JobState::Pending;
                        let prio = pool.jobs[em_slot].spec.kind.priority();
                        pool.ready_queues[prio].retain(|&slot| slot != em_slot_u32);
                        if pool.ready_queues[prio].is_empty() {
                            pool.ready_mask &= !(1u8 << prio);
                        }
                    }
                }

                all_codegen_jobs.push(cg_id);
            }
        }

        // Final WildLink stage depending on all 72 Codegen* jobs.
        let link_id = pool.alloc_job_id();
        pool.submit_job(CompileJob {
            id: link_id,
            crate_id: CrateId(999),
            crate_name: String::from("sexos_kernel_bin"),
            kind: JobKind::WildLink,
            deps: all_codegen_jobs,
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 128 * 1024,
            output_meta_bytes: 0,
            output_object_bytes: 0,
            estimated_work_ns: 1_200_000,
        })
        .unwrap();

        let metrics = pool.run_simulation().unwrap();

        // 4 proc-macros + 72 EmitMeta + 72 Codegen + 1 WildLink = 149 jobs
        assert_eq!(metrics.jobs_submitted, 149);
        assert_eq!(metrics.jobs_completed, 149);
        assert_eq!(metrics.execve_avoided, 149);
        assert_eq!(metrics.arena_resets, 149);
        assert_eq!(metrics.unique_pku_keys_used, 12);

        // Pipelining woke downstream EmitMeta jobs while upstream Codegen* was still running!
        assert!(metrics.pipelined_wakeups > 0);

        // Every one of the 72 Codegen* jobs emitted a 32 KiB `.rcgu.o` Denim cold hint.
        assert_eq!(pool.cold_object_hints().len(), 72);
        assert_eq!(metrics.cold_rcgu_bytes_hinted, 72 * 32 * 1024);

        // Zero-copy savings: 60 crates in layers 1..6 * 3 upstream deps * 2 stages (EmitMeta + Codegen) * 16 KiB
        // = 360 zero-copy leases * 16 KiB = 5,898,240 bytes (~5.625 MiB) saved!
        assert_eq!(metrics.bytes_saved_zero_copy, 60 * 3 * 2 * 16 * 1024);

        // Dispatch overhead is sub-microsecond (< 1000 ns) vs ~2-5 ms POSIX fork/exec.
        assert!(metrics.dispatch_overhead_p50_ns < 1_000);
        assert!(metrics.dispatch_overhead_p99_ns < 1_000);

        // High multi-core utilization across 12 P-cores (> 7.0x effective parallelism).
        assert!(metrics.parallelism_factor_x100 >= 700);

        // All leases cleanly released at end of build; all 72 .rmeta + 8 source slices resident.
        assert_eq!(pool.meta_slab().stats().active_leases, 0);
        assert_eq!(pool.meta_slab().stats().total_entries, 72 + 8);
    }

    #[test]
    fn detects_dependency_cycle_and_invalid_pool_configs() {
        let bad_cfg = PoolConfig {
            total_cores: 4,
            reserved_io_ui_cores: 2,
            worker_count: 3, // exceeds 4 - 2 = 2 available P-cores
            ..host_pool_config(2)
        };
        assert!(matches!(
            CompilerPool::new(bad_cfg),
            Err(PoolError::InvalidConfig(_))
        ));

        // Construct an explicit 2-job dependency cycle and verify run_simulation detects it.
        let mut pool = CompilerPool::new(host_pool_config(2)).unwrap();
        let j1 = pool.alloc_job_id();
        let j2 = pool.alloc_job_id();
        pool.submit_job(CompileJob {
            id: j1,
            crate_id: CrateId(1),
            crate_name: String::from("cyc_a"),
            kind: JobKind::EmitMeta,
            deps: Vec::new(),
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 4096,
            output_meta_bytes: 1024,
            output_object_bytes: 0,
            estimated_work_ns: 1000,
        })
        .unwrap();
        pool.submit_job(CompileJob {
            id: j2,
            crate_id: CrateId(2),
            crate_name: String::from("cyc_b"),
            kind: JobKind::EmitMeta,
            deps: vec![j1],
            dep_meta_crates: Vec::new(),
            estimated_arena_bytes: 4096,
            output_meta_bytes: 1024,
            output_object_bytes: 0,
            estimated_work_ns: 1000,
        })
        .unwrap();
        // Close the cycle j2 -> j1 and remove j1 from ready queue.
        let s1 = pool.find_job_slot(j1).unwrap();
        let s2 = pool.find_job_slot(j2).unwrap();
        pool.jobs[s2].dependents.push(s1 as u32);
        pool.jobs[s1].remaining_deps = 1;
        pool.jobs[s1].state = JobState::Pending;
        let prio = pool.jobs[s1].spec.kind.priority();
        pool.ready_queues[prio].retain(|&slot| slot != s1 as u32);
        if pool.ready_queues[prio].is_empty() {
            pool.ready_mask &= !(1u8 << prio);
        }

        assert_eq!(pool.run_simulation(), Err(PoolError::DependencyCycle));
    }
}
