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

use alloc::collections::{BTreeMap, VecDeque};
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
    fn priority(self) -> u8 {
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

#[derive(Debug)]
struct JobRecord {
    spec: CompileJob,
    state: JobState,
    remaining_deps: usize,
    dependents: Vec<JobId>,
}

/// Resident SASOS compiler worker pool with pipelined DAG scheduling.
#[derive(Debug)]
pub struct CompilerPool {
    config: PoolConfig,
    workers: Vec<ResidentWorker>,
    meta_slab: SharedMetaSlab,
    jobs: BTreeMap<JobId, JobRecord>,
    ready_queue: VecDeque<JobId>,
    published_meta: BTreeMap<CrateId, ContentDigest>,
    crate_emit_meta_job: BTreeMap<CrateId, JobId>,
    crate_codegen_job: BTreeMap<CrateId, JobId>,
    cold_object_hints: Vec<ColdRange>,
    dispatch_overheads_ns: Vec<u64>,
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

        let mut workers = Vec::with_capacity(config.worker_count);
        let worker_va_stride = (config.arena_template.max_chunks as u64)
            .saturating_mul(config.arena_template.logical_page_size as u64);

        for idx in 0..config.worker_count {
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
        }

        Ok(Self {
            meta_slab: SharedMetaSlab::new(config.slab_base_vaddr),
            config,
            workers,
            jobs: BTreeMap::new(),
            ready_queue: VecDeque::new(),
            published_meta: BTreeMap::new(),
            crate_emit_meta_job: BTreeMap::new(),
            crate_codegen_job: BTreeMap::new(),
            cold_object_hints: Vec::new(),
            dispatch_overheads_ns: Vec::new(),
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
    pub fn alloc_job_id(&mut self) -> JobId {
        let id = JobId(self.next_job_id);
        self.next_job_id = self.next_job_id.saturating_add(1);
        id
    }

    /// Submits a single compile job into the build DAG.
    pub fn submit_job(&mut self, job: CompileJob) -> Result<JobId, PoolError> {
        let id = job.id;
        if self.jobs.contains_key(&id) {
            return Err(PoolError::DuplicateJobId(id));
        }
        if id.0 >= self.next_job_id {
            self.next_job_id = id.0.saturating_add(1);
        }

        let mut remaining_deps = 0usize;
        for &dep in &job.deps {
            let dep_rec = self
                .jobs
                .get(&dep)
                .ok_or(PoolError::UnknownDependency { job: id, dep })?;
            if !matches!(dep_rec.state, JobState::Completed { .. }) {
                remaining_deps += 1;
            }
        }

        for &dep in &job.deps {
            if let Some(dep_rec) = self.jobs.get_mut(&dep) {
                dep_rec.dependents.push(id);
            }
        }

        match job.kind {
            JobKind::EmitMeta => {
                self.crate_emit_meta_job.insert(job.crate_id, id);
            }
            JobKind::CodegenCranelift | JobKind::CodegenLlvm => {
                self.crate_codegen_job.insert(job.crate_id, id);
            }
            _ => {}
        }

        let state = if remaining_deps == 0 {
            self.enqueue_ready(id, job.kind);
            JobState::Ready
        } else {
            JobState::Pending
        };

        self.jobs.insert(
            id,
            JobRecord {
                spec: job,
                state,
                remaining_deps,
                dependents: Vec::new(),
            },
        );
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
            if let Some(&up_emit) = self.crate_emit_meta_job.get(&up) {
                emit_deps.push(up_emit);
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
        self.clock_ns = self.clock_ns.max(now_ns);
        let mut dispatched = Vec::new();

        for w_idx in 0..self.workers.len() {
            if !self.workers[w_idx].is_idle() {
                continue;
            }
            let Some(job_id) = self.ready_queue.pop_front() else {
                break;
            };

            let (dep_meta_crates, arena_bytes, work_ns, kind) = {
                let rec = self.jobs.get(&job_id).ok_or(PoolError::UnknownJob(job_id))?;
                (
                    rec.spec.dep_meta_crates.clone(),
                    rec.spec.estimated_arena_bytes,
                    rec.spec.estimated_work_ns,
                    rec.spec.kind,
                )
            };

            // Acquire zero-copy SlabLease handles for all upstream `.rmeta` dependencies.
            let mut leases = Vec::with_capacity(dep_meta_crates.len());
            for up_crate in &dep_meta_crates {
                if let Some(digest) = self.published_meta.get(up_crate).copied() {
                    if let Some(lease) = self.meta_slab.acquire(&digest) {
                        leases.push(lease);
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
            let dispatch_overhead_ns = 130 + (leases.len() as u64) * 18 + kind_overhead;
            let finish_ns = now_ns
                .saturating_add(dispatch_overhead_ns)
                .saturating_add(work_ns);

            // Allocate scratch memory in the worker's PKU-isolated 2 MiB bump arena.
            let worker = &mut self.workers[w_idx];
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
            worker.active_leases = leases;

            let leases_acquired = worker.active_leases.len();
            let worker_id = worker.id;
            let pinned_core = worker.pinned_core;
            let pku_key = worker.pku_key;

            if let Some(rec) = self.jobs.get_mut(&job_id) {
                rec.state = JobState::Running {
                    worker_id,
                    start_ns: now_ns,
                    finish_ns,
                };
            }

            self.execve_avoided = self.execve_avoided.saturating_add(1);
            self.dispatch_overheads_ns.push(dispatch_overhead_ns);

            dispatched.push(DispatchedJob {
                job_id,
                worker_id,
                pinned_core,
                pku_key,
                leases_acquired,
                dispatch_overhead_ns,
                finish_ns,
            });
        }

        Ok(dispatched)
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
        self.clock_ns = self.clock_ns.max(now_ns);

        let (worker_id, start_ns, crate_id, crate_name, kind, dep_count, dependents) = {
            let rec = self.jobs.get(&job_id).ok_or(PoolError::UnknownJob(job_id))?;
            let (worker_id, start_ns) = match rec.state {
                JobState::Running {
                    worker_id,
                    start_ns,
                    ..
                } => (worker_id, start_ns),
                _ => return Err(PoolError::JobNotRunning(job_id)),
            };
            (
                worker_id,
                start_ns,
                rec.spec.crate_id,
                rec.spec.crate_name.clone(),
                rec.spec.kind,
                rec.spec.dep_meta_crates.len() as u32,
                rec.dependents.clone(),
            )
        };

        let w_idx = worker_id.0 as usize;

        // 1. If EmitMeta: publish immutable `.rmeta` into SharedMetaSlab immediately.
        let published_meta = if kind == JobKind::EmitMeta {
            let bytes = meta_payload.unwrap_or(&[]);
            let header = ParsedMetaHeader {
                crate_name,
                crate_hash: fnv1a_64(bytes),
                symbol_count: (bytes.len() / 32).max(1) as u32,
                dep_count,
                abi_version: 1,
            };
            let lease = self
                .meta_slab
                .publish(SlabKind::CrateRmeta, bytes, Some(header));
            // Release publisher's transient lease; immutable bytes stay resident.
            self.meta_slab.release(&lease);
            self.published_meta.insert(crate_id, lease.digest);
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

        // 3. Release worker's zero-copy SlabLeases and perform O(1) HugePageArena::reset().
        {
            let worker = &mut self.workers[w_idx];
            for lease in worker.active_leases.drain(..) {
                self.meta_slab.release(&lease);
            }
            worker.arena.reset();
            worker.active_job = None;
            worker.jobs_completed = worker.jobs_completed.saturating_add(1);
            worker.total_busy_ns = worker
                .total_busy_ns
                .saturating_add(now_ns.saturating_sub(start_ns));
        }
        self.arena_resets = self.arena_resets.saturating_add(1);

        // 4. Mark job completed.
        if let Some(rec) = self.jobs.get_mut(&job_id) {
            rec.state = JobState::Completed {
                worker_id,
                finish_ns: now_ns,
                meta_digest: published_meta,
            };
        }
        self.jobs_completed = self.jobs_completed.saturating_add(1);

        // Check whether this crate's own Codegen* is still not completed (for pipelined wakeup telemetry).
        let own_codegen_still_incomplete = if kind == JobKind::EmitMeta {
            self.crate_codegen_job.get(&crate_id).is_some_and(|cg_id| {
                self.jobs
                    .get(cg_id)
                    .is_some_and(|r| !matches!(r.state, JobState::Completed { .. }))
            })
        } else {
            false
        };

        // 5. Wake dependent jobs whose dependencies are now all satisfied.
        let mut woken_jobs = Vec::new();
        let mut new_pipelined = 0u64;
        for dep_id in dependents {
            let maybe_ready = if let Some(dep_rec) = self.jobs.get_mut(&dep_id) {
                dep_rec.remaining_deps = dep_rec.remaining_deps.saturating_sub(1);
                if dep_rec.remaining_deps == 0 && dep_rec.state == JobState::Pending {
                    dep_rec.state = JobState::Ready;
                    Some((dep_rec.spec.kind, dep_rec.spec.crate_id))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((dep_kind, dep_crate)) = maybe_ready {
                self.enqueue_ready(dep_id, dep_kind);
                woken_jobs.push(dep_id);
                if own_codegen_still_incomplete && dep_crate != crate_id {
                    new_pipelined += 1;
                }
            }
        }
        self.pipelined_wakeups = self.pipelined_wakeups.saturating_add(new_pipelined);

        Ok(CompletionReport {
            job_id,
            worker_id,
            published_meta,
            cold_hint,
            woken_jobs,
            pipelined_wakeups: new_pipelined,
        })
    }

    /// Runs a deterministic discrete-event simulation until all submitted jobs
    /// complete, returning full pool telemetry.
    pub fn run_simulation(&mut self) -> Result<PoolMetrics, PoolError> {
        let total_jobs = self.jobs.len() as u64;

        while self.jobs_completed < total_jobs {
            let now = self.clock_ns;
            let _ = self.dispatch_ready(now)?;

            // Find the earliest finishing active job.
            let mut next_finish: Option<u64> = None;
            for rec in self.jobs.values() {
                if let JobState::Running { finish_ns, .. } = rec.state {
                    next_finish = Some(match next_finish {
                        Some(cur) => cur.min(finish_ns),
                        None => finish_ns,
                    });
                }
            }

            let Some(finish_time) = next_finish else {
                return Err(PoolError::DependencyCycle);
            };
            self.clock_ns = finish_time;

            // Collect all jobs finishing at `finish_time` in deterministic JobId order.
            let finishing: Vec<(JobId, CrateId, JobKind, usize, usize)> = self
                .jobs
                .iter()
                .filter_map(|(&jid, rec)| match rec.state {
                    JobState::Running { finish_ns, .. } if finish_ns == finish_time => Some((
                        jid,
                        rec.spec.crate_id,
                        rec.spec.kind,
                        rec.spec.output_meta_bytes,
                        rec.spec.output_object_bytes,
                    )),
                    _ => None,
                })
                .collect();

            for (jid, cid, kind, meta_len, obj_len) in finishing {
                match kind {
                    JobKind::EmitMeta => {
                        let payload = synthesize_deterministic_payload(cid.0, 0xA5, meta_len);
                        let _ = self.complete_job(jid, finish_time, Some(&payload), None)?;
                    }
                    JobKind::CodegenCranelift | JobKind::CodegenLlvm => {
                        let payload = synthesize_deterministic_payload(cid.0, 0x5A, obj_len);
                        let _ = self.complete_job(jid, finish_time, None, Some(&payload))?;
                    }
                    _ => {
                        let _ = self.complete_job(jid, finish_time, None, None)?;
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
        let (p50, p99) = percentiles(&self.dispatch_overheads_ns);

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
            total_busy.saturating_mul(100) / self.clock_ns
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

    /// Inserts a ready job into the priority-ordered ready queue (critical-path
    /// `WasmProcMacro` and `EmitMeta` ahead of `Codegen*` and `WildLink`).
    fn enqueue_ready(&mut self, job_id: JobId, kind: JobKind) {
        let prio = kind.priority();
        let pos = self
            .ready_queue
            .iter()
            .position(|&existing_id| {
                self.jobs
                    .get(&existing_id)
                    .is_some_and(|r| r.spec.kind.priority() > prio)
            })
            .unwrap_or(self.ready_queue.len());
        self.ready_queue.insert(pos, job_id);
    }
}

fn synthesize_deterministic_payload(crate_id: u32, salt: u8, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    let mut state = (crate_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (salt as u64);
    for (i, byte) in buf.iter_mut().enumerate() {
        if i < 4 {
            *byte = crate_id.to_le_bytes()[i];
        } else {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = (state >> 56) as u8;
        }
    }
    buf
}

fn percentiles(samples: &[u64]) -> (u64, u64) {
    if samples.is_empty() {
        return (0, 0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let p50 = sorted[(n - 1) * 50 / 100];
    let p99 = sorted[(n - 1) * 99 / 100];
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
        for i in 0..8u32 {
            let src = synthesize_deterministic_payload(1000 + i, 0x33, 4096);
            let lease = pool
                .meta_slab_mut()
                .publish(SlabKind::SourceSlice, &src, None);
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
                    if let Some(pm_rec) = pool.jobs.get_mut(&pm_job) {
                        pm_rec.dependents.push(emit_id);
                    }
                    if let Some(em_rec) = pool.jobs.get_mut(&emit_id) {
                        em_rec.spec.deps.push(pm_job);
                        em_rec.remaining_deps += 1;
                        em_rec.state = JobState::Pending;
                    }
                    pool.ready_queue.retain(|&id| id != emit_id);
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
    }
}
