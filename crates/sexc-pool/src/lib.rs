// SPDX-License-Identifier: GPL-3.0-only
//! SexOS Resident SASOS Compiler Worker Pool (`sexc-pool`).
//!
//! Eliminates POSIX `fork`/`execve`/page-table teardown and per-process `.rmeta`
//! deserialization by keeping one resident compiler image in `GLOBAL_VAS`:
//!
//! - [`arena::HugePageArena`]: Per-worker PKU-isolated 2 MiB huge-page bump
//!   allocator with O(1) `reset()` between crate compiles and explicit Denim
//!   cold-object hints (`cold_completed_ranges()`) for completed `.rcgu.o`
//!   buffers.
//! - [`meta_slab::SharedMetaSlab`]: Content-addressed (FNV-1a + SHA-256)
//!   immutable read-only `GLOBAL_VAS` slab for pre-parsed crate metadata
//!   headers, symbol tables, and source slices, handed out via zero-copy
//!   [`meta_slab::SlabLease`] handles.
//! - [`pool::CompilerPool`]: Resident PKU-isolated worker pool pinned to
//!   physical P-cores (reserving dedicated I/O & UI cores) with pipelined
//!   `EmitMeta` -> `Codegen*` -> `WildLink` DAG dispatch and deterministic
//!   build simulation.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod arena;
pub mod meta_slab;
pub mod pool;

pub use arena::{
    ArenaAllocation, ArenaConfig, ArenaError, ArenaStats, ColdObjectTag, ColdRange, HugePageArena,
    DEFAULT_ALIGN, HUGE_PAGE_SIZE, PAGE_SIZE,
};
pub use meta_slab::{
    fnv1a_64, sha256, ContentDigest, ParsedMetaHeader, SharedMetaSlab, SlabKind, SlabLease,
    SlabStats,
};
pub use pool::{
    CompileJob, CompilerPool, CompletionReport, CrateId, CratePipelineSpec, DispatchedJob, JobId,
    JobKind, JobState, PoolConfig, PoolError, PoolMetrics, ResidentWorker, WorkerId,
};
