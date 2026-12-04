// SPDX-License-Identifier: GPL-3.0-only
//! SexOS High-Performance Microkernel IPC & Scheduling Primitives (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, pure integer math):
//! - Direct-switch synchronous IPC fast-path (`direct_switch_ipc`)
//! - Batched async `io_uring`-class IPC rings (`io_uring_ipc_ring`)
//! - Heterogeneous P-core / E-core energy-aware scheduler (`pe_core_scheduler`)
//! - Per-core slab & generation-tagged capability cache (`per_core_slab_cap`)
//! - Adaptive poll-mode & scatter-gather DMA controller (`adaptive_poll_dma`)
//! - Zero-copy page-flipping pipe & ring splice (`zc_pipe_splice`)
//! - Coalesced IPI TLB shootdown & PCID/ASID lazy-flush manager (`tlb_shootdown_batch`)
//! - Hard real-time budget enforcer & priority inheritance (`rt_deadline_guard`)

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod adaptive_poll_dma;
pub mod capability_membrane;
pub mod direct_switch_ipc;
pub mod io_uring_ipc_ring;
pub mod pe_core_scheduler;
pub mod per_core_slab_cap;
pub mod rt_deadline_guard;
pub mod tlb_shootdown_batch;
pub mod zc_pipe_splice;
