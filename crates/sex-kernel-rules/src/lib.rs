// SPDX-License-Identifier: GPL-3.0-only
//! The kernel's pure state machines: who owns a task, what an endpoint or inbox holds,
//! which queue entry runs next, what a page fault transaction may do.
//!
//! Nothing here touches hardware, takes a kernel lock or knows a kernel type: plain
//! data and atomics over `core`. The kernel (`kernel/src`) links this crate and keeps
//! the mechanism that needs the machine (page tables, context switches, interrupts);
//! host tests in `tests/` include these files directly and run them without one.
#![cfg_attr(not(test), no_std)]

pub mod advisory;
pub mod boot_fb_inventory;
pub mod boot_frame_reservations;
pub mod console_font;
pub mod device_irq_rules;
pub mod fault_transaction;
pub mod ipc_ring;
pub mod ipc_v2;
pub mod paging_state;
pub mod pku_callgate_model;
pub mod scheduler_deadline;
pub mod scheduler_queue;
pub mod self_wait;
pub mod task_ownership;
pub mod tsc_deadline_rules;
pub mod va_allocator;
pub mod views_rules;
pub mod world_leaf;
