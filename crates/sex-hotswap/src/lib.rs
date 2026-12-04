// SPDX-License-Identifier: GPL-3.0-only
//! SexOS Zero-Reboot Live Hotswap Engine (`SXSX` v1 server state capsules,
//! `SXKC` v1 live microkernel state capsules, SMP handoff planner, shadow canary
//! soak/rollback engine, IOMMU DMAR lease preservation, and multi-server
//! dependency-ordered quiesce/drain/hydrate/rollback coordinator).

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod iommu_dma_preserve;
pub mod kernel_handoff_plan;
pub mod live_filter_graft;
pub mod per_app_virtual_view;
pub mod quiesce_coordinator;
pub mod shadow_ab_driver;
pub mod shadow_canary;
pub mod sxkc_kernel_capsule;
pub mod sxsx_capsule;
pub mod time_travel_snapshot;
pub mod x9_server_migrate;
