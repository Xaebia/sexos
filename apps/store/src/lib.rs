// SPDX-License-Identifier: GPL-3.0-only
//! Patchwork (`apps/store` / `sexshop`) host-testable `#![no_std]` core library.
//!
//! Exposes the Dark-Mode Noir renderer (`noir_ui`), SemVer graft/prune dependency
//! planner (`graft_resolver`), verified binary delta patcher (`delta_patch`),
//! SBOM/Collar permission preview UI (`sbom_store_ui`), and the unified signed
//! catalogue + UI rollback coordinator (`store_flow`).
#![no_std]

extern crate alloc;

pub mod delta_patch;
pub mod graft_resolver;
pub mod noir_ui;
pub mod sbom_store_ui;
pub mod store_flow;
