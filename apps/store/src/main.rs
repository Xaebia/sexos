// SPDX-License-Identifier: GPL-3.0-only
//! Patchwork (`sexshop` / `apps/store`) binary entry point.
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_std)]
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_main)]

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod guest;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub use guest::_start;

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
fn main() {
    let state = store_lib::store_flow::OperationUiState::Idle;
    println!("store (Patchwork): {}", state.banner());
}
