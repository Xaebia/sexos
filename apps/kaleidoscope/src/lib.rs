// SPDX-License-Identifier: GPL-3.0-only
//! Host-testable Kaleidoscope reader modules (compiled with `--no-default-features`).
#![no_std]
extern crate alloc;

pub mod html_text;
pub mod regex;
pub mod script;
pub mod browser_session;
pub mod cinema_bridge;
pub mod local_ai_copilot;
pub mod site_compat_harness;
pub mod x9_bridge;
pub mod soma_synth;
pub mod x9_tab_teleport;
