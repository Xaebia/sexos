// SPDX-License-Identifier: GPL-3.0-only
//! Host-testable Kaleidoscope reader modules (compiled with `--no-default-features`).
#![no_std]
extern crate alloc;

pub mod html_text;
pub mod regex;
pub mod script;
