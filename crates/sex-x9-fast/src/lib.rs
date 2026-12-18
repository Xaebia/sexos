// SPDX-License-Identifier: GPL-3.0-only
//! Non-POSIX fast-path `x9` (`SXP9`) zero-copy SHM ring, PKU domain handoff,
//! and generation-cached session dispatcher for SexOS.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod pku_handoff;
pub mod pq_cap;
pub mod ring;
pub mod session;
pub mod tether_screen;
