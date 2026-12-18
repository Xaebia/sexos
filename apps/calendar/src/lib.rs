// SPDX-License-Identifier: GPL-3.0-only
//! Dreamroot Calendar sync, RFC 5545 parsing, and conflict resolution library.
#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod caldav_sync;
pub mod dav;
