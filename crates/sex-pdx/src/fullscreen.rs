// SPDX-License-Identifier: GPL-3.0-only
//! OS-level borderless fullscreen protocol between programs, SilkShell, and SexDisplay.
//!
//! A program sends [`OP_REQUEST`] to `SLOT_SHELL` with:
//! - `arg0`: its window `surface_id`
//! - `arg1`: [`ENTER`] (1) to enter true edge-to-edge borderless fullscreen (hiding both
//!   window chrome and SilkBar) or [`EXIT`] (0) to restore normal framed geometry.
//! - `arg2`: reserved (0).
//!
//! Shell verifies surface ownership, updates `FRAME_FLAG_FULLSCREEN`, sends `0xEC` with
//! `(0, 0, desktop_w, desktop_h)` (or restores saved normal bounds), sends
//! `OP_SURFACE_TAB_INFO` with `SURFACE_CHROME_FULLSCREEN` (bit 6), and delivers a matching
//! `Event::Resize` to the program.

/// PDX opcode for requesting borderless fullscreen entry/exit from SilkShell.
/// Reserved at `0x10C` (distinct from `file_chooser::OP_PICKER_SHOW = 0x1A0`).
pub const OP_REQUEST: u64 = 0x10C;

/// `arg1` value to leave fullscreen and restore framed window geometry.
pub const EXIT: u64 = 0;

/// `arg1` value to enter edge-to-edge borderless fullscreen (no titlebar, no SilkBar).
pub const ENTER: u64 = 1;

/// `chrome_flags` bit (packed in `OP_SURFACE_TAB_INFO` `arg2` bits 8..15) marking a
/// surface as borderless fullscreen on SexDisplay.
pub const SURFACE_CHROME_FULLSCREEN: u8 = 1 << 6;

/// Encode the `arg1` mode word.
#[inline]
pub const fn mode_word(on: bool) -> u64 {
    if on { ENTER } else { EXIT }
}

/// Decode the `arg1` mode word (`None` for invalid values).
#[inline]
pub const fn decode_mode(word: u64) -> Option<bool> {
    match word {
        EXIT => Some(false),
        ENTER => Some(true),
        _ => None,
    }
}
