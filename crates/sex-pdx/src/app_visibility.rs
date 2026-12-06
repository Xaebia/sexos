// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Shell tells a program when the person can no longer see its window, and when they can
//! again, so it can pause network, playback and drawing while hidden (`sex_app::Event::
//! Hidden` / `Shown`). One `OP_HID_EVENT` (0x202) word of class [`CLASS`], sent only on
//! a change; a new window starts shown.
//!
//! Hidden means: minimised (or parked), on a workspace the person switched away from,
//! behind another tab of its frame, covered by a full-screen (zoomed) window that has
//! the focus, or the screen is locked.

/// The `OP_HID_EVENT` class of a visibility word.
pub const CLASS: u64 = 8;

/// Why a window is hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Why {
    Minimized = 1,
    /// On another workspace than the one shown.
    Workspace = 2,
    /// Behind another tab of its frame.
    Tab = 3,
    /// Covered by a full-screen window.
    Covered = 4,
    /// The lock screen is up.
    Locked = 5,
}

impl Why {
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v { 1 => Self::Minimized, 2 => Self::Workspace, 3 => Self::Tab, 4 => Self::Covered, 5 => Self::Locked, _ => return None })
    }
    pub const fn name(self) -> &'static str {
        match self { Self::Minimized => "minimized", Self::Workspace => "workspace", Self::Tab => "tab", Self::Covered => "covered", Self::Locked => "locked" }
    }
}

const TAG: u64 = 0x5649_5300 << 32; // "VIS\0"
/// The word: shown, or hidden and why.
pub const fn wire(hidden: Option<Why>) -> u64 {
    TAG | match hidden { None => 0, Some(w) => w as u64 }
}
/// `Some(None)` shown, `Some(Some(why))` hidden, None when the message is not one.
pub fn decode(word: u64, reserved: u64, class: u64) -> Option<Option<Why>> {
    if class != CLASS || reserved != 0 || word & !0xFF != TAG { return None; }
    match word & 0xFF { 0 => Some(None), v => Why::from_u8(v as u8).map(Some) }
}
