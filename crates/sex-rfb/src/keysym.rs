// SPDX-License-Identifier: GPL-3.0-only
//! SexOS keys to X11 keysyms, which RFB's KeyEvent carries. A SexOS key is a keyboard
//! code (PS/2 set 1, or Input's normalized code for the extended keys) and the
//! character the person's layout typed with it, if any.

pub const BACKSPACE: u32 = 0xFF08;
pub const TAB: u32 = 0xFF09;
pub const RETURN: u32 = 0xFF0D;
pub const ESCAPE: u32 = 0xFF1B;
pub const HOME: u32 = 0xFF50;
pub const LEFT: u32 = 0xFF51;
pub const UP: u32 = 0xFF52;
pub const RIGHT: u32 = 0xFF53;
pub const DOWN: u32 = 0xFF54;
pub const PAGE_UP: u32 = 0xFF55;
pub const PAGE_DOWN: u32 = 0xFF56;
pub const END: u32 = 0xFF57;
pub const INSERT: u32 = 0xFF63;
pub const F1: u32 = 0xFFBE;
pub const SHIFT_L: u32 = 0xFFE1;
pub const CONTROL_L: u32 = 0xFFE3;
pub const DELETE: u32 = 0xFFFF;

/// O(1) branchless lookup table for non-character keys (`0` = unmapped).
const SPECIAL_LUT: [u32; 256] = {
    let mut t = [0u32; 256];
    t[0x01] = ESCAPE;
    t[0x0E] = BACKSPACE;
    t[0x0F] = TAB;
    t[0x1C] = RETURN;
    let mut c = 0x3B;
    while c <= 0x44 {
        t[c] = F1 + (c - 0x3B) as u32;
        c += 1;
    }
    t[0x57] = F1 + 10;
    t[0x58] = F1 + 11;
    t[0x4B] = LEFT;
    t[0x69] = LEFT;
    t[0x4D] = RIGHT;
    t[0x6A] = RIGHT;
    t[0x48] = UP;
    t[0x67] = UP;
    t[0x50] = DOWN;
    t[0x6C] = DOWN;
    t[0x47] = HOME;
    t[0x66] = HOME;
    t[0x4F] = END;
    t[0x6B] = END;
    t[0x49] = PAGE_UP;
    t[0x68] = PAGE_UP;
    t[0x51] = PAGE_DOWN;
    t[0x6D] = PAGE_DOWN;
    t[0x52] = INSERT;
    t[0x6E] = INSERT;
    t[0x53] = DELETE;
    t[0x6F] = DELETE;
    t
};

/// The keysym for a key that types no character, from its code.
#[inline]
pub fn special(code: u8) -> Option<u32> {
    let v = SPECIAL_LUT[code as usize];
    if v == 0 {
        None
    } else {
        Some(v)
    }
}

/// The keysym for a character: Latin-1 is its own keysym, the rest of Unicode is
/// `0x0100_0000 + code point`; control characters have none.
#[inline]
pub fn from_char(c: char) -> Option<u32> {
    let cp = c as u32;
    match cp {
        0x20..=0x7E | 0xA0..=0xFF => Some(cp),
        0..=0x1F | 0x7F..=0x9F => None,
        _ => Some(0x0100_0000 + cp),
    }
}

/// The keysym for a key: the special keys by code first (Enter types `\n` but is
/// Return), then the character it typed.
#[inline]
pub fn from_key(code: u8, typed: Option<char>) -> Option<u32> {
    special(code).or_else(|| typed.and_then(from_char))
}
