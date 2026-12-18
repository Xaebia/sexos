// SPDX-License-Identifier: GPL-3.0-only
//! Finite Unicode hex code-point entry (Ctrl+Shift+U, up to 6 hex digits, Enter/Space
//! to commit, Backspace to edit, Esc to cancel). Ported from `servers/quil/src/unicode_input.rs`
//! so `apps/quil` has full feature parity before the legacy BOOT Quil server is retired.
use alloc::string::String;
use quil_core::keymap::{Named, Press, K};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Input {
    active: bool,
    value: u32,
    digits: u8,
    invalid: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    Pending,
    Cancelled,
    Commit { bytes: [u8; 4], len: usize },
    Refused,
}

fn is_text_scalar(v: u32) -> bool {
    char::from_u32(v).is_some_and(|c| !c.is_control() || matches!(c, '\t' | '\n' | '\r'))
}

impl Input {
    pub const fn new() -> Self {
        Self { active: false, value: 0, digits: 0, invalid: false }
    }

    pub const fn active(&self) -> bool {
        self.active
    }

    pub fn clear(&mut self) {
        *self = Self::new();
    }

    pub fn begin(&mut self) {
        self.clear();
        self.active = true;
    }

    pub fn key(&mut self, p: Press) -> Action {
        if !self.active {
            return Action::Cancelled;
        }
        match p.k {
            K::Named(Named::Esc) => {
                self.clear();
                Action::Cancelled
            }
            K::Named(Named::Backspace) => {
                if self.digits != 0 {
                    self.value >>= 4;
                    self.digits -= 1;
                }
                self.invalid = false;
                Action::Pending
            }
            K::Named(Named::Enter) | K::Char(' ') if !p.ctrl && !p.alt => {
                if self.invalid || self.digits == 0 || !is_text_scalar(self.value) {
                    self.invalid = true;
                    return Action::Refused;
                }
                let Some(ch) = char::from_u32(self.value) else {
                    self.invalid = true;
                    return Action::Refused;
                };
                let mut bytes = [0u8; 4];
                let len = ch.encode_utf8(&mut bytes).len();
                self.clear();
                Action::Commit { bytes, len }
            }
            K::Char(c) if !p.ctrl && !p.alt => {
                if let Some(digit) = c.to_digit(16) {
                    if self.digits == 6 {
                        self.invalid = true;
                        return Action::Refused;
                    }
                    self.value = (self.value << 4) | digit;
                    self.digits += 1;
                    self.invalid = false;
                }
                Action::Pending
            }
            _ => Action::Pending,
        }
    }

    pub fn prompt(&self) -> String {
        let mut out = String::from("Unicode U+");
        for digit in (0..self.digits).rev() {
            let nibble = ((self.value >> (digit as u32 * 4)) & 15) as usize;
            out.push(b"0123456789ABCDEF"[nibble] as char);
        }
        if self.invalid {
            out.push_str(" invalid | Backspace / Esc");
        } else {
            out.push_str("_ | Enter / Esc");
        }
        out
    }
}
