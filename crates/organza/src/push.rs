// SPDX-License-Identifier: GPL-3.0-only
//! A pushbuffer: GPFIFO method headers and their data words.

/// Volta+ host (`clc56f.h`): SEC_OP in bits 31:29.
const SEC_OP_INC_METHOD: u32 = 1;
/// Most data words one header may carry (`METHOD_COUNT` is 13 bits).
pub const MAX_COUNT: usize = 0x1fff;
/// Subchannels are 3 bits.
pub const MAX_SUBCHANNEL: u32 = 7;

/// One incrementing-method header: `count` data words go to `method`,
/// `method + 4`, ... on `subchannel`.
pub const fn inc_header(subchannel: u32, method: u32, count: u32) -> u32 {
    SEC_OP_INC_METHOD << 29 | count << 16 | subchannel << 13 | method >> 2
}

/// Writes words into a caller-owned buffer. Overflow is sticky: once a write
/// did not fit, [`Push::overflowed`] stays true and nothing more is written,
/// so a caller checks once at the end instead of after every call.
pub struct Push<'a> {
    buf: &'a mut [u32],
    len: usize,
    overflow: bool,
}

impl<'a> Push<'a> {
    pub fn new(buf: &'a mut [u32]) -> Self { Self { buf, len: 0, overflow: false } }

    /// Words written so far.
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn bytes(&self) -> usize { self.len * 4 }
    pub fn overflowed(&self) -> bool { self.overflow }
    pub fn words(&self) -> &[u32] { &self.buf[..self.len] }
    pub fn clear(&mut self) { self.len = 0; self.overflow = false; }

    /// `data` to consecutive methods from `method` on `subchannel`.
    pub fn mthd(&mut self, subchannel: u32, method: u32, data: &[u32]) {
        debug_assert!(subchannel <= MAX_SUBCHANNEL && method % 4 == 0 && method < 0x8000);
        debug_assert!(!data.is_empty() && data.len() <= MAX_COUNT);
        if self.overflow || self.len + 1 + data.len() > self.buf.len() {
            self.overflow = true;
            return;
        }
        self.buf[self.len] = inc_header(subchannel, method, data.len() as u32);
        self.buf[self.len + 1..self.len + 1 + data.len()].copy_from_slice(data);
        self.len += 1 + data.len();
    }
}
