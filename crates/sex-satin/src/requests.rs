// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Shaders that ask their program for things: read a piece of a file, write a log line,
//! wake a thread. Vulkan has no way to do this; there a shader leaves notes in a buffer
//! that the program may look at after the fact.
//!
//! The requests go through a ring in memory the CPU and the GPU both reach
//! (`crates/sex-bobbin/shaders/requests.glsl` is the shader's half). The program serves
//! them on its own thread with its own rights, so a shader can ask for nothing the program
//! could not do itself. [`Ring::serve`] trusts nothing in the ring: a slot is copied once
//! and only the copy is used, places a shader took and never filled are skipped once the
//! dispatch is over, and answers go only into buffers the program named.

use core::sync::atomic::{fence, Ordering};

use crate::device::{Buffer, Device, Error, Queue};

const MAGIC: u32 = u32::from_le_bytes(*b"SREQ");
const VERSION: u32 = 1;
const HEADER_WORDS: usize = 64;
const SLOT_WORDS: usize = 16;
const HEAD: u64 = 64;
const DROPPED: u64 = 68;
const TAIL: u64 = 128;

/// What a shader can ask for.
pub const LOG: u32 = 1;
/// `args`: file, offset low, offset high, bytes. The program names its files by number.
pub const READ: u32 = 2;
pub const WAKE: u32 = 3;

/// The status word of an answer. 0 is "not yet".
pub const DONE: u32 = 1;
pub const REFUSED: u32 = 2;
pub const FAILED: u32 = 3;

/// One request, copied out of the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub ticket: u32,
    pub op: u32,
    pub flags: u32,
    pub args: [u32; 6],
    /// Where the shader wants a status word and what follows it, or 0.
    pub result: u64,
}

pub struct Ring {
    pub buffer: Buffer,
    slots: u32,
    next: u32,
    /// Places taken and never filled.
    pub skipped: u32,
}

impl Ring {
    /// A ring for at most `slots` requests at a time (rounded up to a power of two). A
    /// dispatch that asks for more loses the rest, and [`Ring::dropped`] counts them.
    pub fn new<Q: Queue>(dev: &mut Device<Q>, slots: u32) -> Result<Ring, Error> {
        let slots = slots.clamp(2, 1 << 20).next_power_of_two();
        let words = HEADER_WORDS + slots as usize * SLOT_WORDS;
        let buffer = dev.create_buffer(words as u64 * 4)?;
        let mut init = alloc::vec![0u32; words];
        init[..3].copy_from_slice(&[MAGIC, VERSION, slots]);
        dev.write(&buffer, 0, &init)?;
        Ok(Ring { buffer, slots, next: 0, skipped: 0 })
    }

    /// Requests lost to a full ring so far.
    pub fn dropped(&self, q: &mut dyn Queue) -> u32 {
        word(q, self.buffer.va + DROPPED)
    }

    /// Hands `each` every request that is ready, in order, and returns how many. Pass
    /// `finished` once the dispatches that use the ring are over: only then can a place
    /// that is still empty be given up on.
    pub fn serve(&mut self, q: &mut dyn Queue, finished: bool, each: &mut dyn FnMut(&mut dyn Queue, &Request)) -> usize {
        let mut served = 0;
        // Empty places in a row. Every filled one lies within a ring's length.
        let mut empty = 0;
        // A shader that keeps asking must not keep the caller here for ever.
        while served < self.slots as usize {
            let at = self.buffer.va + (HEADER_WORDS as u64 + u64::from(self.next & (self.slots - 1)) * SLOT_WORDS as u64) * 4;
            let ready = word(q, at) == self.next.wrapping_add(1);
            // The slot's words were written before its sequence.
            fence(Ordering::Acquire);
            if !ready {
                if !finished {
                    break;
                }
                let head = word(q, self.buffer.va + HEAD);
                if self.next == head {
                    break;
                }
                let gone = if empty == self.slots { head.wrapping_sub(self.next) } else { 1 };
                empty += 1;
                self.skipped = self.skipped.wrapping_add(gone);
                self.advance(q, gone);
                continue;
            }
            empty = 0;
            let mut s = [0u32; SLOT_WORDS];
            q.read(at, &mut s);
            let r = Request {
                ticket: self.next,
                op: s[1],
                flags: s[2],
                args: [s[4], s[5], s[6], s[7], s[8], s[9]],
                result: u64::from(s[10]) | u64::from(s[11]) << 32,
            };
            // The copy is ours: shaders may fill the place again.
            self.advance(q, 1);
            each(q, &r);
            served += 1;
        }
        served
    }

    fn advance(&mut self, q: &mut dyn Queue, by: u32) {
        self.next = self.next.wrapping_add(by);
        fence(Ordering::Release);
        q.write(self.buffer.va + TAIL, &[self.next]);
    }
}

/// Writes an answer where the request wants it: `words`, then the status in front of them.
/// Returns false, writing nothing, unless all of it lies in one of `allowed`.
pub fn answer(q: &mut dyn Queue, r: &Request, status: u32, words: &[u32], allowed: &[Buffer]) -> bool {
    let bytes = 4 + words.len() as u64 * 4;
    let inside = |b: &Buffer| r.result >= b.va && r.result - b.va <= b.bytes && bytes <= b.bytes - (r.result - b.va);
    if r.result % 4 != 0 || !allowed.iter().any(inside) {
        return false;
    }
    if !words.is_empty() {
        q.write(r.result + 4, words);
    }
    fence(Ordering::Release);
    q.write(r.result, &[status]);
    true
}

fn word(q: &mut dyn Queue, va: u64) -> u32 {
    let mut w = [0u32];
    q.read(va, &mut w);
    w[0]
}
