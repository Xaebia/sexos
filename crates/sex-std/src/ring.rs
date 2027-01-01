// SPDX-License-Identifier: GPL-3.0-only
//! Contiguous-slice ring buffers and amortized-O(1) tail windows for pipes,
//! socketpairs, stream inboxes, console output, and process pump buffers.
//!
//! Replaces byte-at-a-time iterator copies and O(N) `Vec::drain(..n)` front
//! shifts with bulk `copy_from_slice` over `VecDeque::as_slices()` and O(1)
//! head-pointer advances.
use std::collections::VecDeque;

/// A byte FIFO backed by a ring buffer with bulk slice reads, peeks, writes,
/// and O(1) front discards (no `Vec::drain` shifts, no per-byte loops).
#[derive(Debug, Default)]
pub struct ByteRing {
    buf: VecDeque<u8>,
}

impl ByteRing {
    #[inline]
    pub const fn new() -> Self {
        Self { buf: VecDeque::new() }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self { buf: VecDeque::with_capacity(cap) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Replaces the entire contents with `data` without copying its bytes.
    #[inline]
    pub fn replace_with(&mut self, data: Vec<u8>) {
        self.buf = VecDeque::from(data);
    }

    /// Appends all bytes of `data` using bulk slice copies.
    #[inline]
    pub fn write_slice(&mut self, data: &[u8]) {
        if !data.is_empty() {
            self.buf.extend(data);
        }
    }

    /// Appends as many bytes of `data` as fit under `cap`, returning the count written.
    #[inline]
    pub fn write_bounded(&mut self, data: &[u8], cap: usize) -> usize {
        let n = data.len().min(cap.saturating_sub(self.buf.len()));
        if n > 0 {
            self.buf.extend(&data[..n]);
        }
        n
    }

    /// Copies up to `out.len()` bytes starting at offset `skip` into `out`
    /// without removing them, using at most two `memcpy` calls.
    #[inline]
    pub fn peek_at(&self, skip: usize, out: &mut [u8]) -> usize {
        let avail = self.buf.len().saturating_sub(skip);
        let n = out.len().min(avail);
        if n == 0 {
            return 0;
        }
        let (a, b) = self.buf.as_slices();
        if skip < a.len() {
            let a_rem = &a[skip..];
            let first = n.min(a_rem.len());
            out[..first].copy_from_slice(&a_rem[..first]);
            if n > first {
                out[first..n].copy_from_slice(&b[..n - first]);
            }
        } else {
            let b_off = skip - a.len();
            out[..n].copy_from_slice(&b[b_off..b_off + n]);
        }
        n
    }

    /// Removes up to `n` bytes from the front in O(1) without shifting the tail.
    #[inline]
    pub fn discard(&mut self, n: usize) {
        let n = n.min(self.buf.len());
        if n == 0 {
            return;
        }
        if n == self.buf.len() {
            // Reset head to 0 so subsequent writes stay contiguous.
            self.buf.clear();
        } else {
            self.buf.drain(..n);
        }
    }

    /// Reads up to `out.len()` bytes into `out` using bulk copies and removes them.
    #[inline]
    pub fn read_into(&mut self, out: &mut [u8]) -> usize {
        let n = self.peek_at(0, out);
        self.discard(n);
        n
    }

    /// The contiguous slice at the front of the ring (non-empty whenever `!self.is_empty()`).
    #[inline]
    pub fn front_slice(&self) -> &[u8] {
        let (a, b) = self.buf.as_slices();
        if !a.is_empty() { a } else { b }
    }
}

/// A contiguous tail window of bytes (for console text) that keeps whole lines
/// within `cap` bytes without O(cap) `Vec::drain` shifts on every write.
#[derive(Debug, Default)]
pub struct TextWindow {
    buf: Vec<u8>,
    head: usize,
}

impl TextWindow {
    #[inline]
    pub const fn new() -> Self {
        Self { buf: Vec::new(), head: 0 }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[self.head..]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len() - self.head
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head == self.buf.len()
    }

    #[inline]
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn pop(&mut self) -> Option<u8> {
        if self.buf.len() > self.head {
            self.buf.pop()
        } else {
            None
        }
    }

    /// Drains and returns all active bytes, resetting the window to empty.
    pub fn take_all(&mut self) -> Vec<u8> {
        if self.head == 0 {
            core::mem::take(&mut self.buf)
        } else {
            let out = self.buf[self.head..].to_vec();
            self.buf.clear();
            self.head = 0;
            out
        }
    }

    /// Trims the front to at most `cap` bytes (advancing past the next `\n` to
    /// keep whole lines, matching `Console::show`), compacting only once dead
    /// prefix bytes reach `cap` for amortized O(1) cost per byte.
    pub fn trim_to_cap(&mut self, cap: usize) {
        let active = self.buf.len() - self.head;
        if active > cap {
            let cut = active - cap;
            let tail = &self.buf[self.head + cut..];
            let advance = tail.iter().position(|&b| b == b'\n').map_or(cut, |p| cut + p + 1);
            self.head += advance;
        }
        if self.head > 0 && (self.head >= cap.max(1) || self.head == self.buf.len()) {
            let rem = self.buf.len() - self.head;
            if rem > 0 {
                self.buf.copy_within(self.head.., 0);
            }
            self.buf.truncate(rem);
            self.head = 0;
        }
    }
}
