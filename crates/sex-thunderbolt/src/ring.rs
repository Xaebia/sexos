// SPDX-License-Identifier: GPL-3.0-only
//! NHI DMA rings in raw mode (the driver adds and checks the CRC itself), as the
//! control channel uses them. A descriptor is 16 bytes: the buffer's bus address,
//! then length (11:0), EOF (15:12), SOF (19:16) and flags (31:20), then a time
//! word written as zero. Each slot owns one 256-byte buffer.

use crate::regs::*;
use crate::Nhi;

/// Slots per control ring (Linux uses 10; one always stays empty).
pub const SLOTS: u16 = 10;
pub const DESCRIPTOR_BYTES: u64 = 16;

/// Where ring 0's descriptors and buffers sit in the DMA pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout { pub bus: u64, pub tx_descriptors: u64, pub rx_descriptors: u64, pub tx_buffers: u64, pub rx_buffers: u64, pub end: u64 }
impl Layout {
    /// Ring 0 at the start of a pool whose bus address is `bus`.
    pub const fn control(bus: u64) -> Self {
        let tx_descriptors = 0;
        let rx_descriptors = 256;
        let tx_buffers = 512;
        let rx_buffers = tx_buffers + SLOTS as u64 * FRAME_SIZE as u64;
        Layout { bus, tx_descriptors, rx_descriptors, tx_buffers, rx_buffers, end: rx_buffers + SLOTS as u64 * FRAME_SIZE as u64 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Full, TooLong }

/// One ring. `head` is the next slot the driver fills, `tail` the oldest the
/// controller still owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring { pub hop: u16, pub tx: bool, pub size: u16, pub descriptors: u64, pub buffers: u64, pub bus: u64, pub head: u16, pub tail: u16, pub running: bool }

impl Ring {
    pub fn tx(layout: &Layout, hop: u16) -> Self {
        Ring { hop, tx: true, size: SLOTS, descriptors: layout.tx_descriptors, buffers: layout.tx_buffers, bus: layout.bus, head: 0, tail: 0, running: false }
    }
    pub fn rx(layout: &Layout, hop: u16) -> Self {
        Ring { hop, tx: false, size: SLOTS, descriptors: layout.rx_descriptors, buffers: layout.rx_buffers, bus: layout.bus, head: 0, tail: 0, running: false }
    }
    fn valid(&self) -> bool {
        self.size >= 2 && self.hop <= CAPS_HOPS_MASK as u16 && self.head < self.size && self.tail < self.size
    }
    fn next_slot(&self, slot: u16) -> u16 { ((slot as u32 + 1) % self.size as u32) as u16 }
    fn base(&self) -> u32 { (if self.tx { TX_RING_BASE } else { RX_RING_BASE }) + self.hop as u32 * 16 }
    fn options(&self) -> u32 { (if self.tx { TX_OPTIONS_BASE } else { RX_OPTIONS_BASE }) + self.hop as u32 * 32 }
    fn descriptor(&self, slot: u16) -> u64 { self.descriptors.saturating_add(slot as u64 * DESCRIPTOR_BYTES) }
    fn buffer(&self, slot: u16) -> u64 { self.buffers.saturating_add(slot as u64 * FRAME_SIZE as u64) }
    pub fn full(&self) -> bool { !self.valid() || self.next_slot(self.head) == self.tail }
    pub fn empty(&self) -> bool { !self.valid() || self.head == self.tail }

    fn write_descriptor(&self, n: &mut impl Nhi, slot: u16, length: u32, pdf: u8) -> bool {
        let Some(buf_off) = self.buffers.checked_add(slot as u64 * FRAME_SIZE as u64) else { return false };
        let Some(buf_bus) = self.bus.checked_add(buf_off) else { return false };
        let Some(desc_off) = self.descriptors.checked_add(slot as u64 * DESCRIPTOR_BYTES) else { return false };
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&buf_bus.to_le_bytes());
        let word = (length & 0xfff) | (pdf as u32 & 0xf) << 12 | (pdf as u32 & 0xf) << 16 | DESC_POSTED << 20;
        d[8..12].copy_from_slice(&word.to_le_bytes());
        n.store(desc_off, &d);
        true
    }

    /// The flags/length word of a slot's descriptor.
    fn status(&self, n: &impl Nhi, slot: u16) -> u32 {
        let mut w = [0u8; 4];
        n.load(self.descriptor(slot) + 8, &mut w);
        u32::from_le_bytes(w)
    }

    /// Points the controller at the ring and enables it (Linux `tb_ring_start`,
    /// raw mode, no interrupts: the server polls). RX rings take every frame type
    /// and get all but one slot posted.
    pub fn start(&mut self, n: &mut impl Nhi) {
        self.head = 0;
        self.tail = 0;
        self.running = false;
        if self.size < 2 || self.hop > CAPS_HOPS_MASK as u16 { return; }
        let Some(at) = self.bus.checked_add(self.descriptors) else { return };
        let last = (self.size - 1) as u64;
        if self.descriptors.checked_add(last * DESCRIPTOR_BYTES + DESCRIPTOR_BYTES).is_none()
            || self.buffers.checked_add(last * FRAME_SIZE as u64 + FRAME_SIZE as u64).and_then(|end| self.bus.checked_add(end)).is_none()
        {
            return;
        }
        let zero = [0u8; DESCRIPTOR_BYTES as usize];
        for slot in 0..self.size { n.store(self.descriptor(slot), &zero); }
        let (base, options) = (self.base(), self.options());
        n.write(base, at as u32);
        n.write(base + 4, (at >> 32) as u32);
        if self.tx {
            n.write(base + 12, self.size as u32);
            n.write(options + 4, 0);
        } else {
            n.write(base + 12, (FRAME_SIZE as u32) << 16 | self.size as u32);
            n.write(options + 4, 0xffff << 16 | 0xffff);
        }
        n.write(options, RING_FLAG_ENABLE | RING_FLAG_RAW);
        self.running = true;
        if !self.tx {
            while !self.full() {
                if !self.write_descriptor(n, self.head, 0, 0) { self.running = false; return; }
                self.head = self.next_slot(self.head);
            }
            n.write(base + 8, self.head as u32);
        }
    }

    /// Disables the ring (Linux `tb_ring_stop`).
    pub fn stop(&mut self, n: &mut impl Nhi) {
        if self.hop <= CAPS_HOPS_MASK as u16 {
            let (base, options) = (self.base(), self.options());
            n.write(options, 0);
            n.write(base, 0);
            n.write(base + 4, 0);
            n.write(base + 8, 0);
            n.write(base + 12, 0);
        }
        self.running = false;
        self.head = 0;
        self.tail = 0;
    }

    /// Frees TX slots the controller has finished with.
    pub fn reap(&mut self, n: &impl Nhi) -> u16 {
        if !self.tx || !self.valid() { return 0; }
        let mut done = 0u16;
        while !self.empty() && done < self.size {
            let status = self.status(n, self.tail);
            if status == u32::MAX || (status >> 20) & DESC_COMPLETED == 0 { break; }
            self.tail = self.next_slot(self.tail);
            done += 1;
        }
        done
    }

    /// Queues one frame (already CRC'd) of type `pdf` on a TX ring.
    pub fn send(&mut self, n: &mut impl Nhi, frame: &[u8], pdf: u8) -> Result<(), Error> {
        if frame.is_empty() || frame.len() > FRAME_SIZE { return Err(Error::TooLong); }
        if !self.tx || !self.running || !self.valid() { return Err(Error::Full); }
        self.reap(n);
        if self.full() { return Err(Error::Full); }
        let slot = self.head;
        n.store(self.buffer(slot), frame);
        if !self.write_descriptor(n, slot, frame.len() as u32, pdf) { return Err(Error::Full); }
        self.head = self.next_slot(self.head);
        n.write(self.base() + 8, (self.head as u32) << 16);
        Ok(())
    }

    /// Takes the oldest completed RX frame into `out`: (type, bytes with CRC,
    /// descriptor flags). Reposts the slot. Returns `None` on dead DMA (`u32::MAX`).
    /// Oversized or zero-length hardware descriptors still repost the slot and
    /// report length `0` so the caller rejects them cleanly without stalling the ring.
    pub fn receive(&mut self, n: &mut impl Nhi, out: &mut [u8; FRAME_SIZE]) -> Option<(u8, usize, u32)> {
        if self.tx || !self.running || !self.valid() || self.empty() { return None; }
        let status = self.status(n, self.tail);
        if status == u32::MAX { return None; }
        let flags = status >> 20;
        if flags & DESC_COMPLETED == 0 { return None; }
        let raw_len = (status & 0xfff) as usize;
        let pdf = ((status >> 12) & 0xf) as u8;
        let length = if raw_len == 0 || raw_len > FRAME_SIZE {
            0
        } else {
            n.load(self.buffer(self.tail), &mut out[..raw_len]);
            raw_len
        };
        self.tail = self.next_slot(self.tail);
        // The slot before the tail was the empty one: post it.
        if self.write_descriptor(n, self.head, 0, 0) {
            self.head = self.next_slot(self.head);
            n.write(self.base() + 8, self.head as u32);
        }
        Some((pdf, length, flags))
    }
}
