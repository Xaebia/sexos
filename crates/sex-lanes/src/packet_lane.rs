// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Lock-free, zero-copy network packet lane (`sexnet` <-> app PKU domains).
//!
//! Replaces per-packet PDX v1 `copy_from_slice` round-trips with a capability-granted
//! shared packet slab (up to 256 x 2,048-byte MTU slots = 512 KiB) indexed by 8-byte
//! [`Packet`] descriptors over `sex_lanes::ring` SPSC rings.
//!
//! - Zero heap allocations (`#![no_std]`).
//! - O(1) 256-slot `[u64; 4]` free-bitmap (`PacketPool`).
//! - Strict bounds validation (`validate_packet`) against untrusted peer descriptors.
//! - Batched TX/RX (`push_many` / `pop_many`) with `NEED_WAKEUP` syscall suppression.

use crate::ring::{Consumer, Corrupt, Packet, Producer};

/// Default MTU-aligned packet buffer slot size (2 KiB: fits 1500B Ethernet + headers, cache-aligned).
pub const DEFAULT_SLOT_BYTES: u32 = 2048;

/// Maximum packet slots managed by one [`PacketPool`] (4 x 64 bits = 256 slots).
pub const MAX_PACKET_SLOTS: usize = 256;

/// Maximum packets submitted or drained per batch call.
pub const MAX_BATCH: usize = 64;

/// O(1) 256-slot bitmap allocator for a pre-mapped shared packet slab.
#[derive(Clone, Copy, Debug)]
pub struct PacketPool {
    slot_bytes: u32,
    count: u16,
    free: [u64; 4],
}

impl PacketPool {
    /// Creates a pool of `count` (`1..=256`) slots of `slot_bytes` each.
    pub const fn new(slot_bytes: u32, count: u16) -> Option<Self> {
        if count == 0 || count as usize > MAX_PACKET_SLOTS || slot_bytes == 0 {
            return None;
        }
        let mut free = [0u64; 4];
        let mut rem = count as usize;
        let mut w = 0usize;
        while w < 4 && rem > 0 {
            if rem >= 64 {
                free[w] = u64::MAX;
                rem -= 64;
            } else {
                free[w] = (1u64 << rem) - 1;
                rem = 0;
            }
            w += 1;
        }
        Some(Self {
            slot_bytes,
            count,
            free,
        })
    }

    #[inline]
    pub const fn slot_bytes(&self) -> u32 {
        self.slot_bytes
    }

    #[inline]
    pub const fn slab_bytes(&self) -> usize {
        self.count as usize * self.slot_bytes as usize
    }

    #[inline]
    pub const fn free_count(&self) -> usize {
        (self.free[0].count_ones()
            + self.free[1].count_ones()
            + self.free[2].count_ones()
            + self.free[3].count_ones()) as usize
    }

    /// Acquires a free packet slot, returning `(slot_idx, byte_offset_in_slab)`.
    #[inline]
    pub fn acquire(&mut self) -> Option<(u16, u32)> {
        let mut w = 0usize;
        while w < 4 {
            let bits = self.free[w];
            if bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                self.free[w] &= !(1u64 << bit);
                let slot = (w * 64 + bit) as u16;
                return Some((slot, slot as u32 * self.slot_bytes));
            }
            w += 1;
        }
        None
    }

    /// Releases a slot by its byte `offset` in the slab. Returns `false` if invalid/already free.
    #[inline]
    pub fn release_offset(&mut self, offset: u32) -> bool {
        if offset % self.slot_bytes != 0 {
            return false;
        }
        let slot = (offset / self.slot_bytes) as usize;
        if slot >= self.count as usize {
            return false;
        }
        let w = slot / 64;
        let bit = 1u64 << (slot % 64);
        if self.free[w] & bit != 0 {
            return false;
        }
        self.free[w] |= bit;
        true
    }
}

/// Validates an untrusted [`Packet`] descriptor against a shared slab of `slab_bytes`.
#[inline]
pub const fn validate_packet(pkt: Packet, slab_bytes: usize, slot_bytes: u32) -> bool {
    if pkt.len as u32 > slot_bytes {
        return false;
    }
    match (pkt.offset as usize).checked_add(pkt.len as usize) {
        Some(end) => end <= slab_bytes,
        None => false,
    }
}

/// Zero-copy packet sender (`tx` ring + completion/recycle `free_rx` ring).
pub struct PacketLaneSender<'a> {
    tx: Producer<'a, Packet>,
    recycle: Consumer<'a, Packet>,
    pool: PacketPool,
}

impl<'a> PacketLaneSender<'a> {
    pub fn new(
        tx: Producer<'a, Packet>,
        recycle: Consumer<'a, Packet>,
        pool: PacketPool,
    ) -> Self {
        Self { tx, recycle, pool }
    }

    #[inline]
    pub fn pool(&self) -> &PacketPool {
        &self.pool
    }

    #[inline]
    pub fn pool_mut(&mut self) -> &mut PacketPool {
        &mut self.pool
    }

    /// Reclaims completed packet buffers returned by the receiver.
    pub fn reclaim(&mut self) -> Result<usize, Corrupt> {
        let mut buf = [Packet::default(); MAX_BATCH];
        let n = self.recycle.pop_many(&mut buf)?;
        for pkt in &buf[..n] {
            let _ = self.pool.release_offset(pkt.offset);
        }
        Ok(n)
    }

    /// Publishes a batch of already-filled [`Packet`] descriptors in one `push_many()`.
    /// Returns `(published, must_signal_receiver)`.
    pub fn send_batch(&mut self, pkts: &[Packet]) -> Result<(usize, bool), Corrupt> {
        self.tx.push_many(pkts)
    }
}

/// Zero-copy packet receiver (`rx` ring + `recycle` ring back to sender).
pub struct PacketLaneReceiver<'a> {
    rx: Consumer<'a, Packet>,
    recycle: Producer<'a, Packet>,
    slab_bytes: usize,
    slot_bytes: u32,
}

impl<'a> PacketLaneReceiver<'a> {
    pub fn new(
        rx: Consumer<'a, Packet>,
        recycle: Producer<'a, Packet>,
        slab_bytes: usize,
        slot_bytes: u32,
    ) -> Self {
        Self {
            rx,
            recycle,
            slab_bytes,
            slot_bytes,
        }
    }

    /// Pops up to `out.len()` valid packet descriptors (silently dropping any
    /// out-of-bounds descriptors from an untrusted peer).
    pub fn recv_batch(&mut self, out: &mut [Packet]) -> Result<usize, Corrupt> {
        let n = self.rx.pop_many(out)?;
        let mut kept = 0usize;
        for i in 0..n {
            let pkt = out[i];
            if validate_packet(pkt, self.slab_bytes, self.slot_bytes) {
                out[kept] = pkt;
                kept += 1;
            }
        }
        Ok(kept)
    }

    /// Returns consumed packet descriptors to the sender for slot reuse.
    /// Returns `(returned, must_signal_sender)`.
    pub fn recycle_batch(&mut self, pkts: &[Packet]) -> Result<(usize, bool), Corrupt> {
        self.recycle.push_many(pkts)
    }
}
