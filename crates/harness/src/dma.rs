// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DMA memory and rings. The service hands a driver its DMA pool (memory the
//! device may reach, behind the IOMMU); the driver carves buffers from it with
//! [`DmaPool`] and checks every index and length the device writes back.
#![forbid(unsafe_code)]

use crate::error::Error;

/// One buffer the device can reach: the CPU's view and the bus address the
/// device uses for the same bytes. Every accessor is bounds checked.
pub struct DmaBuf<'a> {
    pub cpu: &'a mut [u8],
    pub bus: u64,
}

impl<'a> DmaBuf<'a> {
    #[inline]
    pub fn new(cpu: &'a mut [u8], bus: u64) -> Self { DmaBuf { cpu, bus } }
    #[inline]
    pub fn len(&self) -> usize { self.cpu.len() }
    #[inline]
    pub fn is_empty(&self) -> bool { self.cpu.is_empty() }
    /// The bus address of byte `offset`, if it is inside the buffer.
    #[inline]
    pub fn bus_at(&self, offset: usize) -> Option<u64> {
        if offset >= self.cpu.len() { return None; }
        self.bus.checked_add(offset as u64)
    }
    /// Whether a device-supplied bus range lies wholly inside this buffer.
    #[inline]
    pub fn contains_bus(&self, bus: u64, len: u64) -> bool {
        if bus.checked_add(len).is_none() { return false; }
        let Some(off) = bus.checked_sub(self.bus) else { return false };
        off.checked_add(len).is_some_and(|e| e <= self.cpu.len() as u64)
    }
    #[inline]
    pub fn bytes(&self, offset: usize, len: usize) -> Option<&[u8]> { self.cpu.get(offset..offset.checked_add(len)?) }
    #[inline]
    pub fn bytes_mut(&mut self, offset: usize, len: usize) -> Option<&mut [u8]> { self.cpu.get_mut(offset..offset.checked_add(len)?) }
    #[inline]
    pub fn read_u16(&self, offset: usize) -> Option<u16> {
        let b = self.bytes(offset, 2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    #[inline]
    pub fn read_u32(&self, offset: usize) -> Option<u32> {
        let b = self.bytes(offset, 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    #[inline]
    pub fn read_u64(&self, offset: usize) -> Option<u64> {
        let b = self.bytes(offset, 8)?;
        Some(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    #[inline]
    pub fn write_u32(&mut self, offset: usize, value: u32) -> Result<(), Error> {
        self.bytes_mut(offset, 4).ok_or(Error::BadRequest)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
    #[inline]
    pub fn write_u64(&mut self, offset: usize, value: u64) -> Result<(), Error> {
        self.bytes_mut(offset, 8).ok_or(Error::BadRequest)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
}

/// Carves aligned buffers out of one DMA region, front to back. Buffers borrow
/// the region, so none outlives it and no two overlap.
pub struct DmaPool<'a> {
    rest: &'a mut [u8],
    bus: u64,
}

impl<'a> DmaPool<'a> {
    #[inline]
    pub fn new(region: &'a mut [u8], bus: u64) -> Self { DmaPool { rest: region, bus } }
    /// Bytes left (before alignment).
    #[inline]
    pub fn remaining(&self) -> usize { self.rest.len() }
    /// A zeroed buffer of `len` bytes whose bus address is a multiple of `align`
    /// (a power of two), or `None` when the pool is out.
    pub fn take(&mut self, len: usize, align: usize) -> Option<DmaBuf<'a>> {
        if len == 0 || !align.is_power_of_two() { return None; }
        let mask = (align as u64) - 1;
        let pad = usize::try_from(self.bus.wrapping_neg() & mask).ok()?;
        if pad.checked_add(len)? > self.rest.len() { return None; }
        let bus = self.bus.checked_add(pad as u64)?;
        let next_bus = bus.checked_add(len as u64)?;
        let rest = core::mem::take(&mut self.rest);
        let (_, rest) = rest.split_at_mut(pad);
        let (buf, rest) = rest.split_at_mut(len);
        self.rest = rest;
        self.bus = next_bus;
        buf.fill(0);
        Some(DmaBuf { cpu: buf, bus })
    }
}

/// Index arithmetic for a ring of `size` entries shared with a device. The
/// device writes heads and tails; [`RingIndex::checked`] is the only way such
/// a value becomes an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingIndex { size: u32 }

impl RingIndex {
    /// `size` must be at least 1.
    #[inline]
    pub const fn new(size: u32) -> Option<RingIndex> { if size == 0 { None } else { Some(RingIndex { size }) } }
    #[inline]
    pub const fn size(self) -> u32 { self.size }
    /// A device-reported index, refused when it is past the ring.
    #[inline]
    pub fn checked(self, device_value: u32) -> Result<u32, Error> {
        if device_value < self.size { Ok(device_value) } else { Err(Error::BadValue) }
    }
    #[inline]
    pub fn next(self, i: u32) -> u32 { if i >= self.size - 1 { 0 } else { i + 1 } }
    /// Entries from `from` up to (not including) `to`, going forward.
    #[inline]
    pub fn distance(self, from: u32, to: u32) -> u32 {
        let f = if from < self.size { from } else { from % self.size };
        let t = if to < self.size { to } else { to % self.size };
        if t >= f { t - f } else { self.size - f + t }
    }
}
