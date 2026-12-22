// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One exclusive coherent DMA carve for an ordinary GA104 GR channel.
//! The caller retains the returned pieces until channel teardown or reset.

use core::ops::Range;
use crate::{gr_vm, Dma, Error};

const PAGE: usize = 4096;
pub const COMMAND_BYTES: usize = 8 * PAGE;
pub const TABLE_BYTES: usize = gr_vm::TABLE_PAGES * PAGE;

pub struct ChannelBacking<'a> {
    instance: Dma<'a>,
    userd: Dma<'a>,
    method: Dma<'a>,
    method_bytes: u32,
}

impl<'a> ChannelBacking<'a> {
    pub fn instance_range(&self) -> Range<u64> { self.instance.bus..self.instance.bus + PAGE as u64 }
    pub fn userd_range(&self) -> Range<u64> { self.userd.bus..self.userd.bus + PAGE as u64 }
    pub fn method_range(&self) -> Range<u64> {
        self.method.bus..self.method.bus + u64::from(self.method_bytes)
    }
    pub(crate) fn userd(&self) -> &Dma<'a> { &self.userd }
    pub(crate) fn userd_mut(&mut self) -> &mut Dma<'a> { &mut self.userd }
    pub fn method_bytes(&self) -> u32 { self.method_bytes }
}

pub struct ChildDma<'a> {
    pub command: Dma<'a>,
    pub tables: Dma<'a>,
    pub channel: ChannelBacking<'a>,
}

/// How many bytes `ChildDma::reserve` will consume for a method buffer of
/// this size (without the bus/alignment checks that need the actual tail).
pub fn required_bytes(method_bytes: u32) -> Result<usize, Error> {
    let invalid = Error::Gsp("invalid GR child DMA lease");
    let method_len = usize::try_from(method_bytes).map_err(|_| invalid)?;
    let method_span = method_len.checked_next_multiple_of(PAGE).ok_or(invalid)?;
    if method_bytes == 0 || method_span > 64 * 1024 { return Err(invalid); }
    COMMAND_BYTES.checked_add(TABLE_BYTES)
        .and_then(|n| n.checked_add(2 * PAGE))
        .and_then(|n| n.checked_add(method_span)).ok_or(invalid)
}

/// A complete `ChildDma` allocation capacity that can be handed to a fresh
/// generation after the previous owner has been verified torn down.
///
/// The descriptor deliberately stores a raw pointer rather than a `Dma`: while
/// a generation is live its `Dma` (and the V3 channel borrowing it) hold the
/// sole active borrow. `into_dma` is unsafe and is only called after teardown
/// proved every old user is quiescent and dropped the old service/owner.
#[derive(Clone, Copy, Debug)]
pub struct ChildDmaBlock {
    ptr: *mut u8,
    bus: u64,
    len: usize,
}

impl ChildDmaBlock {
    pub fn from_dma(dma: &Dma<'static>) -> Self {
        Self { ptr: dma.cpu.as_ptr() as *mut u8, bus: dma.bus, len: dma.cpu.len() }
    }

    /// # Safety
    /// `ptr`/`len` must describe a quiescent DMA allocation that is wholly
    /// owned by the caller. No live reference may cover these bytes.
    pub unsafe fn from_parts(ptr: *mut u8, bus: u64, len: usize) -> Self {
        Self { ptr, bus, len }
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Shrink a just-carved block to the prefix actually consumed (before the
    /// unused rest is returned to the general tail).
    pub fn truncate(&mut self, len: usize) {
        assert!(len <= self.len, "ChildDmaBlock cannot grow");
        self.len = len;
    }

    /// # Safety
    /// The caller must have verified that every GPU/host user of this block
    /// has been torn down and dropped; creating a fresh `&mut [u8]` while an
    /// older borrow is still used would violate aliasing.
    pub unsafe fn into_dma(self) -> Dma<'static> {
        Dma::new(unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }, self.bus)
    }
}


impl<'a> ChildDma<'a> {
    /// Carve eight command/data pages, 128 leaf tables plus four directory
    /// pages, instance, USERD, and the exact reported FIFO method buffer.
    /// Every piece is zeroed before publication. The unused suffix remains
    /// separate, but the BOOT DMA mapping must stay active for all pieces.
    pub fn reserve(tail: Dma<'a>, method_bytes: u32) -> Result<(Self, Dma<'a>), Error> {
        let invalid = Error::Gsp("invalid GR child DMA lease");
        let method_len = usize::try_from(method_bytes).map_err(|_| invalid)?;
        let method_span = method_len.checked_next_multiple_of(PAGE).ok_or(invalid)?;
        let needed = COMMAND_BYTES.checked_add(TABLE_BYTES)
            .and_then(|n| n.checked_add(2 * PAGE))
            .and_then(|n| n.checked_add(method_span)).ok_or(invalid)?;
        if tail.bus == 0 || tail.bus % PAGE as u64 != 0
            || tail.cpu.as_ptr().align_offset(8) != 0
            || method_bytes == 0 || method_span > 64 * 1024
            || !tail.bus.checked_add(tail.len() as u64).is_some_and(|end| end <= 1 << 47) {
            return Err(invalid);
        }
        if tail.len() < needed {
            return Err(Error::BufferTooSmall { need: needed, have: tail.len() });
        }
        let bus = tail.bus;
        let (command, rest) = tail.cpu.split_at_mut(COMMAND_BYTES);
        let (tables, rest) = rest.split_at_mut(TABLE_BYTES);
        let (instance, rest) = rest.split_at_mut(PAGE);
        let (userd, rest) = rest.split_at_mut(PAGE);
        let (method, unused) = rest.split_at_mut(method_span);
        command.fill(0); tables.fill(0); instance.fill(0); userd.fill(0); method.fill(0);
        let tables_bus = bus + COMMAND_BYTES as u64;
        let instance_bus = tables_bus + TABLE_BYTES as u64;
        let userd_bus = instance_bus + PAGE as u64;
        let method_bus = userd_bus + PAGE as u64;
        Ok((Self {
            command: Dma::new(command, bus),
            tables: Dma::new(tables, tables_bus),
            channel: ChannelBacking {
                instance: Dma::new(instance, instance_bus),
                userd: Dma::new(userd, userd_bus),
                method: Dma::new(method, method_bus),
                method_bytes,
            },
        }, Dma::new(unused, bus + needed as u64)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carves_disjoint_owned_pages_and_preserves_exact_method_length() {
        let mut bytes = [0xa5u8; COMMAND_BYTES + TABLE_BYTES + 4 * PAGE];
        let (pieces, unused) = ChildDma::reserve(Dma::new(&mut bytes, 0x5000_0000), 0x1400).unwrap();
        assert_eq!(pieces.command.bus, 0x5000_0000);
        assert_eq!(pieces.tables.bus, pieces.command.bus + COMMAND_BYTES as u64);
        assert_eq!(pieces.channel.instance_range().start, pieces.tables.bus + TABLE_BYTES as u64);
        assert_eq!(pieces.channel.userd_range().start, pieces.channel.instance_range().end);
        assert_eq!(pieces.channel.method_range().start, pieces.channel.userd_range().end);
        assert_eq!(pieces.channel.method_range().end, pieces.channel.method_range().start + 0x1400);
        assert_eq!(unused.bus, pieces.channel.method_range().start + 2 * PAGE as u64);
        assert!(pieces.command.cpu.iter().all(|&byte| byte == 0));
        assert!(pieces.tables.cpu.iter().all(|&byte| byte == 0));
        assert!(pieces.channel.method.cpu.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn rejects_short_pool_before_splitting_or_touching_memory() {
        let mut bytes = [0xa5u8; COMMAND_BYTES + TABLE_BYTES];
        assert!(ChildDma::reserve(Dma::new(&mut bytes, 0x5000_0000), 0x1400).is_err());
        assert!(bytes.iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    fn recycles_a_bounded_child_dma_block_for_sixty_four_generations() {
        extern crate std;
        let method_bytes = 0x5000;
        let need = required_bytes(method_bytes).unwrap();
        assert_eq!(need, 602112);
        let mut bytes = std::vec![0xa5u8; need].into_boxed_slice();
        let base = bytes.as_mut_ptr();
        let bus = 0x5000_0000u64;
        let mut block = unsafe { ChildDmaBlock::from_parts(base, bus, need) };
        for generation in 0..64u64 {
            let (pieces, rest) = ChildDma::reserve(unsafe { block.into_dma() }, method_bytes).unwrap();
            assert_eq!(rest.len(), 0);
            assert_eq!(pieces.command.cpu.len(), COMMAND_BYTES);
            assert_eq!(pieces.channel.instance_range().start,
                bus + (COMMAND_BYTES + TABLE_BYTES) as u64);
            assert!(pieces.command.cpu.iter().all(|&b| b == 0), "generation {generation}");
            assert!(pieces.tables.cpu.iter().all(|&b| b == 0), "generation {generation}");
            drop(pieces);
            block = unsafe { ChildDmaBlock::from_parts(base, bus, need) };
        }
        assert!(bytes.iter().all(|&b| b == 0));
    }

}
