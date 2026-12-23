// SPDX-License-Identifier: GPL-3.0-only
//! The two real ends of a load: a file on sexfs, and host memory that both the drive and
//! the RTX reach.
//!
//! A slot is this program's own heap memory with two loans on it: to the GPU driver for
//! as long as the program runs (`Gpu::sysmem`), and to the drive for the length of one
//! direct read (Files, `OP_LEND_CLIENT`). Each device sees it through its own IOMMU
//! domain, so neither can reach anything else.
use crate::{Got, Source, BLOCK};
use alloc::vec::Vec;
use sex_app::files::direct::{self, Read};
use sex_satin::device::Buffer;
use sex_satin_v3::{Gpu, Region};

/// `count` slots of `bytes` each, pinned for the GPU: `Elope::new` takes their buffers
/// ([`buffers`]) and [`File::new`] the regions.
pub fn slots(gpu: &mut Gpu, count: usize, bytes: u64) -> Result<Vec<Region>, &'static str> {
    (0..count).map(|_| gpu.sysmem(bytes.div_ceil(BLOCK))).collect()
}

pub fn buffers(slots: &[Region]) -> Vec<Buffer> {
    slots.iter().map(|r| Buffer { va: r.va, bytes: r.bytes }).collect()
}

/// A file read straight into the slots.
pub struct File<'a> {
    path: &'a [u8],
    slots: &'a [Region],
}

impl<'a> File<'a> {
    /// `slots`: the regions behind the buffers `Elope::new` got, in the same order. No
    /// other reference to their memory may be alive during a load.
    pub fn new(path: &'a [u8], slots: &'a [Region]) -> Self {
        File { path, slots }
    }
}

impl Source for File<'_> {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64> {
        let r = &self.slots[slot];
        // SAFETY: `Gpu::sysmem` memory of this program, never freed, and `bytes` is at
        // most the slot; the loader reads into a slot only after the GPU is done with it.
        let out = unsafe { core::slice::from_raw_parts_mut(r.cpu as *mut u8, bytes.min(r.bytes) as usize) };
        if raw {
            return Ok(match direct::read_raw(self.path, offset, out, sums)? {
                Read::Raw(n) => Got::Raw(n as u64),
                Read::Checked(n) => Got::Checked(n as u64),
            });
        }
        Ok(Got::Checked(direct::read_at(self.path, offset, out)? as u64))
    }
    fn now(&mut self) -> u64 {
        // SAFETY: reads the time stamp counter.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
}
