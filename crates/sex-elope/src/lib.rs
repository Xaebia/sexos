// SPDX-License-Identifier: GPL-3.0-only
//! Files that run off to the GPU without the CPU.
//!
//! The drive writes a piece of the file into a slot of pinned host memory (Files'
//! direct read, `sex_pdx::fs::READ_DIRECT`). The GPU copies the slot into video memory
//! (`haul.comp`) and works out the checksum of every block where it now lies
//! (`seal.comp`), so the drive, the bus and the copy are all covered by one check. The
//! CPU only moves the checksums (8 bytes per 4 KiB block) and reads one verdict per
//! block. While the GPU takes one slot, the drive fills the next.
//!
//! [`Elope::load`] is the whole of it. The file comes through [`Source`], the GPU through
//! `sex_satin::device::Device`, so the host tests run the real shaders on the simulated
//! GA104. With the feature `sexos`, `sexos::File` is the file and `sexos::slots` the
//! memory on the real machine.
#![no_std]
extern crate alloc;

#[cfg(feature = "sexos")]
pub mod sexos;
pub mod acs;
pub mod pin_pair;

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use sex_satin::device::{self, Buffer, Device, Flight, Pipeline, Queue};

/// sexfs's block: the unit of a direct read and of a checksum.
pub const BLOCK: u64 = 4096;
/// Largest slot: what one direct read moves (`sex_pdx::fs::DIRECT_MAX`).
pub const SLOT_MAX: u64 = 32 << 20;
/// How often a piece whose checksums are wrong is read again before the load fails.
const TRIES: u32 = 2;
const HAUL_GROUP: u32 = 256;
const SEAL_GROUP: u32 = 32;

/// What [`Source::read`] put into a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Got {
    /// Whole blocks nobody has checked yet; their checksums are in `sums`.
    Raw(u64),
    /// Bytes the file service has already checked.
    Checked(u64),
}

/// The file.
pub trait Source {
    /// Reads up to `bytes` at file offset `offset` into slot `slot`, from its start.
    /// `raw` allows [`Got::Raw`], with one little-endian checksum per block in `sums`;
    /// otherwise the bytes must come checked. Fewer bytes than asked is fine, 0 is the
    /// end of the file.
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64>;
    /// A clock for [`Report`], in any unit.
    fn now(&mut self) -> u64 {
        0
    }
}

impl<S: Source + ?Sized> Source for alloc::boxed::Box<S> {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64> {
        (**self).read(offset, slot, bytes, raw, sums)
    }
    fn now(&mut self) -> u64 {
        (**self).now()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The file service refused a read (its status).
    Read { offset: u64, status: u64 },
    /// The file ended here.
    Short { offset: u64 },
    /// This block's checksum is wrong each time it is read.
    Corrupt { offset: u64 },
    /// The slots, the file offset or the target don't fit the rules of [`Elope::load`].
    Layout,
    Gpu(device::Error),
}

impl From<device::Error> for Error {
    fn from(e: device::Error) -> Self {
        Error::Gpu(e)
    }
}

/// Where the time of a load went, in [`Source::now`]'s unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub bytes: u64,
    /// Bytes whose checksums only the GPU looked at, all right the first time.
    pub sealed: u64,
    pub pieces: u32,
    /// Pieces read again because a checksum was wrong.
    pub again: u32,
    /// Waiting for the file, waiting for the GPU, and all of it.
    pub reading: u64,
    pub waiting: u64,
    pub total: u64,
}

struct Slot {
    data: Buffer,
    sums: Buffer,
    verdict: Buffer,
}

/// A piece the GPU is working on.
struct Piece {
    slot: usize,
    offset: u64,
    bytes: u64,
    /// Blocks the GPU checks, 0 when the file service already did.
    blocks: u32,
    stamp: u32,
    flight: Flight,
}

pub struct Elope {
    haul: Pipeline,
    seal: Pipeline,
    slots: Vec<Slot>,
    slot_bytes: u64,
    stamp: u32,
}

fn words(spirv: &[u8]) -> Vec<u32> {
    spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Elope {
    /// Compiles the two shaders and takes `slots`: equal pieces of pinned host memory,
    /// whole blocks each, that `dev`'s queue reaches. Two keep the drive and the GPU
    /// busy at once. Per slot, `dev` itself needs 12 bytes for each block.
    pub fn new<Q: Queue>(dev: &mut Device<Q>, slots: &[Buffer]) -> Result<Self, Error> {
        let slot_bytes = slots.first().ok_or(Error::Layout)?.bytes;
        if slot_bytes == 0 || slot_bytes % BLOCK != 0 || slot_bytes > SLOT_MAX || slots.iter().any(|s| s.bytes != slot_bytes) {
            return Err(Error::Layout);
        }
        let blocks = slot_bytes / BLOCK;
        let haul = dev.create_pipeline(&words(include_bytes!("../shaders/haul.spv")))?;
        let seal = dev.create_pipeline(&words(include_bytes!("../shaders/seal.spv")))?;
        let mut all = Vec::with_capacity(slots.len());
        for &data in slots {
            all.push(Slot { data, sums: dev.create_buffer(blocks * 8)?, verdict: dev.create_buffer(blocks * 4)? });
        }
        Ok(Elope { haul, seal, slots: all, slot_bytes, stamp: 0 })
    }

    /// Gives what `new` took from `dev` back to it. The slots stay the caller's.
    pub fn close<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), Error> {
        for s in self.slots {
            dev.destroy_buffer(s.sums)?;
            dev.destroy_buffer(s.verdict)?;
        }
        dev.destroy_pipeline(self.haul)?;
        dev.destroy_pipeline(self.seal)?;
        Ok(())
    }

    /// Loads `bytes` of the file from `offset` (a whole block) into `to`, which must have
    /// room for them rounded up to 4. On success every byte in `to` came from a block
    /// whose checksum matched. On an error `to` holds anything, but the GPU is done.
    pub fn load<Q: Queue, S: Source>(&mut self, dev: &mut Device<Q>, src: &mut S, offset: u64, bytes: u64, to: Buffer) -> Result<Report, Error> {
        if offset % BLOCK != 0 || to.va % 4 != 0 || bytes.checked_next_multiple_of(4).is_none_or(|b| b > to.bytes) || offset.checked_add(bytes).is_none() {
            return Err(Error::Layout);
        }
        let start = src.now();
        let mut report = Report { bytes, ..Report::default() };
        let mut out = VecDeque::with_capacity(self.slots.len());
        let mut done = self.run(dev, src, offset, bytes, to, &mut out, &mut report);
        // After an error the GPU may still be writing `to`: see it finish first.
        for p in out {
            let r = dev.finish(p.flight);
            done = done.and(r.map_err(Error::Gpu));
        }
        report.total = src.now().wrapping_sub(start);
        done.map(|()| report)
    }

    #[allow(clippy::too_many_arguments)]
    fn run<Q: Queue, S: Source>(&mut self, dev: &mut Device<Q>, src: &mut S, offset: u64, bytes: u64, to: Buffer, out: &mut VecDeque<Piece>, report: &mut Report) -> Result<(), Error> {
        let mut sums = vec![0u8; (self.slot_bytes / BLOCK * 8) as usize];
        let mut at = 0;
        let mut next = 0;
        while at < bytes {
            if out.len() == self.slots.len() {
                self.settle(dev, src, offset, to, out, &mut sums, report)?;
            }
            let p = self.send(dev, src, next, offset, at, bytes - at, true, to, &mut sums, report)?;
            at += p.bytes;
            next = (next + 1) % self.slots.len();
            out.push_back(p);
        }
        while !out.is_empty() {
            self.settle(dev, src, offset, to, out, &mut sums, report)?;
        }
        Ok(())
    }

    /// Reads one piece at `offset + at` into slot `k` and starts the GPU on it.
    #[allow(clippy::too_many_arguments)]
    fn send<Q: Queue, S: Source>(&mut self, dev: &mut Device<Q>, src: &mut S, k: usize, offset: u64, at: u64, left: u64, raw: bool, to: Buffer, sums: &mut [u8], report: &mut Report) -> Result<Piece, Error> {
        // Whole blocks go raw; the file's last, partial block comes checked by itself.
        let whole = left.min(self.slot_bytes) & !(BLOCK - 1);
        let (want, raw) = if whole == 0 { (left, false) } else { (whole, raw) };
        let from = offset + at;
        let t = src.now();
        let got = src.read(from, k, want, raw, sums).map_err(|status| Error::Read { offset: from, status })?;
        report.reading += src.now().wrapping_sub(t);
        let (n, blocks) = match got {
            Got::Raw(n) if raw && n % BLOCK == 0 => (n, (n / BLOCK) as u32),
            Got::Raw(_) => return Err(Error::Layout),
            Got::Checked(n) => (n, 0),
        };
        if n == 0 {
            return Err(Error::Short { offset: from });
        }
        // A piece must end on a block unless it is the last one, or the next piece would
        // start inside a block.
        if n > want || (n % BLOCK != 0 && n != left) {
            return Err(Error::Short { offset: from + n.min(want) });
        }
        let s = &self.slots[k];
        if n % 4 != 0 {
            // The last word's spare bytes: zero, not what the slot held before.
            let mut w = [0u32];
            dev.read(&s.data, (n / 4) as usize, &mut w)?;
            w[0] &= (1u32 << (n % 4 * 8)) - 1;
            dev.write(&s.data, (n / 4) as usize, &w)?;
        }
        let count = n.div_ceil(4) as u32;
        let target = Buffer { va: to.va + at, bytes: count as u64 * 4 };
        self.stamp = self.stamp.wrapping_add(1).max(1);
        let mut c = dev.commands();
        c.dispatch(dev, &self.haul, &[&target, &s.data], &[count], [count.div_ceil(HAUL_GROUP), 1, 1])?;
        if blocks != 0 {
            dev.write(&s.sums, 0, &words(&sums[..blocks as usize * 8]))?;
            c.dispatch(dev, &self.seal, &[&target, &s.sums, &s.verdict], &[blocks, self.stamp], [blocks.div_ceil(SEAL_GROUP), 1, 1])?;
        }
        report.pieces += 1;
        Ok(Piece { slot: k, offset: at, bytes: n, blocks, stamp: self.stamp, flight: dev.start(c)? })
    }

    /// Waits for the oldest piece and looks at its verdicts; a bad one is read again.
    #[allow(clippy::too_many_arguments)]
    fn settle<Q: Queue, S: Source>(&mut self, dev: &mut Device<Q>, src: &mut S, offset: u64, to: Buffer, out: &mut VecDeque<Piece>, sums: &mut [u8], report: &mut Report) -> Result<(), Error> {
        let Some(p) = out.pop_front() else { return Ok(()) };
        let bad = self.verdict(dev, src, p.flight, p.slot, p.blocks, p.stamp, report)?;
        let Some(mut bad) = bad else {
            report.sealed += p.blocks as u64 * BLOCK;
            return Ok(());
        };
        // Read again, the last time through the file service's own check, so a block
        // that is wrong on the drive is told from one that went wrong on the way.
        for left in (0..TRIES).rev() {
            report.again += 1;
            let mut at = p.offset;
            let end = p.offset + p.bytes;
            let mut wrong = None;
            while at < end {
                let q = match self.send(dev, src, p.slot, offset, at, end - at, left != 0, to, sums, report) {
                    Err(Error::Read { .. }) if left == 0 => return Err(Error::Corrupt { offset: offset + p.offset + bad as u64 * BLOCK }),
                    q => q?,
                };
                let first = (at - p.offset) / BLOCK;
                at += q.bytes;
                if let Some(b) = self.verdict(dev, src, q.flight, q.slot, q.blocks, q.stamp, report)? {
                    wrong = Some(first as u32 + b);
                    break;
                }
            }
            match wrong {
                None => return Ok(()),
                Some(b) => bad = b,
            }
        }
        Err(Error::Corrupt { offset: offset + p.offset + bad as u64 * BLOCK })
    }

    /// Waits for a piece. Some: its first block that failed its checksum.
    #[allow(clippy::too_many_arguments)]
    fn verdict<Q: Queue, S: Source>(&self, dev: &mut Device<Q>, src: &mut S, flight: Flight, slot: usize, blocks: u32, stamp: u32, report: &mut Report) -> Result<Option<u32>, Error> {
        let t = src.now();
        dev.finish(flight)?;
        report.waiting += src.now().wrapping_sub(t);
        let mut v = [0u32; 256];
        let mut at = 0;
        while at < blocks {
            let n = (blocks - at).min(256);
            dev.read(&self.slots[slot].verdict, at as usize, &mut v[..n as usize])?;
            if let Some(i) = v[..n as usize].iter().position(|w| *w != stamp) {
                return Ok(Some(at + i as u32));
            }
            at += n;
        }
        Ok(None)
    }
}
