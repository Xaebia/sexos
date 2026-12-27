// SPDX-License-Identifier: GPL-3.0-only
//! I/O page tables: 512 entries of 8 bytes per 4 KiB table, 3 or 4 levels,
//! 4 KiB leaves only. VT-d second-level and AMD-Vi host tables share this
//! shape and differ only in entry bits, which `Format` supplies.
use crate::PAGE;

/// Where tables live. The kernel backs this with frames it reserved at BOOT
/// and reads them through its direct map; host tests back it with a Vec.
pub trait Frames {
    /// A zeroed 4 KiB frame, or None when the table budget is spent.
    fn alloc(&mut self) -> Option<u64>;
    fn read(&self, table: u64, index: usize) -> u64;
    /// Only stores. The IOMMU's page walker may not see it before `sync`.
    fn write(&mut self, table: u64, index: usize, value: u64);
    /// Entries `first..=last` of `table` are visible to the page walker when this
    /// returns (a cache flush when the unit does not snoop CPU caches). `Table`
    /// calls it once per table it changed, so its callers never have to.
    fn sync(&mut self, table: u64, first: usize, last: usize);
}

pub const READ: u8 = 1;
pub const WRITE: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format { Vtd, AmdVi }

impl Format {
    /// An entry pointing at a table of `level` (1 = leaf table).
    fn table(self, frame: u64, level: u8) -> u64 {
        match self {
            // Non-leaf rights are ANDed with the leaf's, so grant both here.
            Format::Vtd => frame | 3,
            // PR, the next table's level in bits 11:9, IR and IW.
            Format::AmdVi => frame | 1 | ((level as u64) << 9) | (3 << 61),
        }
    }
    fn leaf(self, frame: u64, rights: u8) -> u64 {
        let (r, w) = (rights & READ != 0, rights & WRITE != 0);
        match self {
            Format::Vtd => frame | r as u64 | (w as u64) << 1,
            Format::AmdVi => frame | 1 | (r as u64) << 61 | (w as u64) << 62,
        }
    }
    fn present(self, entry: u64) -> bool {
        match self { Format::Vtd => entry & 3 != 0, Format::AmdVi => entry & 1 != 0 }
    }
    fn rights(self, entry: u64) -> u8 {
        match self {
            Format::Vtd => (entry & 3) as u8,
            Format::AmdVi => ((entry >> 61) & 1) as u8 | (((entry >> 62) & 1) as u8) << 1,
        }
    }
}

const ADDRESS: u64 = 0x000f_ffff_ffff_f000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError { Range, Unaligned, Present, NoTable, NoFrames, Rights }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table { pub root: u64, pub levels: u8, pub format: Format }

impl Table {
    pub fn new(frames: &mut impl Frames, levels: u8, format: Format) -> Option<Self> {
        if !(3..=4).contains(&levels) { return None; }
        Some(Self { root: frames.alloc()?, levels, format })
    }

    /// Device addresses this table can name: [0, 2^(12 + 9 * levels)).
    pub fn limit(&self) -> u64 { 1u64 << (12 + 9 * self.levels as u32) }

    fn index(iova: u64, level: u8) -> usize { ((iova >> (12 + 9 * (level as u32 - 1))) & 511) as usize }

    /// The leaf table holding `iova`, creating missing tables when `grow`.
    fn leaf_table(&self, frames: &mut impl Frames, iova: u64, grow: bool) -> Result<u64, MapError> {
        let mut table = self.root;
        for level in (2..=self.levels).rev() {
            let i = Self::index(iova, level);
            let entry = frames.read(table, i);
            table = if self.format.present(entry) { entry & ADDRESS } else {
                if !grow { return Err(MapError::NoTable); }
                let next = frames.alloc().ok_or(MapError::NoFrames)?;
                frames.write(table, i, self.format.table(next, level - 1));
                frames.sync(table, i, i);
                next
            };
        }
        Ok(table)
    }

    fn check(&self, iova: u64, length: u64) -> Result<(), MapError> {
        if iova % PAGE != 0 || length % PAGE != 0 || length == 0 { return Err(MapError::Unaligned); }
        match iova.checked_add(length) { Some(end) if end <= self.limit() => Ok(()), _ => Err(MapError::Range) }
    }

    /// [iova, iova+length) leaf table by leaf table: where each piece starts, and its entries.
    fn pieces(iova: u64, length: u64) -> impl Iterator<Item = (u64, core::ops::Range<usize>)> {
        let mut at = iova;
        core::iter::from_fn(move || {
            let (start, first) = (at, Self::index(at, 1));
            let pages = ((iova + length - at) / PAGE).min(512 - first as u64);
            at += pages * PAGE;
            (pages > 0).then_some((start, first..first + pages as usize))
        })
    }

    /// Build every table a later `map_pages` of [iova, iova+length) needs, so that
    /// runtime mapping never allocates.
    pub fn prepare(&self, frames: &mut impl Frames, iova: u64, length: u64) -> Result<(), MapError> {
        self.check(iova, length)?;
        for (at, _) in Self::pieces(iova, length) { self.leaf_table(frames, at, true)?; }
        Ok(())
    }

    /// Map [iova, iova+length), page `n` to `frame_of(n)`: all of it, or no entry is
    /// written. Never replaces a present entry: a device address names one frame until
    /// it is unmapped and the IOTLB flushed (`redirect` is the one exception).
    pub fn map_pages(&self, frames: &mut impl Frames, iova: u64, length: u64, rights: u8, grow: bool, frame_of: impl Fn(u64) -> u64) -> Result<(), MapError> {
        self.check(iova, length)?;
        if rights == 0 || rights & !(READ | WRITE) != 0 { return Err(MapError::Rights); }
        // Everything that can fail comes before the first write, so no unit can have
        // cached a page of a mapping that was refused.
        for (at, entries) in Self::pieces(iova, length) {
            let table = self.leaf_table(frames, at, grow)?;
            for (n, i) in entries.enumerate() {
                if frame_of((at - iova) / PAGE + n as u64) & !ADDRESS != 0 { return Err(MapError::Unaligned); }
                if self.format.present(frames.read(table, i)) { return Err(MapError::Present); }
            }
        }
        for (at, entries) in Self::pieces(iova, length) {
            let table = self.leaf_table(frames, at, false)?;
            for (n, i) in entries.clone().enumerate() { frames.write(table, i, self.format.leaf(frame_of((at - iova) / PAGE + n as u64), rights)); }
            frames.sync(table, entries.start, entries.end - 1);
        }
        Ok(())
    }

    /// Clear [iova, iova+length); returns how many pages were mapped. Caller flushes the IOTLB.
    pub fn unmap(&self, frames: &mut impl Frames, iova: u64, length: u64) -> u64 { self.replace(frames, iova, length, 0) }

    /// Every page mapped in [iova, iova+length) now reaches `frame` instead. It writes over
    /// present entries, because a device may be using them at this moment and must not
    /// find the address empty. Caller flushes the IOTLB before the old frames are reused.
    pub fn redirect(&self, frames: &mut impl Frames, iova: u64, length: u64, frame: u64, rights: u8) -> u64 {
        self.replace(frames, iova, length, self.format.leaf(frame & ADDRESS, rights))
    }

    /// Put `entry` in place of every present leaf entry of the range.
    fn replace(&self, frames: &mut impl Frames, iova: u64, length: u64, entry: u64) -> u64 {
        if self.check(iova, length).is_err() { return 0; }
        let mut changed = 0;
        for (at, entries) in Self::pieces(iova, length) {
            let Ok(table) = self.leaf_table(frames, at, false) else { continue };
            let before = changed;
            for i in entries.clone() {
                if self.format.present(frames.read(table, i)) { frames.write(table, i, entry); changed += 1; }
            }
            if changed > before { frames.sync(table, entries.start, entries.end - 1); }
        }
        changed
    }

    /// What the device reaches at `iova`: frame and rights.
    pub fn translate(&self, frames: &mut impl Frames, iova: u64) -> Option<(u64, u8)> {
        if iova >= self.limit() { return None; }
        let table = self.leaf_table(frames, iova & !(PAGE - 1), false).ok()?;
        let entry = frames.read(table, Self::index(iova, 1));
        self.format.present(entry).then(|| ((entry & ADDRESS) | (iova & (PAGE - 1)), self.format.rights(entry)))
    }
}
