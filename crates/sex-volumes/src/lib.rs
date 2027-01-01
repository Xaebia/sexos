// SPDX-License-Identifier: GPL-3.0-only
//! Other systems' filesystems, as Files sees them: FAT12/16/32, exFAT and ext4 (with
//! extents) read and write; ext2/3, btrfs and NTFS read only. USB sticks, SD cards and disks from other machines mount
//! under `/media`; until USB mass storage lands, an image file on the SexOS filesystem
//! stands in for the stick.
//!
//! A volume holds no device. Each call is handed the disk, so Files can lend a volume a
//! file of its own filesystem (a loop mount) or a block device without the volume
//! outliving or owning either. Volumes keep only geometry and small caches they can
//! always rebuild by reading the disk again.
#![cfg_attr(not(test), no_std)]
extern crate alloc;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

pub mod partition;
pub mod fat;
pub mod exfat;
pub mod ext4;
pub mod ntfs;
pub mod diagnose;
pub mod btrfs;
pub(crate) mod fast;
mod lzo;

pub const SECTOR: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The disk refused a read or write.
    Io,
    /// The on-disk structures don't add up.
    Corrupt,
    NotFound,
    Exists,
    NotDir,
    IsDir,
    NotEmpty,
    /// A name this filesystem can't hold (too long, a forbidden character, empty).
    Name,
    NoSpace,
    /// This filesystem is mounted read only, or SexOS only reads this kind.
    ReadOnly,
    /// A feature of this volume SexOS doesn't read yet (compression, encryption...).
    Unsupported,
    TooBig,
}
pub type Result<T> = core::result::Result<T, Error>;

/// Whole 512-byte sectors. `buf.len()` is always a multiple of [`SECTOR`].
pub trait Disk {
    fn sectors(&self) -> u64;
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()>;
    fn write(&mut self, lba: u64, buf: &[u8]) -> Result<()>;
    fn flush(&mut self) -> Result<()>;
}

/// A run of sectors of a disk: one partition.
pub struct Slice<'a> { pub disk: &'a mut dyn Disk, pub start: u64, pub len: u64 }
impl Disk for Slice<'_> {
    fn sectors(&self) -> u64 { self.len }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
        let count = (buf.len() / SECTOR) as u64;
        if lba.checked_add(count).is_none_or(|end| end > self.len) { return Err(Error::Io); }
        let phys = self.start.checked_add(lba).ok_or(Error::Io)?;
        self.disk.read(phys, buf)
    }
    fn write(&mut self, lba: u64, buf: &[u8]) -> Result<()> {
        let count = (buf.len() / SECTOR) as u64;
        if lba.checked_add(count).is_none_or(|end| end > self.len) { return Err(Error::Io); }
        let phys = self.start.checked_add(lba).ok_or(Error::Io)?;
        self.disk.write(phys, buf)
    }
    fn flush(&mut self) -> Result<()> { self.disk.flush() }
}

/// A disk that can only be read: every write is refused before it reaches the device.
pub struct NoWrite<'a>(pub &'a mut dyn Disk);
impl Disk for NoWrite<'_> {
    fn sectors(&self) -> u64 { self.0.sectors() }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> { self.0.read(lba, buf) }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
    fn flush(&mut self) -> Result<()> { Ok(()) }
}

/// Sectors a locked volume "wrote", kept in memory only. Linux volumes on removable
/// disks are mounted and used through [`Shadowed`]: a journal Linux left unfinished is
/// replayed into this, so reads see what Linux would show, while the device itself is
/// never written. Bounded: past [`Shadow::MAX`] sectors a write fails as read only.
#[derive(Default)]
pub struct Shadow(alloc::collections::BTreeMap<u64, Box<[u8; SECTOR]>>);
impl Shadow {
    /// 64 MiB, more than any journal replay needs.
    pub const MAX: usize = 128 * 1024;
    pub fn sectors(&self) -> usize { self.0.len() }
}
/// A disk seen through a [`Shadow`]: reads come from the shadow where it holds a sector,
/// writes go only to the shadow. Holds no way to write the disk underneath.
pub struct Shadowed<'a> { disk: NoWrite<'a>, shadow: &'a mut Shadow }
impl<'a> Shadowed<'a> {
    pub fn new(disk: &'a mut dyn Disk, shadow: &'a mut Shadow) -> Self { Self { disk: NoWrite(disk), shadow } }
}
impl Disk for Shadowed<'_> {
    fn sectors(&self) -> u64 { self.disk.sectors() }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
        self.disk.read(lba, buf)?;
        let n = (buf.len() / SECTOR) as u64;
        for (at, s) in self.shadow.0.range(lba..lba.saturating_add(n)) {
            let i = (at - lba) as usize * SECTOR;
            buf[i..i + SECTOR].copy_from_slice(&s[..]);
        }
        Ok(())
    }
    fn write(&mut self, lba: u64, buf: &[u8]) -> Result<()> {
        let n = buf.len() / SECTOR;
        if lba.checked_add(n as u64).is_none_or(|end| end > self.sectors()) { return Err(Error::Io); }
        if self.shadow.0.len().saturating_add(n) > Shadow::MAX { return Err(Error::ReadOnly); }
        for (k, c) in buf.chunks_exact(SECTOR).enumerate() {
            self.shadow.0.insert(lba + k as u64, Box::new(c.try_into().unwrap()));
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> { Ok(()) }
}

/// Reads `buf.len()` bytes at byte `offset`, whatever the alignment.
pub fn read_bytes(disk: &mut dyn Disk, offset: u64, buf: &mut [u8]) -> Result<()> {
    let mut sector = [0u8; SECTOR];
    let mut done = 0;
    while done < buf.len() {
        let at = offset.checked_add(done as u64).ok_or(Error::Io)?;
        let (lba, within) = (at / SECTOR as u64, (at % SECTOR as u64) as usize);
        let left = buf.len() - done;
        if within == 0 && left >= SECTOR {
            let whole = left / SECTOR * SECTOR;
            disk.read(lba, &mut buf[done..done + whole])?;
            done += whole;
        } else {
            disk.read(lba, &mut sector)?;
            let take = (SECTOR - within).min(left);
            buf[done..done + take].copy_from_slice(&sector[within..within + take]);
            done += take;
        }
    }
    Ok(())
}
/// Writes `data` at byte `offset`, reading first any sector it only partly covers.
pub fn write_bytes(disk: &mut dyn Disk, offset: u64, data: &[u8]) -> Result<()> {
    let mut sector = [0u8; SECTOR];
    let mut done = 0;
    while done < data.len() {
        let at = offset.checked_add(done as u64).ok_or(Error::Io)?;
        let (lba, within) = (at / SECTOR as u64, (at % SECTOR as u64) as usize);
        let left = data.len() - done;
        if within == 0 && left >= SECTOR {
            let whole = left / SECTOR * SECTOR;
            disk.write(lba, &data[done..done + whole])?;
            done += whole;
        } else {
            disk.read(lba, &mut sector)?;
            let take = (SECTOR - within).min(left);
            sector[within..within + take].copy_from_slice(&data[done..done + take]);
            disk.write(lba, &sector)?;
            done += take;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { File, Dir }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub kind: Kind,
    pub size: u64,
    /// Seconds since 1970 UTC, 0 when the volume doesn't say.
    pub mtime: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry { pub name: String, pub kind: Kind, pub size: u64 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format { Fat12, Fat16, Fat32, ExFat, Ext4, Ntfs, Btrfs }
impl Format {
    pub fn name(self) -> &'static str {
        match self { Format::Fat12 => "FAT12", Format::Fat16 => "FAT16", Format::Fat32 => "FAT32", Format::ExFat => "exFAT", Format::Ext4 => "ext4", Format::Ntfs => "NTFS", Format::Btrfs => "btrfs" }
    }
}

/// One mounted filesystem. Paths are UTF-8 bytes relative to the volume's root, split
/// on `/`; a leading `/` and empty parts are ignored, `.` and `..` are refused.
/// Every write leaves the volume consistent for the other system once `sync` returns.
pub trait Volume {
    fn format(&self) -> Format;
    /// The volume's own name, if it has one.
    fn label(&self) -> String;
    fn read_only(&self) -> bool;
    /// The time, Unix seconds, to stamp on what changes from now on.
    fn set_now(&mut self, _unix: u64) {}
    /// (total bytes, free bytes).
    fn statfs(&mut self, disk: &mut dyn Disk) -> Result<(u64, u64)>;
    fn stat(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Stat>;
    fn list(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Vec<Entry>>;
    fn read(&mut self, disk: &mut dyn Disk, path: &[u8], offset: u64, buf: &mut [u8]) -> Result<usize>;
    /// Where a file's bytes from `offset` on lie on the disk, for a drive that writes them
    /// straight into a program: (disk byte, bytes) runs, one after another, at most `len`
    /// bytes in all. They end early where the disk doesn't hold the bytes as they are (a
    /// hole, a compressed or inline piece) and at the end of the file.
    fn extents(&mut self, _disk: &mut dyn Disk, _path: &[u8], _offset: u64, _len: u64) -> Result<Vec<(u64, u64)>> { Err(Error::Unsupported) }
    fn write(&mut self, _disk: &mut dyn Disk, _path: &[u8], _offset: u64, _data: &[u8]) -> Result<usize> { Err(Error::ReadOnly) }
    fn create(&mut self, _disk: &mut dyn Disk, _path: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
    fn mkdir(&mut self, _disk: &mut dyn Disk, _path: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
    /// A file, or an empty directory.
    fn remove(&mut self, _disk: &mut dyn Disk, _path: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
    /// Within this volume; `to` must not exist.
    fn rename(&mut self, _disk: &mut dyn Disk, _from: &[u8], _to: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
    fn truncate(&mut self, _disk: &mut dyn Disk, _path: &[u8], _len: u64) -> Result<()> { Err(Error::ReadOnly) }
    fn sync(&mut self, disk: &mut dyn Disk) -> Result<()> { disk.flush() }
}

/// The parts of a path, refusing `.`, `..` and NUL.
pub fn parts(path: &[u8]) -> Result<Vec<&[u8]>> {
    let mut out = Vec::new();
    for p in path.split(|b| *b == b'/').filter(|p| !p.is_empty()) {
        if p == b"." || p == b".." || p.contains(&0) { return Err(Error::Name); }
        out.push(p);
    }
    Ok(out)
}
/// The parent's parts and the last name; the root has no last name.
pub fn split_last(path: &[u8]) -> Result<(Vec<&[u8]>, &[u8])> {
    let mut p = parts(path)?;
    let last = p.pop().ok_or(Error::Name)?;
    Ok((p, last))
}

/// Recognises the filesystem starting at sector 0 of `disk`.
pub fn probe(disk: &mut dyn Disk) -> Result<Box<dyn Volume>> {
    let mut boot = [0u8; SECTOR];
    disk.read(0, &mut boot)?;
    if &boot[3..11] == b"EXFAT   " { return Ok(Box::new(exfat::ExFat::mount(disk)?)); }
    if &boot[3..11] == b"NTFS    " { return Ok(Box::new(ntfs::Ntfs::mount(disk)?)); }
    if disk.sectors() > 3 {
        let mut sb = [0u8; SECTOR];
        disk.read(2, &mut sb)?;
        if u16::from_le_bytes([sb[56], sb[57]]) == 0xEF53 { return Ok(Box::new(ext4::Ext4::mount(disk)?)); }
    }
    if disk.sectors() > 0x10000 / SECTOR as u64 + 8 {
        let mut sb = [0u8; SECTOR];
        disk.read(0x10000 / SECTOR as u64, &mut sb)?;
        if &sb[0x40..0x48] == b"_BHRfS_M" { return Ok(Box::new(btrfs::Btrfs::mount(disk)?)); }
    }
    if boot[510] == 0x55 && boot[511] == 0xAA && fat::looks_like_fat(&boot) { return Ok(Box::new(fat::Fat::mount(disk)?)); }
    Err(Error::Unsupported)
}

/// A volume found on a disk, and where.
pub struct Found {
    pub start: u64,
    pub len: u64,
    pub volume: Box<dyn Volume>,
    /// Some: mounted locked, through [`Shadowed`] with this shadow; every later use must
    /// go through it too.
    pub shadow: Option<Shadow>,
}

/// Every volume SexOS can read on a disk: the partitions of an MBR or GPT disk, or the
/// whole disk when it has no partition table (a "superfloppy" stick).
pub fn scan(disk: &mut dyn Disk) -> Result<Vec<Found>> { scan_guarded(disk, |_| false) }

/// [`scan`], but a volume whose magic (see [`diagnose::sniff`]) names a kind `lock`
/// picks is mounted locked: through [`Shadowed`], so nothing, mount included, can write
/// to the disk. It comes back with its [`Shadow`].
pub fn scan_guarded(disk: &mut dyn Disk, lock: impl Fn(&str) -> bool) -> Result<Vec<Found>> {
    let mut found = Vec::new();
    let sectors = disk.sectors();
    let one = |d: &mut dyn Disk| -> Option<(Box<dyn Volume>, Option<Shadow>)> {
        if lock(diagnose::sniff(&mut NoWrite(&mut *d))) {
            let mut shadow = Shadow::default();
            let v = probe(&mut Shadowed::new(d, &mut shadow)).ok()?;
            Some((v, Some(shadow)))
        } else {
            probe(d).ok().map(|v| (v, None))
        }
    };
    // A FAT boot sector also ends in 55 AA, so try the whole disk as a volume first.
    if let Some((volume, shadow)) = one(disk) { found.push(Found { start: 0, len: sectors, volume, shadow }); return Ok(found); }
    for p in partition::table(disk)? {
        let mut slice = Slice { disk: &mut *disk, start: p.start, len: p.len };
        if let Some((volume, shadow)) = one(&mut slice) { found.push(Found { start: p.start, len: p.len, volume, shadow }); }
    }
    Ok(found)
}

/// Partitions encrypted with BitLocker (Windows device encryption): their first sector
/// names "-FVE-FS-" where a filesystem would name itself. They cannot be opened without
/// the recovery key; this only finds them, so the person learns why Windows' files are
/// not under /media. (start, len) in sectors.
pub fn bitlocker(disk: &mut dyn Disk) -> Result<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    let mut sector = [0u8; 512];
    for p in partition::table(disk)? {
        if p.len == 0 || disk.read(p.start, &mut sector).is_err() { continue; }
        if &sector[3..11] == b"-FVE-FS-" { out.push((p.start, p.len)); }
    }
    Ok(out)
}

/// Little-endian fields.
pub(crate) fn le16(b: &[u8], at: usize) -> u16 { u16::from_le_bytes([b[at], b[at + 1]]) }
pub(crate) fn le32(b: &[u8], at: usize) -> u32 { u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) }
pub(crate) fn le64(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) }

/// Days from 1970-01-01 to a civil date (proleptic Gregorian).
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}
