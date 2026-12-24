// SPDX-License-Identifier: GPL-3.0-only
//! Virtual disk containers, read-only: raw, qcow2, VHD, VHDX and VMDK.

use alloc::vec::Vec;
use core::cell::RefCell;

use crate::part::{self, FsKind, Partition, Slice};
use crate::util::{be32, be64, le16, le32, le64, read_exact, read_padded, read_vec};
use crate::{ByteSource, Error, IoError, Kind, Result};

/// The container a [`BlockDevice`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Raw,
    Qcow2,
    Vhd,
    Vhdx,
    Vmdk,
}

impl Format {
    pub fn kind(self) -> Kind {
        match self {
            Format::Raw => Kind::Raw,
            Format::Qcow2 => Kind::Qcow2,
            Format::Vhd => Kind::Vhd,
            Format::Vhdx => Kind::Vhdx,
            Format::Vmdk => Kind::Vmdk,
        }
    }
}

/// Upper bound on VMDK grain size (16 MiB) to prevent OOM when allocating decompression buffers.
const MAX_VMDK_GRAIN: u64 = 16 * 1024 * 1024;
/// Upper bound on VMDK embedded descriptor bytes scanned on open (64 KiB).
const MAX_VMDK_DESC: u64 = 64 * 1024;
/// Upper bound on VHD dynamic block size (256 MiB, matching VHDX).
const MAX_VHD_BLOCK: u64 = 256 * 1024 * 1024;
/// Upper bound on VHDX region / metadata table entries (per spec).
const MAX_VHDX_ENTRIES: usize = 2047;

#[inline]
fn to_usize(v: u64, msg: &'static str) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::Corrupt(msg))
}

/// Container formats recognised by their signatures (raw has none).
pub(crate) fn detect<S: ByteSource + ?Sized>(src: &S) -> Result<Option<Format>> {
    let head = read_padded(src, 0, 512)?;
    if head.starts_with(b"QFI\xfb") {
        return Ok(Some(Format::Qcow2));
    }
    if head.starts_with(b"vhdxfile") {
        return Ok(Some(Format::Vhdx));
    }
    if head.starts_with(b"KDMV") || head.starts_with(b"# Disk DescriptorFile") {
        return Ok(Some(Format::Vmdk));
    }
    if head.starts_with(b"conectix") {
        return Ok(Some(Format::Vhd));
    }
    if src.len() >= 1024 {
        let foot = read_vec(src, src.len() - 512, 8)?;
        if foot.as_slice() == b"conectix" {
            return Ok(Some(Format::Vhd));
        }
    }
    Ok(None)
}

enum Inner {
    Raw,
    Qcow2(Qcow2),
    Vhd(Vhd),
    Vhdx(Vhdx),
    Vmdk(Vmdk),
}

/// A virtual disk seen as a run of bytes. Unallocated areas read as zeros.
/// It is a [`ByteSource`], so it can be handed to [`crate::Image::open`]
/// again (an ISO inside a qcow2) or to filesystem code through
/// [`BlockDevice::slice`].
pub struct BlockDevice<S> {
    src: S,
    format: Format,
    inner: Inner,
    size: u64,
    sector: u32,
}

impl<S: ByteSource> BlockDevice<S> {
    /// Detects the container (raw when nothing else matches).
    pub fn open(src: S) -> Result<Self> {
        let f = detect(&src)?.unwrap_or(Format::Raw);
        Self::open_as(src, f)
    }

    pub fn open_as(src: S, format: Format) -> Result<Self> {
        let (inner, size, sector) = match format {
            Format::Raw => (Inner::Raw, src.len(), 512),
            Format::Qcow2 => {
                let q = Qcow2::open(&src)?;
                let s = q.size;
                (Inner::Qcow2(q), s, 512)
            }
            Format::Vhd => {
                let v = Vhd::open(&src)?;
                let s = v.size;
                (Inner::Vhd(v), s, 512)
            }
            Format::Vhdx => {
                let v = Vhdx::open(&src)?;
                let (s, ss) = (v.size, v.sector);
                (Inner::Vhdx(v), s, ss)
            }
            Format::Vmdk => {
                let v = Vmdk::open(&src)?;
                let s = v.size;
                (Inner::Vmdk(v), s, 512)
            }
        };
        Ok(BlockDevice { src, format, inner, size, sector })
    }

    pub fn format(&self) -> Format {
        self.format
    }
    /// Size of the virtual disk in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Logical sector size the disk presents (512, or what a VHDX declares).
    pub fn sector_size(&self) -> u32 {
        self.sector
    }
    pub fn source(&self) -> &S {
        &self.src
    }
    pub fn into_source(self) -> S {
        self.src
    }

    /// Read virtual-disk bytes at `offset`; returns how many were read (fewer at
    /// cluster boundaries, 0 at the end).
    pub fn read(&self, offset: u64, buf: &mut [u8]) -> Result<usize> {
        if offset >= self.size || buf.is_empty() {
            return Ok(0);
        }
        let max = to_usize((self.size - offset).min(buf.len() as u64), "read length overflow")?;
        let buf = buf.get_mut(..max).ok_or(Error::Corrupt("read length overflow"))?;
        let mut done = 0usize;
        while done < buf.len() {
            let at = offset.checked_add(done as u64).ok_or(Error::Corrupt("read offset overflow"))?;
            let b = buf.get_mut(done..).ok_or(Error::Corrupt("read offset overflow"))?;
            let n = match &self.inner {
                Inner::Raw => {
                    let n = self.src.read_at(at, b)?;
                    if n == 0 {
                        return Err(Error::Corrupt("image ends early"));
                    }
                    n
                }
                Inner::Qcow2(q) => q.read(&self.src, at, b)?,
                Inner::Vhd(v) => v.read(&self.src, at, b)?,
                Inner::Vhdx(v) => v.read(&self.src, at, b)?,
                Inner::Vmdk(v) => v.read(&self.src, at, b)?,
            };
            if n == 0 || n > b.len() {
                return Err(Error::Corrupt("short or invalid read"));
            }
            done = done.checked_add(n).ok_or(Error::Corrupt("read length overflow"))?;
        }
        Ok(done)
    }

    /// The partitions of an MBR or GPT disk (empty when the disk has no table).
    /// Tables are read in 512-byte sectors.
    pub fn partitions(&self) -> Result<Vec<Partition>> {
        if self.sector != 512 {
            return Err(Error::Unsupported("partition tables on 4096-byte-sector disks"));
        }
        part::read_partitions(self)
    }

    /// One partition as its own byte source, for filesystem code.
    pub fn slice(&self, p: &Partition) -> Slice<'_, Self> {
        Slice::new(self, p.offset, p.len)
    }

    /// The filesystem written straight onto the disk, if there is no table.
    pub fn filesystem(&self) -> FsKind {
        part::probe_filesystem(self, 0, self.size)
    }
}

impl<S: ByteSource> ByteSource for BlockDevice<S> {
    fn len(&self) -> u64 {
        self.size
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> core::result::Result<usize, IoError> {
        self.read(offset, buf).map_err(crate::util::io_err)
    }
}

fn zero(buf: &mut [u8], n: usize) -> Result<usize> {
    buf.get_mut(..n).ok_or(Error::Corrupt("read length overflow"))?.fill(0);
    Ok(n)
}

// ---------------------------------------------------------------- qcow2

struct Qcow2 {
    size: u64,
    cluster_bits: u32,
    l1_offset: u64,
    l1_size: u64,
    /// Last decompressed cluster: (host offset of the compressed data, bytes).
    cache: RefCell<Option<(u64, Vec<u8>)>>,
}

const QCOW_OFFSET_MASK: u64 = 0x00ff_ffff_ffff_fe00;

impl Qcow2 {
    fn open<S: ByteSource + ?Sized>(src: &S) -> Result<Self> {
        if src.len() < 72 {
            return Err(Error::Corrupt("qcow2 header too short"));
        }
        let h = read_padded(src, 0, 112)?;
        let version = be32(&h, 4);
        if version != 2 && version != 3 {
            return Err(Error::Unsupported("qcow2 version"));
        }
        if version == 3 && src.len() < 104 {
            return Err(Error::Corrupt("qcow2 header too short"));
        }
        if be64(&h, 8) != 0 {
            return Err(Error::Unsupported("qcow2 images with a backing file"));
        }
        let cluster_bits = be32(&h, 20);
        if !(9..=21).contains(&cluster_bits) {
            return Err(Error::Corrupt("qcow2 cluster size"));
        }
        let size = be64(&h, 24);
        if be32(&h, 32) != 0 {
            return Err(Error::Unsupported("encrypted qcow2 images"));
        }
        let l1_size = u64::from(be32(&h, 36));
        let l1_offset = be64(&h, 40);
        if version == 3 {
            let incompat = be64(&h, 72);
            if incompat & (1 << 2) != 0 {
                return Err(Error::Unsupported("qcow2 with an external data file"));
            }
            if incompat & (1 << 3) != 0 && be32(&h, 100) > 104 && h.get(104).copied().unwrap_or(0) != 0 {
                return Err(Error::Unsupported("qcow2 compressed with zstd"));
            }
            if incompat & (1 << 4) != 0 {
                return Err(Error::Unsupported("qcow2 with subclusters"));
            }
            if incompat & !0x1f != 0 {
                return Err(Error::Unsupported("qcow2 feature"));
            }
        }
        let cs = 1u64 << cluster_bits;
        let per_l2 = cs / 8;
        let need = size.div_ceil(cs).div_ceil(per_l2);
        let l1_bytes = l1_size.checked_mul(8).ok_or(Error::Corrupt("qcow2 L1 table"))?;
        if l1_size < need || (l1_size > 0 && (l1_offset == 0 || l1_offset & (cs - 1) != 0)) || l1_offset.checked_add(l1_bytes).is_none_or(|e| e > src.len()) {
            return Err(Error::Corrupt("qcow2 L1 table"));
        }
        Ok(Qcow2 { size, cluster_bits, l1_offset, l1_size, cache: RefCell::new(None) })
    }

    fn read<S: ByteSource + ?Sized>(&self, src: &S, off: u64, buf: &mut [u8]) -> Result<usize> {
        let cb = self.cluster_bits;
        let cs = 1u64 << cb;
        let cs_usize = to_usize(cs, "qcow2 cluster size")?;
        let within = off & (cs - 1);
        let n = to_usize((cs - within).min(buf.len() as u64), "qcow2 read length")?;
        let idx = off >> cb;
        let per_l2 = cs / 8;
        let l1i = idx / per_l2;
        if l1i >= self.l1_size {
            return zero(buf, n);
        }
        let mut e = [0u8; 8];
        let l1_entry_off = l1i.checked_mul(8).and_then(|o| self.l1_offset.checked_add(o)).ok_or(Error::Corrupt("qcow2 L1 table"))?;
        read_exact(src, l1_entry_off, &mut e)?;
        let l2 = u64::from_be_bytes(e) & QCOW_OFFSET_MASK;
        if l2 == 0 {
            return zero(buf, n);
        }
        if l2 & (cs - 1) != 0 {
            return Err(Error::Corrupt("qcow2 L2 table alignment"));
        }
        let l2_entry_off = (idx % per_l2).checked_mul(8).and_then(|o| l2.checked_add(o)).ok_or(Error::Corrupt("qcow2 L2 table"))?;
        read_exact(src, l2_entry_off, &mut e)?;
        let l2e = u64::from_be_bytes(e);
        if l2e & (1 << 62) != 0 {
            let cbits = cb.checked_sub(8).ok_or(Error::Corrupt("qcow2 cluster size"))?;
            let x = 62u32.checked_sub(cbits).ok_or(Error::Corrupt("qcow2 cluster size"))?;
            let host_mask = 1u64.checked_shl(x).ok_or(Error::Corrupt("qcow2 cluster size"))? - 1;
            let host = l2e & host_mask;
            let sec_mask = 1u64.checked_shl(cbits).ok_or(Error::Corrupt("qcow2 cluster size"))? - 1;
            let sectors = ((l2e >> x) & sec_mask).checked_add(1).ok_or(Error::Corrupt("qcow2 compressed cluster"))?;
            let raw_csize = sectors
                .checked_mul(512)
                .and_then(|b| b.checked_sub(host & 511))
                .ok_or(Error::Corrupt("qcow2 compressed cluster"))?;
            let max_csize = cs.checked_mul(2).ok_or(Error::Corrupt("qcow2 cluster size"))?;
            if host == 0 || raw_csize == 0 || raw_csize > max_csize {
                return Err(Error::Corrupt("qcow2 compressed cluster"));
            }
            let _ = host.checked_add(raw_csize).ok_or(Error::Corrupt("qcow2 compressed cluster"))?;
            let csize = to_usize(raw_csize, "qcow2 compressed cluster")?;
            let mut cache = self.cache.borrow_mut();
            let c = match &mut *cache {
                Some((h, data)) if *h == host => data,
                slot => {
                    let avail = to_usize(
                        src.len().checked_sub(host).ok_or(Error::Corrupt("qcow2 compressed cluster"))?.min(csize as u64),
                        "qcow2 compressed cluster",
                    )?;
                    if avail == 0 {
                        return Err(Error::Corrupt("qcow2 compressed cluster"));
                    }
                    let data = read_vec(src, host, avail)?;
                    let mut out = miniz_oxide::inflate::decompress_to_vec_with_limit(&data, cs_usize)
                        .map_err(|_| Error::Corrupt("qcow2 compressed cluster"))?;
                    if out.len() > cs_usize {
                        return Err(Error::Corrupt("qcow2 compressed cluster"));
                    }
                    out.resize(cs_usize, 0);
                    &slot.insert((host, out)).1
                }
            };
            let within_usize = to_usize(within, "qcow2 cluster offset")?;
            let slice_end = within_usize.checked_add(n).ok_or(Error::Corrupt("qcow2 cluster offset"))?;
            let slice = c.get(within_usize..slice_end).ok_or(Error::Corrupt("qcow2 compressed cluster"))?;
            buf.get_mut(..n).ok_or(Error::Corrupt("qcow2 buffer"))?.copy_from_slice(slice);
            return Ok(n);
        }
        let host = l2e & QCOW_OFFSET_MASK;
        if host == 0 || l2e & 1 != 0 {
            return zero(buf, n);
        }
        if host & (cs - 1) != 0 {
            return Err(Error::Corrupt("qcow2 cluster alignment"));
        }
        let data_off = host.checked_add(within).ok_or(Error::Corrupt("qcow2 cluster offset"))?;
        let dst = buf.get_mut(..n).ok_or(Error::Corrupt("qcow2 buffer"))?;
        read_exact(src, data_off, dst)?;
        Ok(n)
    }
}

// ---------------------------------------------------------------- VHD

struct Vhd {
    size: u64,
    /// Dynamic disks: (BAT offset, entries, block size).
    dynamic: Option<(u64, u64, u64)>,
}

fn vhd_footer_ok(f: &[u8]) -> bool {
    let Some(f) = f.get(..512) else { return false };
    if !f.starts_with(b"conectix") {
        return false;
    }
    let sum = f.iter().enumerate().filter(|(i, _)| !(64..68).contains(i)).fold(0u32, |s, (_, b)| s.wrapping_add(*b as u32));
    !sum == be32(f, 64)
}

impl Vhd {
    fn open<S: ByteSource + ?Sized>(src: &S) -> Result<Self> {
        let len = src.len();
        if len < 512 {
            return Err(Error::Corrupt("VHD image too short"));
        }
        let tail = read_vec(src, len - 512, 512)?;
        let head = read_padded(src, 0, 512)?;
        let f = if vhd_footer_ok(&tail) {
            tail
        } else if vhd_footer_ok(&head) {
            head
        } else {
            return Err(Error::Corrupt("VHD footer checksum"));
        };
        let size = be64(&f, 48);
        match be32(&f, 60) {
            2 => {
                if size > len.saturating_sub(512) {
                    return Err(Error::Corrupt("VHD shorter than its size"));
                }
                Ok(Vhd { size, dynamic: None })
            }
            3 => {
                let dh_off = be64(&f, 16);
                if dh_off.checked_add(1024).is_none_or(|e| e > len) {
                    return Err(Error::Corrupt("VHD dynamic header"));
                }
                let dh = read_vec(src, dh_off, 1024)?;
                if !dh.starts_with(b"cxsparse") {
                    return Err(Error::Corrupt("VHD dynamic header"));
                }
                let bat = be64(&dh, 16);
                let entries = u64::from(be32(&dh, 28));
                let block = u64::from(be32(&dh, 32));
                if !block.is_power_of_two() || !(512..=MAX_VHD_BLOCK).contains(&block) || entries < size.div_ceil(block) {
                    return Err(Error::Corrupt("VHD block table"));
                }
                let bat_bytes = entries.checked_mul(4).ok_or(Error::Corrupt("VHD block table"))?;
                if (entries > 0 && (bat == 0 || bat % 512 != 0)) || bat.checked_add(bat_bytes).is_none_or(|e| e > len) {
                    return Err(Error::Corrupt("VHD block table"));
                }
                Ok(Vhd { size, dynamic: Some((bat, entries, block)) })
            }
            4 => Err(Error::Unsupported("differencing VHD (needs its parent)")),
            _ => Err(Error::Unsupported("VHD disk type")),
        }
    }

    fn read<S: ByteSource + ?Sized>(&self, src: &S, off: u64, buf: &mut [u8]) -> Result<usize> {
        let Some((bat, entries, bs)) = self.dynamic else {
            let n = src.read_at(off, buf)?;
            return if n == 0 { Err(Error::Corrupt("image ends early")) } else { Ok(n) };
        };
        let bi = off / bs;
        let within = off % bs;
        let n = to_usize((bs - within).min(buf.len() as u64), "VHD read length")?;
        if bi >= entries {
            return zero(buf, n);
        }
        let mut e = [0u8; 4];
        let bat_off = bi.checked_mul(4).and_then(|o| bat.checked_add(o)).ok_or(Error::Corrupt("VHD block table"))?;
        read_exact(src, bat_off, &mut e)?;
        let sector = u32::from_be_bytes(e);
        if sector == u32::MAX {
            return zero(buf, n);
        }
        let bitmap = (bs / 512).div_ceil(8).checked_next_multiple_of(512).ok_or(Error::Corrupt("VHD block size"))?;
        let data_off = u64::from(sector)
            .checked_mul(512)
            .and_then(|o| o.checked_add(bitmap))
            .and_then(|o| o.checked_add(within))
            .ok_or(Error::Corrupt("VHD block offset"))?;
        let dst = buf.get_mut(..n).ok_or(Error::Corrupt("VHD buffer"))?;
        read_exact(src, data_off, dst)?;
        Ok(n)
    }
}

// ---------------------------------------------------------------- VHDX

/// CRC-32C (Castagnoli), as VHDX checksums its headers.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
        }
    }
    !c
}

const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> [u8; 16] {
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    let c = c.to_le_bytes();
    [a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]
}

pub(crate) const VHDX_BAT: [u8; 16] = guid(0x2DC27766, 0xF623, 0x4200, [0x9D, 0x64, 0x11, 0x5E, 0x9B, 0xFD, 0x4A, 0x08]);
pub(crate) const VHDX_META: [u8; 16] = guid(0x8B7CA206, 0x4790, 0x4B9A, [0xB8, 0xFE, 0x57, 0x5F, 0x05, 0x0F, 0x88, 0x6E]);
pub(crate) const VHDX_FILE_PARAMS: [u8; 16] = guid(0xCAA16737, 0xFA36, 0x4D43, [0xB3, 0xB6, 0x33, 0xF0, 0xAA, 0x44, 0xE7, 0x6B]);
pub(crate) const VHDX_DISK_SIZE: [u8; 16] = guid(0x2FA54224, 0xCD1B, 0x4876, [0xB2, 0x11, 0x5D, 0xBE, 0xD8, 0x3B, 0xF4, 0xB8]);
pub(crate) const VHDX_LOGICAL_SECTOR: [u8; 16] = guid(0x8141BF1D, 0xA96F, 0x4709, [0xBA, 0x47, 0xF2, 0x33, 0xA8, 0xFA, 0xAB, 0x5F]);

struct Vhdx {
    size: u64,
    sector: u32,
    block: u64,
    chunk_ratio: u64,
    bat: u64,
    bat_len: u64,
}

impl Vhdx {
    fn open<S: ByteSource + ?Sized>(src: &S) -> Result<Self> {
        const KB: u64 = 1024;
        const REGION_BYTES: u64 = 64 * KB;
        let region_len = to_usize(REGION_BYTES, "VHDX region table")?;
        let mut best: Option<(u64, Vec<u8>)> = None;
        for at in [64 * KB, 128 * KB] {
            if at.checked_add(4096).is_none_or(|e| e > src.len()) {
                continue;
            }
            let Ok(mut h) = read_vec(src, at, 4096) else { continue };
            if !h.starts_with(b"head") {
                continue;
            }
            let sum = le32(&h, 4);
            if let Some(c) = h.get_mut(4..8) {
                c.fill(0);
            }
            if crc32c(&h) != sum {
                continue;
            }
            let seq = le64(&h, 8);
            if best.as_ref().is_none_or(|b| seq > b.0) {
                best = Some((seq, h));
            }
        }
        let (_, h) = best.ok_or(Error::Corrupt("no valid VHDX header"))?;
        if h.get(48..64).is_none_or(|g| g.iter().any(|&b| b != 0)) {
            return Err(Error::Unsupported("VHDX with a log to replay (not shut down cleanly)"));
        }
        let mut regions: Option<Vec<u8>> = None;
        for at in [192 * KB, 256 * KB] {
            if at.checked_add(REGION_BYTES).is_none_or(|e| e > src.len()) {
                continue;
            }
            let Ok(mut r) = read_vec(src, at, region_len) else { continue };
            if !r.starts_with(b"regi") {
                continue;
            }
            let sum = le32(&r, 4);
            if let Some(c) = r.get_mut(4..8) {
                c.fill(0);
            }
            if crc32c(&r) == sum {
                regions = Some(r);
                break;
            }
        }
        let r = regions.ok_or(Error::Corrupt("no valid VHDX region table"))?;
        let region_count = to_usize(u64::from(le32(&r, 8)), "VHDX region table")?;
        if region_count > MAX_VHDX_ENTRIES {
            return Err(Error::Corrupt("VHDX region table"));
        }
        let (mut bat, mut meta) = (None, None);
        for i in 0..region_count {
            let start = i.checked_mul(32).and_then(|o| o.checked_add(16)).ok_or(Error::Corrupt("VHDX region table"))?;
            let end = start.checked_add(32).ok_or(Error::Corrupt("VHDX region table"))?;
            let e = r.get(start..end).ok_or(Error::Corrupt("VHDX region table"))?;
            let off = le64(e, 16);
            let len = u64::from(le32(e, 24));
            if e.starts_with(&VHDX_BAT) {
                bat = Some((off, len));
            } else if e.starts_with(&VHDX_META) {
                meta = Some((off, len));
            } else if le32(e, 28) & 1 != 0 {
                return Err(Error::Unsupported("VHDX required region"));
            }
        }
        let (bat, bat_len) = bat.ok_or(Error::Corrupt("VHDX has no block table"))?;
        let (meta, meta_len) = meta.ok_or(Error::Corrupt("VHDX has no metadata"))?;
        if bat == 0 || bat % 8 != 0 || bat_len < 8 || bat_len % 8 != 0 || bat.checked_add(bat_len).is_none_or(|e| e > src.len()) {
            return Err(Error::Corrupt("VHDX block table"));
        }
        if meta == 0 || meta_len < REGION_BYTES || meta.checked_add(meta_len).is_none_or(|e| e > src.len()) {
            return Err(Error::Corrupt("VHDX metadata table"));
        }
        let mt = read_vec(src, meta, region_len)?;
        if !mt.starts_with(b"metadata") {
            return Err(Error::Corrupt("VHDX metadata table"));
        }
        let meta_count = usize::from(le16(&mt, 10));
        if meta_count > MAX_VHDX_ENTRIES {
            return Err(Error::Corrupt("VHDX metadata table"));
        }
        let item = |id: &[u8; 16], len: usize| -> Result<Option<Vec<u8>>> {
            for i in 0..meta_count {
                let start = i.checked_mul(32).and_then(|o| o.checked_add(32)).ok_or(Error::Corrupt("VHDX metadata table"))?;
                let end = start.checked_add(32).ok_or(Error::Corrupt("VHDX metadata table"))?;
                let e = mt.get(start..end).ok_or(Error::Corrupt("VHDX metadata table"))?;
                if e.starts_with(id) {
                    let off = u64::from(le32(e, 16));
                    if off.checked_add(len as u64).is_none_or(|item_end| item_end > meta_len) {
                        return Err(Error::Corrupt("VHDX metadata item"));
                    }
                    let abs = meta.checked_add(off).ok_or(Error::Corrupt("VHDX metadata item"))?;
                    return Ok(Some(read_vec(src, abs, len)?));
                }
            }
            Ok(None)
        };
        let fp = item(&VHDX_FILE_PARAMS, 8)?.ok_or(Error::Corrupt("VHDX file parameters"))?;
        let block = u64::from(le32(&fp, 0));
        if le32(&fp, 4) & 2 != 0 {
            return Err(Error::Unsupported("differencing VHDX (needs its parent)"));
        }
        let size = le64(&item(&VHDX_DISK_SIZE, 8)?.ok_or(Error::Corrupt("VHDX disk size"))?, 0);
        let sector = item(&VHDX_LOGICAL_SECTOR, 4)?.map(|v| le32(&v, 0)).unwrap_or(512);
        if !block.is_power_of_two() || !(1 << 20..=256 << 20).contains(&block) || !matches!(sector, 512 | 4096) {
            return Err(Error::Corrupt("VHDX block or sector size"));
        }
        let chunk_ratio = (1u64 << 23)
            .checked_mul(u64::from(sector))
            .and_then(|v| v.checked_div(block))
            .filter(|&r| r > 0)
            .ok_or(Error::Corrupt("VHDX block or sector size"))?;
        if size > 0 {
            let last_bi = size.div_ceil(block) - 1;
            let last_idx = last_bi.checked_add(last_bi / chunk_ratio).ok_or(Error::Corrupt("VHDX block table"))?;
            let need_bat = last_idx.checked_add(1).and_then(|n| n.checked_mul(8)).ok_or(Error::Corrupt("VHDX block table"))?;
            if need_bat > bat_len {
                return Err(Error::Corrupt("VHDX block table too short"));
            }
        }
        Ok(Vhdx { size, sector, block, chunk_ratio, bat, bat_len })
    }

    fn read<S: ByteSource + ?Sized>(&self, src: &S, off: u64, buf: &mut [u8]) -> Result<usize> {
        let bi = off / self.block;
        let within = off % self.block;
        let n = to_usize((self.block - within).min(buf.len() as u64), "VHDX read length")?;
        let idx = bi.checked_add(bi / self.chunk_ratio).ok_or(Error::Corrupt("VHDX block table"))?;
        let entry_end = idx.checked_add(1).and_then(|i| i.checked_mul(8)).ok_or(Error::Corrupt("VHDX block table"))?;
        if entry_end > self.bat_len {
            return Err(Error::Corrupt("VHDX block table too short"));
        }
        let mut e = [0u8; 8];
        let entry_off = idx.checked_mul(8).and_then(|o| self.bat.checked_add(o)).ok_or(Error::Corrupt("VHDX block table"))?;
        read_exact(src, entry_off, &mut e)?;
        let e = u64::from_le_bytes(e);
        match e & 7 {
            6 => {
                let base = e & !0xF_FFFF;
                if base == 0 {
                    return Err(Error::Corrupt("VHDX block offset"));
                }
                let data_off = base.checked_add(within).ok_or(Error::Corrupt("VHDX block offset"))?;
                let dst = buf.get_mut(..n).ok_or(Error::Corrupt("VHDX buffer"))?;
                read_exact(src, data_off, dst)?;
                Ok(n)
            }
            7 => Err(Error::Unsupported("partially present VHDX block (needs its parent)")),
            _ => zero(buf, n),
        }
    }
}

// ---------------------------------------------------------------- VMDK

struct Vmdk {
    size: u64,
    grain: u64,
    gtes: u64,
    gd: u64,
    compressed: bool,
    cache: RefCell<Option<(u64, Vec<u8>)>>,
}

impl Vmdk {
    fn open<S: ByteSource + ?Sized>(src: &S) -> Result<Self> {
        let mut h = read_padded(src, 0, 512)?;
        if h.starts_with(b"# Disk DescriptorFile") {
            return Err(Error::Unsupported("VMDK descriptor with separate extent files"));
        }
        if !h.starts_with(b"KDMV") {
            return Err(Error::NotRecognized);
        }
        if src.len() < 512 {
            return Err(Error::Corrupt("VMDK header too short"));
        }
        if le64(&h, 56) == u64::MAX && src.len() >= 1024 {
            // streamOptimized: the real header is the footer near the end.
            let f = read_vec(src, src.len() - 1024, 512)?;
            if f.starts_with(b"KDMV") {
                h = f;
            }
        }
        let flags = le32(&h, 8);
        let desc_off = le64(&h, 28);
        let desc_len = le64(&h, 36);
        if desc_off > 0 && desc_len > 0 {
            let d_off = desc_off.checked_mul(512).ok_or(Error::Corrupt("VMDK descriptor offset"))?;
            let d_len = desc_len.checked_mul(512).ok_or(Error::Corrupt("VMDK descriptor length"))?;
            if d_off.checked_add(d_len).is_none_or(|e| e > src.len()) {
                return Err(Error::Corrupt("VMDK descriptor out of bounds"));
            }
            let read_len = to_usize(d_len.min(MAX_VMDK_DESC), "VMDK descriptor length")?;
            let d = read_vec(src, d_off, read_len)?;
            if let Some(p) = find(&d, b"parentCID=") {
                let v = d.get(p.saturating_add(10)..).unwrap_or(&[]);
                if !v.starts_with(b"ffffffff") {
                    return Err(Error::Unsupported("VMDK with a parent disk"));
                }
            }
        }
        let size = le64(&h, 12).checked_mul(512).ok_or(Error::Corrupt("VMDK capacity"))?;
        let grain = le64(&h, 20).checked_mul(512).ok_or(Error::Corrupt("VMDK grain size"))?;
        let gtes = u64::from(le32(&h, 44));
        let gd_sector = le64(&h, 56);
        let compressed = flags & (1 << 16) != 0;
        if compressed && le16(&h, 77) != 1 {
            return Err(Error::Unsupported("VMDK compression"));
        }
        if !grain.is_power_of_two() || !(4096..=MAX_VMDK_GRAIN).contains(&grain) || gtes == 0 || gtes > 65536 || gd_sector == 0 || gd_sector == u64::MAX {
            return Err(Error::Corrupt("VMDK header"));
        }
        let gd = gd_sector.checked_mul(512).ok_or(Error::Corrupt("VMDK grain directory offset"))?;
        let grains = size.div_ceil(grain);
        let gdes = grains.div_ceil(gtes);
        let gd_bytes = gdes.checked_mul(4).ok_or(Error::Corrupt("VMDK grain directory size"))?;
        if gd >= src.len() || gd.checked_add(gd_bytes).is_none_or(|e| e > src.len()) {
            return Err(Error::Corrupt("VMDK grain directory"));
        }
        Ok(Vmdk { size, grain, gtes, gd, compressed, cache: RefCell::new(None) })
    }

    fn read<S: ByteSource + ?Sized>(&self, src: &S, off: u64, buf: &mut [u8]) -> Result<usize> {
        let gi = off / self.grain;
        let within = off % self.grain;
        let n = to_usize((self.grain - within).min(buf.len() as u64), "VMDK read length")?;
        let mut e = [0u8; 4];
        let gd_entry_off = (gi / self.gtes).checked_mul(4).and_then(|o| self.gd.checked_add(o)).ok_or(Error::Corrupt("VMDK grain directory offset"))?;
        read_exact(src, gd_entry_off, &mut e)?;
        let gt = u64::from(u32::from_le_bytes(e));
        if gt == 0 {
            return zero(buf, n);
        }
        let gt_entry_off = gt
            .checked_mul(512)
            .and_then(|base| (gi % self.gtes).checked_mul(4).and_then(|o| base.checked_add(o)))
            .ok_or(Error::Corrupt("VMDK grain table offset"))?;
        read_exact(src, gt_entry_off, &mut e)?;
        let g = u64::from(u32::from_le_bytes(e));
        if g <= 1 {
            return zero(buf, n);
        }
        let grain_off = g.checked_mul(512).ok_or(Error::Corrupt("VMDK grain offset"))?;
        if !self.compressed {
            let data_off = grain_off.checked_add(within).ok_or(Error::Corrupt("VMDK grain offset"))?;
            let dst = buf.get_mut(..n).ok_or(Error::Corrupt("VMDK buffer"))?;
            read_exact(src, data_off, dst)?;
            return Ok(n);
        }
        let mut cache = self.cache.borrow_mut();
        let c = match &mut *cache {
            Some((cached_g, data)) if *cached_g == g => data,
            slot => {
                let mut m = [0u8; 12];
                read_exact(src, grain_off, &mut m)?;
                let clen_u64 = u64::from(le32(&m, 8));
                let max_clen = self.grain.checked_mul(2).ok_or(Error::Corrupt("VMDK compressed grain"))?;
                if clen_u64 == 0 || clen_u64 > max_clen {
                    return Err(Error::Corrupt("VMDK compressed grain"));
                }
                let data_off = grain_off.checked_add(12).ok_or(Error::Corrupt("VMDK compressed grain"))?;
                let end = data_off.checked_add(clen_u64).ok_or(Error::Corrupt("VMDK compressed grain"))?;
                if end > src.len() {
                    return Err(Error::Corrupt("VMDK compressed grain"));
                }
                let clen = to_usize(clen_u64, "VMDK compressed grain")?;
                let grain_usize = to_usize(self.grain, "VMDK grain size")?;
                let data = read_vec(src, data_off, clen)?;
                let mut out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&data, grain_usize)
                    .map_err(|_| Error::Corrupt("VMDK compressed grain"))?;
                if out.len() > grain_usize {
                    return Err(Error::Corrupt("VMDK compressed grain"));
                }
                out.resize(grain_usize, 0);
                &slot.insert((g, out)).1
            }
        };
        let within_usize = to_usize(within, "VMDK grain offset")?;
        let slice_end = within_usize.checked_add(n).ok_or(Error::Corrupt("VMDK grain offset"))?;
        let slice = c.get(within_usize..slice_end).ok_or(Error::Corrupt("VMDK compressed grain"))?;
        buf.get_mut(..n).ok_or(Error::Corrupt("VMDK buffer"))?.copy_from_slice(slice);
        Ok(n)
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}
