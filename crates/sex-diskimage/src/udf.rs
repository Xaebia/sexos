// SPDX-License-Identifier: GPL-3.0-only
//! UDF 1.02 to 2.60 (ECMA-167 / OSTA UDF), read-only: DVDs, Blu-ray discs and
//! UDF hard-disk images.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use crate::util::{self, le16, le32, le64, push_extent_coalesced, read_exact, read_vec, Extent};
use crate::{ByteSource, Entry, EntryKind, Error, Node, NodeRef, Result};

const MAX_DIR: u64 = 64 << 20;
const MAX_AED: usize = 4096;
const MAX_LINK: u64 = 64 * 1024;
const INFO_CACHE_SLOTS: usize = 8;
const INFO_CACHE_MAX_EMBEDDED: usize = 4096;
const INFO_CACHE_MAX_RUNS: usize = 256;

const TAG_PVD: u16 = 1;
const TAG_AVDP: u16 = 2;
const TAG_VDP: u16 = 3;
const TAG_PD: u16 = 5;
const TAG_LVD: u16 = 6;
const TAG_TD: u16 = 8;
const TAG_FSD: u16 = 256;
const TAG_FID: u16 = 257;
const TAG_AED: u16 = 258;
const TAG_IE: u16 = 259;
const TAG_TE: u16 = 260;
const TAG_FE: u16 = 261;
const TAG_EFE: u16 = 266;

/// A descriptor tag whose checksum adds up.
#[inline]
fn tag_ok(b: &[u8], id: u16) -> bool {
    if b.len() < 16 || le16(b, 0) != id {
        return false;
    }
    let sum = b[0]
        .wrapping_add(b[1])
        .wrapping_add(b[2])
        .wrapping_add(b[3])
        .wrapping_add(b[5])
        .wrapping_add(b[6])
        .wrapping_add(b[7])
        .wrapping_add(b[8])
        .wrapping_add(b[9])
        .wrapping_add(b[10])
        .wrapping_add(b[11])
        .wrapping_add(b[12])
        .wrapping_add(b[13])
        .wrapping_add(b[14])
        .wrapping_add(b[15]);
    sum == b[4]
}

/// A Volume Recognition Sequence with an NSR descriptor at 32 KiB, and an anchor.
pub(crate) fn detect<S: ByteSource + ?Sized>(src: &S) -> Result<bool> {
    if !has_nsr(src)? {
        return Ok(false);
    }
    Ok(find_anchor(src)?.is_some())
}

fn has_nsr<S: ByteSource + ?Sized>(src: &S) -> Result<bool> {
    for step in [2048u64, 4096, 512] {
        let mut at = 32768u64;
        for _ in 0..64 {
            if at + 6 > src.len() {
                break;
            }
            let mut id = [0u8; 6];
            read_exact(src, at, &mut id)?;
            match &id[1..6] {
                b"NSR02" | b"NSR03" => return Ok(true),
                b"BEA01" | b"CD001" | b"CDW02" | b"BOOT2" | b"TEA01" => {}
                _ => break,
            }
            if &id[1..6] == b"TEA01" {
                break;
            }
            at += step.max(2048);
        }
    }
    Ok(false)
}

/// (sector size, anchor bytes)
fn find_anchor<S: ByteSource + ?Sized>(src: &S) -> Result<Option<(u64, [u8; 512])>> {
    let mut b = [0u8; 512];
    for ss in [2048u64, 512, 4096, 1024] {
        let n = src.len() / ss;
        for loc in [256, n.saturating_sub(1), n.saturating_sub(257)] {
            if loc < 256 || (loc + 1).checked_mul(ss).is_none_or(|e| e > src.len()) {
                continue;
            }
            read_exact(src, loc * ss, &mut b)?;
            if tag_ok(&b, TAG_AVDP) && le32(&b, 12) as u64 == loc {
                return Ok(Some((ss, b)));
            }
        }
    }
    Ok(None)
}

#[derive(Debug, Clone)]
enum Map {
    /// Physical (type 1) or sparable partition: first sector of the partition.
    Phys { start: u64 },
    /// Metadata partition: the metadata file's runs (absolute byte offsets) in
    /// order of file offset; `u64::MAX` runs are unrecorded.
    Meta { runs: Vec<Extent> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LongAd {
    lbn: u32,
    part: u16,
}

fn long_ad(b: &[u8], at: usize) -> LongAd {
    LongAd { lbn: le32(b, at + 4), part: le16(b, at + 8) }
}

/// What a file entry says about a file.
#[derive(Clone)]
struct Info {
    file_type: u8,
    size: u64,
    mtime: Option<i64>,
    mode: Option<u32>,
    data: Data,
}

#[derive(Clone)]
enum Data {
    Embedded(Vec<u8>),
    /// (cumulative end, absolute byte offset or `u64::MAX` for zeros, length)
    Runs(Vec<Extent>),
}

struct CachedInfo {
    icb: LongAd,
    info: Info,
}

struct InfoCache {
    slots: Vec<CachedInfo>,
    next: usize,
}

impl InfoCache {
    fn new() -> Self {
        Self { slots: Vec::new(), next: 0 }
    }

    #[inline]
    fn get(&self, icb: LongAd) -> Option<&Info> {
        self.slots.iter().find(|s| s.icb == icb).map(|s| &s.info)
    }

    fn insert(&mut self, icb: LongAd, info: Info) {
        let cacheable = match &info.data {
            Data::Embedded(d) => d.len() <= INFO_CACHE_MAX_EMBEDDED,
            Data::Runs(r) => r.len() <= INFO_CACHE_MAX_RUNS,
        };
        if !cacheable {
            return;
        }
        if let Some(slot) = self.slots.iter_mut().find(|s| s.icb == icb) {
            slot.info = info;
            return;
        }
        if self.slots.len() < INFO_CACHE_SLOTS {
            self.slots.push(CachedInfo { icb, info });
        } else {
            self.slots[self.next] = CachedInfo { icb, info };
            self.next = (self.next + 1) % INFO_CACHE_SLOTS;
        }
    }
}

/// A UDF volume.
pub struct Udf<S> {
    src: S,
    /// Logical block size (= sector size on every real disc).
    lbs: u64,
    maps: Vec<Map>,
    label: String,
    root: LongAd,
    revision: u16,
    info_cache: RefCell<InfoCache>,
}

impl<S: ByteSource> Udf<S> {
    pub fn open(src: S) -> Result<Self> {
        let (ss, avdp) = find_anchor(&src)?.ok_or(Error::NotRecognized)?;
        let mut parts: Vec<(u16, u64)> = Vec::new(); // (partition number, start sector)
        let mut lvd: Option<Vec<u8>> = None;
        let mut pvd_label: Option<String> = None;
        let mut sec_buf = vec![0u8; ss as usize];
        // Main sequence, then the reserve one if the main one is unreadable.
        for ext_at in [16usize, 24] {
            let mut len = le32(&avdp, ext_at) as u64;
            let mut loc = le32(&avdp, ext_at + 4) as u64;
            let mut hops = 0;
            'seq: while len >= ss && hops < 8 {
                hops += 1;
                let mut next = None;
                for i in 0..(len / ss).min(256) {
                    let Some(off) = loc.checked_add(i).and_then(|s| s.checked_mul(ss)) else {
                        break 'seq;
                    };
                    if read_exact(&src, off, &mut sec_buf).is_err() {
                        break 'seq;
                    }
                    let id = le16(&sec_buf, 0);
                    if !tag_ok(&sec_buf, id) {
                        break 'seq;
                    }
                    match id {
                        TAG_PVD if pvd_label.is_none() => pvd_label = Some(dstring(&sec_buf[24..56])),
                        TAG_PD => {
                            let num = le16(&sec_buf, 22);
                            if !parts.iter().any(|p| p.0 == num) {
                                parts.push((num, le32(&sec_buf, 188) as u64));
                            }
                        }
                        TAG_LVD if lvd.is_none() => lvd = Some(sec_buf.clone()),
                        TAG_VDP => {
                            next = Some(le32(&sec_buf, 20) as u64);
                            len = le32(&sec_buf, 16) as u64;
                            break;
                        }
                        TAG_TD => break 'seq,
                        _ => {}
                    }
                }
                match next {
                    Some(n) => loc = n,
                    None => break,
                }
            }
            if lvd.is_some() && !parts.is_empty() {
                break;
            }
        }
        let lvd = lvd.ok_or(Error::Corrupt("no UDF logical volume descriptor"))?;
        if parts.is_empty() {
            return Err(Error::Corrupt("no UDF partition descriptor"));
        }
        let lbs = le32(&lvd, 212) as u64;
        if !lbs.is_power_of_two() || !(512..=65536).contains(&lbs) {
            return Err(Error::Corrupt("bad UDF block size"));
        }
        if lbs != ss {
            return Err(Error::Unsupported("UDF block size differs from sector size"));
        }
        let revision = le16(&lvd, 216 + 24);
        let nmaps = le32(&lvd, 268) as usize;
        let table_len = le32(&lvd, 264) as usize;
        let table = lvd.get(440..440 + table_len.min(lvd.len().saturating_sub(440))).unwrap_or(&[]);
        let start_of = |num: u16| parts.iter().find(|p| p.0 == num).map(|p| p.1);
        // Metadata maps need the physical maps to be resolvable first: (index, phys ref, file lbn, mirror lbn).
        let mut pending_meta: Vec<(usize, u16, u32, u32)> = Vec::new();
        let mut maps: Vec<Map> = Vec::new();
        let mut p = 0;
        for _ in 0..nmaps.min(64) {
            if p + 2 > table.len() {
                break;
            }
            let ty = table[p];
            let ml = table[p + 1] as usize;
            if ml < 6 || p + ml > table.len() {
                return Err(Error::Corrupt("bad UDF partition map"));
            }
            let m = &table[p..p + ml];
            match ty {
                1 => maps.push(Map::Phys {
                    start: start_of(le16(m, 4)).ok_or(Error::Corrupt("partition map names a missing partition"))?,
                }),
                2 => {
                    // A type-2 map is 64 bytes (ECMA-167 10.7.3); the fields below reach byte 48.
                    if ml < 48 {
                        return Err(Error::Corrupt("bad UDF partition map"));
                    }
                    let ident = &m[5..28];
                    let num = le16(m, 38);
                    let start = start_of(num).ok_or(Error::Corrupt("partition map names a missing partition"))?;
                    if ident.starts_with(b"*UDF Metadata Partition") {
                        pending_meta.push((maps.len(), num, le32(m, 40), le32(m, 44)));
                        maps.push(Map::Phys { start }); // placeholder
                    } else if ident.starts_with(b"*UDF Sparable Partition") {
                        // Pressed and finalised media: sparing tables are empty, read in place.
                        maps.push(Map::Phys { start });
                    } else if ident.starts_with(b"*UDF Virtual Partition") {
                        return Err(Error::Unsupported("UDF virtual partition (CD-R/DVD-R written incrementally)"));
                    } else {
                        return Err(Error::Unsupported("unknown UDF partition map"));
                    }
                }
                _ => return Err(Error::Corrupt("bad UDF partition map")),
            }
            p += ml;
        }
        if maps.is_empty() {
            return Err(Error::Corrupt("UDF volume has no partition maps"));
        }
        let mut udf = Udf {
            src,
            lbs,
            maps,
            label: String::new(),
            root: LongAd { lbn: 0, part: 0 },
            revision,
            info_cache: RefCell::new(InfoCache::new()),
        };
        for (idx, num, file, mirror) in pending_meta {
            // The physical map that holds the metadata file is the type-1 map of the same partition.
            let start = start_of(num).unwrap();
            let phys_ref = udf
                .maps
                .iter()
                .position(|m| matches!(m, Map::Phys { start: s } if *s == start))
                .unwrap_or(idx) as u16;
            let mut runs = None;
            for lbn in [file, mirror] {
                if let Ok(info) = udf.info(LongAd { lbn, part: phys_ref }) {
                    if let Data::Runs(r) = info.data {
                        runs = Some(r);
                        break;
                    }
                }
            }
            udf.maps[idx] = Map::Meta { runs: runs.ok_or(Error::Corrupt("unreadable UDF metadata file"))? };
        }
        let fsd_ad = long_ad(&lvd, 248);
        let fsd = udf.read_block_vec(fsd_ad.part, fsd_ad.lbn)?;
        if !tag_ok(&fsd, TAG_FSD) {
            return Err(Error::Corrupt("no UDF file set descriptor"));
        }
        udf.root = long_ad(&fsd, 400);
        let lv = dstring(&lvd[84..212]);
        udf.label = if lv.is_empty() { pvd_label.unwrap_or_default() } else { lv };
        Ok(udf)
    }

    pub fn label(&self) -> &str {
        &self.label
    }
    /// The UDF revision the volume claims, as BCD (`0x0250` = 2.50).
    pub fn revision(&self) -> u16 {
        self.revision
    }
    pub fn root(&self) -> Node {
        Node(NodeRef::Udf { part: self.root.part, lbn: self.root.lbn })
    }
    pub fn source(&self) -> &S {
        &self.src
    }

    /// Absolute byte offset of a logical block.
    fn addr(&self, part: u16, lbn: u32) -> Result<u64> {
        match self.maps.get(part as usize).ok_or(Error::Corrupt("bad UDF partition reference"))? {
            Map::Phys { start } => start
                .checked_add(lbn as u64)
                .and_then(|s| s.checked_mul(self.lbs))
                .ok_or(Error::Corrupt("UDF block offset overflow")),
            Map::Meta { runs } => {
                let off = (lbn as u64)
                    .checked_mul(self.lbs)
                    .ok_or(Error::Corrupt("UDF metadata block offset overflow"))?;
                let idx = runs.partition_point(|e| e.end <= off);
                let Some(e) = runs.get(idx) else {
                    return Err(Error::Corrupt("UDF metadata block out of range"));
                };
                if e.at == u64::MAX {
                    return Err(Error::Corrupt("UDF metadata block not recorded"));
                }
                let start = e.end - e.len;
                let within = off - start;
                e.at.checked_add(within).ok_or(Error::Corrupt("UDF metadata block offset overflow"))
            }
        }
    }

    fn read_block_vec(&self, part: u16, lbn: u32) -> Result<Vec<u8>> {
        read_vec(&self.src, self.addr(part, lbn)?, self.lbs as usize)
    }

    fn read_block_into(&self, part: u16, lbn: u32, buf: &mut [u8]) -> Result<()> {
        read_exact(&self.src, self.addr(part, lbn)?, buf)
    }

    fn info(&self, icb: LongAd) -> Result<Info> {
        let lbs = self.lbs as usize;
        if lbs <= 4096 {
            let mut stack_buf = [0u8; 4096];
            let fe = &mut stack_buf[..lbs];
            self.info_in_buf(icb, fe)
        } else {
            let mut heap_buf = vec![0u8; lbs];
            self.info_in_buf(icb, &mut heap_buf)
        }
    }

    fn info_in_buf(&self, mut icb: LongAd, fe: &mut [u8]) -> Result<Info> {
        self.read_block_into(icb.part, icb.lbn, fe)?;
        for _ in 0..8 {
            if tag_ok(fe, TAG_IE) {
                icb = long_ad(fe, 36);
                self.read_block_into(icb.part, icb.lbn, fe)?;
            } else {
                break;
            }
        }
        let ext = if tag_ok(fe, TAG_FE) {
            false
        } else if tag_ok(fe, TAG_EFE) {
            true
        } else if tag_ok(fe, TAG_TE) {
            return Err(Error::Corrupt("UDF terminal entry where a file was expected"));
        } else {
            return Err(Error::Corrupt("bad UDF file entry"));
        };
        let file_type = fe[16 + 11];
        let icb_flags = le16(fe, 16 + 18);
        let size = le64(fe, 56);
        let mtime = udf_time(&fe[if ext { 92 } else { 84 }..]);
        let perm = le32(fe, 44);
        let mode = Some(((perm >> 10) & 7) << 6 | ((perm >> 5) & 7) << 3 | (perm & 7));
        let (l_ea, l_ad, base) = if ext {
            (le32(fe, 208), le32(fe, 212), 216usize)
        } else {
            (le32(fe, 168), le32(fe, 172), 176usize)
        };
        let ad_at = base
            .checked_add(l_ea as usize)
            .ok_or(Error::Corrupt("UDF allocation descriptors overflow"))?;
        let ad_end = ad_at
            .checked_add(l_ad as usize)
            .filter(|e| *e <= fe.len())
            .ok_or(Error::Corrupt("UDF allocation descriptors overflow"))?;
        let ads = &fe[ad_at..ad_end];
        let data = match icb_flags & 7 {
            3 => Data::Embedded(ads[..(size.min(ads.len() as u64)) as usize].to_vec()),
            kind @ 0..=2 => Data::Runs(self.runs(ads, kind, icb.part, size)?),
            _ => return Err(Error::Corrupt("bad UDF allocation type")),
        };
        Ok(Info { file_type, size, mtime, mode, data })
    }

    fn runs(&self, first: &[u8], kind: u16, part: u16, size: u64) -> Result<Vec<Extent>> {
        let ad_len = match kind {
            0 => 8,
            1 => 16,
            _ => 20,
        };
        let mut out: Vec<Extent> = Vec::new();
        let mut total = 0u64;
        let mut aed_buf: Vec<u8> = Vec::new();
        let mut aed_len = 0usize;
        let mut using_aed = false;

        for _ in 0..MAX_AED {
            let cur: &[u8] = if using_aed { &aed_buf[24..24 + aed_len] } else { first };
            let mut next: Option<(u16, u32)> = None;
            for d in cur.chunks_exact(ad_len) {
                let raw = le32(d, 0);
                let len = (raw & 0x3FFF_FFFF) as u64;
                let ty = raw >> 30;
                if len == 0 {
                    break;
                }
                let (lbn, p) = match kind {
                    0 => (le32(d, 4), part),
                    1 => (le32(d, 4), le16(d, 8)),
                    _ => (le32(d, 12), le16(d, 16)),
                };
                if ty == 3 {
                    next = Some((p, lbn));
                    break;
                }
                if total >= size {
                    continue;
                }
                let take = len.min(size - total);
                let at = if ty == 0 { self.addr(p, lbn)? } else { u64::MAX };
                push_extent_coalesced(&mut out, at, take)?;
                total += take;
            }
            let Some((p, lbn)) = next else { break };
            aed_buf.resize(self.lbs as usize, 0);
            self.read_block_into(p, lbn, &mut aed_buf)?;
            if !tag_ok(&aed_buf, TAG_AED) {
                return Err(Error::Corrupt("bad UDF allocation extent"));
            }
            aed_len = (le32(&aed_buf, 20) as usize).min(aed_buf.len().saturating_sub(24));
            using_aed = true;
        }
        if total < size {
            push_extent_coalesced(&mut out, u64::MAX, size - total)?; // short allocation: the rest reads as zeros
        }
        Ok(out)
    }

    fn icb(node: &Node) -> Result<LongAd> {
        match node.0 {
            NodeRef::Udf { part, lbn } => Ok(LongAd { lbn, part }),
            _ => Err(Error::NotAFile),
        }
    }

    pub fn file_len(&self, file: &Node) -> Result<u64> {
        let icb = Self::icb(file)?;
        if let Some(i) = self.info_cache.borrow().get(icb) {
            return if i.file_type == 4 { Err(Error::NotAFile) } else { Ok(i.size) };
        }
        let i = self.info(icb)?;
        let res = if i.file_type == 4 { Err(Error::NotAFile) } else { Ok(i.size) };
        self.info_cache.borrow_mut().insert(icb, i);
        res
    }

    pub fn read(&self, file: &Node, offset: u64, buf: &mut [u8]) -> Result<usize> {
        let icb = Self::icb(file)?;
        {
            let cache = self.info_cache.borrow();
            if let Some(i) = cache.get(icb) {
                if i.file_type == 4 {
                    return Err(Error::NotAFile);
                }
                return self.read_info(i, offset, buf);
            }
        }
        let i = self.info(icb)?;
        let res = if i.file_type == 4 {
            Err(Error::NotAFile)
        } else {
            self.read_info(&i, offset, buf)
        };
        self.info_cache.borrow_mut().insert(icb, i);
        res
    }

    fn read_info(&self, i: &Info, offset: u64, buf: &mut [u8]) -> Result<usize> {
        match &i.data {
            Data::Embedded(d) => {
                if offset >= d.len() as u64 {
                    return Ok(0);
                }
                let s = &d[offset as usize..];
                let n = s.len().min(buf.len());
                buf[..n].copy_from_slice(&s[..n]);
                Ok(n)
            }
            Data::Runs(r) => util::read_runs(&self.src, r, offset, buf),
        }
    }

    fn whole(&self, i: &Info, limit: u64) -> Result<Vec<u8>> {
        util::read_to_vec(i.size, limit, |o, b| self.read_info(i, o, b))
    }

    fn entry_from_info(&self, name: String, chars: u8, hidden: bool, icb: LongAd, i: Info) -> Result<Entry> {
        let node = Node(NodeRef::Udf { part: icb.part, lbn: icb.lbn });
        let kind = match i.file_type {
            4 => EntryKind::Dir,
            12 => EntryKind::Symlink(symlink(&self.whole(&i, MAX_LINK)?)),
            _ if chars & 2 != 0 => EntryKind::Dir,
            _ => EntryKind::File,
        };
        let size = if kind == EntryKind::File { i.size } else { 0 };
        Ok(Entry { name, kind, size, mtime: i.mtime, mode: i.mode, hidden, synthetic: false, node })
    }

    pub fn list_dir(&self, dir: &Node) -> Result<Vec<Entry>> {
        let di = self.info(Self::icb(dir)?)?;
        if di.file_type != 4 {
            return Err(Error::NotADirectory);
        }
        let data = self.whole(&di, MAX_DIR)?;
        let mut out = Vec::new();
        let mut p = 0usize;
        while p + 38 <= data.len() {
            let f = &data[p..];
            if !tag_ok(f, TAG_FID) {
                return Err(Error::Corrupt("bad UDF file identifier"));
            }
            let chars = f[18];
            let l_fi = f[19] as usize;
            let icb = long_ad(f, 20);
            let l_iu = le16(f, 36) as usize;
            let Some(name_end) = 38usize.checked_add(l_iu).and_then(|v| v.checked_add(l_fi)) else {
                return Err(Error::Corrupt("UDF file identifier past folder end"));
            };
            if p.checked_add(name_end).is_none_or(|end| end > data.len()) {
                return Err(Error::Corrupt("UDF file identifier past folder end"));
            }
            let total = (name_end + 3) & !3;
            p = p.saturating_add(total);
            if chars & (4 | 8) != 0 || l_fi == 0 {
                continue; // deleted, or the parent entry
            }
            let name = cs0(&f[38 + l_iu..name_end]);
            let hidden = chars & 1 != 0;
            let i = match self.info(icb) {
                Ok(i) => i,
                Err(_) => continue, // an entry we cannot read is left out, not fatal
            };
            out.push(self.entry_from_info(name, chars, hidden, icb, i)?);
        }
        Ok(out)
    }

    /// Direct path lookup that scans FID names without reading sibling ICBs.
    pub(crate) fn lookup(&self, path: &str) -> Result<Entry> {
        let mut cur = Entry {
            name: String::new(),
            kind: EntryKind::Dir,
            size: 0,
            mtime: None,
            mode: None,
            hidden: false,
            synthetic: false,
            node: self.root(),
        };
        for part in path.split('/').filter(|p| !p.is_empty() && *p != ".") {
            if !cur.is_dir() {
                return Err(Error::NotADirectory);
            }
            cur = self.lookup_in_dir(&cur.node, part)?;
        }
        Ok(cur)
    }

    fn lookup_in_dir(&self, dir: &Node, target: &str) -> Result<Entry> {
        let dir_icb = Self::icb(dir)?;
        let data = {
            let cache = self.info_cache.borrow();
            if let Some(di) = cache.get(dir_icb) {
                if di.file_type != 4 {
                    return Err(Error::NotADirectory);
                }
                Some(self.whole(di, MAX_DIR)?)
            } else {
                None
            }
        };
        let data = match data {
            Some(d) => d,
            None => {
                let di = self.info(dir_icb)?;
                if di.file_type != 4 {
                    return Err(Error::NotADirectory);
                }
                let d = self.whole(&di, MAX_DIR)?;
                self.info_cache.borrow_mut().insert(dir_icb, di);
                d
            }
        };
        let mut ci_candidates: Vec<(String, u8, bool, LongAd)> = Vec::new();
        let mut p = 0usize;
        while p + 38 <= data.len() {
            let f = &data[p..];
            if !tag_ok(f, TAG_FID) {
                return Err(Error::Corrupt("bad UDF file identifier"));
            }
            let chars = f[18];
            let l_fi = f[19] as usize;
            let icb = long_ad(f, 20);
            let l_iu = le16(f, 36) as usize;
            let Some(name_end) = 38usize.checked_add(l_iu).and_then(|v| v.checked_add(l_fi)) else {
                return Err(Error::Corrupt("UDF file identifier past folder end"));
            };
            if p.checked_add(name_end).is_none_or(|end| end > data.len()) {
                return Err(Error::Corrupt("UDF file identifier past folder end"));
            }
            let total = (name_end + 3) & !3;
            p = p.saturating_add(total);
            if chars & (4 | 8) != 0 || l_fi == 0 {
                continue;
            }
            let raw = &f[38 + l_iu..name_end];
            // Zero-alloc ASCII fast path for OSTA CS0 8-bit names.
            if matches!(raw.first(), Some(8 | 254)) && util::is_all_ascii(&raw[1..]) {
                let ascii = &raw[1..];
                if ascii == target.as_bytes() {
                    if let Ok(i) = self.info(icb) {
                        let name = String::from(core::str::from_utf8(ascii).unwrap());
                        return self.entry_from_info(name, chars, chars & 1 != 0, icb, i);
                    }
                    continue;
                }
                if ascii.eq_ignore_ascii_case(target.as_bytes()) {
                    let name = String::from(core::str::from_utf8(ascii).unwrap());
                    ci_candidates.push((name, chars, chars & 1 != 0, icb));
                }
                continue;
            }
            let name = cs0(raw);
            if name == target {
                if let Ok(i) = self.info(icb) {
                    return self.entry_from_info(name, chars, chars & 1 != 0, icb, i);
                }
                continue;
            }
            if name.eq_ignore_ascii_case(target) {
                ci_candidates.push((name, chars, chars & 1 != 0, icb));
            }
        }
        for (name, chars, hidden, icb) in ci_candidates {
            if let Ok(i) = self.info(icb) {
                return self.entry_from_info(name, chars, hidden, icb, i);
            }
        }
        Err(Error::NotFound)
    }
}

/// OSTA Compressed Unicode (CS0): first byte 8 = one byte per char, 16 = UTF-16BE.
fn cs0(b: &[u8]) -> String {
    match b.first() {
        Some(8) | Some(254) => {
            let s = &b[1..];
            if util::is_all_ascii(s) {
                // Every byte is strictly < 0x80 (valid UTF-8).
                if let Ok(as_str) = core::str::from_utf8(s) {
                    return String::from(as_str);
                }
            }
            let mut out = String::with_capacity(s.len().saturating_add(8));
            for &c in s {
                out.push(c as char);
            }
            out
        }
        Some(16) | Some(255) => util::utf16be(&b[1..]),
        _ => String::new(),
    }
}

/// A dstring field: CS0 text whose used length is the field's last byte.
fn dstring(f: &[u8]) -> String {
    let Some(&n) = f.last() else { return String::new() };
    let n = (n as usize).min(f.len() - 1);
    let mut s = cs0(&f[..n]);
    let trimmed = s.trim_end_matches(['\0', ' ']).len();
    s.truncate(trimmed);
    s
}

/// ECMA-167 path components to `a/b/../c` text.
fn symlink(b: &[u8]) -> String {
    let mut out = String::new();
    let mut p = 0;
    while p + 4 <= b.len() {
        let ty = b[p];
        let l = b[p + 1] as usize;
        let id = b.get(p + 4..p.saturating_add(4 + l)).unwrap_or(&[]);
        p = p.saturating_add(4 + l);
        let part: String = match ty {
            1 | 2 => {
                out.clear();
                out.push('/');
                continue;
            }
            3 => "..".into(),
            4 => ".".into(),
            5 => cs0(id),
            _ => continue,
        };
        if !out.is_empty() && !out.ends_with('/') {
            out.push('/');
        }
        out.push_str(&part);
    }
    out
}

fn udf_time(b: &[u8]) -> Option<i64> {
    if b.len() < 12 {
        return None;
    }
    let tt = le16(b, 0);
    let mut tz = (tt & 0x0FFF) as i64;
    if tz >= 0x800 {
        tz -= 0x1000;
    }
    if tz == -2047 || tt >> 12 != 1 {
        tz = 0;
    }
    let year = le16(b, 2) as i16 as i64;
    if year == 0 {
        return None;
    }
    util::unix_time(year, b[4] as u32, b[5] as u32, b[6] as u32, b[7] as u32, b[8] as u32, tz)
}
