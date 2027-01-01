// SPDX-License-Identifier: GPL-3.0-only
//! exFAT, read and write: what SD cards and big USB sticks come formatted as.
//!
//! A file is a directory entry set (File 0x85, Stream Extension 0xC0, then File Name 0xC1
//! entries of 15 UTF-16 units each) naming its clusters: either one run marked NoFatChain,
//! where the FAT isn't consulted at all, or a FAT chain. Whether a cluster is in use is
//! the allocation bitmap's business alone; the FAT only links chains. Names compare
//! through the volume's own up-case table, as Windows does.
//!
//! The volume keeps geometry, the up-case pairs, a free-cluster count and a few FAT and
//! bitmap sectors; everything else is read again on each call.
use crate::{days_from_civil, fast, le16, le32, le64, parts, read_bytes, split_last, write_bytes, Disk, Entry, Error, Format, Kind, Result, Stat, Volume, SECTOR};
use alloc::{collections::VecDeque, string::String, vec, vec::Vec};

const EOC: u32 = 0xFFFF_FFFF;
/// 1980-01-01 00:00, the DOS epoch: a volume isn't handed a clock, so new entries get this.
const STAMP: u32 = 0x0021_0000;
const ATTR_DIR: u16 = 0x10;
const ATTR_ARCHIVE: u16 = 0x20;
/// The spec's cap on a directory, which also caps what one listing reads into memory.
const MAX_DIR: u64 = 256 << 20;

/// Where a file's data lives: a run from `first`, or a FAT chain from it. 0 = no clusters.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Ext { first: u32, contig: bool }

/// A file or directory as its entry set says, and where that set lives (the parent's
/// extent and the index of its first entry); the root has no set.
#[derive(Clone)]
struct Node { dir: bool, ext: Ext, size: u64, valid: u64, set: Vec<u8>, at: Option<(Ext, u64)> }

pub struct ExFat {
    /// log2 of the cluster size in bytes.
    cshift: u32,
    /// Byte offsets of the active FAT and of cluster 2.
    fat: u64,
    heap: u64,
    count: u32,
    root: Ext,
    root_len: u64,
    /// The allocation bitmap's clusters, in order.
    bitmap: Vec<u32>,
    free: u64,
    hint: u32,
    /// The up-case table's non-identity pairs, sorted; empty means ASCII only.
    upcase: Vec<(u16, u16)>,
    label: String,
    /// A few recently used FAT and bitmap sectors.
    cache: VecDeque<(u64, [u8; SECTOR])>,
    /// The last chain position looked up (first cluster, index, cluster, Brent tortoise,
    /// power, lam): sequential reads of a chained file don't walk from start and still
    /// detect cycles in O(cycle_start + cycle_len).
    cursor: Option<(u32, u64, u32, u32, u64, u64)>,
}

impl ExFat {
    pub fn mount(disk: &mut dyn Disk) -> Result<Self> {
        let mut b = [0u8; SECTOR];
        disk.read(0, &mut b)?;
        if &b[3..11] != b"EXFAT   " || !fast::is_all_zero(&b[11..64]) || b[510..512] != [0x55, 0xAA] { return Err(Error::Corrupt); }
        let (bps, spc) = (b[108] as u32, b[109] as u32);
        if !(9..=12).contains(&bps) || bps + spc > 25 { return Err(Error::Corrupt); }
        let (vol_len, fat_off, fat_len) = (le64(&b, 72), le32(&b, 80) as u64, le32(&b, 84) as u64);
        let (heap_off, count, root) = (le32(&b, 88) as u64, le32(&b, 92), le32(&b, 96));
        let (fats, active) = (b[110] as u64, (le16(&b, 106) & 1) as u64);
        if fats == 0 || fats > 2 || active >= fats || fat_off < 24 || count == 0 || count > 0xFFFF_FFF5
            || (fat_len << bps) < (count as u64 + 2) * 4 || heap_off < fat_off + fat_len * fats
            || heap_off + ((count as u64) << spc) > vol_len || vol_len > disk.sectors().saturating_mul(SECTOR as u64) >> bps
        { return Err(Error::Corrupt); }
        let mut v = ExFat {
            cshift: bps + spc, fat: (fat_off + active * fat_len) << bps, heap: heap_off << bps, count,
            root: Ext { first: root, contig: false }, root_len: 0, bitmap: Vec::new(), free: 0, hint: 2,
            upcase: Vec::new(), label: String::new(), cache: VecDeque::new(), cursor: None,
        };
        v.root_len = v.chain_len(disk, root)?.checked_mul(v.csize()).ok_or(Error::Corrupt)?;
        if v.root_len > MAX_DIR { return Err(Error::Corrupt); }
        let mut data = vec![0u8; v.root_len as usize];
        v.read_ext(disk, v.root, 0, &mut data)?;
        let (mut bm, mut up) = (None, None);
        for e in data.chunks(32) {
            match e[0] {
                0 => break,
                // The first bitmap; a second one only exists for TexFAT's second FAT.
                0x81 if e[1] & 1 == 0 && bm.is_none() => bm = Some((le32(e, 20), le64(e, 24))),
                0x82 => up = Some((le32(e, 20), le64(e, 24))),
                0x83 => {
                    let n = (e[1] as usize).min(11);
                    v.label = decode(&(0..n).map(|i| le16(e, 2 + 2 * i)).collect::<Vec<_>>());
                }
                _ => {}
            }
        }
        let (first, len) = bm.ok_or(Error::Corrupt)?;
        if len < (count as u64).div_ceil(8) || len > MAX_DIR { return Err(Error::Corrupt); }
        let bm_clusters = len.div_ceil(1 << v.cshift);
        if bm_clusters > count as u64 { return Err(Error::Corrupt); }
        for i in 0..bm_clusters {
            let c = v.cluster_at(disk, Ext { first, contig: false }, i)?;
            v.bitmap.push(c);
        }
        // The table is at most one u16 per UTF-16 unit; a bad one falls back to ASCII.
        if let Some((first, len)) = up.filter(|u| u.1 >= 2 && u.1 <= 2 << 16) {
            let mut t = vec![0u8; len as usize];
            v.read_ext(disk, Ext { first, contig: false }, 0, &mut t)?;
            let (mut ch, mut i) = (0u32, 0);
            while i + 1 < t.len() && ch < 0x10000 {
                let u = le16(&t, i);
                // 0xFFFF n: the next n units map to themselves (the compressed form).
                if u == 0xFFFF && i + 3 < t.len() { ch += le16(&t, i + 2) as u32; i += 4; continue; }
                if u as u32 != ch { v.upcase.push((ch as u16, u)); }
                ch += 1;
                i += 2;
            }
        }
        let bytes = (count as u64).div_ceil(8);
        let mut used = 0u64;
        let mut s = [0u8; SECTOR];
        for at in (0..bytes).step_by(SECTOR) {
            let take = (bytes - at).min(SECTOR as u64) as usize;
            read_bytes(disk, v.bm_byte(at), &mut s[..take])?;
            let bits = (count as u64 - at * 8).min((take * 8) as u64) as usize;
            used += fast::count_ones_bits(&s[..take], bits);
        }
        v.free = (count as u64).saturating_sub(used);
        Ok(v)
    }

    fn csize(&self) -> u64 { 1 << self.cshift }
    fn clusters(&self, bytes: u64) -> u64 { bytes.div_ceil(self.csize()) }
    fn ok(&self, c: u32) -> bool { c >= 2 && c - 2 < self.count }
    fn offset(&self, c: u32) -> u64 { self.heap + (((c - 2) as u64) << self.cshift) }
    /// Byte `b` of the allocation bitmap, on the disk.
    fn bm_byte(&self, b: u64) -> u64 { self.offset(self.bitmap[(b >> self.cshift) as usize]) + (b & (self.csize() - 1)) }

    fn sector(&mut self, disk: &mut dyn Disk, lba: u64) -> Result<usize> {
        if let Some(i) = self.cache.iter().position(|e| e.0 == lba) { return Ok(i); }
        let mut buf = [0u8; SECTOR];
        disk.read(lba, &mut buf)?;
        if self.cache.len() >= 8 { self.cache.pop_front(); }
        self.cache.push_back((lba, buf));
        Ok(self.cache.len() - 1)
    }
    fn fat_get(&mut self, disk: &mut dyn Disk, c: u32) -> Result<u32> {
        let at = self.fat + c as u64 * 4;
        let i = self.sector(disk, at / SECTOR as u64)?;
        Ok(le32(&self.cache[i].1, (at % SECTOR as u64) as usize))
    }
    fn fat_set(&mut self, disk: &mut dyn Disk, c: u32, next: u32) -> Result<()> {
        self.cursor = None;
        let at = self.fat + c as u64 * 4;
        let (lba, w) = (at / SECTOR as u64, (at % SECTOR as u64) as usize);
        let i = self.sector(disk, lba)?;
        self.cache[i].1[w..w + 4].copy_from_slice(&next.to_le_bytes());
        disk.write(lba, &self.cache[i].1)
    }
    /// Marks `n` clusters from `c` used or free, updating each bitmap sector in bulk with SWAR.
    fn set_bits(&mut self, disk: &mut dyn Disk, c: u32, n: u64, on: bool) -> Result<()> {
        if !self.ok(c) || ((c - 2) as u64).checked_add(n).is_none_or(|e| e > self.count as u64) {
            return Err(Error::Corrupt);
        }
        let sec_bits = (SECTOR * 8) as u64;
        let mut bit = (c - 2) as u64;
        let mut rem = n;
        while rem > 0 {
            let sec_byte = (bit / sec_bits) * SECTOR as u64;
            let local = (bit % sec_bits) as usize;
            let take = rem.min(sec_bits - local as u64) as usize;
            let lba = self.bm_byte(sec_byte) / SECTOR as u64;
            let i = self.sector(disk, lba)?;
            let changed = fast::set_bit_run(&mut self.cache[i].1, local, take, on);
            if changed > 0 {
                self.free = if on { self.free.saturating_sub(changed) } else { self.free + changed };
            }
            disk.write(lba, &self.cache[i].1)?;
            bit += take as u64;
            rem -= take as u64;
        }
        Ok(())
    }
    /// The first run of `n` free clusters at or after `from`, else from the start.
    /// Scans whole 512-byte bitmap sectors with `u64` SWAR word scans.
    fn find_run(&mut self, disk: &mut dyn Disk, n: u64, from: u32) -> Result<Option<u32>> {
        if n == 0 || n > self.count as u64 { return Ok(None); }
        let total = self.count as u64;
        let start_bit = (from as u64).saturating_sub(2).min(total);
        let sec_bits = (SECTOR * 8) as u64;
        let passes = if start_bit == 0 {
            [(0, total), (0, 0)]
        } else {
            [(start_bit, total), (0, start_bit.saturating_add(n - 1).min(total))]
        };
        for (lo, hi) in passes {
            if lo >= hi { continue; }
            let mut run = 0u64;
            let mut bit = lo;
            while bit < hi {
                let sec_idx = bit / sec_bits;
                let sec_base = sec_idx * sec_bits;
                let local_start = (bit - sec_base) as usize;
                let local_end = (hi - sec_base).min(sec_bits) as usize;
                let lba = self.bm_byte(sec_idx * SECTOR as u64) / SECTOR as u64;
                let i = self.sector(disk, lba)?;
                if let Some(end_local) = fast::scan_zero_run_in_slice(&self.cache[i].1, local_start, local_end, n, &mut run) {
                    let end_bit = sec_base + end_local as u64;
                    return Ok(Some((2 + end_bit - n) as u32));
                }
                bit = sec_base + local_end as u64;
            }
        }
        Ok(None)
    }

    fn chain_len(&mut self, disk: &mut dyn Disk, first: u32) -> Result<u64> {
        // Brent's cycle detection: O(1) space, zero extra FAT reads, catches cycles in
        // O(cycle_start + cycle_len) instead of walking all `self.count` clusters.
        let mut cur = first;
        let mut n = 1u64;
        let mut tortoise = first;
        let mut power = 1u64;
        let mut lam = 1u64;
        loop {
            if !self.ok(cur) { return Err(Error::Corrupt); }
            let next = self.fat_get(disk, cur)?;
            if next >= 0xFFFF_FFF8 { return Ok(n); }
            if next == tortoise { return Err(Error::Corrupt); }
            n += 1;
            if n > self.count as u64 { return Err(Error::Corrupt); }
            if lam == power {
                tortoise = next;
                power = power.saturating_mul(2);
                lam = 0;
            }
            cur = next;
            lam += 1;
        }
    }
    /// The `idx`th cluster of an extent.
    fn cluster_at(&mut self, disk: &mut dyn Disk, ext: Ext, idx: u64) -> Result<u32> {
        if idx >= self.count as u64 { return Err(Error::Corrupt); }
        if ext.contig {
            if !self.ok(ext.first) { return Err(Error::Corrupt); }
            let c = ext.first as u64 + idx;
            return if c <= u32::MAX as u64 && self.ok(c as u32) { Ok(c as u32) } else { Err(Error::Corrupt) };
        }
        let (mut i, mut c, mut tortoise, mut power, mut lam) = match self.cursor {
            Some((f, ci, cc, t, p, l)) if f == ext.first && ci <= idx => (ci, cc, t, p, l),
            _ => (0, ext.first, ext.first, 1u64, 1u64),
        };
        while i < idx {
            if !self.ok(c) { return Err(Error::Corrupt); }
            let next = self.fat_get(disk, c)?;
            if next == tortoise { return Err(Error::Corrupt); }
            if lam == power {
                tortoise = next;
                power = power.saturating_mul(2);
                lam = 0;
            }
            c = next;
            lam += 1;
            i += 1;
        }
        if !self.ok(c) { return Err(Error::Corrupt); }
        self.cursor = Some((ext.first, idx, c, tortoise, power, lam));
        Ok(c)
    }
    /// The disk byte offset of byte `at` of an extent, and how many bytes from there on
    /// are contiguous on disk (up to `left`).
    fn span(&mut self, disk: &mut dyn Disk, ext: Ext, at: u64, left: usize) -> Result<(u64, usize)> {
        if left == 0 { return Err(Error::Corrupt); }
        let within = at & (self.csize() - 1);
        let take = if ext.contig {
            let end = at.checked_add(left as u64 - 1).ok_or(Error::Corrupt)?;
            self.cluster_at(disk, ext, end >> self.cshift)?;
            left
        } else { left.min((self.csize() - within) as usize) };
        let c = self.cluster_at(disk, ext, at >> self.cshift)?;
        Ok((self.offset(c) + within, take))
    }
    fn read_ext(&mut self, disk: &mut dyn Disk, ext: Ext, off: u64, buf: &mut [u8]) -> Result<()> {
        let mut done = 0;
        while done < buf.len() {
            let (at, take) = self.span(disk, ext, off + done as u64, buf.len() - done)?;
            read_bytes(disk, at, &mut buf[done..done + take])?;
            done += take;
        }
        Ok(())
    }
    fn write_ext(&mut self, disk: &mut dyn Disk, ext: Ext, off: u64, data: &[u8]) -> Result<()> {
        let mut done = 0;
        while done < data.len() {
            let (at, take) = self.span(disk, ext, off + done as u64, data.len() - done)?;
            write_bytes(disk, at, &data[done..done + take])?;
            done += take;
        }
        Ok(())
    }
    fn zero(&mut self, disk: &mut dyn Disk, ext: Ext, mut off: u64, mut len: u64) -> Result<()> {
        while len > 0 {
            let take = len.min(fast::ZERO_PAGE.len() as u64);
            self.write_ext(disk, ext, off, &fast::ZERO_PAGE[..take as usize])?;
            off += take;
            len -= take;
        }
        Ok(())
    }

    /// Grows an extent from `have` to `want` clusters. A new extent takes a free run if
    /// there is one; a run grows in place while the clusters after it are free, and
    /// otherwise turns into a FAT chain (NoFatChain files have no FAT entries to extend).
    fn grow(&mut self, disk: &mut dyn Disk, ext: &mut Ext, have: u64, want: u64) -> Result<()> {
        if want <= have { return Ok(()); }
        let need = want - have;
        if need > self.free { return Err(Error::NoSpace); }
        self.cursor = None;
        let mut prev = None;
        if have == 0 {
            if let Some(c) = self.find_run(disk, need, self.hint)? {
                self.set_bits(disk, c, need, true)?;
                *ext = Ext { first: c, contig: true };
                self.hint = (c as u64 + need) as u32;
                return Ok(());
            }
            *ext = Ext { first: 0, contig: false };
        } else if ext.contig {
            if !self.ok(ext.first) { return Err(Error::Corrupt); }
            self.cluster_at(disk, *ext, have - 1)?;
            let next = (ext.first as u64).checked_add(have).ok_or(Error::Corrupt)?;
            if next.checked_add(need).is_some_and(|e| e <= self.count as u64 + 2) && self.run_free(disk, next as u32, need)? {
                return self.set_bits(disk, next as u32, need, true);
            }
            let last = (next - 1) as u32;
            for c in ext.first..last { self.fat_set(disk, c, c + 1)?; }
            self.fat_set(disk, last, EOC)?;
            ext.contig = false;
            prev = Some(last);
        } else {
            prev = Some(self.cluster_at(disk, *ext, have - 1)?);
        }
        for _ in 0..need {
            let c = self.find_run(disk, 1, prev.map_or(self.hint, |p| p + 1))?.ok_or(Error::NoSpace)?;
            self.set_bits(disk, c, 1, true)?;
            self.fat_set(disk, c, EOC)?;
            match prev { Some(p) => self.fat_set(disk, p, c)?, None => ext.first = c }
            prev = Some(c);
        }
        self.hint = prev.map_or(2, |p| p + 1);
        self.cursor = None;
        Ok(())
    }
    fn run_free(&mut self, disk: &mut dyn Disk, c: u32, n: u64) -> Result<bool> {
        if n == 0 { return Ok(true); }
        if !self.ok(c) || ((c - 2) as u64).checked_add(n).is_none_or(|e| e > self.count as u64) {
            return Err(Error::Corrupt);
        }
        let sec_bits = (SECTOR * 8) as u64;
        let mut bit = (c - 2) as u64;
        let mut rem = n;
        while rem > 0 {
            let sec_byte = (bit / sec_bits) * SECTOR as u64;
            let local = (bit % sec_bits) as usize;
            let take = rem.min(sec_bits - local as u64) as usize;
            let lba = self.bm_byte(sec_byte) / SECTOR as u64;
            let i = self.sector(disk, lba)?;
            if !fast::is_bit_run_zero(&self.cache[i].1, local, take) {
                return Ok(false);
            }
            bit += take as u64;
            rem -= take as u64;
        }
        Ok(true)
    }
    /// Shrinks an extent from `have` to `want` clusters, freeing the rest.
    fn shrink(&mut self, disk: &mut dyn Disk, ext: &mut Ext, have: u64, want: u64) -> Result<()> {
        if want >= have { return Ok(()); }
        self.cursor = None;
        if ext.contig {
            self.cluster_at(disk, *ext, have - 1)?;
            self.set_bits(disk, ext.first + want as u32, have - want, false)?;
        } else {
            let mut c = if want == 0 { ext.first } else {
                let last = self.cluster_at(disk, *ext, want - 1)?;
                let next = self.fat_get(disk, last)?;
                self.fat_set(disk, last, EOC)?;
                next
            };
            for _ in want..have {
                if !self.ok(c) { return Err(Error::Corrupt); }
                let next = self.fat_get(disk, c)?;
                self.fat_set(disk, c, 0)?;
                self.set_bits(disk, c, 1, false)?;
                c = next;
            }
        }
        if want == 0 { *ext = Ext { first: 0, contig: false }; }
        self.cursor = None;
        Ok(())
    }

    fn up(&self, u: u16) -> u16 {
        if self.upcase.is_empty() { return if (b'a' as u16..=b'z' as u16).contains(&u) { u - 32 } else { u }; }
        match self.upcase.binary_search_by_key(&u, |p| p.0) { Ok(i) => self.upcase[i].1, Err(_) => u }
    }
    fn hash(&self, name: &[u16]) -> u16 {
        let mut h = 0u16;
        for &u in name {
            let u = self.up(u);
            for b in [u as u8, (u >> 8) as u8] { h = h.rotate_right(1).wrapping_add(b as u16); }
        }
        h
    }

    fn root_node(&self) -> Node { Node { dir: true, ext: self.root, size: self.root_len, valid: self.root_len, set: Vec::new(), at: None } }
    fn dir_bytes(&mut self, disk: &mut dyn Disk, d: &Node) -> Result<Vec<u8>> {
        if !d.dir { return Err(Error::NotDir); }
        if d.size > MAX_DIR || d.size % 32 != 0 { return Err(Error::Corrupt); }
        let mut data = vec![0u8; d.size as usize];
        self.read_ext(disk, d.ext, 0, &mut data)?;
        Ok(data)
    }
    /// The entry sets of a directory that hold together; anything else is skipped.
    fn children(&mut self, disk: &mut dyn Disk, d: &Node) -> Result<Vec<Node>> {
        let data = self.dir_bytes(disk, d)?;
        let (n, mut i, mut out) = (data.len() / 32, 0, Vec::new());
        while i < n && data[i * 32] != 0 {
            let sc = data[i * 32 + 1] as usize;
            if data[i * 32] == 0x85 && sc >= 2 && i + sc < n {
                let set = &data[i * 32..(i + sc + 1) * 32];
                let names = (set[35] as usize).div_ceil(15);
                if set[32] == 0xC0 && names > 0 && names < sc && (2..2 + names).all(|k| set[k * 32] == 0xC1)
                    && (1..=sc).all(|k| set[k * 32] >= 0xC0)
                {
                    out.push(node(set.to_vec(), Some((d.ext, i as u64))));
                    i += sc + 1;
                    continue;
                }
            }
            i += 1;
        }
        Ok(out)
    }
    fn same_set_name(&self, set: &[u8], name: &[u16]) -> bool {
        if set[35] as usize != name.len() {
            return false;
        }
        let mut idx = 0usize;
        for e in set[64..].chunks_exact(32) {
            for u in e[2..].chunks_exact(2) {
                if idx == name.len() {
                    return true;
                }
                if self.up(u16::from_le_bytes([u[0], u[1]])) != self.up(name[idx]) {
                    return false;
                }
                idx += 1;
            }
        }
        idx == name.len()
    }
    fn find(&mut self, disk: &mut dyn Disk, d: &Node, name: &[u16]) -> Result<Option<Node>> {
        let h = self.hash(name);
        let data = self.dir_bytes(disk, d)?;
        let (n, mut i) = (data.len() / 32, 0);
        while i < n && data[i * 32] != 0 {
            let sc = data[i * 32 + 1] as usize;
            if data[i * 32] == 0x85 && sc >= 2 && i + sc < n {
                let set = &data[i * 32..(i + sc + 1) * 32];
                let names = (set[35] as usize).div_ceil(15);
                if set[32] == 0xC0 && names > 0 && names < sc && (2..2 + names).all(|k| set[k * 32] == 0xC1)
                    && (1..=sc).all(|k| set[k * 32] >= 0xC0)
                {
                    if le16(set, 36) == h && self.same_set_name(set, name) {
                        return Ok(Some(node(set.to_vec(), Some((d.ext, i as u64)))));
                    }
                    i += sc + 1;
                    continue;
                }
            }
            i += 1;
        }
        Ok(None)
    }
    fn lookup(&mut self, disk: &mut dyn Disk, path: &[&[u8]]) -> Result<Node> {
        let mut n = self.root_node();
        for p in path { n = self.find(disk, &n, &name16(p)?)?.ok_or(Error::NotFound)?; }
        Ok(n)
    }
    /// A parent directory and a new name in it that isn't taken.
    fn fresh(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<(Node, Vec<u16>)> {
        let (pp, last) = split_last(path)?;
        let d = self.lookup(disk, &pp)?;
        if !d.dir { return Err(Error::NotDir); }
        let name = name16(last)?;
        if self.find(disk, &d, &name)?.is_some() { return Err(Error::Exists); }
        Ok((d, name))
    }

    fn new_set(&self, name: &[u16], attr: u16, ext: Ext, size: u64) -> Vec<u8> {
        let names = name.len().div_ceil(15);
        let mut s = vec![0u8; (2 + names) * 32];
        s[0] = 0x85;
        s[1] = (1 + names) as u8;
        s[4..6].copy_from_slice(&attr.to_le_bytes());
        for at in [8, 12, 16] { s[at..at + 4].copy_from_slice(&STAMP.to_le_bytes()); }
        s[32] = 0xC0;
        s[35] = name.len() as u8;
        s[36..38].copy_from_slice(&self.hash(name).to_le_bytes());
        for (i, u) in name.iter().enumerate() {
            let e = 64 + i / 15 * 32;
            s[e] = 0xC1;
            s[e + 2 + i % 15 * 2..e + 4 + i % 15 * 2].copy_from_slice(&u.to_le_bytes());
        }
        stream(&mut s, ext, size, size);
        s
    }
    fn put_set(&mut self, disk: &mut dyn Disk, dir: Ext, idx: u64, set: &[u8]) -> Result<()> {
        for (k, e) in set.chunks(32).enumerate() {
            let (at, _) = self.span(disk, dir, (idx + k as u64) * 32, 32)?;
            write_bytes(disk, at, e)?;
        }
        Ok(())
    }
    /// Marks a set's entries not in use.
    fn drop_set(&mut self, disk: &mut dyn Disk, n: &Node) -> Result<()> {
        let (dir, idx) = n.at.ok_or(Error::Name)?;
        let mut set = n.set.clone();
        for e in set.chunks_mut(32) { e[0] &= 0x7F; }
        self.put_set(disk, dir, idx, &set)
    }
    /// Writes a node's extent and sizes back to its stream entry (or the root's geometry).
    fn save(&mut self, disk: &mut dyn Disk, n: &mut Node) -> Result<()> {
        let Some((dir, idx)) = n.at else { self.root = n.ext; self.root_len = n.size; return Ok(()); };
        stream(&mut n.set, n.ext, n.size, n.valid);
        seal(&mut n.set);
        self.put_set(disk, dir, idx, &n.set[..64])
    }
    /// Places a set in the first run of free entries of `d`, growing it when none is long enough.
    fn insert(&mut self, disk: &mut dyn Disk, d: &mut Node, set: &mut [u8]) -> Result<()> {
        seal(set);
        let need = set.len() / 32;
        let data = self.dir_bytes(disk, d)?;
        let (mut start, mut run) = (0, 0);
        for i in 0..data.len() / 32 {
            if data[i * 32] & 0x80 != 0 { run = 0; continue; }
            if run == 0 { start = i; }
            run += 1;
            if run == need { break; }
        }
        if run == 0 { start = data.len() / 32; }
        if run < need {
            let more = self.clusters(((need - run) * 32) as u64);
            let add = more.checked_mul(self.csize()).ok_or(Error::NoSpace)?;
            if d.size.checked_add(add).is_none_or(|s| s > MAX_DIR) { return Err(Error::NoSpace); }
            let have = self.clusters(d.size);
            self.grow(disk, &mut d.ext, have, have + more)?;
            self.zero(disk, d.ext, d.size, add)?;
            d.size += add;
            d.valid = d.size;
            self.save(disk, d)?;
        }
        self.put_set(disk, d.ext, start as u64, set)
    }
}

impl Volume for ExFat {
    fn format(&self) -> Format { Format::ExFat }
    fn label(&self) -> String { self.label.clone() }
    fn read_only(&self) -> bool { false }
    fn statfs(&mut self, _: &mut dyn Disk) -> Result<(u64, u64)> { Ok(((self.count as u64) << self.cshift, self.free << self.cshift)) }
    fn stat(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Stat> {
        let n = self.lookup(disk, &parts(path)?)?;
        Ok(Stat { kind: if n.dir { Kind::Dir } else { Kind::File }, size: n.size, mtime: mtime(&n.set) })
    }
    fn list(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Vec<Entry>> {
        let d = self.lookup(disk, &parts(path)?)?;
        Ok(self.children(disk, &d)?.into_iter()
            .map(|n| Entry { name: decode(&name_of(&n.set)), kind: if n.dir { Kind::Dir } else { Kind::File }, size: n.size })
            .collect())
    }
    fn read(&mut self, disk: &mut dyn Disk, path: &[u8], off: u64, buf: &mut [u8]) -> Result<usize> {
        let n = self.lookup(disk, &parts(path)?)?;
        if n.dir { return Err(Error::IsDir); }
        if off >= n.size { return Ok(0); }
        let len = (buf.len() as u64).min(n.size - off) as usize;
        // Past ValidDataLength the clusters hold whatever was there before: zeros instead.
        let real = n.valid.saturating_sub(off).min(len as u64) as usize;
        self.read_ext(disk, n.ext, off, &mut buf[..real])?;
        buf[real..len].fill(0);
        Ok(len)
    }
    fn write(&mut self, disk: &mut dyn Disk, path: &[u8], off: u64, data: &[u8]) -> Result<usize> {
        let mut n = self.lookup(disk, &parts(path)?)?;
        if n.dir { return Err(Error::IsDir); }
        if data.is_empty() { return Ok(0); }
        let end = off.checked_add(data.len() as u64).ok_or(Error::TooBig)?;
        let (have, want) = (self.clusters(n.size), self.clusters(end));
        self.grow(disk, &mut n.ext, have, want)?;
        // Fill any gap below the write so ValidDataLength can cover it.
        if off > n.valid { self.zero(disk, n.ext, n.valid, off - n.valid)?; }
        self.write_ext(disk, n.ext, off, data)?;
        n.valid = n.valid.max(end);
        n.size = n.size.max(end);
        self.save(disk, &mut n)?;
        Ok(data.len())
    }
    fn create(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<()> {
        let (mut d, name) = self.fresh(disk, path)?;
        let mut set = self.new_set(&name, ATTR_ARCHIVE, Ext { first: 0, contig: false }, 0);
        self.insert(disk, &mut d, &mut set)
    }
    fn mkdir(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<()> {
        let (mut d, name) = self.fresh(disk, path)?;
        let mut ext = Ext { first: 0, contig: false };
        self.grow(disk, &mut ext, 0, 1)?;
        self.zero(disk, ext, 0, self.csize())?;
        let mut set = self.new_set(&name, ATTR_DIR, ext, self.csize());
        if let Err(e) = self.insert(disk, &mut d, &mut set) { self.shrink(disk, &mut ext, 1, 0)?; return Err(e); }
        Ok(())
    }
    fn remove(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<()> {
        let (pp, last) = split_last(path)?;
        let mut full = pp;
        full.push(last);
        let n = self.lookup(disk, &full)?;
        if n.dir && !self.children(disk, &n)?.is_empty() { return Err(Error::NotEmpty); }
        // The entries go first: a crash in between leaks clusters rather than cross-linking them.
        self.drop_set(disk, &n)?;
        let mut ext = n.ext;
        let have = self.clusters(n.size);
        self.shrink(disk, &mut ext, have, 0)
    }
    fn rename(&mut self, disk: &mut dyn Disk, from: &[u8], to: &[u8]) -> Result<()> {
        let old = self.lookup(disk, &parts(from)?)?;
        if old.at.is_none() { return Err(Error::Name); }
        let (tp, last) = split_last(to)?;
        // Walk to the new parent, refusing to move a directory into itself.
        let mut d = self.root_node();
        for p in &tp {
            d = self.find(disk, &d, &name16(p)?)?.ok_or(Error::NotFound)?;
            if old.dir && d.ext.first == old.ext.first { return Err(Error::Name); }
        }
        if !d.dir { return Err(Error::NotDir); }
        let name = name16(last)?;
        // `to` may only name `from` itself (a change of case).
        if let Some(t) = self.find(disk, &d, &name)? { if t.at != old.at { return Err(Error::Exists); } }
        let mut set = self.new_set(&name, le16(&old.set, 4), old.ext, old.size);
        set[4..32].copy_from_slice(&old.set[4..32]);
        set[33] = old.set[33];
        set[40..64].copy_from_slice(&old.set[40..64]);
        // The new set goes in before the old one goes, so a crash leaves two names, not none.
        self.insert(disk, &mut d, &mut set)?;
        self.drop_set(disk, &old)
    }
    fn truncate(&mut self, disk: &mut dyn Disk, path: &[u8], len: u64) -> Result<()> {
        let mut n = self.lookup(disk, &parts(path)?)?;
        if n.dir { return Err(Error::IsDir); }
        let (have, want) = (self.clusters(n.size), self.clusters(len));
        if len < n.size { self.shrink(disk, &mut n.ext, have, want)?; } else { self.grow(disk, &mut n.ext, have, want)?; }
        // Growing leaves ValidDataLength where it was: the new bytes read as zeros without writing them.
        n.size = len;
        n.valid = n.valid.min(len);
        self.save(disk, &mut n)
    }
}

fn node(set: Vec<u8>, at: Option<(Ext, u64)>) -> Node {
    let dir = le16(&set, 4) & ATTR_DIR != 0;
    let size = le64(&set, 56);
    let valid = if dir { size } else { le64(&set, 40).min(size) };
    Node { dir, ext: Ext { first: le32(&set, 52), contig: set[33] & 2 != 0 }, size, valid, set, at }
}
/// The stream entry's NoFatChain flag, first cluster and lengths.
fn stream(set: &mut [u8], ext: Ext, size: u64, valid: u64) {
    set[33] = if ext.first == 0 { 1 } else { 1 | (ext.contig as u8) << 1 };
    set[40..48].copy_from_slice(&valid.to_le_bytes());
    set[52..56].copy_from_slice(&ext.first.to_le_bytes());
    set[56..64].copy_from_slice(&size.to_le_bytes());
}
/// SetChecksum: every byte of the set but the checksum's own two.
fn seal(set: &mut [u8]) {
    let mut h = 0u16;
    for (i, b) in set.iter().enumerate() { if i != 2 && i != 3 { h = h.rotate_right(1).wrapping_add(*b as u16); } }
    set[2..4].copy_from_slice(&h.to_le_bytes());
}
fn name_of(set: &[u8]) -> Vec<u16> {
    set[64..].chunks(32).flat_map(|e| e[2..].chunks(2).map(|u| u16::from_le_bytes([u[0], u[1]]))).take(set[35] as usize).collect()
}
fn decode(units: &[u16]) -> String { char::decode_utf16(units.iter().copied()).map(|c| c.unwrap_or('\u{FFFD}')).collect() }
/// A UTF-8 path part as exFAT can hold it: 1 to 255 UTF-16 units, none of `"*/:<>?\|` or controls.
fn name16(p: &[u8]) -> Result<Vec<u16>> {
    let s = core::str::from_utf8(p).map_err(|_| Error::Name)?;
    if s.chars().any(|c| (c as u32) < 0x20 || "\"*/:<>?\\|".contains(c)) { return Err(Error::Name); }
    let u: Vec<u16> = s.encode_utf16().collect();
    if u.is_empty() || u.len() > 255 { return Err(Error::Name); }
    Ok(u)
}
/// LastModified as seconds since 1970 UTC: local time, less its UTC offset when one is recorded.
fn mtime(set: &[u8]) -> u64 {
    if set.len() < 64 { return 0; }
    let t = le32(set, 12);
    let (mon, day) = ((t >> 21) & 15, (t >> 16) & 31);
    if mon == 0 || mon > 12 || day == 0 { return 0; }
    let mut s = days_from_civil(1980 + (t >> 25) as i64, mon, day) * 86400
        + ((t >> 11) & 31) as i64 * 3600 + ((t >> 5) & 63) as i64 * 60 + (t & 31) as i64 * 2 + set[21] as i64 / 100;
    if set[23] & 0x80 != 0 { s -= ((set[23] << 1) as i8 >> 1) as i64 * 15 * 60; }
    s.max(0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountingDisk {
        data: Vec<u8>,
        reads: usize,
    }
    impl CountingDisk {
        fn new(sectors: usize) -> Self { Self { data: vec![0u8; sectors * SECTOR], reads: 0 } }
    }
    impl Disk for CountingDisk {
        fn sectors(&self) -> u64 { (self.data.len() / SECTOR) as u64 }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
            self.reads += 1;
            let start = (lba as usize).checked_mul(SECTOR).ok_or(Error::Io)?;
            let end = start.checked_add(buf.len()).ok_or(Error::Io)?;
            buf.copy_from_slice(self.data.get(start..end).ok_or(Error::Io)?);
            Ok(())
        }
        fn write(&mut self, lba: u64, buf: &[u8]) -> Result<()> {
            let start = (lba as usize).checked_mul(SECTOR).ok_or(Error::Io)?;
            let end = start.checked_add(buf.len()).ok_or(Error::Io)?;
            self.data.get_mut(start..end).ok_or(Error::Io)?.copy_from_slice(buf);
            Ok(())
        }
        fn flush(&mut self) -> Result<()> { Ok(()) }
    }

    struct HugeSectorsDisk([u8; SECTOR]);
    impl Disk for HugeSectorsDisk {
        fn sectors(&self) -> u64 { u64::MAX }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
            if lba != 0 || buf.len() != SECTOR { return Err(Error::Io); }
            buf.copy_from_slice(&self.0);
            Ok(())
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<()> { Err(Error::ReadOnly) }
        fn flush(&mut self) -> Result<()> { Ok(()) }
    }

    fn build_minimal_exfat(sectors: usize, count: u32) -> CountingDisk {
        let mut d = CountingDisk::new(sectors);
        let fat_off = 24u32;
        let fat_len = 8u32;
        let heap_off = 32u32;
        // Boot sector.
        let b = &mut d.data[0..SECTOR];
        b[3..11].copy_from_slice(b"EXFAT   ");
        b[72..80].copy_from_slice(&(sectors as u64).to_le_bytes());
        b[80..84].copy_from_slice(&fat_off.to_le_bytes());
        b[84..88].copy_from_slice(&fat_len.to_le_bytes());
        b[88..92].copy_from_slice(&heap_off.to_le_bytes());
        b[92..96].copy_from_slice(&count.to_le_bytes());
        b[96..100].copy_from_slice(&3u32.to_le_bytes()); // root at cluster 3
        b[108] = 9; // 512 bytes/sector
        b[109] = 0; // 1 sector/cluster (512B clusters)
        b[110] = 1; // 1 FAT
        b[510..512].copy_from_slice(&[0x55, 0xAA]);

        // FAT: cluster 2 = bitmap (EOC), cluster 3 = root (EOC).
        let fat = fat_off as usize * SECTOR;
        d.data[fat..fat + 4].copy_from_slice(&0xFFFF_FFF8u32.to_le_bytes());
        d.data[fat + 4..fat + 8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        d.data[fat + 8..fat + 12].copy_from_slice(&EOC.to_le_bytes());
        d.data[fat + 12..fat + 16].copy_from_slice(&EOC.to_le_bytes());

        // Mark clusters 2 and 3 allocated in bitmap (cluster 2).
        let bm = heap_off as usize * SECTOR;
        d.data[bm] = 0b0000_0011;

        // Root directory (cluster 3): allocation bitmap entry (0x81).
        let root = (heap_off as usize + 1) * SECTOR;
        d.data[root] = 0x81;
        d.data[root + 20..root + 24].copy_from_slice(&2u32.to_le_bytes());
        d.data[root + 24..root + 32].copy_from_slice(&(count as u64).div_ceil(8).to_le_bytes());
        d
    }

    #[test]
    fn corrupt_boot_sector_rejected_without_panic() {
        let mut d = build_minimal_exfat(256, 64);
        d.data[108] = 0; // invalid bytes_per_sector_shift
        assert_eq!(ExFat::mount(&mut d).err(), Some(Error::Corrupt));

        let mut d = build_minimal_exfat(256, 64);
        d.data[108] = 12;
        d.data[109] = 14; // bps + spc = 26 > 25
        assert_eq!(ExFat::mount(&mut d).err(), Some(Error::Corrupt));

        let mut d = build_minimal_exfat(256, 64);
        d.data[110] = 0; // zero FATs
        assert_eq!(ExFat::mount(&mut d).err(), Some(Error::Corrupt));

        let mut d = build_minimal_exfat(256, 64);
        d.data[92..96].copy_from_slice(&0u32.to_le_bytes()); // zero clusters
        assert_eq!(ExFat::mount(&mut d).err(), Some(Error::Corrupt));

        let mut huge = HugeSectorsDisk([0u8; SECTOR]);
        huge.0[3..11].copy_from_slice(b"EXFAT   ");
        huge.0[72..80].copy_from_slice(&256u64.to_le_bytes());
        huge.0[80..84].copy_from_slice(&24u32.to_le_bytes());
        huge.0[84..88].copy_from_slice(&8u32.to_le_bytes());
        huge.0[88..92].copy_from_slice(&32u32.to_le_bytes());
        huge.0[92..96].copy_from_slice(&64u32.to_le_bytes());
        huge.0[96..100].copy_from_slice(&3u32.to_le_bytes());
        huge.0[108] = 9;
        huge.0[110] = 1;
        huge.0[510..512].copy_from_slice(&[0x55, 0xAA]);
        assert_eq!(ExFat::mount(&mut huge).err(), Some(Error::Io));
    }

    #[test]
    fn cycle_detection_rejects_fat_loops_fast() {
        let mut d = build_minimal_exfat(1024, 900);
        // Self-loop on root cluster 3 -> 3 must fail mount immediately.
        let fat = 24 * SECTOR;
        d.data[fat + 12..fat + 16].copy_from_slice(&3u32.to_le_bytes());
        d.reads = 0;
        assert_eq!(ExFat::mount(&mut d).err(), Some(Error::Corrupt));
        assert!(d.reads <= 4);

        // 2-cycle and tail+cycle detected by chain_len & cursor-assisted cluster_at.
        let mut d = build_minimal_exfat(1024, 900);
        let mut fs = ExFat::mount(&mut d).unwrap();
        let set_fat = |d: &mut CountingDisk, c: u32, v: u32| {
            let at = fat + c as usize * 4;
            d.data[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        set_fat(&mut d, 10, 11);
        set_fat(&mut d, 11, 10);
        set_fat(&mut d, 20, 21);
        set_fat(&mut d, 21, 22);
        set_fat(&mut d, 22, 21);
        fs.cache.clear();
        assert_eq!(fs.chain_len(&mut d, 10), Err(Error::Corrupt));
        assert_eq!(fs.chain_len(&mut d, 20), Err(Error::Corrupt));
        // Sequential cluster_at (through cursor) catches cycle on step 4, not step 900.
        let ext = Ext { first: 20, contig: false };
        assert_eq!(fs.cluster_at(&mut d, ext, 0).unwrap(), 20);
        assert_eq!(fs.cluster_at(&mut d, ext, 1).unwrap(), 21);
        assert_eq!(fs.cluster_at(&mut d, ext, 2).unwrap(), 22);
        assert_eq!(fs.cluster_at(&mut d, ext, 3), Err(Error::Corrupt));
        // Non-sequential jump also catches cycle cleanly.
        fs.cursor = None;
        assert_eq!(fs.cluster_at(&mut d, ext, 500), Err(Error::Corrupt));
    }

    #[test]
    fn children_skips_corrupt_entry_with_names_equal_sc_without_panic() {
        let mut d = build_minimal_exfat(256, 64);
        // Place a corrupt File entry right after the bitmap entry: sc=2, stream name_len=16 (names=2 == sc).
        let root = 33 * SECTOR;
        d.data[root + 32] = 0x85;
        d.data[root + 33] = 2; // secondary count = 2 (total 3 entries = 96 bytes)
        d.data[root + 64] = 0xC0;
        d.data[root + 67] = 16; // names = ceil(16/15) = 2 (would index set[96] out of bounds!)
        d.data[root + 96] = 0xC1;
        let mut fs = ExFat::mount(&mut d).unwrap();
        assert!(fs.list(&mut d, b"/").unwrap().is_empty());
    }

    #[test]
    fn exfat_roundtrip_and_cache_eviction() {
        let mut d = build_minimal_exfat(256, 128);
        let mut fs = ExFat::mount(&mut d).unwrap();
        fs.create(&mut d, b"/hello.txt").unwrap();
        let data = vec![0x5Au8; 6000]; // spans 12 clusters (forces cache eviction > 8)
        assert_eq!(fs.write(&mut d, b"/hello.txt", 0, &data).unwrap(), data.len());
        let mut out = vec![0u8; data.len()];
        assert_eq!(fs.read(&mut d, b"/hello.txt", 0, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
        assert!(fs.cache.len() <= 8);
        let list = fs.list(&mut d, b"/").unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "hello.txt");
        assert_eq!(list[0].size, data.len() as u64);
        fs.truncate(&mut d, b"/hello.txt", 100).unwrap();
        assert_eq!(fs.stat(&mut d, b"/hello.txt").unwrap().size, 100);
        // Zero-length span guard.
        assert_eq!(fs.span(&mut d, Ext { first: 2, contig: true }, 0, 0), Err(Error::Corrupt));
    }

    #[test]
    fn corrupt_contig_first_below_two_rejected_in_cluster_at_and_grow() {
        let mut d = build_minimal_exfat(256, 128);
        let fat = 24 * SECTOR;
        let orig_fat01 = d.data[fat..fat + 8].to_vec();
        let mut fs = ExFat::mount(&mut d).unwrap();
        for first in [0u32, 1] {
            let ext = Ext { first, contig: true };
            assert_eq!(fs.cluster_at(&mut d, ext, 0), Err(Error::Corrupt));
            assert_eq!(fs.cluster_at(&mut d, ext, 2), Err(Error::Corrupt));
            assert_eq!(fs.span(&mut d, ext, 1024, 512), Err(Error::Corrupt));
            let mut ext_mut = ext;
            assert_eq!(fs.grow(&mut d, &mut ext_mut, 2, 4), Err(Error::Corrupt));
            assert_eq!(ext_mut.first, ext.first);
            assert_eq!(ext_mut.contig, ext.contig);
            assert_eq!(&d.data[fat..fat + 8], &orig_fat01[..]);
        }
    }
}
