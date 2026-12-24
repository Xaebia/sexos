// SPDX-License-Identifier: GPL-3.0-only
//! btrfs, read only: the disks of Fedora, openSUSE, Steam Deck-style setups and many
//! Linux game libraries. Written from the on-disk format (btrfs documentation "On-disk
//! format", and the layouts in Linux fs/btrfs/ctree.h, accessors.h, volumes.c,
//! compression.c, lzo.c, zstd.c, zlib.c) as our own code.
//!
//! What it reads: the superblock and its bootstrap chunks, the chunk tree (logical to
//! physical: SINGLE, DUP, RAID1/1C3/1C4, RAID0 and RAID10 stripes that sit on this device),
//! the root tree, the default subvolume as the volume's root (as Linux mounts it), other
//! subvolumes and snapshots as folders where they are linked in, directory items by name
//! hash, directory indexes for listings, inode items, and file extents: inline, regular,
//! preallocated and holes, each plain or compressed with zlib, LZO or zstd.
//!
//! What it doesn't: writing of any kind (there is no write path in this file), the log
//! tree (what Linux fsynced after the last commit before a crash is not shown; Linux
//! replays it at mount), RAID5/6 data, stripes on other devices of a multi-device volume
//! (`Unsupported` when a read needs one), extent tree v2, zoned and raid stripe tree
//! volumes (refused at mount), backup superblocks. Node checksums are verified when they
//! are crc32c (the default); other checksum kinds are trusted. Symlinks list as files
//! whose contents are the link's target, as on ext4; one in the middle of a path is not
//! followed. Device nodes, FIFOs and sockets are left out of listings.
use crate::{le16, le32, le64, read_bytes, Disk, Entry, Error, Format, Kind, Result, Stat, Volume};
use alloc::{rc::Rc, string::String, vec, vec::Vec};

const SUPER_AT: u64 = 0x10000;
const MAGIC: &[u8; 8] = b"_BHRfS_M";
const HEADER: usize = 0x65;
const LEAF_ITEM: usize = 25;
const KEY_PTR: usize = 33;

const INODE_ITEM: u8 = 1;
const DIR_ITEM: u8 = 84;
const DIR_INDEX: u8 = 96;
const EXTENT_DATA: u8 = 108;
const ROOT_ITEM: u8 = 132;
const ROOT_REF: u8 = 156;
/// Stands in for a subvolume a snapshot names but doesn't hold (Linux shows an empty
/// folder there, the same way).
const EMPTY: u64 = u64::MAX;
const CHUNK_ITEM: u8 = 228;

const ROOT_TREE_DIR: u64 = 6;
const FS_TREE: u64 = 5;
const FIRST_CHUNK_TREE: u64 = 256;

const BG_RAID0: u64 = 0x8;
const BG_RAID10: u64 = 0x40;
const BG_RAID5: u64 = 0x80;
const BG_RAID6: u64 = 0x100;

/// mixed_backref, default_subvol, mixed_groups, compress_lzo, compress_zstd,
/// big_metadata, extended_iref, raid56, skinny_metadata, no_holes, metadata_uuid,
/// raid1c34, block_group_tree (0x4000 is raid_stripe_tree in newer kernels and is not
/// read), simple_quota. Refused: zoned (0x1000), extent_tree_v2 (0x2000), raid stripe
/// tree (0x4000) and anything newer.
const INCOMPAT_READ: u64 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1_0000;
const INCOMPAT_METADATA_UUID: u64 = 0x400;

const S_IFMT: u32 = 0xF000;
const S_IFDIR: u32 = 0x4000;
const S_IFREG: u32 = 0x8000;
const S_IFLNK: u32 = 0xA000;

/// The most a compressed extent may decompress to: Linux writes at most 128 KiB, inline
/// at most a sector; anything far larger is corrupt.
const MAX_RAM: u64 = 4 << 20;

type Key = (u64, u8, u64);

fn get(b: &[u8], at: usize, len: usize) -> Result<&[u8]> { b.get(at..at.checked_add(len).ok_or(Error::Corrupt)?).ok_or(Error::Corrupt) }
fn key_at(b: &[u8], at: usize) -> Key { (le64(b, at), b[at + 8], le64(b, at + 9)) }

/// crc32c (Castagnoli) without the final inversion, seeded: Linux's `crc32c(seed, ...)`.
pub fn crc32c_raw(seed: u32, data: &[u8]) -> u32 {
    const fn table() -> [u32; 256] {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 }; k += 1; }
            t[i] = c;
            i += 1;
        }
        t
    }
    static T: [u32; 256] = table();
    let mut c = seed;
    for b in data { c = T[((c ^ *b as u32) & 0xFF) as usize] ^ (c >> 8); }
    c
}
/// The hash a directory item's key carries: `btrfs_name_hash`.
pub fn name_hash(name: &[u8]) -> u64 { crc32c_raw(!1, name) as u64 }
/// The checksum btrfs stores for a block (crc32c, kind 0): standard crc32c, little endian.
fn csum(data: &[u8]) -> u32 { !crc32c_raw(!0, data) }

#[derive(Clone, Debug)]
struct Chunk { logical: u64, length: u64, stripe_len: u64, kind: u64, sub_stripes: u64, stripes: Vec<(u64, u64)> }

/// One directory item: a name, what it points to and its kind.
struct DirItem { name: Vec<u8>, location: Key, ftype: u8 }
fn dir_items(data: &[u8]) -> Result<Vec<DirItem>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let h = get(data, at, 30)?;
        let location = key_at(h, 0);
        let (data_len, name_len, ftype) = (le16(h, 25) as usize, le16(h, 27) as usize, h[29]);
        let name = get(data, at + 30, name_len)?.to_vec();
        out.push(DirItem { name, location, ftype });
        at += 30 + name_len + data_len;
    }
    Ok(out)
}

struct Inode { mode: u32, size: u64, mtime: u64 }
fn inode(data: &[u8]) -> Result<Inode> {
    let d = get(data, 0, 160)?;
    Ok(Inode { mode: le32(d, 52), size: le64(d, 16), mtime: le64(d, 136) })
}
fn kind_of(mode: u32) -> Option<Kind> {
    match mode & S_IFMT { S_IFDIR => Some(Kind::Dir), S_IFREG | S_IFLNK => Some(Kind::File), _ => None }
}

/// Where a path leads: a subvolume's tree and an inode in it.
#[derive(Clone, Copy)]
struct Place { tree: u64, ino: u64 }

pub struct Btrfs {
    nodesize: usize,
    sectorsize: u64,
    total: u64,
    used: u64,
    devid: u64,
    /// The fsid tree blocks carry (the metadata uuid when the volume has one).
    fsid: [u8; 16],
    verify: bool,
    label: String,
    chunks: Vec<Chunk>,
    root_tree: (u64, u8),
    /// The subvolume Linux mounts by default: this volume's root.
    top: u64,
    /// Subvolume trees looked up so far: (id, root block, level, root dir inode).
    roots: Vec<(u64, u64, u8, u64)>,
    /// Recently read tree blocks, newest last.
    nodes: Vec<(u64, Rc<Vec<u8>>)>,
    /// The last decompressed extent: (disk bytenr, its bytes).
    unpacked: Option<(u64, Rc<Vec<u8>>)>,
}

impl Btrfs {
    pub fn mount(disk: &mut dyn Disk) -> Result<Self> {
        if disk.sectors() * crate::SECTOR as u64 <= SUPER_AT + 4096 { return Err(Error::Corrupt); }
        let mut sb = vec![0u8; 4096];
        read_bytes(disk, SUPER_AT, &mut sb)?;
        if &sb[0x40..0x48] != MAGIC { return Err(Error::Corrupt); }
        let csum_type = le16(&sb, 0xC4);
        if csum_type == 0 && le32(&sb, 0) != csum(&sb[0x20..]) { return Err(Error::Corrupt); }
        if le64(&sb, 0x30) != SUPER_AT { return Err(Error::Corrupt); }
        let incompat = le64(&sb, 0xBC);
        if incompat & !INCOMPAT_READ != 0 { return Err(Error::Unsupported); }
        let (sectorsize, nodesize) = (le32(&sb, 0x90) as u64, le32(&sb, 0x94) as usize);
        if !sectorsize.is_power_of_two() || !(4096..=65536).contains(&sectorsize) { return Err(Error::Corrupt); }
        if !nodesize.is_power_of_two() || !(4096..=65536).contains(&nodesize) || (nodesize as u64) < sectorsize { return Err(Error::Corrupt); }
        let mut fsid = [0u8; 16];
        fsid.copy_from_slice(&sb[if incompat & INCOMPAT_METADATA_UUID != 0 { 0x23B } else { 0x20 }..][..16]);
        let label_raw = &sb[0x12B..0x12B + 256];
        let end = label_raw.iter().position(|b| *b == 0).unwrap_or(256);
        let mut v = Btrfs {
            nodesize, sectorsize,
            total: le64(&sb, 0x70), used: le64(&sb, 0x78),
            devid: le64(&sb, 0xC9),
            fsid, verify: csum_type == 0,
            label: String::from_utf8_lossy(&label_raw[..end]).into_owned(),
            chunks: Vec::new(),
            root_tree: (le64(&sb, 0x50), sb[0xC6]),
            top: FS_TREE,
            roots: Vec::new(),
            nodes: Vec::new(),
            unpacked: None,
        };
        // Bootstrap: the system chunks the superblock carries, enough to read the chunk tree.
        let n = le32(&sb, 0xA0) as usize;
        let array = get(&sb, 0x32B, n.min(2048))?;
        let mut at = 0;
        while at + 17 <= array.len() {
            let key = key_at(array, at);
            if key.1 != CHUNK_ITEM { return Err(Error::Corrupt); }
            let (chunk, len) = Self::chunk(key.2, get(array, at + 17, array.len() - at - 17)?)?;
            v.add_chunk(chunk);
            at += 17 + len;
        }
        // The chunk tree: every chunk.
        let chunk_root = (le64(&sb, 0x58), sb[0xC7]);
        let mut found = Vec::new();
        v.walk(disk, chunk_root, (FIRST_CHUNK_TREE, CHUNK_ITEM, 0), &mut |k, d| {
            if k.0 != FIRST_CHUNK_TREE || k.1 != CHUNK_ITEM { return Ok(k <= (FIRST_CHUNK_TREE, CHUNK_ITEM, u64::MAX)); }
            found.push(Self::chunk(k.2, d)?.0);
            Ok(true)
        })?;
        for c in found { v.add_chunk(c); }
        // The default subvolume, as Linux mounts it without subvol=.
        if let Some(d) = v.find(disk, v.root_tree, (ROOT_TREE_DIR, DIR_ITEM, name_hash(b"default")))? {
            if let Some(item) = dir_items(&d)?.into_iter().find(|i| i.name == b"default") {
                if item.location.1 == ROOT_ITEM { v.top = item.location.0; }
            }
        }
        v.root(disk, v.top)?;
        Ok(v)
    }

    /// A chunk item and its length in bytes.
    fn chunk(logical: u64, d: &[u8]) -> Result<(Chunk, usize)> {
        let h = get(d, 0, 48)?;
        let (length, stripe_len, kind) = (le64(h, 0), le64(h, 16), le64(h, 24));
        let (num, sub) = (le16(h, 44) as usize, le16(h, 46) as u64);
        if num == 0 || length == 0 || stripe_len == 0 { return Err(Error::Corrupt); }
        let mut stripes = Vec::with_capacity(num);
        for i in 0..num {
            let s = get(d, 48 + 32 * i, 32)?;
            stripes.push((le64(s, 0), le64(s, 8)));
        }
        Ok((Chunk { logical, length, stripe_len, kind, sub_stripes: sub.max(1), stripes }, 48 + 32 * num))
    }
    fn add_chunk(&mut self, c: Chunk) {
        match self.chunks.binary_search_by_key(&c.logical, |x| x.logical) {
            Ok(i) => self.chunks[i] = c,
            Err(i) => self.chunks.insert(i, c),
        }
    }

    /// Where `logical` sits on this device, and how many bytes from there stay in the
    /// same stripe.
    fn map(&self, logical: u64) -> Result<(u64, u64)> {
        let i = match self.chunks.binary_search_by_key(&logical, |c| c.logical) { Ok(i) => i, Err(0) => return Err(Error::Corrupt), Err(i) => i - 1 };
        let c = &self.chunks[i];
        let off = logical - c.logical;
        if off >= c.length { return Err(Error::Corrupt); }
        let ours = |s: &(u64, u64)| s.0 == self.devid;
        if c.kind & (BG_RAID5 | BG_RAID6) != 0 { return Err(Error::Unsupported); }
        if c.kind & (BG_RAID0 | BG_RAID10) != 0 {
            let (nr, within) = (off / c.stripe_len, off % c.stripe_len);
            let n = c.stripes.len() as u64;
            let (first, count, row) = if c.kind & BG_RAID0 != 0 {
                (nr % n, 1, nr / n)
            } else {
                let factor = (n / c.sub_stripes).max(1);
                ((nr % factor) * c.sub_stripes, c.sub_stripes, nr / factor)
            };
            let s = c.stripes.iter().skip(first as usize).take(count as usize).find(|s| ours(s)).ok_or(Error::Unsupported)?;
            return Ok((s.1 + row * c.stripe_len + within, c.stripe_len - within));
        }
        // SINGLE, DUP, RAID1/1C3/1C4: every stripe holds everything.
        let s = c.stripes.iter().find(|s| ours(s)).ok_or(Error::Unsupported)?;
        Ok((s.1 + off, c.length - off))
    }
    fn read_logical(&self, disk: &mut dyn Disk, mut logical: u64, mut buf: &mut [u8]) -> Result<()> {
        while !buf.is_empty() {
            let (at, room) = self.map(logical)?;
            let n = (room.min(buf.len() as u64)) as usize;
            if n == 0 { return Err(Error::Corrupt); }
            let (now, rest) = buf.split_at_mut(n);
            read_bytes(disk, at, now)?;
            buf = rest;
            logical += n as u64;
        }
        Ok(())
    }

    /// A tree block, checked against where it should be and, with crc32c, its checksum.
    fn node(&mut self, disk: &mut dyn Disk, bytenr: u64) -> Result<Rc<Vec<u8>>> {
        if let Some(i) = self.nodes.iter().position(|(k, _)| *k == bytenr) {
            let n = self.nodes.remove(i);
            let b = n.1.clone();
            self.nodes.push(n);
            return Ok(b);
        }
        let mut b = vec![0u8; self.nodesize];
        self.read_logical(disk, bytenr, &mut b)?;
        if le64(&b, 0x30) != bytenr || b[0x20..0x30] != self.fsid { return Err(Error::Corrupt); }
        if self.verify && le32(&b, 0) != csum(&b[0x20..]) { return Err(Error::Corrupt); }
        let b = Rc::new(b);
        if self.nodes.len() >= 64 { self.nodes.remove(0); }
        self.nodes.push((bytenr, b.clone()));
        Ok(b)
    }

    /// Visits, in key order, the leaf items of a tree from the last one at or before
    /// `start` onwards, until `f` says stop. Returns false if `f` stopped it.
    fn walk(&mut self, disk: &mut dyn Disk, (bytenr, level): (u64, u8), start: Key, f: &mut dyn FnMut(Key, &[u8]) -> Result<bool>) -> Result<bool> {
        if level > 7 { return Err(Error::Corrupt); }
        let node = self.node(disk, bytenr)?;
        let b = &node[..];
        if b[0x64] != level { return Err(Error::Corrupt); }
        let n = le32(b, 0x60) as usize;
        let size = if level == 0 { LEAF_ITEM } else { KEY_PTR };
        if HEADER + n.saturating_mul(size) > b.len() { return Err(Error::Corrupt); }
        if level == 0 {
            // From the last item at or before `start`, so a caller can find what covers it.
            let first = (0..n).rev().find(|i| key_at(b, HEADER + i * LEAF_ITEM) <= start).unwrap_or(0);
            for i in first..n {
                let at = HEADER + i * LEAF_ITEM;
                let (off, len) = (le32(b, at + 17) as usize, le32(b, at + 21) as usize);
                let data = get(b, HEADER + off, len)?;
                if !f(key_at(b, at), data)? { return Ok(false); }
            }
            return Ok(true);
        }
        let first = (0..n).rev().find(|i| key_at(b, HEADER + i * KEY_PTR) <= start).unwrap_or(0);
        let children: Vec<u64> = (first..n).map(|i| le64(b, HEADER + i * KEY_PTR + 17)).collect();
        drop(node);
        for child in children {
            if !self.walk(disk, (child, level - 1), start, f)? { return Ok(false); }
        }
        Ok(true)
    }
    /// The item with exactly this key.
    fn find(&mut self, disk: &mut dyn Disk, tree: (u64, u8), key: Key) -> Result<Option<Vec<u8>>> {
        let mut out = None;
        self.walk(disk, tree, key, &mut |k, d| {
            if k == key { out = Some(d.to_vec()); }
            Ok(k < key)
        })?;
        Ok(out)
    }
    /// A subvolume's tree and its root directory's inode.
    fn root(&mut self, disk: &mut dyn Disk, id: u64) -> Result<((u64, u8), u64)> {
        if let Some(r) = self.roots.iter().find(|r| r.0 == id) { return Ok(((r.1, r.2), r.3)); }
        let mut item = None;
        self.walk(disk, self.root_tree, (id, ROOT_ITEM, 0), &mut |k, d| {
            if k.0 == id && k.1 == ROOT_ITEM { item = Some(d.to_vec()); return Ok(false); }
            Ok(k <= (id, ROOT_ITEM, 0))
        })?;
        let d = item.ok_or(Error::NotFound)?;
        let d = get(&d, 0, 239)?;
        let (bytenr, dirid, level) = (le64(d, 176), le64(d, 168), d[238]);
        if self.roots.len() >= 32 { self.roots.remove(0); }
        self.roots.push((id, bytenr, level, dirid));
        Ok(((bytenr, level), dirid))
    }
    fn tree(&mut self, disk: &mut dyn Disk, id: u64) -> Result<(u64, u8)> { Ok(self.root(disk, id)?.0) }

    fn inode(&mut self, disk: &mut dyn Disk, p: Place) -> Result<Inode> {
        if p.ino == EMPTY { return Ok(Inode { mode: S_IFDIR | 0o755, size: 0, mtime: 0 }); }
        let t = self.tree(disk, p.tree)?;
        inode(&self.find(disk, t, (p.ino, INODE_ITEM, 0))?.ok_or(Error::Corrupt)?)
    }
    /// What a directory entry in folder `dir` of subvolume `tree` leads to. A subvolume
    /// counts only if the root tree links it there (a ROOT_REF from `tree` with this folder
    /// and name): a snapshot copies the entries of subvolumes nested in what it copied, not
    /// the subvolumes, and those show as empty folders, as on Linux.
    fn follow(&mut self, disk: &mut dyn Disk, tree: u64, dir: u64, item: &DirItem) -> Result<Place> {
        if item.location.1 != ROOT_ITEM { return Ok(Place { tree, ino: item.location.0 }); }
        let sub = item.location.0;
        let linked = match self.find(disk, self.root_tree, (tree, ROOT_REF, sub))? {
            Some(r) => {
                let h = get(&r, 0, 18)?;
                le64(h, 0) == dir && get(&r, 18, le16(h, 16) as usize)? == &item.name[..]
            }
            None => false,
        };
        if !linked { return Ok(Place { tree, ino: EMPTY }); }
        let (_, dirid) = self.root(disk, sub)?;
        Ok(Place { tree: sub, ino: dirid })
    }
    fn lookup(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Place> {
        let (_, dirid) = self.root(disk, self.top)?;
        let mut cur = Place { tree: self.top, ino: dirid };
        for name in crate::parts(path)? {
            let ino = self.inode(disk, cur)?;
            match ino.mode & S_IFMT { S_IFDIR => {}, S_IFLNK => return Err(Error::Unsupported), _ => return Err(Error::NotDir) }
            if cur.ino == EMPTY { return Err(Error::NotFound); }
            let t = self.tree(disk, cur.tree)?;
            let d = self.find(disk, t, (cur.ino, DIR_ITEM, name_hash(name)))?.ok_or(Error::NotFound)?;
            let item = dir_items(&d)?.into_iter().find(|i| i.name == name).ok_or(Error::NotFound)?;
            cur = self.follow(disk, cur.tree, cur.ino, &item)?;
        }
        Ok(cur)
    }

    /// The bytes of a compressed extent, decompressed to `ram` bytes.
    fn unpack(kind: u8, packed: &[u8], ram: u64, sectorsize: u64) -> Result<Vec<u8>> {
        if ram > MAX_RAM { return Err(Error::Corrupt); }
        let ram = ram as usize;
        let mut out = match kind {
            1 => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(packed, ram).map_err(|_| Error::Corrupt)?,
            2 => crate::lzo::btrfs(packed, ram, sectorsize as usize)?,
            3 => zstd(packed, ram)?,
            _ => return Err(Error::Unsupported),
        };
        out.resize(ram, 0);
        Ok(out)
    }
    fn unpacked(&mut self, disk: &mut dyn Disk, bytenr: u64, disk_len: u64, kind: u8, ram: u64) -> Result<Rc<Vec<u8>>> {
        if let Some((b, d)) = &self.unpacked { if *b == bytenr { return Ok(d.clone()); } }
        if disk_len > MAX_RAM { return Err(Error::Corrupt); }
        let mut packed = vec![0u8; disk_len as usize];
        self.read_logical(disk, bytenr, &mut packed)?;
        let d = Rc::new(Self::unpack(kind, &packed, ram, self.sectorsize)?);
        self.unpacked = Some((bytenr, d.clone()));
        Ok(d)
    }
}

/// One zstd frame, as btrfs stores it (padded to the sector after the frame's end).
fn zstd(packed: &[u8], ram: usize) -> Result<Vec<u8>> {
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    use ruzstd::io::Read;
    let mut d = FrameDecoder::new();
    let mut input = packed;
    d.init(&mut input).map_err(|_| Error::Corrupt)?;
    let mut out = vec![0u8; ram];
    let mut done = 0;
    loop {
        d.decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(ram.max(1 << 16))).map_err(|_| Error::Corrupt)?;
        loop {
            let n = d.read(&mut out[done..]).map_err(|_| Error::Corrupt)?;
            done += n;
            if n == 0 || done == ram { break; }
        }
        if d.is_finished() || done == ram { break; }
        if input.is_empty() { return Err(Error::Corrupt); }
    }
    out.truncate(done);
    Ok(out)
}

impl Btrfs {
    /// A file's extent items that reach into `offset..end`, with where each starts in the file.
    fn extent_items(&mut self, disk: &mut dyn Disk, p: Place, offset: u64, end: u64) -> Result<Vec<(u64, Vec<u8>)>> {
        let t = self.tree(disk, p.tree)?;
        let mut items = Vec::new();
        self.walk(disk, t, (p.ino, EXTENT_DATA, offset), &mut |k, d| {
            if k.0 < p.ino || (k.0 == p.ino && k.1 < EXTENT_DATA) { return Ok(true); }
            if k.0 != p.ino || k.1 != EXTENT_DATA || k.2 >= end { return Ok(false); }
            items.push((k.2, d.to_vec()));
            Ok(true)
        })?;
        Ok(items)
    }
}

impl Volume for Btrfs {
    fn format(&self) -> Format { Format::Btrfs }
    fn label(&self) -> String { self.label.clone() }
    fn read_only(&self) -> bool { true }
    fn statfs(&mut self, _disk: &mut dyn Disk) -> Result<(u64, u64)> { Ok((self.total, self.total.saturating_sub(self.used))) }
    fn stat(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Stat> {
        let p = self.lookup(disk, path)?;
        let i = self.inode(disk, p)?;
        let kind = kind_of(i.mode).ok_or(Error::Unsupported)?;
        Ok(Stat { kind, size: if kind == Kind::Dir { 0 } else { i.size }, mtime: i.mtime })
    }
    fn list(&mut self, disk: &mut dyn Disk, path: &[u8]) -> Result<Vec<Entry>> {
        let p = self.lookup(disk, path)?;
        if self.inode(disk, p)?.mode & S_IFMT != S_IFDIR { return Err(Error::NotDir); }
        if p.ino == EMPTY { return Ok(Vec::new()); }
        let t = self.tree(disk, p.tree)?;
        let mut items = Vec::new();
        let mut bad = false;
        self.walk(disk, t, (p.ino, DIR_INDEX, 0), &mut |k, d| {
            if k < (p.ino, DIR_INDEX, 0) { return Ok(true); }
            if k.0 != p.ino || k.1 != DIR_INDEX { return Ok(false); }
            match dir_items(d) { Ok(mut i) => items.append(&mut i), Err(_) => bad = true }
            Ok(true)
        })?;
        if bad { return Err(Error::Corrupt); }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let Ok(name) = String::from_utf8(item.name.clone()) else { continue };
            let (kind, size) = match item.ftype {
                2 => (Kind::Dir, 0),
                1 | 7 if item.location.1 == INODE_ITEM => {
                    match self.inode(disk, Place { tree: p.tree, ino: item.location.0 }) { Ok(i) => (Kind::File, i.size), Err(_) => continue }
                }
                _ => continue,
            };
            out.push(Entry { name, kind, size });
        }
        Ok(out)
    }
    fn extents(&mut self, disk: &mut dyn Disk, path: &[u8], offset: u64, len: u64) -> Result<Vec<(u64, u64)>> {
        let p = self.lookup(disk, path)?;
        let i = self.inode(disk, p)?;
        if p.ino == EMPTY || i.mode & S_IFMT != S_IFREG { return Err(Error::Unsupported); }
        let end = offset.saturating_add(len).min(i.size);
        let (mut at, mut runs) = (offset, Vec::<(u64, u64)>::new());
        for (file_at, d) in self.extent_items(disk, p, offset, end)? {
            let h = get(&d, 0, 21)?;
            if h[20] == 0 { break; }
            let r = get(&d, 21, 32)?;
            let (bytenr, ext_off, stop) = (le64(r, 0), le64(r, 16), file_at.saturating_add(le64(r, 24)).min(end));
            if stop <= at { continue; }
            // Only a regular piece, neither compressed nor encrypted, is on the disk as it is.
            if h[20] != 1 || h[16] != 0 || h[17] != 0 || le16(h, 18) != 0 || bytenr == 0 || file_at > at { break; }
            while at < stop {
                let from = bytenr.checked_add(ext_off + (at - file_at)).ok_or(Error::Corrupt)?;
                let (disk_at, room) = self.map(from)?;
                let n = room.min(stop - at);
                if n == 0 { return Err(Error::Corrupt); }
                match runs.last_mut() { Some(last) if last.0 + last.1 == disk_at => last.1 += n, _ => runs.push((disk_at, n)) }
                at += n;
            }
        }
        Ok(runs)
    }
    fn read(&mut self, disk: &mut dyn Disk, path: &[u8], offset: u64, buf: &mut [u8]) -> Result<usize> {
        let p = self.lookup(disk, path)?;
        let i = self.inode(disk, p)?;
        if p.ino == EMPTY { return Err(Error::IsDir); }
        match i.mode & S_IFMT { S_IFREG | S_IFLNK => {}, S_IFDIR => return Err(Error::IsDir), _ => return Err(Error::Unsupported) }
        if offset >= i.size { return Ok(0); }
        let n = (i.size - offset).min(buf.len() as u64) as usize;
        let buf = &mut buf[..n];
        buf.fill(0);
        let end = offset + n as u64;
        for (file_at, d) in self.extent_items(disk, p, offset, end)? {
            let h = get(&d, 0, 21)?;
            let (ram, comp, enc, kind) = (le64(h, 8), h[16], h[17], h[20]);
            if enc != 0 || le16(h, 18) != 0 { return Err(Error::Unsupported); }
            // (bytes of the extent, offset of file_at within them, extent length in the file)
            let copy = |src: &[u8], skip: u64, len: u64, buf: &mut [u8]| {
                let (lo, hi) = (file_at.max(offset), (file_at + len).min(end));
                if lo >= hi { return; }
                let from = (skip + lo - file_at) as usize;
                let take = (hi - lo) as usize;
                if let Some(s) = src.get(from..from + take) { buf[(lo - offset) as usize..(hi - offset) as usize].copy_from_slice(s); }
            };
            match kind {
                0 => {
                    let inline = &d[21..];
                    if comp == 0 { copy(inline, 0, inline.len() as u64, buf); } else {
                        let data = Btrfs::unpack(comp, inline, ram, self.sectorsize)?;
                        copy(&data, 0, data.len() as u64, buf);
                    }
                }
                1 | 2 => {
                    let r = get(&d, 21, 32)?;
                    let (bytenr, disk_len, ext_off, num) = (le64(r, 0), le64(r, 8), le64(r, 16), le64(r, 24));
                    // A hole, or space reserved but never written: zeros.
                    if bytenr == 0 || kind == 2 { continue; }
                    if comp == 0 {
                        let (lo, hi) = (file_at.max(offset), (file_at + num).min(end));
                        if lo >= hi { continue; }
                        let src = bytenr.checked_add(ext_off + lo - file_at).ok_or(Error::Corrupt)?;
                        self.read_logical(disk, src, &mut buf[(lo - offset) as usize..(hi - offset) as usize])?;
                    } else {
                        let data = self.unpacked(disk, bytenr, disk_len, comp, ram)?;
                        copy(&data, ext_off, num, buf);
                    }
                }
                _ => return Err(Error::Corrupt),
            }
        }
        Ok(n)
    }
}
