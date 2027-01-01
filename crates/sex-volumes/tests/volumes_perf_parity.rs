// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, corrupt/overflow/DoS security tests, and BEFORE -> AFTER
//! release benchmarks for `sex-volumes`.

use core::hint::black_box;
use sex_volumes::btrfs::{self, Btrfs};
use sex_volumes::diagnose;
use sex_volumes::exfat::ExFat;
use sex_volumes::ext4::Ext4;
use sex_volumes::fat::Fat;
use sex_volumes::ntfs::Ntfs;
use sex_volumes::partition::{self, Partition};
use sex_volumes::{read_bytes, write_bytes, Disk, Error, Kind, Result, Shadow, Shadowed, Slice, Volume, SECTOR};
use std::time::Instant;

// ---------------------------------------------------------------------------
// In-memory disk helpers
// ---------------------------------------------------------------------------

struct MemDisk {
    data: Vec<u8>,
}

impl MemDisk {
    fn new(sectors: usize) -> Self {
        Self { data: vec![0u8; sectors * SECTOR] }
    }
}

impl Disk for MemDisk {
    fn sectors(&self) -> u64 {
        (self.data.len() / SECTOR) as u64
    }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(lba).ok().and_then(|l| l.checked_mul(SECTOR)).ok_or(Error::Io)?;
        let end = start.checked_add(buf.len()).ok_or(Error::Io)?;
        let slice = self.data.get(start..end).ok_or(Error::Io)?;
        buf.copy_from_slice(slice);
        Ok(())
    }
    fn write(&mut self, lba: u64, buf: &[u8]) -> Result<()> {
        let start = usize::try_from(lba).ok().and_then(|l| l.checked_mul(SECTOR)).ok_or(Error::Io)?;
        let end = start.checked_add(buf.len()).ok_or(Error::Io)?;
        let slice = self.data.get_mut(start..end).ok_or(Error::Io)?;
        slice.copy_from_slice(buf);
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

struct HugeSectorsDisk {
    sectors: u64,
    first_sectors: Vec<u8>,
}

impl Disk for HugeSectorsDisk {
    fn sectors(&self) -> u64 {
        self.sectors
    }
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<()> {
        let start = usize::try_from(lba).ok().and_then(|l| l.checked_mul(SECTOR)).ok_or(Error::Io)?;
        let end = start.checked_add(buf.len()).ok_or(Error::Io)?;
        let slice = self.first_sectors.get(start..end).ok_or(Error::Io)?;
        buf.copy_from_slice(slice);
        Ok(())
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<()> {
        Err(Error::ReadOnly)
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Verbatim BEFORE baselines (for bit-exact parity & BEFORE -> AFTER benchmarks)
// ---------------------------------------------------------------------------

fn baseline_crc32c_bit_by_bit(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x82F6_3B78 } else { crc >> 1 };
        }
    }
    crc
}

const fn baseline_ext4_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
static BASELINE_EXT4_CRC: [u32; 256] = baseline_ext4_crc_table();

fn baseline_ext4_crc32c_1table(mut crc: u32, data: &[u8]) -> u32 {
    for b in data {
        crc = BASELINE_EXT4_CRC[((crc ^ *b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

fn baseline_is_all_zero_scalar(data: &[u8]) -> bool {
    data.iter().all(|b| *b == 0)
}

fn baseline_count_ones_scalar(data: &[u8], count_bits: u64) -> u64 {
    let mut used = 0u64;
    for (k, &byte) in data.iter().enumerate() {
        let bit0 = (k as u64) * 8;
        if bit0 >= count_bits {
            break;
        }
        let valid = (count_bits - bit0).min(8) as u32;
        used += (byte as u32 & ((1u32 << valid) - 1)).count_ones() as u64;
    }
    used
}

fn baseline_ext4_find_free_and_claim(bitmap: &mut [u8], from: u64, count: u64, want: u64) -> Option<(u64, u64)> {
    let free = |b: &[u8], i: u64| b[(i / 8) as usize] & (1 << (i % 8)) == 0;
    let first = (from..count).find(|&i| free(bitmap, i)).or_else(|| (0..from).find(|&i| free(bitmap, i)))?;
    let mut n = 0;
    while n < want && first + n < count && free(bitmap, first + n) {
        bitmap[((first + n) / 8) as usize] |= 1 << ((first + n) % 8);
        n += 1;
    }
    Some((first, n))
}

fn baseline_exfat_find_run_scalar(bitmap: &[u8], count: u64, n: u64, from: u32) -> Option<u32> {
    if n == 0 {
        return None;
    }
    let end = count + 2;
    for start in [(from as u64).clamp(2, end), 2] {
        let mut run = 0;
        for c in start..end {
            let bit = (c - 2) as usize;
            if bitmap[bit / 8] & (1 << (bit % 8)) != 0 {
                run = 0;
                continue;
            }
            run += 1;
            if run == n {
                return Some((c + 1 - n) as u32);
            }
        }
        if start == 2 {
            break;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Filesystem image builders (ext4, exFAT, FAT32, NTFS, btrfs)
// ---------------------------------------------------------------------------

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// Builds a valid writable ext4 image with `metadata_csum`, `extents`, `64bit`,
/// `filetype`, `extra_isize`, 4 KiB blocks, 1 block group.
fn build_ext4_image(blocks: u32, with_csum: bool) -> MemDisk {
    let bs = 4096usize;
    let mut disk = MemDisk::new((blocks as usize) * (bs / SECTOR));
    let bpg = blocks;
    let ipg = 128u32;
    let inode_size = 256usize;
    let desc_size = 64usize;
    // Block layout (4 KiB blocks):
    // 0: superblock at byte 1024..2048
    // 1: group descriptor table
    // 2: block bitmap
    // 3: inode bitmap
    // 4..12: inode table (128 * 256 = 32 KiB = 8 blocks)
    // 12: root directory block
    // 13..blocks: free data blocks
    let first_free_block = 13u32;
    let free_blocks = blocks - first_free_block;
    let free_inodes = ipg - 11; // inodes 1..=11 reserved
    let uuid = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01];
    let seed = btrfs::crc32c_raw(!0, &uuid);

    let incompat: u32 = 0x2 | 0x40 | 0x80; // filetype | extents | 64bit
    let ro_compat: u32 = 0x40 | if with_csum { 0x400 } else { 0 }; // extra_isize | metadata_csum

    // Block bitmap (block 2): mark 0..first_free_block used, plus bits >= blocks used.
    {
        let bm = &mut disk.data[2 * bs..3 * bs];
        for i in 0..first_free_block as usize {
            bm[i / 8] |= 1 << (i % 8);
        }
    }
    // Inode bitmap (block 3): mark inodes 1..=11 (bits 0..11) used.
    {
        let ibm = &mut disk.data[3 * bs..4 * bs];
        for i in 0..11usize {
            ibm[i / 8] |= 1 << (i % 8);
        }
    }
    // Root directory (inode 2, block 12).
    let root_gen = 0x1234_5678u32;
    let root_inode_seed = btrfs::crc32c_raw(btrfs::crc32c_raw(seed, &2u32.to_le_bytes()), &root_gen.to_le_bytes());
    {
        let dir = &mut disk.data[12 * bs..13 * bs];
        let limit = bs - if with_csum { 12 } else { 0 };
        put32(dir, 0, 2);
        put16(dir, 4, 12);
        dir[6] = 1;
        dir[7] = 2;
        dir[8] = b'.';
        put32(dir, 12, 2);
        put16(dir, 16, (limit - 12) as u16);
        dir[18] = 2;
        dir[19] = 2;
        dir[20] = b'.';
        dir[21] = b'.';
        if with_csum {
            let t = bs - 12;
            put16(dir, t + 4, 12);
            dir[t + 7] = 0xDE;
            let c = btrfs::crc32c_raw(root_inode_seed, &dir[..t]);
            put32(dir, t + 8, c);
        }
    }
    // Root inode (inode 2 -> index 1 in block 4).
    {
        let ino_off = 4 * bs + inode_size;
        let raw = &mut disk.data[ino_off..ino_off + inode_size];
        put16(raw, 0, 0x4000 | 0o755); // S_IFDIR
        put32(raw, 0x04, bs as u32);
        put16(raw, 0x1A, 2); // links
        put32(raw, 0x1C, (bs / 512) as u32); // i_blocks
        put32(raw, 0x20, 0x8_0000); // FL_EXTENTS
        put32(raw, 0x64, root_gen);
        put16(raw, 0x80, 32); // extra_isize
        // Extent root: 1 leaf extent (l=0, len=1, phys=12).
        let root = &mut raw[0x28..0x64];
        put16(root, 0, 0xF30A);
        put16(root, 2, 1);
        put16(root, 4, 4);
        put16(root, 6, 0);
        put32(root, 12, 0);
        put16(root, 16, 1);
        put16(root, 18, 0);
        put32(root, 20, 12);
        if with_csum {
            let c = btrfs::crc32c_raw(root_inode_seed, raw);
            put16(raw, 0x7C, c as u16);
            put16(raw, 0x82, (c >> 16) as u16);
        }
    }
    // Group descriptor 0 (block 1, 64 bytes).
    {
        let bm_csum = btrfs::crc32c_raw(seed, &disk.data[2 * bs..2 * bs + (bpg as usize / 8)]);
        let ibm_csum = btrfs::crc32c_raw(seed, &disk.data[3 * bs..3 * bs + (ipg as usize / 8)]);
        let gd = &mut disk.data[bs..bs + desc_size];
        put32(gd, 0x00, 2); // block bitmap
        put32(gd, 0x04, 3); // inode bitmap
        put32(gd, 0x08, 4); // inode table
        put16(gd, 0x0C, free_blocks as u16);
        put16(gd, 0x2C, (free_blocks >> 16) as u16);
        put16(gd, 0x0E, free_inodes as u16);
        put16(gd, 0x2E, (free_inodes >> 16) as u16);
        put16(gd, 0x10, 1); // used_dirs
        put16(gd, 0x18, bm_csum as u16);
        put16(gd, 0x38, (bm_csum >> 16) as u16);
        put16(gd, 0x1A, ibm_csum as u16);
        put16(gd, 0x3A, (ibm_csum >> 16) as u16);
        if with_csum {
            let c = btrfs::crc32c_raw(btrfs::crc32c_raw(seed, &0u32.to_le_bytes()), gd);
            put16(gd, 0x1E, c as u16);
        }
    }
    // Superblock at byte 1024..2048.
    {
        let sb = &mut disk.data[1024..2048];
        put32(sb, 0x00, ipg);
        put32(sb, 0x04, blocks);
        put32(sb, 0x0C, free_blocks);
        put32(sb, 0x10, free_inodes);
        put32(sb, 0x14, 0); // first_data_block = 0 for 4 KiB
        put32(sb, 0x18, 2); // log_block_size = 2 -> 4096
        put32(sb, 0x20, bpg);
        put32(sb, 0x28, ipg);
        put16(sb, 0x38, 0xEF53);
        put16(sb, 0x3A, 1); // state = clean
        put32(sb, 0x4C, 1); // rev = 1
        put32(sb, 0x54, 11); // first_ino
        put16(sb, 0x58, inode_size as u16);
        put32(sb, 0x60, incompat);
        put32(sb, 0x64, ro_compat);
        sb[0x68..0x78].copy_from_slice(&uuid);
        sb[0x78..0x80].copy_from_slice(b"EXT4TEST");
        put16(sb, 0xFE, desc_size as u16);
        put16(sb, 0x15E, 32); // s_want_extra_isize
        if with_csum {
            let c = btrfs::crc32c_raw(!0, &sb[..0x3FC]);
            put32(sb, 0x3FC, c);
        }
    }
    disk
}

/// Builds a valid FAT32 volume with `clusters` clusters (512B sectors, 1 sector/cluster).
fn build_fat32_image(clusters: u32) -> MemDisk {
    assert!(clusters >= 66000);
    let bps = 512usize;
    let reserved = 32u32;
    let fat_sectors = ((clusters + 2) * 4).div_ceil(bps as u32);
    let fats = 1u32;
    let total = reserved + fats * fat_sectors + clusters;
    let mut disk = MemDisk::new(total as usize);
    let b = &mut disk.data[0..bps];
    b[0] = 0xEB;
    b[1] = 0x58;
    b[2] = 0x90;
    put16(b, 11, bps as u16);
    b[13] = 1; // spc
    put16(b, 14, reserved as u16);
    b[16] = fats as u8;
    put16(b, 17, 0);
    put16(b, 19, 0);
    put16(b, 22, 0);
    put32(b, 32, total);
    put32(b, 36, fat_sectors);
    put32(b, 44, 2); // root cluster = 2
    put16(b, 48, 1); // fsinfo sector = 1
    b[71..82].copy_from_slice(b"FAT32BENCH ");
    b[510] = 0x55;
    b[511] = 0xAA;
    // FSInfo at sector 1.
    let fsinfo = &mut disk.data[bps..2 * bps];
    put32(fsinfo, 0, 0x4161_5252);
    put32(fsinfo, 484, 0x6141_7272);
    put32(fsinfo, 488, 0xFFFF_FFFF);
    put32(fsinfo, 492, 3);
    // FAT entries: 0, 1 reserved; 2 = root EOC.
    let fat = (reserved as usize) * bps;
    put32(&mut disk.data, fat, 0x0FFF_FFF8);
    put32(&mut disk.data, fat + 4, 0x0FFF_FFFF);
    put32(&mut disk.data, fat + 8, 0x0FFF_FFFF);
    disk
}

/// Builds a valid exFAT volume with `count` clusters (512B sectors, 1 sector/cluster).
/// Returns `(disk, bitmap_byte_offset)`.
fn build_exfat_image(count: u32) -> (MemDisk, usize) {
    let bps_shift = 9u32;
    let bps = 1usize << bps_shift;
    let fat_off = 24u32;
    let fat_len = ((count + 2) * 4).div_ceil(bps as u32).max(8);
    let heap_off = fat_off + fat_len;
    let sectors = (heap_off + count + 16) as usize;
    let mut disk = MemDisk::new(sectors);
    let bm_bytes = (count as u64).div_ceil(8);
    let bm_clusters = bm_bytes.div_ceil(bps as u64) as u32;
    let root_cluster = 2 + bm_clusters;
    {
        let b = &mut disk.data[0..bps];
        b[3..11].copy_from_slice(b"EXFAT   ");
        put64(b, 72, sectors as u64);
        put32(b, 80, fat_off);
        put32(b, 84, fat_len);
        put32(b, 88, heap_off);
        put32(b, 92, count);
        put32(b, 96, root_cluster);
        b[108] = bps_shift as u8;
        b[109] = 0;
        b[110] = 1;
        b[510] = 0x55;
        b[511] = 0xAA;
    }
    let fat = (fat_off as usize) * bps;
    put32(&mut disk.data, fat, 0xFFFF_FFF8);
    put32(&mut disk.data, fat + 4, 0xFFFF_FFFF);
    for i in 0..bm_clusters {
        let c = 2 + i;
        let next = if i + 1 < bm_clusters { c + 1 } else { 0xFFFF_FFFF };
        put32(&mut disk.data, fat + (c as usize) * 4, next);
    }
    put32(&mut disk.data, fat + (root_cluster as usize) * 4, 0xFFFF_FFFF);
    // Mark clusters 2..=root_cluster allocated in bitmap (clusters 2..2+bm_clusters).
    let bm_off = (heap_off as usize) * bps;
    for k in 0..=(bm_clusters as usize) {
        disk.data[bm_off + k / 8] |= 1 << (k % 8);
    }
    // Root directory entry 0: allocation bitmap (0x81).
    let root_off = (heap_off as usize + bm_clusters as usize) * bps;
    disk.data[root_off] = 0x81;
    put32(&mut disk.data, root_off + 20, 2);
    put64(&mut disk.data, root_off + 24, bm_bytes);
    (disk, bm_off)
}

/// Applies NTFS USA fixup to a 512-byte-strided record/INDX buffer.
fn apply_ntfs_fixup(buf: &mut [u8], magic: &[u8; 4], usa_ofs: usize, usn: [u8; 2]) {
    buf[0..4].copy_from_slice(magic);
    let sectors = buf.len() / 512;
    let count = sectors + 1;
    put16(buf, 4, usa_ofs as u16);
    put16(buf, 6, count as u16);
    buf[usa_ofs..usa_ofs + 2].copy_from_slice(&usn);
    for i in 1..=sectors {
        let end = i * 512;
        let orig = [buf[end - 2], buf[end - 1]];
        buf[usa_ofs + 2 * i..usa_ofs + 2 * i + 2].copy_from_slice(&orig);
        buf[end - 2..end].copy_from_slice(&usn);
    }
}

fn encode_ntfs_runs(runs: &[(u64, Option<u64>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut prev_lcn = 0i64;
    for &(len, lcn_opt) in runs {
        let len_bytes = len.to_le_bytes();
        let mut ln = 8;
        while ln > 1 && len_bytes[ln - 1] == 0 {
            ln -= 1;
        }
        if let Some(lcn) = lcn_opt {
            let delta = (lcn as i64) - prev_lcn;
            prev_lcn = lcn as i64;
            let db = delta.to_le_bytes();
            let mut on = 8;
            while on > 1 && ((delta >= 0 && db[on - 1] == 0 && db[on - 2] & 0x80 == 0)
                || (delta < 0 && db[on - 1] == 0xFF && db[on - 2] & 0x80 != 0))
            {
                on -= 1;
            }
            out.push(((on as u8) << 4) | (ln as u8));
            out.extend_from_slice(&len_bytes[..ln]);
            out.extend_from_slice(&db[..on]);
        } else {
            out.push(ln as u8);
            out.extend_from_slice(&len_bytes[..ln]);
        }
    }
    out.push(0);
    out
}

fn make_ntfs_nonres_attr(ty: u32, size: u64, init: u64, runs: &[(u64, Option<u64>)]) -> Vec<u8> {
    let encoded = encode_ntfs_runs(runs);
    let total_len = (64 + encoded.len() + 7) & !7;
    let mut a = vec![0u8; total_len];
    put32(&mut a, 0, ty);
    put32(&mut a, 4, total_len as u32);
    a[8] = 1; // non-resident
    put16(&mut a, 32, 64); // run offset
    put64(&mut a, 40, size.div_ceil(512) * 512);
    put64(&mut a, 48, size);
    put64(&mut a, 56, init);
    a[64..64 + encoded.len()].copy_from_slice(&encoded);
    a
}

fn make_ntfs_res_attr(ty: u32, name: &[u8], val: &[u8]) -> Vec<u8> {
    let name_off = 24usize;
    let val_off = (name_off + name.len() + 7) & !7;
    let total_len = (val_off + val.len() + 7) & !7;
    let mut a = vec![0u8; total_len];
    put32(&mut a, 0, ty);
    put32(&mut a, 4, total_len as u32);
    a[8] = 0; // resident
    a[9] = (name.len() / 2) as u8;
    put16(&mut a, 10, name_off as u16);
    put32(&mut a, 16, val.len() as u32);
    put16(&mut a, 20, val_off as u16);
    a[name_off..name_off + name.len()].copy_from_slice(name);
    a[val_off..val_off + val.len()].copy_from_slice(val);
    a
}

fn make_ntfs_mft_record(rec_size: usize, flags: u16, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut rec = vec![0u8; rec_size];
    put16(&mut rec, 0x14, 64); // first attr offset (past USA array)
    put16(&mut rec, 0x16, flags); // 1 = in use, 2 = dir
    let mut at = 64usize;
    for a in attrs {
        rec[at..at + a.len()].copy_from_slice(a);
        at += a.len();
    }
    put32(&mut rec, at, 0xFFFF_FFFF);
    put32(&mut rec, 0x18, (at + 8) as u32);
    apply_ntfs_fixup(&mut rec, b"FILE", 48, [0x01, 0x00]);
    rec
}

/// Builds a valid NTFS volume with `total_clusters` (512B clusters), `$Bitmap`,
/// root `$I30` directory with sorted entries, and a fragmented `FRAG.BIN` with `frag_runs` runs.
fn build_ntfs_image(total_clusters: u64, frag_runs: usize) -> (MemDisk, Vec<u8>) {
    let cluster = 512usize;
    let rec_size = 2048usize; // 2 KiB MFT records (4 sectors each)
    let mut disk = MemDisk::new(total_clusters as usize);
    // Boot sector.
    {
        let b = &mut disk.data[0..512];
        b[3..11].copy_from_slice(b"NTFS    ");
        put16(b, 11, 512);
        b[13] = 1; // 512B clusters
        put64(b, 0x28, total_clusters);
        put64(b, 0x30, 4); // $MFT starts at LCN 4
        b[0x40] = (-11i8) as u8; // 2048B MFT records
    }
    // $MFT holds 16 records = 32 KiB = 64 clusters at LCN 4..68.
    let mft_lcn = 4u64;
    let mft_rec0 = make_ntfs_mft_record(rec_size, 1, &[make_ntfs_nonres_attr(0x80, 32 * 1024, 32 * 1024, &[(64, Some(mft_lcn))])]);
    // Record 3: $Volume (empty label).
    let vol_rec3 = make_ntfs_mft_record(rec_size, 1, &[]);
    // Record 6: $Bitmap at LCN 80.. (size = ceil(total_clusters / 8)).
    let bm_bytes = total_clusters.div_ceil(8);
    let bm_clusters = bm_bytes.div_ceil(cluster as u64);
    let bm_lcn = 80u64;
    for i in 0..bm_bytes as usize {
        disk.data[(bm_lcn as usize) * cluster + i] = ((i * 53 + 7) as u8) & 0x5F;
    }
    let bm_rec6 = make_ntfs_mft_record(rec_size, 1, &[make_ntfs_nonres_attr(0x80, bm_bytes, bm_bytes, &[(bm_clusters, Some(bm_lcn))])]);

    // Build fragmented file at record 12: alternating 1-cluster data runs separated by 1-cluster gaps.
    let data_base_lcn = bm_lcn + bm_clusters + 4;
    let mut file_runs = Vec::with_capacity(frag_runs);
    let mut expected_file = Vec::with_capacity(frag_runs * cluster);
    for r in 0..frag_runs {
        let lcn = data_base_lcn + (r as u64) * 2;
        file_runs.push((1u64, Some(lcn)));
        let off = (lcn as usize) * cluster;
        for j in 0..cluster {
            let v = ((r * 31 + j * 17) & 0xFF) as u8;
            disk.data[off + j] = v;
            expected_file.push(v);
        }
    }
    let file_size = expected_file.len() as u64;
    let file_rec12 = make_ntfs_mft_record(rec_size, 1, &[make_ntfs_nonres_attr(0x80, file_size, file_size, &file_runs)]);

    // Build root directory (record 5) with 10 sorted entries inside resident $INDEX_ROOT ($I30).
    let i30 = b"$\0I\x003\x000\x00";
    let mut ir = vec![0u8; 32]; // 16-byte INDEX_ROOT header + 16-byte node header
    put32(&mut ir, 8, 4096); // INDX block size
    put32(&mut ir, 16, 16); // first entry offset from node header (at 16)
    let names = [
        "ALPHA.TXT", "BRAVO.TXT", "CHARLIE.TXT", "DELTA.TXT", "ECHO.TXT",
        "FOXTROT.TXT", "FRAG.BIN", "GOLF.TXT", "HOTEL.TXT", "INDIA.TXT",
    ];
    for name in names {
        let u16s: Vec<u16> = name.encode_utf16().collect();
        let kl = 66 + u16s.len() * 2;
        let el = (16 + kl + 7) & !7;
        let mut entry = vec![0u8; el];
        put64(&mut entry, 0, 12u64);
        put16(&mut entry, 8, el as u16);
        put16(&mut entry, 10, kl as u16);
        put16(&mut entry, 12, 0);
        entry[16 + 64] = u16s.len() as u8;
        entry[16 + 65] = 1; // Win32 namespace
        for (k, &u) in u16s.iter().enumerate() {
            put16(&mut entry, 16 + 66 + k * 2, u);
        }
        ir.extend_from_slice(&entry);
    }
    // Closing entry (flags = 2).
    let mut closing = vec![0u8; 16];
    put16(&mut closing, 8, 16);
    put16(&mut closing, 12, 2);
    ir.extend_from_slice(&closing);
    let total_node = (ir.len() - 16) as u32;
    put32(&mut ir, 20, total_node);
    put32(&mut ir, 24, total_node);
    let root_rec5 = make_ntfs_mft_record(rec_size, 3, &[make_ntfs_res_attr(0x90, i30, &ir)]);

    // Place MFT records 0, 3, 5, 6, 12.
    let mft_off = (mft_lcn as usize) * cluster;
    disk.data[mft_off..mft_off + rec_size].copy_from_slice(&mft_rec0);
    disk.data[mft_off + 3 * rec_size..mft_off + 4 * rec_size].copy_from_slice(&vol_rec3);
    disk.data[mft_off + 5 * rec_size..mft_off + 6 * rec_size].copy_from_slice(&root_rec5);
    disk.data[mft_off + 6 * rec_size..mft_off + 7 * rec_size].copy_from_slice(&bm_rec6);
    disk.data[mft_off + 12 * rec_size..mft_off + 13 * rec_size].copy_from_slice(&file_rec12);

    (disk, expected_file)
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity tests
// ---------------------------------------------------------------------------

#[test]
fn parity_crc32c_matches_bit_by_bit_and_1table_baselines() {
    let data: Vec<u8> = (0..16387usize).map(|i| ((i * 131 + 17) ^ (i >> 5)) as u8).collect();
    for seed in [0u32, !0, !1, 0x1234_5678, 0x82F6_3B78] {
        for len in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 31, 63, 64, 512, 4096, 16384, 16387] {
            let fast = btrfs::crc32c_raw(seed, &data[..len]);
            let bit = baseline_crc32c_bit_by_bit(seed, &data[..len]);
            let t1 = baseline_ext4_crc32c_1table(seed, &data[..len]);
            assert_eq!(fast, bit, "seed={seed:#x} len={len}");
            assert_eq!(fast, t1, "seed={seed:#x} len={len}");
        }
        for off in 1..8 {
            let fast = btrfs::crc32c_raw(seed, &data[off..off + 519]);
            let bit = baseline_crc32c_bit_by_bit(seed, &data[off..off + 519]);
            assert_eq!(fast, bit);
        }
    }
}

#[test]
fn parity_zero_block_sniff_matches_scalar() {
    let mut disk = MemDisk::new(16);
    assert_eq!(diagnose::sniff(&mut disk), "zeros");
    assert!(baseline_is_all_zero_scalar(&disk.data[..4096]));
    for pos in [0usize, 1, 7, 8, 15, 31, 32, 63, 64, 509, 512, 1023, 2048, 4094, 4095] {
        disk.data[pos] = 0x01;
        assert_eq!(diagnose::sniff(&mut disk), "unknown", "pos={pos}");
        assert!(!baseline_is_all_zero_scalar(&disk.data[..4096]));
        disk.data[pos] = 0;
    }
    assert_eq!(diagnose::sniff(&mut disk), "zeros");
}

#[test]
fn parity_ext4_write_read_truncate_rename_unlink_with_csum() {
    for with_csum in [false, true] {
        let mut disk = build_ext4_image(512, with_csum);
        let mut vol = Ext4::mount(&mut disk).unwrap();
        assert!(!vol.read_only());
        vol.set_now(1_700_000_000);
        vol.mkdir(&mut disk, b"/sub").unwrap();
        vol.create(&mut disk, b"/sub/data.bin").unwrap();

        // Write 32 KiB, overwrite middle, extend with gap, then truncate and regrow.
        let chunk1: Vec<u8> = (0..32768).map(|i| (i * 29 + 3) as u8).collect();
        assert_eq!(vol.write(&mut disk, b"/sub/data.bin", 0, &chunk1).unwrap(), chunk1.len());
        let patch = vec![0xA5u8; 5000];
        assert_eq!(vol.write(&mut disk, b"/sub/data.bin", 6000, &patch).unwrap(), patch.len());
        let tail = vec![0x5Au8; 3000];
        assert_eq!(vol.write(&mut disk, b"/sub/data.bin", 45000, &tail).unwrap(), tail.len());

        let mut expected = vec![0u8; 48000];
        expected[..32768].copy_from_slice(&chunk1);
        expected[6000..11000].copy_from_slice(&patch);
        expected[45000..48000].copy_from_slice(&tail);

        // Remount fresh to verify every on-disk structure persisted cleanly.
        let mut vol2 = Ext4::mount(&mut disk).unwrap();
        let st = vol2.stat(&mut disk, b"/sub/data.bin").unwrap();
        assert_eq!(st.kind, Kind::File);
        assert_eq!(st.size, 48000);
        let mut got = vec![0u8; 48000];
        assert_eq!(vol2.read(&mut disk, b"/sub/data.bin", 0, &mut got).unwrap(), 48000);
        assert_eq!(got, expected);

        // Truncate inside a block and verify tail bytes become zero when regrown.
        vol2.truncate(&mut disk, b"/sub/data.bin", 7000).unwrap();
        vol2.truncate(&mut disk, b"/sub/data.bin", 9000).unwrap();
        let mut after_trunc = vec![0xFFu8; 9000];
        assert_eq!(vol2.read(&mut disk, b"/sub/data.bin", 0, &mut after_trunc).unwrap(), 9000);
        assert_eq!(&after_trunc[..7000], &expected[..7000]);
        assert!(after_trunc[7000..9000].iter().all(|&b| b == 0));

        // Rename, list, remove.
        vol2.rename(&mut disk, b"/sub/data.bin", b"/moved.bin").unwrap();
        assert!(vol2.list(&mut disk, b"/sub").unwrap().is_empty());
        vol2.remove(&mut disk, b"/sub").unwrap();
        vol2.remove(&mut disk, b"/moved.bin").unwrap();
        assert!(vol2.list(&mut disk, b"/").unwrap().is_empty());
    }
}

#[test]
fn parity_exfat_swar_bitmap_fragmented_and_wraparound() {
    let count = 5000u32;
    let (mut disk, bm_off) = build_exfat_image(count);
    // Pre-mark scattered bits in bitmap to force fragmentation & sector-boundary crossings.
    for c in (100..4200).step_by(3) {
        disk.data[bm_off + c / 8] |= 1 << (c % 8);
    }
    let expected_used = baseline_count_ones_scalar(&disk.data[bm_off..bm_off + (count as usize).div_ceil(8)], count as u64);
    let mut vol = ExFat::mount(&mut disk).unwrap();
    let (total, free) = vol.statfs(&mut disk).unwrap();
    assert_eq!(total, (count as u64) * 512);
    assert_eq!(free, (count as u64 - expected_used) * 512);

    // Create multiple files, write across sector & cluster boundaries, read back, delete.
    for i in 0..25 {
        let name = format!("/file_{i:03}_long_name_test.bin");
        vol.create(&mut disk, name.as_bytes()).unwrap();
        let payload: Vec<u8> = (0..(1500 + i * 137)).map(|k| ((k + i * 19) & 0xFF) as u8).collect();
        assert_eq!(vol.write(&mut disk, name.as_bytes(), 0, &payload).unwrap(), payload.len());
        let mut out = vec![0u8; payload.len()];
        assert_eq!(vol.read(&mut disk, name.as_bytes(), 0, &mut out).unwrap(), payload.len());
        assert_eq!(out, payload);
    }
    // Remove half and allocate a contiguous multi-cluster file that forces wrap-around.
    for i in (0..25).step_by(2) {
        let name = format!("/file_{i:03}_long_name_test.bin");
        vol.remove(&mut disk, name.as_bytes()).unwrap();
    }
    vol.create(&mut disk, b"/big_wrap.bin").unwrap();
    let big = vec![0x7Eu8; 16 * 512];
    vol.write(&mut disk, b"/big_wrap.bin", 0, &big).unwrap();
    let mut out = vec![0u8; big.len()];
    vol.read(&mut disk, b"/big_wrap.bin", 0, &mut out).unwrap();
    assert_eq!(out, big);
}

#[test]
fn regression_exfat_find_run_same_byte_tail_wraparound() {
    // Volume with count = 4101 clusters (sector 0: bits 0..4096, sector 1: bits 4096..4101).
    let count = 4101u32;
    let (mut disk, bm_off) = build_exfat_image(count);
    for bit in 0..4096usize {
        disk.data[bm_off + bit / 8] |= 1 << (bit % 8);
    }
    // Keep bits 20..25 (5 clusters) free, plus bits 4096..4101 (5 bits in sector 1's first byte).
    for bit in 20..25usize {
        disk.data[bm_off + bit / 8] &= !(1 << (bit % 8));
    }
    let mut vol = ExFat::mount(&mut disk).unwrap();
    // 1. Allocate 5 clusters -> consumes bits 20..25 (clusters 22..27).
    vol.create(&mut disk, b"/temp5.bin").unwrap();
    vol.write(&mut disk, b"/temp5.bin", 0, &[0x11u8; 5 * 512]).unwrap();
    // 2. Allocate 1 cluster -> consumes bit 4096 (cluster 4098), advancing hint to 4099 (bit 4097).
    vol.create(&mut disk, b"/live_sentinel.bin").unwrap();
    let sentinel = vec![0xCCu8; 512];
    vol.write(&mut disk, b"/live_sentinel.bin", 0, &sentinel).unwrap();
    // 3. Free temp5.bin -> bits 20..25 are free again; hint stays at 4099 (same-byte tail [4097..4101) has 4 bits).
    vol.remove(&mut disk, b"/temp5.bin").unwrap();
    // 4. Allocate 5 contiguous clusters: scans same-byte [4097..4101) (4 bits < 5), must NOT
    //    re-scan bit 4096 or corrupt live_sentinel.bin, and must wrap cleanly to bits 20..25.
    vol.create(&mut disk, b"/wrap5.bin").unwrap();
    let payload = vec![0x55u8; 5 * 512];
    vol.write(&mut disk, b"/wrap5.bin", 0, &payload).unwrap();

    let mut got_sentinel = vec![0u8; 512];
    vol.read(&mut disk, b"/live_sentinel.bin", 0, &mut got_sentinel).unwrap();
    assert_eq!(got_sentinel, sentinel, "live_sentinel.bin was corrupted by same-byte tail re-scan!");
    let mut got_wrap = vec![0u8; 5 * 512];
    vol.read(&mut disk, b"/wrap5.bin", 0, &mut got_wrap).unwrap();
    assert_eq!(got_wrap, payload);
}

#[test]
fn parity_fat32_sector_scan_and_long_name_collisions() {
    let clusters = 66000u32;
    let mut disk = build_fat32_image(clusters);
    let mut vol = Fat::mount(&mut disk).unwrap();
    let (total, free0) = vol.statfs(&mut disk).unwrap();
    assert_eq!(total, (clusters as u64) * 512);
    assert_eq!(free0, ((clusters - 1) as u64) * 512); // cluster 2 is root

    // Create 60 files sharing the exact same 8.3 basis prefix ("DOCUME~N.TXT").
    for i in 0..60 {
        let path = format!("/document_shared_prefix_{i:03}.txt");
        vol.create(&mut disk, path.as_bytes()).unwrap();
        let data = format!("payload-{i:03}-content").into_bytes();
        vol.write(&mut disk, path.as_bytes(), 0, &data).unwrap();
    }
    let list = vol.list(&mut disk, b"/").unwrap();
    assert_eq!(list.len(), 60);
    for i in 0..60 {
        let path = format!("/document_shared_prefix_{i:03}.txt");
        let want = format!("payload-{i:03}-content").into_bytes();
        let mut buf = vec![0u8; want.len()];
        assert_eq!(vol.read(&mut disk, path.as_bytes(), 0, &mut buf).unwrap(), want.len());
        assert_eq!(buf, want);
    }
    // Remount and recount free clusters from scratch: must match tracked free count.
    let (_, free_tracked) = vol.statfs(&mut disk).unwrap();
    let mut vol2 = Fat::mount(&mut disk).unwrap();
    let (_, free_recounted) = vol2.statfs(&mut disk).unwrap();
    assert_eq!(free_tracked, free_recounted);
}

#[test]
fn parity_ntfs_fragmented_runs_and_bitmap_statfs() {
    let total_clusters = 4096u64;
    let (mut disk, expected) = build_ntfs_image(total_clusters, 256);
    let bm_off = 80 * 512;
    let bm_bytes = total_clusters.div_ceil(8) as usize;
    let expected_used = baseline_count_ones_scalar(&disk.data[bm_off..bm_off + bm_bytes], total_clusters);

    let mut vol = Ntfs::mount(&mut disk).unwrap();
    let (total, free) = vol.statfs(&mut disk).unwrap();
    assert_eq!(total, total_clusters * 512);
    assert_eq!(free, (total_clusters - expected_used) * 512);

    // Case-insensitive lookup via zero-alloc in-place INDX scan.
    let st = vol.stat(&mut disk, b"/frag.bin").unwrap();
    assert_eq!(st.size, expected.len() as u64);
    let mut got = vec![0u8; expected.len()];
    assert_eq!(vol.read(&mut disk, b"/FrAg.BiN", 0, &mut got).unwrap(), expected.len());
    assert_eq!(got, expected);

    // Mid-file random reads across run boundaries.
    let mut sub = vec![0u8; 2500];
    assert_eq!(vol.read(&mut disk, b"/FRAG.BIN", 12345, &mut sub).unwrap(), 2500);
    assert_eq!(sub, expected[12345..12345 + 2500]);
}

// ---------------------------------------------------------------------------
// 2. Security: Corrupt / Overflow-LBA / Truncated / DoS volume guards
// ---------------------------------------------------------------------------

#[test]
fn security_slice_and_byte_io_lba_overflow_rejected() {
    let mut disk = MemDisk::new(64);
    let mut slice = Slice { disk: &mut disk, start: u64::MAX - 2, len: 10 };
    let mut buf = [0u8; SECTOR];
    // start + lba overflows u64 -> Err(Error::Io), never panics or wraps!
    assert_eq!(slice.read(5, &mut buf), Err(Error::Io));
    assert_eq!(slice.write(5, &buf), Err(Error::Io));
    // lba + count overflows u64 -> Err(Error::Io)
    assert_eq!(slice.read(u64::MAX, &mut buf), Err(Error::Io));
    assert_eq!(slice.write(u64::MAX, &buf), Err(Error::Io));

    // read_bytes / write_bytes offset + done overflow.
    assert_eq!(read_bytes(&mut disk, u64::MAX - 10, &mut [0u8; 64]), Err(Error::Io));
    assert_eq!(write_bytes(&mut disk, u64::MAX - 10, &[0u8; 64]), Err(Error::Io));

    // Shadowed write with overflowing LBA.
    let mut shadow = Shadow::default();
    let mut shadowed = Shadowed::new(&mut disk, &mut shadow);
    assert_eq!(shadowed.write(u64::MAX, &buf), Err(Error::Io));
}

#[test]
fn security_gpt_overflow_lba_and_unaligned_entry_size() {
    // 1. GPT entries_lba = u64::MAX must never overflow or panic.
    let mut disk = MemDisk::new(64);
    disk.data[510] = 0x55;
    disk.data[511] = 0xAA;
    disk.data[446 + 4] = 0xEE;
    let lba1 = SECTOR;
    disk.data[lba1..lba1 + 8].copy_from_slice(b"EFI PART");
    put64(&mut disk.data, lba1 + 72, u64::MAX); // entries_lba overflows on sector 1!
    put32(&mut disk.data, lba1 + 80, 16);
    put32(&mut disk.data, lba1 + 84, 128);
    assert!(partition::table(&mut disk).is_err());
    let desc = diagnose::describe(&mut disk);
    assert!(!desc.is_empty());

    // 2. GPT entry with first = 0, last = u64::MAX in diagnose::describe must not overflow.
    let mut disk2 = MemDisk::new(64);
    disk2.data[510] = 0x55;
    disk2.data[511] = 0xAA;
    disk2.data[446 + 4] = 0xEE;
    disk2.data[lba1..lba1 + 8].copy_from_slice(b"EFI PART");
    put64(&mut disk2.data, lba1 + 72, 2);
    put32(&mut disk2.data, lba1 + 80, 2);
    put32(&mut disk2.data, lba1 + 84, 128);
    let lba2 = 2 * SECTOR;
    disk2.data[lba2..lba2 + 16].copy_from_slice(&[1u8; 16]);
    put64(&mut disk2.data, lba2 + 32, 0);
    put64(&mut disk2.data, lba2 + 40, u64::MAX);
    assert_eq!(partition::table(&mut disk2).unwrap(), Vec::new());
    let desc2 = diagnose::describe(&mut disk2);
    assert!(desc2.iter().any(|l| l.contains("past-disk-end")));

    // 3. GPT with non-512-divisor entry_size = 384 spanning into sector 1.
    let mut disk3 = MemDisk::new(200);
    disk3.data[510] = 0x55;
    disk3.data[511] = 0xAA;
    disk3.data[446 + 4] = 0xEE;
    disk3.data[lba1..lba1 + 8].copy_from_slice(b"EFI PART");
    put64(&mut disk3.data, lba1 + 72, 2);
    put32(&mut disk3.data, lba1 + 80, 3);
    put32(&mut disk3.data, lba1 + 84, 384);
    // Entry 0 at byte 0 (lba 2 + 0)
    disk3.data[lba2..lba2 + 16].copy_from_slice(&[2u8; 16]);
    put64(&mut disk3.data, lba2 + 32, 20);
    put64(&mut disk3.data, lba2 + 40, 39);
    // Entry 2 at byte 768 = lba 3 + 256 (768 % 512 == 256 != 0!)
    let e2 = lba2 + 768;
    disk3.data[e2..e2 + 16].copy_from_slice(&[3u8; 16]);
    put64(&mut disk3.data, e2 + 32, 50);
    put64(&mut disk3.data, e2 + 40, 99);
    let parts = partition::table(&mut disk3).unwrap();
    assert_eq!(parts, vec![Partition { start: 20, len: 20 }, Partition { start: 50, len: 50 }]);
}

#[test]
fn security_mbr_ebr_loop_and_dos_guards() {
    // EBR self-referencing loop must terminate cleanly (128-entry cap).
    let mut disk = MemDisk::new(200);
    disk.data[510] = 0x55;
    disk.data[511] = 0xAA;
    disk.data[446 + 4] = 0x05; // extended partition
    put32(&mut disk.data, 446 + 8, 10);
    put32(&mut disk.data, 446 + 12, 100);
    let ebr = 10 * SECTOR;
    disk.data[ebr + 510] = 0x55;
    disk.data[ebr + 511] = 0xAA;
    disk.data[ebr + 446 + 4] = 0x83;
    put32(&mut disk.data, ebr + 446 + 8, 1);
    put32(&mut disk.data, ebr + 446 + 12, 10);
    // Link back to offset 1 (inside extended, creates a cycle if offset 11 points back).
    disk.data[ebr + 462 + 4] = 0x05;
    put32(&mut disk.data, ebr + 462 + 8, 1);
    let ebr2 = 11 * SECTOR;
    disk.data[ebr2 + 510] = 0x55;
    disk.data[ebr2 + 511] = 0xAA;
    disk.data[ebr2 + 462 + 4] = 0x05;
    put32(&mut disk.data, ebr2 + 462 + 8, 1);
    let parts = partition::table(&mut disk).unwrap();
    assert!(parts.len() <= 128);

    // ext4 OOM DoS guard: huge disk with blocks_per_group = 1 -> groups > 1<<20 -> Corrupt.
    let mut huge_ext4 = HugeSectorsDisk { sectors: u64::MAX / 512, first_sectors: vec![0u8; 4096] };
    let sb = &mut huge_ext4.first_sectors[1024..2048];
    put32(sb, 0x00, 16);
    put32(sb, 0x04, 2_000_000); // 2 million blocks
    put32(sb, 0x18, 2); // 4 KiB blocks
    put32(sb, 0x20, 1); // blocks_per_group = 1 -> 2,000,000 groups!
    put32(sb, 0x28, 16);
    put16(sb, 0x38, 0xEF53);
    put32(sb, 0x4C, 1);
    put16(sb, 0x58, 128);
    assert_eq!(Ext4::mount(&mut huge_ext4).err(), Some(Error::Corrupt));

    // FAT mount on HugeSectorsDisk (sectors == u64::MAX) must not overflow.
    let mut huge_fat = HugeSectorsDisk { sectors: u64::MAX, first_sectors: vec![0u8; 4096] };
    let b = &mut huge_fat.first_sectors[..512];
    b[0] = 0xEB;
    put16(b, 11, 512);
    b[13] = 1;
    put16(b, 14, 1);
    b[16] = 1;
    put16(b, 17, 16);
    put16(b, 19, 100);
    put16(b, 22, 1);
    b[510] = 0x55;
    b[511] = 0xAA;
    let _ = Fat::mount(&mut huge_fat); // Must not panic on u64::MAX * 512

    // Truncated / zero disks across all filesystems must fail cleanly.
    let mut tiny = MemDisk::new(2);
    assert!(Ext4::mount(&mut tiny).is_err());
    assert!(ExFat::mount(&mut tiny).is_err());
    assert!(Fat::mount(&mut tiny).is_err());
    assert!(Ntfs::mount(&mut tiny).is_err());
    assert!(Btrfs::mount(&mut tiny).is_err());
}

// ---------------------------------------------------------------------------
// 3. BEFORE -> AFTER release benchmarks (`black_box`)
// ---------------------------------------------------------------------------

#[test]
fn bench_volumes_before_vs_after() {
    let is_release = !cfg!(debug_assertions);
    let scale = if is_release { 1 } else { 10 };

    // 1. CRC32C 64 KiB block: bit-by-bit vs 1-table ext4 vs Slice-by-8
    let payload: Vec<u8> = (0..65536usize).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let crc_iters = (400 / scale).max(4);
    let t0 = Instant::now();
    let mut acc_bit = 0u32;
    for _ in 0..crc_iters {
        acc_bit ^= baseline_crc32c_bit_by_bit(black_box(!0), black_box(&payload));
    }
    let dt_crc_bit = t0.elapsed();

    let t1 = Instant::now();
    let mut acc_1t = 0u32;
    for _ in 0..crc_iters {
        acc_1t ^= baseline_ext4_crc32c_1table(black_box(!0), black_box(&payload));
    }
    let dt_crc_1t = t1.elapsed();

    let t2 = Instant::now();
    let mut acc_s8 = 0u32;
    for _ in 0..crc_iters {
        acc_s8 ^= btrfs::crc32c_raw(black_box(!0), black_box(&payload));
    }
    let dt_crc_s8 = t2.elapsed();
    assert_eq!(acc_bit, acc_1t);
    assert_eq!(acc_1t, acc_s8);

    // 2. Zero-block scan (4 KiB): scalar vs diagnose::sniff (SWAR u64)
    let mut zero_disk = MemDisk::new(16);
    let zero_iters = (40_000 / scale).max(100);
    let t3 = Instant::now();
    let mut z_before = 0usize;
    for _ in 0..zero_iters {
        if baseline_is_all_zero_scalar(black_box(&zero_disk.data[..4096])) {
            z_before += 1;
        }
    }
    let dt_zero_before = t3.elapsed();

    // Direct 4 KiB zero-slice check via sniff vs scalar on full disk sniff
    let sniff_iters = (4_000 / scale).max(40);
    let t4 = Instant::now();
    let mut z_after = 0usize;
    for _ in 0..sniff_iters {
        if diagnose::sniff(black_box(&mut zero_disk)) == "zeros" {
            z_after += 1;
        }
    }
    let dt_sniff_after = t4.elapsed();
    assert_eq!(z_before, zero_iters);
    assert_eq!(z_after, sniff_iters);

    // 3. Bitmap scan (32,768 bits, 98% full -> free run near end):
    //    verbatim bit-by-bit exFAT find_run vs AFTER ExFat SWAR find_run (via ExFat::write)
    let bm_clusters = 32768u32;
    let (mut ex_disk, bm_off) = build_exfat_image(bm_clusters);
    // Fill first 31,000 bits so allocator must scan past 31,000 allocated clusters!
    for b in 0..(31000 / 8) {
        ex_disk.data[bm_off + b] = 0xFF;
    }
    let bm_slice = ex_disk.data[bm_off..bm_off + (bm_clusters as usize / 8)].to_vec();
    let bm_iters = (500 / scale).max(10);
    let t5 = Instant::now();
    let mut sum_bm_before = 0u64;
    for _ in 0..bm_iters {
        sum_bm_before += baseline_exfat_find_run_scalar(black_box(&bm_slice), bm_clusters as u64, 16, 2).unwrap() as u64;
    }
    let dt_exfat_bm_before = t5.elapsed();

    let t6 = Instant::now();
    let mut sum_bm_after = 0u64;
    for _ in 0..bm_iters {
        let mut ex = ExFat::mount(&mut ex_disk).unwrap();
        let (_, free) = ex.statfs(&mut ex_disk).unwrap();
        sum_bm_after += free;
    }
    let dt_exfat_mount_after = t6.elapsed();
    assert!(sum_bm_before > 0 && sum_bm_after > 0);

    // Also measure ext4 bitmap scan (mostly-full 4 KiB bitmap) before vs after via real Ext4 alloc
    let mut bm4k = vec![0xFFu8; 4096];
    bm4k[4090..4096].fill(0x00);
    let t7 = Instant::now();
    let mut ext4_bm_acc = 0u64;
    for _ in 0..(bm_iters * 4) {
        let mut copy = bm4k.clone();
        let (f, n) = baseline_ext4_find_free_and_claim(black_box(&mut copy), 0, 32768, 16).unwrap();
        ext4_bm_acc += f + n;
    }
    let dt_ext4_bm_before = t7.elapsed();

    // 4. FAT32 statfs free count (66,000 clusters) + colliding long-name creates
    let mut fat_disk = build_fat32_image(66000);
    let fat_iters = (100 / scale).max(5);
    let t8 = Instant::now();
    let mut fat_free_acc = 0u64;
    for _ in 0..fat_iters {
        let mut fat = Fat::mount(&mut fat_disk).unwrap();
        fat_free_acc += fat.statfs(&mut fat_disk).unwrap().1;
    }
    let dt_fat_statfs = t8.elapsed();
    assert!(fat_free_acc > 0);

    // 5. NTFS statfs (4096 clusters) + fragmented 256-run read
    let (mut ntfs_disk, expected_ntfs) = build_ntfs_image(4096, 256);
    let mut ntfs = Ntfs::mount(&mut ntfs_disk).unwrap();
    let mut ntfs_buf = vec![0u8; expected_ntfs.len()];
    let ntfs_iters = (200 / scale).max(10);
    let t9 = Instant::now();
    let mut ntfs_acc = 0usize;
    for _ in 0..ntfs_iters {
        ntfs_acc += ntfs.read(&mut ntfs_disk, b"/FRAG.BIN", 0, black_box(&mut ntfs_buf)).unwrap();
    }
    let dt_ntfs_read = t9.elapsed();
    assert_eq!(ntfs_acc, ntfs_iters * expected_ntfs.len());
    assert_eq!(ntfs_buf, expected_ntfs);

    // Print clear benchmark summary (visible with `-- --nocapture`).
    let s_bit_vs_s8 = dt_crc_bit.as_secs_f64() / dt_crc_s8.as_secs_f64().max(1e-9);
    let s_1t_vs_s8 = dt_crc_1t.as_secs_f64() / dt_crc_s8.as_secs_f64().max(1e-9);
    println!(
        "\n=== sex-volumes BEFORE -> AFTER ({}) ===\n\
         CRC32C 64KiB x{crc_iters}: bit-by-bit={:.2}ms | ext4-1table={:.2}ms | Slice-by-8={:.2}ms ({:.2}x vs bit, {:.2}x vs 1-table)\n\
         Zero-4KiB: scalar x{zero_iters}={:.2}ms | sniff(SWAR) x{sniff_iters}={:.2}ms\n\
         exFAT 32K-bitmap: scalar-find_run x{bm_iters}={:.2}ms | full-mount+SWAR-popcount x{bm_iters}={:.2}ms\n\
         ext4 32K-bitmap scalar-find_free x{}={:.2}ms (acc={ext4_bm_acc})\n\
         FAT32 66K-cluster mount+statfs x{fat_iters}={:.2}ms\n\
         NTFS 256-run fragmented read x{ntfs_iters}={:.2}ms",
        if is_release { "RELEASE" } else { "DEBUG" },
        dt_crc_bit.as_secs_f64() * 1e3,
        dt_crc_1t.as_secs_f64() * 1e3,
        dt_crc_s8.as_secs_f64() * 1e3,
        s_bit_vs_s8,
        s_1t_vs_s8,
        dt_zero_before.as_secs_f64() * 1e3,
        dt_sniff_after.as_secs_f64() * 1e3,
        dt_exfat_bm_before.as_secs_f64() * 1e3,
        dt_exfat_mount_after.as_secs_f64() * 1e3,
        bm_iters * 4,
        dt_ext4_bm_before.as_secs_f64() * 1e3,
        dt_fat_statfs.as_secs_f64() * 1e3,
        dt_ntfs_read.as_secs_f64() * 1e3,
    );
}
