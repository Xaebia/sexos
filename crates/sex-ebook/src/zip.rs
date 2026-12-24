// SPDX-License-Identifier: GPL-3.0-only
//! Reading ZIP archives held in memory: the central directory, then each member stored
//! or deflated. Enough for EPUB and CBZ; no ZIP64, encryption or multi-disk archives.
//! Sizes and IEEE CRC32 come from the central directory, match the local header, and
//! every read is verified and bounded by them.
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No end-of-central-directory record: not a ZIP archive.
    NotZip,
    /// The directory or a member header points outside the archive.
    Damaged,
    /// A compression method other than stored or deflate, or an encrypted member.
    Unsupported,
    /// The member's header, length, or CRC32 did not match.
    Corrupt,
    /// The member is larger than the caller allows.
    TooLarge,
    /// No member by that name.
    Missing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    method: u16,
    flags: u16,
    crc: u32,
    compressed: usize,
    pub size: usize,
    local: usize,
    name_range: (usize, usize),
}

/// Open-addressed `#![no_std]` string-to-index map preserving first-match order.
pub(crate) struct StrIndex {
    slots: Vec<u32>,
}

impl StrIndex {
    pub(crate) fn build<'a>(len: usize, ascii_lower: bool, mut key: impl FnMut(usize) -> &'a str) -> Self {
        if len == 0 {
            return Self { slots: Vec::new() };
        }
        let cap = len.saturating_mul(2).max(8).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for i in 0..len {
            let k = key(i);
            let mut slot = (hash_str(k.as_bytes(), ascii_lower) as usize) & mask;
            loop {
                let cur = slots[slot];
                if cur == 0 {
                    slots[slot] = (i as u32) + 1;
                    break;
                }
                let prev = key((cur - 1) as usize);
                let eq = if ascii_lower { prev.eq_ignore_ascii_case(k) } else { prev == k };
                if eq {
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        Self { slots }
    }

    pub(crate) fn get<'a>(&self, target: &str, ascii_lower: bool, mut key: impl FnMut(usize) -> &'a str) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut slot = (hash_str(target.as_bytes(), ascii_lower) as usize) & mask;
        loop {
            let cur = self.slots[slot];
            if cur == 0 {
                return None;
            }
            let idx = (cur - 1) as usize;
            let k = key(idx);
            let eq = if ascii_lower { k.eq_ignore_ascii_case(target) } else { k == target };
            if eq {
                return Some(idx);
            }
            slot = (slot + 1) & mask;
        }
    }
}

fn hash_str(bytes: &[u8], ascii_lower: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        let b = if ascii_lower { b.to_ascii_lowercase() } else { b };
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

const CRC_TABLES: [[u32; 256]; 8] = make_crc_tables();

const fn make_crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut slice = 1;
    while slice < 8 {
        let mut j = 0;
        while j < 256 {
            let prev = t[slice - 1][j];
            t[slice][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            j += 1;
        }
        slice += 1;
    }
    t
}

/// Computes the IEEE 802.3 CRC32 checksum of `data` using slicing-by-8.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC_TABLES[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

pub struct Zip<'a> {
    data: &'a [u8],
    pub entries: Vec<Entry>,
    exact_idx: StrIndex,
    ci_idx: StrIndex,
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    let end = i.checked_add(2)?;
    b.get(i..end).map(|s| u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    let end = i.checked_add(4)?;
    b.get(i..end).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// True when `data` starts like a ZIP archive.
pub fn is_zip(data: &[u8]) -> bool { data.starts_with(b"PK\x03\x04") || data.starts_with(b"PK\x05\x06") }

impl<'a> Zip<'a> {
    pub fn open(data: &'a [u8]) -> Result<Zip<'a>, Error> {
        if data.len() < 22 {
            return Err(Error::NotZip);
        }
        // The end record is in the last 64 KiB + 22 bytes (the comment is at most 64 KiB).
        let lowest = data.len().saturating_sub(22 + 0xFFFF);
        let highest = data.len() - 22;
        let end = (lowest..=highest)
            .rev()
            .find(|&i| {
                data[i..].starts_with(b"PK\x05\x06")
                    && u16_at(data, i + 20).is_some_and(|cl| i + 22 + cl as usize == data.len())
            })
            .or_else(|| (lowest..=highest).rev().find(|&i| data[i..].starts_with(b"PK\x05\x06")))
            .ok_or(Error::NotZip)?;

        let comment_len = u16_at(data, end + 20).ok_or(Error::Damaged)? as usize;
        if end + 22 + comment_len > data.len() {
            return Err(Error::Damaged);
        }
        let disk_num = u16_at(data, end + 4).ok_or(Error::Damaged)?;
        let cd_disk = u16_at(data, end + 6).ok_or(Error::Damaged)?;
        if disk_num != 0 || cd_disk != 0 {
            return Err(Error::Unsupported);
        }
        let disk_entries = u16_at(data, end + 8).ok_or(Error::Damaged)? as usize;
        let count = u16_at(data, end + 10).ok_or(Error::Damaged)? as usize;
        if disk_entries != count {
            return Err(Error::Damaged);
        }
        let cd_size = u32_at(data, end + 12).ok_or(Error::Damaged)? as usize;
        let cd_offset = u32_at(data, end + 16).ok_or(Error::Damaged)? as usize;
        let cd_end = cd_offset.checked_add(cd_size).ok_or(Error::Damaged)?;
        if cd_offset > end || cd_end > end {
            return Err(Error::Damaged);
        }
        // Each central directory header is at least 46 bytes; cap against archive bytes.
        let max_entries = (cd_end - cd_offset) / 46;
        if count > max_entries {
            return Err(Error::Damaged);
        }

        let mut entries = Vec::with_capacity(count);
        let mut at = cd_offset;
        for _ in 0..count {
            let hdr_end = at.checked_add(46).ok_or(Error::Damaged)?;
            if hdr_end > cd_end {
                return Err(Error::Damaged);
            }
            let hdr = &data[at..hdr_end];
            if u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) != 0x0201_4b50 {
                return Err(Error::Damaged);
            }
            let flags = u16::from_le_bytes([hdr[8], hdr[9]]);
            let method = u16::from_le_bytes([hdr[10], hdr[11]]);
            let crc = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
            let compressed = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
            let size = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]) as usize;
            let name_len = u16::from_le_bytes([hdr[28], hdr[29]]) as usize;
            let extra_len = u16::from_le_bytes([hdr[30], hdr[31]]) as usize;
            let comment_len = u16::from_le_bytes([hdr[32], hdr[33]]) as usize;
            if u16::from_le_bytes([hdr[34], hdr[35]]) != 0 {
                return Err(Error::Unsupported);
            }
            let local = u32::from_le_bytes([hdr[42], hdr[43], hdr[44], hdr[45]]) as usize;

            let name_end = hdr_end.checked_add(name_len).ok_or(Error::Damaged)?;
            let extra_end = name_end.checked_add(extra_len).ok_or(Error::Damaged)?;
            let next = extra_end.checked_add(comment_len).ok_or(Error::Damaged)?;
            if next > cd_end {
                return Err(Error::Damaged);
            }
            let name_bytes = &data[hdr_end..name_end];
            entries.push(Entry {
                name: String::from_utf8_lossy(name_bytes).into_owned(),
                method,
                flags,
                crc,
                compressed,
                size,
                local,
                name_range: (hdr_end, name_end),
            });
            at = next;
        }
        if at != cd_end {
            return Err(Error::Damaged);
        }
        let exact_idx = StrIndex::build(entries.len(), false, |i| &entries[i].name);
        let ci_idx = StrIndex::build(entries.len(), true, |i| &entries[i].name);
        Ok(Zip { data, entries, exact_idx, ci_idx })
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        let idx = self
            .exact_idx
            .get(name, false, |i| &self.entries[i].name)
            .or_else(|| self.ci_idx.get(name, true, |i| &self.entries[i].name))?;
        Some(&self.entries[idx])
    }

    /// The member called `name`, unpacked, if it is at most `max` bytes.
    pub fn read(&self, name: &str, max: usize) -> Result<Vec<u8>, Error> {
        let e = self.entry(name).ok_or(Error::Missing)?;
        self.read_entry(e, max)
    }

    pub fn read_entry(&self, e: &Entry, max: usize) -> Result<Vec<u8>, Error> {
        if e.size > max {
            return Err(Error::TooLarge);
        }
        if e.flags & 0x0041 != 0 {
            return Err(Error::Unsupported);
        }
        let d = self.data;
        let lfh_end = e.local.checked_add(30).ok_or(Error::Damaged)?;
        let lfh = d.get(e.local..lfh_end).ok_or(Error::Damaged)?;
        if u32::from_le_bytes([lfh[0], lfh[1], lfh[2], lfh[3]]) != 0x0403_4b50 {
            return Err(Error::Damaged);
        }
        let l_flags = u16::from_le_bytes([lfh[6], lfh[7]]);
        let l_method = u16::from_le_bytes([lfh[8], lfh[9]]);
        let l_crc = u32::from_le_bytes([lfh[14], lfh[15], lfh[16], lfh[17]]);
        let l_compressed = u32::from_le_bytes([lfh[18], lfh[19], lfh[20], lfh[21]]) as usize;
        let l_size = u32::from_le_bytes([lfh[22], lfh[23], lfh[24], lfh[25]]) as usize;
        let name_len = u16::from_le_bytes([lfh[26], lfh[27]]) as usize;
        let extra_len = u16::from_le_bytes([lfh[28], lfh[29]]) as usize;

        let name_end = lfh_end.checked_add(name_len).ok_or(Error::Damaged)?;
        let start = name_end.checked_add(extra_len).ok_or(Error::Damaged)?;
        let l_name = d.get(lfh_end..name_end).ok_or(Error::Damaged)?;
        let cd_name = d.get(e.name_range.0..e.name_range.1).unwrap_or(e.name.as_bytes());
        if l_name != cd_name || l_flags != e.flags || l_method != e.method {
            return Err(Error::Corrupt);
        }
        if (e.flags & 0x0008) != 0 {
            let zeroed = l_crc == 0 && l_compressed == 0 && l_size == 0;
            let exact = l_crc == e.crc && l_compressed == e.compressed && l_size == e.size;
            if !zeroed && !exact {
                return Err(Error::Corrupt);
            }
        } else if l_crc != e.crc || l_compressed != e.compressed || l_size != e.size {
            return Err(Error::Corrupt);
        }

        let data_end = start.checked_add(e.compressed).ok_or(Error::Damaged)?;
        let raw = d.get(start..data_end).ok_or(Error::Damaged)?;
        match e.method {
            0 => {
                if e.compressed != e.size || crc32(raw) != e.crc {
                    return Err(Error::Corrupt);
                }
                Ok(raw.to_vec())
            }
            8 => {
                let options = zune_inflate::DeflateOptions::default().set_limit(e.size.max(1)).set_size_hint(e.size);
                let out = zune_inflate::DeflateDecoder::new_with_options(raw, options).decode_deflate().map_err(|_| Error::Corrupt)?;
                if out.len() != e.size || crc32(&out) != e.crc {
                    return Err(Error::Corrupt);
                }
                Ok(out)
            }
            _ => Err(Error::Unsupported),
        }
    }
}
