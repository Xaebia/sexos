// SPDX-License-Identifier: GPL-3.0-only
//! GPT disk layout scanner, IEEE CRC32 verification, and visual region map.

use crate::device::{BlockIo, SECTOR_512};
use crate::error::CorsetError;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

// -----------------------------------------------------------------------------
// IEEE 802.3 CRC-32 (Reflected polynomial 0xEDB88320)
// -----------------------------------------------------------------------------

/// Incremental IEEE CRC-32 calculation.
#[derive(Clone, Debug)]
pub struct Crc32(crc32fast::Hasher);

impl Crc32 {
    pub fn new() -> Self {
        Self(crc32fast::Hasher::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    pub fn finish(self) -> u32 {
        self.0.finalize()
    }
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the IEEE 802.3 CRC-32 checksum of `data`.
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

const HEX_PAIRS: [[u8; 2]; 256] = {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut table = [[0u8; 2]; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = [DIGITS[i >> 4], DIGITS[i & 0x0F]];
        i += 1;
    }
    table
};

/// Branchless ASCII hex decode table; maps all non-hex bytes (including >= 0x7F) to 0xFF.
const HEX_DECODE_LUT: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0;
    while i < 10 {
        table[(b'0' as usize) + i] = i as u8;
        i += 1;
    }
    let mut i = 0;
    while i < 6 {
        table[(b'a' as usize) + i] = (10 + i) as u8;
        table[(b'A' as usize) + i] = (10 + i) as u8;
        i += 1;
    }
    table
};

// -----------------------------------------------------------------------------
// GUID Definition & Constants
// -----------------------------------------------------------------------------

/// 128-bit GUID stored in mixed-endian GPT format (first 3 components little-endian).
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Guid(pub [u8; 16]);

impl Guid {
    pub const ZERO: Guid = Guid([0; 16]);

    /// Construct from standard big-endian / human components `a-b-c-d-e`.
    pub const fn new(a: u32, b: u16, c: u16, d: [u8; 8]) -> Self {
        let a_le = a.to_le_bytes();
        let b_le = b.to_le_bytes();
        let c_le = c.to_le_bytes();
        Guid([
            a_le[0], a_le[1], a_le[2], a_le[3],
            b_le[0], b_le[1],
            c_le[0], c_le[1],
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
        ])
    }

    /// Construct from raw 16 bytes directly as in on-disk GPT.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Guid(bytes)
    }

    /// Convert to on-disk 16-byte array.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn is_zero(&self) -> bool {
        self.0 == [0; 16]
    }

    /// Deterministic UUID generation from a seed / entropy.
    pub fn from_entropy(mut bytes: [u8; 16]) -> Self {
        // Set UUID v4 variant
        bytes[7] = (bytes[7] & 0x0F) | 0x40; // Version 4
        bytes[8] = (bytes[8] & 0x3F) | 0x80; // Variant RFC 4122
        Guid(bytes)
    }

    #[inline]
    fn format_hyphenated_bytes(&self) -> [u8; 36] {
        let b = &self.0;
        let p0 = HEX_PAIRS[b[3] as usize];
        let p1 = HEX_PAIRS[b[2] as usize];
        let p2 = HEX_PAIRS[b[1] as usize];
        let p3 = HEX_PAIRS[b[0] as usize];
        let p4 = HEX_PAIRS[b[5] as usize];
        let p5 = HEX_PAIRS[b[4] as usize];
        let p6 = HEX_PAIRS[b[7] as usize];
        let p7 = HEX_PAIRS[b[6] as usize];
        let p8 = HEX_PAIRS[b[8] as usize];
        let p9 = HEX_PAIRS[b[9] as usize];
        let p10 = HEX_PAIRS[b[10] as usize];
        let p11 = HEX_PAIRS[b[11] as usize];
        let p12 = HEX_PAIRS[b[12] as usize];
        let p13 = HEX_PAIRS[b[13] as usize];
        let p14 = HEX_PAIRS[b[14] as usize];
        let p15 = HEX_PAIRS[b[15] as usize];
        [
            p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], b'-',
            p4[0], p4[1], p5[0], p5[1], b'-',
            p6[0], p6[1], p7[0], p7[1], b'-',
            p8[0], p8[1], p9[0], p9[1], b'-',
            p10[0], p10[1], p11[0], p11[1], p12[0], p12[1],
            p13[0], p13[1], p14[0], p14[1], p15[0], p15[1],
        ]
    }

    /// Formats as standard canonical string `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
    pub fn to_hyphenated(&self) -> String {
        let out = self.format_hyphenated_bytes();
        let s = core::str::from_utf8(&out).unwrap_or("00000000-0000-0000-0000-000000000000");
        s.to_string()
    }

    /// Parses from standard canonical string `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
    pub fn parse(s: &str) -> Result<Self, CorsetError> {
        let s = s.trim();
        if s.len() != 36 {
            return Err(CorsetError::InvalidParameter("invalid GUID string length"));
        }
        let b = s.as_bytes();
        if b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
            return Err(CorsetError::InvalidParameter("invalid GUID hyphen placement"));
        }

        let mut bad = 0u8;
        let mut decode = |hi: u8, lo: u8| -> u8 {
            let h = HEX_DECODE_LUT[hi as usize];
            let l = HEX_DECODE_LUT[lo as usize];
            bad |= h | l;
            (h << 4) | (l & 0x0F)
        };

        let mut out = [0u8; 16];
        // Part 1: 4 bytes (little-endian on disk)
        out[3] = decode(b[0], b[1]);
        out[2] = decode(b[2], b[3]);
        out[1] = decode(b[4], b[5]);
        out[0] = decode(b[6], b[7]);

        // Part 2: 2 bytes (little-endian on disk)
        out[5] = decode(b[9], b[10]);
        out[4] = decode(b[11], b[12]);

        // Part 3: 2 bytes (little-endian on disk)
        out[7] = decode(b[14], b[15]);
        out[6] = decode(b[16], b[17]);

        // Part 4: 2 bytes (big-endian)
        out[8] = decode(b[19], b[20]);
        out[9] = decode(b[21], b[22]);

        // Part 5: 6 bytes (big-endian)
        out[10] = decode(b[24], b[25]);
        out[11] = decode(b[26], b[27]);
        out[12] = decode(b[28], b[29]);
        out[13] = decode(b[30], b[31]);
        out[14] = decode(b[32], b[33]);
        out[15] = decode(b[34], b[35]);

        if (bad & 0xF0) != 0 {
            return Err(CorsetError::InvalidParameter("non-hex character in GUID"));
        }

        Ok(Guid(out))
    }

    /// Human-friendly description for well-known partition types.
    pub fn human_type_name(&self) -> &'static str {
        if *self == TYPE_EFI_SYSTEM {
            "EFI System Partition"
        } else if *self == TYPE_SEXOS_BOOT {
            "SexOS Boot Slot"
        } else if *self == TYPE_SEXOS_DATA {
            "SexOS Data (SexFS)"
        } else if *self == TYPE_BDSM_ENCRYPTED {
            "BDSM Encrypted Volume"
        } else if *self == TYPE_MICROSOFT_BASIC_DATA {
            "Microsoft Basic Data (FAT/exFAT/NTFS)"
        } else if *self == TYPE_LINUX_FILESYSTEM {
            "Linux Filesystem"
        } else if *self == TYPE_LINUX_SWAP {
            "Linux Swap"
        } else if *self == TYPE_LINUX_LVM {
            "Linux LVM"
        } else if *self == TYPE_LINUX_LUKS {
            "Linux LUKS Encrypted"
        } else if self.is_zero() {
            "Unused Slot"
        } else {
            "Unknown Partition Type"
        }
    }
}

impl fmt::Debug for Guid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let out = self.format_hyphenated_bytes();
        let s = core::str::from_utf8(&out).unwrap_or("00000000-0000-0000-0000-000000000000");
        f.write_str("Guid(")?;
        f.write_str(s)?;
        f.write_str(")")
    }
}

impl fmt::Display for Guid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let out = self.format_hyphenated_bytes();
        let s = core::str::from_utf8(&out).unwrap_or("00000000-0000-0000-0000-000000000000");
        f.write_str(s)
    }
}

// Well-known Partition Type GUIDs
pub const TYPE_EFI_SYSTEM: Guid = Guid::new(
    0xC12A7328, 0xF81F, 0x11D2,
    [0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B],
);
pub const TYPE_SEXOS_BOOT: Guid = Guid::new(
    0x9B91C936, 0xD5FC, 0x4508,
    [0xA5, 0x1F, 0x2A, 0x5F, 0x03, 0xD9, 0xDB, 0x88],
);
pub const TYPE_SEXOS_DATA: Guid = Guid::new(
    0xC4DE67A4, 0xED02, 0x466C,
    [0x9A, 0xD5, 0x3F, 0x38, 0xC3, 0xC4, 0x76, 0xD6],
);
pub const TYPE_BDSM_ENCRYPTED: Guid = Guid::new(
    0xBD530001, 0x5E70, 0x4C79,
    [0x97, 0x11, 0x63, 0x72, 0x79, 0x70, 0x74, 0x31],
);
pub const TYPE_MICROSOFT_BASIC_DATA: Guid = Guid::new(
    0xEBD0A0A2, 0xB9E5, 0x4433,
    [0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7],
);
pub const TYPE_LINUX_FILESYSTEM: Guid = Guid::new(
    0x0FC63DAF, 0x8483, 0x4772,
    [0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4],
);
pub const TYPE_LINUX_SWAP: Guid = Guid::new(
    0x0657FD6D, 0xA4AB, 0x43C4,
    [0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F, 0x4F],
);
pub const TYPE_LINUX_LVM: Guid = Guid::new(
    0xE6D6D379, 0xF507, 0x44C2,
    [0xA2, 0x3C, 0x23, 0x8F, 0x2A, 0x3D, 0xF9, 0x28],
);
pub const TYPE_LINUX_LUKS: Guid = Guid::new(
    0xCA7D7CCB, 0x63ED, 0x4C53,
    [0x86, 0x72, 0x74, 0xCA, 0xB9, 0x55, 0xC7, 0x01],
);

// -----------------------------------------------------------------------------
// GPT On-Disk Structures
// -----------------------------------------------------------------------------

pub const GPT_SIGNATURE: &[u8; 8] = b"EFI PART";
pub const GPT_HEADER_SIZE: u32 = 92;
pub const DEFAULT_ENTRY_COUNT: u32 = 128;
pub const DEFAULT_ENTRY_SIZE: u32 = 128;

/// Parsed GPT Header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptHeader {
    pub my_lba: u64,
    pub alternate_lba: u64,
    pub first_usable_lba: u64,
    pub last_usable_lba: u64,
    pub disk_guid: Guid,
    pub partition_entry_lba: u64,
    pub number_of_partition_entries: u32,
    pub size_of_partition_entry: u32,
    pub partition_entry_array_crc32: u32,
}

impl GptHeader {
    /// Parse and verify a GPT header from a 512-byte sector.
    pub fn parse(sector: &[u8], expected_lba: u64) -> Result<Self, CorsetError> {
        let sector_size = sector.len() as u32;
        if sector_size < SECTOR_512 {
            return Err(CorsetError::GptCorrupt("sector buffer too small"));
        }
        if &sector[..8] != GPT_SIGNATURE {
            return Err(CorsetError::GptCorrupt("missing EFI PART signature"));
        }
        let read_u32 = |off: usize| u32::from_le_bytes(sector[off..off + 4].try_into().unwrap());
        let read_u64 = |off: usize| u64::from_le_bytes(sector[off..off + 8].try_into().unwrap());

        let revision = read_u32(8);
        if revision != 0x0001_0000 {
            return Err(CorsetError::GptCorrupt("unsupported GPT revision"));
        }
        let header_size = read_u32(12);
        if header_size < GPT_HEADER_SIZE || header_size > sector_size {
            return Err(CorsetError::GptCorrupt("invalid header size"));
        }

        // Verify Header CRC-32 (with CRC field at 16..20 zeroed out) without heap allocation
        let stored_crc = read_u32(16);
        let mut crc = Crc32::new();
        crc.update(&sector[..16]);
        crc.update(&[0u8; 4]);
        crc.update(&sector[20..header_size as usize]);
        let computed_crc = crc.finish();
        if stored_crc != computed_crc {
            return Err(CorsetError::GptCorrupt("header CRC32 mismatch"));
        }

        let my_lba = read_u64(24);
        if my_lba != expected_lba {
            return Err(CorsetError::GptCorrupt("header MyLBA does not match physical LBA"));
        }
        let alternate_lba = read_u64(32);
        if my_lba == alternate_lba {
            return Err(CorsetError::GptCorrupt("MyLBA cannot equal AlternateLBA"));
        }
        let first_usable_lba = read_u64(40);
        let last_usable_lba = read_u64(48);
        if first_usable_lba > last_usable_lba {
            return Err(CorsetError::GptCorrupt("first usable LBA > last usable LBA"));
        }

        let mut disk_guid_bytes = [0u8; 16];
        disk_guid_bytes.copy_from_slice(&sector[56..72]);
        let disk_guid = Guid(disk_guid_bytes);

        let partition_entry_lba = read_u64(72);
        let number_of_partition_entries = read_u32(80);
        let size_of_partition_entry = read_u32(84);
        let partition_entry_array_crc32 = read_u32(88);

        if size_of_partition_entry < 128 || size_of_partition_entry % 8 != 0 || size_of_partition_entry > 1024 {
            return Err(CorsetError::GptCorrupt("invalid partition entry size"));
        }
        if number_of_partition_entries == 0 || number_of_partition_entries > 4096 {
            return Err(CorsetError::GptCorrupt("invalid partition entry count"));
        }

        let total_entry_bytes = (number_of_partition_entries as u64)
            .checked_mul(size_of_partition_entry as u64)
            .ok_or(CorsetError::GptCorrupt("partition entry array size overflow"))?;
        let entry_sectors = total_entry_bytes.div_ceil(sector_size as u64);

        if expected_lba == 1 {
            // Primary GPT
            if partition_entry_lba != 2 {
                return Err(CorsetError::GptCorrupt("primary GPT partition entries must start at LBA 2"));
            }
            if alternate_lba <= my_lba {
                return Err(CorsetError::GptCorrupt("primary GPT AlternateLBA must be greater than MyLBA"));
            }
            let entries_end = partition_entry_lba.checked_add(entry_sectors)
                .ok_or(CorsetError::GptCorrupt("primary partition entries overflow"))?;
            if first_usable_lba < entries_end {
                return Err(CorsetError::GptCorrupt("first usable LBA overlaps primary partition entries"));
            }
            if last_usable_lba >= alternate_lba {
                return Err(CorsetError::GptCorrupt("last usable LBA exceeds alternate LBA"));
            }
        } else {
            // Backup GPT
            if alternate_lba != 1 {
                return Err(CorsetError::GptCorrupt("backup GPT AlternateLBA must point to LBA 1"));
            }
            if partition_entry_lba == 2 {
                return Err(CorsetError::GptCorrupt("backup GPT partition_entry_lba cannot be at LBA 2"));
            }
            let expected_backup_entries = my_lba.checked_sub(entry_sectors)
                .ok_or(CorsetError::GptCorrupt("backup partition entries underflow"))?;
            if partition_entry_lba != expected_backup_entries {
                return Err(CorsetError::GptCorrupt("backup GPT partition entries must sit immediately before backup header"));
            }
            if last_usable_lba >= partition_entry_lba {
                return Err(CorsetError::GptCorrupt("last usable LBA overlaps backup partition entries"));
            }
        }

        Ok(Self {
            my_lba,
            alternate_lba,
            first_usable_lba,
            last_usable_lba,
            disk_guid,
            partition_entry_lba,
            number_of_partition_entries,
            size_of_partition_entry,
            partition_entry_array_crc32,
        })
    }

    /// Number of sectors occupied by the partition entry array (defaults to 512-byte sectors).
    pub fn entry_sectors(&self) -> u64 {
        self.entry_sectors_for(SECTOR_512)
    }

    /// Number of sectors occupied by the partition entry array given logical sector size.
    pub fn entry_sectors_for(&self, sector_size: u32) -> u64 {
        let ss = if sector_size == 0 { SECTOR_512 as u64 } else { sector_size as u64 };
        let total_bytes = (self.number_of_partition_entries as u64)
            .saturating_mul(self.size_of_partition_entry as u64);
        total_bytes.div_ceil(ss)
    }

    /// Encode into a 512-byte sector, recomputing the header CRC32.
    pub fn encode(&self) -> [u8; SECTOR_512 as usize] {
        let mut s = [0u8; SECTOR_512 as usize];
        s[..8].copy_from_slice(GPT_SIGNATURE);
        s[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        s[12..16].copy_from_slice(&(GPT_HEADER_SIZE).to_le_bytes());
        s[24..32].copy_from_slice(&self.my_lba.to_le_bytes());
        s[32..40].copy_from_slice(&self.alternate_lba.to_le_bytes());
        s[40..48].copy_from_slice(&self.first_usable_lba.to_le_bytes());
        s[48..56].copy_from_slice(&self.last_usable_lba.to_le_bytes());
        s[56..72].copy_from_slice(&self.disk_guid.0);
        s[72..80].copy_from_slice(&self.partition_entry_lba.to_le_bytes());
        s[80..84].copy_from_slice(&self.number_of_partition_entries.to_le_bytes());
        s[84..88].copy_from_slice(&self.size_of_partition_entry.to_le_bytes());
        s[88..92].copy_from_slice(&self.partition_entry_array_crc32.to_le_bytes());

        let c = crc32(&s[..GPT_HEADER_SIZE as usize]);
        s[16..20].copy_from_slice(&c.to_le_bytes());
        s
    }
}

/// A parsed GPT partition entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionEntry {
    pub index: usize,
    pub type_guid: Guid,
    pub partition_guid: Guid,
    pub first_lba: u64,
    pub last_lba: u64,
    pub attributes: u64,
    pub name: String,
    pub raw: Vec<u8>,
}

impl PartitionEntry {
    /// True if the entry slot is in use (type GUID is non-zero).
    pub fn is_used(&self) -> bool {
        !self.type_guid.is_zero()
    }

    /// Number of sectors spanned by this partition.
    pub fn sector_count(&self) -> u64 {
        if self.last_lba >= self.first_lba {
            (self.last_lba - self.first_lba).saturating_add(1)
        } else {
            0
        }
    }

    /// Size in bytes given a sector size.
    pub fn byte_size(&self, sector_size: u32) -> u64 {
        self.sector_count().saturating_mul(sector_size as u64)
    }

    /// Parse from raw bytes of one entry.
    pub fn parse(index: usize, raw: &[u8]) -> Self {
        if raw.len() < 128 {
            return Self {
                index,
                type_guid: Guid::ZERO,
                partition_guid: Guid::ZERO,
                first_lba: 0,
                last_lba: 0,
                attributes: 0,
                name: String::new(),
                raw: raw.to_vec(),
            };
        }
        let mut type_guid_bytes = [0u8; 16];
        let mut part_guid_bytes = [0u8; 16];
        type_guid_bytes.copy_from_slice(&raw[0..16]);
        part_guid_bytes.copy_from_slice(&raw[16..32]);
        let first_lba = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let last_lba = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        let attributes = u64::from_le_bytes(raw[48..56].try_into().unwrap());

        // Decode UTF-16LE partition name (up to 36 u16 code units at 56..128)
        // with zero stack zeroing on empty/ASCII names and strict b < 0x7F ASCII fast path.
        let name_bytes = &raw[56..128];
        let name = if name_bytes[0] == 0 && name_bytes[1] == 0 {
            String::new()
        } else {
            let mut len = 0usize;
            let mut non_ascii = false;
            for chunk in name_bytes.chunks_exact(2) {
                let lo = chunk[0];
                let hi = chunk[1];
                if (lo | hi) == 0 {
                    break;
                }
                if hi != 0 || lo >= 0x7F {
                    non_ascii = true;
                    break;
                }
                len += 1;
            }
            if !non_ascii {
                let mut bytes = Vec::with_capacity(len);
                for chunk in name_bytes[..len * 2].chunks_exact(2) {
                    bytes.push(chunk[0]);
                }
                String::from_utf8(bytes).unwrap_or_default()
            } else {
                let mut name_u16 = [0u16; 36];
                let mut u16_len = 0usize;
                for chunk in name_bytes.chunks_exact(2) {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    if u == 0 {
                        break;
                    }
                    name_u16[u16_len] = u;
                    u16_len += 1;
                }
                let mut out = String::with_capacity(u16_len);
                for c in char::decode_utf16(name_u16[..u16_len].iter().copied()) {
                    out.push(c.unwrap_or('\u{FFFD}'));
                }
                out
            }
        };

        Self {
            index,
            type_guid: Guid(type_guid_bytes),
            partition_guid: Guid(part_guid_bytes),
            first_lba,
            last_lba,
            attributes,
            name,
            raw: raw.to_vec(),
        }
    }

    /// Create a new partition entry.
    pub fn new(
        index: usize,
        entry_size: usize,
        type_guid: Guid,
        partition_guid: Guid,
        first_lba: u64,
        last_lba: u64,
        attributes: u64,
        name: &str,
    ) -> Self {
        let mut raw = vec![0u8; entry_size];
        if entry_size >= 56 {
            raw[0..16].copy_from_slice(&type_guid.0);
            raw[16..32].copy_from_slice(&partition_guid.0);
            raw[32..40].copy_from_slice(&first_lba.to_le_bytes());
            raw[40..48].copy_from_slice(&last_lba.to_le_bytes());
            raw[48..56].copy_from_slice(&attributes.to_le_bytes());
        }
        if !name.is_empty() {
            if name.is_ascii() {
                for (i, &b) in name.as_bytes().iter().take(36).enumerate() {
                    let offset = 56 + 2 * i;
                    if offset + 2 <= entry_size {
                        raw[offset] = b;
                    }
                }
            } else {
                for (i, u) in name.encode_utf16().take(36).enumerate() {
                    let offset = 56 + 2 * i;
                    if offset + 2 <= entry_size {
                        raw[offset..offset + 2].copy_from_slice(&u.to_le_bytes());
                    }
                }
            }
        }

        Self {
            index,
            type_guid,
            partition_guid,
            first_lba,
            last_lba,
            attributes,
            name: name.to_string(),
            raw,
        }
    }

    /// Serialize directly into caller-provided `dst` without allocating a temporary `Vec<u8>`.
    pub fn encode_into(&self, dst: &mut [u8]) {
        let entry_size = dst.len();
        if entry_size > 128 {
            let extra_len = self.raw.len().saturating_sub(128).min(entry_size - 128);
            if extra_len > 0 {
                dst[128..128 + extra_len].copy_from_slice(&self.raw[128..128 + extra_len]);
            }
            if 128 + extra_len < entry_size {
                dst[128 + extra_len..].fill(0);
            }
        }
        if entry_size < 128 {
            let copy_len = self.raw.len().min(entry_size);
            dst[..copy_len].copy_from_slice(&self.raw[..copy_len]);
            dst[copy_len..].fill(0);
            return;
        }
        dst[0..16].copy_from_slice(&self.type_guid.0);
        dst[16..32].copy_from_slice(&self.partition_guid.0);
        dst[32..40].copy_from_slice(&self.first_lba.to_le_bytes());
        dst[40..48].copy_from_slice(&self.last_lba.to_le_bytes());
        dst[48..56].copy_from_slice(&self.attributes.to_le_bytes());
        dst[56..128].fill(0);
        if !self.name.is_empty() {
            if self.name.is_ascii() {
                for (i, &b) in self.name.as_bytes().iter().take(36).enumerate() {
                    dst[56 + 2 * i] = b;
                }
            } else {
                for (i, u) in self.name.encode_utf16().take(36).enumerate() {
                    let offset = 56 + 2 * i;
                    dst[offset..offset + 2].copy_from_slice(&u.to_le_bytes());
                }
            }
        }
    }

    /// Synchronize `self.raw` in-place without reallocating when capacity is sufficient.
    pub(crate) fn sync_raw(&mut self, entry_size: usize) {
        if self.raw.len() < entry_size {
            self.raw.resize(entry_size, 0);
        }
        if self.raw.len() >= 128 {
            self.raw[0..16].copy_from_slice(&self.type_guid.0);
            self.raw[16..32].copy_from_slice(&self.partition_guid.0);
            self.raw[32..40].copy_from_slice(&self.first_lba.to_le_bytes());
            self.raw[40..48].copy_from_slice(&self.last_lba.to_le_bytes());
            self.raw[48..56].copy_from_slice(&self.attributes.to_le_bytes());
            self.raw[56..128].fill(0);
            if !self.name.is_empty() {
                if self.name.is_ascii() {
                    for (i, &b) in self.name.as_bytes().iter().take(36).enumerate() {
                        self.raw[56 + 2 * i] = b;
                    }
                } else {
                    for (i, u) in self.name.encode_utf16().take(36).enumerate() {
                        let offset = 56 + 2 * i;
                        self.raw[offset..offset + 2].copy_from_slice(&u.to_le_bytes());
                    }
                }
            }
        }
    }

    /// True if all fields are zero/empty and standard 128-byte entry has no extra payload.
    #[inline]
    pub(crate) fn is_clean_empty(&self, entry_size: usize) -> bool {
        entry_size == 128
            && self.type_guid.is_zero()
            && self.partition_guid.is_zero()
            && self.first_lba == 0
            && self.last_lba == 0
            && self.attributes == 0
            && self.name.is_empty()
    }

    /// Serialize into raw bytes.
    pub fn encode(&self, entry_size: usize) -> Vec<u8> {
        let out_len = self.raw.len().max(entry_size);
        let mut raw = vec![0u8; out_len];
        if out_len > 128 && self.raw.len() > 128 {
            raw[128..self.raw.len()].copy_from_slice(&self.raw[128..]);
        }
        self.encode_into(&mut raw[..entry_size]);
        raw
    }
}

// -----------------------------------------------------------------------------
// Protective MBR
// -----------------------------------------------------------------------------

/// Create a protective MBR sector for a disk of `total_sectors`.
pub fn create_protective_mbr(total_sectors: u64) -> [u8; SECTOR_512 as usize] {
    let mut mbr = [0u8; SECTOR_512 as usize];
    // Partition entry 1 at 446 (0x1BE)
    let e = &mut mbr[446..462];
    e[0] = 0x00; // Bootable flag
    e[1..4].copy_from_slice(&[0x00, 0x02, 0x00]); // Starting CHS
    e[4] = 0xEE; // Partition type 0xEE (GPT Protective)
    e[5..8].copy_from_slice(&[0xFF, 0xFF, 0xFF]); // Ending CHS
    e[8..12].copy_from_slice(&1u32.to_le_bytes()); // Starting LBA 1
    let size_lba = (total_sectors.saturating_sub(1)).min(0xFFFF_FFFF) as u32;
    e[12..16].copy_from_slice(&size_lba.to_le_bytes());
    mbr[510] = 0x55;
    mbr[511] = 0xAA;
    mbr
}

/// Check if sector 0 contains a valid protective MBR.
pub fn is_protective_mbr(sector: &[u8]) -> bool {
    if sector.len() < 512 || sector[510] != 0x55 || sector[511] != 0xAA {
        return false;
    }
    // Check for partition with type 0xEE in any of the 4 MBR partition slots
    for i in 0..4 {
        let offset = 446 + i * 16;
        if sector[offset + 4] == 0xEE {
            return true;
        }
    }
    false
}

// -----------------------------------------------------------------------------
// Visual Disk Map & Regions
// -----------------------------------------------------------------------------

/// Kinds of regions present on a partitioned disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskRegionKind {
    ProtectiveMbr,
    PrimaryGptHeader,
    PrimaryGptEntries,
    Partition(PartitionEntry),
    FreeSpace,
    BackupGptEntries,
    BackupGptHeader,
    UnusableMetadata,
}

/// A contiguous slice of the disk in the visual map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskRegion {
    pub start_lba: u64,
    pub end_lba: u64,
    pub sector_count: u64,
    pub byte_start: u64,
    pub byte_len: u64,
    pub is_aligned_1mib: bool,
    pub kind: DiskRegionKind,
}

/// Information about a contiguous free space extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeExtent {
    pub start_lba: u64,
    pub end_lba: u64,
    pub sector_count: u64,
    pub byte_start: u64,
    pub byte_len: u64,
    pub aligned_start_lba_1mib: u64,
    pub aligned_sectors_1mib: u64,
}

/// Complete structural and visual map of a GPT-partitioned disk.
#[derive(Clone, Debug)]
pub struct DiskMap {
    pub sector_size: u32,
    pub total_sectors: u64,
    pub disk_guid: Guid,
    pub regions: Vec<DiskRegion>,
    pub partitions: Vec<PartitionEntry>,
    pub free_extents: Vec<FreeExtent>,
    pub primary_valid: bool,
    pub backup_valid: bool,
    pub first_usable_lba: u64,
    pub last_usable_lba: u64,
}

impl DiskMap {
    /// Find the first free extent that can fit `sectors_needed` with 1 MiB alignment.
    pub fn find_free_extent_1mib(&self, sectors_needed: u64) -> Option<FreeExtent> {
        self.free_extents
            .iter()
            .find(|ext| ext.aligned_sectors_1mib >= sectors_needed)
            .copied()
    }

    /// Find partition entry by index.
    pub fn partition_by_index(&self, index: usize) -> Option<&PartitionEntry> {
        self.partitions.iter().find(|p| p.index == index)
    }

    /// Find partition entry by unique partition GUID.
    pub fn partition_by_guid(&self, guid: &Guid) -> Option<&PartitionEntry> {
        self.partitions.iter().find(|p| &p.partition_guid == guid)
    }
}

/// Reads and CRC32-verifies the raw partition entry array into reusable `raw_bytes`.
/// Returns `used_bytes` (prefix of `raw_bytes` containing the partition entries).
fn read_entries_raw_into<D: BlockIo + ?Sized>(
    dev: &mut D,
    header: &GptHeader,
    raw_bytes: &mut Vec<u8>,
) -> Result<usize, CorsetError> {
    if header.number_of_partition_entries == 0 || header.number_of_partition_entries > 4096 {
        return Err(CorsetError::GptCorrupt("absurd partition entry count"));
    }
    if header.size_of_partition_entry < 128
        || header.size_of_partition_entry > 1024
        || header.size_of_partition_entry % 8 != 0
    {
        return Err(CorsetError::GptCorrupt("invalid partition entry size"));
    }

    let used_bytes = (header.number_of_partition_entries as usize)
        .checked_mul(header.size_of_partition_entry as usize)
        .ok_or(CorsetError::GptCorrupt("partition entry array size overflow"))?;

    let entry_sectors = header.entry_sectors_for(dev.sector_size());
    let total_bytes = usize::try_from(entry_sectors)
        .map_err(|_| CorsetError::GptCorrupt("entry array sector count too large"))?
        .checked_mul(dev.sector_size() as usize)
        .ok_or(CorsetError::GptCorrupt("entry array byte length overflow"))?;

    if used_bytes > total_bytes {
        return Err(CorsetError::GptCorrupt("entry array exceeds allocated sectors"));
    }

    raw_bytes.resize(total_bytes, 0);
    dev.read_sectors(header.partition_entry_lba, &mut raw_bytes[..total_bytes])?;

    let actual_crc = crc32(&raw_bytes[..used_bytes]);
    if actual_crc != header.partition_entry_array_crc32 {
        return Err(CorsetError::GptCorrupt("partition entry array CRC32 mismatch"));
    }

    Ok(used_bytes)
}

#[inline]
fn entry_type_guid_nonzero(chunk: &[u8]) -> bool {
    let lo = u64::from_ne_bytes(chunk[0..8].try_into().unwrap());
    let hi = u64::from_ne_bytes(chunk[8..16].try_into().unwrap());
    (lo | hi) != 0
}

/// Reads the partition entry array from `dev` given `header`.
pub fn read_entries<D: BlockIo + ?Sized>(
    dev: &mut D,
    header: &GptHeader,
) -> Result<Vec<PartitionEntry>, CorsetError> {
    let mut raw_bytes = Vec::new();
    let used_bytes = read_entries_raw_into(dev, header, &mut raw_bytes)?;

    let entry_sz = header.size_of_partition_entry as usize;
    let mut entries = Vec::with_capacity(header.number_of_partition_entries as usize);
    for (i, chunk) in raw_bytes[..used_bytes].chunks_exact(entry_sz).enumerate() {
        entries.push(PartitionEntry::parse(i, chunk));
    }
    Ok(entries)
}

/// Scans the disk layout, verifies MBR and both GPT headers/entry arrays, and builds a `DiskMap`.
pub fn scan_disk_map<D: BlockIo + ?Sized>(dev: &mut D) -> Result<DiskMap, CorsetError> {
    let sector_size = dev.sector_size();
    if sector_size == 0 || sector_size > 1024 * 1024 {
        return Err(CorsetError::UnsupportedSectorSize(sector_size));
    }
    let total_sectors = dev.sector_count();
    if total_sectors < 68 {
        return Err(CorsetError::InvalidParameter("device too small for GPT"));
    }

    let ss_usize = sector_size as usize;
    let mut stack_sector = [0u8; 4096];
    let mut heap_sector = Vec::new();
    let sector_buf: &mut [u8] = if ss_usize <= stack_sector.len() {
        &mut stack_sector[..ss_usize]
    } else {
        heap_sector.resize(ss_usize, 0);
        &mut heap_sector
    };

    // 1. Check Protective MBR at LBA 0
    dev.read_sectors(0, sector_buf)?;
    let _has_protective_mbr = is_protective_mbr(sector_buf);

    // Reusable raw entry buffer across primary and backup CRC checks.
    let mut raw_entries = Vec::new();

    // 2. Read Primary GPT at LBA 1
    dev.read_sectors(1, sector_buf)?;
    let primary_header_res = GptHeader::parse(sector_buf, 1);
    let mut used_partitions: Vec<PartitionEntry> = Vec::new();
    let (primary_header, primary_valid) = match primary_header_res {
        Ok(h) => match read_entries_raw_into(dev, &h, &mut raw_entries) {
            Ok(used_bytes) => {
                let entry_sz = h.size_of_partition_entry as usize;
                for (i, chunk) in raw_entries[..used_bytes].chunks_exact(entry_sz).enumerate() {
                    if entry_type_guid_nonzero(chunk) {
                        used_partitions.push(PartitionEntry::parse(i, chunk));
                    }
                }
                (Some(h), true)
            }
            Err(_) => (Some(h), false),
        },
        Err(_) => (None, false),
    };

    // 3. Read Backup GPT at LBA (total_sectors - 1)
    let backup_lba = total_sectors - 1;
    dev.read_sectors(backup_lba, sector_buf)?;
    let backup_header_res = GptHeader::parse(sector_buf, backup_lba);
    let (backup_header, backup_valid) = match backup_header_res {
        Ok(h) => match read_entries_raw_into(dev, &h, &mut raw_entries) {
            Ok(used_bytes) => {
                // Only parse backup entries if primary was invalid!
                if !primary_valid {
                    let entry_sz = h.size_of_partition_entry as usize;
                    for (i, chunk) in raw_entries[..used_bytes].chunks_exact(entry_sz).enumerate() {
                        if entry_type_guid_nonzero(chunk) {
                            used_partitions.push(PartitionEntry::parse(i, chunk));
                        }
                    }
                }
                (Some(h), true)
            }
            Err(_) => (Some(h), false),
        },
        Err(_) => (None, false),
    };

    if !primary_valid && !backup_valid {
        return Err(CorsetError::GptCorrupt("both primary and backup GPT are invalid"));
    }

    // Prefer primary if valid, otherwise fallback to backup
    let active_header = if primary_valid {
        primary_header.unwrap()
    } else {
        backup_header.unwrap()
    };

    let first_usable = active_header.first_usable_lba;
    let last_usable = active_header.last_usable_lba;
    let disk_guid = active_header.disk_guid;

    // Validate partition LBA ordering before sorting
    for p in &used_partitions {
        if p.first_lba > p.last_lba {
            return Err(CorsetError::GptCorrupt("partition first_lba exceeds last_lba"));
        }
    }
    used_partitions.sort_unstable_by_key(|p| p.first_lba);

    // Check overlaps
    for w in used_partitions.windows(2) {
        if w[0].last_lba >= w[1].first_lba {
            return Err(CorsetError::PartitionOverlap {
                first: w[1].first_lba,
                last: w[1].last_lba,
                existing_first: w[0].first_lba,
                existing_last: w[0].last_lba,
            });
        }
    }

    let ss_u64 = sector_size as u64;
    let sectors_per_1mib = ((1024 * 1024) / ss_u64).max(1);
    let is_aligned = |lba: u64| lba % sectors_per_1mib == 0;

    let entry_sectors = active_header.entry_sectors_for(sector_size);
    let backup_entries_start = backup_lba
        .checked_sub(entry_sectors)
        .ok_or(CorsetError::GptCorrupt("backup partition entries underflow"))?;

    let mut regions = Vec::with_capacity(6 + used_partitions.len().saturating_mul(2));
    let mut free_extents = Vec::with_capacity(used_partitions.len() + 1);

    // LBA 0: Protective MBR
    regions.push(DiskRegion {
        start_lba: 0,
        end_lba: 0,
        sector_count: 1,
        byte_start: 0,
        byte_len: ss_u64,
        is_aligned_1mib: is_aligned(0),
        kind: DiskRegionKind::ProtectiveMbr,
    });

    // LBA 1: Primary GPT Header
    regions.push(DiskRegion {
        start_lba: 1,
        end_lba: 1,
        sector_count: 1,
        byte_start: ss_u64,
        byte_len: ss_u64,
        is_aligned_1mib: is_aligned(1),
        kind: DiskRegionKind::PrimaryGptHeader,
    });

    // LBA 2..first_usable-1: Primary GPT Entries
    let entries_start = active_header.partition_entry_lba;
    let entries_end = entries_start.saturating_add(entry_sectors.saturating_sub(1));
    regions.push(DiskRegion {
        start_lba: entries_start,
        end_lba: entries_end,
        sector_count: entry_sectors,
        byte_start: entries_start.saturating_mul(ss_u64),
        byte_len: entry_sectors.saturating_mul(ss_u64),
        is_aligned_1mib: is_aligned(entries_start),
        kind: DiskRegionKind::PrimaryGptEntries,
    });

    // Usable Area Scan
    let mut cursor = first_usable;
    for part in &used_partitions {
        if part.first_lba > cursor {
            // Free space before this partition
            let free_start = cursor;
            let free_end = part.first_lba - 1;
            let free_sectors = (free_end - free_start).saturating_add(1);

            let (aligned_start, aligned_sectors) =
                match free_start.checked_next_multiple_of(sectors_per_1mib) {
                    Some(aligned) if free_end >= aligned => {
                        (aligned, (free_end - aligned).saturating_add(1))
                    }
                    Some(aligned) => (aligned, 0),
                    None => (u64::MAX, 0),
                };

            let byte_start = free_start.saturating_mul(ss_u64);
            let byte_len = free_sectors.saturating_mul(ss_u64);

            free_extents.push(FreeExtent {
                start_lba: free_start,
                end_lba: free_end,
                sector_count: free_sectors,
                byte_start,
                byte_len,
                aligned_start_lba_1mib: aligned_start,
                aligned_sectors_1mib: aligned_sectors,
            });

            regions.push(DiskRegion {
                start_lba: free_start,
                end_lba: free_end,
                sector_count: free_sectors,
                byte_start,
                byte_len,
                is_aligned_1mib: is_aligned(free_start),
                kind: DiskRegionKind::FreeSpace,
            });
        }

        // Partition Region
        let part_sectors = part.sector_count();
        regions.push(DiskRegion {
            start_lba: part.first_lba,
            end_lba: part.last_lba,
            sector_count: part_sectors,
            byte_start: part.first_lba.saturating_mul(ss_u64),
            byte_len: part_sectors.saturating_mul(ss_u64),
            is_aligned_1mib: is_aligned(part.first_lba),
            kind: DiskRegionKind::Partition(part.clone()),
        });

        cursor = cursor.max(part.last_lba.saturating_add(1));
    }

    // Trailing free space up to last_usable
    if last_usable >= cursor {
        let free_start = cursor;
        let free_end = last_usable;
        let free_sectors = (free_end - free_start).saturating_add(1);

        let (aligned_start, aligned_sectors) =
            match free_start.checked_next_multiple_of(sectors_per_1mib) {
                Some(aligned) if free_end >= aligned => {
                    (aligned, (free_end - aligned).saturating_add(1))
                }
                Some(aligned) => (aligned, 0),
                None => (u64::MAX, 0),
            };

        let byte_start = free_start.saturating_mul(ss_u64);
        let byte_len = free_sectors.saturating_mul(ss_u64);

        free_extents.push(FreeExtent {
            start_lba: free_start,
            end_lba: free_end,
            sector_count: free_sectors,
            byte_start,
            byte_len,
            aligned_start_lba_1mib: aligned_start,
            aligned_sectors_1mib: aligned_sectors,
        });

        regions.push(DiskRegion {
            start_lba: free_start,
            end_lba: free_end,
            sector_count: free_sectors,
            byte_start,
            byte_len,
            is_aligned_1mib: is_aligned(free_start),
            kind: DiskRegionKind::FreeSpace,
        });
    }

    // Backup GPT Entries
    let backup_entries_end = backup_lba - 1;
    regions.push(DiskRegion {
        start_lba: backup_entries_start,
        end_lba: backup_entries_end,
        sector_count: entry_sectors,
        byte_start: backup_entries_start.saturating_mul(ss_u64),
        byte_len: entry_sectors.saturating_mul(ss_u64),
        is_aligned_1mib: is_aligned(backup_entries_start),
        kind: DiskRegionKind::BackupGptEntries,
    });

    // Backup GPT Header
    regions.push(DiskRegion {
        start_lba: backup_lba,
        end_lba: backup_lba,
        sector_count: 1,
        byte_start: backup_lba.saturating_mul(ss_u64),
        byte_len: ss_u64,
        is_aligned_1mib: is_aligned(backup_lba),
        kind: DiskRegionKind::BackupGptHeader,
    });

    Ok(DiskMap {
        sector_size,
        total_sectors,
        disk_guid,
        regions,
        partitions: used_partitions,
        free_extents,
        primary_valid,
        backup_valid,
        first_usable_lba: first_usable,
        last_usable_lba: last_usable,
    })
}
