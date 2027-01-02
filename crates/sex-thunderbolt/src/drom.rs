// SPDX-License-Identifier: GPL-3.0-only
//! Zero-allocation USB4 / Thunderbolt Device ROM (DROM) parser and builder.
//!
//! Validates the 22-byte DROM header with 256-entry LUT CRC-8 (`uid_crc8`) and
//! Slice-by-8 CRC-32C (`data_crc32`), enforces strict length bounds, and
//! pre-validates every TLV entry so untrusted or truncated device ROMs can
//! never trigger out-of-bounds panics or infinite loops.

use crate::frame::{crc32c, crc8};

/// Minimum DROM size (fixed header before variable TLV entries).
pub const HEADER_SIZE: usize = 22;
/// Offset where the CRC-32C-covered DROM body begins (`device_rom_revision`).
pub const DATA_START: usize = 13;
/// Maximum 12-bit `data_len` field value.
pub const MAX_DATA_LEN: usize = 0x0fff;
/// Maximum total DROM buffer length (`DATA_START + MAX_DATA_LEN`).
pub const MAX_DROM_SIZE: usize = DATA_START + MAX_DATA_LEN;
/// Minimum valid `data_len` (must at least cover bytes `13..22` of the header).
pub const MIN_DATA_LEN: usize = HEADER_SIZE - DATA_START;

/// Generic TLV entry flag bit (bit 7 of entry header byte).
pub const ENTRY_TYPE_GENERIC: u8 = 0x80;
/// Generic DROM entry type: ASCII vendor name string.
pub const GENERIC_VENDOR_NAME: u8 = 0x01;
/// Generic DROM entry type: ASCII model name string.
pub const GENERIC_MODEL_NAME: u8 = 0x02;
/// Generic DROM entry type: DP adapter / TMU / unused-port metadata.
pub const GENERIC_TMU: u8 = 0x03;

/// Errors returned when parsing an untrusted DROM image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DromError {
    /// Input buffer is shorter than the 22-byte DROM header.
    TooShort,
    /// Header UID CRC-8 mismatch (`crc8(&bytes[1..9]) != bytes[0]`).
    BadHeaderCrc8 { expected: u8, actual: u8 },
    /// Header `data_len` is smaller than 9 bytes or exceeds the supplied buffer.
    InvalidDataLen { data_len: u16, available: usize },
    /// Body CRC-32C mismatch (`crc32c(&bytes[13..13 + data_len]) != data_crc32`).
    BadDataCrc32 { expected: u32, actual: u32 },
    /// A TLV entry had length `< 2` (would stall/loop) or ran past `13 + data_len`.
    MalformedEntry { offset: usize },
}

/// Parsed 22-byte Thunderbolt / USB4 DROM header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DromHeader {
    pub uid: u64,
    pub revision: u8,
    pub data_len: u16,
    pub vendor_id: u16,
    pub model_id: u16,
    pub model_rev: u8,
    pub eeprom_rev: u8,
}

/// One validated TLV entry inside a DROM body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DromEntry<'a> {
    /// Raw entry header byte (`len = header & 0x3f`, bit 7 = generic flag).
    pub header: u8,
    /// Entry index (generic type or adapter port number).
    pub index: u8,
    /// Entry payload bytes after the 2-byte `(header, index)` prefix.
    pub payload: &'a [u8],
}

impl<'a> DromEntry<'a> {
    /// True if this is a generic metadata entry (vendor/model string, TMU, etc.).
    #[inline]
    pub const fn is_generic(&self) -> bool {
        (self.header & ENTRY_TYPE_GENERIC) != 0
    }

    /// Adapter port number for non-generic (port) entries.
    #[inline]
    pub const fn port(&self) -> Option<u8> {
        if self.is_generic() {
            None
        } else {
            Some(self.index & 0x3f)
        }
    }

    /// True if a port entry marks the adapter as disabled (bit 7 of `index`).
    #[inline]
    pub const fn port_disabled(&self) -> bool {
        !self.is_generic() && (self.index & 0x80) != 0
    }

    /// Payload with trailing NUL bytes stripped (for vendor/model ASCII strings).
    #[inline]
    pub fn trimmed_bytes(&self) -> &'a [u8] {
        let mut end = self.payload.len();
        while end > 0 && self.payload[end - 1] == 0 {
            end -= 1;
        }
        &self.payload[..end]
    }
}

/// Zero-allocation iterator over validated TLV entries of a [`Drom`].
#[derive(Clone, Copy, Debug)]
pub struct DromEntries<'a> {
    rest: &'a [u8],
}

impl<'a> Iterator for DromEntries<'a> {
    type Item = DromEntry<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.len() < 2 {
            self.rest = &[];
            return None;
        }
        let header = self.rest[0];
        let len = (header & 0x3f) as usize;
        if len < 2 || len > self.rest.len() {
            self.rest = &[];
            return None;
        }
        let index = self.rest[1];
        let payload = &self.rest[2..len];
        self.rest = &self.rest[len..];
        Some(DromEntry {
            header,
            index,
            payload,
        })
    }
}

/// A cryptographically checksum-verified, zero-allocation view over a USB4/TB4 DROM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drom<'a> {
    header: DromHeader,
    entries_bytes: &'a [u8],
}

impl<'a> Drom<'a> {
    /// Validate and parse an untrusted DROM byte slice with zero heap allocations.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, DromError> {
        if bytes.len() < HEADER_SIZE {
            return Err(DromError::TooShort);
        }
        let expected_crc8 = bytes[0];
        let actual_crc8 = crc8(&bytes[1..9]);
        if actual_crc8 != expected_crc8 {
            return Err(DromError::BadHeaderCrc8 {
                expected: expected_crc8,
                actual: actual_crc8,
            });
        }

        let data_len = u16::from_le_bytes([bytes[14], bytes[15]]) & (MAX_DATA_LEN as u16);
        let data_len_usize = data_len as usize;
        let total_end = DATA_START + data_len_usize;
        if data_len_usize < MIN_DATA_LEN || total_end > bytes.len() {
            return Err(DromError::InvalidDataLen {
                data_len,
                available: bytes.len(),
            });
        }

        let expected_crc32 = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]);
        let actual_crc32 = crc32c(&bytes[DATA_START..total_end]);
        if actual_crc32 != expected_crc32 {
            return Err(DromError::BadDataCrc32 {
                expected: expected_crc32,
                actual: actual_crc32,
            });
        }

        // Pre-validate every TLV entry so callers can iterate with zero error checks
        // and malformed/zero-length entries are rejected upfront.
        let entries_bytes = &bytes[HEADER_SIZE..total_end];
        let mut pos = 0usize;
        while pos < entries_bytes.len() {
            if entries_bytes.len() - pos < 2 {
                return Err(DromError::MalformedEntry {
                    offset: HEADER_SIZE + pos,
                });
            }
            let entry_len = (entries_bytes[pos] & 0x3f) as usize;
            if entry_len < 2 || entry_len > entries_bytes.len() - pos {
                return Err(DromError::MalformedEntry {
                    offset: HEADER_SIZE + pos,
                });
            }
            pos += entry_len;
        }

        let uid = u64::from_le_bytes([
            bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8],
        ]);
        let header = DromHeader {
            uid,
            revision: bytes[13],
            data_len,
            vendor_id: u16::from_le_bytes([bytes[16], bytes[17]]),
            model_id: u16::from_le_bytes([bytes[18], bytes[19]]),
            model_rev: bytes[20],
            eeprom_rev: bytes[21],
        };

        Ok(Self {
            header,
            entries_bytes,
        })
    }

    /// Parsed DROM header metadata.
    #[inline]
    pub const fn header(&self) -> DromHeader {
        self.header
    }

    /// Zero-allocation iterator over validated TLV entries.
    #[inline]
    pub const fn entries(&self) -> DromEntries<'a> {
        DromEntries {
            rest: self.entries_bytes,
        }
    }

    /// Raw bytes of the first generic vendor-name entry (trailing NULs trimmed).
    pub fn vendor_name(&self) -> Option<&'a [u8]> {
        self.entries()
            .find(|e| e.is_generic() && e.index == GENERIC_VENDOR_NAME)
            .map(|e| e.trimmed_bytes())
    }

    /// Raw bytes of the first generic model-name entry (trailing NULs trimmed).
    pub fn model_name(&self) -> Option<&'a [u8]> {
        self.entries()
            .find(|e| e.is_generic() && e.index == GENERIC_MODEL_NAME)
            .map(|e| e.trimmed_bytes())
    }
}

/// Zero-allocation DROM encoder writing a valid CRC-8 + CRC-32C DROM image into `out`.
/// Returns total written bytes, or `None` if `entries` overflows the 12-bit length or `out`.
pub fn encode(
    uid: u64,
    revision: u8,
    vendor_id: u16,
    model_id: u16,
    model_rev: u8,
    eeprom_rev: u8,
    entries: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let data_len = MIN_DATA_LEN.checked_add(entries.len())?;
    if data_len > MAX_DATA_LEN {
        return None;
    }
    let total = DATA_START + data_len;
    if out.len() < total {
        return None;
    }
    out[1..9].copy_from_slice(&uid.to_le_bytes());
    out[0] = crc8(&out[1..9]);
    out[13] = revision;
    out[14..16].copy_from_slice(&(data_len as u16).to_le_bytes());
    out[16..18].copy_from_slice(&vendor_id.to_le_bytes());
    out[18..20].copy_from_slice(&model_id.to_le_bytes());
    out[20] = model_rev;
    out[21] = eeprom_rev;
    out[HEADER_SIZE..total].copy_from_slice(entries);
    let data_crc = crc32c(&out[DATA_START..total]);
    out[9..13].copy_from_slice(&data_crc.to_le_bytes());
    Some(total)
}
