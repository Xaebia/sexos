// SPDX-License-Identifier: GPL-3.0-only
//! Typed zero-copy boot-graph snapshot envelope (`SXBG01`).
//!
//! Pins a pre-built boot descriptor blob to an exact hardware + kernel identity
//! (`dmi_hash`, `pci_digest`, `kernel_hash`) and verifies CRC-32C checksums plus
//! zeroed reserved bytes before returning a borrowed view. Any mismatch fails
//! closed to cold boot.

pub const MAGIC: [u8; 6] = *b"SXBG01";
pub const VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 64;
pub const ENTRY_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwareFingerprint {
    pub dmi_hash: u64,
    pub pci_digest: u64,
    pub kernel_hash: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BootNode {
    pub pd_id: u32,
    pub flags: u32,
    pub cap_slot: u32,
    pub reserved: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotError {
    Truncated,
    BadMagic,
    BadVersion,
    HardwareMismatch,
    BadLength,
    BadChecksum,
    BadEntry,
}

/// Borrowed zero-copy view of a validated `SXBG01` boot-graph snapshot.
pub struct BootSnapshot<'a> {
    pub fp: HardwareFingerprint,
    pub count: usize,
    payload: &'a [u8],
}

/// Standard Castagnoli CRC-32C (bit-exact match with `sex_disk::crc32::crc32c`).
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82f6_3b78 & mask);
        }
    }
    !crc
}

fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7]])
}

/// Encode a `SXBG01` snapshot into `out`; returns bytes written or error.
pub fn encode(fp: HardwareFingerprint, nodes: &[BootNode], out: &mut [u8]) -> Result<usize, SnapshotError> {
    let count_u32 = u32::try_from(nodes.len()).map_err(|_| SnapshotError::BadLength)?;
    let payload_len = nodes.len().checked_mul(ENTRY_BYTES).ok_or(SnapshotError::BadLength)?;
    let payload_u32 = u32::try_from(payload_len).map_err(|_| SnapshotError::BadLength)?;
    let total = HEADER_BYTES.checked_add(payload_len).ok_or(SnapshotError::BadLength)?;
    if out.len() < total { return Err(SnapshotError::BadLength); }
    for n in nodes {
        if n.reserved != 0 { return Err(SnapshotError::BadEntry); }
    }
    out[0..6].copy_from_slice(&MAGIC);
    out[6..8].copy_from_slice(&VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&count_u32.to_le_bytes());
    out[12..16].copy_from_slice(&payload_u32.to_le_bytes());
    out[16..24].copy_from_slice(&fp.dmi_hash.to_le_bytes());
    out[24..32].copy_from_slice(&fp.pci_digest.to_le_bytes());
    out[32..40].copy_from_slice(&fp.kernel_hash.to_le_bytes());
    out[40..64].fill(0);
    for (i, n) in nodes.iter().enumerate() {
        let o = HEADER_BYTES + i * ENTRY_BYTES;
        out[o..o + 4].copy_from_slice(&n.pd_id.to_le_bytes());
        out[o + 4..o + 8].copy_from_slice(&n.flags.to_le_bytes());
        out[o + 8..o + 12].copy_from_slice(&n.cap_slot.to_le_bytes());
        out[o + 12..o + 16].copy_from_slice(&[0; 4]);
    }
    let crc = crc32c(&out[HEADER_BYTES..total]);
    out[40..44].copy_from_slice(&crc.to_le_bytes());
    let hcrc = crc32c(&out[0..44]);
    out[44..48].copy_from_slice(&hcrc.to_le_bytes());
    Ok(total)
}

impl<'a> BootSnapshot<'a> {
    /// Validate header, padding, hardware fingerprint, lengths, CRC-32Cs, and entries in place.
    pub fn open(buf: &'a [u8], expected: HardwareFingerprint) -> Result<Self, SnapshotError> {
        if buf.len() < HEADER_BYTES { return Err(SnapshotError::Truncated); }
        if buf[0..6] != MAGIC { return Err(SnapshotError::BadMagic); }
        if u16::from_le_bytes([buf[6], buf[7]]) != VERSION { return Err(SnapshotError::BadVersion); }
        if buf[48..64].iter().any(|&b| b != 0) { return Err(SnapshotError::BadChecksum); }
        if rd32(buf, 44) != crc32c(&buf[0..44]) { return Err(SnapshotError::BadChecksum); }
        let fp = HardwareFingerprint { dmi_hash: rd64(buf, 16), pci_digest: rd64(buf, 24), kernel_hash: rd64(buf, 32) };
        if fp != expected { return Err(SnapshotError::HardwareMismatch); }
        let count = rd32(buf, 8) as usize;
        let payload_len = rd32(buf, 12) as usize;
        if count.checked_mul(ENTRY_BYTES) != Some(payload_len) { return Err(SnapshotError::BadLength); }
        let total = HEADER_BYTES.checked_add(payload_len).ok_or(SnapshotError::BadLength)?;
        if buf.len() != total { return Err(SnapshotError::BadLength); }
        let payload = &buf[HEADER_BYTES..total];
        if rd32(buf, 40) != crc32c(payload) { return Err(SnapshotError::BadChecksum); }
        for i in 0..count {
            if rd32(payload, i * ENTRY_BYTES + 12) != 0 { return Err(SnapshotError::BadEntry); }
        }
        Ok(Self { fp, count, payload })
    }

    pub fn node(&self, index: usize) -> Option<BootNode> {
        if index >= self.count { return None; }
        let o = index * ENTRY_BYTES;
        Some(BootNode { pd_id: rd32(self.payload, o), flags: rd32(self.payload, o + 4), cap_slot: rd32(self.payload, o + 8), reserved: 0 })
    }
}
