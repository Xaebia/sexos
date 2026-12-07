// SPDX-License-Identifier: GPL-3.0-only
//! Persistent `SXCB` v1 crash-bundle codec and diagnostic summary formatter.
//!
//! Captures boot slot, kernel build ID, panic reason, faulting protection domain,
//! x86-64 register summary (`rip`/`rsp`/`cr2`/`pkru`), uptime, and a bounded tail
//! slice of the 1 MiB readable kernel log tail (`#1134`), sealed with pure-Rust
//! FIPS 180-4 SHA-256.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::integrity::{ct_eq_32, sha256, SHA256_DIGEST_LEN};
use crate::slot_watchdog::BootSlot;

/// 4-byte ASCII magic header for SexOS Crash Bundle v1.
pub const CRASH_BUNDLE_MAGIC: [u8; 4] = *b"SXCB";

/// Wire format version.
pub const CRASH_BUNDLE_VERSION: u16 = 1;

/// Maximum readable kernel log tail size (1 MiB, matching `sex_pdx::crash_log::LOG_TAIL_BYTES` `#1134`).
pub const LOG_TAIL_MAX_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 byte length of `kernel_build_id`.
pub const MAX_BUILD_ID_LEN: usize = 64;

/// Maximum UTF-8 byte length of `panic_reason`.
pub const MAX_PANIC_REASON_LEN: usize = 512;

/// Fixed binary header size in bytes.
pub const HEADER_LEN: usize = 64;

const FLAG_LOG_TRUNCATED: u8 = 1 << 0;

/// The 15 BOOT services by 1-based protection domain ID (matches `sex_pdx::crash_log::SERVICE_NAMES`).
pub const SERVICE_NAMES: [&str; 15] = [
    "Display", "Drive", "Shell", "Input", "USB", "Bar", "Linen", "Store", "Quil", "Bell", "Files",
    "Spindle", "Network", "Pager", "Browser",
];

/// Maps a SexOS protection domain ID to its human-readable name.
pub const fn domain_name(pd: u32) -> &'static str {
    match pd {
        0 => "Kernel",
        1..=15 => SERVICE_NAMES[pd as usize - 1],
        _ => "program",
    }
}

/// Decodes the 2-bit x86-64 MPK PKRU permission for protection key `key` (`0..=15`).
///
/// Bit `2*k` = Access Disable (AD), bit `2*k + 1` = Write Disable (WD).
pub const fn pkru_key_permission(pkru: u32, key: u8) -> &'static str {
    if key >= 16 {
        return "??";
    }
    let shift = (key as u32) * 2;
    let ad = (pkru >> shift) & 1 != 0;
    let wd = (pkru >> (shift + 1)) & 1 != 0;
    if ad {
        "NO"
    } else if wd {
        "RO"
    } else {
        "RW"
    }
}

/// Core x86-64 architectural registers captured at crash/fault time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuRegisterSummary {
    pub rip: u64,
    pub rsp: u64,
    pub cr2: u64,
    pub pkru: u32,
}

/// Decoded or constructed `SXCB` v1 crash bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrashBundle {
    pub boot_slot: BootSlot,
    pub kernel_build_id: String,
    pub panic_reason: String,
    pub faulting_domain_id: u32,
    pub regs: CpuRegisterSummary,
    pub uptime_ms: u64,
    pub log_tail: Vec<u8>,
    pub log_tail_truncated: bool,
    pub original_log_bytes: u64,
}

/// Errors produced during crash bundle encoding or verified decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrashBundleError {
    /// Input buffer is shorter than the fixed header + payload + SHA-256 digest.
    Truncated,
    /// Input buffer has unexpected trailing bytes past the SHA-256 digest.
    TrailingBytes,
    /// Magic header does not match `SXCB`.
    BadMagic,
    /// Unsupported wire format version.
    UnsupportedVersion(u16),
    /// Invalid boot slot discriminant.
    InvalidBootSlot(u8),
    /// Unknown flag bits set in header.
    InvalidFlags(u8),
    /// One or more field lengths exceed `SXCB` v1 bounds.
    FieldTooLarge,
    /// UTF-8 decoding failed for `kernel_build_id` or `panic_reason`.
    InvalidUtf8,
    /// FIPS 180-4 SHA-256 seal verification failed (corrupt or tampered bundle).
    IntegrityMismatch,
}

impl CrashBundle {
    /// Formats a human-readable diagnostic crash summary into a `String`.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = self.write_summary(&mut out);
        out
    }

    /// Writes a human-readable diagnostic crash summary into any [`core::fmt::Write`] sink.
    pub fn write_summary<W: Write>(&self, w: &mut W) -> core::fmt::Result {
        let secs = self.uptime_ms / 1000;
        let ms = self.uptime_ms % 1000;
        let dom = domain_name(self.faulting_domain_id);

        writeln!(w, "=== SexOS Crash Bundle (SXCB v{}) ===", CRASH_BUNDLE_VERSION)?;
        writeln!(w, "Boot Slot:  {}", self.boot_slot.as_str())?;
        writeln!(w, "Build ID:   {}", self.kernel_build_id)?;
        writeln!(w, "Uptime:     {}.{:03}s ({} ms)", secs, ms, self.uptime_ms)?;
        writeln!(w, "Domain:     pd={} ({})", self.faulting_domain_id, dom)?;
        writeln!(w, "Reason:     {}", self.panic_reason)?;
        writeln!(
            w,
            "Registers:  RIP=0x{:016x} RSP=0x{:016x} CR2=0x{:016x} PKRU=0x{:08x}",
            self.regs.rip, self.regs.rsp, self.regs.cr2, self.regs.pkru
        )?;

        write!(w, "PKRU Map:  ")?;
        if self.faulting_domain_id < 16 {
            let key = self.faulting_domain_id as u8;
            write!(
                w,
                " fault_key[{}]={}",
                key,
                pkru_key_permission(self.regs.pkru, key)
            )?;
        } else {
            write!(w, " fault_key=n/a(pd>=16)")?;
        }
        write!(w, " active_rw=[")?;
        let mut first = true;
        for k in 0u8..16 {
            let perm = pkru_key_permission(self.regs.pkru, k);
            if perm != "NO" {
                if !first {
                    write!(w, ",")?;
                }
                write!(w, "k{}:{}", k, perm)?;
                first = false;
            }
        }
        writeln!(w, "]")?;

        if self.log_tail_truncated {
            writeln!(
                w,
                "Log Tail:   {} bytes (truncated from {} bytes)",
                self.log_tail.len(),
                self.original_log_bytes
            )?;
        } else {
            writeln!(w, "Log Tail:   {} bytes", self.log_tail.len())?;
        }

        if !self.log_tail.is_empty() {
            let mut lines: Vec<&[u8]> = self
                .log_tail
                .split(|&b| b == b'\n')
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() > 8 {
                let start = lines.len() - 8;
                lines = lines.split_off(start);
            }
            for line in lines {
                write!(w, "  | ")?;
                for &b in line {
                    if (0x20..0x7f).contains(&b) {
                        w.write_char(b as char)?;
                    } else if b != b'\r' {
                        w.write_char('?')?;
                    }
                }
                writeln!(w)?;
            }
        }
        Ok(())
    }
}

/// Configures and exports SHA-256-sealed `SXCB` v1 crash bundles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrashBundleExporter {
    max_tail_bytes: usize,
}

impl CrashBundleExporter {
    /// Creates an exporter capped at `max_tail_bytes` (clamped to [`LOG_TAIL_MAX_BYTES`] = 1 MiB).
    pub const fn new(max_tail_bytes: usize) -> Self {
        let clamped = if max_tail_bytes > LOG_TAIL_MAX_BYTES {
            LOG_TAIL_MAX_BYTES
        } else {
            max_tail_bytes
        };
        Self {
            max_tail_bytes: clamped,
        }
    }

    /// Creates an exporter configured with the full 1 MiB `#1134` log tail limit.
    pub const fn with_full_1mib_tail() -> Self {
        Self {
            max_tail_bytes: LOG_TAIL_MAX_BYTES,
        }
    }

    /// Returns the configured maximum log tail slice size in bytes.
    pub const fn max_tail_bytes(&self) -> usize {
        self.max_tail_bytes
    }

    /// Builds a [`CrashBundle`], bounding `kernel_build_id`, `panic_reason`, and slicing the
    /// newest `max_tail_bytes` from `readable_log_tail`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        boot_slot: BootSlot,
        kernel_build_id: &str,
        panic_reason: &str,
        faulting_domain_id: u32,
        regs: CpuRegisterSummary,
        uptime_ms: u64,
        readable_log_tail: &[u8],
    ) -> CrashBundle {
        let build_id = truncate_utf8(kernel_build_id, MAX_BUILD_ID_LEN);
        let reason = truncate_utf8(panic_reason, MAX_PANIC_REASON_LEN);

        let original_log_bytes = readable_log_tail.len() as u64;
        let (tail_slice, truncated) = if readable_log_tail.len() > self.max_tail_bytes {
            let start = readable_log_tail.len() - self.max_tail_bytes;
            (&readable_log_tail[start..], true)
        } else {
            (readable_log_tail, false)
        };

        CrashBundle {
            boot_slot,
            kernel_build_id: String::from(build_id),
            panic_reason: String::from(reason),
            faulting_domain_id,
            regs,
            uptime_ms,
            log_tail: tail_slice.to_vec(),
            log_tail_truncated: truncated,
            original_log_bytes,
        }
    }

    /// Encodes a [`CrashBundle`] into the `SXCB` v1 wire format sealed with FIPS 180-4 SHA-256.
    pub fn encode(&self, bundle: &CrashBundle) -> Result<Vec<u8>, CrashBundleError> {
        let build_bytes = bundle.kernel_build_id.as_bytes();
        let reason_bytes = bundle.panic_reason.as_bytes();
        let tail_bytes = bundle.log_tail.as_slice();

        if build_bytes.len() > MAX_BUILD_ID_LEN
            || reason_bytes.len() > MAX_PANIC_REASON_LEN
            || tail_bytes.len() > self.max_tail_bytes
            || tail_bytes.len() > LOG_TAIL_MAX_BYTES
        {
            return Err(CrashBundleError::FieldTooLarge);
        }

        let payload_len = build_bytes.len() + reason_bytes.len() + tail_bytes.len();
        let total_len = HEADER_LEN + payload_len + SHA256_DIGEST_LEN;
        let mut out = Vec::with_capacity(total_len);

        let flags = if bundle.log_tail_truncated {
            FLAG_LOG_TRUNCATED
        } else {
            0
        };

        // 64-byte fixed header
        out.extend_from_slice(&CRASH_BUNDLE_MAGIC);
        out.extend_from_slice(&CRASH_BUNDLE_VERSION.to_le_bytes());
        out.push(bundle.boot_slot.to_u8());
        out.push(flags);
        out.extend_from_slice(&bundle.faulting_domain_id.to_le_bytes());
        out.extend_from_slice(&bundle.regs.pkru.to_le_bytes());
        out.extend_from_slice(&bundle.regs.rip.to_le_bytes());
        out.extend_from_slice(&bundle.regs.rsp.to_le_bytes());
        out.extend_from_slice(&bundle.regs.cr2.to_le_bytes());
        out.extend_from_slice(&bundle.uptime_ms.to_le_bytes());
        out.extend_from_slice(&bundle.original_log_bytes.to_le_bytes());
        out.extend_from_slice(&(build_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&(reason_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&(tail_bytes.len() as u32).to_le_bytes());
        debug_assert_eq!(out.len(), HEADER_LEN);

        // Variable payload
        out.extend_from_slice(build_bytes);
        out.extend_from_slice(reason_bytes);
        out.extend_from_slice(tail_bytes);

        // Trailing 32-byte FIPS 180-4 SHA-256 seal
        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        debug_assert_eq!(out.len(), total_len);
        Ok(out)
    }

    /// Decodes and cryptographically verifies an `SXCB` v1 crash bundle.
    pub fn decode_and_verify(bytes: &[u8]) -> Result<CrashBundle, CrashBundleError> {
        if bytes.len() < HEADER_LEN + SHA256_DIGEST_LEN {
            return Err(CrashBundleError::Truncated);
        }
        if bytes[0..4] != CRASH_BUNDLE_MAGIC {
            return Err(CrashBundleError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != CRASH_BUNDLE_VERSION {
            return Err(CrashBundleError::UnsupportedVersion(version));
        }
        let boot_slot =
            BootSlot::from_u8(bytes[6]).ok_or(CrashBundleError::InvalidBootSlot(bytes[6]))?;
        let flags = bytes[7];
        if flags & !FLAG_LOG_TRUNCATED != 0 {
            return Err(CrashBundleError::InvalidFlags(flags));
        }
        let log_tail_truncated = (flags & FLAG_LOG_TRUNCATED) != 0;

        let faulting_domain_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let pkru = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let rip = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let rsp = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let cr2 = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        let uptime_ms = u64::from_le_bytes([
            bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
        ]);
        let original_log_bytes = u64::from_le_bytes([
            bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
        ]);
        let build_id_len = u16::from_le_bytes([bytes[56], bytes[57]]) as usize;
        let panic_reason_len = u16::from_le_bytes([bytes[58], bytes[59]]) as usize;
        let log_tail_len = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;

        if build_id_len > MAX_BUILD_ID_LEN
            || panic_reason_len > MAX_PANIC_REASON_LEN
            || log_tail_len > LOG_TAIL_MAX_BYTES
        {
            return Err(CrashBundleError::FieldTooLarge);
        }

        let payload_len = build_id_len
            .checked_add(panic_reason_len)
            .and_then(|v| v.checked_add(log_tail_len))
            .ok_or(CrashBundleError::FieldTooLarge)?;
        let body_len = HEADER_LEN
            .checked_add(payload_len)
            .ok_or(CrashBundleError::FieldTooLarge)?;
        let expected_total = body_len
            .checked_add(SHA256_DIGEST_LEN)
            .ok_or(CrashBundleError::FieldTooLarge)?;

        if bytes.len() < expected_total {
            return Err(CrashBundleError::Truncated);
        }
        if bytes.len() > expected_total {
            return Err(CrashBundleError::TrailingBytes);
        }

        // Verify SHA-256 before trusting payload contents.
        let mut stored_digest = [0u8; SHA256_DIGEST_LEN];
        stored_digest.copy_from_slice(&bytes[body_len..expected_total]);
        let computed_digest = sha256(&bytes[..body_len]);
        if !ct_eq_32(&stored_digest, &computed_digest) {
            return Err(CrashBundleError::IntegrityMismatch);
        }

        let mut cursor = HEADER_LEN;
        let build_slice = &bytes[cursor..cursor + build_id_len];
        cursor += build_id_len;
        let reason_slice = &bytes[cursor..cursor + panic_reason_len];
        cursor += panic_reason_len;
        let tail_slice = &bytes[cursor..cursor + log_tail_len];

        let kernel_build_id =
            String::from(core::str::from_utf8(build_slice).map_err(|_| CrashBundleError::InvalidUtf8)?);
        let panic_reason = String::from(
            core::str::from_utf8(reason_slice).map_err(|_| CrashBundleError::InvalidUtf8)?,
        );

        Ok(CrashBundle {
            boot_slot,
            kernel_build_id,
            panic_reason,
            faulting_domain_id,
            regs: CpuRegisterSummary {
                rip,
                rsp,
                cr2,
                pkru,
            },
            uptime_ms,
            log_tail: tail_slice.to_vec(),
            log_tail_truncated,
            original_log_bytes,
        })
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_regs() -> CpuRegisterSummary {
        CpuRegisterSummary {
            rip: 0xffff_ffff_8012_3456,
            rsp: 0xffff_8880_0040_1f80,
            cr2: 0x0000_0000_0000_0048,
            // Key 0 = RW (00), Key 12 (Spindle) = RO (10 -> bit 25), all others NO (01)
            pkru: 0x5555_5554 & !(0b11 << 24) | (0b10 << 24),
        }
    }

    #[test]
    fn round_trip_encode_and_decode_verify() {
        let exporter = CrashBundleExporter::new(4096);
        let log = b"[boot] slot=B\n[spindle] fault vector=14\n";
        let bundle = exporter.capture(
            BootSlot::SlotB,
            "sexos-0.9.4-71f20a827",
            "page fault in Spindle domain",
            12,
            sample_regs(),
            18_425,
            log,
        );

        let encoded = exporter.encode(&bundle).unwrap();
        assert_eq!(&encoded[0..4], b"SXCB");

        let decoded = CrashBundleExporter::decode_and_verify(&encoded).unwrap();
        assert_eq!(decoded, bundle);
        assert!(!decoded.log_tail_truncated);
        assert_eq!(decoded.original_log_bytes, log.len() as u64);
    }

    #[test]
    fn log_tail_bounds_to_newest_slice_and_sets_truncated_flag() {
        let exporter = CrashBundleExporter::new(16);
        let full_log = b"OLD_PREFIX_LINE_0123456789_NEWEST_TAIL_DATA";
        let bundle = exporter.capture(
            BootSlot::SlotA,
            "build-1134",
            "kernel panic: oom",
            0,
            CpuRegisterSummary::default(),
            999,
            full_log,
        );

        assert!(bundle.log_tail_truncated);
        assert_eq!(bundle.original_log_bytes, full_log.len() as u64);
        assert_eq!(bundle.log_tail, b"NEWEST_TAIL_DATA");

        let wire = exporter.encode(&bundle).unwrap();
        let decoded = CrashBundleExporter::decode_and_verify(&wire).unwrap();
        assert!(decoded.log_tail_truncated);
        assert_eq!(decoded.log_tail, b"NEWEST_TAIL_DATA");
    }

    #[test]
    fn exporter_clamps_max_tail_to_1mib_limit() {
        let exporter = CrashBundleExporter::new(LOG_TAIL_MAX_BYTES * 4);
        assert_eq!(exporter.max_tail_bytes(), LOG_TAIL_MAX_BYTES);
        assert_eq!(
            CrashBundleExporter::with_full_1mib_tail().max_tail_bytes(),
            LOG_TAIL_MAX_BYTES
        );
    }

    #[test]
    fn rejects_truncated_header_payload_and_digest() {
        let exporter = CrashBundleExporter::new(1024);
        let bundle = exporter.capture(
            BootSlot::SlotA,
            "b1",
            "panic",
            1,
            sample_regs(),
            500,
            b"line1\nline2\n",
        );
        let wire = exporter.encode(&bundle).unwrap();

        // Shorter than minimum 96 bytes
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&wire[..10]),
            Err(CrashBundleError::Truncated)
        );
        // Missing 1 byte from digest
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&wire[..wire.len() - 1]),
            Err(CrashBundleError::Truncated)
        );
        // Truncated inside payload
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&wire[..HEADER_LEN + 2]),
            Err(CrashBundleError::Truncated)
        );
    }

    #[test]
    fn rejects_tampered_header_payload_and_digest() {
        let exporter = CrashBundleExporter::new(1024);
        let bundle = exporter.capture(
            BootSlot::SlotB,
            "build-sha",
            "double fault",
            11,
            sample_regs(),
            42_000,
            b"[files] journal flush\n",
        );
        let wire = exporter.encode(&bundle).unwrap();

        // Tamper RIP byte in header
        let mut tamper_hdr = wire.clone();
        tamper_hdr[16] ^= 0x01;
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&tamper_hdr),
            Err(CrashBundleError::IntegrityMismatch)
        );

        // Tamper payload byte
        let mut tamper_payload = wire.clone();
        tamper_payload[HEADER_LEN + 1] ^= 0x20;
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&tamper_payload),
            Err(CrashBundleError::IntegrityMismatch)
        );

        // Tamper trailing SHA-256 byte
        let mut tamper_sha = wire.clone();
        let last = tamper_sha.len() - 1;
        tamper_sha[last] ^= 0xFF;
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&tamper_sha),
            Err(CrashBundleError::IntegrityMismatch)
        );
    }

    #[test]
    fn rejects_bad_magic_version_slot_and_trailing_bytes() {
        let exporter = CrashBundleExporter::new(256);
        let bundle = exporter.capture(
            BootSlot::SlotA,
            "b1",
            "reason",
            0,
            CpuRegisterSummary::default(),
            1,
            b"ok",
        );
        let wire = exporter.encode(&bundle).unwrap();

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'Z';
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&bad_magic),
            Err(CrashBundleError::BadMagic)
        );

        let mut bad_ver = wire.clone();
        bad_ver[4] = 2;
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&bad_ver),
            Err(CrashBundleError::UnsupportedVersion(2))
        );

        let mut bad_slot = wire.clone();
        bad_slot[6] = 9;
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&bad_slot),
            Err(CrashBundleError::InvalidBootSlot(9))
        );

        let mut extra = wire;
        extra.push(0x00);
        assert_eq!(
            CrashBundleExporter::decode_and_verify(&extra),
            Err(CrashBundleError::TrailingBytes)
        );
    }

    #[test]
    fn encode_rejects_oversized_fields() {
        let exporter = CrashBundleExporter::new(32);
        let bundle = CrashBundle {
            boot_slot: BootSlot::SlotA,
            kernel_build_id: String::from("ok"),
            panic_reason: String::from("ok"),
            faulting_domain_id: 0,
            regs: CpuRegisterSummary::default(),
            uptime_ms: 0,
            log_tail: vec![b'x'; 64], // exceeds exporter's 32-byte cap
            log_tail_truncated: false,
            original_log_bytes: 64,
        };
        assert_eq!(exporter.encode(&bundle), Err(CrashBundleError::FieldTooLarge));
    }

    #[test]
    fn pkru_and_domain_diagnostic_formatting() {
        let exporter = CrashBundleExporter::new(4096);
        let bundle = exporter.capture(
            BootSlot::SlotB,
            "sexos-mw2-test",
            "MPK protection key violation",
            12,
            sample_regs(),
            12_345,
            b"[boot] init ok\n[spindle] wrpkru mismatch\n",
        );

        let summary = bundle.format_summary();
        assert!(summary.contains("SXCB v1"));
        assert!(summary.contains("Boot Slot:  SlotB"));
        assert!(summary.contains("Build ID:   sexos-mw2-test"));
        assert!(summary.contains("Uptime:     12.345s (12345 ms)"));
        assert!(summary.contains("Domain:     pd=12 (Spindle)"));
        assert!(summary.contains("RIP=0xffffffff80123456"));
        assert!(summary.contains("RSP=0xffff888000401f80"));
        assert!(summary.contains("CR2=0x0000000000000048"));
        assert!(summary.contains("fault_key[12]=RO"));
        assert!(summary.contains("k0:RW"));
        assert!(summary.contains("k12:RO"));
        assert!(summary.contains("[spindle] wrpkru mismatch"));
    }

    #[test]
    fn domain_name_and_pkru_helper_edge_cases() {
        assert_eq!(domain_name(0), "Kernel");
        assert_eq!(domain_name(1), "Display");
        assert_eq!(domain_name(11), "Files");
        assert_eq!(domain_name(12), "Spindle");
        assert_eq!(domain_name(15), "Browser");
        assert_eq!(domain_name(99), "program");

        // Key 0 = 0b00 (RW), Key 1 = 0b10 (RO), Key 2 = 0b01 (NO), Key 3 = 0b11 (NO)
        let pkru: u32 = (0b00) | (0b10 << 2) | (0b01 << 4) | (0b11 << 6);
        assert_eq!(pkru_key_permission(pkru, 0), "RW");
        assert_eq!(pkru_key_permission(pkru, 1), "RO");
        assert_eq!(pkru_key_permission(pkru, 2), "NO");
        assert_eq!(pkru_key_permission(pkru, 3), "NO");
        assert_eq!(pkru_key_permission(pkru, 16), "??");
    }

    #[test]
    fn summary_sanitizes_control_bytes_and_caps_preview_lines() {
        let exporter = CrashBundleExporter::new(4096);
        let mut log = Vec::new();
        for i in 0..12u8 {
            log.extend_from_slice(b"line-");
            log.push(b'A' + i);
            log.push(0x07); // bell control byte -> sanitized to '?'
            log.push(b'\n');
        }
        let bundle = exporter.capture(
            BootSlot::SlotA,
            "b2",
            "watchdog timeout",
            20,
            CpuRegisterSummary::default(),
            30_000,
            &log,
        );
        let summary = bundle.format_summary();
        assert!(summary.contains("Domain:     pd=20 (program)"));
        assert!(summary.contains("fault_key=n/a(pd>=16)"));
        // First 4 lines omitted, last 8 lines kept (E..=L)
        assert!(!summary.contains("line-A"));
        assert!(summary.contains("line-E?"));
        assert!(summary.contains("line-L?"));
    }
}
