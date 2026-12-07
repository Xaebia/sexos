//! Deterministic hardware register, MMIO, PCIe config, and IRQ trace replay engine.
//!
//! Enables driver and kernel-extraction PRs to verify exact MMIO/PCIe/IRQ register
//! sequences against recorded Alienware x17 R1 and ASUS TUF A14 hardware traces in CI
//! without requiring physical hardware in the loop.
//!
//! # Guarantees
//! - `#![no_std]` + `alloc` only (zero external dependencies)
//! - `#![forbid(unsafe_code)]`
//! - Pure integer arithmetic (`+soft-float` safe)
//! - Compact `SXHR` v1 binary wire format sealed with IEEE 802.3 CRC32

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Magic header for the `SXHR` (SexOS Hardware Replay) binary trace format.
pub const SXHR_MAGIC: [u8; 4] = *b"SXHR";

/// Current wire format version.
pub const SXHR_VERSION: u16 = 1;

/// Fixed header size in bytes:
/// magic (4) + version (2) + device (1) + flags (1) + label_len (2) + reserved (2) + op_count (4).
pub const SXHR_HEADER_LEN: usize = 16;

/// Trailing IEEE 802.3 CRC32 checksum size in bytes.
pub const SXHR_CRC_LEN: usize = 4;

/// Maximum UTF-8 byte length of a trace label.
pub const MAX_LABEL_LEN: usize = 256;

/// Maximum number of operations permitted in a single wire trace (prevents OOM on malformed input).
pub const MAX_TRACE_OPS: usize = 1_048_576;

// Wire opcodes for HwOp variants.
const OP_MMIO_READ32: u8 = 0x01;
const OP_MMIO_WRITE32: u8 = 0x02;
const OP_MMIO_READ64: u8 = 0x03;
const OP_MMIO_WRITE64: u8 = 0x04;
const OP_PCI_CFG_READ32: u8 = 0x05;
const OP_PCI_CFG_WRITE32: u8 = 0x06;
const OP_IRQ_RAISED: u8 = 0x07;

/// Encode a standard PCIe Bus/Device/Function tuple into a `u32` BDF identifier.
///
/// Layout: `(bus << 8) | ((dev & 0x1F) << 3) | (func & 0x07)`.
#[inline]
pub const fn encode_bdf(bus: u8, dev: u8, func: u8) -> u32 {
    ((bus as u32) << 8) | (((dev as u32) & 0x1F) << 3) | ((func as u32) & 0x07)
}

/// Encode a PCIe Segment/Bus/Device/Function tuple into a `u32` BDF identifier.
#[inline]
pub const fn encode_seg_bdf(segment: u16, bus: u8, dev: u8, func: u8) -> u32 {
    ((segment as u32) << 16) | encode_bdf(bus, dev, func)
}

/// Hardware device class associated with a recorded register trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DeviceClass {
    Nvme = 0,
    WifiAx1675 = 1,
    WifiRtw89 = 2,
    AudioAlc289 = 3,
    XhciUsb = 4,
    TouchpadGpio = 5,
    IntelIgpu = 6,
    Rtx3070Gsp = 7,
    Radeon8060s = 8,
}

impl DeviceClass {
    /// Convert a wire tag byte into a [`DeviceClass`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nvme),
            1 => Some(Self::WifiAx1675),
            2 => Some(Self::WifiRtw89),
            3 => Some(Self::AudioAlc289),
            4 => Some(Self::XhciUsb),
            5 => Some(Self::TouchpadGpio),
            6 => Some(Self::IntelIgpu),
            7 => Some(Self::Rtx3070Gsp),
            8 => Some(Self::Radeon8060s),
            _ => None,
        }
    }

    /// Return the wire tag byte for this device class.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Human-readable device class name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::WifiAx1675 => "wifi-ax1675",
            Self::WifiRtw89 => "wifi-rtw89",
            Self::AudioAlc289 => "audio-alc289",
            Self::XhciUsb => "xhci-usb",
            Self::TouchpadGpio => "touchpad-gpio",
            Self::IntelIgpu => "intel-igpu",
            Self::Rtx3070Gsp => "rtx3070-gsp",
            Self::Radeon8060s => "radeon-8060s",
        }
    }
}

impl fmt::Display for DeviceClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A single recorded hardware register, PCIe config, or interrupt event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwOp {
    MmioRead32 { bar: u8, offset: u32, value: u32 },
    MmioWrite32 { bar: u8, offset: u32, value: u32 },
    MmioRead64 { bar: u8, offset: u32, value: u64 },
    MmioWrite64 { bar: u8, offset: u32, value: u64 },
    PciCfgRead32 { bdf: u32, reg: u16, value: u32 },
    PciCfgWrite32 { bdf: u32, reg: u16, value: u32 },
    IrqRaised { vector: u16, level_low: bool },
}

impl fmt::Display for HwOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MmioRead32 { bar, offset, value } => {
                write!(f, "MmioRead32(bar={bar}, off=0x{offset:08x}, val=0x{value:08x})")
            }
            Self::MmioWrite32 { bar, offset, value } => {
                write!(f, "MmioWrite32(bar={bar}, off=0x{offset:08x}, val=0x{value:08x})")
            }
            Self::MmioRead64 { bar, offset, value } => {
                write!(f, "MmioRead64(bar={bar}, off=0x{offset:08x}, val=0x{value:016x})")
            }
            Self::MmioWrite64 { bar, offset, value } => {
                write!(f, "MmioWrite64(bar={bar}, off=0x{offset:08x}, val=0x{value:016x})")
            }
            Self::PciCfgRead32 { bdf, reg, value } => {
                write!(f, "PciCfgRead32(bdf=0x{bdf:06x}, reg=0x{reg:04x}, val=0x{value:08x})")
            }
            Self::PciCfgWrite32 { bdf, reg, value } => {
                write!(f, "PciCfgWrite32(bdf=0x{bdf:06x}, reg=0x{reg:04x}, val=0x{value:08x})")
            }
            Self::IrqRaised { vector, level_low } => {
                write!(f, "IrqRaised(vector={vector}, level_low={level_low})")
            }
        }
    }
}

/// Target register selector for a [`WriteMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteMaskTarget {
    Mmio32 { bar: u8, offset: u32 },
    Mmio64 { bar: u8, offset: u32 },
    PciCfg32 { bdf: u32, reg: u16 },
}

/// Bitmask for relaxing verification of volatile bits (e.g. timestamps, nonces, dynamic DMA pointers)
/// on specific write registers.
///
/// Only bits set to `1` in `verify_mask` are compared strictly:
/// `(expected & verify_mask) == (actual & verify_mask)`.
/// Bits set to `0` are treated as volatile and ignored during comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteMask {
    pub target: WriteMaskTarget,
    pub verify_mask: u64,
}

impl WriteMask {
    /// Create a write mask for a 32-bit MMIO register.
    #[inline]
    pub const fn mmio32(bar: u8, offset: u32, verify_mask: u32) -> Self {
        Self {
            target: WriteMaskTarget::Mmio32 { bar, offset },
            verify_mask: verify_mask as u64,
        }
    }

    /// Create a write mask for a 64-bit MMIO register.
    #[inline]
    pub const fn mmio64(bar: u8, offset: u32, verify_mask: u64) -> Self {
        Self {
            target: WriteMaskTarget::Mmio64 { bar, offset },
            verify_mask,
        }
    }

    /// Create a write mask for a 32-bit PCIe config space register.
    #[inline]
    pub const fn pci_cfg32(bdf: u32, reg: u16, verify_mask: u32) -> Self {
        Self {
            target: WriteMaskTarget::PciCfg32 { bdf, reg },
            verify_mask: verify_mask as u64,
        }
    }

    /// Ignore all value bits (still verifies BAR and offset) on a 32-bit MMIO write.
    #[inline]
    pub const fn ignore_mmio32(bar: u8, offset: u32) -> Self {
        Self::mmio32(bar, offset, 0)
    }

    /// Ignore all value bits (still verifies BAR and offset) on a 64-bit MMIO write.
    #[inline]
    pub const fn ignore_mmio64(bar: u8, offset: u32) -> Self {
        Self::mmio64(bar, offset, 0)
    }

    /// Ignore all value bits (still verifies BDF and reg) on a 32-bit PCIe config write.
    #[inline]
    pub const fn ignore_pci_cfg32(bdf: u32, reg: u16) -> Self {
        Self::pci_cfg32(bdf, reg, 0)
    }
}

/// Wire format serialization/deserialization errors for `SXHR` v1 traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    TruncatedHeader,
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    UnknownDeviceClass(u8),
    NonZeroReserved { flags: u8, reserved: u16 },
    InvalidUtf8Label,
    InvalidOpTag(u8),
    InvalidBool(u8),
    TruncatedPayload,
    TrailingBytes { expected_len: usize, actual_len: usize },
    CrcMismatch { expected: u32, computed: u32 },
    TooManyOps { count: usize, max: usize },
    LabelTooLong { len: usize, max: usize },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TruncatedHeader => write!(f, "SXHR trace truncated before header/CRC"),
            Self::InvalidMagic(m) => write!(f, "invalid SXHR magic: {m:02x?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SXHR version: {v}"),
            Self::UnknownDeviceClass(d) => write!(f, "unknown device class tag: {d}"),
            Self::NonZeroReserved { flags, reserved } => {
                write!(f, "non-zero reserved header fields: flags=0x{flags:02x}, reserved=0x{reserved:04x}")
            }
            Self::InvalidUtf8Label => write!(f, "trace label is not valid UTF-8"),
            Self::InvalidOpTag(t) => write!(f, "unknown HwOp wire tag: 0x{t:02x}"),
            Self::InvalidBool(b) => write!(f, "invalid boolean wire byte: 0x{b:02x}"),
            Self::TruncatedPayload => write!(f, "SXHR trace payload truncated"),
            Self::TrailingBytes { expected_len, actual_len } => {
                write!(f, "SXHR trace has trailing bytes: expected {expected_len}, got {actual_len}")
            }
            Self::CrcMismatch { expected, computed } => {
                write!(f, "SXHR CRC32 mismatch: expected 0x{expected:08x}, computed 0x{computed:08x}")
            }
            Self::TooManyOps { count, max } => {
                write!(f, "SXHR trace op count {count} exceeds maximum {max}")
            }
            Self::LabelTooLong { len, max } => {
                write!(f, "SXHR trace label length {len} exceeds maximum {max}")
            }
        }
    }
}

/// Errors returned during trace replay and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayError {
    /// Driver issued an operation that diverged from the recorded golden trace.
    Divergence {
        step_index: usize,
        expected: HwOp,
        actual: HwOp,
    },
    /// Driver issued an operation after the recorded trace had already finished.
    UnexpectedTrailingOp {
        step_index: usize,
        actual: HwOp,
    },
    /// Driver stopped early before executing all operations in the recorded trace.
    IncompleteTrace {
        completed_steps: usize,
        total_steps: usize,
        next_expected: HwOp,
    },
    /// Wire-format decoding failure.
    Wire(WireError),
}

impl From<WireError> for ReplayError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Divergence { step_index, expected, actual } => {
                write!(f, "replay divergence at step {step_index}: expected {expected}, actual {actual}")
            }
            Self::UnexpectedTrailingOp { step_index, actual } => {
                write!(f, "unexpected trailing op at step {step_index}: {actual}")
            }
            Self::IncompleteTrace { completed_steps, total_steps, next_expected } => {
                write!(
                    f,
                    "incomplete replay: completed {completed_steps}/{total_steps} steps, next expected {next_expected}"
                )
            }
            Self::Wire(err) => write!(f, "wire error: {err}"),
        }
    }
}

/// Compile-time IEEE 802.3 CRC32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0usize;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute the IEEE 802.3 CRC32 checksum of `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i < data.len() {
        let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
        i += 1;
    }
    !crc
}

/// A recorded golden hardware register session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwTrace {
    pub device: DeviceClass,
    pub label: String,
    pub ops: Vec<HwOp>,
}

impl HwTrace {
    /// Serialize this trace into the compact `SXHR` v1 binary format sealed with IEEE 802.3 CRC32.
    pub fn to_bytes(&self) -> Result<Vec<u8>, WireError> {
        let label_bytes = self.label.as_bytes();
        if label_bytes.len() > MAX_LABEL_LEN {
            return Err(WireError::LabelTooLong {
                len: label_bytes.len(),
                max: MAX_LABEL_LEN,
            });
        }
        if self.ops.len() > MAX_TRACE_OPS {
            return Err(WireError::TooManyOps {
                count: self.ops.len(),
                max: MAX_TRACE_OPS,
            });
        }

        // Reserve an accurate capacity to minimize reallocations.
        let estimated_ops_bytes = self.ops.len().saturating_mul(11);
        let mut buf = Vec::with_capacity(
            SXHR_HEADER_LEN + label_bytes.len() + estimated_ops_bytes + SXHR_CRC_LEN,
        );

        // Header (16 bytes)
        buf.extend_from_slice(&SXHR_MAGIC);
        buf.extend_from_slice(&SXHR_VERSION.to_le_bytes());
        buf.push(self.device.as_u8());
        buf.push(0u8); // flags
        buf.extend_from_slice(&(label_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
        buf.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());

        // Label
        buf.extend_from_slice(label_bytes);

        // Operations
        for op in &self.ops {
            match *op {
                HwOp::MmioRead32 { bar, offset, value } => {
                    buf.push(OP_MMIO_READ32);
                    buf.push(bar);
                    buf.extend_from_slice(&offset.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::MmioWrite32 { bar, offset, value } => {
                    buf.push(OP_MMIO_WRITE32);
                    buf.push(bar);
                    buf.extend_from_slice(&offset.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::MmioRead64 { bar, offset, value } => {
                    buf.push(OP_MMIO_READ64);
                    buf.push(bar);
                    buf.extend_from_slice(&offset.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::MmioWrite64 { bar, offset, value } => {
                    buf.push(OP_MMIO_WRITE64);
                    buf.push(bar);
                    buf.extend_from_slice(&offset.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::PciCfgRead32 { bdf, reg, value } => {
                    buf.push(OP_PCI_CFG_READ32);
                    buf.extend_from_slice(&bdf.to_le_bytes());
                    buf.extend_from_slice(&reg.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::PciCfgWrite32 { bdf, reg, value } => {
                    buf.push(OP_PCI_CFG_WRITE32);
                    buf.extend_from_slice(&bdf.to_le_bytes());
                    buf.extend_from_slice(&reg.to_le_bytes());
                    buf.extend_from_slice(&value.to_le_bytes());
                }
                HwOp::IrqRaised { vector, level_low } => {
                    buf.push(OP_IRQ_RAISED);
                    buf.extend_from_slice(&vector.to_le_bytes());
                    buf.push(if level_low { 1 } else { 0 });
                }
            }
        }

        // Trailer: IEEE 802.3 CRC32 over all preceding bytes
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    /// Deserialize and strictly validate an `SXHR` v1 binary trace.
    ///
    /// Performs strict bounds checks, magic/version validation, CRC32 verification,
    /// and rejects any truncated or trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < SXHR_HEADER_LEN + SXHR_CRC_LEN {
            return Err(WireError::TruncatedHeader);
        }

        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != SXHR_MAGIC {
            return Err(WireError::InvalidMagic(magic));
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SXHR_VERSION {
            return Err(WireError::UnsupportedVersion(version));
        }

        // Verify IEEE 802.3 CRC32 before trusting any payload lengths or records.
        let payload_end = bytes.len() - SXHR_CRC_LEN;
        let expected_crc = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        let computed_crc = crc32_ieee(&bytes[..payload_end]);
        if expected_crc != computed_crc {
            return Err(WireError::CrcMismatch {
                expected: expected_crc,
                computed: computed_crc,
            });
        }

        let device = DeviceClass::from_u8(bytes[6])
            .ok_or(WireError::UnknownDeviceClass(bytes[6]))?;
        let flags = bytes[7];
        let label_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let reserved = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags != 0 || reserved != 0 {
            return Err(WireError::NonZeroReserved { flags, reserved });
        }
        if label_len > MAX_LABEL_LEN {
            return Err(WireError::LabelTooLong {
                len: label_len,
                max: MAX_LABEL_LEN,
            });
        }

        let op_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if op_count > MAX_TRACE_OPS {
            return Err(WireError::TooManyOps {
                count: op_count,
                max: MAX_TRACE_OPS,
            });
        }

        let payload = &bytes[..payload_end];
        let mut cursor = SXHR_HEADER_LEN;

        let label_end = cursor
            .checked_add(label_len)
            .ok_or(WireError::TruncatedPayload)?;
        if label_end > payload.len() {
            return Err(WireError::TruncatedPayload);
        }
        let label_str = core::str::from_utf8(&payload[cursor..label_end])
            .map_err(|_| WireError::InvalidUtf8Label)?;
        let label = String::from(label_str);
        cursor = label_end;

        // Every op is at least 4 bytes (IrqRaised); guard pre-allocation against bogus counts.
        let remaining_bytes = payload.len().saturating_sub(cursor);
        let min_needed = op_count.checked_mul(4).ok_or(WireError::TruncatedPayload)?;
        if min_needed > remaining_bytes {
            return Err(WireError::TruncatedPayload);
        }

        let mut ops = Vec::with_capacity(op_count);
        for _ in 0..op_count {
            let tag = read_u8(payload, &mut cursor)?;
            let op = match tag {
                OP_MMIO_READ32 => {
                    let bar = read_u8(payload, &mut cursor)?;
                    let offset = read_u32_le(payload, &mut cursor)?;
                    let value = read_u32_le(payload, &mut cursor)?;
                    HwOp::MmioRead32 { bar, offset, value }
                }
                OP_MMIO_WRITE32 => {
                    let bar = read_u8(payload, &mut cursor)?;
                    let offset = read_u32_le(payload, &mut cursor)?;
                    let value = read_u32_le(payload, &mut cursor)?;
                    HwOp::MmioWrite32 { bar, offset, value }
                }
                OP_MMIO_READ64 => {
                    let bar = read_u8(payload, &mut cursor)?;
                    let offset = read_u32_le(payload, &mut cursor)?;
                    let value = read_u64_le(payload, &mut cursor)?;
                    HwOp::MmioRead64 { bar, offset, value }
                }
                OP_MMIO_WRITE64 => {
                    let bar = read_u8(payload, &mut cursor)?;
                    let offset = read_u32_le(payload, &mut cursor)?;
                    let value = read_u64_le(payload, &mut cursor)?;
                    HwOp::MmioWrite64 { bar, offset, value }
                }
                OP_PCI_CFG_READ32 => {
                    let bdf = read_u32_le(payload, &mut cursor)?;
                    let reg = read_u16_le(payload, &mut cursor)?;
                    let value = read_u32_le(payload, &mut cursor)?;
                    HwOp::PciCfgRead32 { bdf, reg, value }
                }
                OP_PCI_CFG_WRITE32 => {
                    let bdf = read_u32_le(payload, &mut cursor)?;
                    let reg = read_u16_le(payload, &mut cursor)?;
                    let value = read_u32_le(payload, &mut cursor)?;
                    HwOp::PciCfgWrite32 { bdf, reg, value }
                }
                OP_IRQ_RAISED => {
                    let vector = read_u16_le(payload, &mut cursor)?;
                    let level_byte = read_u8(payload, &mut cursor)?;
                    let level_low = match level_byte {
                        0 => false,
                        1 => true,
                        other => return Err(WireError::InvalidBool(other)),
                    };
                    HwOp::IrqRaised { vector, level_low }
                }
                other => return Err(WireError::InvalidOpTag(other)),
            };
            ops.push(op);
        }

        if cursor != payload.len() {
            return Err(WireError::TrailingBytes {
                expected_len: cursor + SXHR_CRC_LEN,
                actual_len: bytes.len(),
            });
        }

        Ok(Self { device, label, ops })
    }
}

#[inline]
fn read_u8(buf: &[u8], cursor: &mut usize) -> Result<u8, WireError> {
    let next = cursor.checked_add(1).ok_or(WireError::TruncatedPayload)?;
    if next > buf.len() {
        return Err(WireError::TruncatedPayload);
    }
    let val = buf[*cursor];
    *cursor = next;
    Ok(val)
}

#[inline]
fn read_u16_le(buf: &[u8], cursor: &mut usize) -> Result<u16, WireError> {
    let next = cursor.checked_add(2).ok_or(WireError::TruncatedPayload)?;
    if next > buf.len() {
        return Err(WireError::TruncatedPayload);
    }
    let val = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]);
    *cursor = next;
    Ok(val)
}

#[inline]
fn read_u32_le(buf: &[u8], cursor: &mut usize) -> Result<u32, WireError> {
    let next = cursor.checked_add(4).ok_or(WireError::TruncatedPayload)?;
    if next > buf.len() {
        return Err(WireError::TruncatedPayload);
    }
    let val = u32::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
    ]);
    *cursor = next;
    Ok(val)
}

#[inline]
fn read_u64_le(buf: &[u8], cursor: &mut usize) -> Result<u64, WireError> {
    let next = cursor.checked_add(8).ok_or(WireError::TruncatedPayload)?;
    if next > buf.len() {
        return Err(WireError::TruncatedPayload);
    }
    let val = u64::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
        buf[*cursor + 4],
        buf[*cursor + 5],
        buf[*cursor + 6],
        buf[*cursor + 7],
    ]);
    *cursor = next;
    Ok(val)
}

/// Records golden hardware MMIO, PCIe config, and IRQ sessions into an [`HwTrace`].
#[derive(Debug, Clone)]
pub struct HwTraceRecorder {
    device: DeviceClass,
    label: String,
    ops: Vec<HwOp>,
}

impl HwTraceRecorder {
    /// Start a new recording session for `device` with a descriptive `label`.
    pub fn new(device: DeviceClass, label: impl Into<String>) -> Self {
        Self {
            device,
            label: label.into(),
            ops: Vec::new(),
        }
    }

    /// Return the device class of this recording session.
    #[inline]
    pub fn device(&self) -> DeviceClass {
        self.device
    }

    /// Return the trace label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Number of operations recorded so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether no operations have been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Slice of recorded operations.
    #[inline]
    pub fn ops(&self) -> &[HwOp] {
        &self.ops
    }

    /// Record an arbitrary [`HwOp`].
    #[inline]
    pub fn record(&mut self, op: HwOp) {
        self.ops.push(op);
    }

    /// Record a 32-bit MMIO read.
    #[inline]
    pub fn record_mmio_read32(&mut self, bar: u8, offset: u32, value: u32) {
        self.ops.push(HwOp::MmioRead32 { bar, offset, value });
    }

    /// Record a 32-bit MMIO write.
    #[inline]
    pub fn record_mmio_write32(&mut self, bar: u8, offset: u32, value: u32) {
        self.ops.push(HwOp::MmioWrite32 { bar, offset, value });
    }

    /// Record a 64-bit MMIO read.
    #[inline]
    pub fn record_mmio_read64(&mut self, bar: u8, offset: u32, value: u64) {
        self.ops.push(HwOp::MmioRead64 { bar, offset, value });
    }

    /// Record a 64-bit MMIO write.
    #[inline]
    pub fn record_mmio_write64(&mut self, bar: u8, offset: u32, value: u64) {
        self.ops.push(HwOp::MmioWrite64 { bar, offset, value });
    }

    /// Record a 32-bit PCIe config space read.
    #[inline]
    pub fn record_pci_cfg_read32(&mut self, bdf: u32, reg: u16, value: u32) {
        self.ops.push(HwOp::PciCfgRead32 { bdf, reg, value });
    }

    /// Record a 32-bit PCIe config space write.
    #[inline]
    pub fn record_pci_cfg_write32(&mut self, bdf: u32, reg: u16, value: u32) {
        self.ops.push(HwOp::PciCfgWrite32 { bdf, reg, value });
    }

    /// Record a hardware interrupt assertion.
    #[inline]
    pub fn record_irq_raised(&mut self, vector: u16, level_low: bool) {
        self.ops.push(HwOp::IrqRaised { vector, level_low });
    }

    /// Consume the recorder and produce an [`HwTrace`].
    pub fn finish(self) -> HwTrace {
        HwTrace {
            device: self.device,
            label: self.label,
            ops: self.ops,
        }
    }

    /// Serialize the current recording directly to `SXHR` v1 bytes without consuming the recorder.
    pub fn to_bytes(&self) -> Result<Vec<u8>, WireError> {
        let trace = HwTrace {
            device: self.device,
            label: self.label.clone(),
            ops: self.ops.clone(),
        };
        trace.to_bytes()
    }
}

/// Abstract hardware bus interface so drivers can target either real hardware or [`HwTraceReplayer`].
pub trait HwBus {
    type Error;

    fn mmio_read32(&mut self, bar: u8, offset: u32) -> Result<u32, Self::Error>;
    fn mmio_write32(&mut self, bar: u8, offset: u32, value: u32) -> Result<(), Self::Error>;
    fn mmio_read64(&mut self, bar: u8, offset: u32) -> Result<u64, Self::Error>;
    fn mmio_write64(&mut self, bar: u8, offset: u32, value: u64) -> Result<(), Self::Error>;
    fn pci_cfg_read32(&mut self, bdf: u32, reg: u16) -> Result<u32, Self::Error>;
    fn pci_cfg_write32(&mut self, bdf: u32, reg: u16, value: u32) -> Result<(), Self::Error>;
}

/// Deterministic hardware trace replayer for verifying drivers in CI.
///
/// Feeds recorded read values back to the driver under test while strictly verifying
/// every BAR, BDF, offset, register, IRQ, and write value (honoring configured [`WriteMask`]s
/// for volatile bits).
#[derive(Debug, Clone)]
pub struct HwTraceReplayer {
    trace: HwTrace,
    cursor: usize,
    write_masks: Vec<WriteMask>,
    first_trailing_op: Option<(usize, HwOp)>,
}

impl HwTraceReplayer {
    /// Construct a replayer from an in-memory [`HwTrace`].
    pub fn new(trace: HwTrace) -> Self {
        Self {
            trace,
            cursor: 0,
            write_masks: Vec::new(),
            first_trailing_op: None,
        }
    }

    /// Construct a replayer directly from an `SXHR` v1 binary trace.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ReplayError> {
        let trace = HwTrace::from_bytes(bytes)?;
        Ok(Self::new(trace))
    }

    /// Builder-style helper to attach a [`WriteMask`] for volatile bits.
    pub fn with_write_mask(mut self, mask: WriteMask) -> Self {
        self.write_masks.push(mask);
        self
    }

    /// Register an additional [`WriteMask`] for volatile bits.
    pub fn add_write_mask(&mut self, mask: WriteMask) {
        self.write_masks.push(mask);
    }

    /// Return the trace's [`DeviceClass`].
    #[inline]
    pub fn device(&self) -> DeviceClass {
        self.trace.device
    }

    /// Return the trace's label.
    #[inline]
    pub fn label(&self) -> &str {
        &self.trace.label
    }

    /// Index of the next expected operation.
    #[inline]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Total number of operations in the trace.
    #[inline]
    pub fn total_steps(&self) -> usize {
        self.trace.ops.len()
    }

    /// Remaining unconsumed operations in the trace.
    #[inline]
    pub fn remaining_steps(&self) -> usize {
        self.trace.ops.len().saturating_sub(self.cursor)
    }

    /// Inspect the next expected operation without advancing the cursor.
    #[inline]
    pub fn peek_next(&self) -> Option<&HwOp> {
        self.trace.ops.get(self.cursor)
    }

    /// Compute the effective verification bitmask for a write target.
    ///
    /// Starts with all bits verified (`!0u64`) and narrows via bitwise AND for every
    /// matching [`WriteMask`].
    fn effective_write_mask(&self, target: WriteMaskTarget) -> u64 {
        let mut mask = !0u64;
        for wm in &self.write_masks {
            if wm.target == target {
                mask &= wm.verify_mask;
            }
        }
        mask
    }

    fn record_trailing(&mut self, actual: HwOp) -> ReplayError {
        let step_index = self.cursor;
        if self.first_trailing_op.is_none() {
            self.first_trailing_op = Some((step_index, actual));
        }
        ReplayError::UnexpectedTrailingOp { step_index, actual }
    }

    /// Replay a 32-bit MMIO read, returning the recorded register value if BAR and offset match.
    pub fn mmio_read32(&mut self, bar: u8, offset: u32) -> Result<u32, ReplayError> {
        let step_index = self.cursor;
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(HwOp::MmioRead32 { bar, offset, value: 0 })),
        };
        match expected {
            HwOp::MmioRead32 {
                bar: exp_bar,
                offset: exp_off,
                value,
            } if exp_bar == bar && exp_off == offset => {
                self.cursor += 1;
                Ok(value)
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual: HwOp::MmioRead32 { bar, offset, value: 0 },
            }),
        }
    }

    /// Replay and verify a 32-bit MMIO write (applying any matching [`WriteMask`]).
    pub fn mmio_write32(&mut self, bar: u8, offset: u32, value: u32) -> Result<(), ReplayError> {
        let step_index = self.cursor;
        let actual = HwOp::MmioWrite32 { bar, offset, value };
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(actual)),
        };
        match expected {
            HwOp::MmioWrite32 {
                bar: exp_bar,
                offset: exp_off,
                value: exp_val,
            } if exp_bar == bar && exp_off == offset => {
                let mask = self.effective_write_mask(WriteMaskTarget::Mmio32 { bar, offset }) as u32;
                if (exp_val & mask) == (value & mask) {
                    self.cursor += 1;
                    Ok(())
                } else {
                    Err(ReplayError::Divergence {
                        step_index,
                        expected,
                        actual,
                    })
                }
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual,
            }),
        }
    }

    /// Replay a 64-bit MMIO read, returning the recorded register value if BAR and offset match.
    pub fn mmio_read64(&mut self, bar: u8, offset: u32) -> Result<u64, ReplayError> {
        let step_index = self.cursor;
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(HwOp::MmioRead64 { bar, offset, value: 0 })),
        };
        match expected {
            HwOp::MmioRead64 {
                bar: exp_bar,
                offset: exp_off,
                value,
            } if exp_bar == bar && exp_off == offset => {
                self.cursor += 1;
                Ok(value)
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual: HwOp::MmioRead64 { bar, offset, value: 0 },
            }),
        }
    }

    /// Replay and verify a 64-bit MMIO write (applying any matching [`WriteMask`]).
    pub fn mmio_write64(&mut self, bar: u8, offset: u32, value: u64) -> Result<(), ReplayError> {
        let step_index = self.cursor;
        let actual = HwOp::MmioWrite64 { bar, offset, value };
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(actual)),
        };
        match expected {
            HwOp::MmioWrite64 {
                bar: exp_bar,
                offset: exp_off,
                value: exp_val,
            } if exp_bar == bar && exp_off == offset => {
                let mask = self.effective_write_mask(WriteMaskTarget::Mmio64 { bar, offset });
                if (exp_val & mask) == (value & mask) {
                    self.cursor += 1;
                    Ok(())
                } else {
                    Err(ReplayError::Divergence {
                        step_index,
                        expected,
                        actual,
                    })
                }
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual,
            }),
        }
    }

    /// Replay a 32-bit PCIe configuration space read.
    pub fn pci_cfg_read32(&mut self, bdf: u32, reg: u16) -> Result<u32, ReplayError> {
        let step_index = self.cursor;
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(HwOp::PciCfgRead32 { bdf, reg, value: 0 })),
        };
        match expected {
            HwOp::PciCfgRead32 {
                bdf: exp_bdf,
                reg: exp_reg,
                value,
            } if exp_bdf == bdf && exp_reg == reg => {
                self.cursor += 1;
                Ok(value)
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual: HwOp::PciCfgRead32 { bdf, reg, value: 0 },
            }),
        }
    }

    /// Replay and verify a 32-bit PCIe configuration space write (applying any matching [`WriteMask`]).
    pub fn pci_cfg_write32(&mut self, bdf: u32, reg: u16, value: u32) -> Result<(), ReplayError> {
        let step_index = self.cursor;
        let actual = HwOp::PciCfgWrite32 { bdf, reg, value };
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(actual)),
        };
        match expected {
            HwOp::PciCfgWrite32 {
                bdf: exp_bdf,
                reg: exp_reg,
                value: exp_val,
            } if exp_bdf == bdf && exp_reg == reg => {
                let mask = self.effective_write_mask(WriteMaskTarget::PciCfg32 { bdf, reg }) as u32;
                if (exp_val & mask) == (value & mask) {
                    self.cursor += 1;
                    Ok(())
                } else {
                    Err(ReplayError::Divergence {
                        step_index,
                        expected,
                        actual,
                    })
                }
            }
            _ => Err(ReplayError::Divergence {
                step_index,
                expected,
                actual,
            }),
        }
    }

    /// Poll for a recorded interrupt at the current cursor position.
    ///
    /// If the next recorded operation is `HwOp::IrqRaised { vector, level_low }`, consumes it
    /// and returns `Ok(Some((vector, level_low)))`. Otherwise leaves the cursor unchanged and
    /// returns `Ok(None)`.
    pub fn poll_irq(&mut self) -> Result<Option<(u16, bool)>, ReplayError> {
        if let Some(HwOp::IrqRaised { vector, level_low }) = self.trace.ops.get(self.cursor).copied() {
            self.cursor += 1;
            Ok(Some((vector, level_low)))
        } else {
            Ok(None)
        }
    }

    /// Strictly expect a recorded interrupt with the exact `vector` and `level_low` polarity.
    pub fn expect_irq(&mut self, vector: u16, level_low: bool) -> Result<(), ReplayError> {
        let step_index = self.cursor;
        let actual = HwOp::IrqRaised { vector, level_low };
        let expected = match self.trace.ops.get(step_index).copied() {
            Some(op) => op,
            None => return Err(self.record_trailing(actual)),
        };
        if expected == actual {
            self.cursor += 1;
            Ok(())
        } else {
            Err(ReplayError::Divergence {
                step_index,
                expected,
                actual,
            })
        }
    }

    /// Verify that the driver consumed the entire recorded trace and issued no unexpected
    /// trailing operations.
    pub fn verify_complete(&self) -> Result<(), ReplayError> {
        if let Some((step_index, actual)) = self.first_trailing_op {
            return Err(ReplayError::UnexpectedTrailingOp { step_index, actual });
        }
        if self.cursor < self.trace.ops.len() {
            return Err(ReplayError::IncompleteTrace {
                completed_steps: self.cursor,
                total_steps: self.trace.ops.len(),
                next_expected: self.trace.ops[self.cursor],
            });
        }
        Ok(())
    }
}

impl HwBus for HwTraceReplayer {
    type Error = ReplayError;

    #[inline]
    fn mmio_read32(&mut self, bar: u8, offset: u32) -> Result<u32, Self::Error> {
        HwTraceReplayer::mmio_read32(self, bar, offset)
    }

    #[inline]
    fn mmio_write32(&mut self, bar: u8, offset: u32, value: u32) -> Result<(), Self::Error> {
        HwTraceReplayer::mmio_write32(self, bar, offset, value)
    }

    #[inline]
    fn mmio_read64(&mut self, bar: u8, offset: u32) -> Result<u64, Self::Error> {
        HwTraceReplayer::mmio_read64(self, bar, offset)
    }

    #[inline]
    fn mmio_write64(&mut self, bar: u8, offset: u32, value: u64) -> Result<(), Self::Error> {
        HwTraceReplayer::mmio_write64(self, bar, offset, value)
    }

    #[inline]
    fn pci_cfg_read32(&mut self, bdf: u32, reg: u16) -> Result<u32, Self::Error> {
        HwTraceReplayer::pci_cfg_read32(self, bdf, reg)
    }

    #[inline]
    fn pci_cfg_write32(&mut self, bdf: u32, reg: u16, value: u32) -> Result<(), Self::Error> {
        HwTraceReplayer::pci_cfg_write32(self, bdf, reg, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    #[test]
    fn test_crc32_ieee_standard_check_vector() {
        // Standard IEEE 802.3 CRC32 check value for ASCII "123456789".
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn test_nvme_golden_trace_record_and_replay() {
        // Alienware x17 R1 NVMe controller init: PCI enable, CAP/VS read, CC disable/enable, CSTS.RDY poll.
        let bdf = encode_bdf(0x04, 0x00, 0x00);
        let mut rec = HwTraceRecorder::new(DeviceClass::Nvme, "x17-nvme-init");
        rec.record_pci_cfg_read32(bdf, 0x00, 0xA80A_144D); // Samsung PM9A1 VID/DID
        rec.record_pci_cfg_write32(bdf, 0x04, 0x0000_0006); // Memory Space + Bus Master
        rec.record_mmio_read64(0, 0x0000, 0x0020_0301_0001_0FFF); // CAP
        rec.record_mmio_read32(0, 0x0008, 0x0001_0400); // VS 1.4
        rec.record_mmio_write32(0, 0x0014, 0x0000_0000); // CC.EN = 0
        rec.record_mmio_read32(0, 0x001C, 0x0000_0000); // CSTS.RDY = 0
        rec.record_mmio_write64(0, 0x0028, 0x0000_0001_0020_0000); // ASQ
        rec.record_mmio_write64(0, 0x0030, 0x0000_0001_0021_0000); // ACQ
        rec.record_mmio_write32(0, 0x0014, 0x0046_0001); // CC.EN = 1, IOSQES=6, IOCQES=4
        rec.record_mmio_read32(0, 0x001C, 0x0000_0001); // CSTS.RDY = 1
        rec.record_irq_raised(0x41, false); // MSI-X admin completion

        let wire = rec.to_bytes().expect("serialize nvme trace");
        let mut rep = HwTraceReplayer::from_bytes(&wire).expect("deserialize nvme trace");
        assert_eq!(rep.device(), DeviceClass::Nvme);
        assert_eq!(rep.label(), "x17-nvme-init");

        assert_eq!(rep.pci_cfg_read32(bdf, 0x00).unwrap(), 0xA80A_144D);
        rep.pci_cfg_write32(bdf, 0x04, 0x0000_0006).unwrap();
        assert_eq!(rep.mmio_read64(0, 0x0000).unwrap(), 0x0020_0301_0001_0FFF);
        assert_eq!(rep.mmio_read32(0, 0x0008).unwrap(), 0x0001_0400);
        rep.mmio_write32(0, 0x0014, 0x0000_0000).unwrap();
        assert_eq!(rep.mmio_read32(0, 0x001C).unwrap(), 0x0000_0000);
        rep.mmio_write64(0, 0x0028, 0x0000_0001_0020_0000).unwrap();
        rep.mmio_write64(0, 0x0030, 0x0000_0001_0021_0000).unwrap();
        rep.mmio_write32(0, 0x0014, 0x0046_0001).unwrap();
        assert_eq!(rep.mmio_read32(0, 0x001C).unwrap(), 0x0000_0001);
        assert_eq!(rep.poll_irq().unwrap(), Some((0x41, false)));
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_wifi_ax1675_and_rtw89_golden_trace_replay() {
        // Intel Killer AX1675 (x17 R1) CSR_GP_CNTRL wake + HW_REV read.
        let ax_bdf = encode_bdf(0x00, 0x14, 0x03);
        let mut rec = HwTraceRecorder::new(DeviceClass::WifiAx1675, "x17-ax1675-wake");
        rec.record_pci_cfg_read32(ax_bdf, 0x00, 0x43F0_8086);
        rec.record_mmio_write32(0, 0x0024, 0x0000_0008); // CSR_GP_CNTRL MAC_ACCESS_REQ
        rec.record_mmio_read32(0, 0x0024, 0x0000_0018); // MAC_CLOCK_READY | MAC_ACCESS_REQ
        rec.record_mmio_read32(0, 0x0028, 0x0000_0370); // CSR_HW_REV
        rec.record_irq_raised(0x52, false);

        let mut rep = HwTraceReplayer::new(rec.finish());
        assert_eq!(rep.pci_cfg_read32(ax_bdf, 0x00).unwrap(), 0x43F0_8086);
        rep.mmio_write32(0, 0x0024, 0x0000_0008).unwrap();
        assert_eq!(rep.mmio_read32(0, 0x0024).unwrap(), 0x0000_0018);
        assert_eq!(rep.mmio_read32(0, 0x0028).unwrap(), 0x0000_0370);
        rep.expect_irq(0x52, false).unwrap();
        rep.verify_complete().unwrap();

        // Realtek RTW89 (TUF A14) probe trace.
        let rtw_bdf = encode_bdf(0x02, 0x00, 0x00);
        let mut rtw_rec = HwTraceRecorder::new(DeviceClass::WifiRtw89, "tuf-a14-rtw89-probe");
        rtw_rec.record_pci_cfg_read32(rtw_bdf, 0x00, 0xB852_10EC);
        rtw_rec.record_mmio_read32(2, 0x0080, 0x0000_0001);
        let rtw_wire = rtw_rec.to_bytes().unwrap();
        let mut rtw_rep = HwTraceReplayer::from_bytes(&rtw_wire).unwrap();
        assert_eq!(rtw_rep.device(), DeviceClass::WifiRtw89);
        assert_eq!(rtw_rep.pci_cfg_read32(rtw_bdf, 0x00).unwrap(), 0xB852_10EC);
        assert_eq!(rtw_rep.mmio_read32(2, 0x0080).unwrap(), 0x0000_0001);
        rtw_rep.verify_complete().unwrap();
    }

    #[test]
    fn test_touchpad_gpp_f11_level_low_irq_golden_trace() {
        // Alienware x17 R1 I2C-HID touchpad with Intel PCH GPIO GPP_F11 level-low interrupt.
        const GPP_F11_VECTOR: u16 = 0x006B; // IOAPIC/GSI mapped vector for GPP_F11
        let mut rec = HwTraceRecorder::new(DeviceClass::TouchpadGpio, "x17-touchpad-gpp-f11");
        rec.record_mmio_read32(0, 0x0760, 0x4400_0201); // PAD_CFG_DW0 for GPP_F11
        rec.record_mmio_write32(0, 0x0760, 0x4400_0201); // Ensure RxInv + Level-Low
        rec.record_irq_raised(GPP_F11_VECTOR, true); // level_low = true!
        rec.record_mmio_read32(0, 0x0010, 0x0000_0020); // I2C_DATA_CMD report header
        rec.record_mmio_write32(0, 0x0104, 0x0000_0800); // Clear GPI_INT_STS bit 11

        let wire = rec.to_bytes().unwrap();
        let mut rep = HwTraceReplayer::from_bytes(&wire).unwrap();
        assert_eq!(rep.device(), DeviceClass::TouchpadGpio);
        assert_eq!(rep.mmio_read32(0, 0x0760).unwrap(), 0x4400_0201);
        rep.mmio_write32(0, 0x0760, 0x4400_0201).unwrap();
        // Polling when IRQ is next yields level_low = true.
        assert_eq!(rep.poll_irq().unwrap(), Some((GPP_F11_VECTOR, true)));
        assert_eq!(rep.mmio_read32(0, 0x0010).unwrap(), 0x0000_0020);
        rep.mmio_write32(0, 0x0104, 0x0000_0800).unwrap();
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_rtx3070_gsp_golden_trace_replay() {
        // Alienware x17 R1 RTX 3070 Laptop GPU GSP Falcon bootstrap sequence.
        let bdf = encode_bdf(0x01, 0x00, 0x00);
        let mut rec = HwTraceRecorder::new(DeviceClass::Rtx3070Gsp, "x17-rtx3070-gsp-boot");
        rec.record_pci_cfg_read32(bdf, 0x00, 0x249D_10DE); // NVIDIA GA104M RTX 3070 Mobile
        rec.record_mmio_read32(0, 0x0000_0000, 0x1740_00A1); // NV_PMC_BOOT_0
        rec.record_mmio_write32(0, 0x0011_0040, 0x0000_0001); // NV_PGSP_FALCON_MAILBOX0
        rec.record_mmio_write64(0, 0x0011_0100, 0x0000_0002_8000_0000); // WPR2/GSP RPC queue DMA
        rec.record_mmio_read32(0, 0x0011_0044, 0xA5A5_0001); // GSP ready ack
        rec.record_irq_raised(0x60, false);

        let wire = rec.to_bytes().unwrap();
        let mut rep = HwTraceReplayer::from_bytes(&wire).unwrap();
        assert_eq!(rep.device(), DeviceClass::Rtx3070Gsp);
        assert_eq!(rep.pci_cfg_read32(bdf, 0x00).unwrap(), 0x249D_10DE);
        assert_eq!(rep.mmio_read32(0, 0x0000_0000).unwrap(), 0x1740_00A1);
        rep.mmio_write32(0, 0x0011_0040, 0x0000_0001).unwrap();
        rep.mmio_write64(0, 0x0011_0100, 0x0000_0002_8000_0000).unwrap();
        assert_eq!(rep.mmio_read32(0, 0x0011_0044).unwrap(), 0xA5A5_0001);
        rep.expect_irq(0x60, false).unwrap();
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_divergence_wrong_offset() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Nvme, "offset-check");
        rec.record_mmio_read32(0, 0x001C, 0x0000_0001);

        let mut rep = HwTraceReplayer::new(rec.finish());
        let err = rep.mmio_read32(0, 0x0018).unwrap_err();
        assert_eq!(
            err,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::MmioRead32 { bar: 0, offset: 0x001C, value: 0x0000_0001 },
                actual: HwOp::MmioRead32 { bar: 0, offset: 0x0018, value: 0 },
            }
        );
    }

    #[test]
    fn test_divergence_wrong_value() {
        let mut rec = HwTraceRecorder::new(DeviceClass::AudioAlc289, "val-check");
        rec.record_mmio_write32(0, 0x0008, 0x0000_0001); // HDA GCTL.CRST = 1

        let mut rep = HwTraceReplayer::new(rec.finish());
        let err = rep.mmio_write32(0, 0x0008, 0x0000_0000).unwrap_err();
        assert_eq!(
            err,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::MmioWrite32 { bar: 0, offset: 0x0008, value: 0x0000_0001 },
                actual: HwOp::MmioWrite32 { bar: 0, offset: 0x0008, value: 0x0000_0000 },
            }
        );
    }

    #[test]
    fn test_divergence_wrong_bar() {
        let mut rec = HwTraceRecorder::new(DeviceClass::IntelIgpu, "bar-check");
        rec.record_mmio_read32(0, 0x0004_4000, 0xDEAD_BEEF);

        let mut rep = HwTraceReplayer::new(rec.finish());
        let err = rep.mmio_read32(2, 0x0004_4000).unwrap_err();
        assert_eq!(
            err,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::MmioRead32 { bar: 0, offset: 0x0004_4000, value: 0xDEAD_BEEF },
                actual: HwOp::MmioRead32 { bar: 2, offset: 0x0004_4000, value: 0 },
            }
        );
    }

    #[test]
    fn test_divergence_wrong_pci_bdf_and_reg() {
        let bdf_expected = encode_bdf(0x00, 0x14, 0x00);
        let bdf_wrong = encode_bdf(0x00, 0x14, 0x01);
        let mut rec = HwTraceRecorder::new(DeviceClass::XhciUsb, "pci-check");
        rec.record_pci_cfg_read32(bdf_expected, 0x04, 0x0010_0006);

        let mut rep = HwTraceReplayer::new(rec.finish());
        let err_bdf = rep.pci_cfg_read32(bdf_wrong, 0x04).unwrap_err();
        assert_eq!(
            err_bdf,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::PciCfgRead32 { bdf: bdf_expected, reg: 0x04, value: 0x0010_0006 },
                actual: HwOp::PciCfgRead32 { bdf: bdf_wrong, reg: 0x04, value: 0 },
            }
        );

        let err_reg = rep.pci_cfg_read32(bdf_expected, 0x08).unwrap_err();
        assert_eq!(
            err_reg,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::PciCfgRead32 { bdf: bdf_expected, reg: 0x04, value: 0x0010_0006 },
                actual: HwOp::PciCfgRead32 { bdf: bdf_expected, reg: 0x08, value: 0 },
            }
        );
    }

    #[test]
    fn test_divergence_unexpected_extra_write_and_verify_complete() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Radeon8060s, "extra-write");
        rec.record_mmio_read32(0, 0x0000, 0x1002_1586);

        let mut rep = HwTraceReplayer::new(rec.finish());
        assert_eq!(rep.mmio_read32(0, 0x0000).unwrap(), 0x1002_1586);

        let extra_err = rep.mmio_write32(0, 0x0004, 0xCAFE_BABE).unwrap_err();
        assert_eq!(
            extra_err,
            ReplayError::UnexpectedTrailingOp {
                step_index: 1,
                actual: HwOp::MmioWrite32 { bar: 0, offset: 0x0004, value: 0xCAFE_BABE },
            }
        );

        // Even if the driver ignored the write error, verify_complete() still fails!
        assert_eq!(rep.verify_complete().unwrap_err(), extra_err);
    }

    #[test]
    fn test_divergence_premature_stop_caught_by_verify_complete() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Nvme, "premature-stop");
        rec.record_mmio_read32(0, 0x0008, 0x0001_0400);
        rec.record_mmio_write32(0, 0x0014, 0x0046_0001);

        let mut rep = HwTraceReplayer::new(rec.finish());
        assert_eq!(rep.mmio_read32(0, 0x0008).unwrap(), 0x0001_0400);
        assert_eq!(rep.cursor(), 1);
        assert_eq!(rep.remaining_steps(), 1);

        let err = rep.verify_complete().unwrap_err();
        assert_eq!(
            err,
            ReplayError::IncompleteTrace {
                completed_steps: 1,
                total_steps: 2,
                next_expected: HwOp::MmioWrite32 { bar: 0, offset: 0x0014, value: 0x0046_0001 },
            }
        );
    }

    #[test]
    fn test_write_mask_volatile_bits_mmio32_mmio64_and_pcicfg() {
        let bdf = encode_bdf(0x01, 0x00, 0x00);
        let mut rec = HwTraceRecorder::new(DeviceClass::Rtx3070Gsp, "write-mask-test");
        // Lower 16 bits are a volatile nonce; upper 16 bits are fixed command opcode 0xA55A.
        rec.record_mmio_write32(0, 0x0100, 0xA55A_1234);
        // Full 64-bit DMA physical address is volatile (page-aligned low 12 bits fixed to 0).
        rec.record_mmio_write64(0, 0x0200, 0x0000_0001_2345_6000);
        // PCIe config command register: ignore upper 16 status bits.
        rec.record_pci_cfg_write32(bdf, 0x04, 0xFFFF_0006);

        let mut rep = HwTraceReplayer::new(rec.finish())
            .with_write_mask(WriteMask::mmio32(0, 0x0100, 0xFFFF_0000))
            .with_write_mask(WriteMask::mmio64(0, 0x0200, 0x0000_0000_0000_0FFF))
            .with_write_mask(WriteMask::pci_cfg32(bdf, 0x04, 0x0000_FFFF));

        // Different nonce in low 16 bits succeeds.
        rep.mmio_write32(0, 0x0100, 0xA55A_9999).unwrap();
        // Different DMA page address with same low 12 alignment bits succeeds.
        rep.mmio_write64(0, 0x0200, 0x0000_0004_9ABC_D000).unwrap();
        // Different upper status bits in PCIe config succeeds.
        rep.pci_cfg_write32(bdf, 0x04, 0x0000_0006).unwrap();
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_write_mask_still_catches_non_volatile_bit_mismatch() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Rtx3070Gsp, "write-mask-strict");
        rec.record_mmio_write32(0, 0x0100, 0xA55A_1234);

        let mut rep = HwTraceReplayer::new(rec.finish())
            .with_write_mask(WriteMask::mmio32(0, 0x0100, 0xFFFF_0000));

        // Corrupting the non-volatile upper 16 bits must still trigger Divergence!
        let err = rep.mmio_write32(0, 0x0100, 0xA55B_1234).unwrap_err();
        assert_eq!(
            err,
            ReplayError::Divergence {
                step_index: 0,
                expected: HwOp::MmioWrite32 { bar: 0, offset: 0x0100, value: 0xA55A_1234 },
                actual: HwOp::MmioWrite32 { bar: 0, offset: 0x0100, value: 0xA55B_1234 },
            }
        );
    }

    #[test]
    fn test_sxhr_v1_wire_roundtrip_all_ops_and_device_classes() {
        let all_devices = [
            DeviceClass::Nvme,
            DeviceClass::WifiAx1675,
            DeviceClass::WifiRtw89,
            DeviceClass::AudioAlc289,
            DeviceClass::XhciUsb,
            DeviceClass::TouchpadGpio,
            DeviceClass::IntelIgpu,
            DeviceClass::Rtx3070Gsp,
            DeviceClass::Radeon8060s,
        ];

        for dev in all_devices {
            let mut rec = HwTraceRecorder::new(dev, format!("roundtrip-{}", dev.name()));
            rec.record_mmio_read32(0, 0x10, 0x1122_3344);
            rec.record_mmio_write32(1, 0x20, 0x5566_7788);
            rec.record_mmio_read64(2, 0x30, 0x0123_4567_89AB_CDEF);
            rec.record_mmio_write64(3, 0x40, 0xFEDC_BA98_7654_3210);
            rec.record_pci_cfg_read32(encode_seg_bdf(1, 2, 3, 4), 0x100, 0xCAFE_BABE);
            rec.record_pci_cfg_write32(encode_bdf(5, 6, 7), 0x200, 0xDEAD_BEEF);
            rec.record_irq_raised(0x7F, true);
            rec.record_irq_raised(0x80, false);

            let trace = rec.finish();
            let wire = trace.to_bytes().unwrap();
            assert_eq!(&wire[0..4], &SXHR_MAGIC);
            let decoded = HwTrace::from_bytes(&wire).unwrap();
            assert_eq!(decoded, trace);
        }
    }

    #[test]
    fn test_sxhr_wire_crc32_tamper_refusal() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Nvme, "tamper-test");
        rec.record_mmio_write32(0, 0x0014, 0x0046_0001);
        let wire = rec.to_bytes().unwrap();

        // Flip 1 bit in header (device byte), label, op payload, and CRC trailer.
        let positions = [6, SXHR_HEADER_LEN, wire.len() - SXHR_CRC_LEN - 1, wire.len() - 1];
        for pos in positions {
            let mut tampered = wire.clone();
            tampered[pos] ^= 0x01;
            let err = HwTrace::from_bytes(&tampered).unwrap_err();
            assert!(
                matches!(err, WireError::CrcMismatch { .. }),
                "expected CrcMismatch at byte {pos}, got {err:?}"
            );
        }
    }

    #[test]
    fn test_sxhr_wire_truncation_and_trailing_bytes_refusal() {
        let mut rec = HwTraceRecorder::new(DeviceClass::TouchpadGpio, "trunc-test");
        rec.record_mmio_read32(0, 0x0760, 0x4400_0201);
        rec.record_irq_raised(0x6B, true);
        let wire = rec.to_bytes().unwrap();

        // Truncated before minimum header+CRC length.
        for len in [0, 4, 15, 19] {
            assert_eq!(HwTrace::from_bytes(&wire[..len]).unwrap_err(), WireError::TruncatedHeader);
        }

        // Truncated inside payload (fails CRC check because CRC covers whole frame).
        for len in 20..wire.len() {
            let err = HwTrace::from_bytes(&wire[..len]).unwrap_err();
            assert!(
                matches!(err, WireError::CrcMismatch { .. } | WireError::TruncatedPayload),
                "unexpected error for truncated len {len}: {err:?}"
            );
        }

        // Craft a CRC-valid frame that still has trailing garbage bytes after op_count ops.
        let mut with_trailing = wire[..wire.len() - SXHR_CRC_LEN].to_vec();
        with_trailing.push(0xAA);
        let new_crc = crc32_ieee(&with_trailing);
        with_trailing.extend_from_slice(&new_crc.to_le_bytes());
        assert_eq!(
            HwTrace::from_bytes(&with_trailing).unwrap_err(),
            WireError::TrailingBytes {
                expected_len: wire.len(),
                actual_len: wire.len() + 1,
            }
        );
    }

    #[test]
    fn test_sxhr_wire_invalid_header_and_op_fields_refusal() {
        let mut rec = HwTraceRecorder::new(DeviceClass::Nvme, "hdr-test");
        rec.record_irq_raised(0x40, false);
        let base = rec.to_bytes().unwrap();

        // Helper to resign a modified payload with a valid CRC32 so we test structural validation.
        let resign = |mut payload: Vec<u8>| -> Vec<u8> {
            let crc = crc32_ieee(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            payload
        };

        let payload = base[..base.len() - SXHR_CRC_LEN].to_vec();

        // 1. Invalid magic
        let mut bad_magic = payload.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            HwTrace::from_bytes(&resign(bad_magic)).unwrap_err(),
            WireError::InvalidMagic(*b"XXHR")
        );

        // 2. Unsupported version
        let mut bad_ver = payload.clone();
        bad_ver[4] = 2;
        bad_ver[5] = 0;
        assert_eq!(
            HwTrace::from_bytes(&resign(bad_ver)).unwrap_err(),
            WireError::UnsupportedVersion(2)
        );

        // 3. Unknown device class
        let mut bad_dev = payload.clone();
        bad_dev[6] = 0xFE;
        assert_eq!(
            HwTrace::from_bytes(&resign(bad_dev)).unwrap_err(),
            WireError::UnknownDeviceClass(0xFE)
        );

        // 4. Invalid boolean byte in IrqRaised
        let mut bad_bool = payload.clone();
        let last = bad_bool.len() - 1;
        bad_bool[last] = 2;
        assert_eq!(
            HwTrace::from_bytes(&resign(bad_bool)).unwrap_err(),
            WireError::InvalidBool(2)
        );

        // 5. Invalid op tag
        let mut bad_tag = payload;
        let tag_pos = bad_tag.len() - 4;
        bad_tag[tag_pos] = 0x99;
        assert_eq!(
            HwTrace::from_bytes(&resign(bad_tag)).unwrap_err(),
            WireError::InvalidOpTag(0x99)
        );
    }

    #[test]
    fn test_hw_bus_trait_generic_driver_replay() {
        fn probe_driver<B: HwBus>(bus: &mut B, bdf: u32) -> Result<u32, B::Error> {
            let id = bus.pci_cfg_read32(bdf, 0x00)?;
            bus.mmio_write32(0, 0x0010, 0x0000_0001)?;
            let status = bus.mmio_read32(0, 0x0014)?;
            Ok(id ^ status)
        }

        let bdf = encode_bdf(0x03, 0x00, 0x00);
        let mut rec = HwTraceRecorder::new(DeviceClass::XhciUsb, "generic-driver");
        rec.record_pci_cfg_read32(bdf, 0x00, 0x43ED_8086);
        rec.record_mmio_write32(0, 0x0010, 0x0000_0001);
        rec.record_mmio_read32(0, 0x0014, 0x0000_00FF);

        let mut rep = HwTraceReplayer::new(rec.finish());
        let combined = probe_driver(&mut rep, bdf).unwrap();
        assert_eq!(combined, 0x43ED_8086 ^ 0x0000_00FF);
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_irq_polarity_mismatch_and_poll_irq_non_consuming() {
        let mut rec = HwTraceRecorder::new(DeviceClass::TouchpadGpio, "irq-polarity");
        rec.record_mmio_read32(0, 0x0760, 0x4400_0201);
        rec.record_irq_raised(0x6B, true); // level_low = true

        let mut rep = HwTraceReplayer::new(rec.finish());
        // Polling IRQ while an MMIO read is next must return None without advancing cursor.
        assert_eq!(rep.poll_irq().unwrap(), None);
        assert_eq!(rep.cursor(), 0);
        assert_eq!(rep.mmio_read32(0, 0x0760).unwrap(), 0x4400_0201);

        // Expecting level_low = false when trace recorded level_low = true must diverge!
        let err = rep.expect_irq(0x6B, false).unwrap_err();
        assert_eq!(
            err,
            ReplayError::Divergence {
                step_index: 1,
                expected: HwOp::IrqRaised { vector: 0x6B, level_low: true },
                actual: HwOp::IrqRaised { vector: 0x6B, level_low: false },
            }
        );

        // Cursor did not advance on divergence; correct polarity now succeeds.
        rep.expect_irq(0x6B, true).unwrap();
        rep.verify_complete().unwrap();
    }

    #[test]
    fn test_display_diagnostics_and_empty_trace() {
        let rec = HwTraceRecorder::new(DeviceClass::IntelIgpu, "empty-session");
        assert!(rec.is_empty());
        let wire = rec.to_bytes().unwrap();
        let rep = HwTraceReplayer::from_bytes(&wire).unwrap();
        rep.verify_complete().unwrap();

        let err = ReplayError::Divergence {
            step_index: 7,
            expected: HwOp::MmioWrite32 { bar: 0, offset: 0x14, value: 0x01 },
            actual: HwOp::MmioWrite32 { bar: 0, offset: 0x14, value: 0x02 },
        };
        let msg = format!("{err}");
        assert!(msg.contains("step 7"));
        assert!(msg.contains("0x00000014"));
        assert!(msg.contains("0x00000001"));
        assert!(msg.contains("0x00000002"));

        // Verify label length limit is enforced.
        let long_label = String::from_utf8(vec![b'a'; MAX_LABEL_LEN + 1]).unwrap();
        let bad_rec = HwTraceRecorder::new(DeviceClass::Nvme, long_label);
        assert_eq!(
            bad_rec.to_bytes().unwrap_err(),
            WireError::LabelTooLong {
                len: MAX_LABEL_LEN + 1,
                max: MAX_LABEL_LEN,
            }
        );
    }
}
