// SPDX-License-Identifier: GPL-3.0-only
//! Canonical `#![no_std]` + `alloc` `SXP9` v1 (`ch=0x534D`) CRC32-IEEE wire framing primitives
//! for SexOS `servers/soma` control and inference IPC.
//!
//! Wire layout:
//! `magic="SXP9" (4B) | version=1 (u16 LE) | channel=0x534D (u16 LE) | request_id (u64 LE) | opcode (u8) | payload | crc32_ieee (u32 LE)`

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// 4-byte wire magic for SexOS X9 (`SXP9`) control frames.
pub const SXP9_MAGIC: [u8; 4] = *b"SXP9";
/// Current `SXP9` wire protocol version.
pub const SXP9_VERSION: u16 = 1;
/// `SXP9` logical channel ID reserved for `servers/soma` control & inference IPC (`"SM"`).
pub const SXP9_CHANNEL_SOMA: u16 = 0x534D;
/// Fixed header length: 4 magic + 2 version + 2 channel + 8 request_id + 1 opcode.
pub const SXP9_HEADER_LEN: usize = 17;
/// Minimum valid frame size: 17-byte header + 4-byte IEEE CRC-32 trailer.
pub const SXP9_MIN_FRAME_LEN: usize = 21;
/// Maximum permitted `SXP9` payload size in bytes (8 MiB, matching `servers/soma::sxp9`).
pub const MAX_SXP9_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;
/// Maximum permitted total `SXP9` frame size in bytes (header + max payload + CRC-32 trailer).
pub const MAX_SXP9_FRAME_BYTES: usize = SXP9_MIN_FRAME_LEN + MAX_SXP9_PAYLOAD_BYTES;
/// Optional trailing flags byte on `SXP9` `ch=0x534D` `op=0x04` (`OP_INFER`) requesting
/// clean `RawText` output (zero `[woodshop:...]` diagnostic banners).
pub const SXP9_INFER_FLAG_RAW_TEXT: u8 = 0x01;

/// Request opcodes on `SXP9` channel `0x534D`.
pub const OP_EPOCH_STATUS: u8 = 0x01;
pub const OP_FLIP: u8 = 0x02;
pub const OP_ROLLBACK: u8 = 0x03;
pub const OP_INFER: u8 = 0x04;

/// Response opcodes on `SXP9` channel `0x534D`.
pub const OP_REPLY_STATUS: u8 = 0x81;
pub const OP_REPLY_EPOCHS: u8 = 0x82;
pub const OP_REPLY_FLIPPED: u8 = 0x83;
pub const OP_REPLY_ROLLED_BACK: u8 = 0x84;
pub const OP_REPLY_OK: u8 = 0x85;
pub const OP_REPLY_ERR: u8 = 0xFF;

/// Wire validation and decoding errors for `SXP9` v1 `ch=0x534D` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    TooShort,
    PayloadTooLarge { len: usize, max: usize },
    InvalidMagic,
    UnsupportedVersion(u16),
    UnexpectedChannel(u16),
    ChecksumMismatch { expected: u32, actual: u32 },
    UnknownOpcode(u8),
    InvalidFlags(u8),
    TruncatedPayload,
    TrailingBytes,
    InvalidUtf8,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => f.write_str("SXP9 frame is shorter than minimum header + CRC"),
            Self::PayloadTooLarge { len, max } => {
                write!(f, "SXP9 payload length {len} exceeds maximum {max} bytes")
            }
            Self::InvalidMagic => f.write_str("invalid SXP9 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SXP9 version {v}"),
            Self::UnexpectedChannel(ch) => write!(f, "unexpected SXP9 channel 0x{ch:04x}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "SXP9 CRC32 mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::UnknownOpcode(op) => write!(f, "unknown SXP9 SOMA opcode 0x{op:02x}"),
            Self::InvalidFlags(flags) => write!(f, "invalid SXP9 Infer flags 0x{flags:02x}"),
            Self::TruncatedPayload => f.write_str("truncated SXP9 payload"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes in SXP9 frame"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 string in SXP9 payload"),
        }
    }
}

/// Validated zero-copy `SXP9` v1 `ch=0x534D` envelope returned by [`decode_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedFrame<'a> {
    pub request_id: u64,
    pub opcode: u8,
    pub payload: &'a [u8],
}

/// Decoded `OP_INFER` (`0x04`) request body (following the common `target`/`endpoint` prefix).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferPayload {
    pub prompt: String,
    pub craft_id: Option<String>,
    pub max_tokens: u32,
    pub raw_text: bool,
}

/// Standard IEEE 802.3 CRC-32 (tableless bitwise, `#![no_std]` + safe).
#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Encodes a complete CRC32-IEEE signed `SXP9` v1 `ch=0x534D` frame, rejecting payloads
/// larger than [`MAX_SXP9_PAYLOAD_BYTES`] before allocating.
pub fn try_encode_frame(
    request_id: u64,
    opcode: u8,
    payload: &[u8],
) -> Result<Vec<u8>, WireError> {
    if payload.len() > MAX_SXP9_PAYLOAD_BYTES {
        return Err(WireError::PayloadTooLarge {
            len: payload.len(),
            max: MAX_SXP9_PAYLOAD_BYTES,
        });
    }
    let total_len = SXP9_MIN_FRAME_LEN + payload.len();
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&SXP9_MAGIC);
    buf.extend_from_slice(&SXP9_VERSION.to_le_bytes());
    buf.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    buf.extend_from_slice(&request_id.to_le_bytes());
    buf.push(opcode);
    buf.extend_from_slice(payload);
    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

/// Encodes a complete CRC32-IEEE signed `SXP9` v1 `ch=0x534D` frame.
///
/// Rejects payloads larger than [`MAX_SXP9_PAYLOAD_BYTES`] without allocating by returning
/// an empty `Vec`. Prefer [`try_encode_frame`] when the caller needs an explicit error.
pub fn encode_frame(request_id: u64, opcode: u8, payload: &[u8]) -> Vec<u8> {
    match try_encode_frame(request_id, opcode, payload) {
        Ok(frame) => frame,
        Err(_) => Vec::new(),
    }
}

/// Validates bounded payload length (<= [`MAX_SXP9_PAYLOAD_BYTES`]), CRC32-IEEE, magic,
/// version (`1`), and channel (`0x534D`), returning the zero-copy payload slice along
/// with `request_id` and `opcode`.
pub fn decode_frame(bytes: &[u8]) -> Result<DecodedFrame<'_>, WireError> {
    if bytes.len() < SXP9_MIN_FRAME_LEN {
        return Err(WireError::TooShort);
    }
    let payload_len = bytes.len() - SXP9_MIN_FRAME_LEN;
    if payload_len > MAX_SXP9_PAYLOAD_BYTES {
        return Err(WireError::PayloadTooLarge {
            len: payload_len,
            max: MAX_SXP9_PAYLOAD_BYTES,
        });
    }
    let body_end = bytes.len().checked_sub(4).ok_or(WireError::TooShort)?;
    let body = bytes.get(..body_end).ok_or(WireError::TooShort)?;
    let crc_slice = bytes.get(body_end..).ok_or(WireError::TooShort)?;
    let crc_bytes: [u8; 4] = crc_slice.try_into().map_err(|_| WireError::TooShort)?;
    let expected = u32::from_le_bytes(crc_bytes);
    let actual = crc32_ieee(body);
    if expected != actual {
        return Err(WireError::ChecksumMismatch { expected, actual });
    }

    let mut r = Reader::new(body);
    if r.read_bytes(4)? != SXP9_MAGIC {
        return Err(WireError::InvalidMagic);
    }
    let version = r.read_u16()?;
    if version != SXP9_VERSION {
        return Err(WireError::UnsupportedVersion(version));
    }
    let channel = r.read_u16()?;
    if channel != SXP9_CHANNEL_SOMA {
        return Err(WireError::UnexpectedChannel(channel));
    }
    let request_id = r.read_u64()?;
    let opcode = r.read_u8()?;
    Ok(DecodedFrame {
        request_id,
        opcode,
        payload: r.remaining(),
    })
}

/// Appends a length-prefixed (`u32 LE`) UTF-8 string onto `buf`.
pub fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u32::MAX as usize) as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    if let Some(slice) = bytes.get(..len as usize) {
        buf.extend_from_slice(slice);
    }
}

/// Appends an optional length-prefixed UTF-8 string (`0x00` or `0x01 || str`).
pub fn push_opt_str(buf: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            buf.push(1);
            push_str(buf, v);
        }
        None => buf.push(0),
    }
}

/// Appends a `u16 LE` count followed by length-prefixed UTF-8 strings.
pub fn push_str_list(buf: &mut Vec<u8>, items: &[String]) {
    let count = items.len().min(u16::MAX as usize) as u16;
    buf.extend_from_slice(&count.to_le_bytes());
    for item in items.iter().take(count as usize) {
        push_str(buf, item);
    }
}

/// Appends an `OP_INFER` payload body into `buf`.
///
/// When `raw_text == false`, emits the legacy flagless layout; when `raw_text == true`,
/// appends the trailing [`SXP9_INFER_FLAG_RAW_TEXT`] (`0x01`) byte.
pub fn encode_infer_payload_into(
    buf: &mut Vec<u8>,
    prompt: &str,
    craft_id: Option<&str>,
    max_tokens: u32,
    raw_text: bool,
) {
    push_str(buf, prompt);
    push_opt_str(buf, craft_id);
    buf.extend_from_slice(&max_tokens.to_le_bytes());
    if raw_text {
        buf.push(SXP9_INFER_FLAG_RAW_TEXT);
    }
}

/// Encodes an `OP_INFER` payload body (`prompt`, `craft_id`, `max_tokens`, optional `raw_text` flag).
pub fn encode_infer_payload(
    prompt: &str,
    craft_id: Option<&str>,
    max_tokens: u32,
    raw_text: bool,
) -> Vec<u8> {
    let cap = 10usize
        .saturating_add(prompt.len())
        .saturating_add(craft_id.map_or(0, |c| 4usize.saturating_add(c.len())))
        .saturating_add(usize::from(raw_text));
    if cap > MAX_SXP9_PAYLOAD_BYTES {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity(cap);
    encode_infer_payload_into(&mut buf, prompt, craft_id, max_tokens, raw_text);
    buf
}

/// Decodes an `OP_INFER` payload body with backward-compatible flag handling:
/// - Rejects slices larger than [`MAX_SXP9_PAYLOAD_BYTES`] before any allocation.
/// - No trailing byte (or explicit `0x00`) -> `raw_text = false`.
/// - Trailing byte `0x01` ([`SXP9_INFER_FLAG_RAW_TEXT`]) -> `raw_text = true`.
/// - Any unknown flag bit -> `Err(WireError::InvalidFlags(b))`.
/// - Two or more trailing bytes -> `Err(WireError::TrailingBytes)`.
pub fn decode_infer_payload(bytes: &[u8]) -> Result<InferPayload, WireError> {
    if bytes.len() > MAX_SXP9_PAYLOAD_BYTES {
        return Err(WireError::PayloadTooLarge {
            len: bytes.len(),
            max: MAX_SXP9_PAYLOAD_BYTES,
        });
    }
    let mut r = Reader::new(bytes);
    let prompt = r.read_str()?;
    let craft_id = r.read_opt_str()?;
    let max_tokens = r.read_u32()?;
    let raw_text = match r.remaining() {
        [] => false,
        [flags] => {
            if (*flags & !SXP9_INFER_FLAG_RAW_TEXT) != 0 {
                return Err(WireError::InvalidFlags(*flags));
            }
            (*flags & SXP9_INFER_FLAG_RAW_TEXT) != 0
        }
        _ => return Err(WireError::TrailingBytes),
    };
    Ok(InferPayload {
        prompt,
        craft_id,
        max_tokens,
        raw_text,
    })
}

/// Bounds-checked cursor for decoding little-endian `SXP9` payloads without panicking.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> &'a [u8] {
        match self.data.get(self.pos..) {
            Some(slice) => slice,
            None => &[],
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    pub fn finish(self) -> Result<(), WireError> {
        if self.is_empty() {
            Ok(())
        } else {
            Err(WireError::TrailingBytes)
        }
    }

    #[inline]
    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        let end = self.pos.checked_add(n).ok_or(WireError::TruncatedPayload)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(WireError::TruncatedPayload)?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        let b: [u8; 1] = self
            .read_bytes(1)?
            .try_into()
            .map_err(|_| WireError::TruncatedPayload)?;
        Ok(b[0])
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool, WireError> {
        Ok(self.read_u8()? != 0)
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, WireError> {
        let b: [u8; 2] = self
            .read_bytes(2)?
            .try_into()
            .map_err(|_| WireError::TruncatedPayload)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, WireError> {
        let b: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| WireError::TruncatedPayload)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        let b: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| WireError::TruncatedPayload)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn read_str(&mut self) -> Result<String, WireError> {
        let len = self.read_u32()? as usize;
        if len > MAX_SXP9_PAYLOAD_BYTES {
            return Err(WireError::PayloadTooLarge {
                len,
                max: MAX_SXP9_PAYLOAD_BYTES,
            });
        }
        let b = self.read_bytes(len)?;
        let s = core::str::from_utf8(b).map_err(|_| WireError::InvalidUtf8)?;
        Ok(s.to_string())
    }

    pub fn read_opt_str(&mut self) -> Result<Option<String>, WireError> {
        if self.read_u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.read_str()?))
        }
    }

    pub fn read_str_list(&mut self) -> Result<Vec<String>, WireError> {
        let count = self.read_u16()? as usize;
        let min_bytes = count.checked_mul(4).ok_or(WireError::TruncatedPayload)?;
        if min_bytes > self.remaining().len() {
            return Err(WireError::TruncatedPayload);
        }
        let mut out = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            out.push(self.read_str()?);
        }
        Ok(out)
    }
}
