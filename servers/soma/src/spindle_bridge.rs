// SPDX-License-Identifier: GPL-3.0-only
//! Exact byte-for-byte `SXP9` control bridge matching `crates/spindle-shell/src/soma_ops.rs`.
//!
//! Wire format (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero new deps):
//! `magic="SXP9" | ver=1 u16 LE | channel=0x534D u16 LE | req_id u64 LE | opcode u8 | payload | crc32_ieee u32 LE`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::daemon::{InferOutputFormat, SomaDaemon};
use crate::error::SomaDaemonError;
use crate::sxp9::{Sxp9ErrorCode, Sxp9Response};

/// 4-byte wire magic for SexOS X9 (`SXP9`) control frames.
pub const SPINDLE_SXP9_MAGIC: [u8; 4] = *b"SXP9";
/// Current `SXP9` wire protocol version.
pub const SPINDLE_SXP9_VERSION: u16 = 1;
/// `SXP9` logical channel ID reserved for `servers/soma` control & inference IPC (`"SM"`).
pub const SXP9_CHANNEL_SOMA: u16 = 0x534D;
/// Minimum valid frame size: 17-byte header + 4-byte IEEE CRC-32 trailer.
pub const SPINDLE_SXP9_MIN_FRAME_LEN: usize = 21;
/// Optional trailing flags byte on `SXP9` `ch=0x534D` `op=0x04` (`Infer`) requesting
/// clean `RawText` output (zero `[woodshop:...]` diagnostic banners).
pub const SXP9_INFER_FLAG_RAW_TEXT: u8 = 0x01;

const OP_EPOCH_STATUS: u8 = 0x01;
const OP_VERIFY_AND_FLIP: u8 = 0x02;
const OP_ROLLBACK: u8 = 0x03;
const OP_INFER: u8 = 0x04;

const RESP_STATUS: u8 = 0x81;
const RESP_EPOCHS: u8 = 0x82;
const RESP_FLIPPED: u8 = 0x83;
const RESP_ROLLED_BACK: u8 = 0x84;
const RESP_ANSWER: u8 = 0x85;
const RESP_ERROR: u8 = 0xFF;

/// Wire validation and decoding errors for `SXP9` v1 `ch=0x534D` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpindleWireError {
    TooShort,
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

impl fmt::Display for SpindleWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => f.write_str("SXP9 frame is shorter than minimum header + CRC"),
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

struct DecodedFrame<'a> {
    request_id: u64,
    opcode: u8,
    payload: &'a [u8],
}

struct InferPayload {
    prompt: String,
    craft_id: Option<String>,
    max_tokens: u32,
    raw_text: bool,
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

fn encode_frame(request_id: u64, opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(SPINDLE_SXP9_MIN_FRAME_LEN + payload.len());
    buf.extend_from_slice(&SPINDLE_SXP9_MAGIC);
    buf.extend_from_slice(&SPINDLE_SXP9_VERSION.to_le_bytes());
    buf.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    buf.extend_from_slice(&request_id.to_le_bytes());
    buf.push(opcode);
    buf.extend_from_slice(payload);
    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

fn decode_frame(bytes: &[u8]) -> Result<DecodedFrame<'_>, SpindleWireError> {
    if bytes.len() < SPINDLE_SXP9_MIN_FRAME_LEN {
        return Err(SpindleWireError::TooShort);
    }
    let body = &bytes[..bytes.len() - 4];
    let crc_bytes = &bytes[bytes.len() - 4..];
    let expected = u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
    let actual = crc32_ieee(body);
    if expected != actual {
        return Err(SpindleWireError::ChecksumMismatch { expected, actual });
    }

    let mut r = Reader::new(body);
    if r.read_bytes(4)? != SPINDLE_SXP9_MAGIC {
        return Err(SpindleWireError::InvalidMagic);
    }
    let version = r.read_u16()?;
    if version != SPINDLE_SXP9_VERSION {
        return Err(SpindleWireError::UnsupportedVersion(version));
    }
    let channel = r.read_u16()?;
    if channel != SXP9_CHANNEL_SOMA {
        return Err(SpindleWireError::UnexpectedChannel(channel));
    }
    let request_id = r.read_u64()?;
    let opcode = r.read_u8()?;
    Ok(DecodedFrame {
        request_id,
        opcode,
        payload: r.remaining(),
    })
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u32::MAX as usize) as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&bytes[..len as usize]);
}

fn push_opt_str(buf: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            buf.push(1);
            push_str(buf, v);
        }
        None => buf.push(0),
    }
}

fn push_str_list(buf: &mut Vec<u8>, items: &[String]) {
    let count = items.len().min(u16::MAX as usize) as u16;
    buf.extend_from_slice(&count.to_le_bytes());
    for item in items.iter().take(count as usize) {
        push_str(buf, item);
    }
}

fn encode_infer_payload_into(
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

fn decode_infer_payload(bytes: &[u8]) -> Result<InferPayload, SpindleWireError> {
    let mut r = Reader::new(bytes);
    let prompt = r.read_str()?;
    let craft_id = r.read_opt_str()?;
    let max_tokens = r.read_u32()?;
    let raw_text = match r.remaining() {
        [] => false,
        [flags] => {
            if (*flags & !SXP9_INFER_FLAG_RAW_TEXT) != 0 {
                return Err(SpindleWireError::InvalidFlags(*flags));
            }
            (*flags & SXP9_INFER_FLAG_RAW_TEXT) != 0
        }
        _ => return Err(SpindleWireError::TrailingBytes),
    };
    Ok(InferPayload {
        prompt,
        craft_id,
        max_tokens,
        raw_text,
    })
}

#[derive(Clone, Copy, Debug)]
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    fn finish(self) -> Result<(), SpindleWireError> {
        if self.pos == self.data.len() {
            Ok(())
        } else {
            Err(SpindleWireError::TrailingBytes)
        }
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], SpindleWireError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SpindleWireError::TruncatedPayload)?;
        if end > self.data.len() {
            return Err(SpindleWireError::TruncatedPayload);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, SpindleWireError> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, SpindleWireError> {
        Ok(self.read_u8()? != 0)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, SpindleWireError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, SpindleWireError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, SpindleWireError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String, SpindleWireError> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        let s = core::str::from_utf8(b).map_err(|_| SpindleWireError::InvalidUtf8)?;
        Ok(s.to_string())
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, SpindleWireError> {
        if self.read_u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.read_str()?))
        }
    }

    fn read_str_list(&mut self) -> Result<Vec<String>, SpindleWireError> {
        let count = self.read_u16()? as usize;
        let mut out = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            out.push(self.read_str()?);
        }
        Ok(out)
    }
}

/// Typed `SXP9` control operations accepted from Spindle (`crates/spindle-shell`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpindleSomaOp {
    EpochStatus {
        include_epochs: bool,
    },
    VerifyAndFlip {
        target_epoch_id: u64,
    },
    Rollback,
    Infer {
        prompt: String,
        craft_id: Option<String>,
        max_tokens: u32,
    },
    /// `SXP9` `ch=0x534D` `op=0x04` (`Infer`) carrying the wire-level
    /// [`SXP9_INFER_FLAG_RAW_TEXT`] (`0x01`) flag for clean wrapper-free output.
    InferRaw {
        prompt: String,
        craft_id: Option<String>,
        max_tokens: u32,
    },
}

impl SpindleSomaOp {
    const fn opcode(&self) -> u8 {
        match self {
            Self::EpochStatus { .. } => OP_EPOCH_STATUS,
            Self::VerifyAndFlip { .. } => OP_VERIFY_AND_FLIP,
            Self::Rollback => OP_ROLLBACK,
            Self::Infer { .. } | Self::InferRaw { .. } => OP_INFER,
        }
    }

    /// Returns `true` when this operation carries the wire-level [`SXP9_INFER_FLAG_RAW_TEXT`] flag.
    pub const fn is_raw_text(&self) -> bool {
        matches!(self, Self::InferRaw { .. })
    }
}

/// Framed `SXP9` control request matching `spindle_shell::soma_ops::Sxp9ControlRequest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleControlRequest {
    pub request_id: u64,
    pub target: String,
    pub endpoint: String,
    pub op: SpindleSomaOp,
}

/// Status snapshot matching `spindle_shell::soma_ops::SomaDaemonStatus`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleDaemonStatus {
    pub base_model: String,
    pub active_epoch_id: u64,
    pub staged_epoch_id: Option<u64>,
    pub active_crafts: Vec<String>,
    pub pku_sealed: bool,
    pub thermal_budget_ok: bool,
    pub cluster_peers_online: u16,
    pub uptime_secs: u64,
}

/// Epoch row matching `spindle_shell::soma_ops::SomaEpochRow`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleEpochRow {
    pub epoch_id: u64,
    pub label: String,
    pub craft_hash: String,
    pub active: bool,
    pub verified: bool,
    pub receipt_id: String,
    pub created_unix_s: u64,
}

/// Epoch switch outcome matching `spindle_shell::soma_ops::SomaEpochSwitch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleEpochSwitch {
    pub previous_epoch_id: u64,
    pub active_epoch_id: u64,
    pub receipt_id: String,
    pub verified: bool,
}

/// Inference answer matching `spindle_shell::soma_ops::SomaInferenceAnswer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleInferenceAnswer {
    pub epoch_id: u64,
    pub model: String,
    pub crafts_used: Vec<String>,
    pub tokens_generated: u32,
    pub latency_ms: u32,
    pub text: String,
}

/// Response payload matching `spindle_shell::soma_ops::Sxp9ResponsePayload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpindleResponsePayload {
    Status(SpindleDaemonStatus),
    Epochs(Vec<SpindleEpochRow>),
    Flipped(SpindleEpochSwitch),
    RolledBack(SpindleEpochSwitch),
    Answer(SpindleInferenceAnswer),
    Error { code: u16, message: String },
}

impl SpindleResponsePayload {
    const fn opcode(&self) -> u8 {
        match self {
            Self::Status(_) => RESP_STATUS,
            Self::Epochs(_) => RESP_EPOCHS,
            Self::Flipped(_) => RESP_FLIPPED,
            Self::RolledBack(_) => RESP_ROLLED_BACK,
            Self::Answer(_) => RESP_ANSWER,
            Self::Error { .. } => RESP_ERROR,
        }
    }
}

/// Framed `SXP9` control response matching `spindle_shell::soma_ops::Sxp9ControlResponse`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpindleControlResponse {
    pub request_id: u64,
    pub payload: SpindleResponsePayload,
}

impl SpindleControlRequest {
    /// Encodes this request into a CRC32-signed `SXP9` (`0x534D`) frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        push_str(&mut buf, &self.target);
        push_str(&mut buf, &self.endpoint);
        match &self.op {
            SpindleSomaOp::EpochStatus { include_epochs } => buf.push(u8::from(*include_epochs)),
            SpindleSomaOp::VerifyAndFlip { target_epoch_id } => {
                buf.extend_from_slice(&target_epoch_id.to_le_bytes());
            }
            SpindleSomaOp::Rollback => {}
            SpindleSomaOp::Infer {
                prompt,
                craft_id,
                max_tokens,
            } => encode_infer_payload_into(&mut buf, prompt, craft_id.as_deref(), *max_tokens, false),
            SpindleSomaOp::InferRaw {
                prompt,
                craft_id,
                max_tokens,
            } => encode_infer_payload_into(&mut buf, prompt, craft_id.as_deref(), *max_tokens, true),
        }
        encode_frame(self.request_id, self.op.opcode(), &buf)
    }

    /// Decodes and validates a Spindle `SXP9` (`0x534D`) request frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, SpindleWireError> {
        Self::decode_with_id(bytes).map_err(|(_, err)| err)
    }

    fn decode_with_id(bytes: &[u8]) -> Result<Self, (u64, SpindleWireError)> {
        let frame = decode_frame(bytes).map_err(|e| (0, e))?;
        let request_id = frame.request_id;
        let mut r = Reader::new(frame.payload);
        let target = r.read_str().map_err(|e| (request_id, e))?;
        let endpoint = r.read_str().map_err(|e| (request_id, e))?;
        let op = match frame.opcode {
            OP_EPOCH_STATUS => {
                let op = SpindleSomaOp::EpochStatus {
                    include_epochs: r.read_bool().map_err(|e| (request_id, e))?,
                };
                r.finish().map_err(|e| (request_id, e))?;
                op
            }
            OP_VERIFY_AND_FLIP => {
                let op = SpindleSomaOp::VerifyAndFlip {
                    target_epoch_id: r.read_u64().map_err(|e| (request_id, e))?,
                };
                r.finish().map_err(|e| (request_id, e))?;
                op
            }
            OP_ROLLBACK => {
                r.finish().map_err(|e| (request_id, e))?;
                SpindleSomaOp::Rollback
            }
            OP_INFER => {
                let inf = decode_infer_payload(r.remaining()).map_err(|e| (request_id, e))?;
                if inf.raw_text {
                    SpindleSomaOp::InferRaw {
                        prompt: inf.prompt,
                        craft_id: inf.craft_id,
                        max_tokens: inf.max_tokens,
                    }
                } else {
                    SpindleSomaOp::Infer {
                        prompt: inf.prompt,
                        craft_id: inf.craft_id,
                        max_tokens: inf.max_tokens,
                    }
                }
            }
            other => return Err((request_id, SpindleWireError::UnknownOpcode(other))),
        };
        Ok(Self {
            request_id,
            target,
            endpoint,
            op,
        })
    }
}

impl SpindleControlResponse {
    /// Encodes this response into a CRC32-signed `SXP9` (`0x534D`) frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        match &self.payload {
            SpindleResponsePayload::Status(s) => {
                push_str(&mut buf, &s.base_model);
                buf.extend_from_slice(&s.active_epoch_id.to_le_bytes());
                match s.staged_epoch_id {
                    Some(id) => {
                        buf.push(1);
                        buf.extend_from_slice(&id.to_le_bytes());
                    }
                    None => buf.push(0),
                }
                push_str_list(&mut buf, &s.active_crafts);
                buf.push(u8::from(s.pku_sealed));
                buf.push(u8::from(s.thermal_budget_ok));
                buf.extend_from_slice(&s.cluster_peers_online.to_le_bytes());
                buf.extend_from_slice(&s.uptime_secs.to_le_bytes());
            }
            SpindleResponsePayload::Epochs(rows) => {
                let count = rows.len().min(u16::MAX as usize) as u16;
                buf.extend_from_slice(&count.to_le_bytes());
                for row in rows.iter().take(count as usize) {
                    buf.extend_from_slice(&row.epoch_id.to_le_bytes());
                    push_str(&mut buf, &row.label);
                    push_str(&mut buf, &row.craft_hash);
                    buf.push(u8::from(row.active));
                    buf.push(u8::from(row.verified));
                    push_str(&mut buf, &row.receipt_id);
                    buf.extend_from_slice(&row.created_unix_s.to_le_bytes());
                }
            }
            SpindleResponsePayload::Flipped(sw) | SpindleResponsePayload::RolledBack(sw) => {
                buf.extend_from_slice(&sw.previous_epoch_id.to_le_bytes());
                buf.extend_from_slice(&sw.active_epoch_id.to_le_bytes());
                push_str(&mut buf, &sw.receipt_id);
                buf.push(u8::from(sw.verified));
            }
            SpindleResponsePayload::Answer(ans) => {
                buf.extend_from_slice(&ans.epoch_id.to_le_bytes());
                push_str(&mut buf, &ans.model);
                push_str_list(&mut buf, &ans.crafts_used);
                buf.extend_from_slice(&ans.tokens_generated.to_le_bytes());
                buf.extend_from_slice(&ans.latency_ms.to_le_bytes());
                push_str(&mut buf, &ans.text);
            }
            SpindleResponsePayload::Error { code, message } => {
                buf.extend_from_slice(&code.to_le_bytes());
                push_str(&mut buf, message);
            }
        }
        encode_frame(self.request_id, self.payload.opcode(), &buf)
    }

    /// Decodes and validates a Spindle `SXP9` (`0x534D`) response frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, SpindleWireError> {
        let frame = decode_frame(bytes)?;
        let mut r = Reader::new(frame.payload);
        let payload = match frame.opcode {
            RESP_STATUS => SpindleResponsePayload::Status(SpindleDaemonStatus {
                base_model: r.read_str()?,
                active_epoch_id: r.read_u64()?,
                staged_epoch_id: if r.read_u8()? != 0 {
                    Some(r.read_u64()?)
                } else {
                    None
                },
                active_crafts: r.read_str_list()?,
                pku_sealed: r.read_bool()?,
                thermal_budget_ok: r.read_bool()?,
                cluster_peers_online: r.read_u16()?,
                uptime_secs: r.read_u64()?,
            }),
            RESP_EPOCHS => {
                let count = r.read_u16()? as usize;
                let mut rows = Vec::with_capacity(count.min(256));
                for _ in 0..count {
                    rows.push(SpindleEpochRow {
                        epoch_id: r.read_u64()?,
                        label: r.read_str()?,
                        craft_hash: r.read_str()?,
                        active: r.read_bool()?,
                        verified: r.read_bool()?,
                        receipt_id: r.read_str()?,
                        created_unix_s: r.read_u64()?,
                    });
                }
                SpindleResponsePayload::Epochs(rows)
            }
            RESP_FLIPPED | RESP_ROLLED_BACK => {
                let sw = SpindleEpochSwitch {
                    previous_epoch_id: r.read_u64()?,
                    active_epoch_id: r.read_u64()?,
                    receipt_id: r.read_str()?,
                    verified: r.read_bool()?,
                };
                if frame.opcode == RESP_FLIPPED {
                    SpindleResponsePayload::Flipped(sw)
                } else {
                    SpindleResponsePayload::RolledBack(sw)
                }
            }
            RESP_ANSWER => SpindleResponsePayload::Answer(SpindleInferenceAnswer {
                epoch_id: r.read_u64()?,
                model: r.read_str()?,
                crafts_used: r.read_str_list()?,
                tokens_generated: r.read_u32()?,
                latency_ms: r.read_u32()?,
                text: r.read_str()?,
            }),
            RESP_ERROR => SpindleResponsePayload::Error {
                code: r.read_u16()?,
                message: r.read_str()?,
            },
            other => return Err(SpindleWireError::UnknownOpcode(other)),
        };
        r.finish()?;
        Ok(Self {
            request_id: frame.request_id,
            payload,
        })
    }
}

impl SomaDaemon {
    /// Decodes a CRC32-signed Spindle `SXP9` (`0x534D`) frame, executes the requested
    /// operation (`EpochStatus`, `VerifyAndFlip`, `Rollback`, `Infer`/`InferRaw`), and
    /// returns a valid CRC32-signed `Sxp9ControlResponse` frame without panicking on
    /// untrusted input.
    ///
    /// Automatically selects [`InferOutputFormat::RawText`] when `op=0x04` carries the
    /// wire-level [`SXP9_INFER_FLAG_RAW_TEXT`] (`0x01`) flag and preserves
    /// [`InferOutputFormat::Diagnostic`] for legacy flagless frames.
    pub fn handle_spindle_frame(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.handle_spindle_frame_inner(bytes, None)
    }

    /// Explicit convenience forcing [`InferOutputFormat::RawText`] (zero `[woodshop:...]`
    /// diagnostic banners or `tok_hex=` wrappers) even for legacy flagless `op=0x04` frames.
    pub fn handle_spindle_frame_raw(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.handle_spindle_frame_inner(bytes, Some(InferOutputFormat::RawText))
    }

    /// Decodes and dispatches a Spindle `SXP9` (`0x534D`) frame using an explicit
    /// [`InferOutputFormat`] override for `SpindleSomaOp::Infer` / `InferRaw`.
    pub fn handle_spindle_frame_with_format(
        &mut self,
        bytes: &[u8],
        infer_format: InferOutputFormat,
    ) -> Vec<u8> {
        self.handle_spindle_frame_inner(bytes, Some(infer_format))
    }

    fn handle_spindle_frame_inner(
        &mut self,
        bytes: &[u8],
        infer_format_override: Option<InferOutputFormat>,
    ) -> Vec<u8> {
        let resp = match SpindleControlRequest::decode_with_id(bytes) {
            Ok(req) => self.dispatch_spindle_request(req, infer_format_override),
            Err((request_id, err)) => SpindleControlResponse {
                request_id,
                payload: SpindleResponsePayload::Error {
                    code: Sxp9ErrorCode::ProtocolError as u16,
                    message: format!("{err}"),
                },
            },
        };
        resp.encode()
    }

    fn dispatch_spindle_request(
        &mut self,
        req: SpindleControlRequest,
        infer_format_override: Option<InferOutputFormat>,
    ) -> SpindleControlResponse {
        let request_id = req.request_id;
        self.record_ipc_request();
        let payload = match self.dispatch_spindle_op(request_id, req.op, infer_format_override) {
            Ok(p) => p,
            Err(err) => SpindleResponsePayload::Error {
                code: Sxp9ErrorCode::from_daemon_error(&err) as u16,
                message: format!("{err}"),
            },
        };
        SpindleControlResponse {
            request_id,
            payload,
        }
    }

    fn dispatch_spindle_op(
        &mut self,
        request_id: u64,
        op: SpindleSomaOp,
        infer_format_override: Option<InferOutputFormat>,
    ) -> Result<SpindleResponsePayload, SomaDaemonError> {
        let op_raw_text = op.is_raw_text();
        match op {
            SpindleSomaOp::EpochStatus { include_epochs } => {
                if !include_epochs {
                    let active_epoch_id = self.epoch_table().active_epoch_id();
                    let staged_epoch_id = if self.staging().staged_count() > 0 {
                        Some(active_epoch_id.saturating_add(1))
                    } else {
                        None
                    };
                    let active_crafts = self
                        .epoch_table()
                        .active_crafts()
                        .iter()
                        .map(|c| c.craft_id.clone())
                        .collect();
                    let pku_sealed = self.epoch_table().base_model().region.assert_sealed_ro().is_ok()
                        && self
                            .epoch_table()
                            .active_crafts()
                            .iter()
                            .all(|c| c.region.assert_sealed_ro().is_ok());
                    let t = self.last_telemetry();
                    let thermal_budget_ok =
                        !t.thermal_critical && t.current_package_mw <= t.thermal_budget_mw;
                    let cluster_peers_online =
                        u16::from(self.cluster().peer_state().is_some_and(|p| p.online));
                    Ok(SpindleResponsePayload::Status(SpindleDaemonStatus {
                        base_model: self.epoch_table().base_model().model_id.clone(),
                        active_epoch_id,
                        staged_epoch_id,
                        active_crafts,
                        pku_sealed,
                        thermal_budget_ok,
                        cluster_peers_online,
                        uptime_secs: t.idle_ms / 1000,
                    }))
                } else {
                    let history = self.epoch_table().history();
                    let journal = self.epoch_table().journal();
                    let active_epoch_id = self.epoch_table().active_epoch_id();
                    let mut rows = Vec::with_capacity(history.len());
                    for (idx, snap) in history.iter().enumerate() {
                        let label = if !snap.reason.is_empty() {
                            snap.reason.clone()
                        } else if let Some(c) = snap.crafts.last() {
                            c.craft_id.clone()
                        } else {
                            String::from("genesis")
                        };
                        let craft_hash = snap
                            .crafts
                            .last()
                            .map(|c| c.hash_uri.clone())
                            .unwrap_or_else(|| self.epoch_table().base_model().hash_uri.clone());
                        let receipt_id = snap
                            .crafts
                            .last()
                            .map(|c| c.receipt_hash_uri.clone())
                            .or_else(|| journal.get(idx).and_then(|j| j.receipt_hash_uri.clone()))
                            .unwrap_or_else(|| String::from("genesis"));
                        let verified = snap.crafts.iter().all(|c| {
                            c.region.assert_sealed_ro().is_ok() && !c.receipt_hash_uri.is_empty()
                        });
                        rows.push(SpindleEpochRow {
                            epoch_id: snap.epoch_id,
                            label,
                            craft_hash,
                            active: snap.epoch_id == active_epoch_id && idx + 1 == history.len(),
                            verified,
                            receipt_id,
                            created_unix_s: snap.timestamp_ms / 1000,
                        });
                    }
                    Ok(SpindleResponsePayload::Epochs(rows))
                }
            }
            SpindleSomaOp::VerifyAndFlip { target_epoch_id } => {
                let prev_epoch_id = self.epoch_table().active_epoch_id();
                let ts_ms = self.last_telemetry().idle_ms;

                // 1. Check staged candidate named `epoch-{target_epoch_id}`.
                let named_key = format!("epoch-{target_epoch_id}");
                let staged_craft_id = if self.staging().get(&named_key).is_some() {
                    Some(named_key)
                } else if target_epoch_id == prev_epoch_id.saturating_add(1) {
                    self.latest_staged_craft_id()
                } else {
                    None
                };

                if let Some(craft_id) = staged_craft_id {
                    let receipt_id =
                        self.promote_staged_for_spindle(&craft_id, target_epoch_id, ts_ms)?;
                    let new_epoch_id = self.epoch_table().active_epoch_id();
                    return Ok(SpindleResponsePayload::Flipped(SpindleEpochSwitch {
                        previous_epoch_id: prev_epoch_id,
                        active_epoch_id: new_epoch_id,
                        receipt_id,
                        verified: true,
                    }));
                }

                // 2. Otherwise switch to a previously committed snapshot in `EpochTable::history`.
                let has_snapshot = self
                    .epoch_table()
                    .history()
                    .iter()
                    .any(|s| s.epoch_id == target_epoch_id);
                if has_snapshot {
                    let restored = self.epoch_table_mut().rollback(
                        Some(target_epoch_id),
                        format!("spindle:flip:{target_epoch_id}"),
                        ts_ms,
                        0,
                    )?;
                    let receipt_id = self
                        .epoch_table()
                        .active_crafts()
                        .last()
                        .map(|c| c.receipt_hash_uri.clone())
                        .unwrap_or_else(|| String::from("genesis"));
                    return Ok(SpindleResponsePayload::Flipped(SpindleEpochSwitch {
                        previous_epoch_id: prev_epoch_id,
                        active_epoch_id: restored,
                        receipt_id,
                        verified: true,
                    }));
                }

                Err(SomaDaemonError::NotFound(format!(
                    "no verified staged craft or committed epoch {target_epoch_id} found"
                )))
            }
            SpindleSomaOp::Rollback => {
                let prev_epoch_id = self.epoch_table().active_epoch_id();
                let ts_ms = self.last_telemetry().idle_ms;
                let restored = self.epoch_table_mut().rollback(
                    None,
                    String::from("spindle:rollback"),
                    ts_ms,
                    0,
                )?;
                self.homeostasis_mut().reset_after_rollback();
                let receipt_id = self
                    .epoch_table()
                    .active_crafts()
                    .last()
                    .map(|c| c.receipt_hash_uri.clone())
                    .unwrap_or_else(|| String::from("genesis"));
                Ok(SpindleResponsePayload::RolledBack(SpindleEpochSwitch {
                    previous_epoch_id: prev_epoch_id,
                    active_epoch_id: restored,
                    receipt_id,
                    verified: true,
                }))
            }
            SpindleSomaOp::Infer {
                prompt,
                craft_id,
                max_tokens,
            }
            | SpindleSomaOp::InferRaw {
                prompt,
                craft_id,
                max_tokens,
            } => {
                let infer_format = infer_format_override.unwrap_or(if op_raw_text {
                    InferOutputFormat::RawText
                } else {
                    InferOutputFormat::Diagnostic
                });
                if max_tokens == 0 {
                    return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                        "Infer requires max_tokens > 0",
                    )));
                }
                let max_tok_u16 = max_tokens.min(u16::MAX as u32) as u16;
                let routed = self.handle_infer_routed(
                    request_id,
                    &prompt,
                    craft_id.as_deref(),
                    max_tok_u16,
                    1_000,
                    false,
                    infer_format,
                )?;
                match routed.response {
                    Sxp9Response::InferOk {
                        epoch_id,
                        active_craft_ids,
                        output,
                        latency_us,
                        ..
                    } => {
                        let tokens_generated = routed.spine_tokens_generated.unwrap_or_else(|| {
                            (output.split_whitespace().count() as u32)
                                .max(1)
                                .min(max_tokens)
                        });
                        Ok(SpindleResponsePayload::Answer(SpindleInferenceAnswer {
                            epoch_id,
                            model: self.epoch_table().base_model().model_id.clone(),
                            crafts_used: active_craft_ids,
                            tokens_generated,
                            latency_ms: latency_us / 1000,
                            text: output,
                        }))
                    }
                    Sxp9Response::Error { message, .. } => {
                        Err(SomaDaemonError::Sxp9ProtocolError(message))
                    }
                    _ => Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                        "unexpected internal infer response",
                    ))),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::ClusterNode;
    use crate::daemon::SomaDaemonConfig;
    use crate::pku::{BaseModelSlot, HostProfile};
    use crate::staging::CompartmentPolicy;
    use crate::thermal::NightlyThermalPolicy;
    use alloc::vec;

    fn boot_unit_daemon() -> SomaDaemon {
        let cfg = SomaDaemonConfig {
            local_node: ClusterNode::AmdTufA14,
            session_id: 23,
            cluster_secret: vec![0x23; 32],
            cap_id: 0x0023_0001,
            compartment_policy: CompartmentPolicy::default(),
            nightly_policy: NightlyThermalPolicy::default(),
        };
        let base = BaseModelSlot::seal_ro(
            "soma-g23-test",
            "Q4_K",
            1,
            0x2000_0000,
            1,
            HostProfile::AmdTufA14Unified32G,
            vec![0x11; 4096],
        )
        .expect("seal base");
        let mut daemon = SomaDaemon::boot(cfg, base, 0).expect("boot");
        daemon
            .handbook_mut()
            .insert("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=105")
            .expect("insert SYS_ENDPOINT");
        daemon
    }

    #[test]
    fn wire_infer_raw_text_flag_roundtrip_compat_and_rejection() {
        let legacy = SpindleControlRequest {
            request_id: 1,
            target: String::from("servers/soma"),
            endpoint: String::from("sxp9://localhost/servers/soma"),
            op: SpindleSomaOp::Infer {
                prompt: String::from("SYS_ENDPOINT"),
                craft_id: None,
                max_tokens: 16,
            },
        };
        let raw = SpindleControlRequest {
            request_id: 2,
            target: String::from("servers/soma"),
            endpoint: String::from("sxp9://localhost/servers/soma"),
            op: SpindleSomaOp::InferRaw {
                prompt: String::from("SYS_ENDPOINT"),
                craft_id: None,
                max_tokens: 16,
            },
        };

        let legacy_bytes = legacy.encode();
        let raw_bytes = raw.encode();
        assert_eq!(raw_bytes.len(), legacy_bytes.len() + 1);
        assert_eq!(raw_bytes[raw_bytes.len() - 5], SXP9_INFER_FLAG_RAW_TEXT);
        assert_eq!(SpindleControlRequest::decode(&legacy_bytes).unwrap(), legacy);
        assert_eq!(SpindleControlRequest::decode(&raw_bytes).unwrap(), raw);

        // Explicit flags == 0x00 decodes to legacy Diagnostic Infer.
        let mut zero_flag = legacy_bytes[..legacy_bytes.len() - 4].to_vec();
        zero_flag.push(0x00);
        let zcrc = crc32_ieee(&zero_flag);
        zero_flag.extend_from_slice(&zcrc.to_le_bytes());
        assert_eq!(SpindleControlRequest::decode(&zero_flag).unwrap(), legacy);

        // Unknown flag bits must be rejected with `InvalidFlags`.
        let mut bad_flag = legacy_bytes[..legacy_bytes.len() - 4].to_vec();
        bad_flag.push(0x02);
        let bcrc = crc32_ieee(&bad_flag);
        bad_flag.extend_from_slice(&bcrc.to_le_bytes());
        assert_eq!(
            SpindleControlRequest::decode(&bad_flag),
            Err(SpindleWireError::InvalidFlags(0x02))
        );

        // 2+ trailing bytes must be rejected with `TrailingBytes`.
        let mut extra = legacy_bytes[..legacy_bytes.len() - 4].to_vec();
        extra.extend_from_slice(&[SXP9_INFER_FLAG_RAW_TEXT, 0x00]);
        let ecrc = crc32_ieee(&extra);
        extra.extend_from_slice(&ecrc.to_le_bytes());
        assert_eq!(
            SpindleControlRequest::decode(&extra),
            Err(SpindleWireError::TrailingBytes)
        );

        // Single standard `handle_spindle_frame` dispatches legacy -> Diagnostic and Raw -> RawText.
        let mut daemon = boot_unit_daemon();
        let diag_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&legacy_bytes))
            .expect("decode diag");
        match diag_resp.payload {
            SpindleResponsePayload::Answer(ans) => {
                assert!(ans.text.starts_with("[woodshop:handbook] SYS_ENDPOINT=105"));
            }
            other => panic!("expected Answer, got {other:?}"),
        }

        let raw_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&raw_bytes))
            .expect("decode raw");
        match raw_resp.payload {
            SpindleResponsePayload::Answer(ans) => {
                assert_eq!(ans.text, "SYS_ENDPOINT=105");
            }
            other => panic!("expected Answer, got {other:?}"),
        }

        let err_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&bad_flag))
            .expect("decode invalid flags err");
        assert!(matches!(
            err_resp.payload,
            SpindleResponsePayload::Error { code, .. } if code == Sxp9ErrorCode::ProtocolError as u16
        ));
    }
}
