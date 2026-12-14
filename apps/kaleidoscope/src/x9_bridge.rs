// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]`, zero-allocation X9 (`SXP9` / `SXUI`) protocol bridge and
//! `sex-scene-gpu`-compatible packed GPU draw-list emitter for SexOS Kaleidoscope.
//!
//! Invariant: **Bytes are presentation data, never capability authority.**
//! Parsing an X9 URI, validating an `SXP9` frame, laying out an `SXUI` tree,
//! emitting 32-byte `sex-scene-gpu` [`GpuSceneOp`] draw commands, or rendering
//! text into Kaleidoscope's bounded 512-byte presentation buffer never grants a
//! capability, opens a socket, or performs a service call.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

/// Magic number `"SXP9"` in little-endian (`0x3950_5853`).
pub const SXP_MAGIC: u32 = u32::from_le_bytes(*b"SXP9");
/// Current SXP protocol major version.
pub const SXP_VERSION: u8 = 1;
/// Fixed byte size of [`FrameHeader`].
pub const FRAME_HEADER_LEN: usize = 32;
/// Fixed byte size of [`OpHeader`].
pub const OP_HEADER_LEN: usize = 16;

/// Magic bytes `"SXUI"` in little-endian (`0x4955_5853`).
pub const UI_MAGIC: u32 = u32::from_le_bytes(*b"SXUI");
/// Current SXUI binary scene-graph version.
pub const UI_VERSION: u8 = 1;
/// Fixed byte size of [`UiTreeHeader`].
pub const UI_HEADER_LEN: usize = 16;
/// Fixed byte size of [`UiNode`].
pub const UI_NODE_LEN: usize = 32;
/// Sentinel indicating no parent / child / sibling node.
pub const NO_NODE: u16 = u16::MAX;

/// Maximum viewport width supported by [`UiirDrawRecord::try_pack_rect`].
pub const MAX_UIIR_VIEWPORT_W: i32 = 8192;
/// Maximum viewport height supported by [`UiirDrawRecord::try_pack_rect`].
pub const MAX_UIIR_VIEWPORT_H: i32 = 4320;

/// Exact byte size and alignment of a single GPU [`GpuSceneOp`] (matches `sex-scene-gpu::SCENE_OP_SIZE`).
pub const GPU_SCENE_OP_SIZE: usize = 32;
/// Exact byte size of [`GpuSceneHeader`] (matches `sex-scene-gpu::AppSceneHeader`).
pub const GPU_SCENE_HEADER_SIZE: usize = 64;
/// Kaleidoscope Organ ID (Organ 15 per `ARCHITECTURE.md` D4).
pub const KALEIDOSCOPE_ORGAN_APP_ID: u32 = 15;
/// Flag indicating the primitive is guaranteed fully opaque across its interior
/// (matches `sex-scene-gpu::OP_FLAG_OPAQUE`).
pub const GPU_OP_FLAG_OPAQUE: u16 = 1 << 0;
/// Flag indicating premultiplied alpha color channels
/// (matches `sex-scene-gpu::OP_FLAG_PREMULTIPLIED`).
pub const GPU_OP_FLAG_PREMULTIPLIED: u16 = 1 << 1;
/// Flag indicating anti-aliased edge coverage should be applied
/// (matches `sex-scene-gpu::OP_FLAG_ANTIALIASED`).
pub const GPU_OP_FLAG_ANTIALIASED: u16 = 1 << 2;
/// Fixed stack capacity for emitted GPU scene ops (`128 * 32 B = 4 KiB`,
/// matching `sex-scene-gpu::MIN_SCENE_BUFFER_BYTES`).
pub const MAX_GPU_SCENE_OPS: usize = 128;
/// Maximum disjoint dirty rectangles tracked before coalescing to full damage
/// (matches `sex-scene-gpu::MAX_DIRTY_RECTS`).
pub const MAX_GPU_DIRTY_RECTS: usize = 16;

/// Errors returned by zero-alloc `SXUI` validation, `uiir` packing, and GPU scene emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u8),
    InvalidBounds,
    UnknownKind(u8),
    InvalidUtf8,
    InvalidIndex,
    InvalidRect,
    GpuSceneFull,
}

/// Bounded stack capacity for zero-allocation SXUI tree traversal and layout.
pub const MAX_LAYOUT_NODES: usize = 64;
/// Bounded stack capacity for emitted [`DrawCmd`]s.
pub const MAX_DRAW_CMDS: usize = 64;

/// `SXP9` frame flag bits.
pub mod flags {
    pub const COMPOUND: u8 = 0x01;
    pub const RESPONSE: u8 = 0x02;
    pub const PKU_HANDOFF: u8 = 0x04;
    pub const STREAM_PUSH: u8 = 0x08;
    pub const ENCRYPTED: u8 = 0x10;
    pub const COMPRESSED: u8 = 0x20;
}

/// Core SXP operation codes matching `sxp-wire`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    Attach = 0x01,
    Walk = 0x02,
    Mount = 0x03,
    Read = 0x04,
    Write = 0x05,
    StreamSub = 0x06,
    StreamData = 0x07,
    CapGrant = 0x08,
    HashFetch = 0x09,
    HashChunk = 0x0A,
    Clunk = 0x0B,
    Stat = 0x0C,
    HashPut = 0x0D,
    Error = 0xFF,
}

impl Opcode {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::Attach),
            0x02 => Some(Self::Walk),
            0x03 => Some(Self::Mount),
            0x04 => Some(Self::Read),
            0x05 => Some(Self::Write),
            0x06 => Some(Self::StreamSub),
            0x07 => Some(Self::StreamData),
            0x08 => Some(Self::CapGrant),
            0x09 => Some(Self::HashFetch),
            0x0A => Some(Self::HashChunk),
            0x0B => Some(Self::Clunk),
            0x0C => Some(Self::Stat),
            0x0D => Some(Self::HashPut),
            0xFF => Some(Self::Error),
            _ => None,
        }
    }
}

/// 32-byte, 8-byte aligned `SXP9` frame header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: u32,
    pub version: u8,
    pub flags: u8,
    pub op_count: u16,
    pub payload_len: u32,
    pub pku_domain: u32,
    pub session_id: u64,
    pub seq: u64,
}

const _: () = assert!(size_of::<FrameHeader>() == FRAME_HEADER_LEN);
const _: () = assert!(align_of::<FrameHeader>() == 8);

impl FrameHeader {
    pub fn read_from(src: &[u8]) -> Option<Self> {
        if src.len() < FRAME_HEADER_LEN {
            return None;
        }
        let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        if magic != SXP_MAGIC {
            return None;
        }
        let version = src[4];
        if version != SXP_VERSION {
            return None;
        }
        let flags = src[5];
        let op_count = u16::from_le_bytes([src[6], src[7]]);
        if op_count == 0 {
            return None;
        }
        let payload_len = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        let pku_domain = u32::from_le_bytes([src[12], src[13], src[14], src[15]]);
        let session_id = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]);
        let seq = u64::from_le_bytes([
            src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
        ]);
        Some(Self {
            magic,
            version,
            flags,
            op_count,
            payload_len,
            pku_domain,
            session_id,
            seq,
        })
    }
}

/// 16-byte operation header inside a compound `SXP9` frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpHeader {
    pub opcode: u8,
    pub op_flags: u8,
    pub status: u16,
    pub fid: u32,
    pub body_len: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<OpHeader>() == OP_HEADER_LEN);
const _: () = assert!(align_of::<OpHeader>() == 4);

impl OpHeader {
    pub fn read_from(src: &[u8]) -> Option<Self> {
        if src.len() < OP_HEADER_LEN {
            return None;
        }
        let opcode = src[0];
        Opcode::from_u8(opcode)?;
        Some(Self {
            opcode,
            op_flags: src[1],
            status: u16::from_le_bytes([src[2], src[3]]),
            fid: u32::from_le_bytes([src[4], src[5], src[6], src[7]]),
            body_len: u32::from_le_bytes([src[8], src[9], src[10], src[11]]),
            reserved: u32::from_le_bytes([src[12], src[13], src[14], src[15]]),
        })
    }
}

/// Round `len` up to the next 8-byte alignment boundary.
#[inline]
pub const fn align8(len: usize) -> Option<usize> {
    match len.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

/// Zero-copy borrowed view of a single validated operation inside an `SXP9` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpView<'a> {
    pub header: OpHeader,
    pub body: &'a [u8],
}

/// Zero-copy validated view of an incoming `SXP9` frame for SexOS PKU handoff.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedFrame<'a> {
    pub header: FrameHeader,
    payload: &'a [u8],
}

impl<'a> ValidatedFrame<'a> {
    /// Total validated byte length of header + payload.
    pub const fn frame_len(&self) -> usize {
        FRAME_HEADER_LEN + self.payload.len()
    }

    /// Zero-allocation iterator over all validated operations in this frame.
    pub const fn ops(&self) -> OpIter<'a> {
        OpIter {
            payload: self.payload,
            cursor: 0,
            remaining: self.header.op_count,
        }
    }
}

/// Zero-allocation iterator over operations inside a [`ValidatedFrame`].
pub struct OpIter<'a> {
    payload: &'a [u8],
    cursor: usize,
    remaining: u16,
}

impl<'a> Iterator for OpIter<'a> {
    type Item = OpView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let op_end = self.cursor.checked_add(OP_HEADER_LEN)?;
        if op_end > self.payload.len() {
            return None;
        }
        let header = OpHeader::read_from(&self.payload[self.cursor..op_end])?;
        self.cursor = op_end;
        let body_len = header.body_len as usize;
        let padded = align8(body_len)?;
        let next_cursor = self.cursor.checked_add(padded)?;
        if next_cursor > self.payload.len() {
            return None;
        }
        let body = &self.payload[self.cursor..self.cursor + body_len];
        self.cursor = next_cursor;
        self.remaining -= 1;
        Some(OpView { header, body })
    }
}

/// In-place zero-copy validation of an incoming `SXP9` frame for SexOS PKU handoff.
///
/// Verifies:
/// 1. Valid 32-byte `SXP9` header (`magic`, `version == 1`, `op_count > 0`).
/// 2. `header.pku_domain == expected_pku`.
/// 3. `buf` contains the full declared `payload_len`.
/// 4. Every pipelined 16-byte `OpHeader` and 8-byte-padded body fits exactly
///    within `payload_len` with a recognized [`Opcode`].
pub fn validate_sxp9_frame(buf: &[u8], expected_pku: u32) -> Option<ValidatedFrame<'_>> {
    let header = FrameHeader::read_from(buf)?;
    if header.pku_domain != expected_pku {
        return None;
    }
    let payload_len = header.payload_len as usize;
    let total = FRAME_HEADER_LEN.checked_add(payload_len)?;
    if buf.len() < total {
        return None;
    }
    let payload = &buf[FRAME_HEADER_LEN..total];

    let mut cursor = 0usize;
    let mut seen = 0u16;
    while seen < header.op_count {
        let op_end = cursor.checked_add(OP_HEADER_LEN)?;
        if op_end > payload.len() {
            return None;
        }
        let op = OpHeader::read_from(&payload[cursor..op_end])?;
        cursor = op_end;
        let padded = align8(op.body_len as usize)?;
        let next = cursor.checked_add(padded)?;
        if next > payload.len() {
            return None;
        }
        cursor = next;
        seen += 1;
    }
    if cursor != payload.len() {
        return None;
    }

    Some(ValidatedFrame { header, payload })
}

/// Recognized X9 protocol URI schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X9Scheme {
    /// `x9://` primary X9 namespace URI.
    X9,
    /// `xp://` short X9 transport URI.
    Xp,
    /// `live://` real-time push telemetry/stream subscription URI.
    Live,
    /// `hash://blake3:` immutable content-addressed BLAKE3 digest URI.
    HashBlake3,
    /// `cap://` capability-scoped namespace reference (data only, never ambient authority).
    Cap,
}

/// Zero-copy parsed X9 URI. Bytes are presentation/routing data only, never capability authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X9Uri<'a> {
    pub scheme: X9Scheme,
    pub authority: &'a [u8],
    pub path: &'a [u8],
}

fn is_uri_byte(b: u8) -> bool {
    (0x21..=0x7E).contains(&b)
}

fn is_hex_byte(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

/// Parse an X9 URI recognizing `x9://`, `xp://`, `live://`, `hash://blake3:`, and `cap://`.
///
/// Pure zero-allocation slice parser. Rejects control characters, whitespace,
/// unknown schemes, empty authorities, and malformed BLAKE3 digests.
pub fn parse_x9_uri(uri: &[u8]) -> Option<X9Uri<'_>> {
    if uri.is_empty() || !uri.iter().all(|&b| is_uri_byte(b)) {
        return None;
    }

    let (scheme, rest) = if let Some(r) = uri.strip_prefix(b"x9://") {
        (X9Scheme::X9, r)
    } else if let Some(r) = uri.strip_prefix(b"xp://") {
        (X9Scheme::Xp, r)
    } else if let Some(r) = uri.strip_prefix(b"live://") {
        (X9Scheme::Live, r)
    } else if let Some(r) = uri.strip_prefix(b"hash://blake3:") {
        (X9Scheme::HashBlake3, r)
    } else if let Some(r) = uri.strip_prefix(b"cap://") {
        (X9Scheme::Cap, r)
    } else {
        return None;
    };

    if rest.is_empty() {
        return None;
    }

    let (authority, path) = match rest.iter().position(|&b| b == b'/') {
        Some(slash) => (&rest[..slash], &rest[slash..]),
        None => (rest, &[][..]),
    };

    if authority.is_empty() {
        return None;
    }

    if scheme == X9Scheme::HashBlake3
        && (authority.len() != 64 || !authority.iter().all(|&b| is_hex_byte(b)))
    {
        return None;
    }

    Some(X9Uri {
        scheme,
        authority,
        path,
    })
}

/// Semantic UI element kinds matching `sxp-ui`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiKind {
    StackV = 0x01,
    StackH = 0x02,
    Grid = 0x03,
    Text = 0x04,
    Metric = 0x05,
    Button = 0x06,
    Input = 0x07,
    Canvas3D = 0x08,
    StreamView = 0x09,
    Link = 0x0A,
    List = 0x0B,
    Image = 0x0C,
    Video = 0x0D,
    Audio = 0x0E,
    RichText = 0x0F,
    FileTree = 0x10,
    WasmApp = 0x11,
    PresenceBar = 0x12,
}

impl UiKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::StackV),
            0x02 => Some(Self::StackH),
            0x03 => Some(Self::Grid),
            0x04 => Some(Self::Text),
            0x05 => Some(Self::Metric),
            0x06 => Some(Self::Button),
            0x07 => Some(Self::Input),
            0x08 => Some(Self::Canvas3D),
            0x09 => Some(Self::StreamView),
            0x0A => Some(Self::Link),
            0x0B => Some(Self::List),
            0x0C => Some(Self::Image),
            0x0D => Some(Self::Video),
            0x0E => Some(Self::Audio),
            0x0F => Some(Self::RichText),
            0x10 => Some(Self::FileTree),
            0x11 => Some(Self::WasmApp),
            0x12 => Some(Self::PresenceBar),
            _ => None,
        }
    }
}

/// Style/layout hint flags on [`UiNode`].
pub mod style {
    pub const FILL: u8 = 0x01;
    pub const SCROLL: u8 = 0x02;
    pub const BORDER: u8 = 0x04;
    pub const MONO: u8 = 0x08;
    pub const ACCENT: u8 = 0x10;
}

/// 16-byte header at the start of a serialized `SXUI` document.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiTreeHeader {
    pub magic: u32,
    pub version: u8,
    pub _reserved: u8,
    pub root_index: u16,
    pub node_count: u32,
    pub string_table_len: u32,
}

const _: () = assert!(size_of::<UiTreeHeader>() == UI_HEADER_LEN);

/// 32-byte flat `SXUI` node record.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiNode {
    pub kind: u8,
    pub flags: u8,
    pub parent: u16,
    pub first_child: u16,
    pub next_sibling: u16,
    pub label_off: u32,
    pub label_len: u32,
    pub binding_off: u32,
    pub binding_len: u32,
    pub action_id: u32,
    pub _reserved: u32,
}

const _: () = assert!(size_of::<UiNode>() == UI_NODE_LEN);

/// Zero-copy validated reader for a binary `SXUI` document.
#[derive(Debug, Clone, Copy)]
pub struct UiTreeView<'a> {
    pub header: UiTreeHeader,
    node_bytes: &'a [u8],
    string_table: &'a [u8],
}

impl<'a> UiTreeView<'a> {
    pub fn parse(buf: &'a [u8]) -> Option<Self> {
        Self::parse_and_validate(buf).ok()
    }

    /// Zero-allocation `#![no_std]` validation of an `SXUI` scene graph.
    ///
    /// Checks magic, version, header bounds, `root_index < node_count` when
    /// `node_count > 0`, `UiKind` discriminants, UTF-8 string slices, and
    /// parent/child/sibling index bounds (`< node_count` or `NO_NODE`, non-self).
    pub fn parse_and_validate(buf: &'a [u8]) -> Result<Self, UiError> {
        if buf.len() < UI_HEADER_LEN {
            return Err(UiError::Truncated);
        }
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if magic != UI_MAGIC {
            return Err(UiError::BadMagic);
        }
        let version = buf[4];
        if version != UI_VERSION {
            return Err(UiError::UnsupportedVersion(version));
        }
        let root_index = u16::from_le_bytes([buf[6], buf[7]]);
        let node_count = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let string_table_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);

        let nodes_size = (node_count as usize)
            .checked_mul(UI_NODE_LEN)
            .ok_or(UiError::InvalidBounds)?;
        let strings_start = UI_HEADER_LEN
            .checked_add(nodes_size)
            .ok_or(UiError::InvalidBounds)?;
        let strings_end = strings_start
            .checked_add(string_table_len as usize)
            .ok_or(UiError::InvalidBounds)?;
        if buf.len() < strings_end {
            return Err(UiError::Truncated);
        }

        if node_count > 0 && (root_index as u32) >= node_count {
            return Err(UiError::InvalidIndex);
        }

        let header = UiTreeHeader {
            magic,
            version,
            _reserved: 0,
            root_index,
            node_count,
            string_table_len,
        };
        let view = Self {
            header,
            node_bytes: &buf[UI_HEADER_LEN..strings_start],
            string_table: &buf[strings_start..strings_end],
        };

        for i in 0..node_count as usize {
            let n = view.node_unchecked(i);
            if UiKind::from_u8(n.kind).is_none() {
                return Err(UiError::UnknownKind(n.kind));
            }
            for link in [n.parent, n.first_child, n.next_sibling] {
                if link != NO_NODE && ((link as u32) >= node_count || (link as usize) == i) {
                    return Err(UiError::InvalidIndex);
                }
            }
            if view.slice_str(n.label_off, n.label_len).is_none()
                || view.slice_str(n.binding_off, n.binding_len).is_none()
            {
                return Err(UiError::InvalidUtf8);
            }
        }

        Ok(view)
    }

    pub const fn node_count(&self) -> usize {
        self.header.node_count as usize
    }

    pub fn node(&self, index: usize) -> Option<UiNode> {
        if index >= self.node_count() {
            return None;
        }
        Some(self.node_unchecked(index))
    }

    fn node_unchecked(&self, index: usize) -> UiNode {
        let b = &self.node_bytes[index * UI_NODE_LEN..(index + 1) * UI_NODE_LEN];
        UiNode {
            kind: b[0],
            flags: b[1],
            parent: u16::from_le_bytes([b[2], b[3]]),
            first_child: u16::from_le_bytes([b[4], b[5]]),
            next_sibling: u16::from_le_bytes([b[6], b[7]]),
            label_off: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            label_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            binding_off: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            binding_len: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            action_id: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            _reserved: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        }
    }

    fn slice_str(&self, off: u32, len: u32) -> Option<&'a str> {
        let start = off as usize;
        let end = start.checked_add(len as usize)?;
        if end > self.string_table.len() {
            return None;
        }
        core::str::from_utf8(&self.string_table[start..end]).ok()
    }

    pub fn label(&self, node: &UiNode) -> &'a str {
        self.slice_str(node.label_off, node.label_len).unwrap_or("")
    }

    pub fn binding(&self, node: &UiNode) -> &'a str {
        self.slice_str(node.binding_off, node.binding_len)
            .unwrap_or("")
    }
}

const CONTAINER_PAD: i32 = 8;
const SIBLING_GAP: i32 = 8;
const CONTAINER_HEADER_H: i32 = 24;

/// Axis-aligned signed integer pixel rectangle in `sexdisplay` / GPU viewport coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const EMPTY: Self = Self {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };

    #[inline]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub const fn right(&self) -> i32 {
        self.x.saturating_add(self.w)
    }

    #[inline]
    pub const fn bottom(&self) -> i32 {
        self.y.saturating_add(self.h)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }

    #[inline]
    pub const fn area(&self) -> u64 {
        if self.w <= 0 || self.h <= 0 {
            0
        } else {
            (self.w as u64) * (self.h as u64)
        }
    }

    /// Translate this rectangle by signed `(dx, dy)`.
    #[inline]
    pub const fn offset(&self, dx: i32, dy: i32) -> Self {
        Self {
            x: self.x.saturating_add(dx),
            y: self.y.saturating_add(dy),
            w: self.w,
            h: self.h,
        }
    }

    /// Returns `true` if `self` and `other` have strictly overlapping interior areas.
    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.x < other.right()
            && self.right() > other.x
            && self.y < other.bottom()
            && self.bottom() > other.y
    }

    /// Compute the signed intersection of `self` and `other` (`EMPTY` if disjoint).
    #[inline]
    pub const fn intersect(&self, other: &Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let x0 = if self.x > other.x { self.x } else { other.x };
        let y0 = if self.y > other.y { self.y } else { other.y };
        let r0 = self.right();
        let r1 = other.right();
        let x1 = if r0 < r1 { r0 } else { r1 };
        let b0 = self.bottom();
        let b1 = other.bottom();
        let y1 = if b0 < b1 { b0 } else { b1 };
        if x1 <= x0 || y1 <= y0 {
            Self::EMPTY
        } else {
            Self {
                x: x0,
                y: y0,
                w: x1.saturating_sub(x0),
                h: y1.saturating_sub(y0),
            }
        }
    }

    /// Compute the tight bounding union of two rectangles.
    #[inline]
    pub const fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        let x0 = if self.x < other.x { self.x } else { other.x };
        let y0 = if self.y < other.y { self.y } else { other.y };
        let r0 = self.right();
        let r1 = other.right();
        let x1 = if r0 > r1 { r0 } else { r1 };
        let b0 = self.bottom();
        let b1 = other.bottom();
        let y1 = if b0 > b1 { b0 } else { b1 };
        Self {
            x: x0,
            y: y0,
            w: x1.saturating_sub(x0),
            h: y1.saturating_sub(y0),
        }
    }

    /// Returns `true` if `self` completely contains `other`.
    #[inline]
    pub const fn contains_rect(&self, other: &Self) -> bool {
        if other.is_empty() {
            return true;
        }
        if self.is_empty() {
            return false;
        }
        self.x <= other.x
            && self.y <= other.y
            && self.right() >= other.right()
            && self.bottom() >= other.bottom()
    }

    /// Returns `true` if `self` lies completely within `(0, 0, viewport_w, viewport_h)`.
    #[inline]
    pub const fn within_viewport(&self, viewport_w: i32, viewport_h: i32) -> bool {
        self.x >= 0
            && self.y >= 0
            && self.w > 0
            && self.h > 0
            && self.x.saturating_add(self.w) <= viewport_w
            && self.y.saturating_add(self.h) <= viewport_h
    }
}

/// Flat draw command emitted for SexOS `sexdisplay` / `Kaleidoscope` compositing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawCmd<'a> {
    Panel {
        rect: Rect,
        accent: bool,
    },
    Text {
        rect: Rect,
        text: &'a str,
        mono: bool,
    },
    Metric {
        rect: Rect,
        label: &'a str,
        binding: &'a str,
    },
    Button {
        rect: Rect,
        label: &'a str,
        binding: &'a str,
        action_id: u32,
    },
    Link {
        rect: Rect,
        label: &'a str,
        uri: &'a str,
    },
    WasmViewport {
        rect: Rect,
        label: &'a str,
        hash_uri: &'a str,
    },
    Canvas3D {
        rect: Rect,
        label: &'a str,
    },
}

impl<'a> DrawCmd<'a> {
    pub const fn rect(&self) -> Rect {
        match *self {
            Self::Panel { rect, .. }
            | Self::Text { rect, .. }
            | Self::Metric { rect, .. }
            | Self::Button { rect, .. }
            | Self::Link { rect, .. }
            | Self::WasmViewport { rect, .. }
            | Self::Canvas3D { rect, .. } => rect,
        }
    }
}

/// Fixed-capacity stack-allocated list of [`DrawCmd`]s (zero heap allocation).
pub struct DrawList<'a> {
    cmds: [Option<DrawCmd<'a>>; MAX_DRAW_CMDS],
    len: usize,
}

impl<'a> Default for DrawList<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> DrawList<'a> {
    pub const fn new() -> Self {
        Self {
            cmds: [None; MAX_DRAW_CMDS],
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, index: usize) -> Option<DrawCmd<'a>> {
        if index < self.len {
            self.cmds[index]
        } else {
            None
        }
    }

    fn push(&mut self, cmd: DrawCmd<'a>) {
        if self.len < MAX_DRAW_CMDS {
            self.cmds[self.len] = Some(cmd);
            self.len += 1;
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = DrawCmd<'a>> + '_ {
        self.cmds[..self.len].iter().filter_map(|&c| c)
    }
}

/// Perform deterministic, zero-allocation box layout over a flat `SXUI` [`UiTreeView`]
/// into a fixed-capacity [`DrawList`] strictly bounded within `(viewport_w, viewport_h)`.
pub fn layout_sxui_bounded<'a>(
    tree: &'a UiTreeView<'a>,
    viewport_w: i32,
    viewport_h: i32,
) -> DrawList<'a> {
    let mut cmds = DrawList::new();
    let count = tree.node_count();
    if count == 0 || viewport_w <= 0 || viewport_h <= 0 {
        return cmds;
    }
    let root_idx = tree.header.root_index as usize;
    if root_idx >= count || root_idx >= MAX_LAYOUT_NODES {
        return cmds;
    }

    let mut visited = [false; MAX_LAYOUT_NODES];
    let limit = count.min(MAX_LAYOUT_NODES);
    let root_rect = Rect {
        x: 0,
        y: 0,
        w: viewport_w,
        h: viewport_h,
    };
    layout_node(tree, root_idx, root_rect, &mut visited[..limit], &mut cmds);
    cmds
}

fn layout_node<'a>(
    tree: &'a UiTreeView<'a>,
    node_idx: usize,
    rect: Rect,
    visited: &mut [bool],
    cmds: &mut DrawList<'a>,
) {
    if rect.w <= 0 || rect.h <= 0 || node_idx >= visited.len() || visited[node_idx] {
        return;
    }
    visited[node_idx] = true;

    let Some(node) = tree.node(node_idx) else {
        return;
    };
    let Some(kind) = UiKind::from_u8(node.kind) else {
        return;
    };

    let label = tree.label(&node);
    let binding = tree.binding(&node);
    let accent = (node.flags & style::ACCENT) != 0;
    let bordered = (node.flags & style::BORDER) != 0;
    let mono = (node.flags & style::MONO) != 0;

    match kind {
        UiKind::StackV | UiKind::StackH | UiKind::Grid | UiKind::List => {
            if bordered || accent {
                cmds.push(DrawCmd::Panel { rect, accent });
            }

            let pad = if (bordered || accent)
                && rect.w > CONTAINER_PAD * 2
                && rect.h > CONTAINER_PAD * 2
            {
                CONTAINER_PAD
            } else {
                0
            };
            let mut inner = Rect {
                x: rect.x + pad,
                y: rect.y + pad,
                w: rect.w - pad * 2,
                h: rect.h - pad * 2,
            };

            let mut children = [0usize; MAX_LAYOUT_NODES];
            let mut child_count = 0usize;
            let mut cur = node.first_child;
            let mut guard = 0usize;
            while cur != NO_NODE && guard < visited.len() && child_count < MAX_LAYOUT_NODES {
                let idx = cur as usize;
                if idx >= visited.len() || visited[idx] {
                    break;
                }
                children[child_count] = idx;
                child_count += 1;
                cur = match tree.node(idx) {
                    Some(n) => n.next_sibling,
                    None => NO_NODE,
                };
                guard += 1;
            }

            if !label.is_empty() {
                if child_count == 0 {
                    cmds.push(DrawCmd::Text {
                        rect: inner,
                        text: label,
                        mono,
                    });
                    return;
                }
                let header_gap = if inner.h > CONTAINER_HEADER_H + SIBLING_GAP + 4 {
                    SIBLING_GAP
                } else {
                    0
                };
                if inner.h > CONTAINER_HEADER_H + header_gap {
                    cmds.push(DrawCmd::Text {
                        rect: Rect {
                            x: inner.x,
                            y: inner.y,
                            w: inner.w,
                            h: CONTAINER_HEADER_H,
                        },
                        text: label,
                        mono,
                    });
                    inner.y += CONTAINER_HEADER_H + header_gap;
                    inner.h -= CONTAINER_HEADER_H + header_gap;
                }
            }

            if child_count == 0 || inner.w <= 0 || inner.h <= 0 {
                return;
            }

            let kids = &children[..child_count];
            match kind {
                UiKind::StackV | UiKind::List => layout_stack_v(tree, kids, inner, visited, cmds),
                UiKind::StackH => layout_stack_h(tree, kids, inner, visited, cmds),
                UiKind::Grid => layout_grid(tree, kids, inner, visited, cmds),
                _ => {}
            }
        }
        UiKind::Text => cmds.push(DrawCmd::Text {
            rect,
            text: label,
            mono,
        }),
        UiKind::Metric => cmds.push(DrawCmd::Metric {
            rect,
            label,
            binding,
        }),
        UiKind::Button => cmds.push(DrawCmd::Button {
            rect,
            label,
            binding,
            action_id: node.action_id,
        }),
        UiKind::Link => cmds.push(DrawCmd::Link {
            rect,
            label,
            uri: binding,
        }),
        UiKind::WasmApp => cmds.push(DrawCmd::WasmViewport {
            rect,
            label,
            hash_uri: binding,
        }),
        UiKind::Canvas3D => cmds.push(DrawCmd::Canvas3D { rect, label }),
        UiKind::Input
        | UiKind::StreamView
        | UiKind::Image
        | UiKind::Video
        | UiKind::Audio
        | UiKind::RichText
        | UiKind::FileTree
        | UiKind::PresenceBar => {
            if !binding.is_empty() {
                cmds.push(DrawCmd::Metric {
                    rect,
                    label,
                    binding,
                });
            } else {
                cmds.push(DrawCmd::Text {
                    rect,
                    text: label,
                    mono,
                });
            }
        }
    }
}

fn node_weight(tree: &UiTreeView<'_>, idx: usize) -> i64 {
    let Some(node) = tree.node(idx) else {
        return 1;
    };
    let fill_bonus = if (node.flags & style::FILL) != 0 { 1 } else { 0 };
    let base = match UiKind::from_u8(node.kind) {
        Some(UiKind::WasmApp | UiKind::Canvas3D) => 3,
        Some(UiKind::Grid | UiKind::StackV | UiKind::StackH | UiKind::List) => 2,
        _ => 1,
    };
    base + fill_bonus
}

fn layout_stack_v<'a>(
    tree: &'a UiTreeView<'a>,
    children: &[usize],
    inner: Rect,
    visited: &mut [bool],
    cmds: &mut DrawList<'a>,
) {
    let n = children.len();
    let gap = if n > 1 && inner.h > (n as i32 - 1) * SIBLING_GAP + n as i32 {
        SIBLING_GAP
    } else {
        0
    };
    let total_gap = gap * (n as i32 - 1);
    let avail_h = (inner.h - total_gap).max(0);
    let mut total_weight = 0i64;
    for &c in children {
        total_weight += node_weight(tree, c);
    }
    let total_weight = total_weight.max(1);

    let bottom = inner.y + inner.h;
    let mut cur_y = inner.y;
    for (i, &child_idx) in children.iter().enumerate() {
        let remaining_slots = (n - 1 - i) as i32;
        let h = if i + 1 == n {
            (bottom - cur_y).max(0)
        } else {
            let w = node_weight(tree, child_idx);
            let raw = ((avail_h as i64 * w) / total_weight) as i32;
            let max_allowed = (bottom - cur_y - remaining_slots * (1 + gap)).max(0);
            raw.clamp(if max_allowed > 0 { 1 } else { 0 }, max_allowed)
        };
        let child_rect = Rect {
            x: inner.x,
            y: cur_y,
            w: inner.w,
            h,
        };
        layout_node(tree, child_idx, child_rect, visited, cmds);
        cur_y = cur_y.saturating_add(h).saturating_add(gap);
    }
}

fn layout_stack_h<'a>(
    tree: &'a UiTreeView<'a>,
    children: &[usize],
    inner: Rect,
    visited: &mut [bool],
    cmds: &mut DrawList<'a>,
) {
    let n = children.len();
    let gap = if n > 1 && inner.w > (n as i32 - 1) * SIBLING_GAP + n as i32 {
        SIBLING_GAP
    } else {
        0
    };
    let total_gap = gap * (n as i32 - 1);
    let avail_w = (inner.w - total_gap).max(0);
    let mut total_weight = 0i64;
    for &c in children {
        total_weight += node_weight(tree, c);
    }
    let total_weight = total_weight.max(1);

    let right = inner.x + inner.w;
    let mut cur_x = inner.x;
    for (i, &child_idx) in children.iter().enumerate() {
        let remaining_slots = (n - 1 - i) as i32;
        let w = if i + 1 == n {
            (right - cur_x).max(0)
        } else {
            let weight = node_weight(tree, child_idx);
            let raw = ((avail_w as i64 * weight) / total_weight) as i32;
            let max_allowed = (right - cur_x - remaining_slots * (1 + gap)).max(0);
            raw.clamp(if max_allowed > 0 { 1 } else { 0 }, max_allowed)
        };
        let child_rect = Rect {
            x: cur_x,
            y: inner.y,
            w,
            h: inner.h,
        };
        layout_node(tree, child_idx, child_rect, visited, cmds);
        cur_x = cur_x.saturating_add(w).saturating_add(gap);
    }
}

fn isqrt_ceil(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let mut k = 1usize;
    while k.saturating_mul(k) < n {
        k += 1;
    }
    k
}

fn layout_grid<'a>(
    tree: &'a UiTreeView<'a>,
    children: &[usize],
    inner: Rect,
    visited: &mut [bool],
    cmds: &mut DrawList<'a>,
) {
    let n = children.len();
    let cols = if n <= 2 { n } else { isqrt_ceil(n).min(n) };
    let rows = (n + cols - 1) / cols;

    let gap_x = if cols > 1 && inner.w > (cols as i32 - 1) * SIBLING_GAP + cols as i32 {
        SIBLING_GAP
    } else {
        0
    };
    let gap_y = if rows > 1 && inner.h > (rows as i32 - 1) * SIBLING_GAP + rows as i32 {
        SIBLING_GAP
    } else {
        0
    };

    let cell_w = (inner.w - gap_x * (cols as i32 - 1)) / cols as i32;
    let cell_h = (inner.h - gap_y * (rows as i32 - 1)) / rows as i32;
    if cell_w <= 0 || cell_h <= 0 {
        return;
    }

    for (idx, &child_idx) in children.iter().enumerate() {
        let r = (idx / cols) as i32;
        let c = (idx % cols) as i32;
        let cx = inner.x + c * (cell_w + gap_x);
        let cy = inner.y + r * (cell_h + gap_y);
        let child_rect = Rect {
            x: cx,
            y: cy,
            w: cell_w,
            h: cell_h,
        };
        layout_node(tree, child_idx, child_rect, visited, cmds);
    }
}

// ============================================================================
// Packed `sex-scene-gpu`-Compatible GPU Draw Commands & Dirty-Rect Tracking
// (Pure `#![no_std]`, zero heap allocation, zero DOM/CSS overhead)
// ============================================================================

/// Capability-shared GPU VRAM / DMA-BUF / NVDEC / Vulkan surface handle
/// matching `sex_scene_gpu::GpuCapHandle` bit-for-bit.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuCapHandle(pub u64);

impl GpuCapHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn from_parts(cap_id: u64, generation: u16) -> Self {
        Self((cap_id & 0x0000_FFFF_FFFF_FFFF) | ((generation as u64) << 48))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn capability_id(self) -> u64 {
        self.0 & 0x0000_FFFF_FFFF_FFFF
    }

    #[inline]
    pub const fn generation(self) -> u16 {
        (self.0 >> 48) as u16
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn to_u32_pair(self) -> (u32, u32) {
        (self.0 as u32, (self.0 >> 32) as u32)
    }

    #[inline]
    pub const fn from_u32_pair(lo: u32, hi: u32) -> Self {
        Self((lo as u64) | ((hi as u64) << 32))
    }
}

/// Packed RGBA8888 color matching `sex_scene_gpu::Rgba8` (`r | g<<8 | b<<16 | a<<24`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuRgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl GpuRgba8 {
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);
    pub const BLACK: Self = Self::new(0, 0, 0, 255);
    pub const WHITE: Self = Self::new(255, 255, 255, 255);

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    #[inline]
    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        (self.r as u32)
            | ((self.g as u32) << 8)
            | ((self.b as u32) << 16)
            | ((self.a as u32) << 24)
    }

    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        Self {
            r: (v & 0xFF) as u8,
            g: ((v >> 8) & 0xFF) as u8,
            b: ((v >> 16) & 0xFF) as u8,
            a: ((v >> 24) & 0xFF) as u8,
        }
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.a == 255
    }

    #[inline]
    pub const fn is_transparent(self) -> bool {
        self.a == 0
    }
}

/// External surface pixel format matching `sex_scene_gpu::PixelFormat`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuPixelFormat {
    Rgba8Unorm = 0,
    Bgra8Unorm = 1,
    Rgba8Srgb = 2,
    A2B10G10R10Unorm = 3,
    Nv12 = 4,
    P010 = 5,
    Rgba16Float = 6,
}

impl GpuPixelFormat {
    #[inline]
    pub const fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Rgba8Unorm,
            1 => Self::Bgra8Unorm,
            2 => Self::Rgba8Srgb,
            3 => Self::A2B10G10R10Unorm,
            4 => Self::Nv12,
            5 => Self::P010,
            6 => Self::Rgba16Float,
            _ => Self::Rgba8Unorm,
        }
    }
}

/// GPU scene primitive opcode matching `sex_scene_gpu::SceneOpKind` discriminants 1:1.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuSceneOpKind {
    SolidRect = 0,
    RoundedRect = 1,
    LinearGradient = 2,
    MsdfGlyphRun = 3,
    DropShadow = 4,
    BackdropBlur = 5,
    VideoSurfaceRef = 6,
    Viewport3dRef = 7,
    ClipPush = 8,
    ClipPop = 9,
}

impl GpuSceneOpKind {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::SolidRect),
            1 => Some(Self::RoundedRect),
            2 => Some(Self::LinearGradient),
            3 => Some(Self::MsdfGlyphRun),
            4 => Some(Self::DropShadow),
            5 => Some(Self::BackdropBlur),
            6 => Some(Self::VideoSurfaceRef),
            7 => Some(Self::Viewport3dRef),
            8 => Some(Self::ClipPush),
            9 => Some(Self::ClipPop),
            _ => None,
        }
    }
}

/// Compact 32-byte GPU-aligned scene primitive ABI-identical to `sex_scene_gpu::SceneOp`.
///
/// Layout (32 bytes, 32-byte aligned, `[u32; 8]` SSBO stride):
/// - Word 0: `opcode: u16` | `flags: u16`
/// - Word 1: `x: i16` (signed) | `y: i16` (signed)
/// - Word 2: `w: u16` | `h: u16`
/// - Words 3..8: `payload: [u32; 5]`
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSceneOp {
    pub opcode: u16,
    pub flags: u16,
    pub x: i16,
    pub y: i16,
    pub w: u16,
    pub h: u16,
    pub payload: [u32; 5],
}

const _: () = assert!(size_of::<GpuSceneOp>() == GPU_SCENE_OP_SIZE);
const _: () = assert!(align_of::<GpuSceneOp>() == GPU_SCENE_OP_SIZE);

impl GpuSceneOp {
    pub const EMPTY: Self = Self {
        opcode: 0,
        flags: 0,
        x: 0,
        y: 0,
        w: 0,
        h: 0,
        payload: [0; 5],
    };

    /// Construct a `SolidRect` primitive (signed `x, y`, RGBA8 alpha-aware `OP_FLAG_OPAQUE`).
    #[inline]
    pub const fn solid_rect(x: i16, y: i16, w: u16, h: u16, color: GpuRgba8) -> Self {
        let flags = if color.is_opaque() {
            GPU_OP_FLAG_OPAQUE
        } else {
            0
        };
        Self {
            opcode: GpuSceneOpKind::SolidRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), 0, 0, 0, 0],
        }
    }

    /// Construct a `RoundedRect` primitive with corner radius in pixels.
    #[inline]
    pub const fn rounded_rect(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: GpuRgba8,
        corner_radius: f32,
    ) -> Self {
        let mut flags = GPU_OP_FLAG_ANTIALIASED;
        if color.is_opaque() {
            flags |= GPU_OP_FLAG_OPAQUE;
        }
        Self {
            opcode: GpuSceneOpKind::RoundedRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), corner_radius.to_bits(), 0, 0, 0],
        }
    }

    /// Construct a `RoundedRect` with an explicit border stroke and alpha-aware opacity flag.
    #[inline]
    pub const fn rounded_rect_bordered(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: GpuRgba8,
        corner_radius: f32,
        border_color: GpuRgba8,
        border_width: f32,
    ) -> Self {
        let mut flags = GPU_OP_FLAG_ANTIALIASED;
        if color.is_opaque() {
            flags |= GPU_OP_FLAG_OPAQUE;
        }
        Self {
            opcode: GpuSceneOpKind::RoundedRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                corner_radius.to_bits(),
                border_color.to_u32(),
                border_width.to_bits(),
                0,
            ],
        }
    }

    /// Construct a `LinearGradient` primitive along `(dir_x, dir_y)`.
    #[inline]
    pub const fn linear_gradient(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        start_color: GpuRgba8,
        end_color: GpuRgba8,
        dir_x: f32,
        dir_y: f32,
    ) -> Self {
        let flags = if start_color.is_opaque() && end_color.is_opaque() {
            GPU_OP_FLAG_OPAQUE
        } else {
            0
        };
        Self {
            opcode: GpuSceneOpKind::LinearGradient as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                start_color.to_u32(),
                end_color.to_u32(),
                dir_x.to_bits(),
                dir_y.to_bits(),
                0,
            ],
        }
    }

    /// Construct an `MsdfGlyphRun` referencing a capability-shared MSDF font atlas in VRAM.
    #[inline]
    pub const fn msdf_glyph_run(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: GpuRgba8,
        atlas_cap: GpuCapHandle,
        glyph_offset: u32,
        glyph_count: u16,
        px_range_q8: u16,
    ) -> Self {
        let (cap_lo, cap_hi) = atlas_cap.to_u32_pair();
        Self {
            opcode: GpuSceneOpKind::MsdfGlyphRun as u16,
            flags: GPU_OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                cap_lo,
                cap_hi,
                glyph_offset,
                (glyph_count as u32) | ((px_range_q8 as u32) << 16),
            ],
        }
    }

    /// Construct a zero-copy `VideoSurfaceRef` referencing a VRAM decoded surface.
    #[inline]
    pub const fn video_surface_ref(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        nvdec_cap: GpuCapHandle,
        src_w: u16,
        src_h: u16,
        format: GpuPixelFormat,
        corner_radius: f32,
    ) -> Self {
        let (cap_lo, cap_hi) = nvdec_cap.to_u32_pair();
        let packed_dims = (src_w as u32) | ((src_h as u32) << 16);
        Self {
            opcode: GpuSceneOpKind::VideoSurfaceRef as u16,
            flags: GPU_OP_FLAG_OPAQUE,
            x,
            y,
            w,
            h,
            payload: [
                cap_lo,
                cap_hi,
                packed_dims,
                format as u16 as u32,
                corner_radius.to_bits(),
            ],
        }
    }

    /// Construct a zero-copy `Viewport3dRef` referencing a 3D / WebGPU / WASM render target.
    #[inline]
    pub const fn viewport_3d_ref(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        vk_cap: GpuCapHandle,
        src_w: u16,
        src_h: u16,
        format: GpuPixelFormat,
        opaque: bool,
        corner_radius: f32,
    ) -> Self {
        let (cap_lo, cap_hi) = vk_cap.to_u32_pair();
        let packed_dims = (src_w as u32) | ((src_h as u32) << 16);
        let flags = if opaque { GPU_OP_FLAG_OPAQUE } else { 0 };
        Self {
            opcode: GpuSceneOpKind::Viewport3dRef as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                cap_lo,
                cap_hi,
                packed_dims,
                format as u16 as u32,
                corner_radius.to_bits(),
            ],
        }
    }

    /// Construct a `ClipPush` op defining a rectangular (optionally rounded) clip region.
    #[inline]
    pub const fn clip_push(x: i16, y: i16, w: u16, h: u16, corner_radius: f32) -> Self {
        Self {
            opcode: GpuSceneOpKind::ClipPush as u16,
            flags: 0,
            x,
            y,
            w,
            h,
            payload: [corner_radius.to_bits(), 0, 0, 0, 0],
        }
    }

    /// Construct a `ClipPop` op restoring the previous clip region.
    #[inline]
    pub const fn clip_pop() -> Self {
        Self {
            opcode: GpuSceneOpKind::ClipPop as u16,
            flags: 0,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            payload: [0; 5],
        }
    }

    #[inline]
    pub const fn kind(&self) -> Option<GpuSceneOpKind> {
        GpuSceneOpKind::from_u16(self.opcode)
    }

    #[inline]
    pub const fn is_opaque(&self) -> bool {
        (self.flags & GPU_OP_FLAG_OPAQUE) != 0
    }

    #[inline]
    pub const fn primary_color(&self) -> GpuRgba8 {
        GpuRgba8::from_u32(self.payload[0])
    }

    #[inline]
    pub const fn bounds_rect(&self) -> Rect {
        Rect {
            x: self.x as i32,
            y: self.y as i32,
            w: self.w as i32,
            h: self.h as i32,
        }
    }

    #[inline]
    pub const fn gpu_cap_handle(&self) -> Option<GpuCapHandle> {
        match self.kind() {
            Some(GpuSceneOpKind::VideoSurfaceRef) | Some(GpuSceneOpKind::Viewport3dRef) => {
                Some(GpuCapHandle::from_u32_pair(self.payload[0], self.payload[1]))
            }
            Some(GpuSceneOpKind::MsdfGlyphRun) => {
                Some(GpuCapHandle::from_u32_pair(self.payload[1], self.payload[2]))
            }
            _ => None,
        }
    }

    /// Translate by signed `(dx, dy)` (clamping to `i16::MIN..=i16::MAX`), preserving `ClipPop`.
    #[inline]
    pub fn translated(mut self, dx: i32, dy: i32) -> Self {
        if self.kind() != Some(GpuSceneOpKind::ClipPop) {
            let nx = (self.x as i32).saturating_add(dx);
            let ny = (self.y as i32).saturating_add(dy);
            self.x = nx.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            self.y = ny.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        self
    }

    /// Pack into 8 little-endian `u32` GPU SSBO words matching `sex_scene_gpu::SceneOp::to_words`.
    #[inline]
    pub const fn to_words(&self) -> [u32; 8] {
        [
            (self.opcode as u32) | ((self.flags as u32) << 16),
            (self.x as u16 as u32) | ((self.y as u16 as u32) << 16),
            (self.w as u32) | ((self.h as u32) << 16),
            self.payload[0],
            self.payload[1],
            self.payload[2],
            self.payload[3],
            self.payload[4],
        ]
    }

    /// Unpack from 8 little-endian `u32` GPU SSBO words, validating the opcode discriminant.
    #[inline]
    pub const fn from_words(words: [u32; 8]) -> Option<Self> {
        let opcode = (words[0] & 0xFFFF) as u16;
        if GpuSceneOpKind::from_u16(opcode).is_none() {
            return None;
        }
        Some(Self {
            opcode,
            flags: ((words[0] >> 16) & 0xFFFF) as u16,
            x: (words[1] & 0xFFFF) as u16 as i16,
            y: ((words[1] >> 16) & 0xFFFF) as u16 as i16,
            w: (words[2] & 0xFFFF) as u16,
            h: ((words[2] >> 16) & 0xFFFF) as u16,
            payload: [words[3], words[4], words[5], words[6], words[7]],
        })
    }
}

/// 64-byte GPU-aligned scene buffer header ABI-identical to `sex_scene_gpu::AppSceneHeader`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSceneHeader {
    pub app_id: u32,
    pub window_id: u32,
    pub vram_cap: GpuCapHandle,
    pub generation: u64,
    pub window_x: i32,
    pub window_y: i32,
    pub window_w: u32,
    pub window_h: u32,
    pub scroll_x: i32,
    pub scroll_y: i32,
    pub op_count: u32,
    pub capacity_ops: u32,
    pub _reserved: [u32; 2],
}

const _: () = assert!(size_of::<GpuSceneHeader>() == GPU_SCENE_HEADER_SIZE);
const _: () = assert!(align_of::<GpuSceneHeader>() == GPU_SCENE_OP_SIZE);

/// Viewport clipping strategy for [`emit_gpu_scene_from_draw_list`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportClipMode {
    /// Clip primitive coordinates directly against the viewport rectangle and cull offscreen ops.
    ClipGeometry,
    /// Wrap visible ops in hardware `ClipPush`/`ClipPop` while preserving signed scrolled coords
    /// (still culling completely offscreen ops before emission).
    HardwareClipRect,
}

/// Zero-allocation color & corner-radius palette for direct `SXUI -> GpuSceneOp` lowering
/// (zero DOM/CSS cascade overhead).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuThemePalette {
    pub panel_bg: GpuRgba8,
    pub panel_accent_bg: GpuRgba8,
    pub panel_border: GpuRgba8,
    pub metric_card_bg: GpuRgba8,
    pub button_bg: GpuRgba8,
    pub button_border: GpuRgba8,
    pub text_fg: GpuRgba8,
    pub mono_fg: GpuRgba8,
    pub link_fg: GpuRgba8,
    pub panel_radius_px: f32,
    pub button_radius_px: f32,
}

impl GpuThemePalette {
    /// Default SexOS dark high-contrast palette with translucent accent/metric surfaces.
    pub const SEXOS_DARK: Self = Self {
        panel_bg: GpuRgba8::new(22, 26, 34, 255),
        panel_accent_bg: GpuRgba8::new(36, 52, 78, 224),
        panel_border: GpuRgba8::new(72, 92, 124, 255),
        metric_card_bg: GpuRgba8::new(30, 36, 48, 232),
        button_bg: GpuRgba8::new(56, 130, 246, 255),
        button_border: GpuRgba8::new(147, 197, 253, 255),
        text_fg: GpuRgba8::new(240, 244, 248, 255),
        mono_fg: GpuRgba8::new(160, 232, 196, 255),
        link_fg: GpuRgba8::new(96, 180, 255, 255),
        panel_radius_px: 8.0,
        button_radius_px: 6.0,
    };
}

/// Configuration for direct `SXUI -> GpuSceneDrawList` emission.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSceneEmitConfig {
    pub app_id: u32,
    pub window_id: u32,
    pub vram_cap: GpuCapHandle,
    pub glyph_atlas_cap: GpuCapHandle,
    pub viewport_3d_cap: GpuCapHandle,
    pub viewport: Rect,
    pub scroll_x: i32,
    pub scroll_y: i32,
    pub clip_mode: ViewportClipMode,
    pub palette: GpuThemePalette,
}

impl GpuSceneEmitConfig {
    pub const fn new(window_id: u32, viewport_w: i32, viewport_h: i32) -> Self {
        Self {
            app_id: KALEIDOSCOPE_ORGAN_APP_ID,
            window_id,
            vram_cap: GpuCapHandle::NULL,
            glyph_atlas_cap: GpuCapHandle::NULL,
            viewport_3d_cap: GpuCapHandle::NULL,
            viewport: Rect::new(0, 0, viewport_w, viewport_h),
            scroll_x: 0,
            scroll_y: 0,
            clip_mode: ViewportClipMode::ClipGeometry,
            palette: GpuThemePalette::SEXOS_DARK,
        }
    }
}

#[inline]
fn should_coalesce_dirty(a: Rect, b: Rect) -> bool {
    if a.overlaps(&b) {
        return true;
    }
    if a.x == b.x && a.w == b.w && (a.bottom() == b.y || b.bottom() == a.y) {
        return true;
    }
    if a.y == b.y && a.h == b.h && (a.right() == b.x || b.right() == a.x) {
        return true;
    }
    false
}

/// Zero-allocation dirty-rectangle tracker matching `sex_scene_gpu::DirtyRectTracker`
/// (up to [`MAX_GPU_DIRTY_RECTS`] coalesced rects with automatic overflow to full damage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDirtyRectTracker {
    bounds: Rect,
    rects: [Rect; MAX_GPU_DIRTY_RECTS],
    count: u8,
    full_damage: bool,
    coalesced_merges: u32,
    overflow_count: u32,
}

impl GpuDirtyRectTracker {
    #[inline]
    pub const fn new(bounds: Rect) -> Self {
        Self {
            bounds,
            rects: [Rect::EMPTY; MAX_GPU_DIRTY_RECTS],
            count: 0,
            full_damage: false,
            coalesced_merges: 0,
            overflow_count: 0,
        }
    }

    #[inline]
    pub const fn bounds(&self) -> Rect {
        self.bounds
    }

    #[inline]
    pub fn reset_bounds(&mut self, bounds: Rect) {
        self.bounds = bounds;
        self.mark_full_damage();
    }

    #[inline]
    pub fn mark_full_damage(&mut self) {
        self.full_damage = true;
        self.count = 0;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.full_damage = false;
        self.count = 0;
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        !self.full_damage && self.count == 0
    }

    #[inline]
    pub const fn is_full_damage(&self) -> bool {
        self.full_damage
    }

    #[inline]
    pub const fn count(&self) -> usize {
        self.count as usize
    }

    #[inline]
    pub fn rects(&self) -> &[Rect] {
        &self.rects[..(self.count as usize).min(MAX_GPU_DIRTY_RECTS)]
    }

    #[inline]
    pub const fn coalesced_merges(&self) -> u32 {
        self.coalesced_merges
    }

    #[inline]
    pub const fn overflow_count(&self) -> u32 {
        self.overflow_count
    }

    /// Record a dirty rectangle, clipping to viewport bounds, coalescing overlapping/adjacent
    /// rectangles transitively, and promoting to full damage on overflow.
    pub fn add_rect(&mut self, rect: Rect) {
        if self.full_damage {
            return;
        }
        let mut candidate = rect.intersect(&self.bounds);
        if candidate.is_empty() {
            return;
        }
        if candidate.contains_rect(&self.bounds) {
            self.mark_full_damage();
            return;
        }

        let mut i = 0usize;
        while i < self.count as usize {
            if self.rects[i].contains_rect(&candidate) {
                return;
            }
            i += 1;
        }

        loop {
            let mut merged_any = false;
            let mut idx = 0usize;
            while idx < self.count as usize {
                let existing = self.rects[idx];
                if should_coalesce_dirty(candidate, existing) {
                    candidate = candidate.union(&existing);
                    self.count -= 1;
                    let last = self.count as usize;
                    if idx < last {
                        self.rects[idx] = self.rects[last];
                    }
                    self.rects[last] = Rect::EMPTY;
                    self.coalesced_merges = self.coalesced_merges.saturating_add(1);
                    merged_any = true;
                } else {
                    idx += 1;
                }
            }
            if !merged_any {
                break;
            }
        }

        if candidate.contains_rect(&self.bounds) {
            self.mark_full_damage();
            return;
        }

        if (self.count as usize) < MAX_GPU_DIRTY_RECTS {
            self.rects[self.count as usize] = candidate;
            self.count += 1;
        } else {
            self.overflow_count = self.overflow_count.saturating_add(1);
            self.mark_full_damage();
        }
    }

    /// Tight bounding rectangle enclosing all dirty regions (`EMPTY` if clean).
    pub fn bounding_rect(&self) -> Rect {
        if self.full_damage {
            return self.bounds;
        }
        let mut bbox = Rect::EMPTY;
        for &r in self.rects() {
            bbox = bbox.union(&r);
        }
        bbox
    }

    /// Total damaged pixels clamped to `bounds.area()`.
    pub fn damaged_pixels(&self) -> u64 {
        let total = self.bounds.area();
        if self.full_damage {
            return total;
        }
        let mut px = 0u64;
        for &r in self.rects() {
            px = px.saturating_add(r.area());
        }
        if px > total {
            total
        } else {
            px
        }
    }
}

/// Zero-allocation stack-allocated `sex-scene-gpu` retained scene command list.
#[derive(Clone, Copy, Debug)]
pub struct GpuSceneDrawList {
    pub header: GpuSceneHeader,
    ops: [GpuSceneOp; MAX_GPU_SCENE_OPS],
    len: usize,
    pub culled_ops: u32,
    pub dirty: GpuDirtyRectTracker,
}

impl GpuSceneDrawList {
    /// Construct an empty GPU scene list bound to `config`.
    pub const fn new(config: &GpuSceneEmitConfig) -> Self {
        let w = if config.viewport.w > 0 {
            config.viewport.w as u32
        } else {
            0
        };
        let h = if config.viewport.h > 0 {
            config.viewport.h as u32
        } else {
            0
        };
        Self {
            header: GpuSceneHeader {
                app_id: config.app_id,
                window_id: config.window_id,
                vram_cap: config.vram_cap,
                generation: 1,
                window_x: config.viewport.x,
                window_y: config.viewport.y,
                window_w: w,
                window_h: h,
                scroll_x: config.scroll_x,
                scroll_y: config.scroll_y,
                op_count: 0,
                capacity_ops: MAX_GPU_SCENE_OPS as u32,
                _reserved: [0; 2],
            },
            ops: [GpuSceneOp::EMPTY; MAX_GPU_SCENE_OPS],
            len: 0,
            culled_ops: 0,
            dirty: GpuDirtyRectTracker::new(config.viewport),
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn ops(&self) -> &[GpuSceneOp] {
        &self.ops[..self.len]
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.culled_ops = 0;
        self.header.op_count = 0;
        self.header.generation = self.header.generation.wrapping_add(1);
    }

    /// Push a single packed [`GpuSceneOp`], updating `header.op_count` and dirty bounds.
    pub fn push_op(&mut self, op: GpuSceneOp) -> Result<usize, UiError> {
        if self.len >= MAX_GPU_SCENE_OPS {
            return Err(UiError::GpuSceneFull);
        }
        let idx = self.len;
        self.ops[idx] = op;
        self.len += 1;
        self.header.op_count = self.len as u32;
        if !matches!(
            op.kind(),
            Some(GpuSceneOpKind::ClipPush) | Some(GpuSceneOpKind::ClipPop)
        ) {
            self.dirty.add_rect(op.bounds_rect());
        }
        Ok(idx)
    }

    /// Pack all emitted [`GpuSceneOp`]s into a flat `[u32]` GPU SSBO word buffer (`8 * op_count`).
    /// Returns the number of `u32` words written.
    pub fn pack_words(&self, dst: &mut [u32]) -> usize {
        let mut cursor = 0usize;
        for op in self.ops() {
            if cursor + 8 > dst.len() {
                break;
            }
            let words = op.to_words();
            dst[cursor..cursor + 8].copy_from_slice(&words);
            cursor += 8;
        }
        cursor
    }

    /// Compute minimal dirty rectangles between `prev` and `self` (zero-allocation diff).
    ///
    /// If viewport bounds or scroll offsets changed, promotes to full damage.
    /// Otherwise records only rectangles whose corresponding ops were added, removed,
    /// or mutated — yielding zero dirty rects for identical consecutive frames.
    pub fn compute_dirty_since(&self, prev: &Self) -> GpuDirtyRectTracker {
        let viewport = Rect::new(
            self.header.window_x,
            self.header.window_y,
            self.header.window_w as i32,
            self.header.window_h as i32,
        );
        let mut tracker = GpuDirtyRectTracker::new(viewport);

        if prev.header.window_x != self.header.window_x
            || prev.header.window_y != self.header.window_y
            || prev.header.window_w != self.header.window_w
            || prev.header.window_h != self.header.window_h
            || prev.header.scroll_x != self.header.scroll_x
            || prev.header.scroll_y != self.header.scroll_y
        {
            tracker.mark_full_damage();
            return tracker;
        }

        let max_len = if prev.len > self.len {
            prev.len
        } else {
            self.len
        };
        let mut i = 0usize;
        while i < max_len {
            let old_op = if i < prev.len {
                Some(prev.ops[i])
            } else {
                None
            };
            let new_op = if i < self.len {
                Some(self.ops[i])
            } else {
                None
            };
            if old_op != new_op {
                if let Some(op) = old_op {
                    if !matches!(
                        op.kind(),
                        Some(GpuSceneOpKind::ClipPush) | Some(GpuSceneOpKind::ClipPop)
                    ) {
                        tracker.add_rect(op.bounds_rect());
                    }
                }
                if let Some(op) = new_op {
                    if !matches!(
                        op.kind(),
                        Some(GpuSceneOpKind::ClipPush) | Some(GpuSceneOpKind::ClipPop)
                    ) {
                        tracker.add_rect(op.bounds_rect());
                    }
                }
            }
            i += 1;
        }
        tracker
    }
}

/// Convert a signed [`Rect`] into clamped `(x: i16, y: i16, w: u16, h: u16)` GPU coordinates.
#[inline]
fn rect_to_gpu_coords(r: Rect) -> Option<(i16, i16, u16, u16)> {
    if r.w <= 0 || r.h <= 0 {
        return None;
    }
    let x = r.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    let y = r.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    let w = (r.w as u32).min(u16::MAX as u32) as u16;
    let h = (r.h as u32).min(u16::MAX as u32) as u16;
    if w == 0 || h == 0 {
        None
    } else {
        Some((x, y, w, h))
    }
}

/// Clip a scrolled signed [`Rect`] against `viewport` according to `mode`, returning
/// GPU coordinates or `None` when completely outside the viewport.
#[inline]
pub fn clip_rect_for_gpu(
    rect: Rect,
    viewport: Rect,
    scroll_x: i32,
    scroll_y: i32,
    mode: ViewportClipMode,
) -> Option<(i16, i16, u16, u16)> {
    if viewport.is_empty() || rect.is_empty() {
        return None;
    }
    let shifted = rect.offset(
        viewport.x.saturating_sub(scroll_x),
        viewport.y.saturating_sub(scroll_y),
    );
    let visible = shifted.intersect(&viewport);
    if visible.is_empty() {
        return None;
    }
    match mode {
        ViewportClipMode::ClipGeometry => rect_to_gpu_coords(visible),
        ViewportClipMode::HardwareClipRect => rect_to_gpu_coords(shifted),
    }
}

/// Deterministic FNV-1a 32-bit hash for mapping text slices to stable glyph-atlas offsets
/// without heap allocation.
#[inline]
const fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

/// Emit `sex-scene-gpu`-compatible packed 32-byte [`GpuSceneOp`] commands directly from
/// a laid-out `SXUI` [`DrawList`] into `out`, applying signed scroll offset, viewport
/// clipping/culling, alpha opacity flags, and dirty-rect tracking with zero DOM/CSS overhead.
pub fn emit_gpu_scene_from_draw_list(
    cmds: &DrawList<'_>,
    config: &GpuSceneEmitConfig,
    out: &mut GpuSceneDrawList,
) -> Result<usize, UiError> {
    let prev_gen = out.header.generation;
    *out = GpuSceneDrawList::new(config);
    out.header.generation = prev_gen.wrapping_add(1).max(1);

    if config.viewport.is_empty() {
        return Ok(0);
    }

    let use_hw_clip = config.clip_mode == ViewportClipMode::HardwareClipRect;
    if use_hw_clip {
        if let Some((vx, vy, vw, vh)) = rect_to_gpu_coords(config.viewport) {
            out.push_op(GpuSceneOp::clip_push(vx, vy, vw, vh, 0.0))?;
        }
    }

    let pal = &config.palette;
    let px_range_q8: u16 = 4 << 8;

    for cmd in cmds.iter() {
        let Some((x, y, w, h)) = clip_rect_for_gpu(
            cmd.rect(),
            config.viewport,
            config.scroll_x,
            config.scroll_y,
            config.clip_mode,
        ) else {
            out.culled_ops = out.culled_ops.saturating_add(1);
            continue;
        };

        // Reserve 1 slot for trailing ClipPop in HardwareClipRect mode.
        let reserve = if use_hw_clip { 1 } else { 0 };
        if out.len() + reserve >= MAX_GPU_SCENE_OPS {
            break;
        }

        match cmd {
            DrawCmd::Panel { accent, .. } => {
                let fill = if accent {
                    pal.panel_accent_bg
                } else {
                    pal.panel_bg
                };
                out.push_op(GpuSceneOp::rounded_rect_bordered(
                    x,
                    y,
                    w,
                    h,
                    fill,
                    pal.panel_radius_px,
                    pal.panel_border,
                    1.0,
                ))?;
            }
            DrawCmd::Text { text, mono, .. } => {
                let color = if mono { pal.mono_fg } else { pal.text_fg };
                let glyph_count = text.len().min(u16::MAX as usize) as u16;
                let glyph_off = fnv1a_32(text.as_bytes());
                out.push_op(GpuSceneOp::msdf_glyph_run(
                    x,
                    y,
                    w,
                    h,
                    color,
                    config.glyph_atlas_cap,
                    glyph_off,
                    glyph_count,
                    px_range_q8,
                ))?;
            }
            DrawCmd::Metric { label, binding, .. } => {
                out.push_op(GpuSceneOp::rounded_rect(
                    x,
                    y,
                    w,
                    h,
                    pal.metric_card_bg,
                    pal.panel_radius_px,
                ))?;
                if out.len() + reserve < MAX_GPU_SCENE_OPS {
                    let glyph_count = label
                        .len()
                        .saturating_add(binding.len())
                        .min(u16::MAX as usize) as u16;
                    let glyph_off = fnv1a_32(label.as_bytes()) ^ fnv1a_32(binding.as_bytes());
                    out.push_op(GpuSceneOp::msdf_glyph_run(
                        x,
                        y,
                        w,
                        h,
                        pal.mono_fg,
                        config.glyph_atlas_cap,
                        glyph_off,
                        glyph_count,
                        px_range_q8,
                    ))?;
                }
            }
            DrawCmd::Button { label, .. } => {
                out.push_op(GpuSceneOp::rounded_rect_bordered(
                    x,
                    y,
                    w,
                    h,
                    pal.button_bg,
                    pal.button_radius_px,
                    pal.button_border,
                    1.0,
                ))?;
                if out.len() + reserve < MAX_GPU_SCENE_OPS {
                    let glyph_count = label.len().min(u16::MAX as usize) as u16;
                    let glyph_off = fnv1a_32(label.as_bytes());
                    out.push_op(GpuSceneOp::msdf_glyph_run(
                        x,
                        y,
                        w,
                        h,
                        pal.text_fg,
                        config.glyph_atlas_cap,
                        glyph_off,
                        glyph_count,
                        px_range_q8,
                    ))?;
                }
            }
            DrawCmd::Link { label, .. } => {
                let glyph_count = label.len().min(u16::MAX as usize) as u16;
                let glyph_off = fnv1a_32(label.as_bytes());
                out.push_op(GpuSceneOp::msdf_glyph_run(
                    x,
                    y,
                    w,
                    h,
                    pal.link_fg,
                    config.glyph_atlas_cap,
                    glyph_off,
                    glyph_count,
                    px_range_q8,
                ))?;
                if out.len() + reserve < MAX_GPU_SCENE_OPS && h >= 2 {
                    let uy = (y as i32)
                        .saturating_add((h as i32).saturating_sub(2))
                        .clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    out.push_op(GpuSceneOp::solid_rect(x, uy, w, 2, pal.link_fg))?;
                }
            }
            DrawCmd::WasmViewport { .. } | DrawCmd::Canvas3D { .. } => {
                out.push_op(GpuSceneOp::viewport_3d_ref(
                    x,
                    y,
                    w,
                    h,
                    config.viewport_3d_cap,
                    w,
                    h,
                    GpuPixelFormat::Rgba8Unorm,
                    true,
                    0.0,
                ))?;
            }
        }
    }

    if use_hw_clip && out.len() < MAX_GPU_SCENE_OPS {
        out.push_op(GpuSceneOp::clip_pop())?;
    }

    Ok(out.len())
}

/// End-to-end zero-allocation `SXUI` binary -> `sex-scene-gpu` packed [`GpuSceneDrawList`]
/// pipeline (validates `SXUI`, performs flat stack layout, emits clipped 32-byte GPU ops).
pub fn emit_gpu_scene_from_sxui(
    sxui: &[u8],
    config: &GpuSceneEmitConfig,
    out: &mut GpuSceneDrawList,
) -> Result<usize, UiError> {
    let tree = UiTreeView::parse_and_validate(sxui)?;
    let cmds = layout_sxui_bounded(&tree, config.viewport.w, config.viewport.h);
    emit_gpu_scene_from_draw_list(&cmds, config, out)
}

/// `uiir` record kind tags emitted by Kaleidoscope Organ 15 into `sexdisplay`.
pub mod uiir_kind {
    pub const PANEL: u64 = 0x10;
    pub const TEXT: u64 = 0x11;
    pub const METRIC: u64 = 0x12;
    pub const BUTTON: u64 = 0x13;
    pub const LINK: u64 = 0x14;
    pub const WASM_VIEWPORT: u64 = 0x15;
    pub const CANVAS_3D: u64 = 0x16;
    pub const DIRTY_RECT: u64 = 0x17;
}

/// 32-byte `#[repr(C)]` draw record matching `sex_pdx::uiir::Record` layout exactly.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiirDrawRecord {
    pub sequence: u64,
    pub epoch: u64,
    pub kind: u64,
    pub payload: u64,
}

const _: () = assert!(size_of::<UiirDrawRecord>() == 32);

impl UiirDrawRecord {
    pub const EMPTY: Self = Self {
        sequence: 0,
        epoch: 0,
        kind: 0,
        payload: 0,
    };

    /// Validates and packs a non-empty viewport rectangle `[x, y, w, h]` into `u64`,
    /// rejecting negative coordinates, non-positive sizes, or extents exceeding `(8192, 4320)`.
    pub fn try_pack_rect(r: Rect) -> Result<u64, UiError> {
        if r.x < 0 || r.y < 0 || r.w <= 0 || r.h <= 0 {
            return Err(UiError::InvalidRect);
        }
        let right = r.x.checked_add(r.w).ok_or(UiError::InvalidRect)?;
        let bottom = r.y.checked_add(r.h).ok_or(UiError::InvalidRect)?;
        if right > MAX_UIIR_VIEWPORT_W || bottom > MAX_UIIR_VIEWPORT_H {
            return Err(UiError::InvalidRect);
        }
        Ok((r.x as u64)
            | ((r.y as u64) << 16)
            | ((r.w as u64) << 32)
            | ((r.h as u64) << 48))
    }

    /// Clamps `r` strictly within `(0, 0, vw, vh)` (bounded by `8192x4320`) and packs it.
    pub fn pack_rect_clamped(r: Rect, vw: i32, vh: i32) -> Option<u64> {
        if vw <= 0 || vh <= 0 || r.w <= 0 || r.h <= 0 {
            return None;
        }
        let max_w = vw.min(MAX_UIIR_VIEWPORT_W);
        let max_h = vh.min(MAX_UIIR_VIEWPORT_H);
        let x0 = r.x.max(0);
        let y0 = r.y.max(0);
        let x1 = r.x.saturating_add(r.w).min(max_w);
        let y1 = r.y.saturating_add(r.h).min(max_h);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Self::try_pack_rect(Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        })
        .ok()
    }

    /// Unpacks a `[x, y, w, h]` payload packed by [`Self::try_pack_rect`].
    pub const fn unpack_rect(payload: u64) -> Rect {
        Rect {
            x: (payload & 0xFFFF) as i32,
            y: ((payload >> 16) & 0xFFFF) as i32,
            w: ((payload >> 32) & 0xFFFF) as i32,
            h: ((payload >> 48) & 0xFFFF) as i32,
        }
    }
}

/// Emits zero-allocation `uiir`-compatible [`UiirDrawRecord`] commands from a laid-out
/// [`DrawList`] into `out`, clamping all rects to `(viewport_w, viewport_h)`.
pub fn emit_uiir_draw_commands(
    cmds: &DrawList<'_>,
    epoch: u64,
    seq_start: u64,
    viewport_w: i32,
    viewport_h: i32,
    out: &mut [UiirDrawRecord; MAX_DRAW_CMDS],
) -> usize {
    let mut emitted = 0usize;
    for cmd in cmds.iter() {
        if emitted >= MAX_DRAW_CMDS {
            break;
        }
        let Some(payload) = UiirDrawRecord::pack_rect_clamped(cmd.rect(), viewport_w, viewport_h)
        else {
            continue;
        };
        let kind = match cmd {
            DrawCmd::Panel { .. } => uiir_kind::PANEL,
            DrawCmd::Text { .. } => uiir_kind::TEXT,
            DrawCmd::Metric { .. } => uiir_kind::METRIC,
            DrawCmd::Button { .. } => uiir_kind::BUTTON,
            DrawCmd::Link { .. } => uiir_kind::LINK,
            DrawCmd::WasmViewport { .. } => uiir_kind::WASM_VIEWPORT,
            DrawCmd::Canvas3D { .. } => uiir_kind::CANVAS_3D,
        };
        out[emitted] = UiirDrawRecord {
            sequence: seq_start.saturating_add(emitted as u64),
            epoch,
            kind,
            payload,
        };
        emitted += 1;
    }
    emitted
}

/// Push sanitized printable ASCII bytes into `out`, clamping strictly to `out.len()`.
fn push_sanitized(out: &mut [u8], at: &mut usize, bytes: &[u8]) {
    for &b in bytes {
        if *at >= out.len() {
            break;
        }
        out[*at] = if (b' '..=b'~').contains(&b) { b } else { b'?' };
        *at += 1;
    }
}

/// Push a single newline if room remains and buffer is non-empty.
fn push_newline(out: &mut [u8], at: &mut usize) {
    if *at > 0 && *at < out.len() {
        out[*at] = b'\n';
        *at += 1;
    }
}

/// Render a binary `SXUI` `/ui/index` directly into Kaleidoscope's bounded
/// 512-byte text presentation buffer (`[Node]`, `[Metric]`, `[Button]`,
/// `[Link]`, `[WASM]`).
///
/// Zero heap allocations. All output bytes are strictly printable ASCII or
/// `b'\n'`, and unused trailing bytes are zeroed.
///
/// Enforces Kaleidoscope's invariant: **Bytes are presentation data, never
/// capability authority.**
pub fn render_sxui_to_text_batch(sxui: &[u8], out: &mut [u8; 512]) -> Option<usize> {
    let tree = UiTreeView::parse(sxui)?;
    out.fill(0);

    let count = tree.node_count();
    if count == 0 {
        return Some(0);
    }
    let root_idx = tree.header.root_index as usize;
    if root_idx >= count || root_idx >= MAX_LAYOUT_NODES {
        return None;
    }

    let limit = count.min(MAX_LAYOUT_NODES);
    let mut visited = [false; MAX_LAYOUT_NODES];
    let mut stack = [0usize; MAX_LAYOUT_NODES];
    let mut sp = 0usize;
    stack[sp] = root_idx;
    sp += 1;

    let mut at = 0usize;

    while sp > 0 && at < out.len() {
        sp -= 1;
        let idx = stack[sp];
        if idx >= limit || visited[idx] {
            continue;
        }
        visited[idx] = true;

        let Some(node) = tree.node(idx) else {
            continue;
        };
        let Some(kind) = UiKind::from_u8(node.kind) else {
            continue;
        };

        let label = tree.label(&node).as_bytes();
        let binding = tree.binding(&node).as_bytes();

        let (tag, show_binding, sep): (&[u8], bool, &[u8]) = match kind {
            UiKind::Metric => (b"[Metric] ", !binding.is_empty(), b": "),
            UiKind::Button => (b"[Button] ", !binding.is_empty(), b" "),
            UiKind::Link => (b"[Link] ", !binding.is_empty(), b" -> "),
            UiKind::WasmApp => (b"[WASM] ", !binding.is_empty(), b" "),
            _ => (b"[Node] ", false, b""),
        };

        if !label.is_empty() || show_binding {
            push_newline(out, &mut at);
            push_sanitized(out, &mut at, tag);
            push_sanitized(out, &mut at, label);
            if show_binding {
                push_sanitized(out, &mut at, sep);
                push_sanitized(out, &mut at, binding);
            }
        }

        // Push direct children in reverse order onto the explicit stack so
        // pre-order traversal visits siblings left-to-right with zero recursion.
        let mut children = [0usize; MAX_LAYOUT_NODES];
        let mut child_count = 0usize;
        let mut cur = node.first_child;
        let mut guard = 0usize;
        while cur != NO_NODE && guard < limit && child_count < MAX_LAYOUT_NODES {
            let cidx = cur as usize;
            if cidx >= limit || visited[cidx] {
                break;
            }
            children[child_count] = cidx;
            child_count += 1;
            cur = match tree.node(cidx) {
                Some(n) => n.next_sibling,
                None => NO_NODE,
            };
            guard += 1;
        }

        while child_count > 0 && sp < MAX_LAYOUT_NODES {
            child_count -= 1;
            stack[sp] = children[child_count];
            sp += 1;
        }
    }

    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stack-only SXP9 compound frame encoder for tests (zero heap allocation).
    fn encode_sxp9_frame(
        dst: &mut [u8],
        session_id: u64,
        seq: u64,
        pku_domain: u32,
        frame_flags: u8,
        ops: &[(Opcode, u32, u16, &[u8])],
    ) -> usize {
        let mut cursor = FRAME_HEADER_LEN;
        for &(opcode, fid, status, body) in ops {
            dst[cursor] = opcode as u8;
            dst[cursor + 1] = 0;
            dst[cursor + 2..cursor + 4].copy_from_slice(&status.to_le_bytes());
            dst[cursor + 4..cursor + 8].copy_from_slice(&fid.to_le_bytes());
            dst[cursor + 8..cursor + 12].copy_from_slice(&(body.len() as u32).to_le_bytes());
            dst[cursor + 12..cursor + 16].copy_from_slice(&0u32.to_le_bytes());
            cursor += OP_HEADER_LEN;

            dst[cursor..cursor + body.len()].copy_from_slice(body);
            let padded = align8(body.len()).unwrap();
            for b in &mut dst[cursor + body.len()..cursor + padded] {
                *b = 0;
            }
            cursor += padded;
        }

        let payload_len = (cursor - FRAME_HEADER_LEN) as u32;
        let op_count = ops.len() as u16;
        let final_flags = if op_count > 1 {
            frame_flags | flags::COMPOUND
        } else {
            frame_flags
        };

        dst[0..4].copy_from_slice(&SXP_MAGIC.to_le_bytes());
        dst[4] = SXP_VERSION;
        dst[5] = final_flags;
        dst[6..8].copy_from_slice(&op_count.to_le_bytes());
        dst[8..12].copy_from_slice(&payload_len.to_le_bytes());
        dst[12..16].copy_from_slice(&pku_domain.to_le_bytes());
        dst[16..24].copy_from_slice(&session_id.to_le_bytes());
        dst[24..32].copy_from_slice(&seq.to_le_bytes());
        cursor
    }

    /// Stack-only SXUI encoder for tests (zero heap allocation).
    struct StackUiEncoder {
        nodes: [UiNode; 16],
        node_len: usize,
        strings: [u8; 512],
        str_len: usize,
    }

    impl StackUiEncoder {
        fn new() -> Self {
            let empty = UiNode {
                kind: 0,
                flags: 0,
                parent: NO_NODE,
                first_child: NO_NODE,
                next_sibling: NO_NODE,
                label_off: 0,
                label_len: 0,
                binding_off: 0,
                binding_len: 0,
                action_id: 0,
                _reserved: 0,
            };
            Self {
                nodes: [empty; 16],
                node_len: 0,
                strings: [0u8; 512],
                str_len: 0,
            }
        }

        fn intern(&mut self, s: &str) -> (u32, u32) {
            if s.is_empty() {
                return (0, 0);
            }
            let off = self.str_len as u32;
            let b = s.as_bytes();
            self.strings[self.str_len..self.str_len + b.len()].copy_from_slice(b);
            self.str_len += b.len();
            (off, b.len() as u32)
        }

        fn add(
            &mut self,
            parent: u16,
            kind: UiKind,
            node_flags: u8,
            label: &str,
            binding: &str,
            action_id: u32,
        ) -> u16 {
            let idx = self.node_len as u16;
            let (label_off, label_len) = self.intern(label);
            let (binding_off, binding_len) = self.intern(binding);
            self.nodes[self.node_len] = UiNode {
                kind: kind as u8,
                flags: node_flags,
                parent,
                first_child: NO_NODE,
                next_sibling: NO_NODE,
                label_off,
                label_len,
                binding_off,
                binding_len,
                action_id,
                _reserved: 0,
            };
            self.node_len += 1;

            if parent != NO_NODE {
                let p = parent as usize;
                if self.nodes[p].first_child == NO_NODE {
                    self.nodes[p].first_child = idx;
                } else {
                    let mut cur = self.nodes[p].first_child as usize;
                    while self.nodes[cur].next_sibling != NO_NODE {
                        cur = self.nodes[cur].next_sibling as usize;
                    }
                    self.nodes[cur].next_sibling = idx;
                }
            }
            idx
        }

        fn encode(&self, dst: &mut [u8]) -> usize {
            dst[0..4].copy_from_slice(&UI_MAGIC.to_le_bytes());
            dst[4] = UI_VERSION;
            dst[5] = 0;
            dst[6..8].copy_from_slice(&0u16.to_le_bytes());
            dst[8..12].copy_from_slice(&(self.node_len as u32).to_le_bytes());
            dst[12..16].copy_from_slice(&(self.str_len as u32).to_le_bytes());

            let mut at = UI_HEADER_LEN;
            for i in 0..self.node_len {
                let n = self.nodes[i];
                dst[at] = n.kind;
                dst[at + 1] = n.flags;
                dst[at + 2..at + 4].copy_from_slice(&n.parent.to_le_bytes());
                dst[at + 4..at + 6].copy_from_slice(&n.first_child.to_le_bytes());
                dst[at + 6..at + 8].copy_from_slice(&n.next_sibling.to_le_bytes());
                dst[at + 8..at + 12].copy_from_slice(&n.label_off.to_le_bytes());
                dst[at + 12..at + 16].copy_from_slice(&n.label_len.to_le_bytes());
                dst[at + 16..at + 20].copy_from_slice(&n.binding_off.to_le_bytes());
                dst[at + 20..at + 24].copy_from_slice(&n.binding_len.to_le_bytes());
                dst[at + 24..at + 28].copy_from_slice(&n.action_id.to_le_bytes());
                dst[at + 28..at + 32].copy_from_slice(&n._reserved.to_le_bytes());
                at += UI_NODE_LEN;
            }
            dst[at..at + self.str_len].copy_from_slice(&self.strings[..self.str_len]);
            at + self.str_len
        }
    }

    #[test]
    fn parses_all_x9_uri_schemes_and_rejects_invalid() {
        let u1 = parse_x9_uri(b"x9://xirtus.dev/ui/index").unwrap();
        assert_eq!(u1.scheme, X9Scheme::X9);
        assert_eq!(u1.authority, b"xirtus.dev");
        assert_eq!(u1.path, b"/ui/index");

        let u2 = parse_x9_uri(b"xp://beau-5090/gpu0/temp").unwrap();
        assert_eq!(u2.scheme, X9Scheme::Xp);
        assert_eq!(u2.authority, b"beau-5090");
        assert_eq!(u2.path, b"/gpu0/temp");

        let u3 = parse_x9_uri(b"live://beau-5090/telemetry/vram").unwrap();
        assert_eq!(u3.scheme, X9Scheme::Live);
        assert_eq!(u3.authority, b"beau-5090");
        assert_eq!(u3.path, b"/telemetry/vram");

        let digest = b"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";
        let u4 = parse_x9_uri(
            b"hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        )
        .unwrap();
        assert_eq!(u4.scheme, X9Scheme::HashBlake3);
        assert_eq!(u4.authority, digest);
        assert_eq!(u4.path, b"");

        let u5 = parse_x9_uri(b"cap://sexnet.local/gpu0").unwrap();
        assert_eq!(u5.scheme, X9Scheme::Cap);
        assert_eq!(u5.authority, b"sexnet.local");
        assert_eq!(u5.path, b"/gpu0");

        assert!(parse_x9_uri(b"").is_none());
        assert!(parse_x9_uri(b"https://example.com").is_none());
        assert!(parse_x9_uri(b"x9://").is_none());
        assert!(parse_x9_uri(b"x9:///only-path").is_none());
        assert!(parse_x9_uri(b"x9://host/has space").is_none());
        assert!(parse_x9_uri(b"x9://host/ctrl\n").is_none());
        assert!(parse_x9_uri(b"hash://blake3:deadbeef").is_none());
        assert!(parse_x9_uri(
            b"hash://blake3:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"
        )
        .is_none());
    }

    #[test]
    fn validates_sxp9_compound_frame_and_rejects_corrupt_or_mismatched_pku() {
        let mut buf = [0u8; 256];
        let len = encode_sxp9_frame(
            &mut buf,
            0xCAFE_BABE,
            42,
            5,
            flags::PKU_HANDOFF,
            &[
                (Opcode::Walk, 1, 0, b"/gpu0/temp"),
                (Opcode::Read, 1, 0, &[0u8; 8]),
            ],
        );

        let frame = validate_sxp9_frame(&buf[..len], 5).unwrap();
        assert_eq!(frame.header.session_id, 0xCAFE_BABE);
        assert_eq!(frame.header.seq, 42);
        assert_eq!(frame.header.op_count, 2);
        assert_eq!(frame.header.pku_domain, 5);
        assert_eq!(frame.frame_len(), len);

        let mut iter = frame.ops();
        let op0 = iter.next().unwrap();
        assert_eq!(op0.header.opcode, Opcode::Walk as u8);
        assert_eq!(op0.body, b"/gpu0/temp");
        let op1 = iter.next().unwrap();
        assert_eq!(op1.header.opcode, Opcode::Read as u8);
        assert_eq!(op1.body, &[0u8; 8]);
        assert!(iter.next().is_none());

        assert!(validate_sxp9_frame(&buf[..len], 9).is_none());
        assert!(validate_sxp9_frame(&buf[..len - 1], 5).is_none());
        assert!(validate_sxp9_frame(&buf[..FRAME_HEADER_LEN - 1], 5).is_none());

        let mut bad_magic = buf;
        bad_magic[0] ^= 0xFF;
        assert!(validate_sxp9_frame(&bad_magic[..len], 5).is_none());
    }

    #[test]
    fn renders_sxui_to_bounded_512_byte_text_batch_and_lays_out_without_overlap() {
        let mut enc = StackUiEncoder::new();
        let root = enc.add(
            NO_NODE,
            UiKind::StackV,
            style::FILL | style::BORDER,
            "Beau-5090 Dashboard",
            "",
            0,
        );
        enc.add(
            root,
            UiKind::Metric,
            style::MONO,
            "GPU Temp",
            "live://beau-5090/gpu0/temp",
            0,
        );
        enc.add(
            root,
            UiKind::Button,
            style::ACCENT,
            "Flush Queue",
            "/actions/flush",
            77,
        );
        enc.add(
            root,
            UiKind::Link,
            0,
            "Cluster",
            "x9://xirtus.dev/cluster",
            0,
        );
        enc.add(
            root,
            UiKind::WasmApp,
            style::FILL | style::ACCENT,
            "Kintsugi",
            "hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            101,
        );

        let mut sxui = [0u8; 1024];
        let sxui_len = enc.encode(&mut sxui);

        let mut out = [0xAAu8; 512];
        let written = render_sxui_to_text_batch(&sxui[..sxui_len], &mut out).unwrap();
        assert!(written > 0 && written <= 512);
        assert!(out[..written]
            .iter()
            .all(|&b| b == b'\n' || (b' '..=b'~').contains(&b)));
        assert!(out[written..].iter().all(|&b| b == 0));

        let text = core::str::from_utf8(&out[..written]).unwrap();
        assert!(text.contains("[Node] Beau-5090 Dashboard"));
        assert!(text.contains("[Metric] GPU Temp: live://beau-5090/gpu0/temp"));
        assert!(text.contains("[Button] Flush Queue /actions/flush"));
        assert!(text.contains("[Link] Cluster -> x9://xirtus.dev/cluster"));
        assert!(text.contains("[WASM] Kintsugi hash://blake3:af1349b9"));

        let tree = UiTreeView::parse(&sxui[..sxui_len]).unwrap();
        let cmds = layout_sxui_bounded(&tree, 1280, 720);
        assert!(cmds.len() >= 5);
        for cmd in cmds.iter() {
            assert!(cmd.rect().within_viewport(1280, 720));
        }
        for i in 0..cmds.len() {
            let a = cmds.get(i).unwrap();
            if matches!(a, DrawCmd::Panel { .. }) {
                continue;
            }
            for j in (i + 1)..cmds.len() {
                let b = cmds.get(j).unwrap();
                if matches!(b, DrawCmd::Panel { .. }) {
                    continue;
                }
                assert!(!a.rect().overlaps(&b.rect()));
            }
        }

        assert!(render_sxui_to_text_batch(&sxui[..8], &mut out).is_none());
        let mut bad = sxui;
        bad[0] = b'X';
        assert!(render_sxui_to_text_batch(&bad[..sxui_len], &mut out).is_none());
    }

    #[test]
    fn validates_sxui_tree_bounds_and_emits_32b_uiir_draw_records() {
        let mut enc = StackUiEncoder::new();
        let root = enc.add(NO_NODE, UiKind::StackV, style::BORDER, "Root", "", 0);
        enc.add(root, UiKind::Metric, style::MONO, "Temp", "63C", 0);
        enc.add(root, UiKind::Canvas3D, style::FILL, "Scene3D", "", 0);
        let mut sxui = [0u8; 512];
        let len = enc.encode(&mut sxui);

        let tree = UiTreeView::parse_and_validate(&sxui[..len]).unwrap();
        let cmds = layout_sxui_bounded(&tree, 1280, 720);
        let mut out = [UiirDrawRecord::EMPTY; MAX_DRAW_CMDS];
        let emitted = emit_uiir_draw_commands(&cmds, 3, 100, 1280, 720, &mut out);
        assert_eq!(emitted, cmds.len());
        assert_eq!(out[0].sequence, 100);
        assert_eq!(out[0].epoch, 3);
        assert!(out[..emitted].iter().any(|r| r.kind == uiir_kind::CANVAS_3D));
        for rec in &out[..emitted] {
            let unpacked = UiirDrawRecord::unpack_rect(rec.payload);
            assert!(unpacked.within_viewport(1280, 720));
        }

        assert_eq!(
            UiirDrawRecord::try_pack_rect(Rect {
                x: -1,
                y: 0,
                w: 10,
                h: 10
            }),
            Err(UiError::InvalidRect)
        );
        assert_eq!(
            UiirDrawRecord::try_pack_rect(Rect {
                x: 8100,
                y: 0,
                w: 200,
                h: 10
            }),
            Err(UiError::InvalidRect)
        );

        let mut bad_idx = sxui;
        bad_idx[UI_HEADER_LEN + 4..UI_HEADER_LEN + 6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            UiTreeView::parse_and_validate(&bad_idx[..len]).unwrap_err(),
            UiError::InvalidIndex
        );
    }

    #[test]
    fn gpu_scene_op_word_packing_preserves_signed_coords_alpha_and_opcodes() {
        // Signed negative coords (partially scrolled offscreen) and translucent alpha < 255.
        let translucent = GpuRgba8::new(40, 120, 220, 180);
        let op = GpuSceneOp::rounded_rect(-48, -120, 320, 96, translucent, 12.0);
        assert_eq!(op.kind(), Some(GpuSceneOpKind::RoundedRect));
        assert!(!op.is_opaque());
        assert_ne!(op.flags & GPU_OP_FLAG_ANTIALIASED, 0);
        assert_eq!(op.primary_color(), translucent);

        let words = op.to_words();
        let unpacked = GpuSceneOp::from_words(words).expect("valid opcode");
        assert_eq!(unpacked, op);
        assert_eq!(unpacked.x, -48);
        assert_eq!(unpacked.y, -120);
        assert_eq!(unpacked.w, 320);
        assert_eq!(unpacked.h, 96);

        // Opaque solid rect sets OP_FLAG_OPAQUE.
        let opaque = GpuSceneOp::solid_rect(-10, 20, 100, 50, GpuRgba8::rgb(10, 20, 30));
        assert!(opaque.is_opaque());
        assert_eq!(GpuSceneOp::from_words(opaque.to_words()), Some(opaque));

        // Unknown opcode rejected by from_words.
        let mut bad_words = words;
        bad_words[0] = 99;
        assert!(GpuSceneOp::from_words(bad_words).is_none());
    }

    #[test]
    fn emits_sex_scene_gpu_ops_from_sxui_with_clipping_and_culling() {
        let mut enc = StackUiEncoder::new();
        let root = enc.add(
            NO_NODE,
            UiKind::StackV,
            style::FILL | style::BORDER | style::ACCENT,
            "X9 Live Monitor",
            "",
            0,
        );
        enc.add(root, UiKind::Metric, style::MONO, "VRAM", "18.4 GiB", 0);
        enc.add(root, UiKind::Button, style::ACCENT, "Teleport", "/sxtp", 7);
        enc.add(root, UiKind::Link, 0, "Docs", "x9://sexos.local/docs", 0);
        enc.add(root, UiKind::Canvas3D, style::FILL, "WebGPU240", "", 0);

        let mut sxui = [0u8; 1024];
        let len = enc.encode(&mut sxui);

        let mut cfg = GpuSceneEmitConfig::new(42, 1280, 720);
        cfg.vram_cap = GpuCapHandle::from_parts(0xABCD, 3);
        cfg.glyph_atlas_cap = GpuCapHandle::from_parts(0x1111, 1);
        cfg.viewport_3d_cap = GpuCapHandle::from_parts(0x2222, 2);

        let mut list = GpuSceneDrawList::new(&cfg);
        let count = emit_gpu_scene_from_sxui(&sxui[..len], &cfg, &mut list).unwrap();
        assert!(count >= 7);
        assert_eq!(list.header.app_id, KALEIDOSCOPE_ORGAN_APP_ID);
        assert_eq!(list.header.window_id, 42);
        assert_eq!(list.header.op_count as usize, count);
        assert_eq!(list.culled_ops, 0);

        // Verify presence of RoundedRect (accent translucent + opaque button), MsdfGlyphRun,
        // SolidRect (link underline), and Viewport3dRef with capability handle preserved.
        assert!(list
            .ops()
            .iter()
            .any(|op| op.kind() == Some(GpuSceneOpKind::RoundedRect) && !op.is_opaque()));
        assert!(list
            .ops()
            .iter()
            .any(|op| op.kind() == Some(GpuSceneOpKind::RoundedRect) && op.is_opaque()));
        assert!(list
            .ops()
            .iter()
            .any(|op| op.kind() == Some(GpuSceneOpKind::MsdfGlyphRun)
                && op.gpu_cap_handle() == Some(cfg.glyph_atlas_cap)));
        assert!(list
            .ops()
            .iter()
            .any(|op| op.kind() == Some(GpuSceneOpKind::Viewport3dRef)
                && op.gpu_cap_handle() == Some(cfg.viewport_3d_cap)));
        assert!(list
            .ops()
            .iter()
            .any(|op| op.kind() == Some(GpuSceneOpKind::SolidRect)));

        // Every op fits within the viewport in ClipGeometry mode.
        for op in list.ops() {
            assert!(op.bounds_rect().within_viewport(1280, 720));
        }

        // Pack into flat GPU SSBO words and verify round-trip.
        let mut ssbo = [0u32; MAX_GPU_SCENE_OPS * 8];
        let words_written = list.pack_words(&mut ssbo);
        assert_eq!(words_written, count * 8);
        for (i, op) in list.ops().iter().enumerate() {
            let chunk = [
                ssbo[i * 8],
                ssbo[i * 8 + 1],
                ssbo[i * 8 + 2],
                ssbo[i * 8 + 3],
                ssbo[i * 8 + 4],
                ssbo[i * 8 + 5],
                ssbo[i * 8 + 6],
                ssbo[i * 8 + 7],
            ];
            assert_eq!(GpuSceneOp::from_words(chunk), Some(*op));
        }
    }

    #[test]
    fn hardware_clip_mode_preserves_signed_scrolled_coords_and_culls_offscreen() {
        let mut enc = StackUiEncoder::new();
        let root = enc.add(NO_NODE, UiKind::StackV, style::BORDER, "Header", "", 0);
        enc.add(root, UiKind::Text, 0, "TopRow", "", 0);
        enc.add(root, UiKind::Canvas3D, style::FILL, "BottomCanvas", "", 0);
        let mut sxui = [0u8; 512];
        let len = enc.encode(&mut sxui);

        // Scroll down by 400 px so Header + TopRow scroll completely above y = 0,
        // while root panel spans negative y into the viewport.
        let mut cfg = GpuSceneEmitConfig::new(7, 800, 600);
        cfg.scroll_y = 400;
        cfg.clip_mode = ViewportClipMode::HardwareClipRect;

        let mut list = GpuSceneDrawList::new(&cfg);
        let count = emit_gpu_scene_from_sxui(&sxui[..len], &cfg, &mut list).unwrap();
        assert!(count >= 4);
        assert_eq!(list.ops()[0].kind(), Some(GpuSceneOpKind::ClipPush));
        assert_eq!(list.ops()[count - 1].kind(), Some(GpuSceneOpKind::ClipPop));
        // Offscreen Header/TopRow were culled.
        assert!(list.culled_ops >= 2);
        // Root panel has negative signed y preserved inside HardwareClipRect.
        assert!(list.ops().iter().any(|op| op.y < 0));
    }

    #[test]
    fn dirty_rect_tracker_coalesces_overflows_and_diffs_retained_frames() {
        let vp = Rect::new(0, 0, 1280, 720);
        let mut tracker = GpuDirtyRectTracker::new(vp);
        assert!(tracker.is_empty());

        // Flush adjacent horizontal rects coalesce into one rect.
        tracker.add_rect(Rect::new(10, 20, 40, 30));
        tracker.add_rect(Rect::new(50, 20, 40, 30));
        assert_eq!(tracker.count(), 1);
        assert_eq!(tracker.rects()[0], Rect::new(10, 20, 80, 30));
        assert_eq!(tracker.coalesced_merges(), 1);

        // Overflow past MAX_GPU_DIRTY_RECTS promotes cleanly to full damage.
        tracker.clear();
        for i in 0..=(MAX_GPU_DIRTY_RECTS as i32) {
            tracker.add_rect(Rect::new(i * 40, 0, 10, 10));
        }
        assert!(tracker.is_full_damage());
        assert_eq!(tracker.overflow_count(), 1);
        assert_eq!(tracker.bounding_rect(), vp);

        // Retained frame diff: identical frames produce 0 dirty rects; single mutated op
        // dirties only that op's bounds.
        let cfg = GpuSceneEmitConfig::new(1, 640, 480);
        let mut frame1 = GpuSceneDrawList::new(&cfg);
        frame1
            .push_op(GpuSceneOp::solid_rect(10, 10, 100, 40, GpuRgba8::BLACK))
            .unwrap();
        frame1
            .push_op(GpuSceneOp::solid_rect(200, 200, 50, 50, GpuRgba8::WHITE))
            .unwrap();

        let frame2 = frame1;
        assert!(frame2.compute_dirty_since(&frame1).is_empty());

        let mut frame3 = frame1;
        frame3.ops[1] = GpuSceneOp::solid_rect(200, 200, 50, 50, GpuRgba8::rgb(255, 0, 0));
        let diff = frame3.compute_dirty_since(&frame1);
        assert!(!diff.is_full_damage());
        assert_eq!(diff.count(), 1);
        assert_eq!(diff.rects()[0], Rect::new(200, 200, 50, 50));
    }
}
