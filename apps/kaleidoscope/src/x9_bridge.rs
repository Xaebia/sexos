// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]`, zero-allocation X9 (`SXP9` / `SXUI`) protocol bridge for
//! SexOS Kaleidoscope.
//!
//! Invariant: **Bytes are presentation data, never capability authority.**
//! Parsing an X9 URI, validating an `SXP9` frame, laying out an `SXUI` tree, or
//! rendering text into Kaleidoscope's bounded 512-byte presentation buffer
//! never grants a capability, opens a socket, or performs a service call.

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

/// Magic bytes `"SX3D"` in little-endian (`0x4433_5853`).
pub const SX3D_MAGIC: u32 = u32::from_le_bytes(*b"SX3D");
/// Current SX3D binary 3D scene version.
pub const SX3D_VERSION: u8 = 1;
/// Fixed byte size of the `SX3D` header.
pub const SX3D_HEADER_LEN: usize = 32;
/// Fixed byte size of an `SX3D` camera record.
pub const SX3D_CAMERA_LEN: usize = 48;
/// Fixed byte size of an `SX3D` light record.
pub const SX3D_LIGHT_LEN: usize = 32;
/// Fixed byte size of an `SX3D` material record.
pub const SX3D_MATERIAL_LEN: usize = 48;
/// Fixed byte size of an [`Sx3dAssetRef`] record (`[uri_off: u32, uri_len: u32]`).
pub const SX3D_ASSET_REF_LEN: usize = 8;
/// Fixed byte size of an `SX3D` entity record.
pub const SX3D_ENTITY_LEN: usize = 64;

/// Maximum viewport width supported by [`UiirDrawRecord::try_pack_rect`].
pub const MAX_UIIR_VIEWPORT_W: i32 = 8192;
/// Maximum viewport height supported by [`UiirDrawRecord::try_pack_rect`].
pub const MAX_UIIR_VIEWPORT_H: i32 = 4320;

/// Errors returned by zero-alloc `SXUI` validation and `uiir` packing.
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

const _: () = assert!(core::mem::size_of::<FrameHeader>() == FRAME_HEADER_LEN);
const _: () = assert!(core::mem::align_of::<FrameHeader>() == 8);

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

const _: () = assert!(core::mem::size_of::<OpHeader>() == OP_HEADER_LEN);
const _: () = assert!(core::mem::align_of::<OpHeader>() == 4);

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

    if scheme == X9Scheme::HashBlake3 {
        if authority.len() != 64 || !authority.iter().all(|&b| is_hex_byte(b)) {
            return None;
        }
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

const _: () = assert!(core::mem::size_of::<UiTreeHeader>() == UI_HEADER_LEN);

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

const _: () = assert!(core::mem::size_of::<UiNode>() == UI_NODE_LEN);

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

/// Axis-aligned pixel rectangle in `sexdisplay` viewport coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    /// Returns `true` if `self` and `other` have strictly overlapping interior areas.
    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.w <= 0 || self.h <= 0 || other.w <= 0 || other.h <= 0 {
            return false;
        }
        let a_r = self.x.saturating_add(self.w);
        let a_b = self.y.saturating_add(self.h);
        let b_r = other.x.saturating_add(other.w);
        let b_b = other.y.saturating_add(other.h);
        self.x < b_r && a_r > other.x && self.y < b_b && a_b > other.y
    }

    /// Returns `true` if `self` lies completely within `(0, 0, viewport_w, viewport_h)`.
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

const _: () = assert!(core::mem::size_of::<UiirDrawRecord>() == 32);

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

/// Push an unsigned decimal integer into `out` without heap allocation.
fn push_u64(out: &mut [u8], at: &mut usize, mut val: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    if val == 0 {
        i -= 1;
        tmp[i] = b'0';
    } else {
        while val > 0 {
            i -= 1;
            tmp[i] = b'0' + (val % 10) as u8;
            val /= 10;
        }
    }
    push_sanitized(out, at, &tmp[i..]);
}

/// 8-byte `SX3D` asset URI reference (`[uri_off: u32 LE, uri_len: u32 LE]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sx3dAssetRef {
    pub uri_off: u32,
    pub uri_len: u32,
}

const _: () = assert!(core::mem::size_of::<Sx3dAssetRef>() == SX3D_ASSET_REF_LEN);

/// Zero-allocation validated summary of a binary `SX3D` scene document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sx3dSummary {
    pub flags: u8,
    pub camera_count: u16,
    pub entity_count: u32,
    pub material_count: u16,
    pub light_count: u16,
    pub asset_uri_count: u16,
    pub string_arena_len: u32,
    pub epoch: u64,
}

/// Compute `(asset_refs_start, string_arena_start, total_end)` with checked arithmetic.
fn sx3d_section_offsets(summary: &Sx3dSummary) -> Result<(usize, usize, usize), UiError> {
    let cameras_bytes = (summary.camera_count as usize)
        .checked_mul(SX3D_CAMERA_LEN)
        .ok_or(UiError::InvalidBounds)?;
    let lights_bytes = (summary.light_count as usize)
        .checked_mul(SX3D_LIGHT_LEN)
        .ok_or(UiError::InvalidBounds)?;
    let materials_bytes = (summary.material_count as usize)
        .checked_mul(SX3D_MATERIAL_LEN)
        .ok_or(UiError::InvalidBounds)?;
    let asset_refs_bytes = (summary.asset_uri_count as usize)
        .checked_mul(SX3D_ASSET_REF_LEN)
        .ok_or(UiError::InvalidBounds)?;
    let entities_bytes = (summary.entity_count as usize)
        .checked_mul(SX3D_ENTITY_LEN)
        .ok_or(UiError::InvalidBounds)?;

    let lights_start = SX3D_HEADER_LEN
        .checked_add(cameras_bytes)
        .ok_or(UiError::InvalidBounds)?;
    let materials_start = lights_start
        .checked_add(lights_bytes)
        .ok_or(UiError::InvalidBounds)?;
    let asset_refs_start = materials_start
        .checked_add(materials_bytes)
        .ok_or(UiError::InvalidBounds)?;
    let entities_start = asset_refs_start
        .checked_add(asset_refs_bytes)
        .ok_or(UiError::InvalidBounds)?;
    let string_arena_start = entities_start
        .checked_add(entities_bytes)
        .ok_or(UiError::InvalidBounds)?;
    let total_end = string_arena_start
        .checked_add(summary.string_arena_len as usize)
        .ok_or(UiError::InvalidBounds)?;

    Ok((asset_refs_start, string_arena_start, total_end))
}

fn sx3d_read_asset_ref(buf: &[u8], asset_refs_start: usize, idx: usize) -> Result<Sx3dAssetRef, UiError> {
    let off = idx
        .checked_mul(SX3D_ASSET_REF_LEN)
        .and_then(|d| asset_refs_start.checked_add(d))
        .ok_or(UiError::InvalidBounds)?;
    let end = off.checked_add(SX3D_ASSET_REF_LEN).ok_or(UiError::InvalidBounds)?;
    let s = buf.get(off..end).ok_or(UiError::Truncated)?;
    Ok(Sx3dAssetRef {
        uri_off: u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        uri_len: u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
    })
}

fn sx3d_slice_arena_str<'a>(arena: &'a [u8], r: Sx3dAssetRef) -> Result<&'a str, UiError> {
    let end_u32 = r
        .uri_off
        .checked_add(r.uri_len)
        .ok_or(UiError::InvalidBounds)?;
    let start = r.uri_off as usize;
    let end = end_u32 as usize;
    if end > arena.len() {
        return Err(UiError::InvalidBounds);
    }
    core::str::from_utf8(&arena[start..end]).map_err(|_| UiError::InvalidUtf8)
}

/// Zero-allocation `#![no_std]` validation of a binary `SX3D` scene document.
///
/// Verifies `"SX3D"` magic, version `1`, checked section byte arithmetic, buffer
/// length bounds, and UTF-8 validity of every [`Sx3dAssetRef`] in the string arena.
pub fn parse_sx3d_summary(buf: &[u8]) -> Result<Sx3dSummary, UiError> {
    if buf.len() < SX3D_HEADER_LEN {
        return Err(UiError::Truncated);
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != SX3D_MAGIC {
        return Err(UiError::BadMagic);
    }
    let version = buf[4];
    if version != SX3D_VERSION {
        return Err(UiError::UnsupportedVersion(version));
    }

    let summary = Sx3dSummary {
        flags: buf[5],
        camera_count: u16::from_le_bytes([buf[6], buf[7]]),
        entity_count: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        material_count: u16::from_le_bytes([buf[12], buf[13]]),
        light_count: u16::from_le_bytes([buf[14], buf[15]]),
        asset_uri_count: u16::from_le_bytes([buf[16], buf[17]]),
        string_arena_len: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
        epoch: u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]),
    };

    let (asset_refs_start, arena_start, total_end) = sx3d_section_offsets(&summary)?;
    if buf.len() < total_end {
        return Err(UiError::Truncated);
    }
    let arena = &buf[arena_start..total_end];

    for i in 0..summary.asset_uri_count as usize {
        let asset_ref = sx3d_read_asset_ref(buf, asset_refs_start, i)?;
        let _ = sx3d_slice_arena_str(arena, asset_ref)?;
    }

    Ok(summary)
}

/// Render a binary `SX3D` scene directly into Kaleidoscope's bounded 512-byte
/// text presentation buffer (`[SX3D] epoch=... entities=... materials=... lights=... cameras=...`
/// plus `[Asset] <uri>` lines).
///
/// Zero heap allocations. All output bytes are strictly printable ASCII or
/// `b'\n'`, and unused trailing bytes are zeroed.
///
/// Enforces Kaleidoscope's invariant: **Bytes are presentation data, never
/// capability authority.**
pub fn render_sx3d_to_text_batch(sx3d_buf: &[u8], out: &mut [u8; 512]) -> Option<usize> {
    let summary = parse_sx3d_summary(sx3d_buf).ok()?;
    let (asset_refs_start, arena_start, total_end) = sx3d_section_offsets(&summary).ok()?;
    let arena = sx3d_buf.get(arena_start..total_end)?;

    out.fill(0);
    let mut at = 0usize;

    push_sanitized(out, &mut at, b"[SX3D] epoch=");
    push_u64(out, &mut at, summary.epoch);
    push_sanitized(out, &mut at, b" entities=");
    push_u64(out, &mut at, summary.entity_count as u64);
    push_sanitized(out, &mut at, b" materials=");
    push_u64(out, &mut at, summary.material_count as u64);
    push_sanitized(out, &mut at, b" lights=");
    push_u64(out, &mut at, summary.light_count as u64);
    push_sanitized(out, &mut at, b" cameras=");
    push_u64(out, &mut at, summary.camera_count as u64);

    for i in 0..summary.asset_uri_count as usize {
        if at >= out.len() {
            break;
        }
        let asset_ref = sx3d_read_asset_ref(sx3d_buf, asset_refs_start, i).ok()?;
        let uri = sx3d_slice_arena_str(arena, asset_ref).ok()?;
        if !uri.is_empty() {
            push_newline(out, &mut at);
            push_sanitized(out, &mut at, b"[Asset] ");
            push_sanitized(out, &mut at, uri.as_bytes());
        }
    }

    Some(at)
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

        // Reject unknown schemes, empty authority, whitespace/control bytes, bad BLAKE3 hex.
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

        // Reject PKU domain mismatch.
        assert!(validate_sxp9_frame(&buf[..len], 9).is_none());

        // Reject truncated payload.
        assert!(validate_sxp9_frame(&buf[..len - 1], 5).is_none());
        assert!(validate_sxp9_frame(&buf[..FRAME_HEADER_LEN - 1], 5).is_none());

        // Reject bad magic.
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

        // 1. Bounded 512-byte text presentation rendering (zero heap allocation).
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

        // 2. Bounded zero-allocation DrawCmd layout with non-overlapping foreground boxes.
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

        // 3. Reject corrupt SXUI magic or truncated buffer.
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

        // Negative or out-of-bounds rect rejected without truncation.
        assert_eq!(
            UiirDrawRecord::try_pack_rect(Rect { x: -1, y: 0, w: 10, h: 10 }),
            Err(UiError::InvalidRect)
        );
        assert_eq!(
            UiirDrawRecord::try_pack_rect(Rect { x: 8100, y: 0, w: 200, h: 10 }),
            Err(UiError::InvalidRect)
        );

        // Out-of-bounds child index rejected by parse_and_validate.
        let mut bad_idx = sxui;
        // Node 0's first_child is at offset UI_HEADER_LEN + 4..6.
        bad_idx[UI_HEADER_LEN + 4..UI_HEADER_LEN + 6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            UiTreeView::parse_and_validate(&bad_idx[..len]).unwrap_err(),
            UiError::InvalidIndex
        );
    }

    /// Stack-only SX3D encoder for tests (zero heap allocation).
    fn encode_sx3d_scene(
        dst: &mut [u8],
        flags: u8,
        camera_count: u16,
        light_count: u16,
        material_count: u16,
        entity_count: u32,
        epoch: u64,
        asset_uris: &[&str],
    ) -> usize {
        let mut arena = [0u8; 1024];
        let mut arena_len = 0usize;
        let mut refs = [Sx3dAssetRef { uri_off: 0, uri_len: 0 }; 16];
        for (i, &uri) in asset_uris.iter().enumerate() {
            let b = uri.as_bytes();
            arena[arena_len..arena_len + b.len()].copy_from_slice(b);
            refs[i] = Sx3dAssetRef {
                uri_off: arena_len as u32,
                uri_len: b.len() as u32,
            };
            arena_len += b.len();
        }

        let summary = Sx3dSummary {
            flags,
            camera_count,
            entity_count,
            material_count,
            light_count,
            asset_uri_count: asset_uris.len() as u16,
            string_arena_len: arena_len as u32,
            epoch,
        };
        let (asset_refs_start, arena_start, total_end) = sx3d_section_offsets(&summary).unwrap();
        dst[..total_end].fill(0);

        dst[0..4].copy_from_slice(&SX3D_MAGIC.to_le_bytes());
        dst[4] = SX3D_VERSION;
        dst[5] = flags;
        dst[6..8].copy_from_slice(&camera_count.to_le_bytes());
        dst[8..12].copy_from_slice(&entity_count.to_le_bytes());
        dst[12..14].copy_from_slice(&material_count.to_le_bytes());
        dst[14..16].copy_from_slice(&light_count.to_le_bytes());
        dst[16..18].copy_from_slice(&(asset_uris.len() as u16).to_le_bytes());
        dst[18..20].copy_from_slice(&0u16.to_le_bytes());
        dst[20..24].copy_from_slice(&(arena_len as u32).to_le_bytes());
        dst[24..32].copy_from_slice(&epoch.to_le_bytes());

        for (i, r) in refs[..asset_uris.len()].iter().enumerate() {
            let off = asset_refs_start + i * SX3D_ASSET_REF_LEN;
            dst[off..off + 4].copy_from_slice(&r.uri_off.to_le_bytes());
            dst[off + 4..off + 8].copy_from_slice(&r.uri_len.to_le_bytes());
        }
        dst[arena_start..total_end].copy_from_slice(&arena[..arena_len]);
        total_end
    }

    #[test]
    fn validates_and_renders_sx3d_scene_with_zero_trailing_bytes() {
        let mut sx3d = [0u8; 1024];
        let asset0 = "hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";
        let asset1 = "x9://beau-5090/meshes/kintsugi.sxmsh";
        let len = encode_sx3d_scene(&mut sx3d, 0x03, 1, 2, 3, 4, 99, &[asset0, asset1]);

        let summary = parse_sx3d_summary(&sx3d[..len]).unwrap();
        assert_eq!(
            summary,
            Sx3dSummary {
                flags: 0x03,
                camera_count: 1,
                entity_count: 4,
                material_count: 3,
                light_count: 2,
                asset_uri_count: 2,
                string_arena_len: (asset0.len() + asset1.len()) as u32,
                epoch: 99,
            }
        );

        let mut out = [0xAAu8; 512];
        let written = render_sx3d_to_text_batch(&sx3d[..len], &mut out).unwrap();
        assert!(written > 0 && written <= 512);
        assert!(out[..written]
            .iter()
            .all(|&b| b == b'\n' || (b' '..=b'~').contains(&b)));
        assert!(out[written..].iter().all(|&b| b == 0));

        let text = core::str::from_utf8(&out[..written]).unwrap();
        assert!(text.contains("[SX3D] epoch=99 entities=4 materials=3 lights=2 cameras=1"));
        assert!(text.contains("[Asset] hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"));
        assert!(text.contains("[Asset] x9://beau-5090/meshes/kintsugi.sxmsh"));
    }

    #[test]
    fn rejects_corrupt_truncated_and_overflowing_sx3d_buffers() {
        let mut sx3d = [0u8; 1024];
        let len = encode_sx3d_scene(
            &mut sx3d,
            0,
            1,
            1,
            1,
            1,
            7,
            &["hash://blake3:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"],
        );

        let mut out = [0x55u8; 512];

        // Truncated header & truncated payload.
        assert_eq!(parse_sx3d_summary(&sx3d[..12]).unwrap_err(), UiError::Truncated);
        assert_eq!(parse_sx3d_summary(&sx3d[..len - 1]).unwrap_err(), UiError::Truncated);
        assert!(render_sx3d_to_text_batch(&sx3d[..len - 1], &mut out).is_none());
        // Sentinel preserved when validation fails.
        assert!(out.iter().all(|&b| b == 0x55));

        // Corrupt magic.
        let mut bad_magic = sx3d;
        bad_magic[0] = b'X';
        assert_eq!(parse_sx3d_summary(&bad_magic[..len]).unwrap_err(), UiError::BadMagic);
        assert!(render_sx3d_to_text_batch(&bad_magic[..len], &mut out).is_none());

        // Unsupported version.
        let mut bad_ver = sx3d;
        bad_ver[4] = 9;
        assert_eq!(
            parse_sx3d_summary(&bad_ver[..len]).unwrap_err(),
            UiError::UnsupportedVersion(9)
        );

        // Overflowing asset ref offset + len.
        let mut overflow_ref = sx3d;
        let asset_ref_off = SX3D_HEADER_LEN + SX3D_CAMERA_LEN + SX3D_LIGHT_LEN + SX3D_MATERIAL_LEN;
        overflow_ref[asset_ref_off..asset_ref_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow_ref[asset_ref_off + 4..asset_ref_off + 8].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(
            parse_sx3d_summary(&overflow_ref[..len]).unwrap_err(),
            UiError::InvalidBounds
        );
        assert!(render_sx3d_to_text_batch(&overflow_ref[..len], &mut out).is_none());

        // Invalid UTF-8 in string arena referenced by Sx3dAssetRef.
        let mut bad_utf8 = sx3d;
        let arena_start = asset_ref_off + SX3D_ASSET_REF_LEN + SX3D_ENTITY_LEN;
        bad_utf8[arena_start] = 0xFF;
        assert_eq!(
            parse_sx3d_summary(&bad_utf8[..len]).unwrap_err(),
            UiError::InvalidUtf8
        );

        // Bounded clamping when many assets exceed 512 bytes.
        let long_uri = "hash://blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut big = [0u8; 2048];
        let big_len = encode_sx3d_scene(
            &mut big,
            0,
            0,
            0,
            0,
            0,
            1,
            &[long_uri, long_uri, long_uri, long_uri, long_uri, long_uri, long_uri, long_uri],
        );
        let written = render_sx3d_to_text_batch(&big[..big_len], &mut out).unwrap();
        assert_eq!(written, 512);
        assert!(out.iter().all(|&b| b == b'\n' || (b' '..=b'~').contains(&b)));
    }
}
