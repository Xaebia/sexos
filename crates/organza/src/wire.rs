// SPDX-License-Identifier: GPL-3.0-only
//! Display -> GPU service frame requests: the scene page.
//!
//! Display owns a two-page region it writes and the GPU service (PD53) only
//! reads. For each frame Display writes the sources (app pixel pages it has
//! offered, the frame spans) and the items, then bumps `sequence` last and
//! sends [`OP_FRAME`] with that sequence. PD53 copies the page once, checks
//! it with [`Page::decode`], composes into the named frame span and answers
//! with the sequence when the GPU has finished (or an error word).
//!
//! Everything is fixed-size, little-endian, with no pointers: PD53 never
//! trusts Display's numbers beyond what [`Page::decode`] checks, and it
//! looks every source up in its own loan table.

use crate::twod::{Op, Rect};

/// `sex_pdx` style opcode: "OZF1".
pub const OP_FRAME: u64 = 0x4f5a_4631;
/// Display -> PD53: forget source id `arg0` (its offer is about to be withdrawn).
pub const OP_FORGET: u64 = 0x4f5a_4632;
pub const MAGIC: u32 = 0x415a_524f; // "ORZA"
pub const VERSION: u32 = 2;
pub const PAGE_BYTES: usize = 8192;
pub const MAX_SOURCES: usize = 32;
pub const MAX_ITEMS: usize = 200;

/// Answers to OP_FRAME at or above this are errors.
pub const ERROR_FLOOR: u64 = u64::MAX - 15;
pub const BAD_PAGE: u64 = u64::MAX - 1;
pub const UNKNOWN_SOURCE: u64 = u64::MAX - 2;
pub const GPU_LOST: u64 = u64::MAX - 3;
pub const BUSY: u64 = u64::MAX - 4;

/// What a source is, so PD53 can find its loan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SourceKind {
    /// An app pixel page Display offered: `row`, `page` (0, 1, 2 = whole).
    AppPage = 1,
    /// One of Display's own frame spans (`page` = span 0 or 1).
    FrameSpan = 2,
    /// A program's own GPU image (a Vulkan swapchain image): `program` = its pd,
    /// `va` = the NVK object id (MEM_PIN or VRAM_ALLOC answer), `offset` = bytes into
    /// that object, `row` = Display's image slot. PD53 maps it with the service's
    /// share call, never through a Display offer.
    ClientImage = 3,
}

/// A source image: where its pixels are, in loan terms, and their shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub kind: SourceKind,
    pub row: u16,
    pub page: u8,
    /// 0x00RRGGBB opaque (apps) or premultiplied ARGB.
    pub opaque: bool,
    pub width: u16,
    pub height: u16,
    /// Bytes per row; apps paint packed rows (width * 4).
    pub pitch: u32,
    /// Where the page starts in Display's address space: the offer PD53
    /// takes with OP_LEND_SELF (0 for frame spans).
    pub va: u64,
    /// The program whose pixels these are (OP_LEND_SELF's client).
    pub program: u32,
    /// [`SourceKind::ClientImage`]: bytes into the object; 0 otherwise.
    pub offset: u32,
}

/// One item: `source == 0` is a fill with `color`; else layer from source
/// `source - 1` at (`sx`, `sy`) onto `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireItem {
    pub source: u8,
    pub op: Op,
    pub alpha: u8,
    pub dst: Rect,
    pub sx: i32,
    pub sy: i32,
    pub color: u32,
    /// Non-zero: the whole source is stretched to `sw` x `sh` and (`sx`, `sy`)
    /// are positions in the stretched image (free upscaling of a game image
    /// smaller than its window). Zero: 1:1.
    pub sw: u16,
    pub sh: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub sequence: u64,
    /// Frame span (0 or 1) the result goes to.
    pub target: u8,
    /// Rows of the target the frame may change; the rest stays as it is.
    pub clip: Rect,
    pub sources: u8,
    pub items: u16,
}

const H_BYTES: usize = 64;
const S_BYTES: usize = 32;
const I_BYTES: usize = 24;
const I_START: usize = H_BYTES + MAX_SOURCES * S_BYTES;
const _: () = assert!(I_START + MAX_ITEMS * I_BYTES <= PAGE_BYTES);

fn put16(b: &mut [u8], at: usize, v: u16) { b[at..at + 2].copy_from_slice(&v.to_le_bytes()); }
fn put32(b: &mut [u8], at: usize, v: u32) { b[at..at + 4].copy_from_slice(&v.to_le_bytes()); }
fn get16(b: &[u8], at: usize) -> u16 { u16::from_le_bytes([b[at], b[at + 1]]) }
fn get32(b: &[u8], at: usize) -> u32 { u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) }
fn put_rect(b: &mut [u8], at: usize, r: Rect) {
    put16(b, at, r.x as i16 as u16); put16(b, at + 2, r.y as i16 as u16);
    put16(b, at + 4, r.w as u16); put16(b, at + 6, r.h as u16);
}
fn get_rect(b: &[u8], at: usize) -> Rect {
    Rect::new(get16(b, at) as i16 as i32, get16(b, at + 2) as i16 as i32, get16(b, at + 4) as i32, get16(b, at + 6) as i32)
}

/// Writer and checked reader of one scene page.
pub struct Page;

impl Page {
    /// Writes a frame request into `b` (at least [`PAGE_BYTES`]). The sequence
    /// word goes last, after a release fence, so a reader that sees it sees
    /// the rest. Returns false when it does not fit.
    pub fn encode(b: &mut [u8], h: &Header, sources: &[Source], items: &[WireItem]) -> bool {
        if b.len() < PAGE_BYTES || sources.len() > MAX_SOURCES || items.len() > MAX_ITEMS { return false; }
        put32(b, 0, MAGIC);
        put32(b, 4, VERSION);
        b[16] = h.target;
        b[17] = sources.len() as u8;
        put16(b, 18, items.len() as u16);
        put_rect(b, 20, h.clip);
        for (i, s) in sources.iter().enumerate() {
            let at = H_BYTES + i * S_BYTES;
            b[at] = s.kind as u8;
            b[at + 1] = s.page;
            put16(b, at + 2, s.row);
            put16(b, at + 4, s.width);
            put16(b, at + 6, s.height);
            put32(b, at + 8, s.pitch);
            b[at + 12] = s.opaque as u8;
            b[at + 16..at + 24].copy_from_slice(&s.va.to_le_bytes());
            put32(b, at + 24, s.program);
            put32(b, at + 28, s.offset);
        }
        for (i, it) in items.iter().enumerate() {
            let at = I_START + i * I_BYTES;
            b[at] = it.source;
            b[at + 1] = match it.op { Op::Copy => 0, Op::Over => 1 };
            b[at + 2] = it.alpha;
            put_rect(b, at + 4, it.dst);
            put16(b, at + 12, it.sx as i16 as u16);
            put16(b, at + 14, it.sy as i16 as u16);
            put32(b, at + 16, it.color);
            put16(b, at + 20, it.sw);
            put16(b, at + 22, it.sh);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        b[8..16].copy_from_slice(&h.sequence.to_le_bytes());
        true
    }

    /// The frame size Display names (its clip starts at 0,0 and covers the
    /// whole frame), for the caller to check against the span before decode.
    pub fn frame_size(b: &[u8]) -> Option<(u32, u32)> {
        if b.len() < PAGE_BYTES || get32(b, 0) != MAGIC { return None; }
        let r = get_rect(b, 20);
        (r.x == 0 && r.y == 0 && r.w > 0 && r.h > 0).then_some((r.w as u32, r.h as u32))
    }

    /// Checks a copied page; `width`/`height` = the frame span's size. None
    /// for anything malformed, a source used but not declared included.
    pub fn decode(b: &[u8], width: u32, height: u32, sources: &mut [Option<Source>; MAX_SOURCES],
        items: &mut [Option<WireItem>; MAX_ITEMS]) -> Option<Header> {
        if b.len() < PAGE_BYTES || get32(b, 0) != MAGIC || get32(b, 4) != VERSION { return None; }
        let sequence = u64::from_le_bytes(b[8..16].try_into().ok()?);
        let (target, ns, ni) = (b[16], b[17] as usize, get16(b, 18) as usize);
        if target > 1 || ns > MAX_SOURCES || ni > MAX_ITEMS { return None; }
        let frame = Rect::new(0, 0, width as i32, height as i32);
        let clip = get_rect(b, 20).intersect(&frame);
        for (i, slot) in sources.iter_mut().enumerate() {
            *slot = None;
            if i >= ns { continue; }
            let at = H_BYTES + i * S_BYTES;
            let kind = match b[at] {
                1 => SourceKind::AppPage, 2 => SourceKind::FrameSpan, 3 => SourceKind::ClientImage, _ => return None,
            };
            let s = Source { kind, page: b[at + 1], row: get16(b, at + 2), width: get16(b, at + 4),
                height: get16(b, at + 6), pitch: get32(b, at + 8), opaque: b[at + 12] != 0,
                va: u64::from_le_bytes(b[at + 16..at + 24].try_into().ok()?), program: get32(b, at + 24),
                offset: get32(b, at + 28) };
            if s.width == 0 || s.height == 0 || (s.pitch as u64) < s.width as u64 * 4 || s.page > 2 { return None; }
            if s.kind == SourceKind::ClientImage {
                let bytes = (s.pitch as u64).checked_mul(s.height as u64)?;
                if s.program == 0 || s.va == 0 || s.offset % 4096 != 0 || s.pitch % 64 != 0
                    || (s.offset as u64).checked_add(bytes).is_none()
                {
                    return None;
                }
            }
            *slot = Some(s);
        }
        for (i, slot) in items.iter_mut().enumerate() {
            *slot = None;
            if i >= ni { continue; }
            let at = I_START + i * I_BYTES;
            let source = b[at];
            if source as usize > ns { return None; }
            let op = match b[at + 1] { 0 => Op::Copy, 1 => Op::Over, _ => return None };
            let it = WireItem { source, op, alpha: b[at + 2], dst: get_rect(b, at + 4),
                sx: get16(b, at + 12) as i16 as i32, sy: get16(b, at + 14) as i16 as i32, color: get32(b, at + 16),
                sw: get16(b, at + 20), sh: get16(b, at + 22) };
            if it.dst.w < 0 || it.dst.h < 0 { return None; }
            if (it.sw == 0) != (it.sh == 0) || it.sw != 0 && it.source == 0 { return None; }
            *slot = Some(it);
        }
        Some(Header { sequence, target, clip, sources: ns as u8, items: ni as u16 })
    }
}
