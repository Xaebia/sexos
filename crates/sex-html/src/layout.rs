// SPDX-License-Identifier: GPL-3.0-only
//! Layout: styled elements into positioned boxes, then a display list.
//!
//! Normal flow follows CSS 2: block boxes stack with collapsing sibling margins,
//! inline content fills line boxes (greedy breaking, baseline alignment, half-leading,
//! `text-align`), `white-space` is honoured. Tables use the automatic table layout
//! (column widths from min-/max-content), flex containers lay rows with grow, wrap,
//! gap and `justify-content`, and inline blocks, images and form controls are atomic
//! boxes on the line. Floats and positioned boxes stay in normal flow for now.
//! All coordinates are integer pixels.
use crate::dom::{Dom, Kind, NodeId};
use crate::style::{self, Align, Display, Justify, Len, ListStyle, Style, Transform, WhiteSpace, BOTTOM, LEFT, RIGHT, TOP};
use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontKey {
    pub size: i32, pub bold: bool, pub italic: bool, pub mono: bool,
    /// A web font's number (from `@font-face`), 0 for the built-in faces.
    pub face: u8,
}

/// What layout asks of the system: text measurement and image sizes.
pub trait Host {
    /// Advance width of `text` in pixels.
    fn text_width(&self, text: &str, font: FontKey) -> i32;
    /// Ascent above and descent below the baseline, both positive pixels.
    fn metrics(&self, font: FontKey) -> (i32, i32);
    /// Natural size of the image at `src`, when known.
    fn image_size(&self, _src: &str) -> Option<(i32, i32)> { None }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bullet { Disc, Circle, Square }

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Rect { x: i32, y: i32, w: i32, h: i32, color: u32, radius: i32 },
    Text { x: i32, baseline: i32, font: FontKey, color: u32, text: String, underline: bool, strike: bool },
    Image { x: i32, y: i32, w: i32, h: i32, src: String, alt: String, pixelated: bool },
    Bullet { x: i32, y: i32, size: i32, color: u32, kind: Bullet },
}

impl Item {
    pub fn offset(&mut self, dx: i32, dy: i32) {
        match self {
            Item::Rect { x, y, .. } | Item::Image { x, y, .. } | Item::Bullet { x, y, .. } => { *x += dx; *y += dy; }
            Item::Text { x, baseline, .. } => { *x += dx; *baseline += dy; }
        }
    }
    /// Top and bottom pixel rows this item can touch.
    pub fn vertical_span(&self) -> (i32, i32) {
        match self {
            Item::Rect { y, h, .. } | Item::Image { y, h, .. } => (*y, *y + *h),
            Item::Bullet { y, size, .. } => (*y, *y + *size),
            Item::Text { baseline, font, .. } => (*baseline - font.size * 5 / 4, *baseline + font.size / 2),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Something the person can activate: a link, a button, or an element a script listens to.
/// `href` is empty when it is not a link.
pub struct Link { pub x: i32, pub y: i32, pub w: i32, pub h: i32, pub href: String, pub node: NodeId }

pub struct Page {
    pub width: i32,
    pub height: i32,
    pub background: u32,
    pub title: String,
    pub items: Vec<Item>,
    pub links: Vec<Link>,
    /// `id` attributes and the y of their box, for `#fragment` links.
    pub anchors: Vec<(String, i32)>,
    /// Each laid-out element's border box (x, y, width, height), by node; an element
    /// split over lines (a link) has the box around all its parts.
    pub boxes: Vec<Option<[i32; 4]>>,
    /// Each node's paint layer: 0 for normal flow, higher for positioned boxes painted
    /// later (on top), so hit testing can prefer what is drawn on top.
    pub layers: Vec<u32>,
    /// Clip rectangles (x, y, width, height) for `overflow` other than `visible`; entry 0
    /// is unused.
    pub clips: Vec<[i32; 4]>,
    /// Each item's clip (an index into `clips`, 0 for none); empty when nothing clips.
    pub item_clips: Vec<u16>,
    /// `position: sticky` boxes: (box top, box height, `top` inset, bottom of the
    /// containing block). Entry 0 is unused.
    pub stickies: Vec<[i32; 4]>,
    /// Each item's sticky box (an index into `stickies`, 0 for none); empty when none.
    pub item_sticky: Vec<u16>,
    /// Rotated, scaled or skewed boxes: the map from layout to page coordinates,
    /// x' = a x + c y + e, y' = b x + d y + f as [a, b, c, d, e, f] (nested ones already
    /// combined). Entry 0 is unused.
    pub transforms: Vec<[f32; 6]>,
    /// Each item's transform (an index into `transforms`, 0 for none); empty when none.
    pub item_transform: Vec<u16>,
    /// Computed ARIA / semantic accessibility tree for assistive technology and automation.
    pub a11y: crate::a11y_tree::A11yTree,
}

impl Page {
    /// The rectangle item `i` is clipped to, if any.
    pub fn clip_of(&self, i: usize) -> Option<[i32; 4]> {
        match self.item_clips.get(i) { Some(&c) if c > 0 => self.clips.get(c as usize).copied(), _ => None }
    }
    /// How far sticky box `i`'s items move down when the page is scrolled by `scroll`
    /// (with `top` the inset): until the box's top reaches `scroll + top`, then with the
    /// view, never past the bottom of its containing block.
    pub fn sticky_shift(&self, item: usize, scroll: i32) -> i32 {
        let Some(&k) = self.item_sticky.get(item) else { return 0 };
        if k == 0 { return 0; }
        let Some(&[y, h, top, limit]) = self.stickies.get(k as usize) else { return 0 };
        let want = (scroll as i64) + (top as i64) - (y as i64);
        let cap = (limit as i64) - (y as i64) - (h as i64);
        want.min(cap).max(0).min(i32::MAX as i64) as i32
    }
    /// The topmost link under a point, respecting paint layers (`z-index`) and paint order.
    pub fn link_at(&self, x: i32, y: i32) -> Option<&Link> {
        let x64 = x as i64;
        let y64 = y as i64;
        let mut best: Option<(u32, &Link)> = None;
        for l in &self.links {
            if l.w <= 0 || l.h <= 0 { continue; }
            let lx = l.x as i64;
            let ly = l.y as i64;
            if x64 >= lx && x64 < lx + l.w as i64 && y64 >= ly && y64 < ly + l.h as i64 {
                let layer = self.layers.get(l.node).copied().unwrap_or(0);
                if best.is_none_or(|(bl, _)| layer >= bl) {
                    best = Some((layer, l));
                }
            }
        }
        best.map(|(_, l)| l)
    }
}

/// Lays out `dom` (already styled by `styles`) for a viewport `width` pixels wide.
pub fn layout(dom: &Dom, styles: &[Option<Style>], width: i32, host: &dyn Host) -> Page {
    layout_in(dom, styles, width, 0, host)
}

/// Direct-mapped cache over a [`Host`]'s `text_width` and `metrics` calls.
/// Layout measures the same tokens (`" "`, common words, intrinsic + line-break passes)
/// repeatedly; caching avoids redundant glyph/kerning walks per layout pass.
pub struct CachingHost<'a> {
    inner: &'a dyn Host,
    widths: core::cell::RefCell<Vec<WidthSlot>>,
    width_mask: usize,
    metrics: core::cell::RefCell<[(Option<FontKey>, (i32, i32)); 32]>,
}

const WIDTH_CACHE_SLOTS: usize = 2048;
const WIDTH_CACHE_MAX_LEN: usize = 64;

#[derive(Clone, Copy)]
struct WidthSlot {
    font: FontKey,
    width: i32,
    len: u8,
    bytes: [u8; WIDTH_CACHE_MAX_LEN],
}

impl WidthSlot {
    const EMPTY: Self = Self {
        font: FontKey { size: 0, bold: false, italic: false, mono: false, face: 0 },
        width: 0,
        len: 0,
        bytes: [0u8; WIDTH_CACHE_MAX_LEN],
    };
}

#[inline]
fn hash_text_key(text: &str, font: FontKey) -> u64 {
    let font_bits = (font.size as u32 as u64)
        | ((font.bold as u64) << 32)
        | ((font.italic as u64) << 33)
        | ((font.mono as u64) << 34)
        | ((font.face as u64) << 35);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ font_bits.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let b = text.as_bytes();
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    for &x in chunks.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ (h >> 33)
}

#[inline]
fn hash_font_key(font: FontKey) -> usize {
    let v = (font.size as u32)
        ^ ((font.bold as u32) << 12)
        ^ ((font.italic as u32) << 13)
        ^ ((font.mono as u32) << 14)
        ^ ((font.face as u32) << 16);
    ((v.wrapping_mul(0x9e37_79b1)) >> 27) as usize & 31
}

impl<'a> CachingHost<'a> {
    pub fn new(inner: &'a dyn Host) -> Self {
        Self::with_slots(inner, WIDTH_CACHE_SLOTS)
    }

    fn with_slots(inner: &'a dyn Host, slots: usize) -> Self {
        let cap = slots.next_power_of_two().clamp(16, WIDTH_CACHE_SLOTS);
        Self {
            inner,
            widths: core::cell::RefCell::new(alloc::vec![WidthSlot::EMPTY; cap]),
            width_mask: cap - 1,
            metrics: core::cell::RefCell::new([(None, (i32::MIN, i32::MIN)); 32]),
        }
    }
}

impl Host for CachingHost<'_> {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        let bytes = text.as_bytes();
        if bytes.is_empty() { return 0; }
        if bytes.len() > WIDTH_CACHE_MAX_LEN {
            return self.inner.text_width(text, font);
        }
        let hash = hash_text_key(text, font);
        let slot = (hash as usize) & self.width_mask;
        {
            let cache = self.widths.borrow();
            let e = &cache[slot];
            if e.len as usize == bytes.len() && e.font == font && &e.bytes[..bytes.len()] == bytes {
                return e.width;
            }
        }
        let w = self.inner.text_width(text, font);
        let mut cache = self.widths.borrow_mut();
        let e = &mut cache[slot];
        e.font = font;
        e.width = w;
        e.len = bytes.len() as u8;
        e.bytes[..bytes.len()].copy_from_slice(bytes);
        w
    }

    fn metrics(&self, font: FontKey) -> (i32, i32) {
        let slot = hash_font_key(font);
        {
            let cache = self.metrics.borrow();
            if cache[slot].0 == Some(font) {
                return cache[slot].1;
            }
        }
        let m = self.inner.metrics(font);
        self.metrics.borrow_mut()[slot] = (Some(font), m);
        m
    }

    fn image_size(&self, src: &str) -> Option<(i32, i32)> {
        self.inner.image_size(src)
    }
}

/// Lays out for a viewport `width` by `viewport_height` pixels: the box that
/// absolutely positioned and fixed elements without a positioned ancestor place
/// themselves in (0 takes the page's own height).
pub fn layout_in(dom: &Dom, styles: &[Option<Style>], width: i32, viewport_height: i32, host: &dyn Host) -> Page {
    let node_count = dom.nodes.len();
    let cache_slots = (node_count.saturating_mul(4)).next_power_of_two().clamp(128, WIDTH_CACHE_SLOTS);
    let cached_host = CachingHost::with_slots(host, cache_slots);
    let default_style = Style::initial();
    let html = dom.find("html");
    let mut l = Layout {
        dom,
        styles,
        default_style: &default_style,
        host: &cached_host,
        items: Vec::with_capacity(node_count),
        affines: Vec::new(),
        links: Vec::with_capacity(node_count / 8),
        anchors: Vec::new(),
        intrinsic: alloc::vec![None; node_count],
        link_stack: Vec::new(),
        boxes: Vec::with_capacity(node_count / 2),
        abs: Vec::new(),
        positioned: Vec::new(),
        force_height: None,
        def_h: (viewport_height > 0).then_some(viewport_height),
        root: html,
        viewport: (width, viewport_height),
        floats: Vec::new(),
        float_base: 0,
        float_max_bottom: i32::MIN,
        has_clip: false,
        has_sticky: false,
        has_layer: false,
        measuring: false,
        measure_need_baseline: false,
        measure_cache: Vec::new(),
        list_cursor: None,
        shadows: crate::shadow_dom::ShadowDom::from_dom(dom),
        slot_cache: alloc::collections::BTreeMap::new(),
    };
    let body = dom.find("body");
    let mut height = 0;
    if let Some(html) = html {
        let r = l.block(html, 0, 0, width, None);
        height = r.margin_top.saturating_add(r.height).saturating_add(r.margin_bottom);
    }
    let affines = core::mem::take(&mut l.affines);
    let (clips, sticky_marks, transforms, item_clips, item_sticky, item_transform, order, below) =
        if !l.has_clip && !l.has_sticky && affines.is_empty() && !l.has_layer {
            (
                alloc::vec![[0; 4]],
                alloc::vec![([0; 4], 0u32)],
                alloc::vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                0usize,
            )
        } else {
            let (mut tagged, clips, sticky_marks, transforms) = resolve_clips(core::mem::take(&mut l.items), &affines);
            let (order, below) = if l.has_layer { layer_order(&mut tagged) } else { (Vec::new(), 0) };
            let item_clips: Vec<u16> = if clips.len() > 1 { tagged.iter().map(|t| t.1 as u16).collect() } else { Vec::new() };
            let item_sticky: Vec<u16> = if sticky_marks.len() > 1 { tagged.iter().map(|t| (t.1 >> 16) as u16).collect() } else { Vec::new() };
            let item_transform: Vec<u16> = if transforms.len() > 1 { tagged.iter().map(|t| (t.1 >> 32) as u16).collect() } else { Vec::new() };
            l.items = tagged.into_iter().map(|t| t.0).collect();
            (clips, sticky_marks, transforms, item_clips, item_sticky, item_transform, order, below)
        };
    // Ranks in paint order: layers under normal flow, normal flow itself, then the rest.
    let layers: Vec<u32> = if l.positioned.is_empty() {
        alloc::vec![0; node_count]
    } else {
        let flow_rank = below as u32;
        let max_seq = l.positioned.iter().map(|&(_, s)| s as usize + 1).max().unwrap_or(0);
        let mut slot_of: Vec<u32> = alloc::vec![u32::MAX; max_seq];
        for (i, &q) in order.iter().enumerate() {
            if let Some(slot) = slot_of.get_mut(q as usize) {
                if *slot == u32::MAX {
                    *slot = i as u32;
                }
            }
        }
        let mut rank: Vec<u32> = alloc::vec![u32::MAX; node_count];
        for &(n, seq) in &l.positioned {
            let i = slot_of[seq as usize];
            if i != u32::MAX {
                rank[n] = if (i as usize) < below { i } else { i + 1 };
            }
        }
        let mut layers = alloc::vec![flow_rank; node_count];
        let mut stack: Vec<(NodeId, u32)> = Vec::with_capacity(64);
        for root_id in 0..node_count {
            if dom.nodes[root_id].parent.is_none() {
                stack.push((root_id, flow_rank));
            }
        }
        while let Some((n, inherited)) = stack.pop() {
            let cur = if rank[n] != u32::MAX { rank[n] } else { inherited };
            layers[n] = cur;
            for &c in &dom.nodes[n].children {
                stack.push((c, cur));
            }
        }
        layers
    };
    let bg = |n: Option<NodeId>| n.and_then(|n| styles.get(n)).and_then(|s| s.as_ref()).map_or(0, |s| s.background);
    let background = match (bg(html), bg(body)) { (h, _) if h >> 24 != 0 => h, (_, b) if b >> 24 != 0 => b, _ => 0xFFFF_FFFF };
    // The root's background paints the whole canvas, not just its box.
    if let Some(Item::Rect { color, .. }) = l.items.iter_mut().find(|i| matches!(i, Item::Rect { .. })) { if *color == background { *color = 0; } }
    let title = dom.find("title").map(|t| collapse(&dom.text_content(t))).unwrap_or_default();
    let mut boxes: Vec<Option<[i32; 4]>> = alloc::vec![None; node_count];
    let mut put = |n: NodeId, r: [i32; 4]| if let Some(b) = boxes.get_mut(n) {
        *b = Some(match *b {
            None => r,
            Some(o) => {
                let (x0, y0) = (o[0].min(r[0]), o[1].min(r[1]));
                [
                    x0,
                    y0,
                    o[0].saturating_add(o[2]).max(r[0].saturating_add(r[2])).saturating_sub(x0),
                    o[1].saturating_add(o[3]).max(r[1].saturating_add(r[3])).saturating_sub(y0),
                ]
            }
        });
    };
    for (n, r) in l.boxes { put(n, r); }
    for k in &l.links { put(k.node, [k.x, k.y, k.w, k.h]); }
    // A definite root/body height does not truncate visible overflow (for
    // example Wikipedia's viewport-height root). Accumulate descendant extents
    // in tree order, stopping at clipping boxes and fixed-position subtrees.
    // Use tree traversal rather than arena order: scripts can reparent nodes.
    if let Some(root) = html {
        let mut order = Vec::with_capacity(node_count / 2 + 1);
        order.push(root);
        let mut i = 0;
        while i < order.len() {
            let n = order[i];
            for &c in &dom.nodes[n].children {
                if matches!(dom.nodes[c].kind, Kind::Element { .. }) {
                    order.push(c);
                }
            }
            i += 1;
        }
        let mut bottoms: Vec<i32> = boxes.iter().map(|b| b.map_or(0, |b| b[1].saturating_add(b[3]))).collect();
        for &n in order.iter().rev() {
            let s = styles.get(n).and_then(|s| s.as_ref());
            if s.map_or(false, |s| s.position == style::Position::Fixed) { continue; }
            let mut bottom = bottoms[n];
            if n != root && s.map_or(false, |s| s.overflow_clip) {
                if let Some(b) = boxes[n] { bottom = bottom.min(b[1].saturating_add(b[3])); }
            }
            if n == root { height = height.max(bottom); }
            else if let Some(parent) = dom.nodes[n].parent { bottoms[parent] = bottoms[parent].max(bottom); }
        }
    }
    // A sticky box stops at the bottom of its containing block.
    let stickies: Vec<[i32; 4]> = sticky_marks.into_iter().map(|([y, h, top, _], parent)| {
        let limit = boxes.get(parent as usize).copied().flatten().map_or(height, |b| b[1].saturating_add(b[3]));
        [y, h, top, limit.max(y.saturating_add(h))]
    }).collect();
    let a11y = crate::a11y_tree::A11yTree::build_from_nodes(dom, Some(styles));
    Page { width, height, background: background | 0xFF00_0000, title, items: l.items, links: l.links, anchors: l.anchors, boxes, layers, clips, item_clips, stickies, item_sticky, transforms, item_transform, a11y }
}

/// Parses, styles and lays out a whole page.
pub fn render(html: &str, width: i32, viewport_height: i32, host: &dyn Host) -> Page {
    let dom = crate::parse::parse(html);
    let styles = crate::styles(&dom, &[], width, viewport_height);
    layout(&dom, &styles, width, host)
}

fn collapse(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut needs = false;
    let mut prev_space = true;
    for &b in bytes {
        if b == b' ' {
            if prev_space { needs = true; break; }
            prev_space = true;
        } else if b.is_ascii_whitespace() {
            needs = true;
            break;
        } else {
            prev_space = false;
        }
    }
    if !needs && !prev_space {
        return String::from(s);
    }
    let mut out = String::with_capacity(s.len());
    for w in s.split_ascii_whitespace() { if !out.is_empty() { out.push(' '); } out.push_str(w); }
    out
}

/// Elements whose content is not their children: drawn at their own (or intrinsic) size.
const REPLACED: &[&str] = &["img", "svg", "canvas", "video", "audio", "iframe", "object", "embed", "input", "select", "textarea"];

/// A 1-based (negative: from the end) grid line as a 0-based column index.
fn line_index(line: i32, n: usize) -> usize {
    let n = n as i32;
    (if line > 0 { line - 1 } else { n + 1 + line }).clamp(0, n) as usize
}

#[inline]
fn round_f32(v: f32) -> i32 {
    if !v.is_finite() { return 0; }
    if v >= 0.0 {
        (v + 0.5).min(i32::MAX as f32) as i32
    } else {
        (v - 0.5).max(i32::MIN as f32) as i32
    }
}

const MEASURE_CACHE_SLOTS: usize = 512;
const MEASURE_CACHE_MASK: usize = MEASURE_CACHE_SLOTS - 1;

#[derive(Clone, Copy)]
struct MeasureSlot {
    occupied: bool,
    node: NodeId,
    cw: i32,
    force_w: Option<i32>,
    def_h: Option<i32>,
    force_h: Option<i32>,
    need_baseline: bool,
    height: i32,
    first_baseline: Option<i32>,
}

impl MeasureSlot {
    const EMPTY: Self = Self {
        occupied: false,
        node: 0,
        cw: 0,
        force_w: None,
        def_h: None,
        force_h: None,
        need_baseline: false,
        height: 0,
        first_baseline: None,
    };
}

#[inline]
fn hash_measure_key(node: NodeId, cw: i32, force_w: Option<i32>, def_h: Option<i32>, force_h: Option<i32>) -> usize {
    let mut h = (node as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (cw as u32 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ force_w.unwrap_or(i32::MIN) as u32 as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ def_h.unwrap_or(i32::MIN) as u32 as u64).wrapping_mul(0x0000_0100_0000_01b3);
    h = (h ^ force_h.unwrap_or(i32::MIN) as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h ^ (h >> 33)) as usize) & MEASURE_CACHE_MASK
}

struct BlockResult { height: i32, margin_top: i32, margin_bottom: i32, first_baseline: Option<i32>, width: i32 }

struct Layout<'a> {
    dom: &'a Dom,
    styles: &'a [Option<Style>],
    default_style: &'a Style,
    host: &'a dyn Host,
    items: Vec<Item>,
    /// Maps of rotated, scaled or skewed boxes, by `TRANSFORM_BEGIN` markers.
    affines: Vec<[f32; 6]>,
    links: Vec<Link>,
    anchors: Vec<(String, i32)>,
    intrinsic: Vec<Option<(i32, i32)>>,
    link_stack: Vec<usize>,
    boxes: Vec<(NodeId, [i32; 4])>,
    /// Absolutely positioned and fixed boxes waiting for their containing block, with
    /// their static position.
    abs: Vec<(NodeId, i32, i32)>,
    /// Positioned elements and their layer sequence numbers.
    positioned: Vec<(NodeId, u32)>,
    /// The border-box height the next block takes (an absolute box between top and bottom).
    force_height: Option<i32>,
    /// The definite height percentage heights resolve against: the containing block's
    /// content height when it has one (the viewport for the root), else none.
    def_h: Option<i32>,
    root: Option<NodeId>,
    viewport: (i32, i32),
    /// Floats placed so far (margin boxes); those from `float_base` on belong to the
    /// block formatting context being laid out.
    floats: Vec<FloatBox>,
    float_base: usize,
    /// Maximum bottom y across `floats[float_base..]` (`i32::MIN` when empty).
    float_max_bottom: i32,
    shadows: crate::shadow_dom::ShadowDom,
    slot_cache: alloc::collections::BTreeMap<NodeId, crate::shadow_dom::SlotAssignment>,
    has_clip: bool,
    has_sticky: bool,
    has_layer: bool,
    /// True inside flex/grid height measurement probes: skips emitting display items,
    /// links, boxes, anchors, and markers while computing exact height & baseline.
    measuring: bool,
    /// Whether the active measurement probe requires `first_baseline`.
    measure_need_baseline: bool,
    /// Memoization table for `measure_element_block` eliminating O(2^D) nested flex/grid reflow.
    measure_cache: Vec<MeasureSlot>,
    /// Amortized O(1) cursor for ordered-list (`<ol>`) item ordinals: `(parent, next_child_idx, next_ordinal)`.
    list_cursor: Option<(NodeId, usize, i32)>,
}

#[derive(Clone, Copy)]
struct FloatBox { left: bool, x: i32, y: i32, w: i32, h: i32 }

/// Layer markers: positioned boxes paint in their own layer, ordered by `z-index`.
/// A marker is a zero-size rectangle with `w` set to one of these; `h` holds the
/// z-index and `color` the sequence number. Markers move with the items between them
/// (into inline blocks, flex and table shifts) and are removed before painting.
const LAYER_BEGIN: i32 = i32::MIN;
const LAYER_BEGIN_AUTO: i32 = i32::MIN + 1;
const LAYER_END: i32 = i32::MIN + 2;
/// Clip markers, the same way: a box with `overflow` other than `visible` clips what is
/// between them to its padding box (x, y, `radius` wide, `h` high).
const CLIP_BEGIN: i32 = i32::MIN + 3;
const CLIP_END: i32 = i32::MIN + 4;
/// Sticky markers: the box's top in `y`, height in `radius`, `top` inset in `h`, and
/// the node of its containing block in `color`.
const STICKY_BEGIN: i32 = i32::MIN + 5;
const STICKY_END: i32 = i32::MIN + 6;
/// Transform markers: `color` is the index of the box's map in `Layout::affines`.
const TRANSFORM_BEGIN: i32 = i32::MIN + 7;
const TRANSFORM_END: i32 = i32::MIN + 8;

/// Offsets a slice of items by `(dx, dy)` while keeping `TRANSFORM_BEGIN` affine
/// indices intact and shifting their transform origins by `(dx, dy)`.
#[inline]
fn offset_items(items: &mut [Item], affines: &mut [[f32; 6]], dx: i32, dy: i32) {
    let (fdx, fdy) = (dx as f32, dy as f32);
    for it in items {
        if let Item::Rect { w: TRANSFORM_BEGIN, color, .. } = *it {
            if let Some(m) = affines.get_mut(color as usize) {
                m[4] += fdx - m[0] * fdx - m[2] * fdy;
                m[5] += fdy - m[1] * fdx - m[3] * fdy;
            }
            continue;
        }
        it.offset(dx, dy);
    }
}

/// `p` after `q`: the map that applies `q` first.
fn compose(p: [f32; 6], q: [f32; 6]) -> [f32; 6] {
    [p[0] * q[0] + p[2] * q[1], p[1] * q[0] + p[3] * q[1], p[0] * q[2] + p[2] * q[3], p[1] * q[2] + p[3] * q[3],
     p[0] * q[4] + p[2] * q[5] + p[4], p[1] * q[4] + p[3] * q[5] + p[5]]
}

fn marker(item: &Item) -> Option<(i32, i32, u32)> {
    match *item { Item::Rect { w, h, color, .. } if w <= LAYER_END => Some((w, h, color)), _ => None }
}

/// Turns clip markers into a clip index on each item, and the clip rectangles (nested
/// clips intersect).
fn resolve_clips(items: Vec<Item>, affines: &[[f32; 6]]) -> (Vec<(Item, u64)>, Vec<[i32; 4]>, Vec<([i32; 4], u32)>, Vec<[f32; 6]>) {
    let mut transforms = alloc::vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]];
    let mut turned: Vec<u16> = Vec::new();
    let mut clips = alloc::vec![[0; 4]];
    let mut stack: Vec<u16> = Vec::new();
    let mut stickies = alloc::vec![([0; 4], 0u32)];
    let mut sticky: Vec<u16> = Vec::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Item::Rect { x, y, w: CLIP_BEGIN, h, radius, .. } => {
                let mut r = [x, y, radius.max(0), h.max(0)];
                if let Some(&top) = stack.last() {
                    let o = clips[top as usize];
                    let (x0, y0) = (r[0].max(o[0]), r[1].max(o[1]));
                    let (x1, y1) = ((r[0] + r[2]).min(o[0] + o[2]), (r[1] + r[3]).min(o[1] + o[3]));
                    r = [x0, y0, (x1 - x0).max(0), (y1 - y0).max(0)];
                }
                if clips.len() < u16::MAX as usize { clips.push(r); }
                stack.push((clips.len() - 1) as u16);
            }
            Item::Rect { w: CLIP_END, .. } => { stack.pop(); }
            Item::Rect { y, w: STICKY_BEGIN, h, radius, color, .. } => {
                if stickies.len() < u16::MAX as usize { stickies.push(([y, radius, h, 0], color)); }
                sticky.push((stickies.len() - 1) as u16);
            }
            Item::Rect { w: STICKY_END, .. } => { sticky.pop(); }
            Item::Rect { w: TRANSFORM_BEGIN, color, .. } => {
                let own = affines.get(color as usize).copied().unwrap_or(transforms[0]);
                let m = match turned.last() { Some(&t) => compose(transforms[t as usize], own), None => own };
                if transforms.len() < u16::MAX as usize { transforms.push(m); }
                turned.push((transforms.len() - 1) as u16);
            }
            Item::Rect { w: TRANSFORM_END, .. } => { turned.pop(); }
            item => out.push((item, stack.last().copied().unwrap_or(0) as u64 | (sticky.last().copied().unwrap_or(0) as u64) << 16 | (turned.last().copied().unwrap_or(0) as u64) << 32)),
        }
    }
    (out, clips, stickies, transforms)
}

/// Moves each layer's items after normal flow, ordered by stacking context and
/// z-index (negative z-indexes under normal flow), and drops the markers. Returns
/// the layers' sequence numbers in paint order and how many paint under normal flow.
fn layer_order(items: &mut Vec<(Item, u64)>) -> (Vec<u32>, usize) {
    let total_in = items.len();
    // Each layer: its sort key (the path of (z, seq) through enclosing stacking
    // contexts) and its items.
    let mut layers: Vec<(Vec<(i32, u32)>, Vec<(Item, u64)>)> = Vec::new();
    let mut flow: Vec<(Item, u64)> = Vec::with_capacity(total_in);
    // Open layers: index into `layers`, and whether it starts a stacking context.
    let mut open: Vec<(usize, bool)> = Vec::new();
    // Stack of currently open stacking-context indices in `layers` for O(1) lookup.
    let mut open_ctx: Vec<usize> = Vec::new();
    for item in core::mem::take(items) {
        match marker(&item.0) {
            Some((kind, z, seq)) if kind != LAYER_END => {
                let mut key = open_ctx.last().map(|&idx| layers[idx].0.clone()).unwrap_or_default();
                key.push((if kind == LAYER_BEGIN { z } else { 0 }, seq));
                let idx = layers.len();
                layers.push((key, Vec::new()));
                let is_ctx = kind == LAYER_BEGIN;
                open.push((idx, is_ctx));
                if is_ctx {
                    open_ctx.push(idx);
                }
            }
            Some(_) => {
                if let Some((_, is_ctx)) = open.pop() {
                    if is_ctx {
                        open_ctx.pop();
                    }
                }
            }
            None => match open.last() { Some(&(i, _)) => layers[i].1.push(item), None => flow.push(item) },
        }
    }
    if layers.is_empty() {
        *items = flow;
        return (Vec::new(), 0);
    }
    let mut order: Vec<usize> = (0..layers.len()).collect();
    order.sort_by(|&a, &b| layers[a].0.cmp(&layers[b].0));
    let seqs: Vec<u32> = order.iter().map(|&i| layers[i].0.last().map_or(0, |e| e.1)).collect();
    let (below, above): (Vec<usize>, Vec<usize>) = order.into_iter().partition(|&i| layers[i].0[0].0 < 0);
    let below_count = below.len();
    let mut out = Vec::with_capacity(total_in);
    // The root's background stays first.
    let mut flow = flow.into_iter();
    if let Some(first) = flow.next() { out.push(first); }
    for i in below { out.append(&mut layers[i].1); }
    out.extend(flow);
    for i in above { out.append(&mut layers[i].1); }
    *items = out;
    (seqs, below_count)
}

/// One unbreakable thing on a line.
enum Piece<'a> {
    Word { text: Cow<'a, str>, font: FontKey, color: u32, underline: bool, strike: bool, link: Option<NodeId>, bg: u32, width: i32, shift: i32 },
    Space { width: i32, breakable: bool, font: FontKey, color: u32, underline: bool, link: Option<NodeId>, bg: u32 },
    Break,
    Atomic { items: Vec<Item>, links: Vec<Link>, boxes: Vec<(NodeId, [i32; 4])>, width: i32, height: i32, link: Option<NodeId> },
    Gap(i32),
    /// An `id` (or `<a name>`) inside the line: where a `#fragment` link scrolls to.
    Anchor(String),
    /// Where an inline element (a `span`, `em`...) starts and ends: its fragments
    /// on each line become its box, for hit testing.
    Open(NodeId),
    Close(NodeId),
    /// An absolutely positioned or fixed element: out of the line, but placed from here
    /// when it gives no offsets.
    Abs(NodeId),
}

impl Piece<'_> {
    fn width(&self) -> i32 {
        match self { Piece::Word { width, .. } | Piece::Space { width, .. } | Piece::Atomic { width, .. } | Piece::Gap(width) => *width, Piece::Break | Piece::Anchor(_) | Piece::Open(_) | Piece::Close(_) | Piece::Abs(_) => 0 }
    }
}

fn font_of(s: &Style) -> FontKey {
    let key = FontKey { size: s.font_size.max(1), bold: s.bold, italic: s.italic, mono: s.mono, face: 0 };
    match style::web_face(s.family, s.bold, s.italic) {
        // A real bold or italic face is not made bold or slanted again.
        Some((face, bold, italic)) => FontKey { face, bold: s.bold && !bold, italic: s.italic && !italic, mono: false, ..key },
        None => key,
    }
}

fn sum_h(s: &Style, cw: i32) -> (i32, i32, i32) {
    // margins, border+padding (left + right)
    let m = s.margin[LEFT].or_zero(cw).saturating_add(s.margin[RIGHT].or_zero(cw));
    let bp = s.border[LEFT]
        .saturating_add(s.border[RIGHT])
        .saturating_add(s.padding[LEFT].or_zero(cw))
        .saturating_add(s.padding[RIGHT].or_zero(cw));
    (m, bp, m.saturating_add(bp))
}

impl<'a> Layout<'a> {
    #[inline]
    fn style(&self, n: NodeId) -> Option<&'a Style> { self.styles.get(n).and_then(|s| s.as_ref()) }

    #[inline]
    fn style_or_default(&self, n: NodeId) -> &'a Style { self.style(n).unwrap_or(self.default_style) }

    fn display(&self, n: NodeId) -> Display {
        match &self.dom.nodes[n].kind {
            Kind::Text(_) => Display::Inline,
            Kind::Element { .. } => self.style(n).map_or(Display::None, |s| s.display),
            Kind::Document => Display::Block,
        }
    }

    fn is_block(&self, n: NodeId) -> bool {
        let d = self.display(n);
        if d == Display::Contents { return self.dom.nodes[n].children.iter().any(|&c| self.is_block(c)); }
        self.style(n).map_or(false, |s| s.is_block_level())
    }

    /// Absolutely positioned or fixed: out of normal flow.
    fn out_of_flow(&self, n: NodeId) -> bool {
        matches!(self.dom.nodes[n].kind, Kind::Element { .. }) && self.style(n).map_or(false, |s| s.display != Display::None && matches!(s.position, style::Position::Absolute | style::Position::Fixed))
    }

    /// Lays out a block-level box whose margin box starts at (`x`, `y`) inside a
    /// containing block `cw` wide. `force_width` sets the border-box width (flex items, cells).
    /// Positioned boxes get their own paint layer, relative ones are offset, and
    /// boxes positioned inside them are placed once their size is known.
    fn block(&mut self, n: NodeId, x: i32, y: i32, cw: i32, force_width: Option<i32>) -> BlockResult {
        if self.measuring {
            return self.block_inner(n, x, y, cw, force_width);
        }
        let s = self.style_or_default(n);
        let has_linear = s.linear.is_some();
        if let Some((tx, ty)) = s.translate {
            let t_slot = if has_linear {
                let slot = self.items.len();
                self.items.push(Item::Rect { x: 0, y: 0, w: TRANSFORM_BEGIN, h: 0, color: 0, radius: 0 });
                Some(slot)
            } else {
                None
            };
            let (i0, l0, b0, a0) = (self.items.len(), self.links.len(), self.boxes.len(), self.anchors.len());
            let r = self.block_faded(n, x, y, cw, force_width);
            let own_w = r.width - s.margin[LEFT].or_zero(cw) - s.margin[RIGHT].or_zero(cw);
            let (dx, dy) = (tx.or_zero(own_w), ty.or_zero(r.height));
            self.shift(i0, l0, b0, a0, dx, dy);
            if let Some(slot) = t_slot { self.turn(n, slot, b0, x, y, &r); }
            return r;
        }
        if has_linear {
            let t_slot = self.items.len();
            let b0 = self.boxes.len();
            self.items.push(Item::Rect { x: 0, y: 0, w: TRANSFORM_BEGIN, h: 0, color: 0, radius: 0 });
            let r = self.block_faded(n, x, y, cw, force_width);
            self.turn(n, t_slot, b0, x, y, &r);
            return r;
        }
        self.block_faded(n, x, y, cw, force_width)
    }

    /// Patches the pre-reserved `TRANSFORM_BEGIN` placeholder at `t_slot` and appends `TRANSFORM_END`
    /// in O(1) without shifting `self.items`.
    fn turn(&mut self, n: NodeId, t_slot: usize, b0: usize, x: i32, y: i32, r: &BlockResult) {
        let s = self.style_or_default(n);
        let Some([a, b, c, d]) = s.linear else { return };
        let [bx, by, bw, bh] = self.boxes[b0..].iter().rev().find(|(m, _)| *m == n)
            .or_else(|| self.boxes[..b0].iter().rev().find(|(m, _)| *m == n))
            .map_or([x, y + r.margin_top, r.width, r.height], |(_, b)| *b);
        let (ox, oy) = ((bx + s.origin.0.or_zero(bw)) as f32, (by + s.origin.1.or_zero(bh)) as f32);
        // About the origin: p' = o + L (p - o).
        let idx = self.affines.len() as u32;
        self.affines.push([a, b, c, d, ox - a * ox - c * oy, oy - b * ox - d * oy]);
        self.items[t_slot] = Item::Rect { x: 0, y: 0, w: TRANSFORM_BEGIN, h: 0, color: idx, radius: 0 };
        self.items.push(Item::Rect { x: 0, y: 0, w: TRANSFORM_END, h: 0, color: 0, radius: 0 });
    }

    fn block_faded(&mut self, n: NodeId, x: i32, y: i32, cw: i32, force_width: Option<i32>) -> BlockResult {
        let s = self.style_or_default(n);
        if s.opacity < 255 {
            // Everything the box paints fades with it (nested opacities multiply).
            let i0 = self.items.len();
            let r = self.block_positioned(n, x, y, cw, force_width);
            let a = s.opacity as u32;
            for it in &mut self.items[i0..] {
                match it {
                    Item::Rect { w, color, .. } if *w > TRANSFORM_END => *color = (*color & 0x00FF_FFFF) | (((*color >> 24) * a / 255) << 24),
                    Item::Text { color, .. } | Item::Bullet { color, .. } => *color = (*color & 0x00FF_FFFF) | (((*color >> 24) * a / 255) << 24),
                    Item::Image { w, h, .. } if a < 128 => { *w = 0; *h = 0; }
                    _ => {}
                }
            }
            return r;
        }
        self.block_positioned(n, x, y, cw, force_width)
    }

    fn block_positioned(&mut self, n: NodeId, x: i32, y: i32, cw: i32, force_width: Option<i32>) -> BlockResult {
        let s = self.style_or_default(n);
        let positioned = s.position != style::Position::Static;
        let is_root = self.root == Some(n);
        if !positioned && !is_root { return self.block_inner(n, x, y, cw, force_width); }
        let sticky_top = if s.position == style::Position::Sticky {
            s.inset[TOP].resolve(self.viewport.1.max(0))
        } else {
            None
        };
        // Pre-reserve sticky marker slot before LAYER_BEGIN to avoid O(N) Vec::insert.
        let sticky_slot = if let Some(top) = sticky_top {
            let parent = self.dom.nodes[n].parent.unwrap_or(n) as u32;
            let slot = self.items.len();
            self.has_sticky = true;
            self.items.push(Item::Rect { x: 0, y: 0, w: STICKY_BEGIN, h: top, color: parent, radius: 0 });
            Some((slot, top, parent))
        } else {
            None
        };
        let (i0, l0, b0, a0) = (self.items.len(), self.links.len(), self.boxes.len(), self.anchors.len());
        let abs_mark = self.abs.len();
        let seq = self.positioned.len() as u32;
        if positioned {
            self.positioned.push((n, seq));
            self.has_layer = true;
            let (kind, z) = match s.z_index { Some(z) => (LAYER_BEGIN, z), None => (LAYER_BEGIN_AUTO, 0) };
            self.items.push(Item::Rect { x: 0, y: 0, w: kind, h: z, color: seq, radius: 0 });
        }
        let r = self.block_inner(n, x, y, cw, force_width);
        // Boxes positioned inside: this box's padding box holds them (the viewport, for
        // the root and for fixed boxes).
        if self.abs.len() > abs_mark {
            let mut pending: Vec<(NodeId, i32, i32)> = self.abs.drain(abs_mark..).collect();
            let found_box = self.boxes[b0..].iter().rev().find(|(b, _)| *b == n)
                .or_else(|| self.boxes[..b0].iter().rev().find(|(b, _)| *b == n));
            let pad = found_box.map(|(_, b)| [b[0] + s.border[LEFT], b[1] + s.border[TOP], b[2] - s.border[LEFT] - s.border[RIGHT], b[3] - s.border[TOP] - s.border[BOTTOM]]);
            let view = [0, 0, self.viewport.0, if self.viewport.1 > 0 { self.viewport.1 } else { r.height }];
            // This box's overflow clip closed with its content; its absolute boxes (not fixed
            // ones) are clipped to the same padding box.
            let clip = (s.overflow_clip && !is_root).then_some(pad).flatten();
            let mut clipping = false;
            // Placing an absolute subtree can discover fixed descendants that bubble
            // back to the root. Visit them before the next sibling, rather than losing
            // the newly queued boxes after a one-shot drain. Each DOM node can be
            // placed at most once in a valid tree; cap even malformed work at that size.
            pending.reverse();
            for _ in 0..self.dom.nodes.len() {
                let Some((c, sx, sy)) = pending.pop() else { break };
                let fixed = self.style(c).map_or(false, |cs| cs.position == style::Position::Fixed);
                if is_root {
                    self.place_abs(c, sx, sy, view);
                    let next = pending.len();
                    pending.extend(self.abs.drain(abs_mark..));
                    pending[next..].reverse();
                }
                else if fixed { self.abs.push((c, sx, sy)); }
                else {
                    if let (Some([px, py, pw, ph]), false) = (clip, clipping) {
                        self.has_clip = true;
                        self.items.push(Item::Rect { x: px, y: py, w: CLIP_BEGIN, h: ph, color: 0, radius: pw });
                        clipping = true;
                    }
                    self.place_abs(c, sx, sy, pad.unwrap_or(view));
                }
            }
            if clipping { self.items.push(Item::Rect { x: 0, y: 0, w: CLIP_END, h: 0, color: 0, radius: 0 }); }
        }
        if matches!(s.position, style::Position::Relative | style::Position::Sticky) {
            let dx = s.inset[LEFT].resolve(cw).or_else(|| s.inset[RIGHT].resolve(cw).map(|v| -v)).unwrap_or(0);
            let dy = s.inset[TOP].resolve(0).or_else(|| s.inset[BOTTOM].resolve(0).map(|v| -v)).unwrap_or(0);
            if s.position == style::Position::Relative && (dx != 0 || dy != 0) { self.shift(i0, l0, b0, a0, dx, dy); }
        }
        // Sticky to the top: patches the pre-reserved marker in O(1).
        if let Some((slot, top, parent)) = sticky_slot {
            let found_box = self.boxes[b0..].iter().rev().find(|(b, _)| *b == n)
                .or_else(|| self.boxes[..b0].iter().rev().find(|(b, _)| *b == n));
            let (by, bh) = found_box.map_or((y + r.margin_top, r.height), |(_, b)| (b[1], b[3]));
            self.items[slot] = Item::Rect { x: 0, y: by, w: STICKY_BEGIN, h: top, color: parent, radius: bh };
            self.items.push(Item::Rect { x: 0, y: 0, w: STICKY_END, h: 0, color: 0, radius: 0 });
        }
        if positioned { self.items.push(Item::Rect { x: 0, y: 0, w: LAYER_END, h: 0, color: seq, radius: 0 }); }
        r
    }

    /// Moves everything laid out since the given list lengths.
    fn shift(&mut self, i0: usize, l0: usize, b0: usize, a0: usize, dx: i32, dy: i32) {
        offset_items(&mut self.items[i0..], &mut self.affines, dx, dy);
        for l in &mut self.links[l0..] { l.x += dx; l.y += dy; }
        for (_, b) in &mut self.boxes[b0..] { b[0] += dx; b[1] += dy; }
        for (_, y) in &mut self.anchors[a0..] { *y += dy; }
    }

    /// The free span [left, right) of the line from `x` to `x + w` between `y` and `y + h`,
    /// beside this formatting context's floats.
    #[inline]
    fn band(&self, x: i32, w: i32, y: i32, h: i32) -> (i32, i32) {
        if self.floats.len() == self.float_base || y >= self.float_max_bottom {
            return (x, x + w);
        }
        let (mut l, mut r) = (x, x + w);
        let y_end = y.saturating_add(h.max(1));
        for f in &self.floats[self.float_base..] {
            if f.y >= y_end || f.y + f.h <= y { continue; }
            if f.left { l = l.max(f.x + f.w); } else { r = r.min(f.x); }
        }
        (l, r)
    }

    /// Lays a float out and puts it against the left or right side as high as it fits,
    /// at `y` or below.
    fn place_float(&mut self, n: NodeId, cx: i32, cw: i32, y: i32) {
        let s = self.style_or_default(n);
        let left = s.float == style::Float::Left;
        let (i0, l0, b0, a0) = (self.items.len(), self.links.len(), self.boxes.len(), self.anchors.len());
        let r = self.block(n, 0, 0, cw, None);
        let (fw, fh) = (r.width, r.margin_top + r.height + r.margin_bottom);
        // A float is no higher than the floats before it.
        let mut fy = self.floats[self.float_base..].iter().map(|f| f.y).fold(y, i32::max);
        if s.clear != 0 {
            if let Some(b) = self.floats[self.float_base..].iter().filter(|f| s.clear & if f.left { 1 } else { 2 } != 0).map(|f| f.y + f.h).max() { fy = fy.max(b); }
        }
        loop {
            let (l, rr) = self.band(cx, cw, fy, fh);
            if rr - l >= fw || (l == cx && rr == cx + cw) { break; }
            // Move below the first float in the way.
            let next = self.floats[self.float_base..].iter().filter(|f| f.y < fy + fh.max(1) && f.y + f.h > fy).map(|f| f.y + f.h).min();
            match next { Some(b) if b > fy => fy = b, _ => break }
        }
        let (l, rr) = self.band(cx, cw, fy, fh);
        let fx = if left { l } else { rr - fw };
        if !self.measuring {
            self.shift(i0, l0, b0, a0, fx, fy + r.margin_top);
        }
        self.float_max_bottom = self.float_max_bottom.max(fy.saturating_add(fh));
        self.floats.push(FloatBox { left, x: fx, y: fy, w: fw, h: fh });
    }

    /// Places an absolutely positioned box in containing block `cb` (x, y, w, h) by its
    /// offsets, or at its static position (`sx`, `sy`) along an axis that has none.
    fn place_abs(&mut self, n: NodeId, sx: i32, sy: i32, cb: [i32; 4]) {
        let s = self.style_or_default(n);
        let [cx, cy, cw, ch] = cb;
        let (ml, mr) = (s.margin[LEFT].or_zero(cw), s.margin[RIGHT].or_zero(cw));
        let (mt, mb) = (s.margin[TOP].or_zero(cw), s.margin[BOTTOM].or_zero(cw));
        let (l, r) = (s.inset[LEFT].resolve(cw), s.inset[RIGHT].resolve(cw));
        let (t, b) = (s.inset[TOP].resolve(ch), s.inset[BOTTOM].resolve(ch));
        let width = match (s.width, l, r) { (Len::Auto, Some(l), Some(r)) => Some((cw - l - r - ml - mr).max(0)), _ => None };
        if let (Len::Auto, Some(t), Some(b)) = (s.height, t, b) { self.force_height = Some((ch - t - b - mt - mb).max(0)); }
        let (i0, l0, b0, a0) = (self.items.len(), self.links.len(), self.boxes.len(), self.anchors.len());
        let x0 = l.map_or(sx, |l| cx + l);
        let saved_h = core::mem::replace(&mut self.def_h, Some(ch));
        let res = self.block(n, x0, 0, cw, width);
        self.def_h = saved_h;
        self.force_height = None;
        let dx = match (l, r) { (None, Some(r)) => cx + cw - r - res.width - x0, _ => 0 };
        let dy = match (t, b) {
            (Some(t), _) => cy + t + mt,
            (None, Some(b)) => cy + ch - b - mb - res.height,
            _ => sy + mt,
        };
        self.shift(i0, l0, b0, a0, dx, dy);
    }

    fn block_inner(&mut self, n: NodeId, x: i32, y: i32, cw: i32, force_width: Option<i32>) -> BlockResult {
        let forced_height = self.force_height.take();
        let s = self.style_or_default(n);
        // A new block formatting context keeps its floats to itself and grows to hold them.
        let bfc = self.root == Some(n) || force_width.is_some() || s.float != style::Float::None || s.overflow_clip
            || matches!(s.position, style::Position::Absolute | style::Position::Fixed)
            || matches!(s.display, Display::InlineBlock | Display::Flex | Display::Grid | Display::Table | Display::TableCell);
        let saved_base = self.float_base;
        let saved_max_bottom = self.float_max_bottom;
        if bfc {
            self.float_base = self.floats.len();
            self.float_max_bottom = i32::MIN;
        }
        let r = self.block_box(n, x, y, cw, force_width, forced_height, bfc);
        if bfc {
            self.floats.truncate(self.float_base);
            self.float_base = saved_base;
            self.float_max_bottom = saved_max_bottom;
        }
        r
    }

    fn block_box(&mut self, n: NodeId, x: i32, y: i32, cw: i32, force_width: Option<i32>, forced_height: Option<i32>, bfc: bool) -> BlockResult {
        let s = self.style_or_default(n);
        if let Some(tag) = self.dom.tag(n).filter(|t| REPLACED.contains(t)) {
            // Pictures and controls keep their own size in block flow too.
            let mt = s.margin[TOP].or_zero(cw);
            let mb = s.margin[BOTTOM].or_zero(cw);
            let pushed = !self.measuring && self.push_link(n);
            let piece = self.atomic(n, s, tag, cw);
            if pushed { self.link_stack.pop(); }
            if let Some(Piece::Atomic { mut items, links, boxes, width, height, link }) = piece {
                if !self.measuring {
                    offset_items(&mut items, &mut self.affines, x, y - mt);
                    self.items.extend(items);
                    for (b, r) in boxes { self.boxes.push((b, [r[0] + x, r[1] + y - mt, r[2], r[3]])); }
                    for mut l in links { l.x += x; l.y += y - mt; self.links.push(l); }
                    if let Some(a) = link.or_else(|| self.link_stack.last().copied()) { self.add_link(a, x, y, width, height - mt - mb); }
                }
                return BlockResult { height: (height - mt - mb).max(0), margin_top: mt, margin_bottom: mb, first_baseline: None, width };
            }
        }
        let (_, bp, _) = sum_h(s, cw);
        let mut ml = s.margin[LEFT].or_zero(cw);
        let mut mr = s.margin[RIGHT].or_zero(cw);
        let mt = s.margin[TOP].or_zero(cw);
        let mb = s.margin[BOTTOM].or_zero(cw);
        let mut content_w = match (force_width, s.width.resolve(cw)) {
            (Some(f), _) => f.saturating_sub(bp),
            (None, Some(w)) => if s.box_sizing_border { w.saturating_sub(bp) } else { w },
            (None, None) => {
                if matches!(s.display, Display::Table) || s.float != style::Float::None || matches!(s.position, style::Position::Absolute | style::Position::Fixed) {
                    let (_, max) = self.intrinsic(n);
                    max.min(cw.saturating_sub(ml).saturating_sub(mr)).saturating_sub(bp)
                } else {
                    cw.saturating_sub(ml).saturating_sub(mr).saturating_sub(bp)
                }
            }
        };
        if let Some(max) = s.max_width.resolve(cw) { content_w = content_w.min(if s.box_sizing_border { max.saturating_sub(bp) } else { max }); }
        if let Some(min) = s.min_width.resolve(cw) { content_w = content_w.max(if s.box_sizing_border { min.saturating_sub(bp) } else { min }); }
        content_w = content_w.max(0);
        let used = content_w.saturating_add(bp);
        if force_width.is_none() {
            let free = cw
                .saturating_sub(used)
                .saturating_sub(if s.margin[LEFT] == Len::Auto { 0 } else { ml })
                .saturating_sub(if s.margin[RIGHT] == Len::Auto { 0 } else { mr });
            match (s.margin[LEFT] == Len::Auto, s.margin[RIGHT] == Len::Auto) {
                (true, true) => { ml = (free / 2).max(0); mr = free.saturating_sub(ml); }
                (true, false) => ml = free.max(0),
                _ => {}
            }
        }
        let _ = mr;
        let bx = x.saturating_add(ml);
        let by = y;
        let measuring = self.measuring;
        let bg_index = self.items.len();
        let paints = !measuring && (s.background >> 24 != 0 || s.border.iter().any(|b| *b > 0) || s.shadow.is_some());
        if !measuring {
            if let Some(id) = self.dom.attr(n, "id") { self.anchors.push((String::from(id), by)); }
            if let Some(name) = self.dom.attr(n, "name").filter(|_| self.dom.tag(n) == Some("a")) { self.anchors.push((String::from(name), by)); }
            if paints {
                let slots = paint_slot_count(s);
                for _ in 0..slots {
                    self.items.push(Item::Rect { x: 0, y: 0, w: 0, h: 0, color: 0, radius: 0 });
                }
            }
        }
        let clip_at = (!measuring && s.overflow_clip && self.root != Some(n)).then(|| {
            self.has_clip = true;
            self.items.push(Item::Rect { x: 0, y: 0, w: CLIP_BEGIN, h: 0, color: 0, radius: 0 });
            self.items.len() - 1
        });
        let cx = bx.saturating_add(s.border[LEFT]).saturating_add(s.padding[LEFT].or_zero(cw));
        let cy = by.saturating_add(s.border[TOP]).saturating_add(s.padding[TOP].or_zero(cw));
        // This box's own height when it is known before its content: forced, fixed, or a
        // percentage of a definite containing block. Its children's percentages use it.
        let vbp = s.border[TOP]
            .saturating_add(s.border[BOTTOM])
            .saturating_add(s.padding[TOP].or_zero(cw))
            .saturating_add(s.padding[BOTTOM].or_zero(cw));
        let own_h = match (forced_height, s.height, self.def_h) {
            (Some(h), _, _) => Some(h.saturating_sub(vbp)),
            (None, Len::Px(h), _) => Some(if s.box_sizing_border { h.saturating_sub(vbp) } else { h }),
            (None, Len::Pct(_) | Len::Mix(..), Some(ph)) => s.height.resolve(ph).map(|h| if s.box_sizing_border { h.saturating_sub(vbp) } else { h }),
            _ => None,
        }.map(|h| {
            let h = match s.min_height.resolve(0) { Some(min) => h.max(min), None => h };
            h.max(0)
        });
        // Items of flex, grid and table containers size in their own lines, areas and
        // rows, so a percentage height there stays auto rather than take the container's.
        let for_children = if matches!(s.display, Display::Flex | Display::Grid | Display::Table | Display::TableRow) { None } else { own_h };
        let saved_def_h = core::mem::replace(&mut self.def_h, for_children);
        let pushed_link = !measuring && self.push_link(n);
        let (content_h, first_baseline) = match s.display {
            Display::Table => self.table(n, cx, cy, content_w),
            Display::TableRow => self.row(n, cx, cy, content_w),
            Display::Flex => self.flex(n, cx, cy, content_w, own_h),
            Display::Grid => self.grid(n, cx, cy, content_w, own_h),
            _ => self.flow(n, cx, cy, content_w),
        };
        let content_h = if bfc { self.floats[self.float_base..].iter().map(|f| f.y.saturating_add(f.h).saturating_sub(cy)).fold(content_h, i32::max) } else { content_h };
        if pushed_link { self.link_stack.pop(); }
        let vertical_bp = vbp;
        self.def_h = saved_def_h;
        let mut inner_h = own_h.unwrap_or(content_h);
        if let Some(min) = s.min_height.resolve(0) { inner_h = inner_h.max(min); }
        inner_h = inner_h.max(0);
        let height = inner_h.saturating_add(vertical_bp);
        if !measuring {
            let before = self.items.len();
            if paints {
                self.box_paint(bg_index, s, bx, by, used, height);
            }
            if let Some(at) = clip_at {
                // The background and borders went in before the marker.
                let at = at + (self.items.len() - before);
                let (bl, bt) = (s.border[LEFT], s.border[TOP]);
                self.items[at] = Item::Rect { x: bx.saturating_add(bl), y: by.saturating_add(bt), w: CLIP_BEGIN, h: height.saturating_sub(bt).saturating_sub(s.border[BOTTOM]), color: 0, radius: used.saturating_sub(bl).saturating_sub(s.border[RIGHT]) };
                self.items.push(Item::Rect { x: 0, y: 0, w: CLIP_END, h: 0, color: 0, radius: 0 });
            }
            if s.display == Display::ListItem {
                if let Some(base) = first_baseline { self.marker(n, s, cx, base); }
            }
            if s.hidden { self.items.truncate(bg_index); }
            // visibility:hidden still takes room and has a box (pages measure it: YouTube's
            // thumbnails stay hidden until they load, and load only once they have a size).
            self.boxes.push((n, [bx, by, used, height]));
        }
        BlockResult { height, margin_top: mt, margin_bottom: mb, first_baseline, width: used.saturating_add(ml).saturating_add(mr) }
    }

    /// Fills the pre-reserved placeholders starting at `index` in-place (zero shifts).
    fn box_paint(&mut self, index: usize, s: &Style, x: i32, y: i32, w: i32, h: i32) {
        let mut index = index;
        if let Some((dx, dy, blur, spread, color)) = s.shadow {
            // A blurred shadow as a few nested translucent layers, widest first.
            let layers = if blur > 0 { (blur / 3).clamp(2, 5) } else { 1 };
            let alpha = (color >> 24) / layers as u32;
            for k in 0..layers {
                let grow = spread + blur * (layers - k) / layers - blur / 2;
                self.items[index] = Item::Rect { x: x + dx - grow, y: y + dy - grow, w: w + 2 * grow, h: h + 2 * grow, color: (color & 0x00FF_FFFF) | (alpha.max(1) << 24), radius: (s.radius + grow.max(0)).max(0) };
                index += 1;
            }
        }
        let b = s.border;
        let c = s.border_color;
        let uniform = b.iter().all(|v| *v == b[0]) && c.iter().all(|v| *v == c[0]);
        if s.radius > 0 && uniform && b[0] > 0 && s.background >> 24 == 0xFF {
            // A rounded border: the border colour behind, the background inset over it.
            self.items[index] = Item::Rect { x, y, w, h, color: c[0], radius: s.radius };
            self.items[index + 1] = Item::Rect { x: x + b[0], y: y + b[0], w: w - 2 * b[0], h: h - 2 * b[0], color: s.background, radius: (s.radius - b[0]).max(0) };
            return;
        }
        self.items[index] = Item::Rect { x, y, w, h, color: s.background, radius: s.radius };
        let mut at = index + 1;
        if b[TOP] > 0 { self.items[at] = Item::Rect { x, y, w, h: b[TOP], color: c[TOP], radius: 0 }; at += 1; }
        if b[BOTTOM] > 0 { self.items[at] = Item::Rect { x, y: y.saturating_add(h).saturating_sub(b[BOTTOM]), w, h: b[BOTTOM], color: c[BOTTOM], radius: 0 }; at += 1; }
        if b[LEFT] > 0 { self.items[at] = Item::Rect { x, y, w: b[LEFT], h, color: c[LEFT], radius: 0 }; at += 1; }
        if b[RIGHT] > 0 { self.items[at] = Item::Rect { x: x.saturating_add(w).saturating_sub(b[RIGHT]), y, w: b[RIGHT], h, color: c[RIGHT], radius: 0 }; }
    }

    fn marker(&mut self, n: NodeId, s: &Style, cx: i32, baseline: i32) {
        let font = font_of(s);
        let gap = s.font_size / 2;
        let kind = match s.list_style {
            ListStyle::None => return,
            ListStyle::Disc => Some(Bullet::Disc),
            ListStyle::Circle => Some(Bullet::Circle),
            ListStyle::Square => Some(Bullet::Square),
            _ => None,
        };
        if let Some(kind) = kind {
            let size = (s.font_size * 3 / 8).max(4);
            let (asc, _) = self.host.metrics(font);
            let mid = baseline - asc * 3 / 8;
            self.items.push(Item::Bullet { x: cx - gap - size, y: mid - size / 2, size, color: s.color, kind });
            return;
        }
        let index = self.list_index(n);
        let mut text = match s.list_style {
            ListStyle::LowerAlpha | ListStyle::UpperAlpha => alpha(index, s.list_style == ListStyle::UpperAlpha),
            ListStyle::LowerRoman | ListStyle::UpperRoman => roman(index, s.list_style == ListStyle::UpperRoman),
            _ => itoa(index),
        };
        text.push('.');
        let w = self.host.text_width(&text, font);
        self.items.push(Item::Text { x: cx - gap - w, baseline, font, color: s.color, text, underline: false, strike: false });
    }

    fn list_index(&mut self, n: NodeId) -> i32 {
        let parent = self.dom.nodes[n].parent.unwrap_or(0);
        let kids = &self.dom.nodes[parent].children;
        // Amortized O(1) scan when list items are visited sequentially in document order.
        let (start_idx, mut ordinal) = match self.list_cursor {
            Some((p, idx, ord)) if p == parent && idx <= kids.len() => (idx, ord),
            _ => (0, self.dom.attr(parent, "start").and_then(html_integer).unwrap_or(1)),
        };
        for (offset, &child) in kids[start_idx..].iter().enumerate() {
            if !matches!(self.dom.nodes[child].kind, Kind::Element { .. }) { continue; }
            if self.display(child) != Display::ListItem { continue; }
            if self.dom.tag(child) == Some("li") {
                if let Some(value) = self.dom.attr(child, "value").and_then(html_integer) {
                    ordinal = value;
                }
            }
            if child == n {
                self.list_cursor = Some((parent, start_idx + offset + 1, ordinal.saturating_add(1)));
                return ordinal;
            }
            ordinal = ordinal.saturating_add(1);
        }
        // Fallback: non-monotonic visit, rescan from child 0.
        let mut ordinal = self.dom.attr(parent, "start").and_then(html_integer).unwrap_or(1);
        for (idx, &child) in kids.iter().enumerate() {
            if !matches!(self.dom.nodes[child].kind, Kind::Element { .. }) { continue; }
            if self.display(child) != Display::ListItem { continue; }
            if self.dom.tag(child) == Some("li") {
                if let Some(value) = self.dom.attr(child, "value").and_then(html_integer) {
                    ordinal = value;
                }
            }
            if child == n {
                self.list_cursor = Some((parent, idx + 1, ordinal.saturating_add(1)));
                return ordinal;
            }
            ordinal = ordinal.saturating_add(1);
        }
        ordinal
    }

    /// An inline `<svg>`'s own size: its viewBox (its width and height attributes are
    /// presentational hints already).
    fn svg_size(&self, n: NodeId) -> Option<(i32, i32)> {
        let mut v = [0.0f32; 4];
        let mut count = 0usize;
        for t in self.dom.attr(n, "viewbox")?.split(|c: char| c == ',' || c.is_ascii_whitespace()).filter(|t| !t.is_empty()) {
            let Ok(num) = t.parse::<f32>() else { return None };
            if !num.is_finite() { return None; }
            if count < 4 { v[count] = num; }
            count += 1;
        }
        (count == 4 && v[2] > 0.0 && v[3] > 0.0)
            .then(|| (v[2].min(1_000_000.0) as i32, v[3].min(1_000_000.0) as i32))
    }

    /// A canvas's size from its `width` and `height` attributes (300 by 150 by default).
    fn canvas_size(&self, n: NodeId) -> (i32, i32) {
        let get = |name, default| self.dom.attr(n, name).and_then(|v| v.trim().parse::<i32>().ok()).filter(|v| *v >= 0).unwrap_or(default);
        (get("width", 300).min(4096), get("height", 150).min(4096))
    }

    fn push_link(&mut self, n: NodeId) -> bool {
        if self.dom.activatable(n) { self.link_stack.push(n); true } else { false }
    }

    /// Normal flow of a block container's children. Returns content height and first baseline.
    fn flow(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32) -> (i32, Option<i32>) {
        let s = self.style_or_default(n);
        let gap = if s.display == Display::Flex { s.gap } else { 0 };
        // Empty generated blocks can reserve room with percentage padding.
        let [before, after] = s.generated.map(|block| block.map_or(0, |block| {
            block.padding.into_iter().map(|length| length.or_zero(cw).max(0)).sum()
        }));
        let mut y = cy.saturating_add(before);
        let mut pending_margin = 0;
        let mut first_baseline = None;
        let children = self.flat_children(n);
        let skip_leading_ws = s.generated_text[0].is_none()
            && s.generated_text[1].is_none()
            && matches!(s.white_space, WhiteSpace::Normal | WhiteSpace::NoWrap);
        if children.len() == 1 {
            let c = children[0];
            if !self.out_of_flow(c) && !self.is_block(c) {
                if self.display(c) != Display::None {
                    if !(skip_leading_ws && matches!(&self.dom.nodes[c].kind, Kind::Text(t) if t.bytes().all(is_space))) {
                        if let Some((h, base)) = self.inline_context(n, &[c], cx, y, cw) {
                            first_baseline = base;
                            y = y.saturating_add(h);
                        }
                    }
                }
                return (y.saturating_sub(cy).saturating_add(after), first_baseline);
            }
        }
        let mut inline_run: Vec<NodeId> = Vec::new();
        let mut first_block = before == 0;
        for c in children.iter().copied().chain(core::iter::once(usize::MAX)) {
            if c != usize::MAX && self.out_of_flow(c) {
                // Placed by its containing block; without offsets it sits where it would have.
                if !self.measuring {
                    self.abs.push((c, cx, y + pending_margin.max(0)));
                }
                continue;
            }
            let block = c != usize::MAX && self.is_block(c);
            if c != usize::MAX && !block {
                if self.display(c) != Display::None {
                    if inline_run.is_empty() && skip_leading_ws && matches!(&self.dom.nodes[c].kind, Kind::Text(t) if t.bytes().all(is_space)) {
                        continue;
                    }
                    inline_run.push(c);
                }
                continue;
            }
            if !inline_run.is_empty() {
                if let Some((h, base)) = self.inline_context(n, &inline_run, cx, y.saturating_add(pending_margin), cw) {
                    y = y.saturating_add(pending_margin);
                    pending_margin = 0;
                    if first_baseline.is_none() { first_baseline = base; }
                    y = y.saturating_add(h);
                    first_block = false;
                }
                inline_run.clear();
            }
            if c == usize::MAX { break; }
            let cs = self.style_or_default(c);
            if cs.float != style::Float::None {
                self.place_float(c, cx, cw, y.saturating_add(pending_margin.max(0)));
                continue;
            }
            let mt = cs.margin[TOP].or_zero(cw);
            let collapsed = if first_block && pending_margin == 0 { mt } else if mt >= 0 && pending_margin >= 0 { mt.max(pending_margin) } else { mt.saturating_add(pending_margin) };
            let mut top = y.saturating_add(collapsed).saturating_add(if first_block { 0 } else { gap });
            if cs.clear != 0 {
                let below = self.floats[self.float_base..].iter().filter(|f| cs.clear & if f.left { 1 } else { 2 } != 0).map(|f| f.y.saturating_add(f.h)).max();
                if let Some(b) = below { if b > top { top = b; } }
            }
            let r = self.block(c, cx, top, cw, None);
            if first_baseline.is_none() { first_baseline = r.first_baseline; }
            y = top.saturating_add(r.height);
            pending_margin = r.margin_bottom;
            first_block = false;
        }
        y = y.saturating_add(pending_margin.max(0));
        (y.saturating_sub(cy).saturating_add(after), first_baseline)
    }

    /// Children with Shadow DOM (`<sx-shadow>` / `<slot>`) and `display: contents` resolved.
    /// Zero-alloc in the common case (no shadow root, slot or block-holding `contents` child).
    fn flat_children(&mut self, n: NodeId) -> Cow<'a, [NodeId]> {
        let dom = self.dom;
        if self.shadows.internal_shadow_root(n).is_none() && dom.tag(n) != Some("slot") {
            let kids = &dom.nodes[n].children;
            let needs = kids.iter().any(|&c| {
                matches!(dom.nodes[c].kind, Kind::Element { .. })
                    && self.display(c) == Display::Contents
                    && (matches!(dom.tag(c), Some("sx-shadow" | "slot"))
                        || dom.nodes[c].children.iter().any(|&g| self.is_block(g)))
            });
            if !needs { return Cow::Borrowed(kids.as_slice()); }
        }
        let raw: Vec<NodeId> = if let Some(sr) = self.shadows.internal_shadow_root(n).cloned() {
            alloc::vec![sr.root_node]
        } else if self.dom.tag(n) == Some("slot") {
            if let Some(sr) = self.shadows.shadow_root_of_node(self.dom, n).cloned() {
                let dom = self.dom;
                let shadows = &self.shadows;
                let assign = self.slot_cache.entry(sr.host)
                    .or_insert_with(|| shadows.compute_slot_assignment(dom, sr.host).unwrap_or_default());
                let assigned = assign.assigned_nodes(n);
                if !assigned.is_empty() {
                    assigned.to_vec()
                } else {
                    self.dom.nodes[n].children.clone()
                }
            } else {
                self.dom.nodes[n].children.clone()
            }
        } else {
            self.dom.nodes[n].children.clone()
        };
        let mut out = Vec::new();
        for c in raw {
            let is_elem = matches!(self.dom.nodes[c].kind, Kind::Element { .. });
            if is_elem && self.display(c) == Display::Contents {
                let has_inner = !self.dom.nodes[c].children.is_empty() || self.dom.tag(c) == Some("slot");
                if matches!(self.dom.tag(c), Some("sx-shadow" | "slot"))
                    || (has_inner && self.dom.nodes[c].children.iter().any(|&g| self.is_block(g)))
                {
                    out.extend(self.flat_children(c).iter().copied());
                    continue;
                }
            }
            out.push(c);
        }
        Cow::Owned(out)
    }

    /// Lays out a run of inline-level nodes as line boxes. `None` when it holds only collapsible space.
    fn inline_context(&mut self, container: NodeId, run: &[NodeId], x: i32, y: i32, w: i32) -> Option<(i32, Option<i32>)> {
        let cs = self.style_or_default(container);
        let mut pieces = Vec::with_capacity(8);
        let mut space_before = true;
        // A block's own ::before and ::after text opens its first line and closes its last.
        let (first, last) = { let kids = &self.dom.nodes[container].children; (kids.first().copied(), kids.last().copied()) };
        if run.first().copied() == first { if let Some(text) = &cs.generated_text[0] { self.text_pieces(text, cs, &mut pieces, &mut space_before); } }
        for &n in run { self.collect(n, cs, &mut pieces, &mut space_before, w); }
        if run.last().copied() == last { if let Some(text) = &cs.generated_text[1] { self.text_pieces(text, cs, &mut pieces, &mut space_before); } }
        while matches!(pieces.last(), Some(Piece::Space { breakable: true, .. })) { pieces.pop(); }
        if pieces.iter().all(|p| matches!(p, Piece::Space { .. } | Piece::Anchor(_) | Piece::Open(_) | Piece::Close(_) | Piece::Abs(_))) {
            if !self.measuring {
                for p in pieces { match p { Piece::Anchor(id) => self.anchors.push((id, y)), Piece::Abs(n) => self.abs.push((n, x, y)), _ => {} } }
            }
            return None;
        }
        Some(self.lines(cs, pieces, x, y, w))
    }

    fn collect(&mut self, n: NodeId, parent: &'a Style, out: &mut Vec<Piece<'a>>, space_before: &mut bool, cw: i32) {
        match &self.dom.nodes[n].kind {
            Kind::Text(t) => { let s = parent; self.text_pieces(t, s, out, space_before); }
            Kind::Document => {}
            Kind::Element { tag, .. } => {
                let Some(s) = self.style(n) else { return };
                if s.display == Display::None { return; }
                let tag = tag.as_str();
                if tag == "br" { out.push(Piece::Break); *space_before = true; return; }
                // Sound without controls takes no room; its children are fallback text.
                if tag == "audio" && self.dom.attr(n, "controls").is_none() { return; }
                if self.out_of_flow(n) { out.push(Piece::Abs(n)); return; }
                let atomic = matches!(tag, "img" | "input" | "select" | "textarea" | "button" | "svg" | "canvas" | "video" | "audio" | "iframe" | "object" | "embed" | "meter" | "progress")
                    || s.display == Display::InlineBlock || s.is_block_level();
                if atomic {
                    if tag == "img" && s.width == Len::Auto && s.height == Len::Auto {
                        let src = self.dom.attr(n, "src").unwrap_or("");
                        if self.host.image_size(src).is_none() {
                            // Unknown size: the alt text stands in, as text.
                            if let Some(alt) = self.dom.attr(n, "alt").filter(|a| !a.trim().is_empty()) {
                                let alt = alloc::format!("[{}]", alt.trim());
                                self.text_pieces_owned(&alt, s, out, space_before);
                            }
                            return;
                        }
                    }
                    if let Some(p) = self.atomic(n, s, tag, cw) { out.push(p); *space_before = false; }
                    return;
                }
                for name in ["id", "name"] {
                    if name == "name" && tag != "a" { continue; }
                    if let Some(id) = self.dom.attr(n, name) { out.push(Piece::Anchor(String::from(id))); }
                }
                let pushed = self.push_link(n);
                let boxed = !s.hidden;
                if boxed { out.push(Piece::Open(n)); }
                let left = s.margin[LEFT].or_zero(0) + s.padding[LEFT].or_zero(0) + s.border[LEFT];
                if left > 0 { out.push(Piece::Gap(left)); }
                if let Some(text) = &s.generated_text[0] { self.text_pieces(text, s, out, space_before); }
                for &c in &self.dom.nodes[n].children { self.collect(c, s, out, space_before, cw); }
                if let Some(text) = &s.generated_text[1] { self.text_pieces(text, s, out, space_before); }
                let right = s.margin[RIGHT].or_zero(0) + s.padding[RIGHT].or_zero(0) + s.border[RIGHT];
                if right > 0 { out.push(Piece::Gap(right)); }
                if boxed { out.push(Piece::Close(n)); }
                if pushed { self.link_stack.pop(); }
            }
        }
    }

    fn text_pieces(&mut self, text: &'a str, s: &Style, out: &mut Vec<Piece<'a>>, space_before: &mut bool) {
        self.text_pieces_with(text, s, out, space_before, Cow::Borrowed);
    }

    fn text_pieces_owned(&mut self, text: &str, s: &Style, out: &mut Vec<Piece<'a>>, space_before: &mut bool) {
        self.text_pieces_with(text, s, out, space_before, |w| Cow::Owned(String::from(w)));
    }

    fn text_pieces_with<'b>(&mut self, text: &'b str, s: &Style, out: &mut Vec<Piece<'a>>, space_before: &mut bool, lift: fn(&'b str) -> Cow<'a, str>) {
        if s.display == Display::None { return; }
        let font = font_of(s);
        let link = self.link_stack.last().copied();
        // Only inline boxes paint behind their text; a block's background is its box.
        let bg = if matches!(s.display, Display::Inline) { s.background } else { 0 };
        let color = if s.hidden { 0 } else { s.color };
        let shift = match s.vertical_super { 1 => -(s.font_size / 2), -1 => s.font_size / 4, _ => 0 };
        let mut cached_space_w: Option<i32> = None;
        let mut make_space = |host: &dyn Host, breakable: bool| {
            let width = *cached_space_w.get_or_insert_with(|| host.text_width(" ", font));
            Piece::Space { width, breakable, font, color, underline: s.underline, link, bg }
        };
        let make_word = |host: &dyn Host, w: &'b str, prev_cap: &mut bool| {
            let text: Cow<'a, str> = match transform(w, s.transform, prev_cap) {
                Cow::Borrowed(b) => lift(b),
                Cow::Owned(o) => Cow::Owned(o),
            };
            let extra = if s.letter_spacing != 0 { s.letter_spacing * text.chars().count() as i32 } else { 0 };
            let width = host.text_width(&text, font) + extra;
            Piece::Word { text, font, color, underline: s.underline, strike: s.strike, link, bg, width, shift }
        };
        let mut cap = true;
        let host = self.host;
        match s.white_space {
            WhiteSpace::Pre | WhiteSpace::PreWrap => {
                for (i, line) in text.split('\n').enumerate() {
                    if i > 0 { out.push(Piece::Break); }
                    let trimmed = line.trim_end_matches('\r');
                    if trimmed.is_empty() { continue; }
                    match expand_tabs(trimmed) {
                        Cow::Borrowed(clean) => {
                            if s.white_space == WhiteSpace::Pre {
                                out.push(make_word(host, clean, &mut cap));
                            } else {
                                for (j, part) in clean.split(' ').enumerate() {
                                    if j > 0 { out.push(make_space(host, true)); }
                                    if !part.is_empty() { out.push(make_word(host, part, &mut cap)); }
                                }
                            }
                        }
                        Cow::Owned(expanded) => {
                            let push_owned = |w: &str, prev_cap: &mut bool| {
                                let t = transform(w, s.transform, prev_cap).into_owned();
                                let extra = if s.letter_spacing != 0 { s.letter_spacing * t.chars().count() as i32 } else { 0 };
                                let width = host.text_width(&t, font) + extra;
                                Piece::Word { text: Cow::Owned(t), font, color, underline: s.underline, strike: s.strike, link, bg, width, shift }
                            };
                            if s.white_space == WhiteSpace::Pre {
                                out.push(push_owned(&expanded, &mut cap));
                            } else {
                                for (j, part) in expanded.split(' ').enumerate() {
                                    if j > 0 { out.push(make_space(host, true)); }
                                    if !part.is_empty() { out.push(push_owned(part, &mut cap)); }
                                }
                            }
                        }
                    }
                }
                *space_before = text.ends_with('\n');
            }
            _ => {
                let breakable = s.white_space != WhiteSpace::NoWrap;
                let mut process_line = |line: &'b str, out: &mut Vec<Piece<'a>>, space_before: &mut bool| {
                    let mut at = 0;
                    let b = line.as_bytes();
                    while at < b.len() {
                        if is_space(b[at]) {
                            while at < b.len() && is_space(b[at]) { at += 1; }
                            if !*space_before { out.push(make_space(host, breakable)); *space_before = true; }
                            continue;
                        }
                        let start = at;
                        while at < b.len() && !is_space(b[at]) { at += 1; }
                        let w = &line[start..at];
                        // Long words may break after hyphens and slashes.
                        let mut rest = w;
                        if breakable && rest.as_bytes().iter().any(|&c| c == b'-' || c == b'/' || c == 0xE2) {
                            while let Some(p) = rest.char_indices().find(|(i, c)| (*c == '-' || *c == '/' || *c == '\u{200B}') && *i > 0 && *i + 1 < rest.len()).map(|(i, c)| i + c.len_utf8()) {
                                out.push(make_word(host, &rest[..p], &mut cap));
                                out.push(Piece::Space { width: 0, breakable: true, font, color, underline: false, link, bg: 0 });
                                rest = &rest[p..];
                            }
                        }
                        out.push(make_word(host, rest, &mut cap));
                        *space_before = false;
                    }
                };
                if s.white_space == WhiteSpace::PreLine {
                    for (li, line) in text.split('\n').enumerate() {
                        if li > 0 { out.push(Piece::Break); *space_before = true; }
                        process_line(line, out, space_before);
                    }
                } else {
                    process_line(text, out, space_before);
                }
            }
        }
    }

    /// An atomic inline box (image, control, inline-block), laid out at the origin.
    fn atomic(&mut self, n: NodeId, s: &Style, tag: &str, cw: i32) -> Option<Piece<'a>> {
        let measuring = self.measuring;
        let link = if measuring { None } else { self.link_stack.last().copied() };
        let (m_l, m_r) = (s.margin[LEFT].or_zero(0), s.margin[RIGHT].or_zero(0));
        let (m_t, m_b) = (s.margin[TOP].or_zero(0), s.margin[BOTTOM].or_zero(0));
        let (saved_items, saved_links, saved_boxes) = if measuring {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                core::mem::take(&mut self.items),
                core::mem::take(&mut self.links),
                core::mem::take(&mut self.boxes),
            )
        };
        let (w, h) = match tag {
            "img" | "svg" | "canvas" | "video" | "audio" | "iframe" | "object" | "embed" => {
                let inline_svg = tag == "svg" && self.dom.attr(n, "src").is_none();
                let src = if inline_svg { alloc::format!("svg:{n}") } else { self.picture_src(n, tag) };
                let natural = if tag == "canvas" { Some(self.canvas_size(n)) } else if inline_svg { self.svg_size(n) } else if tag == "audio" { Some((300, 32)) } else { self.host.image_size(&src).map(|(w, h)| (crate::style::zoomed(w), crate::style::zoomed(h))) };
                // Percentages use the containing block, not the origin used to
                // prepare this atomic piece. An indefinite percentage height is
                // auto, so intrinsic aspect/default sizing still applies.
                let height = match s.height {
                    Len::Pct(_) | Len::Mix(..) => self.def_h.and_then(|h| s.height.resolve(h)),
                    _ => s.height.resolve(0),
                };
                let (w, h) = match (s.width.resolve(cw), height, natural) {
                    (Some(w), Some(h), _) => (w, h),
                    (Some(w), None, Some((nw, nh))) if nw > 0 => (w, (w as i64 * nh as i64 / nw as i64).clamp(0, i32::MAX as i64) as i32),
                    (None, Some(h), Some((nw, nh))) if nh > 0 => ((h as i64 * nw as i64 / nh as i64).clamp(0, i32::MAX as i64) as i32, h),
                    (None, None, Some(size)) => size,
                    (Some(w), None, _) => (w, if tag == "img" { w } else { 150 }),
                    (None, Some(h), _) => (if tag == "img" { h } else { 300 }, h),
                    _ => if tag == "img" { (0, 0) } else { (300, 150) },
                };
                // min-width/min-height hold for replaced elements too (YouTube's
                // thumbnails: min-height:1px, so they count as in view and load).
                let w = w.max(s.min_width.resolve(cw).unwrap_or(0));
                let h = h.max(match s.min_height { Len::Pct(_) | Len::Mix(..) => self.def_h.and_then(|d| s.min_height.resolve(d)).unwrap_or(0), m => m.resolve(0).unwrap_or(0) });
                if !measuring && w > 0 && h > 0 {
                    let alt = String::from(self.dom.attr(n, "alt").unwrap_or(""));
                    self.items.push(Item::Image { x: s.border[LEFT], y: s.border[TOP], w, h, src, alt, pixelated: s.pixelated_images });
                }
                (w + s.border[LEFT] + s.border[RIGHT], h + s.border[TOP] + s.border[BOTTOM])
            }
            "input" | "select" | "textarea" if s.display != Display::None => self.control(n, s, tag, Some(cw)),
            _ => {
                let (min, max) = self.intrinsic(n);
                let (_, bp, _) = sum_h(s, 0);
                // Atomic preparation happens at the origin, but percentages still
                // resolve against the real containing block's content width.
                let width = match s.width.resolve(cw) { Some(w) => if s.box_sizing_border { w } else { w + bp }, // Shrink to fit: as wide as the content wants, but no wider than the
                    // line it sits in unless its longest word needs that.
                    None => if cw > 0 { max.min(cw - m_l - m_r).max(min) } else { max.max(min) } };
                let r = self.block(n, 0, 0, width + m_l + m_r, Some(width));
                (r.width - m_l - m_r, r.height)
            }
        };
        if measuring {
            return Some(Piece::Atomic {
                items: Vec::new(),
                links: Vec::new(),
                boxes: Vec::new(),
                width: w + m_l + m_r,
                height: h + m_t + m_b,
                link: None,
            });
        }
        let mut items = core::mem::replace(&mut self.items, saved_items);
        let links = core::mem::replace(&mut self.links, saved_links);
        let mut boxes = core::mem::replace(&mut self.boxes, saved_boxes);
        if !boxes.iter().any(|(b, _)| *b == n) { boxes.push((n, [0, 0, w, h])); }
        for (_, r) in &mut boxes { r[0] += m_l; r[1] += m_t; }
        offset_items(&mut items, &mut self.affines, m_l, m_t);
        let mut links = links;
        for l in &mut links { l.x += m_l; l.y += m_t; }
        if s.hidden { items.clear(); }
        Some(Piece::Atomic { items, links, boxes, width: w + m_l + m_r, height: h + m_t + m_b, link })
    }

    /// The picture a replaced element shows: canvases, videos and sound controls are
    /// drawn by the browser under `canvas:N`, `video:N` and `audio:N`.
    fn picture_src(&self, n: NodeId, tag: &str) -> String {
        match tag {
            "canvas" | "video" | "audio" => alloc::format!("{tag}:{n}"),
            _ => String::from(self.dom.attr(n, "src").unwrap_or("")),
        }
    }

    /// `cw` is the containing block's width (None while measuring, where a percentage
    /// width counts as auto).
    fn control(&mut self, n: NodeId, s: &Style, tag: &str, cw: Option<i32>) -> (i32, i32) {
        let font = font_of(s);
        let kind = self.dom.attr(n, "type").unwrap_or("text").to_ascii_lowercase();
        if matches!(kind.as_str(), "checkbox" | "radio") {
            let size = 13;
            if !self.measuring && cw.is_some() {
                self.items.push(Item::Rect { x: 0, y: 0, w: size, h: size, color: 0xFF8E_918F, radius: if kind == "radio" { 7 } else { 2 } });
                self.items.push(Item::Rect { x: 1, y: 1, w: size - 2, h: size - 2, color: 0xFFFF_FFFF, radius: if kind == "radio" { 6 } else { 1 } });
                if self.dom.attr(n, "checked").is_some() {
                    self.items.push(Item::Rect { x: 3, y: 3, w: size - 6, h: size - 6, color: 0xFF0B_57D0, radius: if kind == "radio" { 4 } else { 1 } });
                }
            }
            return (size, size);
        }
        let (label, faint) = match tag {
            "select" => {
                let opt = self.dom.element_children(n).find(|&o| self.dom.attr(o, "selected").is_some()).or_else(|| self.dom.element_children(n).next());
                (opt.map(|o| collapse(&self.dom.text_content(o))).unwrap_or_default() + " ▾", false)
            }
            _ => match kind.as_str() {
                "submit" | "button" | "reset" => (String::from(self.dom.attr(n, "value").unwrap_or(if kind == "reset" { "Reset" } else { "Submit" })), false),
                _ => match self.dom.control_value(n) {
                    v if v.is_empty() => (String::from(self.dom.attr(n, "placeholder").unwrap_or("")), true),
                    v if kind == "password" => (v.chars().map(|_| '•').collect(), false),
                    v => (v, false),
                },
            },
        };
        let caret = self.dom.caret.filter(|c| c.0 == n).map(|c| if faint { 0 } else { c.1 });
        let (asc, desc) = self.host.metrics(font);
        let pad = s.padding[LEFT].or_zero(0).max(2);
        let button = matches!(kind.as_str(), "submit" | "button" | "reset") || tag == "select";
        let chars: i32 = self.dom.attr(n, "size").and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(20).clamp(1, 4096);
        let text_w = self.host.text_width(&label, font);
        // A percentage is of the containing block and sizes the whole box (YouTube's search
        // field is width:100%; resolved against 0 it had no room and showed nothing).
        let width = match (s.width, cw) {
            (Len::Pct(_) | Len::Mix(..), None) => None,
            (Len::Pct(_) | Len::Mix(..), Some(cw)) => s.width.resolve(cw).map(|w| (w - 2 * pad - 2).max(0)),
            (w, _) => w.resolve(0),
        };
        let inner_w = match width { Some(w) => w, None => if button { text_w } else { (chars * s.font_size / 2).max(text_w.min(400)) } };
        let rows = if tag == "textarea" { self.dom.attr(n, "rows").and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(2).clamp(1, 1024) } else { 1 };
        let inner_h = match s.height.resolve(0) { Some(h) => h, None => (asc + desc + 2).saturating_mul(rows) };
        let (w, h) = (inner_w.saturating_add(2 * pad + 2), inner_h.saturating_add(6));
        if self.measuring || cw.is_none() {
            return (w, h);
        }
        // A focused text control shows a blue ring.
        let border = if caret.is_some() { 0xFF0B_57D0 } else { s.border_color[TOP] | 0xFF00_0000 };
        self.items.push(Item::Rect { x: 0, y: 0, w, h, color: border, radius: s.radius });
        self.items.push(Item::Rect { x: 1, y: 1, w: w - 2, h: h - 2, color: if s.background >> 24 != 0 { s.background } else if button { 0xFFF1_F3F4 } else { 0xFFFF_FFFF }, radius: (s.radius - 1).max(0) });
        let color = if faint { 0xFF80_8080 } else { s.color };
        let line_h = asc + desc + 2;
        // Text controls show the lines around the caret, scrolled sideways to keep it in view.
        let (caret_line, caret_col) = match caret {
            Some(c) => {
                let before: String = label.chars().take(c).collect();
                (before.matches('\n').count(), before.rsplit('\n').next().map_or(0, |l| l.chars().count()))
            }
            None => (0, 0),
        };
        let shown = if tag == "textarea" { rows.max(1) as usize } else { 1 };
        let first_line = (caret_line + 1).saturating_sub(shown);
        for (i, line) in label.split('\n').enumerate().skip(first_line).take(shown) {
            let row = (i - first_line) as i32;
            let mut skip = 0;
            if caret.is_some() && i == caret_line {
                let upto: String = line.chars().take(caret_col).collect();
                let over = self.host.text_width(&upto, font) - (inner_w - 2);
                if over > 0 {
                    let mut cut = 0;
                    while cut < upto.len() && self.host.text_width(&upto[..cut], font) < over { cut += upto[cut..].chars().next().map_or(1, |c| c.len_utf8()); }
                    skip = cut;
                }
            }
            let text = &line[skip.min(line.len())..];
            let text: String = if self.host.text_width(text, font) <= inner_w { String::from(text) } else {
                let mut t = String::new();
                for ch in text.chars() { t.push(ch); if self.host.text_width(&t, font) > inner_w { t.pop(); break; } }
                t
            };
            if !text.is_empty() { self.items.push(Item::Text { x: 1 + pad, baseline: 3 + asc + 1 + row * line_h, font, color, text, underline: false, strike: false }); }
            if caret.is_some() && i == caret_line {
                let upto: String = line.chars().take(caret_col).collect();
                let cx = 1 + pad + self.host.text_width(&upto[skip.min(upto.len())..], font);
                self.items.push(Item::Rect { x: cx.min(w - 2), y: 3 + row * line_h, w: 1, h: asc + desc + 1, color: s.color | 0xFF00_0000, radius: 0 });
            }
        }
        (w, h)
    }

    /// Breaks pieces into lines, positions them and emits items. Returns height and first baseline.
    fn lines(&mut self, cs: &Style, mut pieces: Vec<Piece<'a>>, x0: i32, y0: i32, width: i32) -> (i32, Option<i32>) {
        let strut_font = font_of(cs);
        let (sa, sd) = self.host.metrics(strut_font);
        let strut_lh = cs.line_height();
        let wraps = !matches!(cs.white_space, WhiteSpace::Pre | WhiteSpace::NoWrap);
        let mut y = y0;
        let mut first_baseline = None;
        let mut start = 0;
        // Inline elements open on this line, and the x where their fragment starts.
        let mut open: Vec<(NodeId, i32)> = Vec::new();
        while start < pieces.len() {
            // Skip breakable spaces at the start of a line.
            while start < pieces.len() && matches!(pieces[start], Piece::Space { breakable: true, .. }) { start += 1; }
            if start >= pieces.len() { break; }
            // Floats beside this line narrow it.
            let (x0, width) = { let (l, r) = self.band(x0, width, y, strut_lh); (l, (r - l).max(0)) };
            let mut end = start;
            let mut used = 0;
            let mut last_break: Option<usize> = None;
            while end < pieces.len() {
                let p = &pieces[end];
                if matches!(p, Piece::Break) { break; }
                let pw = p.width();
                if let Piece::Space { breakable: true, .. } = p { last_break = Some(end); }
                if wraps && used + pw > width && end > start && !matches!(p, Piece::Space { .. } | Piece::Open(_) | Piece::Close(_) | Piece::Abs(_)) {
                    if let Some(b) = last_break { end = b; }
                    break;
                }
                used += pw;
                end += 1;
            }
            let forced = end < pieces.len() && matches!(pieces[end], Piece::Break);
            // Trailing spaces do not count.
            let mut trim = end;
            while trim > start && matches!(pieces[trim - 1], Piece::Space { .. }) { trim -= 1; }
            // Vertical metrics: half-leading around each piece.
            let mut above = (strut_lh.saturating_sub(sa.saturating_add(sd)) / 2).saturating_add(sa);
            let mut below = strut_lh.saturating_sub(above);
            let markers_only = pieces[start..trim].iter().all(|p| matches!(p, Piece::Open(_) | Piece::Close(_) | Piece::Abs(_)));
            if start == trim || (markers_only && !forced) { above = 0; below = 0; if forced { above = (strut_lh.saturating_sub(sa.saturating_add(sd)) / 2).saturating_add(sa); below = strut_lh.saturating_sub(above); } }
            for p in &pieces[start..trim] {
                match p {
                    Piece::Word { font, shift, .. } => {
                        if *font == strut_font && *shift == 0 && strut_lh > 0 && strut_lh >= sa.saturating_add(sd) {
                            continue;
                        }
                        let (a, d) = if *font == strut_font { (sa, sd) } else { self.host.metrics(*font) };
                        let lh = if cs.line_height > 0 && font.size == cs.font_size {
                            cs.line_height
                        } else {
                            (font.size as i64 * cs.line_height().max(1) as i64 / cs.font_size.max(1) as i64)
                                .clamp(0, i32::MAX as i64) as i32
                        };
                        let lh = lh.max(a.saturating_add(d));
                        let hl = lh.saturating_sub(a.saturating_add(d)) / 2;
                        above = above.max(a.saturating_add(hl).saturating_sub(*shift));
                        below = below.max(d.saturating_add(hl).saturating_add(*shift));
                    }
                    Piece::Atomic { height, .. } => above = above.max(*height),
                    _ => {}
                }
            }
            let baseline = y.saturating_add(above);
            if first_baseline.is_none() { first_baseline = Some(baseline); }
            let line_h = above.saturating_add(below);
            if self.measuring {
                y = y.saturating_add(line_h);
                start = if forced { end + 1 } else { end.max(start + 1) };
                continue;
            }
            let line_w: i32 = if cs.align == Align::Left || cs.align == Align::Justify {
                0
            } else {
                pieces[start..trim].iter().map(Piece::width).sum()
            };
            let mut x = x0 + match cs.align {
                Align::Center => (width - line_w) / 2,
                Align::Right => width - line_w,
                _ => 0,
            }.max(if cs.align == Align::Left || cs.align == Align::Justify { 0 } else { i32::MIN / 2 });
            if cs.align != Align::Left && line_w > width { x = x0; }
            let line_top = y;
            for o in &mut open { o.1 = x; }
            let mut run: Option<(i32, String, FontKey, u32, bool, bool, Option<NodeId>, u32, i32, i32)> = None;
            let flush = |this: &mut Self, run: &mut Option<(i32, String, FontKey, u32, bool, bool, Option<NodeId>, u32, i32, i32)>| {
                if let Some((rx, text, font, color, ul, st, link, bg, w, shift)) = run.take() {
                    if bg >> 24 != 0 { this.items.push(Item::Rect { x: rx, y: line_top + (line_h - font.size * 5 / 4) / 2, w, h: font.size * 5 / 4, color: bg, radius: 2 }); }
                    if color >> 24 != 0 { this.items.push(Item::Text { x: rx, baseline: baseline + shift, font, color, text, underline: ul, strike: st }); }
                    if let Some(l) = link { this.add_link(l, rx, line_top, w, line_h); }
                }
            };
            for i in start..trim {
                let p = core::mem::replace(&mut pieces[i], Piece::Break);
                match p {
                    Piece::Word { text, font, color, underline, strike, link, bg, width: pw, shift } => {
                        if let Some(r) = run.as_mut().filter(|r| r.2 == font && r.3 == color && r.4 == underline && r.5 == strike && r.6 == link && r.7 == bg && r.9 == shift && r.0 + r.8 == x) {
                            r.1.push_str(&text);
                            r.8 += pw;
                        } else {
                            flush(self, &mut run);
                            // Pre-size the coalesced run buffer across adjacent words/spaces to avoid repeated String reallocations.
                            let mut cap = text.len();
                            for next in &pieces[i + 1..trim] {
                                match next {
                                    Piece::Word { text: nt, font: nf, color: nc, underline: nu, strike: ns, link: nl, bg: nb, shift: nsh, .. }
                                        if *nf == font && *nc == color && *nu == underline && *ns == strike && *nl == link && *nb == bg && *nsh == shift =>
                                    {
                                        cap += nt.len();
                                    }
                                    Piece::Space { width: sw, font: nf, color: nc, link: nl, bg: nb, .. }
                                        if *sw > 0 && *nf == font && *nc == color && *nl == link && *nb == bg =>
                                    {
                                        cap += 1;
                                    }
                                    _ => break,
                                }
                            }
                            let buf = if cap > text.len() {
                                let mut s = String::with_capacity(cap);
                                s.push_str(&text);
                                s
                            } else {
                                text.into_owned()
                            };
                            run = Some((x, buf, font, color, underline, strike, link, bg, pw, shift));
                        }
                        x += pw;
                    }
                    Piece::Space { width: sw, font, color, underline, link, bg, .. } => {
                        if let Some(r) = run.as_mut().filter(|r| sw > 0 && r.2 == font && r.3 == color && r.6 == link && r.7 == bg && r.0 + r.8 == x) {
                            r.1.push(' ');
                            r.8 += sw;
                            r.4 &= underline;
                        } else {
                            flush(self, &mut run);
                        }
                        x += sw;
                    }
                    Piece::Gap(g) => { flush(self, &mut run); x += g; }
                    Piece::Anchor(id) => self.anchors.push((id, line_top)),
                    Piece::Open(n) => open.push((n, x)),
                    Piece::Abs(n) => self.abs.push((n, x, line_top)),
                    Piece::Close(n) => if let Some(i) = open.iter().rposition(|o| o.0 == n) {
                        let (_, sx) = open.remove(i);
                        if x > sx && line_h > 0 { self.boxes.push((n, [sx, line_top, x - sx, line_h])); }
                    },
                    Piece::Atomic { mut items, links, boxes, width: aw, height: ah, link } => {
                        flush(self, &mut run);
                        let top = baseline - ah;
                        offset_items(&mut items, &mut self.affines, x, top);
                        self.items.extend(items);
                        for (b, r) in boxes { self.boxes.push((b, [r[0] + x, r[1] + top, r[2], r[3]])); }
                        for mut l in links { l.x += x; l.y += top; self.links.push(l); }
                        if let Some(l) = link { self.add_link(l, x, top, aw, ah); }
                        x += aw;
                    }
                    Piece::Break => {}
                }
            }
            flush(self, &mut run);
            // Elements still open continue on the next line: this line holds a fragment.
            for &(n, sx) in &open { if x > sx && line_h > 0 { self.boxes.push((n, [sx, line_top, x - sx, line_h])); } }
            y = y.saturating_add(line_h);
            start = if forced { end + 1 } else { end.max(start + 1) };
        }
        (y.saturating_sub(y0), first_baseline)
    }

    fn add_link(&mut self, a: NodeId, x: i32, y: i32, w: i32, h: i32) {
        // Join with the previous rectangle of the same link on the same line.
        if let Some(last) = self.links.last_mut() {
            if last.node == a && last.y == y && last.h == h && last.x + last.w >= x - 8 && last.x <= x { last.w = x + w - last.x; return; }
        }
        let href = String::from(self.dom.attr(a, "href").unwrap_or(""));
        self.links.push(Link { x, y, w, h, href, node: a });
    }

    fn table_rows(&self, table: NodeId) -> Vec<NodeId> {
        let mut rows = Vec::new();
        for c in self.dom.element_children(table) {
            match self.display(c) {
                Display::TableRow => rows.push(c),
                Display::None => {}
                _ if matches!(self.dom.tag(c), Some("thead" | "tbody" | "tfoot")) => {
                    for r in self.dom.element_children(c) { if self.display(r) == Display::TableRow { rows.push(r); } }
                }
                _ => {}
            }
        }
        rows
    }

    fn row_cells(&self, row: NodeId) -> Vec<NodeId> {
        self.dom.element_children(row).filter(|&c| self.display(c) != Display::None).collect()
    }

    fn colspan(&self, cell: NodeId) -> usize {
        self.dom.attr(cell, "colspan").and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).clamp(1, 64)
    }

    /// Column widths for the automatic table layout.
    fn columns(&mut self, rows: &[NodeId], width: i32, spacing: i32, fixed_width: bool) -> Vec<i32> {
        let mut mins: Vec<i32> = Vec::new();
        let mut maxs: Vec<i32> = Vec::new();
        let mut fixed: Vec<Option<i32>> = Vec::new();
        let mut spans = Vec::new();
        for &r in rows {
            let mut col = 0;
            for c in self.row_cells(r) {
                let span = self.colspan(c);
                let (mn, mx) = self.intrinsic(c);
                while mins.len() < col + span { mins.push(0); maxs.push(0); fixed.push(None); }
                if span == 1 {
                    mins[col] = mins[col].max(mn);
                    maxs[col] = maxs[col].max(mx);
                    if let Some(cs) = self.style(c) {
                        if let Len::Px(w) = cs.width {
                            let (_, bp, _) = sum_h(cs, 0);
                            fixed[col] = Some(fixed[col].unwrap_or(0).max(w + bp));
                        }
                    }
                } else {
                    spans.push((col, span, mn, mx));
                }
                col += span;
            }
        }
        for (col, span, mn, mx) in spans {
            let have_min: i32 = mins[col..col + span].iter().sum();
            let have_max: i32 = maxs[col..col + span].iter().sum();
            if mn > have_min { let add = (mn - have_min) / span as i32; for m in &mut mins[col..col + span] { *m += add; } }
            if mx > have_max { let add = (mx - have_max) / span as i32; for m in &mut maxs[col..col + span] { *m += add; } }
        }
        let n = mins.len();
        if n == 0 { return Vec::new(); }
        for i in 0..n { if let Some(f) = fixed[i] { mins[i] = mins[i].max(f.min(mins[i].max(f))); maxs[i] = f.max(mins[i]); } maxs[i] = maxs[i].max(mins[i]); }
        let avail = width - spacing * (n as i32 + 1);
        let sum_min: i32 = mins.iter().sum();
        let sum_max: i32 = maxs.iter().sum();
        let mut cols: Vec<i32> = if sum_max <= avail {
            let mut c = maxs.clone();
            if fixed_width && sum_max > 0 {
                // Spread the spare width over the auto columns, proportionally to max-content.
                let spare = avail - sum_max;
                let auto: i32 = (0..n).filter(|&i| fixed[i].is_none()).map(|i| maxs[i]).sum();
                for i in 0..n {
                    if auto > 0 { if fixed[i].is_none() { c[i] += (spare as i64 * maxs[i] as i64 / auto as i64) as i32; } }
                    else { c[i] += (spare as i64 * maxs[i] as i64 / sum_max as i64) as i32; }
                }
            }
            c
        } else if sum_min >= avail {
            mins.clone()
        } else {
            let spare = avail - sum_min;
            let range = (sum_max - sum_min).max(1);
            (0..n).map(|i| mins[i] + (spare as i64 * (maxs[i] - mins[i]) as i64 / range as i64) as i32).collect()
        };
        for c in &mut cols { *c = (*c).max(0); }
        cols
    }

    fn table(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32) -> (i32, Option<i32>) {
        let s = self.style_or_default(n);
        let spacing = if s.border_collapse { 0 } else {
            s.border_spacing.or_else(|| self.dom.attr(n, "cellspacing").and_then(|v| v.trim().parse().ok())).unwrap_or(2)
        };
        let mut y = cy;
        let mut first = None;
        // Captions first.
        for &c in &self.dom.nodes[n].children {
            if matches!(self.dom.nodes[c].kind, Kind::Element { .. }) && self.dom.tag(c) == Some("caption") && self.display(c) != Display::None {
                let r = self.block(c, cx, y, cw, None);
                y += r.height + r.margin_top + r.margin_bottom;
            }
        }
        let rows = self.table_rows(n);
        let fixed_width = s.width != Len::Auto;
        let cols = self.columns(&rows, cw, spacing, fixed_width);
        y += spacing;
        let measuring = self.measuring;
        for r in rows {
            let bg_index = self.items.len();
            let rs = self.style_or_default(r);
            if !measuring && rs.background >> 24 != 0 { self.items.push(Item::Rect { x: 0, y: 0, w: 0, h: 0, color: 0, radius: 0 }); }
            let cells = self.row_cells(r);
            let mut x = cx + spacing;
            let mut col = 0;
            let mut row_h = 0;
            let mut placed = if measuring { Vec::new() } else { Vec::with_capacity(cells.len()) };
            for c in cells {
                let span = self.colspan(c);
                let end = (col + span).min(cols.len());
                let w: i32 = cols[col.min(cols.len())..end].iter().sum::<i32>() + spacing * (end.saturating_sub(col) as i32 - 1).max(0);
                let start_items = self.items.len();
                let start_links = self.links.len();
                let res = self.block(c, x, y, w, Some(w));
                if first.is_none() { first = res.first_baseline; }
                row_h = row_h.max(res.height);
                if !measuring {
                    placed.push((c, x, w, res.height, start_items..self.items.len(), start_links..self.links.len()));
                }
                x += w + spacing;
                col = end;
            }
            if !measuring {
                let row_valign = self.dom.attr(r, "valign");
                // Cells stretch to the row height; middle vertical alignment by default.
                for (c, x, w, h, item_range, link_range) in placed {
                    let start_items = item_range.start;
                    let cs = self.style_or_default(c);
                    let valign = self.dom.attr(c, "valign").or(row_valign);
                    let dy = match valign {
                        Some(v) if v.eq_ignore_ascii_case("top") => 0,
                        Some(v) if v.eq_ignore_ascii_case("bottom") => row_h - h,
                        _ => (row_h - h) / 2,
                    };
                    if dy != 0 {
                        offset_items(&mut self.items[item_range.clone()], &mut self.affines, 0, dy);
                        for l in &mut self.links[link_range] { l.y += dy; }
                    }
                    // Grow the cell's own background to the full row.
                    if dy != 0 || h != row_h {
                        if let Some(Item::Rect { x: rx, y: ry, w: rw, h: rh, .. }) = self.items.get_mut(start_items) {
                            if *rx == x && *rw == w && cs.background >> 24 != 0 { *ry = y; *rh = row_h; }
                        }
                    }
                }
                if rs.background >> 24 != 0 { self.items[bg_index] = Item::Rect { x: cx, y, w: cw, h: row_h, color: rs.background, radius: 0 }; }
            }
            y += row_h + spacing;
        }
        (y - cy, first)
    }

    /// A lone `display: table-row` outside a table: cells side by side.
    fn row(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32) -> (i32, Option<i32>) {
        let cols = self.columns(&[n], cw, 0, true);
        let mut x = cx;
        let mut h = 0;
        let mut first = None;
        for (i, c) in self.row_cells(n).into_iter().enumerate() {
            let w = *cols.get(i).unwrap_or(&0);
            let r = self.block(c, x, cy, w, Some(w));
            if first.is_none() { first = r.first_baseline; }
            h = h.max(r.height);
            x += w;
        }
        (h, first)
    }

    fn flex(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32, own_h: Option<i32>) -> (i32, Option<i32>) {
        use crate::flexbox_layout::{
            compute_flexbox_layout, AlignItems, AlignSelf, Edges, FlexBasis, FlexContainerStyle,
            FlexDirection, FlexItem, FlexWrap, JustifyContent,
        };
        let s = self.style_or_default(n);
        let direction = match (s.flex_column, s.flex_reverse) {
            (false, false) => FlexDirection::Row,
            (false, true) => FlexDirection::RowReverse,
            (true, false) => FlexDirection::Column,
            (true, true) => FlexDirection::ColumnReverse,
        };
        let wrap = match (s.flex_wrap, s.flex_wrap_reverse) {
            (false, _) => FlexWrap::NoWrap,
            (true, false) => FlexWrap::Wrap,
            (true, true) => FlexWrap::WrapReverse,
        };
        let justify_content = match s.justify {
            Justify::Start => JustifyContent::FlexStart,
            Justify::End => JustifyContent::FlexEnd,
            Justify::Center => JustifyContent::Center,
            Justify::SpaceBetween => JustifyContent::SpaceBetween,
            Justify::SpaceAround => JustifyContent::SpaceAround,
            Justify::SpaceEvenly => JustifyContent::SpaceEvenly,
        };
        let container_style = FlexContainerStyle {
            direction,
            wrap,
            justify_content,
            align_items: s.align_items,
            align_content: s.align_content,
            row_gap: s.row_gap.max(0) as f32,
            column_gap: s.gap.max(0) as f32,
            padding: Edges::zero(),
            width: Some(cw.max(0) as f32),
            height: own_h.map(|h| h.max(0) as f32),
        };

        let mut children: Vec<NodeId> = Vec::new();
        for c in self.flat_children(n).iter().copied() {
            match &self.dom.nodes[c].kind {
                Kind::Text(t) if t.trim().is_empty() => continue,
                Kind::Element { .. } if self.display(c) == Display::None => continue,
                Kind::Element { .. } if self.out_of_flow(c) => {
                    if !self.measuring { self.abs.push((c, cx, cy)); }
                    continue;
                }
                _ => children.push(c),
            }
        }
        if children.is_empty() {
            return (0, None);
        }

        let to_flex_basis = |l: Len, bp: i32, box_sizing_border: bool| -> FlexBasis {
            match l {
                Len::Auto => FlexBasis::Auto,
                Len::Px(p) => FlexBasis::Px((if box_sizing_border { p.max(bp) } else { p + bp }).max(0) as f32),
                Len::Pct(p) => FlexBasis::Percent(p as f32 / 100.0),
                Len::Mix(px, pct) => FlexBasis::Px((px + (cw as i64 * pct as i64 / 10000) as i32 + if box_sizing_border { 0 } else { bp }).max(0) as f32),
            }
        };

        let mut flex_items: Vec<FlexItem> = Vec::with_capacity(children.len());
        let mut child_hbp: Vec<i32> = Vec::with_capacity(children.len());
        for (idx, &c) in children.iter().enumerate() {
            let (min_w, max_w) = self.intrinsic(c);
            let mut item = FlexItem::new(idx as u64);
            if matches!(self.dom.nodes[c].kind, Kind::Element { .. }) {
                let cs = self.style_or_default(c);
                let (hm, hbp, _) = sum_h(cs, cw);
                let vbp = cs.border[TOP] + cs.border[BOTTOM] + cs.padding[TOP].or_zero(cw) + cs.padding[BOTTOM].or_zero(cw);
                let mt = cs.margin[TOP].or_zero(cw).max(0) as f32;
                let mr = cs.margin[RIGHT].or_zero(cw).max(0) as f32;
                let mb = cs.margin[BOTTOM].or_zero(cw).max(0) as f32;
                let ml = cs.margin[LEFT].or_zero(cw).max(0) as f32;
                child_hbp.push(hbp);
                item.order = cs.flex_order;
                item.flex_grow = (cs.flex_grow.max(0) as f32) / 100.0;
                item.flex_shrink = (cs.flex_shrink.max(0) as f32) / 100.0;
                item.margin = Edges::new(mt, mr, mb, ml);
                item.align_self = cs.align_self;
                let need_base = s.align_items == AlignItems::Baseline || cs.align_self == AlignSelf::Baseline;

                if direction.is_row() {
                    let size = if cs.flex_basis != Len::Auto { cs.flex_basis } else { cs.width };
                    item.flex_basis = to_flex_basis(size, hbp, cs.box_sizing_border);
                    let probe_h_opt = cs.height.resolve(own_h.unwrap_or(0))
                        .map(|h| (if cs.box_sizing_border { h } else { h + vbp }).max(0) as f32);
                    let (probe_h, probe_base) = if probe_h_opt.is_some() && !need_base {
                        (0, None)
                    } else {
                        let probe_w = match item.flex_basis {
                            FlexBasis::Px(px) => px as i32,
                            FlexBasis::Percent(pct) => ((cw as f32 * pct / 100.0) as i32).max(0),
                            FlexBasis::Auto | FlexBasis::Content => (max_w - hm).max(0).min(cw.max(0)),
                        };
                        self.measure_element_block(c, probe_w, Some((probe_w - hbp).max(0)), need_base)
                    };
                    item.intrinsic_min_content = (min_w - hm).max(0) as f32;
                    item.intrinsic_max_content = (max_w - hm).max(0) as f32;
                    item.intrinsic_cross = probe_h_opt.unwrap_or(probe_h as f32);
                    item.baseline = probe_base.map(|b| b as f32);
                    item.min_main = cs.min_width.resolve(cw).map(|w| (if cs.box_sizing_border { w } else { w + hbp }).max(0) as f32);
                    item.max_main = cs.max_width.resolve(cw).map(|w| (if cs.box_sizing_border { w } else { w + hbp }).max(0) as f32);
                    item.min_cross = cs.min_height.resolve(own_h.unwrap_or(0)).map(|h| (if cs.box_sizing_border { h } else { h + vbp }).max(0) as f32).or(probe_h_opt);
                    item.max_cross = probe_h_opt;
                } else {
                    let def_cross_w = cs.width.resolve(cw)
                        .map(|w| (if cs.box_sizing_border { w } else { w + hbp }).max(0));
                    let cross_w = def_cross_w
                        .unwrap_or((max_w - hm).min((cw - hm).max(0)))
                        .max(0);
                    let (probe_h, probe_base) = self.measure_element_block(c, cross_w, Some((cross_w - hbp).max(0)), need_base);
                    item.flex_basis = if cs.flex_basis != Len::Auto {
                        match cs.flex_basis {
                            Len::Px(p) => FlexBasis::Px((if cs.box_sizing_border { p.max(vbp) } else { p + vbp }).max(0) as f32),
                            Len::Pct(p) => FlexBasis::Percent(p as f32 / 100.0),
                            _ => FlexBasis::Auto,
                        }
                    } else if let Some(h) = cs.height.resolve(own_h.unwrap_or(0)) {
                        FlexBasis::Px((if cs.box_sizing_border { h.max(vbp) } else { h + vbp }).max(0) as f32)
                    } else {
                        FlexBasis::Auto
                    };
                    item.intrinsic_min_content = probe_h.max(0) as f32;
                    item.intrinsic_max_content = probe_h.max(0) as f32;
                    item.intrinsic_cross = cross_w as f32;
                    item.baseline = probe_base.map(|b| b as f32);
                    item.min_main = cs.min_height.resolve(own_h.unwrap_or(0)).map(|h| (if cs.box_sizing_border { h } else { h + vbp }).max(0) as f32);
                    item.min_cross = cs.min_width.resolve(cw).map(|w| (if cs.box_sizing_border { w } else { w + hbp }).max(0) as f32).or(def_cross_w.map(|w| w as f32));
                    item.max_cross = cs.max_width.resolve(cw).map(|w| (if cs.box_sizing_border { w } else { w + hbp }).max(0) as f32).or(def_cross_w.map(|w| w as f32));
                }
            } else {
                child_hbp.push(0);
                let text_w = max_w.max(0).min(cw.max(0));
                let text_h = self.measure_inline_text(n, c, text_w);
                if direction.is_row() {
                    item.intrinsic_min_content = min_w.max(0) as f32;
                    item.intrinsic_max_content = max_w.max(0) as f32;
                    item.intrinsic_cross = text_h.max(0) as f32;
                } else {
                    item.intrinsic_min_content = text_h.max(0) as f32;
                    item.intrinsic_max_content = text_h.max(0) as f32;
                    item.intrinsic_cross = text_w as f32;
                }
            }
            flex_items.push(item);
        }

        let result = compute_flexbox_layout(&container_style, &flex_items);
        let container_h = round_f32(result.container_height).max(0);
        // During height-only measurement probes, skip re-laying out every child when baseline is unneeded.
        if self.measuring && !self.measure_need_baseline {
            return (container_h, None);
        }
        let mut first = None;
        for laid in &result.items {
            let idx = laid.source_index;
            let c = children[idx];
            let ix = cx + (laid.rect.x as i32);
            let iy = cy + (laid.rect.y as i32);
            let iw = ((laid.rect.x + laid.rect.width) as i32 - (laid.rect.x as i32)).max(0);
            let ih = ((laid.rect.y + laid.rect.height) as i32 - (laid.rect.y as i32)).max(0);
            if matches!(self.dom.nodes[c].kind, Kind::Text(_)) {
                if let Some((_, b)) = self.inline_context(n, &[c], ix, iy, iw.max(1)) {
                    if first.is_none() { first = b; }
                }
            } else {
                let cs = self.style_or_default(c);
                let hbp = child_hbp[idx];
                if cs.height == Len::Auto && ih > 0 {
                    let eff_align = cs.align_self.resolve(s.align_items);
                    if eff_align == AlignItems::Stretch || !direction.is_row() {
                        self.force_height = Some(ih);
                    }
                }
                let r = self.block(c, ix, iy, iw, Some((iw - hbp).max(0)));
                self.force_height = None;
                if first.is_none() { first = r.first_baseline; }
            }
            if self.measuring && first.is_some() {
                break;
            }
        }
        (container_h, first)
    }

    /// Probes an element's border-box height and relative first baseline without emitting
    /// display items or leaking state, memoized to prevent O(2^D) nested flex/grid reflow.
    fn measure_element_block(&mut self, c: NodeId, w: i32, content_w: Option<i32>, need_baseline: bool) -> (i32, Option<i32>) {
        let cw = w.max(0);
        let slot = hash_measure_key(c, cw, content_w, self.def_h, self.force_height);
        if let Some(entry) = self.measure_cache.get(slot) {
            if entry.occupied
                && entry.node == c
                && entry.cw == cw
                && entry.force_w == content_w
                && entry.def_h == self.def_h
                && entry.force_h == self.force_height
                && (entry.need_baseline || !need_baseline)
            {
                return (entry.height, if need_baseline { entry.first_baseline } else { None });
            }
        }
        let marks = (
            self.items.len(),
            self.affines.len(),
            self.links.len(),
            self.boxes.len(),
            self.anchors.len(),
            self.abs.len(),
            self.positioned.len(),
            self.floats.len(),
            self.float_max_bottom,
            self.has_clip,
            self.has_sticky,
            self.has_layer,
            self.measuring,
            self.measure_need_baseline,
            self.list_cursor,
        );
        self.measuring = true;
        self.measure_need_baseline = need_baseline;
        let r = self.block(c, 0, 0, cw, content_w);
        self.items.truncate(marks.0);
        self.affines.truncate(marks.1);
        self.links.truncate(marks.2);
        self.boxes.truncate(marks.3);
        self.anchors.truncate(marks.4);
        self.abs.truncate(marks.5);
        self.positioned.truncate(marks.6);
        self.floats.truncate(marks.7);
        self.float_max_bottom = marks.8;
        self.has_clip = marks.9;
        self.has_sticky = marks.10;
        self.has_layer = marks.11;
        self.measuring = marks.12;
        self.measure_need_baseline = marks.13;
        self.list_cursor = marks.14;
        let h = r.height.max(0);
        if self.measure_cache.is_empty() {
            self.measure_cache = alloc::vec![MeasureSlot::EMPTY; MEASURE_CACHE_SLOTS];
        }
        self.measure_cache[slot] = MeasureSlot {
            occupied: true,
            node: c,
            cw,
            force_w: content_w,
            def_h: self.def_h,
            force_h: self.force_height,
            need_baseline,
            height: h,
            first_baseline: r.first_baseline,
        };
        (h, r.first_baseline)
    }

    fn measure_inline_text(&mut self, container: NodeId, text_node: NodeId, w: i32) -> i32 {
        let prev_measuring = self.measuring;
        let prev_need_base = self.measure_need_baseline;
        let marks = (self.items.len(), self.links.len(), self.boxes.len(), self.anchors.len(), self.abs.len(), self.positioned.len(), self.floats.len(), self.float_max_bottom);
        self.measuring = true;
        self.measure_need_baseline = false;
        let h = self.inline_context(container, &[text_node], 0, 0, w.max(1)).map_or(0, |(h, _)| h);
        self.items.truncate(marks.0);
        self.links.truncate(marks.1);
        self.boxes.truncate(marks.2);
        self.anchors.truncate(marks.3);
        self.abs.truncate(marks.4);
        self.positioned.truncate(marks.5);
        self.floats.truncate(marks.6);
        self.float_max_bottom = marks.7;
        self.measuring = prev_measuring;
        self.measure_need_baseline = prev_need_base;
        h.max(0)
    }

    /// Column widths of a grid `cw` wide holding `count` items.
    fn grid_tracks(&mut self, s: &Style, cw: i32, items: &[(NodeId, style::GridPlace)]) -> Vec<i32> {
        use style::Track;
        let gap = s.gap;
        let mut tracks: Vec<Track> = s.grid_columns.clone();
        if let Some((t, fit)) = s.grid_auto {
            let min = match t { Track::Len(l) | Track::MinMax(l, _) => l.resolve(cw).unwrap_or(0), _ => 0 }.max(1);
            let fixed: i32 = tracks.iter().map(|t| match t { Track::Len(l) | Track::MinMax(l, _) => l.or_zero(cw).saturating_add(gap), _ => gap }).fold(0i32, i32::saturating_add);
            let denom = min.saturating_add(gap).max(1);
            let mut n = (cw.saturating_sub(fixed).saturating_add(gap) / denom).clamp(1, 1000) as usize;
            if fit { n = n.min(items.len().saturating_sub(tracks.len()).max(1)); }
            for _ in 0..n { tracks.push(t); }
        }
        if tracks.is_empty() { tracks.push(Track::Fr(100)); }
        let n = tracks.len();
        // Auto tracks (and minmax(.., auto)) take the widest single-column item in them.
        let mut content = alloc::vec![(0i32, 0i32); n];
        let mut col = 0;
        for (c, g) in items {
            let span = g.span.max(1) as usize;
            let start = if g.start != 0 { line_index(g.start, n) } else { col };
            if span == 1 && g.end == 0 && start < n {
                let (min, max) = self.intrinsic(*c);
                content[start].0 = content[start].0.max(min);
                content[start].1 = content[start].1.max(max);
            }
            col = (start + span) % n.max(1);
        }
        let gaps = gap * (n as i32 - 1);
        let mut w: Vec<i32> = tracks.iter().enumerate().map(|(i, t)| match t {
            Track::Len(l) => l.or_zero(cw),
            Track::Auto => content[i].1,
            Track::MinMax(l, 0) => l.resolve(cw).unwrap_or(content[i].0).max(content[i].0),
            Track::MinMax(l, _) => l.resolve(cw).unwrap_or(content[i].0),
            Track::Fr(_) => 0,
        }).collect();
        let fr_total: i32 = tracks.iter().map(|t| match t { Track::Fr(f) | Track::MinMax(_, f) => *f, _ => 0 }).sum();
        let fixed: i32 = tracks.iter().zip(&w).filter(|(t, _)| !matches!(t, Track::Fr(_) | Track::MinMax(_, 1..))).map(|(_, w)| *w).sum();
        let auto: Vec<usize> = (0..n).filter(|&i| matches!(tracks[i], Track::Auto | Track::MinMax(_, 0))).collect();
        let mut free = cw - gaps - fixed;
        if fixed + gaps > cw && !auto.is_empty() {
            // Too wide: auto tracks give back down to their min-content.
            let over = fixed + gaps - cw;
            let room: i32 = auto.iter().map(|&i| (w[i] - content[i].0).max(0)).sum();
            if room > 0 { for &i in &auto { let r = (w[i] - content[i].0).max(0); w[i] -= (over.min(room) as i64 * r as i64 / room as i64) as i32; } }
            free = cw - gaps - w.iter().enumerate().filter(|(i, _)| !matches!(tracks[*i], Track::Fr(_) | Track::MinMax(_, 1..))).map(|(_, w)| *w).sum::<i32>();
        }
        if fr_total > 0 {
            // Flexible tracks share what is left, never below their minimum; a track held at
            // its minimum leaves the rest to the others.
            let mut flex: Vec<usize> = (0..n).filter(|&i| matches!(tracks[i], Track::Fr(_) | Track::MinMax(_, 1..))).collect();
            let mut left = free.max(0);
            loop {
                let total: i32 = flex.iter().map(|&i| match tracks[i] { Track::Fr(f) | Track::MinMax(_, f) => f, _ => 0 }).sum::<i32>().max(1);
                let share = |i: usize| (left as i64 * match tracks[i] { Track::Fr(f) | Track::MinMax(_, f) => f, _ => 0 } as i64 / total as i64) as i32;
                let pinned: Vec<usize> = flex.iter().copied().filter(|&i| share(i) < w[i]).collect();
                if pinned.is_empty() {
                    for &i in &flex { w[i] = share(i); }
                    // Rounding leftovers go to the last flexible track so the grid fills exactly.
                    if let Some(&last) = flex.last() { w[last] += left - flex.iter().map(|&i| w[i]).sum::<i32>(); }
                    break;
                }
                for i in pinned { left -= w[i]; flex.retain(|&j| j != i); }
                left = left.max(0);
                if flex.is_empty() { break; }
            }
        } else if free > 0 && !auto.is_empty() {
            // Auto tracks stretch to fill the grid.
            let each = free / auto.len() as i32;
            for &i in &auto { w[i] += each; }
        }
        for v in &mut w { *v = (*v).max(0); }
        w
    }

    /// `display: grid`: full W3C CSS Grid placement & track sizing via `crate::grid::layout_grid`,
    /// with named template areas delegated to `grid_by_areas`.
    fn grid(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32, own_h: Option<i32>) -> (i32, Option<i32>) {
        let s = self.style_or_default(n);
        let mut items: Vec<(NodeId, style::GridPlace)> = Vec::new();
        let mut areas: Vec<Option<[usize; 4]>> = Vec::new();
        for &c in self.flat_children(n).iter() {
            match &self.dom.nodes[c].kind {
                Kind::Text(t) if t.trim().is_empty() => continue,
                Kind::Element { .. } if self.display(c) == Display::None => continue,
                Kind::Element { .. } if self.out_of_flow(c) => {
                    if !self.measuring { self.abs.push((c, cx, cy)); }
                    continue;
                }
                Kind::Element { .. } => {
                    let cs = self.style_or_default(c);
                    let area = cs.grid_area.as_ref().and_then(|name| s.grid_areas.iter().find(|(n, _)| n == name)).map(|(_, a)| *a);
                    areas.push(area);
                    items.push((c, match area {
                        Some([_, c0, _, cols]) => style::GridPlace { start: c0 as i32 + 1, end: (c0 + cols) as i32 + 1, span: 0 },
                        None => cs.grid_column,
                    }));
                }
                _ => { areas.push(None); items.push((c, style::GridPlace::default())); }
            }
        }
        if items.is_empty() { return (0, None); }
        if !s.grid_areas.is_empty() {
            let cols = self.grid_tracks(s, cw, &items);
            if !cols.is_empty() { return self.grid_by_areas(n, cx, cy, cw, &cols, &items, &areas); }
        }

        let to_track = |t: style::Track, basis: i32| -> crate::grid::TrackSize {
            let to_len = |l: Len| -> crate::grid::TrackSize {
                match l {
                    Len::Auto => crate::grid::TrackSize::Auto,
                    Len::Px(p) => crate::grid::TrackSize::Px(p.max(0) as f32),
                    Len::Pct(p) => crate::grid::TrackSize::Pct(p as f32 / 100.0),
                    Len::Mix(px, p) => crate::grid::TrackSize::Px((px + (basis as i64 * p as i64 / 10000) as i32).max(0) as f32),
                }
            };
            match t {
                style::Track::Len(l) => to_len(l),
                style::Track::Fr(f) => crate::grid::TrackSize::Fr((f.max(0) as f32) / 100.0),
                style::Track::Auto => crate::grid::TrackSize::Auto,
                style::Track::MinMax(min_l, fr) => {
                    let min_t = to_len(min_l);
                    let max_t = if fr > 0 { crate::grid::TrackSize::Fr(fr as f32 / 100.0) } else { crate::grid::TrackSize::Auto };
                    crate::grid::TrackSize::minmax(min_t, max_t)
                }
            }
        };
        let to_place = |g: style::GridPlace| -> crate::grid::GridPlacement {
            use crate::grid::{GridLine, GridPlacement};
            let line = |v: i32| if v == 0 { GridLine::Auto } else { GridLine::Line(v) };
            let end = if g.end != 0 { GridLine::Line(g.end) } else if g.span > 1 { GridLine::Span(g.span as usize) } else { GridLine::Auto };
            GridPlacement { start: line(g.start), end }
        };

        let mut col_tracks: Vec<crate::grid::TrackSize> = s.grid_columns.iter().map(|&t| to_track(t, cw)).collect();
        if let Some((t, fit)) = s.grid_auto {
            let min = match t { style::Track::Len(l) | style::Track::MinMax(l, _) => l.resolve(cw).unwrap_or(0), _ => 0 }.max(1);
            let fixed: i32 = s.grid_columns.iter().map(|t| match t { style::Track::Len(l) | style::Track::MinMax(l, _) => l.or_zero(cw).saturating_add(s.gap), _ => s.gap }).fold(0i32, i32::saturating_add);
            let denom = min.saturating_add(s.gap).max(1);
            let mut n_auto = (cw.saturating_sub(fixed).saturating_add(s.gap) / denom).clamp(1, 1000) as usize;
            if fit { n_auto = n_auto.min(items.len().saturating_sub(col_tracks.len()).max(1)); }
            let ts = to_track(t, cw);
            for _ in 0..n_auto { col_tracks.push(ts.clone()); }
        }
        if col_tracks.is_empty() {
            col_tracks.push(crate::grid::TrackSize::Fr(1.0));
        }
        let row_tracks: Vec<crate::grid::TrackSize> = s.grid_rows.iter().map(|&t| to_track(t, own_h.unwrap_or(0))).collect();
        let gcontainer = crate::grid::GridContainer::new(col_tracks, row_tracks)
            .with_gaps(s.gap as f32, s.row_gap as f32)
            .with_auto_flow(s.grid_auto_flow)
            .with_auto_columns(to_track(s.grid_auto_columns, cw))
            .with_auto_rows(to_track(s.grid_auto_rows, own_h.unwrap_or(0)));

        let mut gitems: Vec<crate::grid::GridItem> = Vec::with_capacity(items.len());
        for (idx, &(c, gcol)) in items.iter().enumerate() {
            let (min_w, max_w) = self.intrinsic(c);
            let grow = if matches!(self.dom.nodes[c].kind, Kind::Element { .. }) {
                self.style_or_default(c).grid_row
            } else {
                style::GridPlace::default()
            };
            gitems.push(
                crate::grid::GridItem::new(idx)
                    .with_col(to_place(gcol))
                    .with_row(to_place(grow))
                    .with_intrinsic(min_w.max(0) as f32, max_w.max(0) as f32, 0.0, 0.0),
            );
        }
        // Pass 1: resolve column tracks so we can measure each item's row height at its exact column width.
        let pass1 = crate::grid::layout_grid(&gcontainer, &gitems, cw.max(0) as f32, own_h.map(|h| h.max(0) as f32));
        for (gi, placed) in gitems.iter_mut().zip(&pass1.items) {
            let c = items[placed.id].0;
            let pw = round_f32(placed.width).max(0);
            let h = if matches!(self.dom.nodes[c].kind, Kind::Text(_)) {
                self.measure_inline_text(n, c, pw)
            } else {
                let cs = self.style_or_default(c);
                let (m, _, _) = sum_h(cs, cw);
                let (mt, mb) = (cs.margin[TOP].or_zero(cw), cs.margin[BOTTOM].or_zero(cw));
                let (bh, _) = self.measure_element_block(c, pw, Some((pw - m).max(0)), false);
                bh + mt + mb
            };
            gi.min_height = h.max(0) as f32;
            gi.max_height = h.max(0) as f32;
        }
        // Pass 2: finalize track positions and emit each child ONCE into its resolved grid cell.
        let glayout = crate::grid::layout_grid(&gcontainer, &gitems, cw.max(0) as f32, own_h.map(|h| h.max(0) as f32));
        let total_h = round_f32(glayout.total_height).max(0);
        if self.measuring && !self.measure_need_baseline {
            return (total_h, None);
        }
        let mut first = None;
        for placed in &glayout.items {
            let c = items[placed.id].0;
            let ix = cx + (placed.x as i32);
            let iy = cy + (placed.y as i32);
            let iw = ((placed.x + placed.width) as i32 - (placed.x as i32)).max(0);
            let ih = ((placed.y + placed.height) as i32 - (placed.y as i32)).max(0);
            if matches!(self.dom.nodes[c].kind, Kind::Text(_)) {
                if let Some((_, b)) = self.inline_context(n, &[c], ix, iy, iw.max(1)) {
                    if first.is_none() { first = b; }
                }
            } else {
                let cs = self.style_or_default(c);
                let (m, _, _) = sum_h(cs, cw);
                let (mt, mb) = (cs.margin[TOP].or_zero(cw), cs.margin[BOTTOM].or_zero(cw));
                let center_y = if s.align_center && ih > (gitems[placed.id].max_height as i32) {
                    (ih - (gitems[placed.id].max_height as i32)) / 2
                } else {
                    if !s.align_center && cs.height == Len::Auto && ih > mt + mb {
                        self.force_height = Some((ih - mt - mb).max(0));
                    }
                    0
                };
                let r = self.block(c, ix, iy + mt + center_y, iw, Some((iw - m).max(0)));
                self.force_height = None;
                if first.is_none() { first = r.first_baseline; }
            }
            if self.measuring && first.is_some() {
                break;
            }
        }
        (total_h, first)
    }

    /// A grid with `grid-template-areas`: items that name an area go to its cells (and
    /// may span rows), the others fill the cells no area claims, row by row. Rows are
    /// as tall as their content; an item spanning rows adds what it still needs to its
    /// last row.
    fn grid_by_areas(&mut self, n: NodeId, cx: i32, cy: i32, cw: i32, cols: &[i32], items: &[(NodeId, style::GridPlace)], areas: &[Option<[usize; 4]>]) -> (i32, Option<i32>) {
        let s = self.style_or_default(n);
        let n_cols = cols.len();
        let mut xs = Vec::with_capacity(n_cols + 1);
        let mut x = cx;
        for w in cols { xs.push(x); x += w + s.gap; }
        xs.push(x);
        // Cells that belong to a named area are not for the unnamed items.
        let mut taken: Vec<Vec<bool>> = Vec::new();
        let claim = |taken: &mut Vec<Vec<bool>>, r0: usize, c0: usize, rows: usize, span: usize| {
            while taken.len() < r0 + rows { taken.push(alloc::vec![false; n_cols]); }
            for row in &mut taken[r0..r0 + rows] { for cell in &mut row[c0..c0 + span] { *cell = true; } }
        };
        let fit = |a: [usize; 4]| { let c0 = a[1].min(n_cols - 1); [a[0], c0, a[2].max(1), a[3].clamp(1, n_cols - c0)] };
        for (_, a) in &s.grid_areas { let [r0, c0, rows, span] = fit(*a); claim(&mut taken, r0, c0, rows, span); }
        // (node, first row, first column, rows, columns), in document order.
        let mut placed: Vec<(NodeId, usize, usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut next = (0usize, 0usize);
        for ((c, _), area) in items.iter().zip(areas) {
            let [r0, c0, rows, span] = match area {
                Some(a) => fit(*a),
                None => loop {
                    let (r, col) = next;
                    next = if col + 1 >= n_cols { (r + 1, 0) } else { (r, col + 1) };
                    if taken.get(r).is_none_or(|row| !row[col]) { claim(&mut taken, r, col, 1, 1); break [r, col, 1, 1]; }
                },
            };
            placed.push((*c, r0, c0, rows, span));
        }
        let rows = placed.iter().map(|p| p.1 + p.3).max().unwrap_or(0);
        // Bucket items by start row and end row so placement runs in O(N + R) instead of O(N * R).
        let mut starts: Vec<Vec<usize>> = alloc::vec![Vec::new(); rows];
        let mut ends: Vec<Vec<usize>> = alloc::vec![Vec::new(); rows];
        for (k, &(_, r0, _, span_rows, _)) in placed.iter().enumerate() {
            starts[r0].push(k);
            ends[r0 + span_rows - 1].push(k);
        }
        let mut heights = alloc::vec![0; placed.len()];
        let mut row_y = Vec::with_capacity(rows);
        let (mut y, mut first) = (cy, None);
        let gap = s.gap;
        for r in 0..rows {
            row_y.push(y);
            for &k in &starts[r] {
                let (c, _, c0, _, span) = placed[k];
                heights[k] = self.grid_cell(n, c, c0, span, &xs, y, cw, gap, &mut first);
            }
            let mut row_h = 0;
            for &k in &ends[r] {
                let r0 = placed[k].1;
                row_h = row_h.max(heights[k] - (y - row_y[r0]));
            }
            y += row_h;
            if row_h > 0 && r + 1 < rows { y += s.row_gap; }
        }
        (y - cy, first)
    }

    /// Lays out one grid item into columns `at..at+span`; returns its margin-box height.
    fn grid_cell(&mut self, n: NodeId, c: NodeId, at: usize, span: usize, xs: &[i32], y: i32, cw: i32, gap: i32, first: &mut Option<i32>) -> i32 {
        let x = xs[at];
        let w = xs[at + span] - x - gap;
        if matches!(self.dom.nodes[c].kind, Kind::Text(_)) {
            self.inline_context(n, &[c], x, y, w).map_or(0, |(h, b)| { if first.is_none() { *first = b; } h })
        } else {
            let cs = self.style_or_default(c);
            let (m, _, _) = sum_h(cs, cw);
            let (mt, _) = (cs.margin[TOP].or_zero(cw), cs.margin[BOTTOM].or_zero(cw));
            let r = self.block(c, x, y + mt, w, Some(w - m));
            if first.is_none() { *first = r.first_baseline; }
            r.height + mt + r.margin_bottom
        }
    }

    /// (min-content, max-content) border-box widths, margins included.
    fn intrinsic(&mut self, n: NodeId) -> (i32, i32) {
        if let Some(v) = self.intrinsic[n] { return v; }
        let v = self.compute_intrinsic(n);
        self.intrinsic[n] = Some(v);
        v
    }

    fn compute_intrinsic(&mut self, n: NodeId) -> (i32, i32) {
        let parent_style = |this: &Self, n: NodeId| -> &'a Style {
            let mut p = this.dom.nodes[n].parent;
            while let Some(x) = p {
                if let Some(s) = this.style(x) { return s; }
                p = this.dom.nodes[x].parent;
            }
            this.default_style
        };
        match &self.dom.nodes[n].kind {
            Kind::Document => (0, 0),
            Kind::Text(t) => {
                if t.is_empty() { return (0, 0); }
                let s = parent_style(self, n);
                if !matches!(s.white_space, WhiteSpace::Pre | WhiteSpace::PreWrap) && t.bytes().all(is_space) {
                    return (0, 0);
                }
                let font = font_of(s);
                if matches!(s.white_space, WhiteSpace::Pre | WhiteSpace::PreWrap) {
                    let w = t.split('\n').map(|l| self.host.text_width(&expand_tabs(l), font)).max().unwrap_or(0);
                    return (if s.white_space == WhiteSpace::Pre { w } else { 0 }, w);
                }
                let space = self.host.text_width(" ", font);
                let mut min = 0;
                let mut max = 0;
                let mut cap = true;
                let mut count = 0;
                for w in t.split_ascii_whitespace() {
                    let w = transform(w, s.transform, &mut cap);
                    let ww = self.host.text_width(&w, font);
                    min = min.max(ww);
                    max += ww + if count > 0 { space } else { 0 };
                    count += 1;
                }
                if count > 0 && t.starts_with(|c: char| c.is_ascii_whitespace()) { max += space; }
                if s.white_space == WhiteSpace::NoWrap { min = max; }
                (min, max)
            }
            Kind::Element { tag, .. } => {
                let Some(s) = self.style(n) else { return (0, 0) };
                if s.display == Display::None { return (0, 0); }
                let (m, bp, _) = sum_h(s, 0);
                if let Some(w) = s.width.resolve(0).filter(|_| matches!(s.width, Len::Px(_))) {
                    let w = if s.box_sizing_border { w + m } else { w + bp + m };
                    return (w, w);
                }
                let tag = tag.as_str();
                if matches!(tag, "img" | "svg" | "canvas" | "video" | "audio" | "iframe" | "object" | "embed") {
                    let src = self.picture_src(n, tag);
                    let natural = if tag == "canvas" { Some(self.canvas_size(n)) } else if tag == "svg" && self.dom.attr(n, "src").is_none() { self.svg_size(n) } else if tag == "audio" { Some((300, 32)) } else { self.host.image_size(&src).map(|(w, h)| (crate::style::zoomed(w), crate::style::zoomed(h))) };
                    // A percentage is indefinite during intrinsic contribution sizing.
                    let height = s.height.resolve(0).filter(|_| matches!(s.height, Len::Px(_)));
                    let w = match (height, natural) {
                        (Some(h), Some((nw, nh))) if nh > 0 => (h as i64 * nw as i64 / nh as i64).clamp(0, i32::MAX as i64) as i32,
                        (_, Some((nw, _))) => nw,
                        _ => if tag == "img" { 0 } else { 300 },
                    };
                    let w = w.saturating_add(m).saturating_add(bp);
                    return (w, w);
                }
                if matches!(tag, "input" | "select" | "textarea") {
                    let saved = core::mem::take(&mut self.items);
                    let (w, _) = self.control(n, s, tag, None);
                    self.items = saved;
                    return (w + m, w + m);
                }
                if tag == "br" { return (0, 0); }
                let mut min = 0;
                let mut max: i32 = 0;
                let mut run = 0;
                let children: &'a [NodeId] = &self.dom.nodes[n].children;
                let row_like = matches!(s.display, Display::TableRow) || (s.display == Display::Flex && !s.flex_column);
                if s.display == Display::Table {
                    let rows = self.table_rows(n);
                    for r in rows {
                        let (mut rmin, mut rmax) = (0, 0);
                        for c in self.row_cells(r) { let (a, b) = self.intrinsic(c); rmin += a + 2; rmax += b + 2; }
                        min = min.max(rmin);
                        max = max.max(rmax);
                    }
                    return (min + bp + m + 2, max + bp + m + 2);
                }
                let mut count = 0;
                for &c in children {
                    if self.out_of_flow(c) { continue; }
                    let (cmin, cmax) = self.intrinsic(c);
                    if row_like {
                        if matches!(&self.dom.nodes[c].kind, Kind::Text(t) if t.trim().is_empty()) { continue; }
                        min += cmin;
                        max += cmax + if count > 0 { s.gap } else { 0 };
                        count += 1;
                        continue;
                    }
                    min = min.max(cmin);
                    if self.is_block(c) {
                        max = max.max(run).max(cmax);
                        run = 0;
                    } else {
                        run += cmax;
                    }
                }
                max = max.max(run);
                // ::before and ::after text sits in the first and last line.
                let extra: i32 = s.generated_text.iter().flatten().map(|t| self.host.text_width(t, font_of(s))).sum();
                if extra > 0 { max += extra; min += extra; }
                if s.white_space == WhiteSpace::NoWrap && !row_like { min = max; }
                (min + bp + m, max + bp + m)
            }
        }
    }
}

fn paint_slot_count(s: &Style) -> usize {
    let shadows = match s.shadow {
        Some((_, _, blur, _, _)) => if blur > 0 { (blur / 3).clamp(2, 5) as usize } else { 1 },
        None => 0,
    };
    let b = s.border;
    let c = s.border_color;
    let uniform = b.iter().all(|v| *v == b[0]) && c.iter().all(|v| *v == c[0]);
    let box_items = if s.radius > 0 && uniform && b[0] > 0 && s.background >> 24 == 0xFF {
        2
    } else {
        1 + usize::from(b[TOP] > 0) + usize::from(b[BOTTOM] > 0) + usize::from(b[LEFT] > 0) + usize::from(b[RIGHT] > 0)
    };
    shadows + box_items
}

#[inline(always)]
fn is_space(b: u8) -> bool { b <= b' ' && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c') }

fn expand_tabs(s: &str) -> Cow<'_, str> {
    if !s.as_bytes().contains(&b'\t') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    let mut col = 0;
    for c in s.chars() {
        if c == '\t' { let n = 8 - col % 8; for _ in 0..n { out.push(' '); } col += n; } else { out.push(c); col += 1; }
    }
    Cow::Owned(out)
}

fn transform<'a>(w: &'a str, t: Transform, cap: &mut bool) -> Cow<'a, str> {
    let has_nbsp = w.as_bytes().contains(&0xC2) && w.contains('\u{A0}');
    if t == Transform::None && !has_nbsp {
        return Cow::Borrowed(w);
    }
    let clean: Cow<'a, str> = if has_nbsp { Cow::Owned(w.replace('\u{A0}', " ")) } else { Cow::Borrowed(w) };
    match t {
        Transform::None => clean,
        Transform::Upper => Cow::Owned(clean.to_uppercase()),
        Transform::Lower => Cow::Owned(clean.to_lowercase()),
        Transform::Capitalize => {
            let mut out = String::with_capacity(clean.len());
            for c in clean.chars() {
                if *cap && c.is_alphabetic() { out.extend(c.to_uppercase()); *cap = false; } else { out.push(c); }
            }
            *cap = true;
            Cow::Owned(out)
        }
    }
}

/// Native implementation of Blink's ParseHTMLInteger rules for signed HTML attributes.
/// https://chromium.googlesource.com/chromium/src/+/3d81e41b6f3ac8bcae63b32e8145c9eb0cd60a2d/third_party/blink/renderer/core/html/parser/html_parser_idioms.cc
fn html_integer(input: &str) -> Option<i32> {
    let input = input.trim_start_matches([' ', '\t', '\n', '\r', '\x0c']);
    let sign_len = usize::from(input.starts_with(['+', '-']));
    let digits = input.as_bytes()[sign_len..].iter().take_while(|b| b.is_ascii_digit()).count();
    input[..sign_len + digits].parse().ok()
}

fn itoa(n: i32) -> String { alloc::format!("{}", n) }

fn alpha(mut n: i32, upper: bool) -> String {
    if n <= 0 { return itoa(n); }
    let mut s = Vec::new();
    while n > 0 { n -= 1; s.push((if upper { b'A' } else { b'a' }) + (n % 26) as u8); n /= 26; }
    s.reverse();
    String::from_utf8(s).unwrap_or_default()
}

fn roman(mut n: i32, upper: bool) -> String {
    if !(1..4000).contains(&n) { return itoa(n); }
    let table = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")];
    let mut s = String::new();
    for (v, r) in table { while n >= v { s.push_str(r); n -= v; } }
    if upper { s.to_uppercase() } else { s }
}

/// Splits a [`Page`] item list into the ones that touch rows `top..bottom`.
pub fn visible(page: &Page, top: i32, bottom: i32) -> impl Iterator<Item = &Item> {
    page.items.iter().filter(move |i| { let (a, b) = i.vertical_span(); b > top && a < bottom })
}
