// SPDX-License-Identifier: GPL-3.0-only
//! The cascade: which declarations apply to each element, in which order, and the
//! computed values that layout reads. Lengths stay relative (`%`, `auto`) where only
//! layout can resolve them; `em`/`rem`/`pt` become pixels here.
use crate::css::{self, Declaration, Sheet};
use crate::dom::{Dom, Kind, NodeId};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Display { None, Block, Inline, InlineBlock, ListItem, Table, TableRow, TableCell, Flex, Grid, Contents }

/// One `grid-template-columns` track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track { Len(Len), /// hundredths of an `fr`
    Fr(i32), Auto, /// `minmax(min, max)` whose max is a flexible (`fr`, hundredths) or, with 0, `auto` size
    MinMax(Len, i32) }

/// Where a grid item goes along the columns: lines are 1-based, negative ones count from
/// the end, 0 is `auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GridPlace { pub start: i32, pub end: i32, pub span: i32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Len { Auto, Px(i32), /// hundredths of a percent
    Pct(i32),
    /// `calc()` mixing both: pixels plus hundredths of a percent.
    Mix(i32, i32) }

impl Len {
    pub fn resolve(self, base: i32) -> Option<i32> {
        match self { Len::Auto => None, Len::Px(p) => Some(p), Len::Pct(p) => Some((base as i64 * p as i64 / 10000) as i32), Len::Mix(px, p) => Some(px + (base as i64 * p as i64 / 10000) as i32) }
    }
    pub fn or_zero(self, base: i32) -> i32 { self.resolve(base).unwrap_or(0) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align { Left, Center, Right, Justify }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhiteSpace { Normal, NoWrap, Pre, PreWrap, PreLine }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListStyle { None, Disc, Circle, Square, Decimal, LowerAlpha, UpperAlpha, LowerRoman, UpperRoman }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform { None, Upper, Lower, Capitalize }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position { Static, Relative, Absolute, Fixed, Sticky }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Justify { Start, Center, End, SpaceBetween, SpaceAround, SpaceEvenly }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float { None, Left, Right }

/// A CSS animation: `@keyframes` name and timing.
#[derive(Clone, Debug, PartialEq)]
pub struct Animation {
    pub name: String,
    pub duration_ms: u32,
    pub delay_ms: i32,
    /// Iterations in hundredths; `u32::MAX` is infinite.
    pub iterations: u32,
    pub alternate: bool,
    pub reverse: bool,
    /// 0 linear, 1 ease, 2 ease-in, 3 ease-out, 4 ease-in-out, 100+n steps(n).
    pub timing: u32,
    pub fill_forwards: bool,
    pub fill_backwards: bool,
}

impl Default for Animation {
    fn default() -> Self { Animation { name: String::new(), duration_ms: 0, delay_ms: 0, iterations: 100, alternate: false, reverse: false, timing: 1, fill_forwards: false, fill_backwards: false } }
}

/// One entry of `transition`: a property (or `all`) and its timing.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub property: String,
    pub duration_ms: u32,
    pub delay_ms: i32,
    /// As [`Animation::timing`].
    pub timing: u32,
}

/// A running transition of one property of one element.
#[derive(Clone, Debug)]
pub struct Running {
    pub from: String,
    pub to: String,
    pub start: u64,
    pub duration_ms: u32,
    pub timing: u32,
}

/// What transitions remember between stylings: each property's last value and the
/// transitions under way, by element and property.
#[derive(Clone, Debug, Default)]
pub struct TransitionState {
    /// Each element's [`TRANSITIONED`] values, in that order.
    pub last: BTreeMap<NodeId, Vec<String>>,
    pub running: BTreeMap<(NodeId, String), Running>,
}

/// Colours are 0xAARRGGBB (straight alpha).
#[derive(Clone, Debug)]
pub struct Style {
    pub display: Display,
    pub color: u32,
    pub background: u32,
    pub font_size: i32,
    pub bold: bool,
    pub italic: bool,
    pub mono: bool,
    /// Pixels; 0 means `normal`.
    pub line_height: i32,
    pub align: Align,
    pub white_space: WhiteSpace,
    pub pixelated_images: bool,
    pub underline: bool,
    pub strike: bool,
    pub transform: Transform,
    pub list_style: ListStyle,
    pub hidden: bool,
    /// Whether this element participates in pointer hit testing (inherited).
    pub pointer_events: bool,
    pub margin: [Len; 4],
    pub padding: [Len; 4],
    pub border: [i32; 4],
    pub border_color: [u32; 4],
    pub radius: i32,
    pub width: Len,
    pub height: Len,
    pub(crate) generated: [Option<GeneratedBlock>; 2],
    /// Plain text from `::before` and `::after` (`content: ", "`), set in the
    /// element's own font and colour.
    pub(crate) generated_text: [Option<String>; 2],
    pub min_width: Len,
    pub max_width: Len,
    pub min_height: Len,
    pub position: Position,
    /// `top`, `right`, `bottom`, `left` for positioned boxes.
    pub inset: [Len; 4],
    /// `z-index`; `None` is `auto`.
    pub z_index: Option<i32>,
    pub float: Float,
    /// `clear`: bit 0 left, bit 1 right.
    pub clear: u8,
    /// `overflow` other than `visible`: the box contains its floats.
    pub overflow_clip: bool,
    pub flex_column: bool,
    pub flex_reverse: bool,
    pub flex_wrap: bool,
    pub flex_wrap_reverse: bool,
    pub flex_grow: i32,
    /// `flex-shrink` in hundredths (default 100 = 1.0).
    pub flex_shrink: i32,
    pub flex_order: i32,
    /// `flex-basis`; `Auto` means the content size.
    pub flex_basis: Len,
    pub border_collapse: bool,
    /// `border-spacing` in pixels, when set.
    pub border_spacing: Option<i32>,
    pub justify: Justify,
    pub align_center: bool,
    pub align_items: crate::flexbox_layout::AlignItems,
    pub align_self: crate::flexbox_layout::AlignSelf,
    pub align_content: crate::flexbox_layout::AlignContent,
    pub gap: i32,
    pub row_gap: i32,
    pub grid_columns: Vec<Track>,
    pub grid_rows: Vec<Track>,
    /// `repeat(auto-fill | auto-fit, track)`: the track, and whether empty tracks collapse.
    pub grid_auto: Option<(Track, bool)>,
    pub grid_auto_rows: Track,
    pub grid_auto_columns: Track,
    pub grid_auto_flow: crate::grid::AutoFlow,
    pub grid_column: GridPlace,
    pub grid_row: GridPlace,
    pub container_type: crate::container_queries::ContainerType,
    pub container_names: Vec<String>,
    /// `grid-template-areas` of a grid container: each named area's cells as
    /// (name, first row, first column, rows, columns), 0-based.
    pub grid_areas: Vec<(String, [usize; 4])>,
    /// `grid-area: name` of a grid item.
    pub grid_area: Option<String>,
    pub box_sizing_border: bool,
    pub letter_spacing: i32,
    pub vertical_super: i8,
    /// `transform: translate(..)` (percentages are of the box's own size).
    pub translate: Option<(Len, Len)>,
    /// The linear part of `transform` (rotate, scale, skew, matrix) and of the `rotate`
    /// and `scale` properties: x' = a x + c y, y' = b x + d y as [a, b, c, d], about
    /// `transform-origin`. None when it is the identity.
    pub linear: Option<[f32; 4]>,
    /// `transform-origin`, of the border box.
    pub origin: (Len, Len),
    /// The first `font-family` that is a web font (`@font-face`) the page loaded, as
    /// `1 +` its index among [`set_web_fonts`]'s families; 0 for the built-in faces.
    pub family: u16,
    /// The first outer `box-shadow`: x, y, blur, spread and colour.
    pub shadow: Option<(i32, i32, i32, i32, u32)>,
    /// The first of `animation`.
    pub animation: Option<Animation>,
    /// `transition`, entry by entry (from the lists below, after the cascade).
    pub transitions: Vec<Transition>,
    /// The `transition-*` lists as declared: properties, durations, delays, timings.
    pub transition_lists: (Vec<String>, Vec<i32>, Vec<i32>, Vec<u32>),
    /// `opacity`, 0 to 255.
    pub opacity: u8,
    /// Custom properties (`--name: value`), inherited; shared until an element sets one.
    pub vars: alloc::rc::Rc<BTreeMap<String, String>>,
}

pub const TOP: usize = 0;
pub const RIGHT: usize = 1;
pub const BOTTOM: usize = 2;
pub const LEFT: usize = 3;

impl Style {
    pub fn initial() -> Self {
        Style {
            display: Display::Inline,
            color: 0xFF20_2124,
            background: 0,
            font_size: zoomed(16),
            bold: false,
            italic: false,
            mono: false,
            line_height: 0,
            align: Align::Left,
            white_space: WhiteSpace::Normal,
            pixelated_images: false,
            underline: false,
            strike: false,
            transform: Transform::None,
            list_style: ListStyle::Disc,
            hidden: false,
            pointer_events: true,
            margin: [Len::Px(0); 4],
            padding: [Len::Px(0); 4],
            border: [0; 4],
            border_color: [0xFF00_0000; 4],
            radius: 0,
            width: Len::Auto,
            height: Len::Auto,
            generated: [None; 2],
            generated_text: [None, None],
            min_width: Len::Auto,
            max_width: Len::Auto,
            min_height: Len::Auto,
            position: Position::Static,
            inset: [Len::Auto; 4],
            z_index: None,
            float: Float::None,
            clear: 0,
            overflow_clip: false,
            flex_column: false,
            flex_reverse: false,
            flex_wrap: false,
            flex_wrap_reverse: false,
            flex_grow: 0,
            flex_shrink: 100,
            flex_order: 0,
            flex_basis: Len::Auto,
            border_collapse: false,
            border_spacing: None,
            justify: Justify::Start,
            align_center: false,
            align_items: crate::flexbox_layout::AlignItems::Stretch,
            align_self: crate::flexbox_layout::AlignSelf::Auto,
            align_content: crate::flexbox_layout::AlignContent::Stretch,
            gap: 0,
            row_gap: 0,
            grid_columns: Vec::new(),
            grid_rows: Vec::new(),
            grid_auto: None,
            grid_auto_rows: Track::Auto,
            grid_auto_columns: Track::Auto,
            grid_auto_flow: crate::grid::AutoFlow::Row,
            grid_column: GridPlace::default(),
            grid_row: GridPlace::default(),
            container_type: crate::container_queries::ContainerType::Normal,
            container_names: Vec::new(),
            grid_areas: Vec::new(),
            grid_area: None,
            box_sizing_border: false,
            letter_spacing: 0,
            vars: Default::default(),
            opacity: 255,
            animation: None,
            transitions: Vec::new(),
            transition_lists: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            shadow: None,
            translate: None,
            linear: None,
            origin: (Len::Pct(5000), Len::Pct(5000)),
            family: 0,
            vertical_super: 0,
        }
    }

    /// The inherited properties of `parent`, the rest initial.
    pub fn inherit(parent: &Style) -> Self {
        let mut s = Style::initial();
        s.color = parent.color;
        s.font_size = parent.font_size;
        s.bold = parent.bold;
        s.italic = parent.italic;
        s.mono = parent.mono;
        s.family = parent.family;
        s.line_height = parent.line_height;
        s.align = parent.align;
        s.white_space = parent.white_space;
        s.pixelated_images = parent.pixelated_images;
        s.underline = parent.underline;
        s.strike = parent.strike;
        s.transform = parent.transform;
        s.list_style = parent.list_style;
        s.hidden = parent.hidden;
        s.pointer_events = parent.pointer_events;
        s.letter_spacing = parent.letter_spacing;
        s.border_collapse = parent.border_collapse;
        s.border_spacing = parent.border_spacing;
        s.vars = parent.vars.clone();
        s
    }

    pub fn line_height(&self) -> i32 {
        if self.line_height > 0 { self.line_height } else { (self.font_size * 5 + 2) / 4 }
    }

    pub fn is_block_level(&self) -> bool {
        matches!(self.display, Display::Block | Display::ListItem | Display::Table | Display::TableRow | Display::TableCell | Display::Flex | Display::Grid)
    }
}

/// The browser's own style sheet: what elements look like before a page says otherwise.
pub const USER_AGENT_CSS: &str = r#"
html, address, blockquote, body, center, dd, details, dialog, dir, div, dl, dt, fieldset, figcaption, figure,
footer, form, header, hgroup, hr, legend, main, menu, nav, ol, p, pre, section, summary, ul, article, aside,
h1, h2, h3, h4, h5, h6, li, table, caption, thead, tbody, tfoot, tr, td, th, optgroup, picture, search { display: block }
head, script, style, link, meta, title, template, noscript, datalist, param, base, area, map, [hidden], input[type=hidden],
dialog:not([open]), noembed, noframes, rp { display: none }
li { display: list-item }
sx-shadow, slot { display: contents }
table { display: table }
tr { display: table-row }
td, th { display: table-cell; padding: 1px 3px }
th { font-weight: bold; text-align: center }
caption { text-align: center }
body { margin: 8px; line-height: 1.4 }
p, dl, figure, blockquote { margin: 1em 0 }
blockquote, figure { margin-left: 40px; margin-right: 40px }
blockquote { color: #555; border-left: 3px solid #ccc; padding-left: 12px; margin-left: 16px }
h1 { font-size: 2em; margin: 0.67em 0; font-weight: bold; line-height: 1.2 }
h2 { font-size: 1.5em; margin: 0.83em 0; font-weight: bold; line-height: 1.25 }
h3 { font-size: 1.17em; margin: 1em 0; font-weight: bold }
h4 { margin: 1.33em 0; font-weight: bold }
h5 { font-size: 0.83em; margin: 1.67em 0; font-weight: bold }
h6 { font-size: 0.67em; margin: 2.33em 0; font-weight: bold }
ul, ol, menu, dir { margin: 1em 0; padding-left: 40px }
ol { list-style-type: decimal }
ul ul, ol ul { list-style-type: circle }
ul ul ul, ol ul ul, ul ol ul { list-style-type: square }
ul ul, ul ol, ol ol, ol ul { margin-top: 0; margin-bottom: 0 }
dd { margin-left: 40px }
dt { font-weight: bold }
b, strong { font-weight: bold }
i, em, cite, var, dfn, address { font-style: italic }
u, ins { text-decoration: underline }
s, strike, del { text-decoration: line-through }
code, kbd, samp, tt, pre, xmp, listing, plaintext { font-family: monospace }
code, kbd, samp, tt { font-size: 0.9em; background: #f1f3f4; border-radius: 3px }
pre { white-space: pre; margin: 1em 0; background: #f6f8fa; padding: 8px; font-size: 0.9em }
pre code { background: transparent }
small { font-size: 0.83em }
big { font-size: 1.17em }
sub { font-size: 0.83em; vertical-align: sub }
sup { font-size: 0.83em; vertical-align: super }
mark { background: #fff59d; color: black }
a:link { color: #0b57d0; text-decoration: underline }
hr { border: 0; border-top: 1px solid #c4c7c5; margin: 0.5em 0; height: 0 }
center { text-align: center }
img { display: inline-block }
button, input, select, textarea { display: inline-block; border: 1px solid #8e918f; padding: 2px 6px; background: #f1f3f4; border-radius: 4px }
fieldset { border: 1px solid #c4c7c5; padding: 0.35em 0.75em 0.625em; margin: 0 2px }
summary { font-weight: bold }
"#;

#[derive(Clone, Copy)]
struct Applied {
    key: u64,
    rule: u32,
    decl: u32,
    /// `@layer` rank of the rule among all page layers (`u32::MAX` = unlayered).
    layer: u32,
}

impl Applied {
    /// Normal cascade order: origin, then `@layer` (unlayered last), then specificity and order.
    #[inline]
    fn normal_order(&self) -> (u64, u32, u64, u32, u32) { (self.key >> 62, self.layer, self.key, self.decl, self.rule) }
    /// `!important` order (CSS Cascade 5): author before user agent, layers reversed
    /// (unlayered first), then specificity and order. Later entries win.
    #[inline]
    fn important_order(&self) -> (bool, u32, u64, u32, u32) { (self.key >> 62 == 0, u32::MAX - self.layer, self.key, self.decl, self.rule) }
}

const FLAG_TRIVIAL: u8 = 1 << 0;
const FLAG_CUSTOM_PROP: u8 = 1 << 1;
const FLAG_VAR_REF: u8 = 1 << 2;
const FLAG_FONT_SIZE: u8 = 1 << 3;
const FLAG_BG_CLIP: u8 = 1 << 4;
const FLAG_IMPORTANT: u8 = 1 << 5;

#[derive(Clone, Copy)]
struct RuleEntry {
    /// Precomputed 128-bit ancestor bloom mask from `Selector::ancestor_bloom`.
    bloom: [u64; 2],
    /// Precomputed cascade sort key: `(origin << 62) | (specificity << 32) | (si << 24)`.
    sort_key: u64,
    /// Scoped shadow/document root (`usize::MAX` for unscoped sheets).
    scope: usize,
    si: u16,
    xi: u16,
    ri: u32,
    /// 0 = element, 1 = ::before, 2 = ::after.
    bucket: u8,
    /// Bitmask of `FLAG_*` precomputed once at index time.
    flags: u8,
}

#[derive(Clone, Copy)]
struct BucketSlot {
    hash: u64,
    str_off: u32,
    str_len: u32,
    ent_start: u32,
    ent_len: u32,
}

impl BucketSlot {
    const EMPTY: Self = Self { hash: 0, str_off: 0, str_len: 0, ent_start: 0, ent_len: 0 };
}

/// `#![no_std]` flat CSR open-addressed FNV-1a hash table mapping `&str` -> `&[RuleEntry]`.
/// Zero per-bucket heap allocations, zero `BTreeMap` pointer chasing, `'static` lifetime.
struct FlatBucketMap {
    strings: String,
    entries: Vec<RuleEntry>,
    slots: Vec<BucketSlot>,
    mask: usize,
}

#[inline]
fn fnv1a_nonzero(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

impl FlatBucketMap {
    fn empty() -> Self {
        Self { strings: String::new(), entries: Vec::new(), slots: Vec::new(), mask: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool { self.entries.is_empty() }

    #[inline]
    fn get(&self, key: &str) -> &[RuleEntry] {
        if self.slots.is_empty() { return &[]; }
        let h = fnv1a_nonzero(key);
        let kb = key.as_bytes();
        let sb = self.strings.as_bytes();
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s.hash == 0 { return &[]; }
            if s.hash == h && s.str_len as usize == kb.len() {
                let off = s.str_off as usize;
                if &sb[off..off + kb.len()] == kb {
                    let es = s.ent_start as usize;
                    return &self.entries[es..es + s.ent_len as usize];
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy)]
struct BuilderSlot {
    hash: u64,
    str_off: u32,
    str_len: u32,
    head: u32,
    tail: u32,
    count: u32,
}

impl BuilderSlot {
    const EMPTY: Self = Self { hash: 0, str_off: 0, str_len: 0, head: u32::MAX, tail: u32::MAX, count: 0 };
}

struct FlatBucketMapBuilder {
    strings: String,
    slots: Vec<BuilderSlot>,
    nodes: Vec<(RuleEntry, u32)>,
    used: usize,
}

impl FlatBucketMapBuilder {
    fn new() -> Self {
        Self { strings: String::new(), slots: Vec::new(), nodes: Vec::new(), used: 0 }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 16 } else { self.slots.len() * 2 };
        let mask = new_cap - 1;
        let mut next = alloc::vec![BuilderSlot::EMPTY; new_cap];
        for s in self.slots.drain(..) {
            if s.hash == 0 { continue; }
            let mut idx = (s.hash as usize) & mask;
            while next[idx].hash != 0 { idx = (idx + 1) & mask; }
            next[idx] = s;
        }
        self.slots = next;
    }

    fn insert(&mut self, key: &str, entry: RuleEntry) {
        if (self.used + 1) * 2 > self.slots.len() { self.grow(); }
        let h = fnv1a_nonzero(key);
        let kb = key.as_bytes();
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        let node_idx = self.nodes.len() as u32;
        self.nodes.push((entry, u32::MAX));
        loop {
            let s = self.slots[idx];
            if s.hash == 0 {
                let str_off = self.strings.len() as u32;
                self.strings.push_str(key);
                self.slots[idx] = BuilderSlot {
                    hash: h,
                    str_off,
                    str_len: kb.len() as u32,
                    head: node_idx,
                    tail: node_idx,
                    count: 1,
                };
                self.used += 1;
                return;
            }
            if s.hash == h && s.str_len as usize == kb.len() {
                let off = s.str_off as usize;
                if &self.strings.as_bytes()[off..off + kb.len()] == kb {
                    self.nodes[s.tail as usize].1 = node_idx;
                    self.slots[idx].tail = node_idx;
                    self.slots[idx].count += 1;
                    return;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn finish(self) -> FlatBucketMap {
        if self.nodes.is_empty() { return FlatBucketMap::empty(); }
        let mut entries = Vec::with_capacity(self.nodes.len());
        let mut out_slots = alloc::vec![BucketSlot::EMPTY; self.slots.len()];
        let mask = self.slots.len() - 1;
        for (i, s) in self.slots.into_iter().enumerate() {
            if s.hash == 0 { continue; }
            let ent_start = entries.len() as u32;
            let mut cur = s.head;
            while cur != u32::MAX {
                let (e, next) = self.nodes[cur as usize];
                entries.push(e);
                cur = next;
            }
            out_slots[i] = BucketSlot {
                hash: s.hash,
                str_off: s.str_off,
                str_len: s.str_len,
                ent_start,
                ent_len: s.count,
            };
        }
        FlatBucketMap { strings: self.strings, entries, slots: out_slots, mask }
    }
}

/// Tiny open-addressed frequency counter for choosing the rarest class in multi-class selectors.
struct ClassFreq {
    strings: String,
    slots: Vec<(u64, u32, u32, u32)>, // (hash, str_off, str_len, count)
    used: usize,
}

impl ClassFreq {
    fn new() -> Self { Self { strings: String::new(), slots: Vec::new(), used: 0 } }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 32 } else { self.slots.len() * 2 };
        let mask = new_cap - 1;
        let mut next = alloc::vec![(0u64, 0u32, 0u32, 0u32); new_cap];
        for s in self.slots.drain(..) {
            if s.0 == 0 { continue; }
            let mut idx = (s.0 as usize) & mask;
            while next[idx].0 != 0 { idx = (idx + 1) & mask; }
            next[idx] = s;
        }
        self.slots = next;
    }

    fn bump(&mut self, key: &str) {
        if (self.used + 1) * 2 > self.slots.len() { self.grow(); }
        let h = fnv1a_nonzero(key);
        let kb = key.as_bytes();
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let s = self.slots[idx];
            if s.0 == 0 {
                let off = self.strings.len() as u32;
                self.strings.push_str(key);
                self.slots[idx] = (h, off, kb.len() as u32, 1);
                self.used += 1;
                return;
            }
            if s.0 == h && s.2 as usize == kb.len() {
                let off = s.1 as usize;
                if &self.strings.as_bytes()[off..off + kb.len()] == kb {
                    self.slots[idx].3 += 1;
                    return;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn count(&self, key: &str) -> u32 {
        if self.slots.is_empty() { return 0; }
        let h = fnv1a_nonzero(key);
        let kb = key.as_bytes();
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let s = self.slots[idx];
            if s.0 == 0 { return 0; }
            if s.0 == h && s.2 as usize == kb.len() {
                let off = s.1 as usize;
                if &self.strings.as_bytes()[off..off + kb.len()] == kb { return s.3; }
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Pre-indexed rule buckets shared across warm relayouts via `Timeline`.
pub(crate) struct CascadeIndex {
    by_id: FlatBucketMap,
    by_class: FlatBucketMap,
    by_tag: FlatBucketMap,
    by_attr: FlatBucketMap,
    universal: Vec<RuleEntry>,
    pub(crate) has_transitions: bool,
}

impl CascadeIndex {
    pub(crate) fn build(sheets: &[&Sheet]) -> Self {
        let mut by_id = FlatBucketMapBuilder::new();
        let mut by_class = FlatBucketMapBuilder::new();
        let mut by_tag = FlatBucketMapBuilder::new();
        let mut by_attr = FlatBucketMapBuilder::new();
        let mut universal = Vec::new();
        let mut has_multi_class = false;
        let mut has_transitions = false;

        for sheet in sheets {
            for rule in &sheet.rules {
                if !has_transitions && rule.declarations.iter().any(|d| d.name.starts_with("transition")) {
                    has_transitions = true;
                }
                if !has_multi_class {
                    for sel in &rule.selectors {
                        let last = sel.parts.last().unwrap();
                        if last.id.is_none() && last.classes.len() > 1 {
                            has_multi_class = true;
                            break;
                        }
                    }
                }
            }
        }

        let mut class_freq = ClassFreq::new();
        if has_multi_class {
            for sheet in sheets {
                for rule in &sheet.rules {
                    for sel in &rule.selectors {
                        let last = sel.parts.last().unwrap();
                        if last.id.is_none() && !last.classes.is_empty() && !sel.parts.iter().any(|p| p.never) {
                            for cls in &last.classes { class_freq.bump(cls); }
                        }
                    }
                }
            }
        }

        for (si, sheet) in sheets.iter().enumerate() {
            let scope = sheet.scope.unwrap_or(usize::MAX);
            let origin = if si == 0 { 0u64 } else { 1 };
            for (ri, rule) in sheet.rules.iter().enumerate() {
                let mut rule_flags = 0u8;
                for d in &rule.declarations {
                    if d.important { rule_flags |= FLAG_IMPORTANT; }
                    if d.name.starts_with("--") { rule_flags |= FLAG_CUSTOM_PROP; }
                    else if d.name == "font-size" || d.name == "font" { rule_flags |= FLAG_FONT_SIZE; }
                    else if d.name == "background-clip" || d.name == "-webkit-background-clip" { rule_flags |= FLAG_BG_CLIP; }
                    if d.value.contains("var(") { rule_flags |= FLAG_VAR_REF; }
                }
                for (xi, sel) in rule.selectors.iter().enumerate() {
                    // Dead selector: any compound with `never` can never match.
                    if sel.parts.iter().any(|p| p.never) { continue; }
                    let last = sel.parts.last().unwrap();
                    let bucket = last.generated.map_or(0, |pseudo| pseudo as u8);
                    let sort_key = (origin << 62) | ((sel.specificity as u64) << 32) | ((si as u64) << 24);
                    let single_clean = sel.parts.len() == 1 && last.pseudo.is_empty();
                    let base = RuleEntry {
                        bloom: sel.ancestor_bloom,
                        sort_key,
                        scope,
                        si: si as u16,
                        xi: xi as u16,
                        ri: ri as u32,
                        bucket,
                        flags: rule_flags,
                    };
                    if let Some(id) = &last.id {
                        let mut e = base;
                        if single_clean && last.tag.is_none() && last.classes.is_empty() && last.attrs.is_empty() {
                            e.flags |= FLAG_TRIVIAL;
                        }
                        by_id.insert(id, e);
                    } else if !last.classes.is_empty() {
                        let mut e = base;
                        if single_clean && last.tag.is_none() && last.classes.len() == 1 && last.attrs.is_empty() {
                            e.flags |= FLAG_TRIVIAL;
                        }
                        let chosen = if last.classes.len() == 1 {
                            last.classes[0].as_str()
                        } else {
                            // Prefer the rarest class; break ties toward the rightmost modifier class.
                            let mut best = last.classes[0].as_str();
                            let mut best_cnt = class_freq.count(best);
                            for c in &last.classes[1..] {
                                let cnt = class_freq.count(c);
                                if cnt <= best_cnt { best = c.as_str(); best_cnt = cnt; }
                            }
                            best
                        };
                        by_class.insert(chosen, e);
                    } else if let Some(tag) = &last.tag {
                        let mut e = base;
                        if single_clean && last.attrs.is_empty() { e.flags |= FLAG_TRIVIAL; }
                        by_tag.insert(tag, e);
                    } else if !last.attrs.is_empty() {
                        let mut e = base;
                        if single_clean && last.attrs.len() == 1 && matches!(last.attrs[0].1, css::AttrOp::Exists) {
                            e.flags |= FLAG_TRIVIAL;
                        }
                        let chosen = last.attrs.iter()
                            .find(|(n, _)| !matches!(n.as_str(), "class" | "id" | "type" | "href" | "style"))
                            .unwrap_or(&last.attrs[0])
                            .0.as_str();
                        by_attr.insert(chosen, e);
                    } else {
                        let mut e = base;
                        if single_clean { e.flags |= FLAG_TRIVIAL; }
                        universal.push(e);
                    }
                }
            }
        }

        CascadeIndex {
            by_id: by_id.finish(),
            by_class: by_class.finish(),
            by_tag: by_tag.finish(),
            by_attr: by_attr.finish(),
            universal,
            has_transitions,
        }
    }
}

/// Each sheet's local `@layer` ids mapped to their rank among all the page's layers
/// (the user-agent sheet and unlayered sheets get an empty map).
fn layer_ranks(sheets: &[&Sheet]) -> Vec<Vec<usize>> {
    if sheets.iter().skip(1).all(|sh| sh.layers.ordered_layers().is_empty()) {
        return alloc::vec![Vec::new(); sheets.len()];
    }
    let mut global_layers = crate::cascade_layers::LayerTree::new();
    let mut layer_maps: Vec<Vec<crate::cascade_layers::LayerId>> = Vec::with_capacity(sheets.len());
    for (si, sh) in sheets.iter().enumerate() {
        if si == 0 || sh.layers.ordered_layers().is_empty() {
            layer_maps.push(Vec::new());
        } else {
            layer_maps.push(global_layers.merge_from(&sh.layers));
        }
    }
    let ordered = global_layers.ordered_layers();
    layer_maps
        .into_iter()
        .map(|m| m.into_iter().map(|gid| ordered.iter().position(|&id| id == gid).unwrap_or(usize::MAX)).collect())
        .collect()
}

enum CascadeIndexRef<'a> {
    Owned(CascadeIndex),
    Shared(&'a CascadeIndex),
}

impl<'a> CascadeIndexRef<'a> {
    #[inline]
    fn get(&self) -> &CascadeIndex {
        match self {
            CascadeIndexRef::Owned(i) => i,
            CascadeIndexRef::Shared(i) => i,
        }
    }
}

/// Reusable per-pass scratch buffers to eliminate per-element `Vec`/`String` heap allocations.
#[derive(Default)]
pub(crate) struct StyleScratch<'a> {
    found: [Vec<Applied>; 3],
    normal: [Vec<&'a Declaration>; 3],
    important: [Vec<&'a Declaration>; 3],
    ordered: Vec<&'a Declaration>,
    seen_classes: Vec<&'a str>,
    lower_buf: String,
}

impl<'a> StyleScratch<'a> {
    #[inline]
    fn clear(&mut self) {
        for b in 0..3 {
            self.found[b].clear();
            self.normal[b].clear();
            self.important[b].clear();
        }
        self.ordered.clear();
        self.seen_classes.clear();
    }
}

/// Every applicable declaration, ordered: user agent, then author (by `@layer`, specificity,
/// then order), then `!important` (with reversed `@layer` order), then the element's `style` attribute.
pub struct Cascade<'a> {
    sheets: Vec<&'a Sheet>,
    index: CascadeIndexRef<'a>,
    shadows: crate::shadow_dom::ShadowDom,
    /// Per sheet, each local `@layer` id's rank among all the page's layers.
    layer_ranks: Vec<Vec<usize>>,
    /// The time now in milliseconds, for animations.
    pub now_ms: u64,
    /// When each element's animation started (by element and animation name); an
    /// animation not in the map starts at `start_default`.
    pub starts: core::cell::RefCell<BTreeMap<(NodeId, String), u64>>,
    pub start_default: u64,
    /// The animations styled in this pass, with their starts.
    pub seen: core::cell::RefCell<BTreeMap<(NodeId, String), u64>>,
    /// Some sheet declares a transition: every element's values are then remembered.
    pub has_transitions: bool,
    /// Transitions as the last styling left them, and as this one leaves them.
    pub transitions_before: core::cell::RefCell<TransitionState>,
    pub transitions_after: core::cell::RefCell<TransitionState>,
    /// Set when some element is animating (the page should be styled again soon).
    pub animating: core::cell::Cell<bool>,
}

impl<'a> Cascade<'a> {
    /// `sheets[0]` is the user-agent sheet; the rest are the page's, in document order.
    pub fn new(dom: &Dom, sheets: Vec<&'a Sheet>) -> Self {
        let idx = CascadeIndex::build(&sheets);
        let has_transitions = idx.has_transitions;
        let layer_ranks = layer_ranks(&sheets);
        Cascade {
            sheets,
            index: CascadeIndexRef::Owned(idx),
            shadows: crate::shadow_dom::ShadowDom::from_dom(dom),
            layer_ranks,
            now_ms: 0,
            starts: Default::default(),
            start_default: 0,
            seen: Default::default(),
            has_transitions,
            transitions_before: Default::default(),
            transitions_after: Default::default(),
            animating: core::cell::Cell::new(false),
        }
    }

    pub(crate) fn with_index(dom: &Dom, sheets: Vec<&'a Sheet>, index: &'a CascadeIndex) -> Self {
        let layer_ranks = layer_ranks(&sheets);
        Cascade {
            sheets,
            index: CascadeIndexRef::Shared(index),
            shadows: crate::shadow_dom::ShadowDom::from_dom(dom),
            layer_ranks,
            now_ms: 0,
            starts: Default::default(),
            start_default: 0,
            seen: Default::default(),
            has_transitions: index.has_transitions,
            transitions_before: Default::default(),
            transitions_after: Default::default(),
            animating: core::cell::Cell::new(false),
        }
    }

    /// Populates `scratch.normal` and `scratch.important` for element, `::before`, and `::after`
    /// in cascade order without allocating. Also returns `(elem_rule_flags, inline_style, has_pres_hint)`
    /// collected in the same single pass over `attrs`.
    fn collect_declarations<'d>(
        &self,
        dom: &'d Dom,
        node: NodeId,
        ancestor_bloom: Option<[u64; 2]>,
        scope_hint: Option<NodeId>,
        container_ctx: Option<&crate::container_queries::ContainerContext>,
        scratch: &mut StyleScratch<'a>,
    ) -> (u8, Option<&'d str>, bool) where 'd: 'a {
        scratch.clear();
        let Kind::Element { tag, attrs } = &dom.nodes[node].kind else { return (0, None, false) };
        let index = self.index.get();
        let mut scope_cache = scope_hint;
        let has_bloom = ancestor_bloom.is_some();
        let bloom = ancestor_bloom.unwrap_or([0, 0]);
        let sheets = &self.sheets;
        let shadows = &self.shadows;
        let layer_ranks = &self.layer_ranks;
        // Shadow trees in the page: author rules then go through the scoped matcher
        // (`:host`, `::slotted`, tree-of-trees isolation) instead of the bloom fast path.
        let shadowed = !shadows.is_empty();
        let mut elem_flags = 0u8;

        let mut consider = |list: &[RuleEntry], found: &mut [Vec<Applied>; 3], elem_flags: &mut u8| {
            for e in list {
                let rule = &sheets[e.si as usize].rules[e.ri as usize];
                if !rule.container_queries.is_empty()
                    && !container_ctx.is_some_and(|ctx| rule.container_queries.iter().all(|q| ctx.evaluate(q)))
                {
                    continue;
                }
                let sel = &rule.selectors[e.xi as usize];
                let matched = if e.si != 0 && (shadowed || e.scope != usize::MAX) {
                    let rule_scope = if e.scope == usize::MAX { Dom::ROOT } else { e.scope };
                    css::matches_element_in_scope(dom, shadows, rule_scope, node, sel)
                } else {
                    if e.scope != usize::MAX {
                        let sc = *scope_cache.get_or_insert_with(|| dom.style_scope(node));
                        if e.scope != sc { continue; }
                    }
                    if has_bloom
                        && (((bloom[0] & e.bloom[0]) ^ e.bloom[0]) | ((bloom[1] & e.bloom[1]) ^ e.bloom[1])) != 0
                    {
                        continue;
                    }
                    (e.flags & FLAG_TRIVIAL) != 0 || css::matches_element_no_dom_index(dom, node, sel)
                };
                if matched {
                    if e.bucket == 0 { *elem_flags |= e.flags; }
                    let layer = rule.layer
                        .and_then(|lid| layer_ranks[e.si as usize].get(lid.0).copied())
                        .map_or(u32::MAX, |r| r.min(u32::MAX as usize - 1) as u32);
                    found[e.bucket as usize].push(Applied { key: e.sort_key, rule: e.ri, decl: e.si as u32, layer });
                }
            }
        };

        let check_id = !index.by_id.is_empty();
        let check_class = !index.by_class.is_empty();
        let check_attr = !index.by_attr.is_empty();
        let mut seen_id = false;
        let mut seen_class = false;
        let mut inline_style: Option<&'d str> = None;
        let mut has_pres_hint = matches!(tag.as_str(), "td" | "th");

        for (ai, (name, val)) in attrs.iter().enumerate() {
            let n = name.as_str();
            if n == "id" {
                if !seen_id {
                    seen_id = true;
                    if check_id {
                        let list = index.by_id.get(val);
                        if !list.is_empty() { consider(list, &mut scratch.found, &mut elem_flags); }
                    }
                }
            } else if n == "class" {
                if !seen_class {
                    seen_class = true;
                    if check_class {
                        for class in val.split_ascii_whitespace() {
                            if scratch.seen_classes.contains(&class) { continue; }
                            scratch.seen_classes.push(class);
                            let list = index.by_class.get(class);
                            if !list.is_empty() { consider(list, &mut scratch.found, &mut elem_flags); }
                        }
                    }
                }
            } else if n == "style" {
                if inline_style.is_none() { inline_style = Some(val.as_str()); }
            } else if !has_pres_hint && matches!(n, "bgcolor" | "width" | "height" | "align" | "color" | "size" | "face" | "text" | "border" | "type") {
                has_pres_hint = true;
            }
            if check_attr && !attrs[..ai].iter().any(|(prev, _)| prev == name) {
                let list = index.by_attr.get(n);
                if !list.is_empty() { consider(list, &mut scratch.found, &mut elem_flags); }
            }
        }
        let tag_list = index.by_tag.get(tag);
        if !tag_list.is_empty() { consider(tag_list, &mut scratch.found, &mut elem_flags); }
        if !index.universal.is_empty() { consider(&index.universal, &mut scratch.found, &mut elem_flags); }

        for b in 0..3 {
            let f = &mut scratch.found[b];
            if f.is_empty() { continue; }
            if f.len() > 1 {
                // Same selector matched through two buckets counts once; equal (key, decl, rule)
                // refer to the exact same rule, so in-place unstable sort is exact and zero-alloc.
                f.sort_unstable_by_key(Applied::normal_order);
                f.dedup_by(|a, b| a.key == b.key && a.rule == b.rule && a.decl == b.decl);
            }
            if b == 0 && (elem_flags & FLAG_IMPORTANT) == 0 {
                for a in f.iter() {
                    for d in &sheets[a.decl as usize].rules[a.rule as usize].declarations {
                        scratch.normal[0].push(d);
                    }
                }
            } else {
                let mut any_important = false;
                for a in f.iter() {
                    for d in &sheets[a.decl as usize].rules[a.rule as usize].declarations {
                        if d.important { any_important = true } else { scratch.normal[b].push(d) }
                    }
                }
                if any_important {
                    if f.len() > 1 { f.sort_unstable_by_key(Applied::important_order); }
                    for a in f.iter() {
                        for d in &sheets[a.decl as usize].rules[a.rule as usize].declarations {
                            if d.important { scratch.important[b].push(d) }
                        }
                    }
                }
            }
        }
        (elem_flags, inline_style, has_pres_hint)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GeneratedBlock {
    pub padding: [Len; 2],
}

/// `content: "text"` of a `::before` or `::after` that stays in the line: one plain
/// string. Escapes (icon-font glyphs), counters, `attr()` and images are left out, and
/// so is content that is taken out of the line or hidden.
fn generated_text(normal: &[&Declaration], important: &[&Declaration], parent: &Style) -> Option<String> {
    if normal.is_empty() && important.is_empty() { return None; }
    let value = |name: &str| {
        let v = &important.iter().rev().chain(normal.iter().rev()).find(|d| d.name == name)?.value;
        substitute_vars(v, &parent.vars, 0)
    };
    let content = value("content")?;
    let content = content.trim();
    let quote = content.chars().next().filter(|c| *c == '"' || *c == '\'')?;
    let text = content[1..].strip_suffix(quote)?;
    if text.is_empty() || text.contains(['\\', '"', '\'']) || text.chars().any(|c| c.is_control() || ('\u{E000}'..='\u{F8FF}').contains(&c)) { return None; }
    let unset = |name, plain: &[&str]| value(name).is_none_or(|v| plain.iter().any(|p| v.trim().eq_ignore_ascii_case(p)));
    (unset("display", &["inline", "inline-block"]) && unset("position", &["static", "relative"]) && unset("float", &["none"])
        && unset("visibility", &["visible"]) && unset("font-family", &[]) && unset("width", &["auto"]))
        .then(|| String::from(text))
}

fn generated_block(normal: &[&Declaration], important: &[&Declaration], parent: &Style, ctx: &Ctx, lower_buf: &mut String) -> Option<GeneratedBlock> {
    if normal.is_empty() && important.is_empty() { return None; }
    let value = |name: &str| {
        let v = &important.iter().rev().chain(normal.iter().rev()).find(|d| d.name == name)?.value;
        substitute_vars(v, &parent.vars, 0)
    };
    let content = value("content")?;
    if !matches!(content.trim(), "\"\"" | "''") || !value("display").is_some_and(|v| v.trim().eq_ignore_ascii_case("block")) { return None; }
    let mut style = Style::inherit(parent);
    for d in normal.iter().chain(important.iter()) {
        if !d.value.contains("var(") {
            apply(&mut style, d, ctx, false, lower_buf);
        } else if let Some(value) = substitute_vars(&d.value, &parent.vars, 0) {
            apply(&mut style, &Declaration { name: d.name.clone(), value, important: d.important }, ctx, false, lower_buf);
        }
    }
    (style.position == Position::Static && style.float == Float::None)
        .then_some(GeneratedBlock { padding: [style.padding[0], style.padding[2]] })
}

pub fn compute(dom: &Dom, cascade: &Cascade, node: NodeId, parent: &Style, root_font: i32, viewport: (i32, i32)) -> Style {
    compute_in_container(dom, cascade, node, parent, root_font, viewport, None)
}

pub fn compute_in_container(
    dom: &Dom,
    cascade: &Cascade,
    node: NodeId,
    parent: &Style,
    root_font: i32,
    viewport: (i32, i32),
    container_ctx: Option<&crate::container_queries::ContainerContext>,
) -> Style {
    let mut scratch = StyleScratch::default();
    compute_inner(dom, cascade, node, parent, root_font, viewport, None, None, container_ctx, &mut scratch)
}

pub(crate) fn compute_with_scratch<'a, 'd: 'a>(
    dom: &'d Dom,
    cascade: &Cascade<'a>,
    node: NodeId,
    parent: &Style,
    root_font: i32,
    viewport: (i32, i32),
    ancestor_bloom: [u64; 2],
    scope: NodeId,
    container_ctx: Option<&crate::container_queries::ContainerContext>,
    scratch: &mut StyleScratch<'a>,
) -> Style {
    compute_inner(dom, cascade, node, parent, root_font, viewport, Some(ancestor_bloom), Some(scope), container_ctx, scratch)
}

fn compute_inner<'a, 'd: 'a>(
    dom: &'d Dom,
    cascade: &Cascade<'a>,
    node: NodeId,
    parent: &Style,
    root_font: i32,
    viewport: (i32, i32),
    ancestor_bloom: Option<[u64; 2]>,
    scope_hint: Option<NodeId>,
    container_ctx: Option<&crate::container_queries::ContainerContext>,
    scratch: &mut StyleScratch<'a>,
) -> Style {
    let mut style = Style::inherit(parent);
    let Kind::Element { .. } = &dom.nodes[node].kind else { return style };
    let (mut flags, inline_attr, has_pres_hint) = cascade.collect_declarations(dom, node, ancestor_bloom, scope_hint, container_ctx, scratch);
    let inline = inline_attr.map(css::parse_declarations).unwrap_or_default();
    if !inline.is_empty() {
        for d in &inline {
            if d.name.starts_with("--") { flags |= FLAG_CUSTOM_PROP; }
            else if d.name == "font-size" || d.name == "font" { flags |= FLAG_FONT_SIZE; }
            else if d.name == "background-clip" || d.name == "-webkit-background-clip" { flags |= FLAG_BG_CLIP; }
            if d.value.contains("var(") { flags |= FLAG_VAR_REF; }
        }
    }
    let ctx = Ctx { parent, root_font, viewport };
    if has_pres_hint { presentational_hints(dom, node, &mut style, &ctx); }

    let local_ordered: Vec<&Declaration>;
    let ordered_slice: &[&Declaration] = if inline.is_empty() {
        if scratch.important[0].is_empty() {
            &scratch.normal[0]
        } else {
            scratch.ordered.clear();
            scratch.ordered.extend_from_slice(&scratch.normal[0]);
            scratch.ordered.extend_from_slice(&scratch.important[0]);
            &scratch.ordered
        }
    } else {
        local_ordered = scratch.normal[0].iter().copied()
            .chain(inline.iter().filter(|d| !d.important))
            .chain(scratch.important[0].iter().copied())
            .chain(inline.iter().filter(|d| d.important))
            .collect();
        &local_ordered
    };

    // Custom properties first, then var() references in every other value.
    if (flags & FLAG_CUSTOM_PROP) != 0 {
        // The cascade's winners first, then each resolved against the others (and what
        // the parent passed down), so order does not matter and cycles drop out.
        let mut own: BTreeMap<String, String> = BTreeMap::new();
        for d in ordered_slice { if let Some(name) = d.name.strip_prefix("--") { own.insert(String::from(name), d.value.clone()); } }
        let mut done: BTreeMap<String, Option<String>> = BTreeMap::new();
        let names: Vec<String> = own.keys().cloned().collect();
        for name in &names { resolve_var(name, &own, &style.vars, &mut done, &mut Vec::new()); }
        // Most elements that declare properties declare what they already inherit
        // (YouTube sets the same few hundred on many elements): share the parent's map
        // then, as copying it for each one was much of a styling.
        if done.iter().any(|(name, v)| style.vars.get(name) != v.as_ref()) {
            let vars = alloc::rc::Rc::make_mut(&mut style.vars);
            for (name, v) in done { match v { Some(v) => { vars.insert(name, v); } None => { vars.remove(&name); } } }
        }
    }
    let substituted: Vec<Declaration>;
    let sub_refs: Vec<&Declaration>;
    let ordered: &[&Declaration] = if (flags & FLAG_VAR_REF) != 0 {
        substituted = ordered_slice.iter().filter(|d| !d.name.starts_with("--")).filter_map(|d| {
            if !d.value.contains("var(") { return Some((*d).clone()); }
            substitute_vars(&d.value, &style.vars, 0).map(|value| Declaration { name: d.name.clone(), value, important: d.important })
        }).collect();
        sub_refs = substituted.iter().collect();
        &sub_refs
    } else { ordered_slice };

    // font-size first: other `em` lengths depend on it.
    if (flags & FLAG_FONT_SIZE) != 0 {
        for d in ordered {
            if d.name == "font-size" || d.name == "font" { apply(&mut style, d, &ctx, true, &mut scratch.lower_buf); }
        }
    }
    for d in ordered {
        apply(&mut style, d, &ctx, false, &mut scratch.lower_buf);
    }
    // `background-clip: text` paints the background only through the letters: the text
    // takes the background's colour (a gradient's first stop) and the box none.
    if (flags & FLAG_BG_CLIP) != 0 && style.background >> 24 != 0 && ordered.iter().rev().find(|d| d.name == "background-clip" || d.name == "-webkit-background-clip").is_some_and(|d| d.value.trim().eq_ignore_ascii_case("text")) {
        if style.color >> 24 == 0 { style.color = style.background; }
        style.background = 0;
    }
    if !style.transition_lists.0.is_empty() || !style.transition_lists.1.is_empty() {
        style.transitions = resolve_transitions(&style.transition_lists);
    }
    if style.animation.is_some() || !style.transitions.is_empty() || cascade.has_transitions {
        let own = style.clone();
        // A property's value as the element's own style has it (a keyframe or
        // transition endpoint that the element does not declare).
        let underlying = |name: &str, other: &str| -> String {
            if let Some(d) = ordered.iter().rev().find(|d| d.name == name) { return d.value.clone(); }
            match name {
                "color" => hex(own.color),
                "background" | "background-color" => hex(own.background),
                "opacity" => alloc::format!("{}", own.opacity as f32 / 255.0),
                _ if name.starts_with("margin-") || name.starts_with("padding-") => {
                    let side = ["top", "right", "bottom", "left"].iter().position(|s| name.ends_with(s));
                    let lens = if name.starts_with("margin-") { &own.margin } else { &own.padding };
                    match side.map(|i| lens[i]) { Some(Len::Px(px)) => alloc::format!("{px}px"), _ => zeroed(other) }
                }
                // Lengths and transforms start from zero.
                _ => zeroed(other),
            }
        };
        let mut over: Vec<Declaration> = Vec::new();
        if cascade.has_transitions || !own.transitions.is_empty() { over = transition(cascade, node, &own.transitions, &own); }
        if let Some(a) = &own.animation {
            if let Some(frames) = cascade.sheets.iter().rev().find_map(|sh| sh.keyframes.iter().rev().find(|(n, _)| *n == a.name)).map(|(_, f)| f) {
                let key = (node, a.name.clone());
                let start = cascade.starts.borrow().get(&key).copied().unwrap_or(cascade.start_default);
                cascade.seen.borrow_mut().insert(key, start);
                // Animations sit above transitions.
                if let Some(decls) = animate(a, frames, cascade.now_ms.saturating_sub(start), &cascade.animating, &underlying) { over.extend(decls); }
            }
        }
        if !over.is_empty() {
            for d in &over { if d.name == "font-size" { apply(&mut style, d, &ctx, true, &mut scratch.lower_buf); } }
            for d in &over { apply(&mut style, d, &ctx, false, &mut scratch.lower_buf); }
            // Both sit below !important declarations.
            for d in ordered.iter().filter(|d| d.important) { apply(&mut style, d, &ctx, false, &mut scratch.lower_buf); }
        }
    }
    if style.position == Position::Absolute || style.position == Position::Fixed {
        if style.display == Display::Inline { style.display = Display::Block; }
    }
    if style.float != Float::None && style.display == Display::Inline { style.display = Display::Block; }
    if !scratch.normal[1].is_empty() || !scratch.important[1].is_empty() || !scratch.normal[2].is_empty() || !scratch.important[2].is_empty() {
        style.generated_text = [
            generated_text(&scratch.normal[1], &scratch.important[1], &style),
            generated_text(&scratch.normal[2], &scratch.important[2], &style),
        ];
        let generated_ctx = Ctx { parent: &style, root_font, viewport };
        style.generated = [
            generated_block(&scratch.normal[1], &scratch.important[1], &style, &generated_ctx, &mut scratch.lower_buf),
            generated_block(&scratch.normal[2], &scratch.important[2], &style, &generated_ctx, &mut scratch.lower_buf),
        ];
    }
    style
}

struct Ctx<'p> { parent: &'p Style, root_font: i32, viewport: (i32, i32) }

/// Old HTML attributes that still style pages (`bgcolor`, `width`, `align`, `<font>`).
fn presentational_hints(dom: &Dom, node: NodeId, s: &mut Style, ctx: &Ctx) {
    let Kind::Element { tag, attrs } = &dom.nodes[node].kind else { return };
    let tag = tag.as_str();
    let is_cell = matches!(tag, "td" | "th");
    if !is_cell && !attrs.iter().any(|(n, _)| matches!(n.as_str(), "bgcolor" | "width" | "height" | "align" | "color" | "size" | "face" | "text" | "border" | "type")) {
        return;
    }
    if let Some(c) = dom.attr(node, "bgcolor").and_then(parse_color) { s.background = c; }
    if matches!(tag, "td" | "th" | "table" | "img" | "hr" | "div" | "col" | "iframe" | "canvas" | "video" | "svg") {
        if let Some(w) = dom.attr(node, "width").and_then(|v| parse_len(v, s, ctx)) { s.width = w; }
        if let Some(h) = dom.attr(node, "height").and_then(|v| parse_len(v, s, ctx)) { s.height = h; }
    }
    if let Some(a) = dom.attr(node, "align") {
        match a.to_ascii_lowercase().as_str() {
            "center" | "middle" if tag != "img" => {
                if tag == "table" { s.margin[LEFT] = Len::Auto; s.margin[RIGHT] = Len::Auto; } else { s.align = Align::Center; }
            }
            "right" if tag != "img" => s.align = Align::Right,
            _ => {}
        }
    }
    if tag == "font" {
        if let Some(c) = dom.attr(node, "color").and_then(parse_color) { s.color = c; }
        if let Some(size) = dom.attr(node, "size") {
            let n: i32 = size.trim_start_matches(['+', '-']).parse().unwrap_or(3);
            let n = if size.starts_with('+') { 3 + n } else if size.starts_with('-') { 3 - n } else { n };
            s.font_size = zoomed([10, 13, 16, 18, 24, 32, 48][n.clamp(1, 7) as usize - 1]);
        }
        if let Some(face) = dom.attr(node, "face") { s.mono = is_mono(face); }
    }
    if tag == "body" {
        if let Some(c) = dom.attr(node, "text").and_then(parse_color) { s.color = c; }
    }
    if tag == "table" {
        if let Some(b) = dom.attr(node, "border").and_then(|v| v.trim().parse::<i32>().ok()) {
            if b > 0 { s.border = [b; 4]; s.border_color = [0xFF80_8080; 4]; }
        }
    }
    if matches!(tag, "td" | "th") {
        if let Some(p) = table_attr(dom, node, "cellpadding").and_then(|v| v.trim().parse::<i32>().ok()) { s.padding = [Len::Px(p); 4]; }
        if let Some(b) = table_attr(dom, node, "border").and_then(|v| v.trim().parse::<i32>().ok()) {
            if b > 0 { s.border = [1; 4]; s.border_color = [0xFF80_8080; 4]; }
        }
        if dom.attr(node, "nowrap").is_some() { s.white_space = WhiteSpace::NoWrap; }
        if let Some(v) = dom.attr(node, "valign") { let _ = v; }
    }
    if tag == "ol" {
        if let Some(t) = dom.attr(node, "type") {
            s.list_style = match t { "a" => ListStyle::LowerAlpha, "A" => ListStyle::UpperAlpha, "i" => ListStyle::LowerRoman, "I" => ListStyle::UpperRoman, _ => ListStyle::Decimal };
        }
    }
}

fn table_attr<'d>(dom: &'d Dom, mut node: NodeId, name: &str) -> Option<&'d str> {
    while let Some(p) = dom.nodes[node].parent {
        if dom.tag(p) == Some("table") { return dom.attr(p, name); }
        node = p;
    }
    None
}

/// A lock for the web font list, which style and layout read and the browser sets.
struct Shared<T>(core::cell::UnsafeCell<T>, core::sync::atomic::AtomicBool);
// SAFETY: every access holds the flag.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        use core::sync::atomic::Ordering;
        while self.1.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() { core::hint::spin_loop(); }
        // SAFETY: the flag is held.
        let r = f(unsafe { &mut *self.0.get() });
        self.1.store(false, Ordering::Release);
        r
    }
}

/// Web fonts by family (lowercased): each face's weight, style and font number.
static WEB_FONTS: Shared<Vec<(String, Vec<(bool, bool, u8)>)>> = Shared(core::cell::UnsafeCell::new(Vec::new()), core::sync::atomic::AtomicBool::new(false));

/// The page's web fonts: (family, bold, italic, the painter's font number) for each
/// `@font-face` that loaded. Styles computed after this see them.
pub fn set_web_fonts(faces: Vec<(String, bool, bool, u8)>) {
    let mut families: Vec<(String, Vec<(bool, bool, u8)>)> = Vec::new();
    for (family, bold, italic, face) in faces {
        let family = family.to_ascii_lowercase();
        match families.iter_mut().find(|f| f.0 == family) {
            Some(f) => f.1.push((bold, italic, face)),
            None => families.push((family, alloc::vec![(bold, italic, face)])),
        }
    }
    WEB_FONTS.with(|w| *w = families);
}

/// Adds web fonts to those already known (pages in other tabs keep theirs, so a
/// family's number never changes once given). (family, bold, italic, font number).
pub fn add_web_fonts(faces: Vec<(String, bool, bool, u8)>) {
    WEB_FONTS.with(|families| for (family, bold, italic, face) in faces {
        let family = family.to_ascii_lowercase();
        match families.iter_mut().find(|f| f.0 == family) {
            Some(f) => if !f.1.iter().any(|g| g.2 == face) { f.1.push((bold, italic, face)) },
            None => families.push((family, alloc::vec![(bold, italic, face)])),
        }
    });
}

/// The first family in a `font-family` list that is a loaded web font.
fn family_of(list: &str) -> u16 {
    WEB_FONTS.with(|w| {
        if w.is_empty() { return 0; }
        for name in css::split_top(list, ',') {
            let name = name.trim().trim_matches(|c| c == '"' || c == '\'').trim().to_ascii_lowercase();
            if let Some(i) = w.iter().position(|f| f.0 == name) { return i as u16 + 1; }
        }
        0
    })
}

/// The web font for `family` nearest the weight and style asked: its number, and
/// whether it is bold and italic itself (so neither needs drawing in).
pub fn web_face(family: u16, bold: bool, italic: bool) -> Option<(u8, bool, bool)> {
    if family == 0 { return None; }
    WEB_FONTS.with(|w| {
        let faces = &w.get(family as usize - 1)?.1;
        let score = |f: &(bool, bool, u8)| (f.0 == bold) as u8 * 2 + (f.1 == italic) as u8;
        faces.iter().max_by_key(|f| score(f)).map(|f| (f.2, f.0, f.1))
    })
}

fn is_mono(family: &str) -> bool {
    let f = family.to_ascii_lowercase();
    let first = f.split(',').next().unwrap_or("");
    first.contains("mono") || first.contains("courier") || first.contains("consol") || first.contains("menlo") || first.contains("code")
        || (f.contains("monospace") && !f.contains("sans") && !f.contains("serif") && !f.contains("system"))
}

/// Page zoom in percent: absolute lengths (px, pt, in, ...) and keyword font sizes
/// grow by it, so the page lays out again at its new size (Ctrl +/- in the browser).
static ZOOM: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(100);

/// Sets the page zoom, in percent (25 to 500), for pages styled from now on.
pub fn set_zoom(percent: u32) { ZOOM.store(percent.clamp(25, 500), core::sync::atomic::Ordering::Relaxed); }
pub fn zoom() -> u32 { ZOOM.load(core::sync::atomic::Ordering::Relaxed) }
pub(crate) fn zoomed(px: i32) -> i32 { (px as i64 * zoom() as i64 / 100) as i32 }

fn parse_len(v: &str, s: &Style, ctx: &Ctx) -> Option<Len> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("none") || v == "initial" || v == "fit-content" || v == "max-content" || v == "min-content" { return Some(Len::Auto); }
    if let Some(inner) = v.strip_prefix("calc(").and_then(|r| r.strip_suffix(')')) { return parse_calc(inner, s, ctx); }
    if v.starts_with("min(") || v.starts_with("max(") || v.starts_with("clamp(") { return parse_calc(v, s, ctx); }
    parse_length_literal(v, s, ctx)
}

fn parse_length_literal(v: &str, s: &Style, ctx: &Ctx) -> Option<Len> {
    let end = v.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+')).unwrap_or(v.len());
    let n = css::parse_number(&v[..end])?;
    let raw_unit = &v[end..];
    if raw_unit.len() > 4 || !raw_unit.is_ascii() { return None; }
    let mut ubuf = [0u8; 4];
    for (dst, &src) in ubuf.iter_mut().zip(raw_unit.as_bytes()) { *dst = src.to_ascii_lowercase(); }
    let unit = core::str::from_utf8(&ubuf[..raw_unit.len()]).ok()?;
    let px = |hundredths: i64| Some(Len::Px((hundredths / 100) as i32));
    // Absolute units scale with the page zoom; em, rem, % and viewport units follow
    // what they are relative to.
    let z = zoom() as i64;
    let abs = |hundredths: i64| px(hundredths * z / 100);
    match unit {
        "px" => abs(n as i64),
        "" => if n == 0 { Some(Len::Px(0)) } else { abs(n as i64) },
        "em" => px(n as i64 * s.font_size as i64),
        "rem" => px(n as i64 * ctx.root_font as i64),
        "ex" | "ch" => px(n as i64 * s.font_size as i64 / 2),
        "pt" => abs(n as i64 * 4 / 3),
        "pc" => abs(n as i64 * 16),
        "in" => abs(n as i64 * 96),
        "cm" => abs(n as i64 * 96 * 100 / 254),
        "mm" => abs(n as i64 * 96 * 10 / 254),
        "vw" => px(n as i64 * ctx.viewport.0 as i64 / 100),
        "vh" => px(n as i64 * ctx.viewport.1 as i64 / 100),
        "vmin" => px(n as i64 * ctx.viewport.0.min(ctx.viewport.1) as i64 / 100),
        "vmax" => px(n as i64 * ctx.viewport.0.max(ctx.viewport.1) as i64 / 100),
        "%" => Some(Len::Pct(n)),
        _ => None,
    }
}

/// `calc()`: sums, differences, products and quotients by numbers, parentheses and
/// nested `calc()`/`min()`/`max()`/`clamp()`, of lengths and percentages. The result
/// is pixels, a percentage, or both (`Len::Mix`).
fn parse_calc(inner: &str, s: &Style, ctx: &Ctx) -> Option<Len> {
    let toks = calc_tokens(inner)?;
    let mut at = 0;
    const MAX_CALC_DEPTH: u8 = 64;
    let v = calc_sum(&toks, &mut at, s, ctx, MAX_CALC_DEPTH)?;
    if at != toks.len() { return None; }
    let (px, pct, num) = v;
    if num.is_some() { return if px == 0 && pct == 0 { Some(Len::Px(num.unwrap() as i32)) } else { None }; }
    Some(match (px as i32, pct as i32) { (p, 0) => Len::Px(p), (0, q) => Len::Pct(q), (p, q) => Len::Mix(p, q) })
}

/// A calc value: pixels, hundredths of a percent, or (when `Some`) a plain number
/// (hundredths, for `*` and `/`).
type CalcV = (i64, i64, Option<i64>);

fn calc_tokens(t: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let b = t.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() { i += 1; continue; }
        if matches!(c, b'(' | b')' | b'*' | b'/' | b',') { out.push(String::from(c as char)); i += 1; continue; }
        // + and - are operators between whitespace; otherwise a number's sign.
        if (c == b'+' || c == b'-') && (i + 1 >= b.len() || b[i + 1].is_ascii_whitespace()) { out.push(String::from(c as char)); i += 1; continue; }
        let st = i;
        let mut depth = 0;
        while i < b.len() {
            let d = b[i];
            if d == b'(' { depth += 1; } else if d == b')' { if depth == 0 { break; } depth -= 1; }
            else if depth == 0 && (d.is_ascii_whitespace() || matches!(d, b'*' | b'/' | b',')) { break; }
            i += 1;
        }
        if i == st { return None; }
        out.push(String::from(&t[st..i]));
    }
    Some(out)
}

fn calc_sum(t: &[String], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let mut v = calc_product(t, at, s, ctx, depth)?;
    while let Some(op) = t.get(*at).map(String::as_str).filter(|o| *o == "+" || *o == "-") {
        *at += 1;
        let w = calc_product(t, at, s, ctx, depth)?;
        let k = if op == "+" { 1 } else { -1 };
        v = match (v.2, w.2) {
            (Some(a), Some(b)) => (0, 0, Some(a + k * b)),
            (None, None) => (v.0 + k * w.0, v.1 + k * w.1, None),
            // `0` mixes with lengths.
            (Some(0), None) => (k * w.0, k * w.1, None),
            (None, Some(0)) => v,
            _ => return None,
        };
    }
    Some(v)
}

fn calc_product(t: &[String], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let mut v = calc_atom(t, at, s, ctx, depth)?;
    while let Some(op) = t.get(*at).map(String::as_str).filter(|o| *o == "*" || *o == "/") {
        *at += 1;
        let w = calc_atom(t, at, s, ctx, depth)?;
        v = match (op, v.2, w.2) {
            ("*", Some(a), Some(b)) => (0, 0, Some(a * b / 100)),
            ("*", None, Some(b)) => (v.0 * b / 100, v.1 * b / 100, None),
            ("*", Some(a), None) => (w.0 * a / 100, w.1 * a / 100, None),
            ("/", Some(a), Some(b)) if b != 0 => (0, 0, Some(a * 100 / b)),
            ("/", None, Some(b)) if b != 0 => (v.0 * 100 / b, v.1 * 100 / b, None),
            _ => return None,
        };
    }
    Some(v)
}

fn calc_atom(t: &[String], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let tok = t.get(*at)?.as_str();
    *at += 1;
    if tok == "(" {
        let v = calc_sum(t, at, s, ctx, depth.checked_sub(1)?)?;
        if t.get(*at).map(String::as_str) != Some(")") { return None; }
        *at += 1;
        return Some(v);
    }
    let lower = tok.to_ascii_lowercase();
    if let Some(inner) = lower.strip_prefix("calc(").and_then(|r| r.strip_suffix(')')) {
        let toks = calc_tokens(inner)?;
        let mut i = 0;
        let v = calc_sum(&toks, &mut i, s, ctx, depth.checked_sub(1)?)?;
        return (i == toks.len()).then_some(v);
    }
    for f in ["min(", "max(", "clamp("] {
        if let Some(inner) = lower.strip_prefix(f).and_then(|r| r.strip_suffix(')')) {
            // Without the base they are relative to, mixed arguments take the first;
            // plain lengths compare.
            let toks = calc_tokens(inner)?;
            let mut args = Vec::new();
            let mut i = 0;
            loop {
                args.push(calc_sum(&toks, &mut i, s, ctx, depth.checked_sub(1)?)?);
                match toks.get(i).map(String::as_str) { Some(",") => i += 1, None => break, _ => return None }
            }
            let all_px = args.iter().all(|a| a.1 == 0 && a.2.is_none());
            if !all_px { return args.first().copied(); }
            let px: Vec<i64> = args.iter().map(|a| a.0).collect();
            return Some((match f { "min(" => *px.iter().min()?, "max(" => *px.iter().max()?, _ => if px.len() == 3 { px[1].clamp(px[0], px[2].max(px[0])) } else { return None } }, 0, None));
        }
    }
    if let Ok(n) = tok.parse::<f64>() { return Some((0, 0, Some((n * 100.0) as i64))); }
    // A token that is not a complete math function can only be a literal.
    // Sending it through parse_len would try to parse the same function again.
    match parse_length_literal(tok, s, ctx)? {
        Len::Px(p) => Some((p as i64, 0, None)),
        Len::Pct(p) => Some((0, p as i64, None)),
        Len::Mix(px, p) => Some((px as i64, p as i64, None)),
        Len::Auto => None,
    }
}

fn font_size(v: &str, s: &mut Style, ctx: &Ctx) -> Option<i32> {
    let parent = ctx.parent.font_size;
    let vt = v.trim();
    let px = if vt.eq_ignore_ascii_case("xx-small") { zoomed(9) }
    else if vt.eq_ignore_ascii_case("x-small") { zoomed(10) }
    else if vt.eq_ignore_ascii_case("small") { zoomed(13) }
    else if vt.eq_ignore_ascii_case("medium") { zoomed(16) }
    else if vt.eq_ignore_ascii_case("large") { zoomed(18) }
    else if vt.eq_ignore_ascii_case("x-large") { zoomed(24) }
    else if vt.eq_ignore_ascii_case("xx-large") { zoomed(32) }
    else if vt.eq_ignore_ascii_case("xxx-large") { zoomed(48) }
    else if vt.eq_ignore_ascii_case("smaller") { parent * 5 / 6 }
    else if vt.eq_ignore_ascii_case("larger") { parent * 6 / 5 }
    else {
        let saved = s.font_size;
        s.font_size = parent;
        let parsed = parse_len(vt, s, ctx);
        s.font_size = saved;
        match parsed? {
            Len::Px(p) => p,
            Len::Pct(p) => parent * p / 10000,
            Len::Mix(px, p) => px + parent * p / 10000,
            Len::Auto => return None,
        }
    };
    Some(px.clamp(1, 400))
}

fn sides<T: Copy>(values: &[T]) -> Option<[T; 4]> {
    Some(match values.len() {
        1 => [values[0]; 4],
        2 => [values[0], values[1], values[0], values[1]],
        3 => [values[0], values[1], values[2], values[1]],
        4 => [values[0], values[1], values[2], values[3]],
        _ => return None,
    })
}

/// Splits a value on top-level whitespace (keeping `rgb(1, 2, 3)` whole).
/// `grid-template-areas`: one quoted string per row, one name per column, `.` for an
/// empty cell. Each name's cells are taken as the rectangle that holds them all.
fn grid_areas(v: &str) -> Vec<(String, [usize; 4])> {
    let mut found: Vec<(String, [usize; 4])> = Vec::new();
    let mut row = 0;
    let mut rest = v;
    while let Some(open) = rest.find(['\'', '"']) {
        let quote = rest.as_bytes()[open] as char;
        let Some(len) = rest[open + 1..].find(quote) else { break };
        for (col, name) in rest[open + 1..open + 1 + len].split_ascii_whitespace().enumerate() {
            if name.starts_with('.') { continue; }
            match found.iter_mut().find(|(n, _)| n == name) {
                Some((_, [r0, c0, rows, cols])) => {
                    let (r1, c1) = ((*r0 + *rows).max(row + 1), (*c0 + *cols).max(col + 1));
                    *r0 = (*r0).min(row); *c0 = (*c0).min(col);
                    *rows = r1 - *r0; *cols = c1 - *c0;
                }
                None => found.push((String::from(name), [row, col, 1, 1])),
            }
        }
        row += 1;
        rest = &rest[open + len + 2..];
    }
    found
}

/// `grid-column-start`/`-end` value: a line number or `span N`.
fn grid_line(v: &str, g: &mut GridPlace, start: bool) {
    let v = v.trim();
    if let Some(n) = v.strip_prefix("span").and_then(|n| n.trim().parse::<i32>().ok()) { g.span = n.clamp(1, 1000); return; }
    if let Ok(n) = v.parse::<i32>() { if n != 0 { if start { g.start = n } else { g.end = n } } }
}

/// `grid-template-columns`: explicit tracks, and an auto-repeated one.
fn grid_tracks(v: &str, s: &Style, ctx: &Ctx) -> (Vec<Track>, Option<(Track, bool)>) {
    fn one(w: &str, s: &Style, ctx: &Ctx) -> Option<Track> {
        let w = w.trim();
        if let Some(f) = w.strip_suffix("fr") { return css::parse_number(f).map(|f| Track::Fr(f.max(0))); }
        if let Some(inner) = w.strip_prefix("minmax(").and_then(|r| r.strip_suffix(')')) {
            let (a, b) = inner.split_once(',')?;
            let min = parse_len(a, s, ctx).unwrap_or(Len::Auto);
            let b = b.trim();
            return Some(match b.strip_suffix("fr").and_then(css::parse_number) {
                Some(f) => Track::MinMax(min, f.max(1)),
                None => match parse_len(b, s, ctx) { Some(Len::Auto) | None => Track::MinMax(min, 0), Some(l) => Track::Len(l) },
            });
        }
        if w.starts_with("fit-content(") { return Some(Track::Auto); }
        match parse_len(w, s, ctx)? { Len::Auto => Some(Track::Auto), l => Some(Track::Len(l)) }
    }
    let mut tracks = Vec::new();
    let mut auto = None;
    for w in words(v) {
        if w.starts_with('[') { continue; }
        if let Some(inner) = w.strip_prefix("repeat(").and_then(|r| r.strip_suffix(')')) {
            let Some((count, rest)) = inner.split_once(',') else { continue };
            let inner: Vec<Track> = words(rest).into_iter().filter(|w| !w.starts_with('[')).filter_map(|w| one(w, s, ctx)).collect();
            match count.trim() {
                "auto-fill" | "auto-fit" => if let Some(t) = inner.first() { auto = Some((*t, count.trim() == "auto-fit")) },
                n => if let Ok(n) = n.parse::<usize>() { for _ in 0..n.min(1000) { tracks.extend_from_slice(&inner); } },
            }
            continue;
        }
        if let Some(t) = one(w, s, ctx) { tracks.push(t); }
    }
    (tracks, auto)
}

/// One of an element's own custom properties, with its references resolved; None when
/// it is invalid (a cycle, or a reference with no value and no fallback).
fn resolve_var(name: &str, own: &BTreeMap<String, String>, inherited: &BTreeMap<String, String>, done: &mut BTreeMap<String, Option<String>>, stack: &mut Vec<String>) -> Option<String> {
    if let Some(v) = done.get(name) { return v.clone(); }
    if stack.iter().any(|s| s == name) || stack.len() > 32 { return None; }
    let raw = own.get(name)?.clone();
    stack.push(String::from(name));
    let v = substitute_with(&raw, &mut |n: &str| if own.contains_key(n) { resolve_var(n, own, inherited, done, stack) } else { inherited.get(n).cloned() }, 0);
    stack.pop();
    done.insert(String::from(name), v.clone());
    v
}

/// Replaces each `var(--name, fallback)` in `v`; None when one has no value and no
/// fallback (the declaration then does not apply).
fn substitute_vars(v: &str, vars: &BTreeMap<String, String>, depth: u32) -> Option<String> {
    substitute_with(v, &mut |n: &str| vars.get(n).cloned(), depth)
}

fn substitute_with(v: &str, lookup: &mut dyn FnMut(&str) -> Option<String>, depth: u32) -> Option<String> {
    if !v.contains("var(") { return Some(String::from(v)); }
    if depth > 16 { return None; }
    let mut out = String::new();
    let mut rest = v;
    while let Some(at) = rest.find("var(") {
        out.push_str(&rest[..at]);
        let body = &rest[at + 4..];
        let mut level = 1;
        let mut end = None;
        for (i, c) in body.char_indices() {
            match c { '(' => level += 1, ')' => { level -= 1; if level == 0 { end = Some(i); break; } } _ => {} }
        }
        let end = end?;
        let inner = &body[..end];
        let (name, fallback) = match inner.split_once(',') { Some((n, f)) => (n.trim(), Some(f.trim())), None => (inner.trim(), None) };
        let value = match lookup(name.strip_prefix("--").unwrap_or(name).to_ascii_lowercase().as_str()) {
            Some(v) => v,
            None => substitute_with(fallback?, lookup, depth + 1)?,
        };
        out.push_str(&substitute_with(&value, lookup, depth + 1)?);
        rest = &body[end + 1..];
    }
    out.push_str(rest);
    Some(out)
}

/// The properties transitions animate, by the names their values are kept under.
const TRANSITIONED: [&str; 18] = [
    "color", "background-color", "opacity", "transform", "width", "height",
    "margin-top", "margin-right", "margin-bottom", "margin-left",
    "padding-top", "padding-right", "padding-bottom", "padding-left",
    "top", "right", "bottom", "left",
];

/// `transition-property` names as the properties they cover.
fn transitioned(name: &str) -> &'static [&'static str] {
    match name {
        "all" => &TRANSITIONED,
        "background" => &["background-color"],
        "margin" => &TRANSITIONED[6..10],
        "padding" => &TRANSITIONED[10..14],
        "inset" => &TRANSITIONED[14..18],
        "translate" => &["transform"],
        n => TRANSITIONED.iter().position(|p| *p == n).map_or(&[], |i| &TRANSITIONED[i..i + 1]),
    }
}

/// A length as CSS text.
fn len_text(l: Len) -> String {
    match l {
        Len::Px(p) => alloc::format!("{p}px"),
        Len::Pct(h) => alloc::format!("{}%", h as f32 / 100.0),
        Len::Mix(px, h) => alloc::format!("calc({}% + {px}px)", h as f32 / 100.0),
        Len::Auto => String::from("auto"),
    }
}

/// Property `name` (one of [`TRANSITIONED`]) of computed style `s`, as CSS text.
fn computed_text(s: &Style, name: &str) -> String {
    let side = |n: &str| ["top", "right", "bottom", "left"].iter().position(|x| n.ends_with(x)).unwrap_or(0);
    match name {
        "color" => hex(s.color),
        "background-color" => hex(s.background),
        "opacity" => alloc::format!("{}", s.opacity as f32 / 255.0),
        "transform" => match s.translate { Some((x, y)) => alloc::format!("translate({}, {})", len_text(x), len_text(y)), None => String::from("translate(0px, 0px)") },
        "width" => len_text(s.width),
        "height" => len_text(s.height),
        n if n.starts_with("margin-") => len_text(s.margin[side(n)]),
        n if n.starts_with("padding-") => len_text(s.padding[side(n)]),
        n => len_text(s.inset[side(n)]),
    }
}

/// Builds `transition` entries from the declared lists: one per property, the other
/// lists repeating as needed.
fn resolve_transitions((props, durs, delays, timings): &(Vec<String>, Vec<i32>, Vec<i32>, Vec<u32>)) -> Vec<Transition> {
    let pick = |v: &[i32], i: usize| if v.is_empty() { 0 } else { v[i % v.len()] };
    let props: Vec<&str> = if props.is_empty() && !durs.is_empty() { alloc::vec!["all"] } else { props.iter().map(|p| p.as_str()).collect() };
    props.iter().enumerate().filter(|(_, p)| **p != "none").map(|(i, p)| Transition {
        property: String::from(*p),
        duration_ms: pick(durs, i).max(0) as u32,
        delay_ms: pick(delays, i),
        timing: if timings.is_empty() { 1 } else { timings[i % timings.len()] },
    }).filter(|t| t.duration_ms > 0 || t.delay_ms > 0).collect()
}

/// The values running transitions give the element's properties now. Every element's
/// values are remembered (when the page has transitions at all), so a property whose
/// computed value changed since the last styling starts a transition from what was
/// shown, even when the new state is what brought the transition in.
fn transition(cascade: &Cascade, node: NodeId, list: &[Transition], own: &Style) -> Vec<Declaration> {
    let now = cascade.now_ms;
    let before = cascade.transitions_before.borrow();
    let mut after = cascade.transitions_after.borrow_mut();
    let mut out = Vec::new();
    // Each property with the last entry that covers it.
    let mut timing_of: [Option<&Transition>; TRANSITIONED.len()] = [None; TRANSITIONED.len()];
    for t in list {
        for p in transitioned(&t.property) {
            if let Some(i) = TRANSITIONED.iter().position(|x| x == p) { timing_of[i] = Some(t); }
        }
    }
    let prev_values = before.last.get(&node);
    let mut values = Vec::with_capacity(TRANSITIONED.len());
    for (i, name) in TRANSITIONED.iter().enumerate() {
        let value = computed_text(own, name);
        let t = timing_of[i];
        // Most properties of most elements are not transitioning: only compare.
        let key = || (node, String::from(*name));
        let mut run = if t.is_some() { before.running.get(&key()).cloned() } else { None };
        if let (Some(prev), Some(t)) = (prev_values.map(|v| &v[i]), t) {
            if *prev != value && t.duration_ms > 0 {
                // From what is on screen now (mid-way through a running one).
                let from = run.as_ref().and_then(|r| progress(r, now).map(|p| interpolate(&r.from, &r.to, p))).unwrap_or_else(|| prev.clone());
                run = Some(Running { from, to: value.clone(), start: (now as i64 + t.delay_ms as i64).max(0) as u64, duration_ms: t.duration_ms, timing: t.timing });
            }
        }
        if let Some(r) = run.filter(|r| r.to == value && timing_of[i].is_some()) {
            if now < r.start + r.duration_ms as u64 {
                cascade.animating.set(true);
                let p = progress(&r, now).unwrap_or(0.0);
                out.push(Declaration { name: String::from(*name), value: interpolate(&r.from, &r.to, p), important: false });
                after.running.insert(key(), r);
            }
        }
        values.push(value);
    }
    after.last.insert(node, values);
    out
}

/// How far (eased, 0..1) running transition `r` is at `now`; None before it starts.
fn progress(r: &Running, now: u64) -> Option<f32> {
    if now < r.start { return Some(0.0); }
    let x = ((now - r.start) as f32 / r.duration_ms.max(1) as f32).min(1.0);
    Some(ease(r.timing, x))
}

/// Timing function `timing` (see [`Animation::timing`]) at `x` in 0..1.
fn ease(timing: u32, x: f32) -> f32 {
    match timing {
        0 => x,
        2 => x * x,
        3 => 1.0 - (1.0 - x) * (1.0 - x),
        1 | 4 => x * x * (3.0 - 2.0 * x),
        n if n > 100 => { let k = (n - 100) as f32; ((x * k) as i32) as f32 / k }
        _ => x,
    }
}

/// A CSS time in milliseconds.
fn parse_time(v: &str) -> Option<i32> {
    if let Some(ms) = v.strip_suffix("ms") { return css::parse_number(ms).map(|n| n / 100); }
    v.strip_suffix('s').and_then(css::parse_number).map(|n| n * 10)
}

/// A timing function's code (see [`Animation::timing`]).
fn timing(v: &str) -> Option<u32> {
    Some(match v {
        "linear" => 0, "ease" => 1, "ease-in" => 2, "ease-out" => 3, "ease-in-out" => 4, "step-start" => 101, "step-end" => 101,
        _ if v.starts_with("cubic-bezier(") => 1,
        _ if v.starts_with("steps(") => 100 + v[6..].split(|c: char| c == ',' || c == ')').next()?.trim().parse::<u32>().ok()?.clamp(1, 1000),
        _ => return None,
    })
}

/// The declarations animation `a` contributes at `now_ms`, or None when it is not
/// in effect. Sets `animating` while it is still running.
fn animate(a: &Animation, frames: &[(i32, Vec<Declaration>)], now_ms: u64, animating: &core::cell::Cell<bool>, underlying: &dyn Fn(&str, &str) -> String) -> Option<Vec<Declaration>> {
    if frames.is_empty() || a.duration_ms == 0 { return None; }
    let t = now_ms as i64 - a.delay_ms as i64;
    let dur = a.duration_ms as i64;
    let total = if a.iterations == u32::MAX { i64::MAX } else { dur * a.iterations as i64 / 100 };
    let (iter, frac) = if t < 0 {
        animating.set(true);
        if !a.fill_backwards { return None; }
        (0, 0)
    } else if t >= total {
        if !a.fill_forwards { return None; }
        // The end of the last iteration.
        let n = (a.iterations as i64 + 99) / 100;
        let part = (a.iterations as i64 % 100) * 10;
        (n.max(1) - 1, if part == 0 { 1000 } else { part })
    } else {
        animating.set(true);
        (t / dur, (t % dur) * 1000 / dur)
    };
    let mut p = frac as i32;
    if (a.alternate && iter % 2 == 1) != a.reverse { p = 1000 - p; }
    // Timing applies within each pair of keyframes.
    let ease = |x: f32| ease(a.timing, x);
    // Each property between the frames around p that set it; 0% and 100% default to
    // the element's own value.
    let mut names: Vec<&str> = Vec::new();
    for (_, ds) in frames { for d in ds { if !names.contains(&d.name.as_str()) { names.push(&d.name); } } }
    let mut out = Vec::new();
    for name in names {
        fn at<'a>(f: &'a (i32, Vec<Declaration>), name: &str) -> Option<(i32, &'a Declaration)> {
            f.1.iter().rev().find(|d| d.name == name).map(|d| (f.0, d))
        }
        let before = frames.iter().rev().filter(|f| f.0 <= p).find_map(|f| at(f, name));
        let after = frames.iter().filter(|f| f.0 >= p).find_map(|f| at(f, name));
        let (a0, v0, a1, v1) = match (before, after) {
            (Some((a0, d0)), Some((a1, d1))) => (a0, d0.value.clone(), a1, d1.value.clone()),
            (None, Some((a1, d1))) => (0, underlying(name, &d1.value), a1, d1.value.clone()),
            (Some((a0, d0)), None) => (a0, d0.value.clone(), 1000, underlying(name, &d0.value)),
            (None, None) => continue,
        };
        let value = if a1 > a0 { interpolate(&v0, &v1, ease((p - a0) as f32 / (a1 - a0) as f32)) } else { v0 };
        out.push(Declaration { name: String::from(name), value, important: false });
    }
    Some(out)
}

/// `a` to `b` at `t` (0..1): colours channel by channel, otherwise every number in two
/// values of the same shape (`translateX(0px)` .. `translateX(40px)`); else a step.
fn interpolate(a: &str, b: &str, t: f32) -> String {
    // `none` or nothing against a value: from that value's zero (`translateY(0px)`).
    let blank = |v: &str| v.is_empty() || v.eq_ignore_ascii_case("none");
    let (za, zb);
    let (a, b) = match (blank(a), blank(b)) {
        (true, false) if parse_color(b).is_none() => { za = zeroed(b); (za.as_str(), b) }
        (false, true) if parse_color(a).is_none() => { zb = zeroed(a); (a, zb.as_str()) }
        _ => (a, b),
    };
    let mix = |x: f32, y: f32| x + (y - x) * t;
    if let (Some(ca), Some(cb)) = (parse_color(a), parse_color(b)) {
        let ch = |c: u32, s: u32| ((c >> s) & 0xFF) as f32;
        let m = |s: u32| (mix(ch(ca, s), ch(cb, s)) + 0.5) as u32;
        return alloc::format!("rgba({}, {}, {}, {})", m(16), m(8), m(0), mix(ch(ca, 24), ch(cb, 24)) / 255.0);
    }
    fn split(v: &str) -> (Vec<&str>, Vec<f32>) {
        let (mut text, mut nums) = (Vec::new(), Vec::new());
        let b = v.as_bytes();
        let (mut i, mut start) = (0, 0);
        while i < b.len() {
            let num_start = (b[i].is_ascii_digit() || (b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) || (b[i] == b'-' && b.get(i + 1).is_some_and(|c| c.is_ascii_digit() || *c == b'.')))
                && (i == 0 || !(b[i - 1].is_ascii_alphabetic() || b[i - 1] == b'#'));
            if num_start {
                let mut j = i + 1;
                while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') { j += 1; }
                if let Ok(n) = v[i..j].parse::<f32>() { text.push(&v[start..i]); nums.push(n); start = j; i = j; continue; }
            }
            i += 1;
        }
        text.push(&v[start..]);
        (text, nums)
    }
    let (ta, na) = split(a);
    let (tb, nb) = split(b);
    if ta == tb && na.len() == nb.len() {
        let mut out = String::new();
        for (k, s) in ta.iter().enumerate() {
            out.push_str(s);
            if k < na.len() { let v = mix(na[k], nb[k]); out.push_str(&alloc::format!("{}", round(v * 1000.0) / 1000.0)); }
        }
        return out;
    }
    String::from(if t < 0.5 { a } else { b })
}

/// `#rrggbbaa` for a 0xAARRGGBB colour.
fn hex(c: u32) -> String { alloc::format!("#{:06x}{:02x}", c & 0xFFFFFF, c >> 24) }

/// `v` with every number zero: the start of `translateX(40px)` is `translateX(0px)`.
fn zeroed(v: &str) -> String {
    if parse_color(v).is_some() { return String::from("transparent"); }
    let mut out = String::new();
    let mut digits = false;
    let b = v.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        let num = c.is_ascii_digit() || c == b'.' || (c == b'-' && b.get(i + 1).is_some_and(|n| n.is_ascii_digit() || *n == b'.'));
        let in_word = i > 0 && !digits && (b[i - 1].is_ascii_alphabetic() || b[i - 1] == b'#');
        if num && !in_word { if !digits { out.push('0'); } digits = true; } else { digits = false; out.push(c as char); }
    }
    out
}

fn round(x: f32) -> f32 { if x >= 0.0 { (x + 0.5) as i64 as f32 } else { (x - 0.5) as i64 as f32 } }

const IDENTITY: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// `m` then `n` applied (CSS lists apply right to left, so `transform: A B` is A·B).
fn mul(m: [f32; 4], n: [f32; 4]) -> [f32; 4] {
    [m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3]]
}

/// An angle in radians: deg, rad, grad, turn (a bare 0 too).
fn angle(v: &str) -> Option<f32> {
    let v = v.trim();
    let num = |u: &str| v.strip_suffix(u).and_then(|n| n.trim().parse::<f32>().ok());
    const PI: f32 = core::f32::consts::PI;
    num("deg").map(|d| d * PI / 180.0).or_else(|| num("grad").map(|g| g * PI / 200.0)).or_else(|| num("rad").map(|r| r))
        .or_else(|| num("turn").map(|t| t * 2.0 * PI)).or_else(|| (v == "0").then_some(0.0))
}

/// sin and cos without a maths library: reduced to [-pi/4, pi/4], then series.
pub fn sin_cos(a: f32) -> (f32, f32) {
    const PI: f32 = core::f32::consts::PI;
    let q = (a / (PI / 2.0) + if a >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let r = a - q as f32 * (PI / 2.0);
    let r2 = r * r;
    let s = r * (1.0 - r2 / 6.0 * (1.0 - r2 / 20.0 * (1.0 - r2 / 42.0 * (1.0 - r2 / 72.0))));
    let c = 1.0 - r2 / 2.0 * (1.0 - r2 / 12.0 * (1.0 - r2 / 30.0 * (1.0 - r2 / 56.0)));
    match q.rem_euclid(4) { 0 => (s, c), 1 => (c, -s), 2 => (-s, -c), _ => (-c, s) }
}

/// One rotate/scale/skew function as a linear map.
fn linear_fn(name: &str, args: &str) -> Option<[f32; 4]> {
    let a: Vec<&str> = args.split(',').map(str::trim).filter(|a| !a.is_empty()).collect();
    let num = |i: usize| a.get(i).and_then(|v| v.strip_suffix('%').map_or_else(|| v.parse::<f32>().ok(), |p| p.parse::<f32>().ok().map(|p| p / 100.0)));
    let tan = |t: f32| { let (s, c) = sin_cos(t); if c.abs() < 1e-6 { None } else { Some(s / c) } };
    Some(match name {
        "rotate" | "rotatez" => { let (s, c) = sin_cos(angle(a.first()?)?); [c, s, -s, c] }
        "scale" => { let x = num(0)?; [x, 0.0, 0.0, num(1).unwrap_or(x)] }
        "scale3d" => [num(0)?, 0.0, 0.0, num(1)?],
        "scalex" => [num(0)?, 0.0, 0.0, 1.0],
        "scaley" => [1.0, 0.0, 0.0, num(0)?],
        "skew" => [1.0, a.get(1).and_then(|v| angle(v)).map_or(Some(0.0), tan)?, tan(angle(a.first()?)?)?, 1.0],
        "skewx" => [1.0, 0.0, tan(angle(a.first()?)?)?, 1.0],
        "skewy" => [1.0, tan(angle(a.first()?)?)?, 0.0, 1.0],
        _ => return None,
    })
}

fn words(v: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0;
    let mut start = None;
    for (i, c) in v.char_indices() {
        match c {
            '(' => { depth += 1; if start.is_none() { start = Some(i); } }
            ')' => depth -= 1,
            c if c.is_whitespace() && depth == 0 => { if let Some(s) = start.take() { out.push(&v[s..i]); } }
            _ => { if start.is_none() { start = Some(i); } }
        }
    }
    if let Some(s) = start { out.push(&v[s..]); }
    out
}

fn border_width(w: &str, s: &Style, ctx: &Ctx) -> Option<i32> {
    match w { "thin" => Some(1), "medium" => Some(3), "thick" => Some(5), _ => match parse_len(w, s, ctx)? { Len::Px(p) => Some(p.max(0)), _ => None } }
}

/// `border`/`border-top` shorthand: width, style and colour in any order.
fn border_shorthand(v: &str, s: &Style, ctx: &Ctx) -> (i32, u32) {
    let mut width = 3;
    let mut color = s.color;
    let mut visible = true;
    for w in words(v) {
        let lw = w.to_ascii_lowercase();
        if matches!(lw.as_str(), "none" | "hidden") { visible = false; }
        else if matches!(lw.as_str(), "solid" | "dashed" | "dotted" | "double" | "groove" | "ridge" | "inset" | "outset") {}
        else if let Some(b) = border_width(&lw, s, ctx) { width = b; }
        else if let Some(c) = parse_color_with(&lw, s.color) { color = c; }
    }
    if v.trim() == "0" { visible = false; }
    (if visible { width } else { 0 }, color)
}

fn apply(s: &mut Style, d: &Declaration, ctx: &Ctx, font_only: bool, lower_buf: &mut String) {
    let v = d.value.as_str();
    let lv: &str = if !v.bytes().any(|b| b.is_ascii_uppercase()) {
        v
    } else {
        lower_buf.clear();
        lower_buf.push_str(v);
        lower_buf.make_ascii_lowercase();
        lower_buf.as_str()
    };
    if lv == "inherit" {
        inherit_one(s, &d.name, ctx.parent);
        return;
    }
    if font_only {
        match d.name.as_str() {
            "font-size" => if let Some(px) = font_size(v, s, ctx) { s.font_size = px },
            "font" => font_shorthand(s, v, ctx),
            _ => {}
        }
        return;
    }
    let len = |s: &Style| parse_len(v, s, ctx);
    match d.name.as_str() {
        "display" => {
            let first = lv.split_ascii_whitespace().next().unwrap_or("");
            // flow-root contains its floats, as overflow other than visible does.
            if first == "flow-root" { s.overflow_clip = true; }
            s.display = match first {
                "none" => Display::None,
                "block" | "flow-root" | "table-caption" | "table-header-group" | "table-row-group" | "table-footer-group" | "-webkit-box" => Display::Block,
                "grid" => Display::Grid,
                "inline" | "ruby" => Display::Inline,
                "inline-block" | "inline-flex" | "inline-grid" | "inline-table" => Display::InlineBlock,
                "list-item" => Display::ListItem,
                "table" => Display::Table,
                "table-row" => Display::TableRow,
                "table-cell" => Display::TableCell,
                "flex" | "-webkit-flex" => Display::Flex,
                "contents" => Display::Contents,
                _ => s.display,
            };
            if lv.contains("list-item") { s.display = Display::ListItem; }
        }
        "color" => if let Some(c) = parse_color_with(lv, ctx.parent.color) { s.color = c },
        "background-color" => if let Some(c) = parse_color_with(lv, s.color) { s.background = c },
        "background" => {
            if lv == "none" || lv == "transparent" { s.background = 0; }
            else if !lv.bytes().any(|b| b.is_ascii_whitespace() || b == b'(') {
                if let Some(c) = parse_color_with(lv, s.color) { s.background = c; }
            } else {
                for w in words(lv) {
                    if let Some(c) = parse_color_with(w, s.color) { s.background = c; }
                    else if let Some(g) = w.strip_prefix("linear-gradient(").or(w.strip_prefix("radial-gradient(")) {
                        // A gradient becomes its first colour stop.
                        if let Some(c) = g.split(',').filter_map(|p| p.split_ascii_whitespace().next().and_then(|c| parse_color_with(c, s.color))).next() { s.background = c; }
                    }
                }
            }
        }
        "font-weight" => s.bold = match lv { "bold" | "bolder" => true, "normal" | "lighter" => false, n => n.parse::<i32>().map_or(s.bold, |w| w >= 600) },
        "font-style" => s.italic = lv.starts_with("italic") || lv.starts_with("oblique"),
        "font-family" => { s.mono = is_mono(lv); s.family = family_of(&d.value); }
        "line-height" => {
            s.line_height = if lv == "normal" { 0 } else if let Some(n) = css::parse_number(lv) {
                s.font_size * n / 100
            } else {
                match len(s) { Some(Len::Px(p)) => p, Some(Len::Pct(p)) => s.font_size * p / 10000, _ => s.line_height }
            }
        }
        "text-align" => s.align = match lv { "center" | "-webkit-center" => Align::Center, "right" | "end" | "-webkit-right" => Align::Right, "justify" => Align::Justify, "left" | "start" => Align::Left, _ => s.align },
        "image-rendering" => match lv {
            "pixelated" | "crisp-edges" => s.pixelated_images = true,
            "auto" | "smooth" | "high-quality" => s.pixelated_images = false,
            _ => {}
        },
        "white-space" | "white-space-collapse" | "text-wrap" | "text-wrap-mode" => s.white_space = match lv {
            "pre" => WhiteSpace::Pre, "nowrap" => WhiteSpace::NoWrap, "pre-wrap" | "break-spaces" | "preserve" => WhiteSpace::PreWrap,
            "pre-line" => WhiteSpace::PreLine, "normal" | "wrap" | "collapse" => WhiteSpace::Normal, _ => s.white_space,
        },
        "text-decoration" | "text-decoration-line" => {
            if lv.contains("none") { s.underline = false; s.strike = false; }
            if lv.contains("underline") { s.underline = true; }
            if lv.contains("line-through") { s.strike = true; }
        }
        "text-transform" => s.transform = match lv { "uppercase" => Transform::Upper, "lowercase" => Transform::Lower, "capitalize" => Transform::Capitalize, _ => Transform::None },
        "list-style-type" | "list-style" => {
            for w in lv.split_ascii_whitespace() {
                s.list_style = match w {
                    "none" => ListStyle::None, "disc" => ListStyle::Disc, "circle" => ListStyle::Circle, "square" => ListStyle::Square,
                    "decimal" | "decimal-leading-zero" => ListStyle::Decimal, "lower-alpha" | "lower-latin" => ListStyle::LowerAlpha,
                    "upper-alpha" | "upper-latin" => ListStyle::UpperAlpha, "lower-roman" => ListStyle::LowerRoman, "upper-roman" => ListStyle::UpperRoman,
                    _ => continue,
                };
            }
        }
        "pointer-events" => match lv {
            "none" => s.pointer_events = false,
            "auto" | "initial" => s.pointer_events = true,
            "unset" => s.pointer_events = ctx.parent.pointer_events,
            _ => {},
        },
        "visibility" => match lv {
            "hidden" | "collapse" => s.hidden = true,
            "visible" | "initial" => s.hidden = false,
            "unset" => s.hidden = ctx.parent.hidden,
            _ => {},
        },
        "margin" | "padding" => {
            if !v.contains('(') && v.is_ascii() {
                let mut vals = [Len::Auto; 4];
                let mut n = 0usize;
                let mut ok = true;
                for w in v.split_ascii_whitespace() {
                    if n >= 4 { ok = false; break; }
                    if let Some(l) = parse_len(w, s, ctx) { vals[n] = l; n += 1; } else { ok = false; break; }
                }
                if ok {
                    if let Some(sd) = sides(&vals[..n]) {
                        if d.name == "margin" { s.margin = sd } else { s.padding = sd.map(|l| if l == Len::Auto { Len::Px(0) } else { l }) }
                    }
                }
            } else {
                let vals: Option<Vec<Len>> = words(v).iter().map(|w| parse_len(w, s, ctx)).collect();
                if let Some(sides) = vals.as_deref().and_then(sides) {
                    if d.name == "margin" { s.margin = sides } else { s.padding = sides.map(|l| if l == Len::Auto { Len::Px(0) } else { l }) }
                }
            }
        }
        "margin-top" | "margin-right" | "margin-bottom" | "margin-left" | "margin-block-start" | "margin-block-end" | "margin-inline-start" | "margin-inline-end"
        | "padding-top" | "padding-right" | "padding-bottom" | "padding-left" | "padding-block-start" | "padding-block-end" | "padding-inline-start" | "padding-inline-end" => {
            if let Some(l) = len(s) {
                let side = side_index(&d.name);
                if d.name.starts_with("margin") { s.margin[side] = l } else { s.padding[side] = if l == Len::Auto { Len::Px(0) } else { l } }
            }
        }
        "margin-block" | "margin-inline" | "padding-block" | "padding-inline" => {
            let vals: Option<Vec<Len>> = words(v).iter().map(|w| parse_len(w, s, ctx)).collect();
            if let Some(vals) = vals.filter(|v| !v.is_empty()) {
                let (a, b) = (vals[0], *vals.get(1).unwrap_or(&vals[0]));
                let (i, j) = if d.name.ends_with("block") { (TOP, BOTTOM) } else { (LEFT, RIGHT) };
                let target = if d.name.starts_with("margin") { &mut s.margin } else { &mut s.padding };
                target[i] = a; target[j] = b;
            }
        }
        "border" => { let (w, c) = border_shorthand(v, s, ctx); s.border = [w; 4]; s.border_color = [c; 4]; }
        "border-top" | "border-right" | "border-bottom" | "border-left" | "border-block-start" | "border-block-end" | "border-inline-start" | "border-inline-end" => {
            let (w, c) = border_shorthand(v, s, ctx);
            let i = side_index(&d.name);
            s.border[i] = w; s.border_color[i] = c;
        }
        "border-block" | "border-inline" => {
            let (w, c) = border_shorthand(v, s, ctx);
            let (i, j) = if d.name == "border-block" { (TOP, BOTTOM) } else { (LEFT, RIGHT) };
            s.border[i] = w; s.border[j] = w; s.border_color[i] = c; s.border_color[j] = c;
        }
        "border-width" => {
            let vals: Option<Vec<i32>> = words(lv).iter().map(|w| border_width(w, s, ctx)).collect();
            if let Some(sd) = vals.as_deref().and_then(sides) { s.border = sd; }
        }
        "border-color" => {
            let vals: Option<Vec<u32>> = words(lv).iter().map(|w| parse_color_with(w, s.color)).collect();
            if let Some(sd) = vals.as_deref().and_then(sides) { s.border_color = sd; }
        }
        "border-style" => if lv == "none" || lv == "hidden" { s.border = [0; 4] },
        "border-top-width" | "border-right-width" | "border-bottom-width" | "border-left-width" => {
            if let Some(w) = border_width(lv, s, ctx) { s.border[side_index(&d.name)] = w; }
        }
        "border-top-color" | "border-right-color" | "border-bottom-color" | "border-left-color" => {
            if let Some(c) = parse_color_with(lv, s.color) { s.border_color[side_index(&d.name)] = c; }
        }
        "border-radius" => {
            let first = if !v.contains('(') && v.is_ascii() { v.split_ascii_whitespace().next() } else { words(v).first().copied() };
            if let Some(Len::Px(p)) = first.and_then(|w| parse_len(w, s, ctx)) { s.radius = p.max(0) }
        }
        "width" => if let Some(l) = len(s) { s.width = l },
        "height" => if let Some(l) = len(s) { s.height = l },
        "min-width" => if let Some(l) = len(s) { s.min_width = l },
        "max-width" => if let Some(l) = len(s) { s.max_width = l },
        "min-height" => if let Some(l) = len(s) { s.min_height = l },
        "position" => s.position = match lv { "relative" => Position::Relative, "absolute" => Position::Absolute, "fixed" => Position::Fixed, "sticky" | "-webkit-sticky" => Position::Sticky, _ => Position::Static },
        "top" | "right" | "bottom" | "left" => if let Some(l) = len(s) { s.inset[side_index(&d.name)] = l },
        "inset" => {
            let ls: Vec<Len> = words(v).iter().filter_map(|w| if w.eq_ignore_ascii_case("auto") { Some(Len::Auto) } else { parse_len(w, s, ctx) }).collect();
            let get = |i: usize| ls.get(i).copied();
            if let Some(t) = get(0) {
                let r = get(1).unwrap_or(t);
                s.inset = [t, r, get(2).unwrap_or(t), get(3).unwrap_or(r)];
            }
        }
        "z-index" => s.z_index = lv.trim().parse().ok(),
        "clear" => s.clear = match lv { "left" | "inline-start" => 1, "right" | "inline-end" => 2, "both" => 3, _ => 0 },
        "overflow" | "overflow-x" | "overflow-y" => s.overflow_clip = lv.split_ascii_whitespace().any(|w| matches!(w, "hidden" | "auto" | "scroll" | "clip")),
        "float" => s.float = match lv { "left" => Float::Left, "right" => Float::Right, _ => Float::None },
        "flex-direction" => {
            s.flex_column = lv.starts_with("column");
            s.flex_reverse = lv.ends_with("-reverse");
        }
        "flex-wrap" => {
            s.flex_wrap = lv == "wrap" || lv == "wrap-reverse";
            s.flex_wrap_reverse = lv == "wrap-reverse";
        }
        "flex-flow" => {
            s.flex_column = lv.contains("column");
            s.flex_reverse = lv.contains("-reverse");
            s.flex_wrap = lv.contains("wrap") && !lv.contains("nowrap");
            s.flex_wrap_reverse = lv.contains("wrap-reverse");
        }
        "flex" => {
            match lv {
                "none" | "initial" => { s.flex_grow = 0; s.flex_shrink = 100; s.flex_basis = Len::Auto; }
                "auto" => { s.flex_grow = 100; s.flex_shrink = 100; s.flex_basis = Len::Auto; }
                _ => {
                    let ws = words(lv);
                    s.flex_grow = ws.first().and_then(|w| css::parse_number(w)).unwrap_or(0);
                    // `flex: 1` means a zero basis; `<grow> <shrink> <basis>` supported.
                    s.flex_shrink = 100;
                    s.flex_basis = Len::Px(0);
                    if let Some(second) = ws.get(1) {
                        if let Some(sh) = css::parse_number(second) { s.flex_shrink = sh; }
                        else if let Some(l) = parse_len(second, s, ctx) { s.flex_basis = l; }
                    }
                    if let Some(third) = ws.get(2) {
                        if let Some(l) = parse_len(third, s, ctx) { s.flex_basis = l; }
                    }
                }
            }
        }
        "flex-basis" => if let Some(l) = len(s) { s.flex_basis = l },
        "border-collapse" => s.border_collapse = lv == "collapse",
        "border-spacing" => if let Some(Len::Px(p)) = words(v).first().and_then(|w| parse_len(w, s, ctx)) { s.border_spacing = Some(p) },
        "flex-grow" => s.flex_grow = css::parse_number(lv).unwrap_or(0),
        "flex-shrink" => s.flex_shrink = css::parse_number(lv).unwrap_or(100),
        "order" => if let Ok(ord) = lv.trim().parse::<i32>() { s.flex_order = ord; },
        "justify-content" => s.justify = match lv {
            "center" => Justify::Center, "flex-end" | "end" | "right" => Justify::End, "space-between" => Justify::SpaceBetween,
            "space-around" => Justify::SpaceAround, "space-evenly" => Justify::SpaceEvenly, _ => Justify::Start,
        },
        "align-items" => {
            s.align_center = lv == "center";
            s.align_items = match lv {
                "flex-start" | "start" => crate::flexbox_layout::AlignItems::FlexStart,
                "flex-end" | "end" => crate::flexbox_layout::AlignItems::FlexEnd,
                "center" => crate::flexbox_layout::AlignItems::Center,
                "baseline" => crate::flexbox_layout::AlignItems::Baseline,
                _ => crate::flexbox_layout::AlignItems::Stretch,
            };
        }
        "align-self" => {
            s.align_self = match lv {
                "flex-start" | "start" => crate::flexbox_layout::AlignSelf::FlexStart,
                "flex-end" | "end" => crate::flexbox_layout::AlignSelf::FlexEnd,
                "center" => crate::flexbox_layout::AlignSelf::Center,
                "baseline" => crate::flexbox_layout::AlignSelf::Baseline,
                "stretch" => crate::flexbox_layout::AlignSelf::Stretch,
                _ => crate::flexbox_layout::AlignSelf::Auto,
            };
        }
        "align-content" => {
            s.align_content = match lv {
                "flex-start" | "start" => crate::flexbox_layout::AlignContent::FlexStart,
                "flex-end" | "end" => crate::flexbox_layout::AlignContent::FlexEnd,
                "center" => crate::flexbox_layout::AlignContent::Center,
                "space-between" => crate::flexbox_layout::AlignContent::SpaceBetween,
                "space-around" => crate::flexbox_layout::AlignContent::SpaceAround,
                _ => crate::flexbox_layout::AlignContent::Stretch,
            };
        }
        "gap" | "column-gap" | "grid-gap" | "grid-column-gap" => {
            let w = words(v);
            if let Some(Len::Px(p)) = w.last().and_then(|w| parse_len(w, s, ctx)) { s.gap = p }
            if matches!(d.name.as_str(), "gap" | "grid-gap") { if let Some(Len::Px(p)) = w.first().and_then(|w| parse_len(w, s, ctx)) { s.row_gap = p } }
        }
        "rotate" | "scale" => {
            // The individual properties: rotate(1 angle), scale(1 or 2 numbers).
            let f = if d.name == "rotate" { alloc::format!("rotate({lv})") } else { alloc::format!("scale({})", words(lv).join(",")) };
            let (name, args) = f.strip_suffix(')').and_then(|f| f.split_once('(')).unwrap();
            s.linear = if lv == "none" { None } else { linear_fn(name, args).filter(|m| *m != IDENTITY) };
        }
        "transform-origin" => {
            let w = words(lv);
            let side = |w: &str, s: &Style| match w { "left" | "top" => Some(Len::Pct(0)), "center" => Some(Len::Pct(5000)), "right" | "bottom" => Some(Len::Pct(10000)), w => parse_len(w, s, ctx) };
            let (mut ox, mut oy) = (Len::Pct(5000), Len::Pct(5000));
            match w.as_slice() {
                [one] if matches!(*one, "top" | "bottom") => oy = side(one, s).unwrap_or(oy),
                [one] => ox = side(one, s).unwrap_or(ox),
                [a, b, ..] => {
                    // Keywords may come either way round.
                    let (a, b) = if matches!(*a, "top" | "bottom") || matches!(*b, "left" | "right") { (*b, *a) } else { (*a, *b) };
                    ox = side(a, s).unwrap_or(ox); oy = side(b, s).unwrap_or(oy);
                }
                _ => {}
            }
            s.origin = (ox, oy);
        }
        "transform" | "translate" => {
            // Translations add up; the rest multiplies into the linear part.
            let (mut x, mut y) = (Len::Px(0), Len::Px(0));
            let mut lin = IDENTITY;
            let add = |a: Len, b: Option<Len>| match (a, b) { (Len::Px(p), Some(Len::Px(q))) => Len::Px(p + q), (a, Some(Len::Px(0))) => a, (Len::Px(0), Some(b)) => b, (Len::Pct(p), Some(Len::Pct(q))) => Len::Pct(p + q), (Len::Px(p), Some(Len::Pct(q))) | (Len::Pct(q), Some(Len::Px(p))) => Len::Mix(p, q), (Len::Mix(p, q), Some(Len::Px(r))) => Len::Mix(p + r, q), (Len::Mix(p, q), Some(Len::Pct(r))) => Len::Mix(p, q + r), (a, _) => a };
            if d.name == "translate" {
                let w = words(v);
                x = w.first().and_then(|w| parse_len(w, s, ctx)).unwrap_or(Len::Px(0));
                y = w.get(1).and_then(|w| parse_len(w, s, ctx)).unwrap_or(Len::Px(0));
            } else {
                for f in words(lv) {
                    let Some((name, args)) = f.strip_suffix(')').and_then(|f| f.split_once('(')) else { continue };
                    let a: Vec<Option<Len>> = args.split(',').map(|a| parse_len(a.trim(), s, ctx)).collect();
                    match name {
                        "translate" | "translate3d" => { x = add(x, a.first().copied().flatten()); y = add(y, a.get(1).copied().flatten()); }
                        "translatex" => x = add(x, a.first().copied().flatten()),
                        "translatey" => y = add(y, a.first().copied().flatten()),
                        "rotate" | "rotatez" | "scale" | "scalex" | "scaley" | "scale3d" | "skew" | "skewx" | "skewy" => {
                            if let Some(m) = linear_fn(name, args) { lin = mul(lin, m); }
                        }
                        // The translation part of a 2D or 3D matrix (unitless pixels).
                        "matrix" | "matrix3d" => {
                            let n: Vec<f64> = args.split(',').filter_map(|a| a.trim().parse().ok()).collect();
                            let (tx, ty) = match (name, n.len()) { ("matrix", 6) => (n[4], n[5]), ("matrix3d", 16) => (n[12], n[13]), _ => (0.0, 0.0) };
                            match (name, n.len()) {
                                ("matrix", 6) => lin = mul(lin, [n[0] as f32, n[1] as f32, n[2] as f32, n[3] as f32]),
                                ("matrix3d", 16) => lin = mul(lin, [n[0] as f32, n[1] as f32, n[4] as f32, n[5] as f32]),
                                _ => {}
                            }
                            let z = zoom() as f64 / 100.0;
                            x = add(x, Some(Len::Px((tx * z) as i32)));
                            y = add(y, Some(Len::Px((ty * z) as i32)));
                        }
                        _ => {}
                    }
                }
            }
            s.translate = (x != Len::Px(0) || y != Len::Px(0)).then_some((x, y));
            if d.name == "transform" { s.linear = (lin != IDENTITY).then_some(lin); }
        }
        "box-shadow" => {
            s.shadow = None;
            if let Some(first) = css::split_top(lv, ',').into_iter().find(|p| !p.contains("inset")) {
                let mut lens = Vec::new();
                let mut color = s.color;
                for w in words(first) {
                    match parse_len(w, s, ctx) { Some(Len::Px(p)) => lens.push(p), _ => if let Some(c) = parse_color_with(w, s.color) { color = c } }
                }
                if lens.len() >= 2 && color >> 24 != 0 {
                    s.shadow = Some((lens[0], lens[1], lens.get(2).copied().unwrap_or(0).clamp(0, 200), lens.get(3).copied().unwrap_or(0).clamp(-200, 200), color));
                }
            }
        }
        "animation" => {
            let first = css::split_top(v, ',').into_iter().next().unwrap_or("");
            let mut a = Animation::default();
            let mut times = 0;
            for w in words(first) {
                let lw = w.to_ascii_lowercase();
                if let Some(ms) = parse_time(&lw) { if times == 0 { a.duration_ms = ms.max(0) as u32 } else { a.delay_ms = ms } times += 1; continue; }
                if lw == "infinite" { a.iterations = u32::MAX; continue; }
                if let Some(n) = css::parse_number(&lw) { a.iterations = n.max(0) as u32; continue; }
                match lw.as_str() {
                    "alternate" => a.alternate = true,
                    "reverse" => a.reverse = true,
                    "alternate-reverse" => { a.alternate = true; a.reverse = true; }
                    "normal" | "running" | "paused" | "none" => {}
                    "forwards" => a.fill_forwards = true,
                    "backwards" => a.fill_backwards = true,
                    "both" => { a.fill_forwards = true; a.fill_backwards = true; }
                    t if timing(t).is_some() => a.timing = timing(t).unwrap(),
                    _ => a.name = String::from(w.trim_matches(|c| c == '"' || c == '\'')),
                }
            }
            s.animation = (!a.name.is_empty() && a.duration_ms > 0).then_some(a);
        }
        "animation-name" | "animation-duration" | "animation-delay" | "animation-iteration-count" | "animation-direction" | "animation-timing-function" | "animation-fill-mode" => {
            let first = css::split_top(v, ',').into_iter().next().unwrap_or("").trim();
            let lf = first.to_ascii_lowercase();
            let mut a = s.animation.take().unwrap_or_default();
            match d.name.as_str() {
                "animation-name" => a.name = if lf == "none" { String::new() } else { String::from(first) },
                "animation-duration" => a.duration_ms = parse_time(&lf).unwrap_or(0).max(0) as u32,
                "animation-delay" => a.delay_ms = parse_time(&lf).unwrap_or(0),
                "animation-iteration-count" => a.iterations = if lf == "infinite" { u32::MAX } else { css::parse_number(&lf).unwrap_or(100).max(0) as u32 },
                "animation-direction" => { a.alternate = lf.starts_with("alternate"); a.reverse = lf.ends_with("reverse"); }
                "animation-timing-function" => a.timing = timing(&lf).unwrap_or(1),
                _ => { a.fill_forwards = lf == "forwards" || lf == "both"; a.fill_backwards = lf == "backwards" || lf == "both"; }
            }
            // Kept while incomplete: a later longhand may finish it.
            s.animation = Some(a);
        }
        "transition" => {
            let (mut props, mut durs, mut delays, mut timings) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for item in css::split_top(v, ',') {
                let (mut prop, mut dur, mut delay, mut code, mut times) = (String::from("all"), 0, 0, 1, 0);
                for w in words(item.trim()) {
                    let lw = w.to_ascii_lowercase();
                    if let Some(ms) = parse_time(&lw) { if times == 0 { dur = ms } else { delay = ms } times += 1; continue; }
                    if let Some(c) = timing(&lw) { code = c; continue; }
                    prop = lw;
                }
                props.push(prop);
                durs.push(dur);
                delays.push(delay);
                timings.push(code);
            }
            s.transition_lists = (props, durs, delays, timings);
        }
        "transition-property" | "transition-duration" | "transition-delay" | "transition-timing-function" => {
            let items: Vec<String> = css::split_top(v, ',').into_iter().map(|i| i.trim().to_ascii_lowercase()).collect();
            let l = &mut s.transition_lists;
            match d.name.as_str() {
                "transition-property" => l.0 = items,
                "transition-duration" => l.1 = items.iter().map(|i| parse_time(i).unwrap_or(0)).collect(),
                "transition-delay" => l.2 = items.iter().map(|i| parse_time(i).unwrap_or(0)).collect(),
                _ => l.3 = items.iter().map(|i| timing(i).unwrap_or(1)).collect(),
            }
        }
        "opacity" => {
            let n = match lv.strip_suffix('%') { Some(p) => css::parse_number(p).map(|p| p / 100), None => css::parse_number(lv) };
            if let Some(n) = n { s.opacity = (n.clamp(0, 100) * 255 / 100) as u8; }
        }
        "row-gap" | "grid-row-gap" => if let Some(Len::Px(p)) = parse_len(v, s, ctx) { s.row_gap = p },
        "grid-template-columns" => { let (t, a) = grid_tracks(v, s, ctx); s.grid_columns = t; s.grid_auto = a; }
        "grid-template-rows" => { let (t, _) = grid_tracks(v, s, ctx); s.grid_rows = t; }
        "grid-template" => if let Some((rows, cols)) = v.split_once('/') {
            let (rt, _) = grid_tracks(rows, s, ctx); s.grid_rows = rt;
            let (t, a) = grid_tracks(cols, s, ctx); s.grid_columns = t; s.grid_auto = a;
        },
        "grid-auto-rows" => { let (t, _) = grid_tracks(v, s, ctx); s.grid_auto_rows = t.into_iter().next().unwrap_or(Track::Auto); }
        "grid-auto-columns" => { let (t, _) = grid_tracks(v, s, ctx); s.grid_auto_columns = t.into_iter().next().unwrap_or(Track::Auto); }
        "grid-auto-flow" => {
            s.grid_auto_flow = match (lv.contains("column"), lv.contains("dense")) {
                (false, false) => crate::grid::AutoFlow::Row,
                (true, false) => crate::grid::AutoFlow::Column,
                (false, true) => crate::grid::AutoFlow::RowDense,
                (true, true) => crate::grid::AutoFlow::ColumnDense,
            };
        }
        "grid-template-areas" => s.grid_areas = grid_areas(v),
        "grid-area" if !v.contains('/') && !v.trim().is_empty() && !v.trim().starts_with(|c: char| c.is_ascii_digit() || c == '-') && !v.trim().starts_with("span ") => {
            // A named area of the container's `grid-template-areas`.
            s.grid_area = (lv != "auto").then(|| String::from(v.trim()));
            s.grid_column = GridPlace::default();
            s.grid_row = GridPlace::default();
        }
        "grid-column" | "grid-row" | "grid-area" => {
            if d.name == "grid-area" { s.grid_area = None; }
            let parts: Vec<&str> = v.split('/').map(str::trim).collect();
            if d.name == "grid-row" {
                let mut r = GridPlace::default();
                grid_line(parts[0], &mut r, true);
                grid_line(parts.get(1).copied().unwrap_or(""), &mut r, false);
                s.grid_row = r;
            } else if d.name == "grid-area" {
                let mut r = GridPlace::default();
                grid_line(parts[0], &mut r, true);
                grid_line(parts.get(2).copied().unwrap_or(""), &mut r, false);
                s.grid_row = r;
                let mut g = GridPlace::default();
                grid_line(parts.get(1).copied().unwrap_or(""), &mut g, true);
                grid_line(parts.get(3).copied().unwrap_or(""), &mut g, false);
                s.grid_column = g;
            } else {
                let mut g = GridPlace::default();
                grid_line(parts[0], &mut g, true);
                grid_line(parts.get(1).copied().unwrap_or(""), &mut g, false);
                s.grid_column = g;
            }
        }
        "grid-column-start" => grid_line(lv, &mut s.grid_column, true),
        "grid-column-end" => grid_line(lv, &mut s.grid_column, false),
        "grid-row-start" => grid_line(lv, &mut s.grid_row, true),
        "grid-row-end" => grid_line(lv, &mut s.grid_row, false),
        "container-type" => {
            if let Some(ct) = crate::container_queries::ContainerType::parse(lv) { s.container_type = ct; }
        }
        "container-name" => s.container_names = crate::container_queries::parse_container_names(v),
        "container" => {
            if let Some((names, ctype)) = v.split_once('/') {
                s.container_names = crate::container_queries::parse_container_names(names);
                if let Some(ct) = crate::container_queries::ContainerType::parse(ctype) { s.container_type = ct; }
            } else {
                s.container_names = crate::container_queries::parse_container_names(v);
            }
        }
        "box-sizing" => s.box_sizing_border = lv == "border-box",
        "letter-spacing" => s.letter_spacing = match len(s) { Some(Len::Px(p)) => p, _ => 0 },
        "vertical-align" => s.vertical_super = match lv { "super" | "text-top" => 1, "sub" | "text-bottom" => -1, _ => 0 },
        _ => {}
    }
}

fn side_index(name: &str) -> usize {
    if name.contains("top") || name.contains("block-start") { TOP }
    else if name.contains("right") || name.contains("inline-end") { RIGHT }
    else if name.contains("bottom") || name.contains("block-end") { BOTTOM }
    else { LEFT }
}

fn inherit_one(s: &mut Style, name: &str, p: &Style) {
    match name {
        "color" => s.color = p.color,
        "pointer-events" => s.pointer_events = p.pointer_events,
        "visibility" => s.hidden = p.hidden,
        "background-color" | "background" => s.background = p.background,
        "font-size" => s.font_size = p.font_size,
        "font-weight" => s.bold = p.bold,
        "font-family" => { s.mono = p.mono; s.family = p.family; }
        "display" => s.display = p.display,
        "width" => s.width = p.width,
        "text-align" => s.align = p.align,
        _ => {}
    }
}

/// `font: italic bold 14px/1.5 Geist, sans-serif`.
fn font_shorthand(s: &mut Style, v: &str, ctx: &Ctx) {
    let lv = v.to_ascii_lowercase();
    let ws = words(&lv);
    for (i, w) in ws.iter().enumerate() {
        if w.starts_with(|c: char| c.is_ascii_digit() || c == '.') || matches!(*w, "small" | "medium" | "large" | "x-large" | "xx-large" | "x-small" | "smaller" | "larger") {
            let (size, lh) = w.split_once('/').unwrap_or((w, ""));
            // A bare number is a weight (`font: 400 18px/1.5 Lato`), never a size.
            if size != "0" && size.bytes().all(|c| c.is_ascii_digit() || c == b'.') { continue; }
            if let Some(px) = font_size(size, s, ctx) {
                s.font_size = px;
                if !lh.is_empty() {
                    s.line_height = css::parse_number(lh).map(|n| px * n / 100).filter(|_| lh.bytes().all(|c| c.is_ascii_digit() || c == b'.')).unwrap_or_else(|| {
                        match parse_len(lh, s, ctx) { Some(Len::Px(p)) => p, _ => 0 }
                    });
                }
                s.mono = is_mono(&ws[i + 1..].join(" "));
                s.family = family_of(&ws[i + 1..].join(" "));
                for pre in &ws[..i] {
                    match *pre { "bold" | "bolder" | "600" | "700" | "800" | "900" => s.bold = true, "italic" | "oblique" => s.italic = true, _ => {} }
                }
                return;
            }
        }
    }
}

pub fn parse_color(v: &str) -> Option<u32> { parse_color_with(&v.trim().to_ascii_lowercase(), 0xFF00_0000) }

/// `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb()`/`rgba()`, `hsl()`, named colours,
/// `transparent` and `currentcolor`; `v` must be lower case.
pub fn parse_color_with(v: &str, current: u32) -> Option<u32> {
    let v = v.trim();
    if let Some(hex) = v.strip_prefix('#') {
        let (r, g, b, a) = crate::servo_color::parse_hash_color(hex.as_bytes()).ok()?;
        return Some(u32::from_be_bytes([a, r, g, b]));
    }
    if let Some(args) = v.strip_prefix("rgba(").or(v.strip_prefix("rgb(")).and_then(|r| r.strip_suffix(')')) {
        let parts: Vec<&str> = args.split(|c: char| c == ',' || c == '/' || c.is_whitespace()).filter(|p| !p.is_empty()).collect();
        if parts.len() < 3 { return None; }
        let chan = |p: &str| -> Option<u32> {
            Some(if let Some(pct) = p.strip_suffix('%') { (css::parse_number(pct)? * 255 / 10000).clamp(0, 255) as u32 } else { (css::parse_number(p)? / 100).clamp(0, 255) as u32 })
        };
        let alpha = match parts.get(3) {
            Some(a) => if let Some(pct) = a.strip_suffix('%') { (css::parse_number(pct)? * 255 / 10000).clamp(0, 255) as u32 } else { (css::parse_number(a)? * 255 / 100).clamp(0, 255) as u32 },
            None => 255,
        };
        return Some(alpha << 24 | chan(parts[0])? << 16 | chan(parts[1])? << 8 | chan(parts[2])?);
    }
    if let Some(args) = v.strip_prefix("hsla(").or(v.strip_prefix("hsl(")).and_then(|r| r.strip_suffix(')')) {
        let parts: Vec<&str> = args.split(|c: char| c == ',' || c == '/' || c.is_whitespace()).filter(|p| !p.is_empty()).collect();
        if parts.len() < 3 { return None; }
        let h = css::parse_number(parts[0].trim_end_matches("deg"))? / 100;
        let s = css::parse_number(parts[1].trim_end_matches('%'))? / 100;
        let l = css::parse_number(parts[2].trim_end_matches('%'))? / 100;
        let alpha = parts.get(3).and_then(|a| if let Some(p) = a.strip_suffix('%') { css::parse_number(p).map(|n| n * 255 / 10000) } else { css::parse_number(a).map(|n| n * 255 / 100) }).unwrap_or(255).clamp(0, 255) as u32;
        let (r, g, b) = hsl(h.rem_euclid(360), s.clamp(0, 100), l.clamp(0, 100));
        return Some(alpha << 24 | r << 16 | g << 8 | b);
    }
    Some(match v {
        "transparent" => 0,
        "currentcolor" => current,
        _ => 0xFF00_0000 | named_color(v)?,
    })
}

fn hsl(h: i32, s: i32, l: i32) -> (u32, u32, u32) {
    // Integer HSL to RGB, all in thousandths.
    let c = (1000 - (2 * l * 10 - 1000).abs()) * s / 100;
    let hp = h * 1000 / 60;
    let x = c * (1000 - ((hp % 2000) - 1000).abs()) / 1000;
    let (r, g, b) = match h / 60 { 0 => (c, x, 0), 1 => (x, c, 0), 2 => (0, c, x), 3 => (0, x, c), 4 => (x, 0, c), _ => (c, 0, x) };
    let m = l * 10 - c / 2;
    let to = |v: i32| (((v + m) * 255 + 500) / 1000).clamp(0, 255) as u32;
    (to(r), to(g), to(b))
}

fn named_color(v: &str) -> Option<u32> {
    Some(match v {
        "black" => 0x000000, "white" => 0xFFFFFF, "red" => 0xFF0000, "green" => 0x008000, "blue" => 0x0000FF,
        "yellow" => 0xFFFF00, "orange" => 0xFFA500, "purple" => 0x800080, "gray" | "grey" => 0x808080,
        "silver" => 0xC0C0C0, "maroon" => 0x800000, "olive" => 0x808000, "lime" => 0x00FF00, "aqua" | "cyan" => 0x00FFFF,
        "teal" => 0x008080, "navy" => 0x000080, "fuchsia" | "magenta" => 0xFF00FF, "pink" => 0xFFC0CB,
        "brown" => 0xA52A2A, "gold" => 0xFFD700, "indigo" => 0x4B0082, "violet" => 0xEE82EE, "coral" => 0xFF7F50,
        "salmon" => 0xFA8072, "tomato" => 0xFF6347, "crimson" => 0xDC143C, "khaki" => 0xF0E68C, "beige" => 0xF5F5DC,
        "ivory" => 0xFFFFF0, "lavender" => 0xE6E6FA, "plum" => 0xDDA0DD, "orchid" => 0xDA70D6, "tan" => 0xD2B48C,
        "chocolate" => 0xD2691E, "sienna" => 0xA0522D, "peru" => 0xCD853F, "wheat" => 0xF5DEB3, "linen" => 0xFAF0E6,
        "snow" => 0xFFFAFA, "honeydew" => 0xF0FFF0, "azure" => 0xF0FFFF, "aliceblue" => 0xF0F8FF, "ghostwhite" => 0xF8F8FF,
        "whitesmoke" => 0xF5F5F5, "gainsboro" => 0xDCDCDC, "lightgray" | "lightgrey" => 0xD3D3D3, "darkgray" | "darkgrey" => 0xA9A9A9,
        "dimgray" | "dimgrey" => 0x696969, "lightslategray" | "lightslategrey" => 0x778899, "slategray" | "slategrey" => 0x708090,
        "darkslategray" | "darkslategrey" => 0x2F4F4F, "darkred" => 0x8B0000, "darkgreen" => 0x006400, "darkblue" => 0x00008B,
        "darkorange" => 0xFF8C00, "darkviolet" => 0x9400D3, "darkcyan" => 0x008B8B, "darkmagenta" => 0x8B008B,
        "lightblue" => 0xADD8E6, "lightgreen" => 0x90EE90, "lightyellow" => 0xFFFFE0, "lightpink" => 0xFFB6C1,
        "lightcyan" => 0xE0FFFF, "skyblue" => 0x87CEEB, "steelblue" => 0x4682B4, "royalblue" => 0x4169E1,
        "dodgerblue" => 0x1E90FF, "deepskyblue" => 0x00BFFF, "cornflowerblue" => 0x6495ED, "midnightblue" => 0x191970,
        "slateblue" => 0x6A5ACD, "mediumblue" => 0x0000CD, "cadetblue" => 0x5F9EA0, "powderblue" => 0xB0E0E6,
        "forestgreen" => 0x228B22, "seagreen" => 0x2E8B57, "limegreen" => 0x32CD32, "springgreen" => 0x00FF7F,
        "olivedrab" => 0x6B8E23, "yellowgreen" => 0x9ACD32, "lawngreen" => 0x7CFC00, "mediumseagreen" => 0x3CB371,
        "turquoise" => 0x40E0D0, "aquamarine" => 0x7FFFD4, "firebrick" => 0xB22222, "indianred" => 0xCD5C5C,
        "hotpink" => 0xFF69B4, "deeppink" => 0xFF1493, "orangered" => 0xFF4500, "goldenrod" => 0xDAA520,
        "darkgoldenrod" => 0xB8860B, "saddlebrown" => 0x8B4513, "rosybrown" => 0xBC8F8F, "mintcream" => 0xF5FFFA,
        "seashell" => 0xFFF5EE, "oldlace" => 0xFDF5E6, "floralwhite" => 0xFFFAF0, "cornsilk" => 0xFFF8DC,
        "lemonchiffon" => 0xFFFACD, "papayawhip" => 0xFFEFD5, "blanchedalmond" => 0xFFEBCD, "bisque" => 0xFFE4C4,
        "moccasin" => 0xFFE4B5, "navajowhite" => 0xFFDEAD, "peachpuff" => 0xFFDAB9, "mistyrose" => 0xFFE4E1,
        "lavenderblush" => 0xFFF0F5, "thistle" => 0xD8BFD8, "rebeccapurple" => 0x663399, "mediumpurple" => 0x9370DB,
        "blueviolet" => 0x8A2BE2, "darkorchid" => 0x9932CC, "darkslateblue" => 0x483D8B, "darkolivegreen" => 0x556B2F,
        "darkseagreen" => 0x8FBC8F, "darkkhaki" => 0xBDB76B, "darksalmon" => 0xE9967A, "lightsalmon" => 0xFFA07A,
        "lightcoral" => 0xF08080, "palegreen" => 0x98FB98, "paleturquoise" => 0xAFEEEE, "palevioletred" => 0xDB7093,
        "palegoldenrod" => 0xEEE8AA, "lightsteelblue" => 0xB0C4DE, "lightseagreen" => 0x20B2AA, "darkturquoise" => 0x00CED1,
        "mediumturquoise" => 0x48D1CC, "mediumaquamarine" => 0x66CDAA, "mediumspringgreen" => 0x00FA9A, "chartreuse" => 0x7FFF00,
        "greenyellow" => 0xADFF2F, "burlywood" => 0xDEB887, "sandybrown" => 0xF4A460, "lightgoldenrodyellow" => 0xFAFAD2,
        "mediumorchid" => 0xBA55D3, "mediumvioletred" => 0xC71585, "mediumslateblue" => 0x7B68EE,
        _ => return None,
    })
}

/// The `<style>` sheets of a document, in document order.
pub fn page_css(dom: &Dom) -> Vec<String> {
    let mut out = Vec::new();
    for id in 0..dom.nodes.len() {
        if dom.tag(id) == Some("style") {
            let media = dom.attr(id, "media").unwrap_or("");
            let _ = media;
            out.push(dom.text_content(id));
        }
    }
    out
}
