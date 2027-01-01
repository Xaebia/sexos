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
        match self {
            Len::Auto => None,
            Len::Px(p) => Some(p),
            Len::Pct(p) => Some((base as i64 * p as i64 / 10000).clamp(i32::MIN as i64, i32::MAX as i64) as i32),
            Len::Mix(px, p) => {
                let pct = (base as i64 * p as i64 / 10000).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                Some(px.saturating_add(pct))
            }
        }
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
        Style {
            display: Display::Inline,
            color: parent.color,
            background: 0,
            font_size: parent.font_size,
            bold: parent.bold,
            italic: parent.italic,
            mono: parent.mono,
            line_height: parent.line_height,
            align: parent.align,
            white_space: parent.white_space,
            pixelated_images: parent.pixelated_images,
            underline: parent.underline,
            strike: parent.strike,
            transform: parent.transform,
            list_style: parent.list_style,
            hidden: parent.hidden,
            pointer_events: parent.pointer_events,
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
            border_collapse: parent.border_collapse,
            border_spacing: parent.border_spacing,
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
            letter_spacing: parent.letter_spacing,
            vars: alloc::rc::Rc::clone(&parent.vars),
            opacity: 255,
            animation: None,
            transitions: Vec::new(),
            transition_lists: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            shadow: None,
            translate: None,
            linear: None,
            origin: (Len::Pct(5000), Len::Pct(5000)),
            family: parent.family,
            vertical_super: 0,
        }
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
    gid: u32,
    /// `@layer` rank of the rule among all page layers (`u32::MAX` = unlayered).
    layer: u32,
}

impl Applied {
    /// Normal cascade order: origin, then `@layer` (unlayered last), then specificity and order.
    #[inline]
    fn normal_order(&self) -> (u64, u32, u64, u32) { (self.key >> 62, self.layer, self.key, self.gid) }
    /// `!important` order (CSS Cascade 5): author before user agent, layers reversed
    /// (unlayered first), then specificity and order. Later entries win.
    #[inline]
    fn important_order(&self) -> (bool, u32, u64, u32) { (self.key >> 62 == 0, u32::MAX - self.layer, self.key, self.gid) }
}

const FLAG_TRIVIAL: u8 = 1 << 0;
const FLAG_CUSTOM_PROP: u8 = 1 << 1;
const FLAG_VAR_REF: u8 = 1 << 2;
const FLAG_FONT_SIZE: u8 = 1 << 3;
const FLAG_BG_CLIP: u8 = 1 << 4;
const FLAG_IMPORTANT: u8 = 1 << 5;
/// The rule sits inside `@container`: it applies only where its queries hold.
const FLAG_CONTAINER: u8 = 1 << 6;

#[derive(Clone, Copy)]
struct RuleMeta {
    /// Precomputed cascade sort key: `(origin << 62) | (specificity << 32) | (si << 24)`.
    sort_key: u64,
    /// Scoped shadow/document root (`usize::MAX` for unscoped sheets).
    scope: usize,
    /// Global rule index across all sheets in `CascadeIndex`.
    gid: u32,
    /// `@layer` rank among all the page's layers (`u32::MAX` = unlayered).
    layer: u32,
    si: u16,
    xi: u16,
    ri: u32,
    /// 0 = element, 1 = ::before, 2 = ::after.
    bucket: u8,
    /// Bitmask of `FLAG_*` precomputed once at index time.
    flags: u8,
}

#[derive(Clone, Copy)]
struct RuleEntry {
    bloom: [u64; 2],
    meta: RuleMeta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum LenUnit {
    Auto = 0,
    Px = 1,
    /// Exact integer CSS pixels (`val` already divided by 100): zero mul/div at 100% zoom.
    PxInt = 2,
    Pt = 3,
    Pc = 4,
    In = 5,
    Cm = 6,
    Mm = 7,
    Em = 8,
    Rem = 9,
    ExCh = 10,
    Vw = 11,
    Vh = 12,
    Vmin = 13,
    Vmax = 14,
    Pct = 15,
}

impl LenUnit {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Auto,
            1 => Self::Px,
            2 => Self::PxInt,
            3 => Self::Pt,
            4 => Self::Pc,
            5 => Self::In,
            6 => Self::Cm,
            7 => Self::Mm,
            8 => Self::Em,
            9 => Self::Rem,
            10 => Self::ExCh,
            11 => Self::Vw,
            12 => Self::Vh,
            13 => Self::Vmin,
            14 => Self::Vmax,
            _ => Self::Pct,
        }
    }
}

/// Zoom- and context-deferred length literal (`Copy`, 8 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawLen {
    val: i32,
    unit: LenUnit,
}

impl RawLen {
    const AUTO: Self = Self { val: 0, unit: LenUnit::Auto };
    const ZERO_PX: Self = Self { val: 0, unit: LenUnit::PxInt };
}

/// Color literal deferred only for `currentcolor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawColor {
    Fixed(u32),
    CurrentColor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawFontSize {
    KeywordPx(u8),
    Smaller,
    Larger,
    Len(RawLen),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawBorderWidth {
    val: i32,
    /// `u8::MAX` => literal pixel count `val` (`thin`=1, `medium`=3, `thick`=5);
    /// otherwise a `LenUnit` discriminant (never `Auto` or `Pct`).
    tag: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum InheritProp {
    Color,
    PointerEvents,
    Visibility,
    Background,
    FontSize,
    FontWeight,
    FontFamily,
    Display,
    Width,
    TextAlign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum SingleLenTarget {
    Width,
    Height,
    MinWidth,
    MaxWidth,
    MinHeight,
    FlexBasis,
    InsetTop,
    InsetRight,
    InsetBottom,
    InsetLeft,
    MarginTop,
    MarginRight,
    MarginBottom,
    MarginLeft,
    PaddingTop,
    PaddingRight,
    PaddingBottom,
    PaddingLeft,
    BorderRadius,
    RowGap,
    LetterSpacing,
    BorderSpacing,
}

/// Pre-parsed CSS declaration stored flat in [`CascadeIndex`], eliminating per-element
/// string lowercasing, property-name hashing, color/length parsing, and `words()` allocation
/// while deferring zoom, `em`/`rem`/`vw`/`vh`, and `currentcolor` resolution to apply time.
#[derive(Clone, Copy, Debug)]
enum ParsedDecl {
    /// Unknown or statically no-op declaration (e.g. `cursor: pointer`).
    Noop,
    /// Custom property `--name: value`.
    CustomProp,
    /// Declaration value contains `var(`.
    Var,
    /// Fallback to `apply_name_val` using the original `Declaration`.
    Raw,
    /// `font` shorthand or `font-size` with `calc()`/`min()`/`max()`/`clamp()` (needs font pass).
    FontRaw,
    /// `<prop>: inherit` for properties handled by `inherit_one`.
    Inherit(InheritProp),

    Display(Display, bool),
    Color(RawColor),
    BgColor(RawColor),
    BgClipText(bool),

    FontSize(RawFontSize),
    FontWeight(bool),
    FontStyle(bool),
    FontFamily { mono: bool },
    LineHeightNormal,
    LineHeightFactor(i32),
    LineHeightLen(RawLen),

    TextAlign(Align),
    PixelatedImages(bool),
    WhiteSpace(WhiteSpace),
    TextDecoration(u8),
    TextTransform(Transform),
    ListStyle(ListStyle),
    PointerEvents(u8),
    Visibility(u8),

    Margin4 { vals: [i32; 4], units: [LenUnit; 4] },
    Padding4 { vals: [i32; 4], units: [LenUnit; 4] },
    Inset4 { vals: [i32; 4], units: [LenUnit; 4] },
    BoxAxis { is_padding: bool, block: bool, a: RawLen, b: RawLen },
    SingleLen { target: SingleLenTarget, len: RawLen },

    /// target: 0..=3 = side, 4 = all 4 sides, 5 = block (TOP+BOTTOM), 6 = inline (LEFT+RIGHT).
    Border { target: u8, visible: bool, width: RawBorderWidth, color: RawColor },
    BorderClear,
    BorderWidth4 { vals: [i32; 4], tags: [u8; 4] },
    BorderColor4 { colors: [u32; 4], current_mask: u8 },
    BorderWidthSide { side: u8, width: RawBorderWidth },
    BorderColorSide { side: u8, color: RawColor },

    Position(Position),
    ZIndex(Option<i32>),
    Clear(u8),
    OverflowClip(bool),
    Float(Float),
    FlexDirection { column: bool, reverse: bool },
    FlexWrap { wrap: bool, reverse: bool },
    FlexFlow { column: bool, reverse: bool, wrap: bool, wrap_reverse: bool },
    FlexGrow(i32),
    FlexShrink(i32),
    FlexOrder(i32),
    Flex { grow: i32, shrink: i32, basis: RawLen },
    BorderCollapse(bool),
    Justify(Justify),
    AlignItems(crate::flexbox_layout::AlignItems),
    AlignSelf(crate::flexbox_layout::AlignSelf),
    AlignContent(crate::flexbox_layout::AlignContent),
    ContainerType(crate::container_queries::ContainerType),
    GridAutoFlow(crate::grid::AutoFlow),
    GridColumn(GridPlace),
    GridRow(GridPlace),
    GridLine { is_row: bool, is_start: bool, is_span: bool, val: i32 },
    TransformNone,
    Translate2 { x: RawLen, y: RawLen, clear_linear: bool },
    Gap { set_row: bool, row: RawLen, col: RawLen },
    Opacity(u8),
    BoxSizingBorder(bool),
    VerticalSuper(i8),
}

const _: () = assert!(core::mem::size_of::<ParsedDecl>() <= 24);

#[derive(Clone, Copy)]
struct BucketSlot {
    hash: u64,
    str_off: u32,
    str_len: u32,
    ent_start: u32,
    unscoped_len: u32,
    light_len: u32,
    total_len: u32,
}

impl BucketSlot {
    const EMPTY: Self = Self { hash: 0, str_off: 0, str_len: 0, ent_start: 0, unscoped_len: 0, light_len: 0, total_len: 0 };
}

/// `#![no_std]` flat CSR open-addressed FNV-1a hash table mapping `&str` -> partitioned
/// SoA `(blooms, metas)` ranges (`unscoped`, `doc_scoped`, `shadow_scoped`).
/// Keeping `blooms` packed at 16 B/entry (4 per cache line) avoids pulling cold metadata
/// on the ~98% of rules rejected by the ancestor bloom filter.
struct FlatBucketMap {
    strings: String,
    blooms: Vec<[u64; 2]>,
    metas: Vec<RuleMeta>,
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

#[inline]
fn fnv1a_pair_nonzero(a: &str, b: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in a.as_bytes() {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = (h ^ 0u64).wrapping_mul(0x0000_0100_0000_01b3);
    for &x in b.as_bytes() {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

impl FlatBucketMap {
    fn empty() -> Self {
        Self { strings: String::new(), blooms: Vec::new(), metas: Vec::new(), slots: Vec::new(), mask: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool { self.metas.is_empty() }

    #[inline]
    fn get_slot(&self, key: &str) -> Option<(usize, usize, usize, usize)> {
        if self.slots.is_empty() { return None; }
        let h = fnv1a_nonzero(key);
        let kb = key.as_bytes();
        let sb = self.strings.as_bytes();
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s.hash == 0 { return None; }
            if s.hash == h && s.str_len as usize == kb.len() {
                let off = s.str_off as usize;
                if &sb[off..off + kb.len()] == kb {
                    let es = s.ent_start as usize;
                    return Some((
                        es,
                        es + s.unscoped_len as usize,
                        es + s.light_len as usize,
                        es + s.total_len as usize,
                    ));
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get_slot_pair(&self, a: &str, b: &str) -> Option<(usize, usize, usize, usize)> {
        if self.slots.is_empty() { return None; }
        let h = fnv1a_pair_nonzero(a, b);
        let ab = a.as_bytes();
        let bb = b.as_bytes();
        let total = ab.len() + 1 + bb.len();
        let sb = self.strings.as_bytes();
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s.hash == 0 { return None; }
            if s.hash == h && s.str_len as usize == total {
                let off = s.str_off as usize;
                if &sb[off..off + ab.len()] == ab
                    && sb[off + ab.len()] == 0
                    && &sb[off + ab.len() + 1..off + total] == bb
                {
                    let es = s.ent_start as usize;
                    return Some((
                        es,
                        es + s.unscoped_len as usize,
                        es + s.light_len as usize,
                        es + s.total_len as usize,
                    ));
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

    fn insert_pair(&mut self, a: &str, b: &str, entry: RuleEntry) {
        if (self.used + 1) * 2 > self.slots.len() { self.grow(); }
        let h = fnv1a_pair_nonzero(a, b);
        let ab = a.as_bytes();
        let bb = b.as_bytes();
        let total = ab.len() + 1 + bb.len();
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        let node_idx = self.nodes.len() as u32;
        self.nodes.push((entry, u32::MAX));
        loop {
            let s = self.slots[idx];
            if s.hash == 0 {
                let str_off = self.strings.len() as u32;
                self.strings.push_str(a);
                self.strings.push('\0');
                self.strings.push_str(b);
                self.slots[idx] = BuilderSlot {
                    hash: h,
                    str_off,
                    str_len: total as u32,
                    head: node_idx,
                    tail: node_idx,
                    count: 1,
                };
                self.used += 1;
                return;
            }
            if s.hash == h && s.str_len as usize == total {
                let off = s.str_off as usize;
                let sb = self.strings.as_bytes();
                if &sb[off..off + ab.len()] == ab
                    && sb[off + ab.len()] == 0
                    && &sb[off + ab.len() + 1..off + total] == bb
                {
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
        let mut blooms = Vec::with_capacity(self.nodes.len());
        let mut metas = Vec::with_capacity(self.nodes.len());
        let mut out_slots = alloc::vec![BucketSlot::EMPTY; self.slots.len()];
        let mask = self.slots.len() - 1;
        for (i, s) in self.slots.into_iter().enumerate() {
            if s.hash == 0 { continue; }
            let ent_start = metas.len() as u32;
            // Partition into [unscoped | doc_scoped (Dom::ROOT) | shadow_scoped] so
            // light-DOM walks scan zero shadow-scoped rules and skip scope checks.
            let mut cur = s.head;
            while cur != u32::MAX {
                let (e, next) = self.nodes[cur as usize];
                if e.meta.scope == usize::MAX {
                    blooms.push(e.bloom);
                    metas.push(e.meta);
                }
                cur = next;
            }
            let unscoped_len = metas.len() as u32 - ent_start;
            cur = s.head;
            while cur != u32::MAX {
                let (e, next) = self.nodes[cur as usize];
                if e.meta.scope == Dom::ROOT {
                    blooms.push(e.bloom);
                    metas.push(e.meta);
                }
                cur = next;
            }
            let light_len = metas.len() as u32 - ent_start;
            if light_len < s.count {
                cur = s.head;
                while cur != u32::MAX {
                    let (e, next) = self.nodes[cur as usize];
                    if e.meta.scope != usize::MAX && e.meta.scope != Dom::ROOT {
                        blooms.push(e.bloom);
                        metas.push(e.meta);
                    }
                    cur = next;
                }
            }
            out_slots[i] = BucketSlot {
                hash: s.hash,
                str_off: s.str_off,
                str_len: s.str_len,
                ent_start,
                unscoped_len,
                light_len,
                total_len: s.count,
            };
        }
        FlatBucketMap { strings: self.strings, blooms, metas, slots: out_slots, mask }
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
    by_attr_eq: FlatBucketMap,
    by_attr_has_id: bool,
    by_attr_has_class: bool,
    by_attr_has_style: bool,
    /// 128-bit bloom filter of attribute names indexed in `by_attr`/`by_attr_eq` so
    /// non-indexed attributes (e.g. `href`, `src`, `alt`, `data-*`) skip bucket probes in O(1).
    by_attr_name_bloom: [u64; 2],
    /// 128-bit bloom filter of every attribute name referenced in ANY selector's `attrs`.
    selector_attrs_bloom: [u64; 2],
    /// 128-bit bloom filter of every `#id` referenced in ANY selector compound.
    selector_ids_bloom: [u64; 2],
    /// Subject-key bloom filter of selectors whose match on the subject depends on
    /// sibling position, `:empty`, `:has`, `:scope`, or shadow scoping.
    unshareable_key_bloom: [u64; 2],
    unshareable_subject_catchall: bool,
    universal_blooms: Vec<[u64; 2]>,
    universal_metas: Vec<RuleMeta>,
    parsed_decls: Vec<ParsedDecl>,
    decl_important: Vec<u8>,
    rule_decl_offsets: Vec<u32>,
    rule_sheet_idx: Vec<(u16, u32)>,
    rule_flags: Vec<u8>,
    pub(crate) has_transitions: bool,
    /// Some rule sits inside `@container` (styling then needs each element's container).
    pub(crate) has_container_queries: bool,
    pub(crate) pseudo_flags: css::PseudoStateFlags,
    pub(crate) has_non_inherited_inherit: bool,
    /// Subject-key bloom filters for `:hover` and `:focus`/`:focus-within` rules so
    /// subject-only incremental restyle skips ancestor chain nodes that cannot match
    /// any `:hover`/`:focus` rule (zero false negatives; disabled when `*_catchall` is set).
    hover_key_bloom: [u64; 2],
    hover_subject_catchall: bool,
    focus_key_bloom: [u64; 2],
    focus_subject_catchall: bool,
}

fn compound_is_unshareable(c: &css::Compound) -> bool {
    use css::Pseudo;
    for p in &c.pseudo {
        match p {
            Pseudo::FirstChild
            | Pseudo::LastChild
            | Pseudo::OnlyChild
            | Pseudo::Empty
            | Pseudo::NthChild(..)
            | Pseudo::NthLastChild(..)
            | Pseudo::FirstOfType
            | Pseudo::LastOfType
            | Pseudo::OnlyOfType
            | Pseudo::Scope
            | Pseudo::Has(_)
            | Pseudo::Host(_)
            | Pseudo::HostContext(_)
            | Pseudo::Slotted(_) => return true,
            Pseudo::Not(inner) | Pseudo::Is(inner) | Pseudo::Where(inner) => {
                if inner.iter().any(selector_is_unshareable) {
                    return true;
                }
            }
            Pseudo::Link
            | Pseudo::Root
            | Pseudo::Hover
            | Pseudo::Focus
            | Pseudo::FocusWithin
            | Pseudo::Checked
            | Pseudo::Disabled
            | Pseudo::Enabled => {}
        }
    }
    false
}

fn selector_is_unshareable(sel: &css::Selector) -> bool {
    if sel.links.last().is_some_and(|c| matches!(c, css::Combinator::Next | css::Combinator::Subsequent)) {
        return true;
    }
    sel.parts.last().is_some_and(compound_is_unshareable)
}

fn collect_selector_tokens(sel: &css::Selector, attrs_bloom: &mut [u64; 2], ids_bloom: &mut [u64; 2]) {
    use css::Pseudo;
    for part in &sel.parts {
        if let Some(id) = &part.id {
            css::bloom_add(ids_bloom, b'#', id);
        }
        for (aname, _) in &part.attrs {
            css::bloom_add(attrs_bloom, b'a', aname);
        }
        for p in &part.pseudo {
            match p {
                Pseudo::Not(inner)
                | Pseudo::Is(inner)
                | Pseudo::Where(inner)
                | Pseudo::HostContext(inner)
                | Pseudo::Slotted(inner) => {
                    for s in inner { collect_selector_tokens(s, attrs_bloom, ids_bloom); }
                }
                Pseudo::Host(Some(inner)) => {
                    for s in inner { collect_selector_tokens(s, attrs_bloom, ids_bloom); }
                }
                Pseudo::Has(inner) => {
                    for (_, s) in inner { collect_selector_tokens(s, attrs_bloom, ids_bloom); }
                }
                _ => {}
            }
        }
    }
}

impl CascadeIndex {
    #[inline]
    fn unshareable_subject_may_match(&self, tag: &str, attrs: &[(String, String)]) -> bool {
        if self.unshareable_subject_catchall {
            return true;
        }
        let bloom = self.unshareable_key_bloom;
        if bloom == [0, 0] {
            return false;
        }
        if css::bloom_contains(bloom, b't', tag) {
            return true;
        }
        let mut seen_id = false;
        let mut seen_class = false;
        for (n, v) in attrs {
            if !seen_id && n == "id" {
                seen_id = true;
                if css::bloom_contains(bloom, b'#', v) {
                    return true;
                }
            } else if !seen_class && n == "class" {
                seen_class = true;
                for cls in v.split_ascii_whitespace() {
                    if css::bloom_contains(bloom, b'.', cls) {
                        return true;
                    }
                }
            }
        }
        false
    }
    #[inline]
    pub(crate) fn pseudo_subject_may_match(
        &self,
        is_focus: bool,
        tag: &str,
        attrs: &[(String, String)],
    ) -> bool {
        let (catchall, bloom) = if is_focus {
            (self.focus_subject_catchall, self.focus_key_bloom)
        } else {
            (self.hover_subject_catchall, self.hover_key_bloom)
        };
        if catchall {
            return true;
        }
        if css::bloom_contains(bloom, b't', tag) {
            return true;
        }
        let mut seen_id = false;
        let mut seen_class = false;
        for (n, v) in attrs {
            if !seen_id && n == "id" {
                seen_id = true;
                if css::bloom_contains(bloom, b'#', v) {
                    return true;
                }
            } else if !seen_class && n == "class" {
                seen_class = true;
                for cls in v.split_ascii_whitespace() {
                    if css::bloom_contains(bloom, b'.', cls) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn build(sheets: &[&Sheet]) -> Self {
        let mut by_id = FlatBucketMapBuilder::new();
        let mut by_class = FlatBucketMapBuilder::new();
        let mut by_tag = FlatBucketMapBuilder::new();
        let mut by_attr = FlatBucketMapBuilder::new();
        let mut by_attr_eq = FlatBucketMapBuilder::new();
        let mut by_attr_has_id = false;
        let mut by_attr_has_class = false;
        let mut by_attr_has_style = false;
        let mut by_attr_name_bloom = [0u64; 2];
        let mut selector_attrs_bloom = [0u64; 2];
        let mut selector_ids_bloom = [0u64; 2];
        let mut unshareable_key_bloom = [0u64; 2];
        let mut unshareable_subject_catchall = false;
        let mut universal_blooms = Vec::new();
        let mut universal_metas = Vec::new();
        let mut has_multi_class = false;
        let mut has_transitions = false;
        let mut total_rules = 0usize;
        let mut total_decls = 0usize;

        for sheet in sheets {
            total_rules += sheet.rules.len();
            for rule in &sheet.rules {
                total_decls += rule.declarations.len();
                if !has_transitions && rule.declarations.iter().any(|d| d.name.starts_with("transition")) {
                    has_transitions = true;
                }
                if !has_multi_class {
                    for sel in &rule.selectors {
                        let Some(last) = sel.parts.last() else { continue };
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
                        let Some(last) = sel.parts.last() else { continue };
                        if last.id.is_none() && !last.classes.is_empty() && !sel.parts.iter().any(|p| p.never) {
                            for cls in &last.classes { class_freq.bump(cls); }
                        }
                    }
                }
            }
        }

        let mut parsed_decls = Vec::with_capacity(total_decls);
        let mut decl_important = Vec::with_capacity(total_decls);
        let mut rule_decl_offsets = Vec::with_capacity(total_rules + 1);
        let mut rule_sheet_idx = Vec::with_capacity(total_rules);
        let mut rule_flags_vec = Vec::with_capacity(total_rules);
        let mut pseudo_flags = css::PseudoStateFlags::default();
        let mut has_non_inherited_inherit = false;
        let mut hover_key_bloom = [0u64; 2];
        let mut hover_subject_catchall = false;
        let mut focus_key_bloom = [0u64; 2];
        let mut focus_subject_catchall = false;
        let mut lower_buf = String::new();
        let mut has_container_queries = false;
        let ranks = layer_ranks(sheets);

        for (si, sheet) in sheets.iter().enumerate() {
            let scope = sheet.scope.unwrap_or(usize::MAX);
            let origin = if si == 0 { 0u64 } else { 1 };
            for (ri, rule) in sheet.rules.iter().enumerate() {
                let gid = rule_sheet_idx.len() as u32;
                rule_decl_offsets.push(parsed_decls.len() as u32);
                rule_sheet_idx.push((si as u16, ri as u32));
                let mut rule_flags = 0u8;
                for d in &rule.declarations {
                    if d.important { rule_flags |= FLAG_IMPORTANT; }
                    if d.name.starts_with("--") { rule_flags |= FLAG_CUSTOM_PROP; }
                    else if d.name == "font-size" || d.name == "font" { rule_flags |= FLAG_FONT_SIZE; }
                    else if d.name == "background-clip" || d.name == "-webkit-background-clip" { rule_flags |= FLAG_BG_CLIP; }
                    if d.value.contains("var(") { rule_flags |= FLAG_VAR_REF; }
                    let pd = parse_decl(d, &mut lower_buf);
                    if !has_non_inherited_inherit {
                        if matches!(pd, ParsedDecl::Inherit(InheritProp::Background | InheritProp::Display | InheritProp::Width))
                            || (matches!(pd, ParsedDecl::Var) && matches!(d.name.as_str(), "background" | "background-color" | "display" | "width"))
                        {
                            has_non_inherited_inherit = true;
                        }
                    }
                    parsed_decls.push(pd);
                    decl_important.push(d.important as u8);
                }
                if !rule.container_queries.is_empty() {
                    rule_flags |= FLAG_CONTAINER;
                    has_container_queries = true;
                }
                rule_flags_vec.push(rule_flags);
                let layer = rule.layer
                    .and_then(|lid| ranks[si].get(lid.0).copied())
                    .map_or(u32::MAX, |r| r.min(u32::MAX as usize - 1) as u32);

                for (xi, sel) in rule.selectors.iter().enumerate() {
                    // Dead selector: any compound with `never` can never match.
                    if sel.parts.iter().any(|p| p.never) { continue; }
                    let Some(last) = sel.parts.last() else { continue };
                    collect_selector_tokens(sel, &mut selector_attrs_bloom, &mut selector_ids_bloom);
                    let sel_unshareable = selector_is_unshareable(sel);
                    let mut sel_pf = css::PseudoStateFlags::default();
                    css::collect_selector_pseudo_flags(sel, &mut sel_pf);
                    pseudo_flags.has_hover |= sel_pf.has_hover;
                    pseudo_flags.has_focus |= sel_pf.has_focus;
                    pseudo_flags.hover_left_descendant |= sel_pf.hover_left_descendant;
                    pseudo_flags.hover_sibling_or_has |= sel_pf.hover_sibling_or_has;
                    pseudo_flags.focus_left_descendant |= sel_pf.focus_left_descendant;
                    pseudo_flags.focus_sibling_or_has |= sel_pf.focus_sibling_or_has;

                    let bucket = last.generated.map_or(0, |pseudo| pseudo as u8);
                    let sort_key = (origin << 62) | ((sel.specificity as u64) << 32) | ((si as u64) << 24);
                    let single_clean = sel.parts.len() == 1 && last.pseudo.is_empty();
                    let base = RuleEntry {
                        bloom: sel.ancestor_bloom,
                        meta: RuleMeta {
                            sort_key,
                            scope,
                            gid,
                            layer,
                            si: si as u16,
                            xi: xi as u16,
                            ri: ri as u32,
                            bucket,
                            flags: rule_flags,
                        },
                    };
                    if let Some(id) = &last.id {
                        let mut e = base;
                        if single_clean && last.tag.is_none() && last.classes.is_empty() && last.attrs.is_empty() {
                            e.meta.flags |= FLAG_TRIVIAL;
                        }
                        if sel_pf.has_hover { css::bloom_add(&mut hover_key_bloom, b'#', id); }
                        if sel_pf.has_focus { css::bloom_add(&mut focus_key_bloom, b'#', id); }
                        if sel_unshareable { css::bloom_add(&mut unshareable_key_bloom, b'#', id); }
                        by_id.insert(id, e);
                    } else if !last.classes.is_empty() {
                        let mut e = base;
                        if single_clean && last.tag.is_none() && last.classes.len() == 1 && last.attrs.is_empty() {
                            e.meta.flags |= FLAG_TRIVIAL;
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
                        if sel_pf.has_hover { css::bloom_add(&mut hover_key_bloom, b'.', chosen); }
                        if sel_pf.has_focus { css::bloom_add(&mut focus_key_bloom, b'.', chosen); }
                        if sel_unshareable { css::bloom_add(&mut unshareable_key_bloom, b'.', chosen); }
                        by_class.insert(chosen, e);
                    } else if let Some(tag) = &last.tag {
                        let mut e = base;
                        if single_clean && last.attrs.is_empty() { e.meta.flags |= FLAG_TRIVIAL; }
                        if sel_pf.has_hover { css::bloom_add(&mut hover_key_bloom, b't', tag); }
                        if sel_pf.has_focus { css::bloom_add(&mut focus_key_bloom, b't', tag); }
                        if sel_unshareable { css::bloom_add(&mut unshareable_key_bloom, b't', tag); }
                        by_tag.insert(tag, e);
                    } else if !last.attrs.is_empty() {
                        let mut e = base;
                        if sel_pf.has_hover { hover_subject_catchall = true; }
                        if sel_pf.has_focus { focus_subject_catchall = true; }
                        if sel_unshareable { unshareable_subject_catchall = true; }
                        let chosen = last.attrs.iter()
                            .find(|(n, _)| !matches!(n.as_str(), "class" | "id" | "type" | "href" | "style"))
                            .unwrap_or(&last.attrs[0]);
                        css::bloom_add(&mut by_attr_name_bloom, b'a', chosen.0.as_str());
                        match chosen.0.as_str() {
                            "id" => by_attr_has_id = true,
                            "class" => by_attr_has_class = true,
                            "style" => by_attr_has_style = true,
                            _ => {}
                        }
                        if let css::AttrOp::Equals(val) = &chosen.1 {
                            if single_clean && last.attrs.len() == 1 {
                                e.meta.flags |= FLAG_TRIVIAL;
                            }
                            by_attr_eq.insert_pair(chosen.0.as_str(), val.as_str(), e);
                        } else {
                            if single_clean && last.attrs.len() == 1 && matches!(chosen.1, css::AttrOp::Exists) {
                                e.meta.flags |= FLAG_TRIVIAL;
                            }
                            by_attr.insert(chosen.0.as_str(), e);
                        }
                    } else {
                        let mut e = base;
                        if sel_pf.has_hover { hover_subject_catchall = true; }
                        if sel_pf.has_focus { focus_subject_catchall = true; }
                        if sel_unshareable { unshareable_subject_catchall = true; }
                        if single_clean { e.meta.flags |= FLAG_TRIVIAL; }
                        universal_blooms.push(e.bloom);
                        universal_metas.push(e.meta);
                    }
                }
            }
        }
        rule_decl_offsets.push(parsed_decls.len() as u32);

        CascadeIndex {
            by_id: by_id.finish(),
            by_class: by_class.finish(),
            by_tag: by_tag.finish(),
            by_attr: by_attr.finish(),
            by_attr_eq: by_attr_eq.finish(),
            by_attr_has_id,
            by_attr_has_class,
            by_attr_has_style,
            by_attr_name_bloom,
            selector_attrs_bloom,
            selector_ids_bloom,
            unshareable_key_bloom,
            unshareable_subject_catchall,
            universal_blooms,
            universal_metas,
            parsed_decls,
            decl_important,
            rule_decl_offsets,
            rule_sheet_idx,
            rule_flags: rule_flags_vec,
            has_transitions,
            has_container_queries,
            pseudo_flags,
            has_non_inherited_inherit,
            hover_key_bloom,
            hover_subject_catchall,
            focus_key_bloom,
            focus_subject_catchall,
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

const SHARE_CACHE_SLOTS: usize = 128;
const SHARE_CACHE_MASK: usize = SHARE_CACHE_SLOTS - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ParentStyleKey {
    color: u32,
    background: u32,
    font_size: i32,
    line_height: i32,
    letter_spacing: i32,
    border_spacing: Option<i32>,
    family: u16,
    bits: u16,
    align: Align,
    white_space: WhiteSpace,
    transform: Transform,
    list_style: ListStyle,
    display: Display,
    width: Len,
}

impl ParentStyleKey {
    #[inline]
    fn from_style(p: &Style) -> Self {
        let bits = (p.bold as u16)
            | ((p.italic as u16) << 1)
            | ((p.mono as u16) << 2)
            | ((p.pixelated_images as u16) << 3)
            | ((p.underline as u16) << 4)
            | ((p.strike as u16) << 5)
            | ((p.hidden as u16) << 6)
            | ((p.pointer_events as u16) << 7)
            | ((p.border_collapse as u16) << 8);
        Self {
            color: p.color,
            background: p.background,
            font_size: p.font_size,
            line_height: p.line_height,
            letter_spacing: p.letter_spacing,
            border_spacing: p.border_spacing,
            family: p.family,
            bits,
            align: p.align,
            white_space: p.white_space,
            transform: p.transform,
            list_style: p.list_style,
            display: p.display,
            width: p.width,
        }
    }

    #[inline]
    fn hash(&self, vars_ptr: usize) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, ((self.color as u64) << 32) | (self.background as u64));
        mix(&mut h, ((self.font_size as u32 as u64) << 32) | (self.line_height as u32 as u64));
        mix(&mut h, ((self.letter_spacing as u32 as u64) << 32) | (self.border_spacing.unwrap_or(i32::MIN) as u32 as u64));
        mix(&mut h, ((self.family as u64) << 48)
            | ((self.bits as u64) << 32)
            | ((self.align as u64) << 24)
            | ((self.white_space as u64) << 16)
            | ((self.transform as u64) << 8)
            | (self.list_style as u64));
        mix(&mut h, (self.display as u64) ^ (vars_ptr as u64));
        let (wt, wa, wb) = match self.width {
            Len::Auto => (0u64, 0i32, 0i32),
            Len::Px(a) => (1, a, 0),
            Len::Pct(a) => (2, a, 0),
            Len::Mix(a, b) => (3, a, b),
        };
        mix(&mut h, (wt << 60) ^ ((wa as u32 as u64) << 32) ^ (wb as u32 as u64));
        h ^ (h >> 33)
    }
}

struct SiblingShareSlot {
    pass_gen: u64,
    hash: u64,
    index_ptr: usize,
    parent_node: NodeId,
    parent_ptr: usize,
    cq_ptr: usize,
    scope: usize,
    root_font: i32,
    viewport: (i32, i32),
    zoom: u32,
    node: NodeId,
    inline_non_inh: bool,
    style: Style,
}

struct RuleShareSlot {
    pass_gen: u64,
    hash: u64,
    index_ptr: usize,
    root_font: i32,
    viewport: (i32, i32),
    zoom: u32,
    parent_key: ParentStyleKey,
    parent_vars: alloc::rc::Rc<BTreeMap<String, String>>,
    matched_gids: Vec<u32>,
    imp_gids: Vec<u32>,
    style: Style,
}

#[inline]
fn attr_relevance(name: &str, val: &str, index: &CascadeIndex) -> u8 {
    match name {
        "class" | "style" | "checked" | "disabled" | "selected" | "hidden"
        | "bgcolor" | "width" | "height" | "align" | "color" | "size" | "face"
        | "text" | "border" | "type" | "nowrap" => 2,
        "id" => {
            if index.by_attr_has_id
                || css::bloom_contains(index.selector_attrs_bloom, b'a', "id")
                || css::bloom_contains(index.selector_ids_bloom, b'#', val)
            {
                2
            } else {
                0
            }
        }
        "href" => {
            if css::bloom_contains(index.selector_attrs_bloom, b'a', "href") { 2 } else { 1 }
        }
        _ => {
            if css::bloom_contains(index.selector_attrs_bloom, b'a', name) { 2 } else { 0 }
        }
    }
}

#[inline]
fn hash_sibling_elem(
    parent_node: NodeId,
    parent_ptr: usize,
    cq_ptr: usize,
    tag: &str,
    attrs: &[(String, String)],
    index: &CascadeIndex,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325
        ^ (parent_node as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (parent_ptr as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (cq_ptr as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    for &b in tag.as_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = (h ^ 0xFF).wrapping_mul(0x0000_0100_0000_01b3);
    for (n, v) in attrs {
        let rel = attr_relevance(n.as_str(), v.as_str(), index);
        if rel == 0 { continue; }
        for &b in n.as_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h = (h ^ rel as u64).wrapping_mul(0x0000_0100_0000_01b3);
        if rel == 2 {
            for &b in v.as_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h ^ (h >> 33)
}

#[inline]
fn same_relevant_attrs(
    a: &[(String, String)],
    b: &[(String, String)],
    index: &CascadeIndex,
) -> bool {
    let mut ia = 0usize;
    let mut ib = 0usize;
    loop {
        let next_a = loop {
            if ia >= a.len() { break None; }
            let (ref n, ref v) = a[ia];
            ia += 1;
            let rel = attr_relevance(n.as_str(), v.as_str(), index);
            if rel != 0 { break Some((n.as_str(), v.as_str(), rel)); }
        };
        let next_b = loop {
            if ib >= b.len() { break None; }
            let (ref n, ref v) = b[ib];
            ib += 1;
            let rel = attr_relevance(n.as_str(), v.as_str(), index);
            if rel != 0 { break Some((n.as_str(), v.as_str(), rel)); }
        };
        match (next_a, next_b) {
            (None, None) => return true,
            (Some((na, va, ra)), Some((nb, vb, rb))) => {
                if na != nb || ra != rb || (ra == 2 && va != vb) {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// `'static` reusable scratch buffers persisted across passes inside `Timeline`.
#[derive(Default)]
pub(crate) struct StyleScratchCore {
    found: [Vec<Applied>; 3],
    /// The `!important` rules of `found[0]`, in `!important` cascade order.
    imp: Vec<Applied>,
    lower_buf: String,
    var_buf: String,
    key_buf: String,
    /// Per-pass generation counter invalidating both style-sharing caches in O(1).
    share_gen: u64,
    /// Tier 1: sibling style-sharing cache (skips both selector matching and decl application).
    sibling_cache: Vec<Option<SiblingShareSlot>>,
    /// Tier 2: matched-rule-set style-sharing cache (works across siblings, cousins, and subtrees).
    rule_cache: Vec<Option<RuleShareSlot>>,
    /// Set whenever any styled element in the pass had an inline `background`,
    /// `background-color`, `display`, or `width` declaration using `inherit` or `var(`.
    pub(crate) saw_inline_non_inherited_inherit: bool,
}

/// Reusable per-pass scratch buffers to eliminate per-element `Vec`/`String` heap allocations.
pub(crate) struct StyleScratch<'a, 'c> {
    core: &'c mut StyleScratchCore,
    /// Generated `::before` (`[0]`) and `::after` (`[1]`) normal declarations.
    gen_normal: [Vec<&'a Declaration>; 2],
    /// Generated `::before` (`[0]`) and `::after` (`[1]`) `!important` declarations.
    gen_important: [Vec<&'a Declaration>; 2],
    seen_classes: Vec<&'a str>,
}

impl<'a, 'c> StyleScratch<'a, 'c> {
    #[inline]
    pub(crate) fn new(core: &'c mut StyleScratchCore) -> Self {
        core.share_gen = core.share_gen.wrapping_add(1);
        if core.share_gen == 0 {
            core.sibling_cache.clear();
            core.rule_cache.clear();
            core.share_gen = 1;
        }
        Self {
            core,
            gen_normal: [Vec::new(), Vec::new()],
            gen_important: [Vec::new(), Vec::new()],
            seen_classes: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn saw_inline_non_inherited_inherit(&self) -> bool {
        self.core.saw_inline_non_inherited_inherit
    }

    #[inline]
    fn clear(&mut self) {
        self.core.found[0].clear();
        if !self.core.found[1].is_empty() {
            self.core.found[1].clear();
            self.gen_normal[0].clear();
            self.gen_important[0].clear();
        }
        if !self.core.found[2].is_empty() {
            self.core.found[2].clear();
            self.gen_normal[1].clear();
            self.gen_important[1].clear();
        }
        if !self.seen_classes.is_empty() {
            self.seen_classes.clear();
        }
    }
}

enum CascadeSheets<'a> {
    Refs(Vec<&'a Sheet>),
    Rcs(&'a [alloc::rc::Rc<Sheet>]),
}

impl<'a> CascadeSheets<'a> {
    #[inline]
    fn get(&self, i: usize) -> &'a Sheet {
        match self {
            CascadeSheets::Refs(v) => v[i],
            CascadeSheets::Rcs(v) => &v[i],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            CascadeSheets::Refs(v) => v.len(),
            CascadeSheets::Rcs(v) => v.len(),
        }
    }
}

/// Every applicable declaration, ordered: user agent, then author (by `@layer`, specificity,
/// then order), then `!important` (with reversed `@layer` order), then the element's `style` attribute.
pub struct Cascade<'a> {
    sheets: CascadeSheets<'a>,
    index: CascadeIndexRef<'a>,
    /// The page's shadow trees (empty when it has none: author rules then take the
    /// bloom fast path).
    shadows: crate::shadow_dom::ShadowDom,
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
        Cascade {
            sheets: CascadeSheets::Refs(sheets),
            index: CascadeIndexRef::Owned(idx),
            shadows: crate::shadow_dom::ShadowDom::from_dom(dom),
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

    pub(crate) fn with_rc_index(sheets: &'a [alloc::rc::Rc<Sheet>], index: &'a CascadeIndex) -> Self {
        Cascade {
            sheets: CascadeSheets::Rcs(sheets),
            index: CascadeIndexRef::Shared(index),
            shadows: crate::shadow_dom::ShadowDom::new(),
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

    /// The page's shadow trees, for `:host`, `::slotted` and tree-scoped matching.
    pub(crate) fn with_shadows(mut self, dom: &Dom) -> Self {
        self.shadows = crate::shadow_dom::ShadowDom::from_dom(dom);
        self
    }

    /// The page has shadow trees (incremental restyle then defers to a full one).
    pub(crate) fn has_shadows(&self) -> bool { !self.shadows.is_empty() }

    /// Populates `scratch.core.found[0]` (and `gen_normal`/`gen_important` for `::before`/`::after`)
    /// in cascade order without allocating. Also returns `(elem_rule_flags, inline_style, has_pres_hint)`
    /// collected in the same single pass over `attrs`.
    fn collect_declarations<'d>(
        &self,
        dom: &'d Dom,
        node: NodeId,
        ancestor_bloom: Option<[u64; 2]>,
        scope_hint: Option<NodeId>,
        container_ctx: Option<&crate::container_queries::ContainerContext>,
        scratch: &mut StyleScratch<'a, '_>,
    ) -> (u8, Option<&'d str>, bool) where 'd: 'a {
        scratch.clear();
        let Kind::Element { tag, attrs } = &dom.nodes[node].kind else { return (0, None, false) };
        let index = self.index.get();
        let mut scope_cache = scope_hint;
        let has_bloom = ancestor_bloom.is_some();
        let bloom = ancestor_bloom.unwrap_or([0, 0]);
        let inv0 = !bloom[0];
        let inv1 = !bloom[1];
        let sheets = &self.sheets;
        let shadows = &self.shadows;
        // Shadow trees in the page: author rules then go through the scoped matcher
        // (`:host`, `::slotted`, tree-of-trees isolation) instead of the bloom fast path.
        let shadowed = !shadows.is_empty();
        let mut elem_flags = 0u8;

        let scan_range = |blooms: &[[u64; 2]], metas: &[RuleMeta], start: usize, end: usize, check_scope: Option<usize>, found: &mut [Vec<Applied>; 3], elem_flags: &mut u8| {
            for i in start..end {
                // Check packed 16-byte SoA bloom filter BEFORE pulling cold 32-byte `RuleMeta`.
                if !shadowed && has_bloom {
                    let b = blooms[i];
                    if ((b[0] & inv0) | (b[1] & inv1)) != 0 { continue; }
                }
                let m = metas[i];
                // Author rules in a page with shadow trees: the scoped matcher decides.
                let scoped = shadowed && m.si != 0;
                if !scoped {
                    if shadowed && has_bloom {
                        let b = blooms[i];
                        if ((b[0] & inv0) | (b[1] & inv1)) != 0 { continue; }
                    }
                    if let Some(sc) = check_scope {
                        if m.scope != usize::MAX && m.scope != sc { continue; }
                    }
                }
                if (m.flags & FLAG_CONTAINER) != 0 {
                    let rule = &sheets.get(m.si as usize).rules[m.ri as usize];
                    if !container_ctx.is_some_and(|ctx| rule.container_queries.iter().all(|q| ctx.evaluate(q))) { continue; }
                }
                let matched = if scoped {
                    let rule_scope = if m.scope == usize::MAX { Dom::ROOT } else { m.scope };
                    css::matches_element_in_scope(dom, shadows, rule_scope, node, &sheets.get(m.si as usize).rules[m.ri as usize].selectors[m.xi as usize])
                } else {
                    (m.flags & FLAG_TRIVIAL) != 0
                        || css::matches_element_no_dom_index(dom, node, &sheets.get(m.si as usize).rules[m.ri as usize].selectors[m.xi as usize])
                };
                if matched {
                    if m.bucket == 0 { *elem_flags |= m.flags; }
                    found[m.bucket as usize].push(Applied { key: m.sort_key, gid: m.gid, layer: m.layer });
                }
            }
        };

        let mut consider_slot = |map: &FlatBucketMap, slot: Option<(usize, usize, usize, usize)>, found: &mut [Vec<Applied>; 3], elem_flags: &mut u8| {
            let Some((start, unscoped_end, light_end, total_end)) = slot else { return };
            if shadowed {
                scan_range(&map.blooms, &map.metas, start, total_end, None, found, elem_flags);
                return;
            }
            if unscoped_end == total_end {
                scan_range(&map.blooms, &map.metas, start, unscoped_end, None, found, elem_flags);
                return;
            }
            let sc = *scope_cache.get_or_insert_with(|| dom.style_scope(node));
            if sc == Dom::ROOT {
                if light_end > start {
                    scan_range(&map.blooms, &map.metas, start, light_end, None, found, elem_flags);
                }
            } else {
                if unscoped_end > start {
                    scan_range(&map.blooms, &map.metas, start, unscoped_end, None, found, elem_flags);
                }
                if total_end > light_end {
                    scan_range(&map.blooms, &map.metas, light_end, total_end, Some(sc), found, elem_flags);
                }
            }
        };

        let check_id = !index.by_id.is_empty();
        let check_class = !index.by_class.is_empty();
        let check_attr = !index.by_attr.is_empty();
        let check_attr_eq = !index.by_attr_eq.is_empty();
        let check_any_attr = check_attr || check_attr_eq;
        let mut seen_id = false;
        let mut seen_class = false;
        let mut inline_style: Option<&'d str> = None;
        let mut has_pres_hint = matches!(tag.as_str(), "td" | "th");

        for (ai, (name, val)) in attrs.iter().enumerate() {
            let n = name.as_str();
            let mut skip_attr_bucket = false;
            if n == "id" {
                if !seen_id {
                    seen_id = true;
                    if check_id {
                        consider_slot(&index.by_id, index.by_id.get_slot(val), &mut scratch.core.found, &mut elem_flags);
                    }
                }
                skip_attr_bucket = !index.by_attr_has_id;
            } else if n == "class" {
                if !seen_class {
                    seen_class = true;
                    if check_class && !val.is_empty() {
                        if !val.bytes().any(|b| b.is_ascii_whitespace()) {
                            consider_slot(&index.by_class, index.by_class.get_slot(val), &mut scratch.core.found, &mut elem_flags);
                        } else {
                            for class in val.split_ascii_whitespace() {
                                let Some(slot) = index.by_class.get_slot(class) else { continue };
                                if !scratch.seen_classes.is_empty() && scratch.seen_classes.contains(&class) { continue; }
                                scratch.seen_classes.push(class);
                                consider_slot(&index.by_class, Some(slot), &mut scratch.core.found, &mut elem_flags);
                            }
                        }
                    }
                }
                skip_attr_bucket = !index.by_attr_has_class;
            } else if n == "style" {
                if inline_style.is_none() { inline_style = Some(val.as_str()); }
                skip_attr_bucket = !index.by_attr_has_style;
            } else if !has_pres_hint && matches!(n, "bgcolor" | "width" | "height" | "align" | "color" | "size" | "face" | "text" | "border" | "type") {
                has_pres_hint = true;
            }
            if check_any_attr && !skip_attr_bucket && css::bloom_contains(index.by_attr_name_bloom, b'a', n) {
                let s_attr = if check_attr { index.by_attr.get_slot(n) } else { None };
                let s_eq = if check_attr_eq { index.by_attr_eq.get_slot_pair(n, val) } else { None };
                if (s_attr.is_some() || s_eq.is_some()) && !attrs[..ai].iter().any(|(prev, _)| prev == name) {
                    if s_attr.is_some() {
                        consider_slot(&index.by_attr, s_attr, &mut scratch.core.found, &mut elem_flags);
                    }
                    if s_eq.is_some() {
                        consider_slot(&index.by_attr_eq, s_eq, &mut scratch.core.found, &mut elem_flags);
                    }
                }
            }
        }
        consider_slot(&index.by_tag, index.by_tag.get_slot(tag), &mut scratch.core.found, &mut elem_flags);
        if !index.universal_metas.is_empty() {
            let sc = *scope_cache.get_or_insert_with(|| dom.style_scope(node));
            scan_range(
                &index.universal_blooms,
                &index.universal_metas,
                0,
                index.universal_metas.len(),
                Some(sc),
                &mut scratch.core.found,
                &mut elem_flags,
            );
        }

        // Sort and dedup matched element rules in-place (zero declaration pointer copying!).
        {
            let f = &mut scratch.core.found[0];
            if f.len() == 2 {
                let a = f[0];
                let b = f[1];
                match a.normal_order().cmp(&b.normal_order()) {
                    core::cmp::Ordering::Greater => { f[0] = b; f[1] = a; }
                    core::cmp::Ordering::Equal => { f.pop(); }
                    core::cmp::Ordering::Less => {}
                }
            } else if f.len() > 2 {
                f.sort_unstable_by_key(Applied::normal_order);
                f.dedup_by(|a, b| a.key == b.key && a.gid == b.gid);
            }
        }
        // `!important` rules in their own order (layers reversed, user agent last).
        {
            let core = &mut *scratch.core;
            core.imp.clear();
            if (elem_flags & FLAG_IMPORTANT) != 0 {
                core.imp.extend(core.found[0].iter().filter(|a| (index.rule_flags[a.gid as usize] & FLAG_IMPORTANT) != 0));
                if core.imp.len() > 1 { core.imp.sort_unstable_by_key(Applied::important_order); }
            }
        }

        // Only materialize declaration pointer lists for `::before`/`::after` when present.
        for b in 1..3 {
            let f = &mut scratch.core.found[b];
            if f.is_empty() { continue; }
            if f.len() > 1 {
                f.sort_unstable_by_key(Applied::normal_order);
                f.dedup_by(|a, b| a.key == b.key && a.gid == b.gid);
            }
            let gb = b - 1;
            let mut any_important = false;
            for a in f.iter() {
                let (si, ri) = index.rule_sheet_idx[a.gid as usize];
                for d in &sheets.get(si as usize).rules[ri as usize].declarations {
                    if d.important { any_important = true } else { scratch.gen_normal[gb].push(d) }
                }
            }
            if any_important {
                if f.len() > 1 { f.sort_unstable_by_key(Applied::important_order); }
                for a in f.iter() {
                    let (si, ri) = index.rule_sheet_idx[a.gid as usize];
                    for d in &sheets.get(si as usize).rules[ri as usize].declarations {
                        if d.important { scratch.gen_important[gb].push(d) }
                    }
                }
            }
        }
        (elem_flags, inline_style, has_pres_hint)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

fn generated_block(normal: &[&Declaration], important: &[&Declaration], parent: &Style, ctx: &Ctx, lower_buf: &mut String, var_buf: &mut String, key_buf: &mut String) -> Option<GeneratedBlock> {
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
        } else {
            var_buf.clear();
            if substitute_vars_into(&d.value, &parent.vars, 0, var_buf, key_buf) {
                apply_name_val(&mut style, &d.name, var_buf, ctx, false, lower_buf);
            }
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
    let mut core = StyleScratchCore::default();
    let mut scratch = StyleScratch::new(&mut core);
    compute_inner(dom, cascade, node, parent, root_font, viewport, zoom(), None, None, container_ctx, &mut scratch)
}

#[inline]
pub(crate) fn compute_with_scratch<'a, 'd: 'a>(
    dom: &'d Dom,
    cascade: &Cascade<'a>,
    node: NodeId,
    parent: &Style,
    root_font: i32,
    viewport: (i32, i32),
    zoom_pct: u32,
    ancestor_bloom: [u64; 2],
    scope: NodeId,
    container_ctx: Option<&crate::container_queries::ContainerContext>,
    scratch: &mut StyleScratch<'a, '_>,
) -> Style {
    compute_inner(dom, cascade, node, parent, root_font, viewport, zoom_pct, Some(ancestor_bloom), Some(scope), container_ctx, scratch)
}

#[inline]
fn apply_inline_decl(
    style: &mut Style,
    d: &Declaration,
    ctx: &Ctx,
    font_only: bool,
    bg_clip_text: &mut bool,
    var_buf: &mut String,
    key_buf: &mut String,
    lower_buf: &mut String,
) {
    if d.name.starts_with("--") {
        return;
    }
    if font_only {
        if d.name == "font-size" || d.name == "font" {
            if d.value.contains("var(") {
                var_buf.clear();
                if substitute_vars_into(&d.value, &style.vars, 0, var_buf, key_buf) {
                    apply_name_val(style, &d.name, var_buf, ctx, true, lower_buf);
                }
            } else {
                apply_name_val(style, &d.name, &d.value, ctx, true, lower_buf);
            }
        }
        return;
    }
    if d.value.contains("var(") {
        var_buf.clear();
        if substitute_vars_into(&d.value, &style.vars, 0, var_buf, key_buf) {
            if d.name == "background-clip" || d.name == "-webkit-background-clip" {
                *bg_clip_text = var_buf.trim().eq_ignore_ascii_case("text");
            } else {
                apply_name_val(style, &d.name, var_buf, ctx, false, lower_buf);
            }
        }
    } else if d.name == "background-clip" || d.name == "-webkit-background-clip" {
        *bg_clip_text = d.value.trim().eq_ignore_ascii_case("text");
    } else {
        apply_name_val(style, &d.name, &d.value, ctx, false, lower_buf);
    }
}

fn compute_inner<'a, 'd: 'a>(
    dom: &'d Dom,
    cascade: &Cascade<'a>,
    node: NodeId,
    parent: &Style,
    root_font: i32,
    viewport: (i32, i32),
    zoom_pct: u32,
    ancestor_bloom: Option<[u64; 2]>,
    scope_hint: Option<NodeId>,
    container_ctx: Option<&crate::container_queries::ContainerContext>,
    scratch: &mut StyleScratch<'a, '_>,
) -> Style {
    let Some(Kind::Element { tag, attrs }) = dom.nodes.get(node).map(|n| &n.kind) else { return Style::inherit(parent) };
    let index = cascade.index.get();
    let index_ptr = index as *const CascadeIndex as usize;
    let share_gen = scratch.core.share_gen;
    let parent_node = dom.nodes[node].parent;
    let parent_ptr = parent as *const Style as usize;
    let cq_ptr = if index.has_container_queries {
        container_ctx.map_or(0, |c| c as *const _ as usize)
    } else {
        0
    };
    let scope_key = scope_hint.unwrap_or(usize::MAX);
    let can_sibling_share = parent_node.is_some()
        && cascade.shadows.is_empty()
        && !cascade.has_transitions
        && !(dom.hover.is_some() && index.pseudo_flags.has_hover)
        && !(dom.caret.is_some() && index.pseudo_flags.has_focus)
        && dom.scope.get().is_none()
        && !index.unshareable_subject_may_match(tag, attrs);
    let mut sib_slot_info: Option<(usize, u64, NodeId)> = None;
    if can_sibling_share {
        if let Some(pn) = parent_node {
            let sh = hash_sibling_elem(pn, parent_ptr, cq_ptr, tag, attrs, index);
            let sidx = (sh as usize) & SHARE_CACHE_MASK;
            if let Some(Some(slot)) = scratch.core.sibling_cache.get(sidx) {
                if slot.pass_gen == share_gen
                    && slot.hash == sh
                    && slot.index_ptr == index_ptr
                    && slot.parent_node == pn
                    && slot.parent_ptr == parent_ptr
                    && slot.cq_ptr == cq_ptr
                    && slot.scope == scope_key
                    && slot.root_font == root_font
                    && slot.viewport == viewport
                    && slot.zoom == zoom_pct
                {
                    if let Some(Kind::Element { tag: ctag, attrs: cattrs }) = dom.nodes.get(slot.node).map(|n| &n.kind) {
                        if ctag == tag && same_relevant_attrs(attrs, cattrs, index) {
                            if slot.inline_non_inh {
                                scratch.core.saw_inline_non_inherited_inherit = true;
                            }
                            return slot.style.clone();
                        }
                    }
                }
            }
            sib_slot_info = Some((sidx, sh, pn));
        }
    }

    let (mut flags, inline_attr, has_pres_hint) = cascade.collect_declarations(dom, node, ancestor_bloom, scope_hint, container_ctx, scratch);

    let no_gen = scratch.gen_normal[0].is_empty()
        && scratch.gen_important[0].is_empty()
        && scratch.gen_normal[1].is_empty()
        && scratch.gen_important[1].is_empty();
    let mut rule_slot_info: Option<(usize, u64, ParentStyleKey)> = None;
    if inline_attr.is_none() && !has_pres_hint && no_gen && !cascade.has_transitions {
        let pkey = ParentStyleKey::from_style(parent);
        let vars_ptr = alloc::rc::Rc::as_ptr(&parent.vars) as usize;
        let mut rh = pkey.hash(vars_ptr);
        for a in &scratch.core.found[0] {
            rh = (rh ^ a.gid as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        rh = (rh ^ 0xA5A5_5A5A).wrapping_mul(0x0000_0100_0000_01b3);
        for a in &scratch.core.imp {
            rh = (rh ^ a.gid as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        rh ^= rh >> 33;
        let ridx = (rh as usize) & SHARE_CACHE_MASK;
        if let Some(Some(slot)) = scratch.core.rule_cache.get(ridx) {
            if slot.pass_gen == share_gen
                && slot.hash == rh
                && slot.index_ptr == index_ptr
                && slot.root_font == root_font
                && slot.viewport == viewport
                && slot.zoom == zoom_pct
                && slot.parent_key == pkey
                && alloc::rc::Rc::ptr_eq(&slot.parent_vars, &parent.vars)
                && slot.matched_gids.len() == scratch.core.found[0].len()
                && slot.imp_gids.len() == scratch.core.imp.len()
                && slot.matched_gids.iter().zip(&scratch.core.found[0]).all(|(&g, a)| g == a.gid)
                && slot.imp_gids.iter().zip(&scratch.core.imp).all(|(&g, a)| g == a.gid)
            {
                let cloned = slot.style.clone();
                if let Some((sidx, sh, pn)) = sib_slot_info {
                    if scratch.core.sibling_cache.is_empty() {
                        scratch.core.sibling_cache = (0..SHARE_CACHE_SLOTS).map(|_| None).collect();
                    }
                    scratch.core.sibling_cache[sidx] = Some(SiblingShareSlot {
                        pass_gen: share_gen,
                        hash: sh,
                        index_ptr,
                        parent_node: pn,
                        parent_ptr,
                        cq_ptr,
                        scope: scope_key,
                        root_font,
                        viewport,
                        zoom: zoom_pct,
                        node,
                        inline_non_inh: false,
                        style: cloned.clone(),
                    });
                }
                return cloned;
            }
        }
        rule_slot_info = Some((ridx, rh, pkey));
    }

    let mut style = Style::inherit(parent);
    let inline: Vec<Declaration> = match inline_attr {
        Some(s) => css::parse_declarations(s),
        None => Vec::new(),
    };
    let mut has_inline_imp = false;
    let mut this_inline_non_inh = false;
    if !inline.is_empty() {
        for d in &inline {
            if d.important { has_inline_imp = true; }
            if d.name.starts_with("--") { flags |= FLAG_CUSTOM_PROP; }
            else if d.name == "font-size" || d.name == "font" { flags |= FLAG_FONT_SIZE; }
            else if d.name == "background-clip" || d.name == "-webkit-background-clip" { flags |= FLAG_BG_CLIP; }
            if d.value.contains("var(") { flags |= FLAG_VAR_REF; }
            if matches!(d.name.as_str(), "background" | "background-color" | "display" | "width")
                && (d.value.trim().eq_ignore_ascii_case("inherit") || d.value.contains("var("))
            {
                scratch.core.saw_inline_non_inherited_inherit = true;
                this_inline_non_inh = true;
            }
        }
    }
    let ctx = Ctx { parent, root_font, viewport, zoom: zoom_pct };
    if has_pres_hint { presentational_hints(dom, node, &mut style, &ctx); }

    let sheets = &cascade.sheets;
    let has_rule_imp = (flags & FLAG_IMPORTANT) != 0;
    let has_inline = !inline.is_empty();

    let StyleScratch { core, gen_normal, gen_important, .. } = scratch;
    let StyleScratchCore { found, imp, lower_buf, var_buf, key_buf, sibling_cache, rule_cache, .. } = *core;
    let matched = &found[0];
    // `!important` rules in their own cascade order (reversed `@layer`s, user agent last).
    let matched_imp = &imp[..];

    // Custom properties first (in exact cascade order: normal rules, normal inline,
    // !important rules, !important inline), then var() references in every other value.
    if (flags & FLAG_CUSTOM_PROP) != 0 {
        let mut own: BTreeMap<String, String> = BTreeMap::new();
        for a in matched.iter() {
            let gid = a.gid as usize;
            if (index.rule_flags[gid] & FLAG_CUSTOM_PROP) == 0 { continue; }
            let start = index.rule_decl_offsets[gid] as usize;
            let end = index.rule_decl_offsets[gid + 1] as usize;
            let (si, ri) = index.rule_sheet_idx[gid];
            let decls = &sheets.get(si as usize).rules[ri as usize].declarations;
            let rule_imp = has_rule_imp && (index.rule_flags[gid] & FLAG_IMPORTANT) != 0;
            for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                if matches!(pd, ParsedDecl::CustomProp) && (!rule_imp || index.decl_important[start + k] == 0) {
                    if let Some(name) = decls[k].name.strip_prefix("--") {
                        own.insert(String::from(name), decls[k].value.clone());
                    }
                }
            }
        }
        if has_inline {
            for d in inline.iter().filter(|d| !d.important) {
                if let Some(name) = d.name.strip_prefix("--") {
                    own.insert(String::from(name), d.value.clone());
                }
            }
        }
        if has_rule_imp {
            for a in matched_imp.iter() {
                let gid = a.gid as usize;
                if (index.rule_flags[gid] & (FLAG_CUSTOM_PROP | FLAG_IMPORTANT)) != (FLAG_CUSTOM_PROP | FLAG_IMPORTANT) { continue; }
                let start = index.rule_decl_offsets[gid] as usize;
                let end = index.rule_decl_offsets[gid + 1] as usize;
                let (si, ri) = index.rule_sheet_idx[gid];
                let decls = &sheets.get(si as usize).rules[ri as usize].declarations;
                for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                    if matches!(pd, ParsedDecl::CustomProp) && index.decl_important[start + k] != 0 {
                        if let Some(name) = decls[k].name.strip_prefix("--") {
                            own.insert(String::from(name), decls[k].value.clone());
                        }
                    }
                }
            }
        }
        if has_inline_imp {
            for d in inline.iter().filter(|d| d.important) {
                if let Some(name) = d.name.strip_prefix("--") {
                    own.insert(String::from(name), d.value.clone());
                }
            }
        }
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

    // font-size first: other `em` lengths depend on it.
    if (flags & FLAG_FONT_SIZE) != 0 {
        for a in matched.iter() {
            let gid = a.gid as usize;
            if (index.rule_flags[gid] & FLAG_FONT_SIZE) == 0 { continue; }
            let start = index.rule_decl_offsets[gid] as usize;
            let end = index.rule_decl_offsets[gid + 1] as usize;
            let rule_imp = has_rule_imp && (index.rule_flags[gid] & FLAG_IMPORTANT) != 0;
            for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                if rule_imp && index.decl_important[start + k] != 0 { continue; }
                apply_parsed_font(&mut style, pd, gid, k, sheets, index, &ctx, var_buf, key_buf, lower_buf);
            }
        }
        if has_inline {
            let mut dummy = false;
            for d in inline.iter().filter(|d| !d.important) {
                apply_inline_decl(&mut style, d, &ctx, true, &mut dummy, var_buf, key_buf, lower_buf);
            }
        }
        if has_rule_imp {
            for a in matched_imp.iter() {
                let gid = a.gid as usize;
                if (index.rule_flags[gid] & (FLAG_FONT_SIZE | FLAG_IMPORTANT)) != (FLAG_FONT_SIZE | FLAG_IMPORTANT) { continue; }
                let start = index.rule_decl_offsets[gid] as usize;
                let end = index.rule_decl_offsets[gid + 1] as usize;
                for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                    if index.decl_important[start + k] != 0 {
                        apply_parsed_font(&mut style, pd, gid, k, sheets, index, &ctx, var_buf, key_buf, lower_buf);
                    }
                }
            }
        }
        if has_inline_imp {
            let mut dummy = false;
            for d in inline.iter().filter(|d| d.important) {
                apply_inline_decl(&mut style, d, &ctx, true, &mut dummy, var_buf, key_buf, lower_buf);
            }
        }
    }

    // Main declaration application pass (zero-alloc `ParsedDecl` + borrowed `var_buf` overlay).
    let mut bg_clip_text = false;
    if !has_rule_imp && !has_inline {
        for a in matched.iter() {
            let gid = a.gid as usize;
            let start = index.rule_decl_offsets[gid] as usize;
            let end = index.rule_decl_offsets[gid + 1] as usize;
            for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                apply_parsed(&mut style, pd, gid, k, sheets, index, &ctx, &mut bg_clip_text, var_buf, key_buf, lower_buf);
            }
        }
    } else {
        for a in matched.iter() {
            let gid = a.gid as usize;
            let start = index.rule_decl_offsets[gid] as usize;
            let end = index.rule_decl_offsets[gid + 1] as usize;
            let rule_imp = has_rule_imp && (index.rule_flags[gid] & FLAG_IMPORTANT) != 0;
            if !rule_imp {
                for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                    apply_parsed(&mut style, pd, gid, k, sheets, index, &ctx, &mut bg_clip_text, var_buf, key_buf, lower_buf);
                }
            } else {
                for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                    if index.decl_important[start + k] == 0 {
                        apply_parsed(&mut style, pd, gid, k, sheets, index, &ctx, &mut bg_clip_text, var_buf, key_buf, lower_buf);
                    }
                }
            }
        }
        if has_inline {
            for d in inline.iter().filter(|d| !d.important) {
                apply_inline_decl(&mut style, d, &ctx, false, &mut bg_clip_text, var_buf, key_buf, lower_buf);
            }
        }
        if has_rule_imp {
            for a in matched_imp.iter() {
                let gid = a.gid as usize;
                if (index.rule_flags[gid] & FLAG_IMPORTANT) == 0 { continue; }
                let start = index.rule_decl_offsets[gid] as usize;
                let end = index.rule_decl_offsets[gid + 1] as usize;
                for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                    if index.decl_important[start + k] != 0 {
                        apply_parsed(&mut style, pd, gid, k, sheets, index, &ctx, &mut bg_clip_text, var_buf, key_buf, lower_buf);
                    }
                }
            }
        }
        if has_inline_imp {
            for d in inline.iter().filter(|d| d.important) {
                apply_inline_decl(&mut style, d, &ctx, false, &mut bg_clip_text, var_buf, key_buf, lower_buf);
            }
        }
    }

    // `background-clip: text` paints the background only through the letters: the text
    // takes the background's colour (a gradient's first stop) and the box none.
    if (flags & FLAG_BG_CLIP) != 0 && style.background >> 24 != 0 && bg_clip_text {
        if style.color >> 24 == 0 { style.color = style.background; }
        style.background = 0;
    }
    if !style.transition_lists.0.is_empty() || !style.transition_lists.1.is_empty() {
        style.transitions = resolve_transitions(&style.transition_lists);
    }
    if style.animation.is_some() || !style.transitions.is_empty() || cascade.has_transitions {
        let mut over: Vec<Declaration> = Vec::new();
        if cascade.has_transitions || !style.transitions.is_empty() {
            over = transition(cascade, node, &style.transitions, &style);
        }
        if let Some(a) = style.animation.clone() {
            let own = &style;
            let frames = (0..sheets.len()).rev().find_map(|si| sheets.get(si).keyframes.iter().rev().find(|(n, _)| *n == a.name)).map(|(_, f)| f);
            if let Some(frames) = frames {
                // A property's value as the element's own style has it (a keyframe or
                // transition endpoint that the element does not declare).
                let find_declared = |name: &str| -> Option<String> {
                    let resolve_decl = |d: &Declaration| -> Option<String> {
                        if d.name != name || d.name.starts_with("--") { return None; }
                        if d.value.contains("var(") {
                            substitute_vars(&d.value, &own.vars, 0)
                        } else {
                            Some(d.value.clone())
                        }
                    };
                    if has_inline_imp {
                        for d in inline.iter().rev().filter(|d| d.important) {
                            if let Some(v) = resolve_decl(d) { return Some(v); }
                        }
                    }
                    if has_rule_imp {
                        for a in matched_imp.iter().rev() {
                            let gid = a.gid as usize;
                            if (index.rule_flags[gid] & FLAG_IMPORTANT) == 0 { continue; }
                            let (si, ri) = index.rule_sheet_idx[gid];
                            for d in sheets.get(si as usize).rules[ri as usize].declarations.iter().rev() {
                                if d.important {
                                    if let Some(v) = resolve_decl(d) { return Some(v); }
                                }
                            }
                        }
                    }
                    if has_inline {
                        for d in inline.iter().rev().filter(|d| !d.important) {
                            if let Some(v) = resolve_decl(d) { return Some(v); }
                        }
                    }
                    for a in matched.iter().rev() {
                        let gid = a.gid as usize;
                        let (si, ri) = index.rule_sheet_idx[gid];
                        for d in sheets.get(si as usize).rules[ri as usize].declarations.iter().rev() {
                            if !d.important {
                                if let Some(v) = resolve_decl(d) { return Some(v); }
                            }
                        }
                    }
                    None
                };
                let underlying = |name: &str, other: &str| -> String {
                    if let Some(v) = find_declared(name) { return v; }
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
                let key = (node, a.name.clone());
                let start = cascade.starts.borrow().get(&key).copied().unwrap_or(cascade.start_default);
                cascade.seen.borrow_mut().insert(key, start);
                // Animations sit above transitions.
                if let Some(decls) = animate(&a, frames, cascade.now_ms.saturating_sub(start), &cascade.animating, &underlying) { over.extend(decls); }
            }
        }
        if !over.is_empty() {
            for d in &over { if d.name == "font-size" { apply(&mut style, d, &ctx, true, lower_buf); } }
            for d in &over { apply(&mut style, d, &ctx, false, lower_buf); }
            // Both sit below !important declarations.
            let mut dummy = false;
            if has_rule_imp {
                for a in matched_imp.iter() {
                    let gid = a.gid as usize;
                    if (index.rule_flags[gid] & FLAG_IMPORTANT) == 0 { continue; }
                    let start = index.rule_decl_offsets[gid] as usize;
                    let end = index.rule_decl_offsets[gid + 1] as usize;
                    for (k, &pd) in index.parsed_decls[start..end].iter().enumerate() {
                        if index.decl_important[start + k] != 0 {
                            apply_parsed(&mut style, pd, gid, k, sheets, index, &ctx, &mut dummy, var_buf, key_buf, lower_buf);
                        }
                    }
                }
            }
            if has_inline_imp {
                for d in inline.iter().filter(|d| d.important) {
                    apply_inline_decl(&mut style, d, &ctx, false, &mut dummy, var_buf, key_buf, lower_buf);
                }
            }
        }
    }
    if style.position == Position::Absolute || style.position == Position::Fixed {
        if style.display == Display::Inline { style.display = Display::Block; }
    }
    if style.float != Float::None && style.display == Display::Inline { style.display = Display::Block; }
    if !gen_normal[0].is_empty() || !gen_important[0].is_empty() || !gen_normal[1].is_empty() || !gen_important[1].is_empty() {
        style.generated_text = [
            generated_text(&gen_normal[0], &gen_important[0], &style),
            generated_text(&gen_normal[1], &gen_important[1], &style),
        ];
        let generated_ctx = Ctx { parent: &style, root_font, viewport, zoom: zoom_pct };
        style.generated = [
            generated_block(&gen_normal[0], &gen_important[0], &style, &generated_ctx, lower_buf, var_buf, key_buf),
            generated_block(&gen_normal[1], &gen_important[1], &style, &generated_ctx, lower_buf, var_buf, key_buf),
        ];
    }

    // Populate Tier 2 and Tier 1 style-sharing caches when this element has no per-node animation/transition state.
    if style.animation.is_none() && style.transitions.is_empty() {
        if let Some((ridx, rh, pkey)) = rule_slot_info {
            if rule_cache.is_empty() {
                *rule_cache = (0..SHARE_CACHE_SLOTS).map(|_| None).collect();
            }
            if let Some(slot) = &mut rule_cache[ridx] {
                slot.pass_gen = share_gen;
                slot.hash = rh;
                slot.index_ptr = index_ptr;
                slot.root_font = root_font;
                slot.viewport = viewport;
                slot.zoom = zoom_pct;
                slot.parent_key = pkey;
                slot.parent_vars = alloc::rc::Rc::clone(&parent.vars);
                slot.matched_gids.clear();
                slot.matched_gids.extend(matched.iter().map(|a| a.gid));
                slot.imp_gids.clear();
                slot.imp_gids.extend(matched_imp.iter().map(|a| a.gid));
                slot.style = style.clone();
            } else {
                rule_cache[ridx] = Some(RuleShareSlot {
                    pass_gen: share_gen,
                    hash: rh,
                    index_ptr,
                    root_font,
                    viewport,
                    zoom: zoom_pct,
                    parent_key: pkey,
                    parent_vars: alloc::rc::Rc::clone(&parent.vars),
                    matched_gids: matched.iter().map(|a| a.gid).collect(),
                    imp_gids: matched_imp.iter().map(|a| a.gid).collect(),
                    style: style.clone(),
                });
            }
        }
        if let Some((sidx, sh, pn)) = sib_slot_info {
            if sibling_cache.is_empty() {
                *sibling_cache = (0..SHARE_CACHE_SLOTS).map(|_| None).collect();
            }
            sibling_cache[sidx] = Some(SiblingShareSlot {
                pass_gen: share_gen,
                hash: sh,
                index_ptr,
                parent_node: pn,
                parent_ptr,
                cq_ptr,
                scope: scope_key,
                root_font,
                viewport,
                zoom: zoom_pct,
                node,
                inline_non_inh: this_inline_non_inh,
                style: style.clone(),
            });
        }
    }
    style
}

struct Ctx<'p> { parent: &'p Style, root_font: i32, viewport: (i32, i32), zoom: u32 }

/// Old HTML attributes that still style pages (`bgcolor`, `width`, `align`, `<font>`).
fn presentational_hints(dom: &Dom, node: NodeId, s: &mut Style, ctx: &Ctx) {
    let Kind::Element { tag, attrs } = &dom.nodes[node].kind else { return };
    let tag = tag.as_str();
    let is_cell = matches!(tag, "td" | "th");
    let sized_tag = matches!(tag, "td" | "th" | "table" | "img" | "hr" | "div" | "col" | "iframe" | "canvas" | "video" | "svg");

    let mut bgcolor: Option<&str> = None;
    let mut width: Option<&str> = None;
    let mut height: Option<&str> = None;
    let mut align: Option<&str> = None;
    let mut color: Option<&str> = None;
    let mut size: Option<&str> = None;
    let mut face: Option<&str> = None;
    let mut text: Option<&str> = None;
    let mut border: Option<&str> = None;
    let mut nowrap = false;
    let mut ol_type: Option<&str> = None;

    for (n, v) in attrs {
        match n.as_str() {
            "bgcolor" if bgcolor.is_none() => bgcolor = Some(v.as_str()),
            "width" if sized_tag && width.is_none() => width = Some(v.as_str()),
            "height" if sized_tag && height.is_none() => height = Some(v.as_str()),
            "align" if align.is_none() => align = Some(v.as_str()),
            "color" if tag == "font" && color.is_none() => color = Some(v.as_str()),
            "size" if tag == "font" && size.is_none() => size = Some(v.as_str()),
            "face" if tag == "font" && face.is_none() => face = Some(v.as_str()),
            "text" if tag == "body" && text.is_none() => text = Some(v.as_str()),
            "border" if tag == "table" && border.is_none() => border = Some(v.as_str()),
            "nowrap" if is_cell => nowrap = true,
            "type" if tag == "ol" && ol_type.is_none() => ol_type = Some(v.as_str()),
            _ => {}
        }
    }

    if let Some(c) = bgcolor.and_then(parse_color) { s.background = c; }
    if let Some(w) = width.and_then(|v| parse_len(v, s, ctx)) { s.width = w; }
    if let Some(h) = height.and_then(|v| parse_len(v, s, ctx)) { s.height = h; }
    if let Some(a) = align {
        if tag != "img" {
            if a.eq_ignore_ascii_case("center") || a.eq_ignore_ascii_case("middle") {
                if tag == "table" { s.margin[LEFT] = Len::Auto; s.margin[RIGHT] = Len::Auto; } else { s.align = Align::Center; }
            } else if a.eq_ignore_ascii_case("right") {
                s.align = Align::Right;
            }
        }
    }
    if tag == "font" {
        if let Some(c) = color.and_then(parse_color) { s.color = c; }
        if let Some(size) = size {
            let n: i32 = size.trim_start_matches(['+', '-']).parse().unwrap_or(3);
            let n = if size.starts_with('+') { 3i32.saturating_add(n) } else if size.starts_with('-') { 3i32.saturating_sub(n) } else { n };
            s.font_size = zoomed_with([10, 13, 16, 18, 24, 32, 48][n.clamp(1, 7) as usize - 1], ctx.zoom);
        }
        if let Some(face) = face { s.mono = is_mono(face); }
    }
    if tag == "body" {
        if let Some(c) = text.and_then(parse_color) { s.color = c; }
    }
    if tag == "table" {
        if let Some(b) = border.and_then(|v| v.trim().parse::<i32>().ok()) {
            if b > 0 { s.border = [b; 4]; s.border_color = [0xFF80_8080; 4]; }
        }
    }
    if is_cell {
        if let Some(p) = table_attr(dom, node, "cellpadding").and_then(|v| v.trim().parse::<i32>().ok()) { s.padding = [Len::Px(p); 4]; }
        if let Some(b) = table_attr(dom, node, "border").and_then(|v| v.trim().parse::<i32>().ok()) {
            if b > 0 { s.border = [1; 4]; s.border_color = [0xFF80_8080; 4]; }
        }
        if nowrap { s.white_space = WhiteSpace::NoWrap; }
    }
    if tag == "ol" {
        if let Some(t) = ol_type {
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
static HAS_WEB_FONTS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static WEB_FONTS_GEN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn web_fonts_gen() -> u64 {
    WEB_FONTS_GEN.load(core::sync::atomic::Ordering::Acquire)
}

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
    let non_empty = !families.is_empty();
    WEB_FONTS.with(|w| {
        *w = families;
        HAS_WEB_FONTS.store(non_empty, core::sync::atomic::Ordering::Release);
        WEB_FONTS_GEN.fetch_add(1, core::sync::atomic::Ordering::Release);
    });
}

/// Adds web fonts to those already known (pages in other tabs keep theirs, so a
/// family's number never changes once given). (family, bold, italic, font number).
pub fn add_web_fonts(faces: Vec<(String, bool, bool, u8)>) {
    WEB_FONTS.with(|families| {
        for (family, bold, italic, face) in faces {
            let family = family.to_ascii_lowercase();
            match families.iter_mut().find(|f| f.0 == family) {
                Some(f) => if !f.1.iter().any(|g| g.2 == face) { f.1.push((bold, italic, face)) },
                None => families.push((family, alloc::vec![(bold, italic, face)])),
            }
        }
        HAS_WEB_FONTS.store(!families.is_empty(), core::sync::atomic::Ordering::Release);
        WEB_FONTS_GEN.fetch_add(1, core::sync::atomic::Ordering::Release);
    });
}

/// The first family in a `font-family` list that is a loaded web font.
fn family_of(list: &str) -> u16 {
    if !HAS_WEB_FONTS.load(core::sync::atomic::Ordering::Acquire) { return 0; }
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

#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let nlen = needle_lower.len();
    if nlen == 0 { return true; }
    if hb.len() < nlen { return false; }
    let first = needle_lower[0];
    let limit = hb.len() - nlen;
    let mut i = 0;
    while i <= limit {
        if hb[i].to_ascii_lowercase() == first {
            let mut ok = true;
            let mut j = 1;
            while j < nlen {
                if hb[i + j].to_ascii_lowercase() != needle_lower[j] {
                    ok = false;
                    break;
                }
                j += 1;
            }
            if ok { return true; }
        }
        i += 1;
    }
    false
}

fn is_mono(family: &str) -> bool {
    let first = family.split(',').next().unwrap_or("");
    contains_ascii_ci(first, b"mono")
        || contains_ascii_ci(first, b"courier")
        || contains_ascii_ci(first, b"consol")
        || contains_ascii_ci(first, b"menlo")
        || contains_ascii_ci(first, b"code")
        || (contains_ascii_ci(family, b"monospace")
            && !contains_ascii_ci(family, b"sans")
            && !contains_ascii_ci(family, b"serif")
            && !contains_ascii_ci(family, b"system"))
}

/// Page zoom in percent: absolute lengths (px, pt, in, ...) and keyword font sizes
/// grow by it, so the page lays out again at its new size (Ctrl +/- in the browser).
static ZOOM: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(100);

/// Sets the page zoom, in percent (25 to 500), for pages styled from now on.
pub fn set_zoom(percent: u32) { ZOOM.store(percent.clamp(25, 500), core::sync::atomic::Ordering::Relaxed); }
pub fn zoom() -> u32 { ZOOM.load(core::sync::atomic::Ordering::Relaxed) }
#[inline]
pub(crate) fn zoomed_with(px: i32, zoom_pct: u32) -> i32 { (px as i64 * zoom_pct as i64 / 100) as i32 }
pub(crate) fn zoomed(px: i32) -> i32 { zoomed_with(px, zoom()) }

#[inline]
fn resolve_raw_len(r: RawLen, font_size: i32, ctx: &Ctx) -> Len {
    match r.unit {
        LenUnit::PxInt => {
            if ctx.zoom == 100 {
                Len::Px(r.val)
            } else {
                Len::Px((r.val as i64 * ctx.zoom as i64 / 100) as i32)
            }
        }
        LenUnit::Auto => Len::Auto,
        LenUnit::Pct => Len::Pct(r.val),
        LenUnit::Px => {
            if r.val == 0 {
                Len::Px(0)
            } else if ctx.zoom == 100 {
                Len::Px(r.val / 100)
            } else {
                Len::Px((r.val as i64 * ctx.zoom as i64 / 100 / 100) as i32)
            }
        }
        LenUnit::Em => Len::Px((r.val as i64 * font_size as i64 / 100) as i32),
        LenUnit::Rem => Len::Px((r.val as i64 * ctx.root_font as i64 / 100) as i32),
        LenUnit::ExCh => Len::Px((r.val as i64 * font_size as i64 / 2 / 100) as i32),
        LenUnit::Pt => Len::Px(((r.val as i64 * 4 / 3) * ctx.zoom as i64 / 100 / 100) as i32),
        LenUnit::Pc => Len::Px(((r.val as i64 * 16) * ctx.zoom as i64 / 100 / 100) as i32),
        LenUnit::In => Len::Px(((r.val as i64 * 96) * ctx.zoom as i64 / 100 / 100) as i32),
        LenUnit::Cm => Len::Px(((r.val as i64 * 96 * 100 / 254) * ctx.zoom as i64 / 100 / 100) as i32),
        LenUnit::Mm => Len::Px(((r.val as i64 * 96 * 10 / 254) * ctx.zoom as i64 / 100 / 100) as i32),
        LenUnit::Vw => Len::Px((r.val as i64 * ctx.viewport.0 as i64 / 100 / 100) as i32),
        LenUnit::Vh => Len::Px((r.val as i64 * ctx.viewport.1 as i64 / 100 / 100) as i32),
        LenUnit::Vmin => Len::Px((r.val as i64 * ctx.viewport.0.min(ctx.viewport.1) as i64 / 100 / 100) as i32),
        LenUnit::Vmax => Len::Px((r.val as i64 * ctx.viewport.0.max(ctx.viewport.1) as i64 / 100 / 100) as i32),
    }
}

#[inline]
fn resolve_raw_border_width(w: RawBorderWidth, font_size: i32, ctx: &Ctx) -> i32 {
    if w.tag == u8::MAX {
        w.val
    } else {
        match resolve_raw_len(RawLen { val: w.val, unit: LenUnit::from_u8(w.tag) }, font_size, ctx) {
            Len::Px(p) => p.max(0),
            _ => 0,
        }
    }
}

#[inline]
fn resolve_raw_color(c: RawColor, current: u32) -> u32 {
    match c {
        RawColor::Fixed(rgb) => rgb,
        RawColor::CurrentColor => current,
    }
}

fn parse_raw_len(v: &str) -> Option<RawLen> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("auto")
        || v.eq_ignore_ascii_case("none")
        || v == "initial"
        || v == "fit-content"
        || v == "max-content"
        || v == "min-content"
    {
        return Some(RawLen::AUTO);
    }
    if v.starts_with("calc(") || v.starts_with("min(") || v.starts_with("max(") || v.starts_with("clamp(") {
        return None;
    }
    let end = v.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+')).unwrap_or(v.len());
    let n = css::parse_number(&v[..end])?;
    let raw_unit = &v[end..];
    if raw_unit.len() > 4 || !raw_unit.is_ascii() { return None; }
    let mut ubuf = [0u8; 4];
    for (dst, &src) in ubuf.iter_mut().zip(raw_unit.as_bytes()) { *dst = src.to_ascii_lowercase(); }
    let unit = core::str::from_utf8(&ubuf[..raw_unit.len()]).ok()?;
    let unit = match unit {
        "px" | "" => {
            if n % 100 == 0 {
                return Some(RawLen { val: n / 100, unit: LenUnit::PxInt });
            }
            LenUnit::Px
        }
        "em" => LenUnit::Em,
        "rem" => LenUnit::Rem,
        "ex" | "ch" => LenUnit::ExCh,
        "pt" => LenUnit::Pt,
        "pc" => LenUnit::Pc,
        "in" => LenUnit::In,
        "cm" => LenUnit::Cm,
        "mm" => LenUnit::Mm,
        "vw" => LenUnit::Vw,
        "vh" => LenUnit::Vh,
        "vmin" => LenUnit::Vmin,
        "vmax" => LenUnit::Vmax,
        "%" => LenUnit::Pct,
        _ => return None,
    };
    Some(RawLen { val: n, unit })
}

fn parse_raw_color(lv: &str) -> Option<RawColor> {
    let v = lv.trim();
    if v == "currentcolor" {
        return Some(RawColor::CurrentColor);
    }
    parse_color_with(v, 0).map(RawColor::Fixed)
}

fn parse_raw_border_width(lw: &str) -> Option<RawBorderWidth> {
    match lw {
        "thin" => Some(RawBorderWidth { val: 1, tag: u8::MAX }),
        "medium" => Some(RawBorderWidth { val: 3, tag: u8::MAX }),
        "thick" => Some(RawBorderWidth { val: 5, tag: u8::MAX }),
        _ => {
            let rl = parse_raw_len(lw)?;
            if rl.unit == LenUnit::Auto || rl.unit == LenUnit::Pct { return None; }
            Some(RawBorderWidth { val: rl.val, tag: rl.unit as u8 })
        }
    }
}

fn parse_raw_border_shorthand(v: &str, target: u8) -> ParsedDecl {
    let mut width = RawBorderWidth { val: 3, tag: u8::MAX };
    let mut color = RawColor::CurrentColor;
    let mut visible = true;
    let mut handle_word = |w: &str| -> bool {
        let mut stack_buf = [0u8; 32];
        let owned;
        let lw: &str = if !w.bytes().any(|b| b.is_ascii_uppercase()) {
            w
        } else if w.len() <= stack_buf.len() {
            for (dst, &src) in stack_buf.iter_mut().zip(w.as_bytes()) { *dst = src.to_ascii_lowercase(); }
            core::str::from_utf8(&stack_buf[..w.len()]).unwrap_or(w)
        } else {
            owned = w.to_ascii_lowercase();
            owned.as_str()
        };
        if lw.starts_with("calc(") || lw.starts_with("min(") || lw.starts_with("max(") || lw.starts_with("clamp(") {
            return false;
        }
        if matches!(lw, "none" | "hidden") {
            visible = false;
        } else if matches!(lw, "solid" | "dashed" | "dotted" | "double" | "groove" | "ridge" | "inset" | "outset") {
        } else if let Some(b) = parse_raw_border_width(lw) {
            width = b;
        } else if let Some(c) = parse_raw_color(lw) {
            color = c;
        }
        true
    };
    if !v.contains('(') {
        for w in v.split_ascii_whitespace() {
            if !handle_word(w) { return ParsedDecl::Raw; }
        }
    } else {
        for w in words(v) {
            if !handle_word(w) { return ParsedDecl::Raw; }
        }
    }
    if v.trim() == "0" { visible = false; }
    ParsedDecl::Border { target, visible, width, color }
}

fn parse_decl(d: &Declaration, lower_buf: &mut String) -> ParsedDecl {
    let name = d.name.as_str();
    if name.starts_with("--") {
        return ParsedDecl::CustomProp;
    }
    let v = d.value.as_str();
    if v.contains("var(") {
        return ParsedDecl::Var;
    }
    if name == "background-clip" || name == "-webkit-background-clip" {
        return ParsedDecl::BgClipText(v.trim().eq_ignore_ascii_case("text"));
    }
    let lv: &str = if !v.bytes().any(|b| b.is_ascii_uppercase()) {
        v
    } else {
        lower_buf.clear();
        lower_buf.push_str(v);
        lower_buf.make_ascii_lowercase();
        lower_buf.as_str()
    };
    if lv == "inherit" {
        return match name {
            "color" => ParsedDecl::Inherit(InheritProp::Color),
            "pointer-events" => ParsedDecl::Inherit(InheritProp::PointerEvents),
            "visibility" => ParsedDecl::Inherit(InheritProp::Visibility),
            "background-color" | "background" => ParsedDecl::Inherit(InheritProp::Background),
            "font-size" => ParsedDecl::Inherit(InheritProp::FontSize),
            "font-weight" => ParsedDecl::Inherit(InheritProp::FontWeight),
            "font-family" => ParsedDecl::Inherit(InheritProp::FontFamily),
            "display" => ParsedDecl::Inherit(InheritProp::Display),
            "width" => ParsedDecl::Inherit(InheritProp::Width),
            "text-align" => ParsedDecl::Inherit(InheritProp::TextAlign),
            _ => ParsedDecl::Noop,
        };
    }
    let single_len = |target: SingleLenTarget| -> ParsedDecl {
        if v.contains('(') { return ParsedDecl::Raw; }
        match parse_raw_len(v) {
            Some(len) => ParsedDecl::SingleLen { target, len },
            None => ParsedDecl::Noop,
        }
    };
    match name {
        "display" => {
            let first = lv.split_ascii_whitespace().next().unwrap_or("");
            let flow_root = first == "flow-root";
            let mut disp = match first {
                "none" => Some(Display::None),
                "block" | "flow-root" | "table-caption" | "table-header-group" | "table-row-group" | "table-footer-group" | "-webkit-box" => Some(Display::Block),
                "grid" => Some(Display::Grid),
                "inline" | "ruby" => Some(Display::Inline),
                "inline-block" | "inline-flex" | "inline-grid" | "inline-table" => Some(Display::InlineBlock),
                "list-item" => Some(Display::ListItem),
                "table" => Some(Display::Table),
                "table-row" => Some(Display::TableRow),
                "table-cell" => Some(Display::TableCell),
                "flex" | "-webkit-flex" => Some(Display::Flex),
                "contents" => Some(Display::Contents),
                _ => None,
            };
            if lv.contains("list-item") { disp = Some(Display::ListItem); }
            match disp {
                Some(d) => ParsedDecl::Display(d, flow_root),
                None => ParsedDecl::Noop,
            }
        }
        "color" => parse_raw_color(lv).map_or(ParsedDecl::Noop, ParsedDecl::Color),
        "background-color" => parse_raw_color(lv).map_or(ParsedDecl::Noop, ParsedDecl::BgColor),
        "background" => {
            if lv == "none" || lv == "transparent" {
                ParsedDecl::BgColor(RawColor::Fixed(0))
            } else if !lv.bytes().any(|b| b.is_ascii_whitespace() || b == b'(') {
                parse_raw_color(lv).map_or(ParsedDecl::Noop, ParsedDecl::BgColor)
            } else {
                let mut last_c = None;
                for w in words(lv) {
                    if let Some(c) = parse_raw_color(w) {
                        last_c = Some(c);
                    } else if let Some(g) = w.strip_prefix("linear-gradient(").or(w.strip_prefix("radial-gradient(")) {
                        if let Some(c) = g.split(',').filter_map(|p| p.split_ascii_whitespace().next().and_then(parse_raw_color)).next() {
                            last_c = Some(c);
                        }
                    }
                }
                last_c.map_or(ParsedDecl::Noop, ParsedDecl::BgColor)
            }
        }
        "font-size" => {
            let vt = lv.trim();
            match vt {
                "xx-small" => ParsedDecl::FontSize(RawFontSize::KeywordPx(9)),
                "x-small" => ParsedDecl::FontSize(RawFontSize::KeywordPx(10)),
                "small" => ParsedDecl::FontSize(RawFontSize::KeywordPx(13)),
                "medium" => ParsedDecl::FontSize(RawFontSize::KeywordPx(16)),
                "large" => ParsedDecl::FontSize(RawFontSize::KeywordPx(18)),
                "x-large" => ParsedDecl::FontSize(RawFontSize::KeywordPx(24)),
                "xx-large" => ParsedDecl::FontSize(RawFontSize::KeywordPx(32)),
                "xxx-large" => ParsedDecl::FontSize(RawFontSize::KeywordPx(48)),
                "smaller" => ParsedDecl::FontSize(RawFontSize::Smaller),
                "larger" => ParsedDecl::FontSize(RawFontSize::Larger),
                _ if v.contains('(') => ParsedDecl::FontRaw,
                _ => match parse_raw_len(v) {
                    Some(rl) if rl.unit != LenUnit::Auto => ParsedDecl::FontSize(RawFontSize::Len(rl)),
                    _ => ParsedDecl::Noop,
                },
            }
        }
        "font" => ParsedDecl::FontRaw,
        "font-weight" => match lv {
            "bold" | "bolder" => ParsedDecl::FontWeight(true),
            "normal" | "lighter" => ParsedDecl::FontWeight(false),
            n => match n.parse::<i32>() {
                Ok(w) => ParsedDecl::FontWeight(w >= 600),
                Err(_) => ParsedDecl::Noop,
            },
        },
        "font-style" => ParsedDecl::FontStyle(lv.starts_with("italic") || lv.starts_with("oblique")),
        "font-family" => ParsedDecl::FontFamily { mono: is_mono(lv) },
        "line-height" => {
            if lv == "normal" {
                ParsedDecl::LineHeightNormal
            } else if let Some(n) = css::parse_number(lv) {
                ParsedDecl::LineHeightFactor(n)
            } else if v.contains('(') {
                ParsedDecl::Raw
            } else {
                match parse_raw_len(v) {
                    Some(rl) if rl.unit != LenUnit::Auto => ParsedDecl::LineHeightLen(rl),
                    _ => ParsedDecl::Noop,
                }
            }
        }
        "text-align" => match lv {
            "center" | "-webkit-center" => ParsedDecl::TextAlign(Align::Center),
            "right" | "end" | "-webkit-right" => ParsedDecl::TextAlign(Align::Right),
            "justify" => ParsedDecl::TextAlign(Align::Justify),
            "left" | "start" => ParsedDecl::TextAlign(Align::Left),
            _ => ParsedDecl::Noop,
        },
        "image-rendering" => match lv {
            "pixelated" | "crisp-edges" => ParsedDecl::PixelatedImages(true),
            "auto" | "smooth" | "high-quality" => ParsedDecl::PixelatedImages(false),
            _ => ParsedDecl::Noop,
        },
        "white-space" | "white-space-collapse" | "text-wrap" | "text-wrap-mode" => match lv {
            "pre" => ParsedDecl::WhiteSpace(WhiteSpace::Pre),
            "nowrap" => ParsedDecl::WhiteSpace(WhiteSpace::NoWrap),
            "pre-wrap" | "break-spaces" | "preserve" => ParsedDecl::WhiteSpace(WhiteSpace::PreWrap),
            "pre-line" => ParsedDecl::WhiteSpace(WhiteSpace::PreLine),
            "normal" | "wrap" | "collapse" => ParsedDecl::WhiteSpace(WhiteSpace::Normal),
            _ => ParsedDecl::Noop,
        },
        "text-decoration" | "text-decoration-line" => {
            let mut bits = 0u8;
            if lv.contains("none") { bits |= 1; }
            if lv.contains("underline") { bits |= 2; }
            if lv.contains("line-through") { bits |= 4; }
            if bits == 0 { ParsedDecl::Noop } else { ParsedDecl::TextDecoration(bits) }
        }
        "text-transform" => ParsedDecl::TextTransform(match lv {
            "uppercase" => Transform::Upper,
            "lowercase" => Transform::Lower,
            "capitalize" => Transform::Capitalize,
            _ => Transform::None,
        }),
        "list-style-type" | "list-style" => {
            let mut last = None;
            for w in lv.split_ascii_whitespace() {
                last = Some(match w {
                    "none" => ListStyle::None,
                    "disc" => ListStyle::Disc,
                    "circle" => ListStyle::Circle,
                    "square" => ListStyle::Square,
                    "decimal" | "decimal-leading-zero" => ListStyle::Decimal,
                    "lower-alpha" | "lower-latin" => ListStyle::LowerAlpha,
                    "upper-alpha" | "upper-latin" => ListStyle::UpperAlpha,
                    "lower-roman" => ListStyle::LowerRoman,
                    "upper-roman" => ListStyle::UpperRoman,
                    _ => continue,
                });
            }
            last.map_or(ParsedDecl::Noop, ParsedDecl::ListStyle)
        }
        "pointer-events" => match lv {
            "none" => ParsedDecl::PointerEvents(0),
            "auto" | "initial" => ParsedDecl::PointerEvents(1),
            "unset" => ParsedDecl::PointerEvents(2),
            _ => ParsedDecl::Noop,
        },
        "visibility" => match lv {
            "visible" | "initial" => ParsedDecl::Visibility(0),
            "hidden" | "collapse" => ParsedDecl::Visibility(1),
            "unset" => ParsedDecl::Visibility(2),
            _ => ParsedDecl::Noop,
        },
        "margin" | "padding" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            let mut raw = [RawLen::AUTO; 4];
            let mut n = 0usize;
            for w in v.split_ascii_whitespace() {
                if n >= 4 { return ParsedDecl::Noop; }
                let Some(l) = parse_raw_len(w) else { return ParsedDecl::Noop };
                raw[n] = l;
                n += 1;
            }
            let Some(sd) = sides(&raw[..n]) else { return ParsedDecl::Noop };
            let vals = [sd[0].val, sd[1].val, sd[2].val, sd[3].val];
            let units = [sd[0].unit, sd[1].unit, sd[2].unit, sd[3].unit];
            if name == "margin" {
                ParsedDecl::Margin4 { vals, units }
            } else {
                ParsedDecl::Padding4 { vals, units }
            }
        }
        "margin-top" | "margin-block-start" => single_len(SingleLenTarget::MarginTop),
        "margin-right" | "margin-inline-end" => single_len(SingleLenTarget::MarginRight),
        "margin-bottom" | "margin-block-end" => single_len(SingleLenTarget::MarginBottom),
        "margin-left" | "margin-inline-start" => single_len(SingleLenTarget::MarginLeft),
        "padding-top" | "padding-block-start" => single_len(SingleLenTarget::PaddingTop),
        "padding-right" | "padding-inline-end" => single_len(SingleLenTarget::PaddingRight),
        "padding-bottom" | "padding-block-end" => single_len(SingleLenTarget::PaddingBottom),
        "padding-left" | "padding-inline-start" => single_len(SingleLenTarget::PaddingLeft),
        "margin-block" | "margin-inline" | "padding-block" | "padding-inline" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            let mut first = None;
            let mut second = None;
            for (i, w) in v.split_ascii_whitespace().enumerate() {
                let Some(l) = parse_raw_len(w) else { return ParsedDecl::Noop };
                if i == 0 { first = Some(l); } else if i == 1 { second = Some(l); }
            }
            let Some(a) = first else { return ParsedDecl::Noop };
            let b = second.unwrap_or(a);
            ParsedDecl::BoxAxis { is_padding: name.starts_with("padding"), block: name.ends_with("block"), a, b }
        }
        "border" => parse_raw_border_shorthand(v, 4),
        "border-top" | "border-right" | "border-bottom" | "border-left"
        | "border-block-start" | "border-block-end" | "border-inline-start" | "border-inline-end" => {
            parse_raw_border_shorthand(v, side_index(name) as u8)
        }
        "border-block" => parse_raw_border_shorthand(v, 5),
        "border-inline" => parse_raw_border_shorthand(v, 6),
        "border-width" => {
            if lv.contains('(') { return ParsedDecl::Raw; }
            let mut raw = [RawBorderWidth { val: 0, tag: u8::MAX }; 4];
            let mut n = 0usize;
            for w in lv.split_ascii_whitespace() {
                if n >= 4 { return ParsedDecl::Noop; }
                let Some(bw) = parse_raw_border_width(w) else { return ParsedDecl::Noop };
                raw[n] = bw;
                n += 1;
            }
            let Some(sd) = sides(&raw[..n]) else { return ParsedDecl::Noop };
            ParsedDecl::BorderWidth4 {
                vals: [sd[0].val, sd[1].val, sd[2].val, sd[3].val],
                tags: [sd[0].tag, sd[1].tag, sd[2].tag, sd[3].tag],
            }
        }
        "border-color" => {
            let mut raw = [RawColor::Fixed(0); 4];
            let mut n = 0usize;
            if !lv.contains('(') {
                for w in lv.split_ascii_whitespace() {
                    if n >= 4 { return ParsedDecl::Noop; }
                    let Some(c) = parse_raw_color(w) else { return ParsedDecl::Noop };
                    raw[n] = c;
                    n += 1;
                }
            } else {
                for w in words(lv) {
                    if n >= 4 { return ParsedDecl::Noop; }
                    let Some(c) = parse_raw_color(w) else { return ParsedDecl::Noop };
                    raw[n] = c;
                    n += 1;
                }
            }
            let Some(sd) = sides(&raw[..n]) else { return ParsedDecl::Noop };
            let mut colors = [0u32; 4];
            let mut mask = 0u8;
            for i in 0..4 {
                match sd[i] {
                    RawColor::Fixed(c) => colors[i] = c,
                    RawColor::CurrentColor => mask |= 1 << i,
                }
            }
            ParsedDecl::BorderColor4 { colors, current_mask: mask }
        }
        "border-style" => if lv == "none" || lv == "hidden" { ParsedDecl::BorderClear } else { ParsedDecl::Noop },
        "border-top-width" | "border-right-width" | "border-bottom-width" | "border-left-width" => {
            if lv.contains('(') { return ParsedDecl::Raw; }
            match parse_raw_border_width(lv) {
                Some(width) => ParsedDecl::BorderWidthSide { side: side_index(name) as u8, width },
                None => ParsedDecl::Noop,
            }
        }
        "border-top-color" | "border-right-color" | "border-bottom-color" | "border-left-color" => {
            match parse_raw_color(lv) {
                Some(color) => ParsedDecl::BorderColorSide { side: side_index(name) as u8, color },
                None => ParsedDecl::Noop,
            }
        }
        "border-radius" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            match v.split_ascii_whitespace().next().and_then(parse_raw_len) {
                Some(len) if len.unit != LenUnit::Auto && len.unit != LenUnit::Pct => {
                    ParsedDecl::SingleLen { target: SingleLenTarget::BorderRadius, len }
                }
                _ => ParsedDecl::Noop,
            }
        }
        "width" => single_len(SingleLenTarget::Width),
        "height" => single_len(SingleLenTarget::Height),
        "min-width" => single_len(SingleLenTarget::MinWidth),
        "max-width" => single_len(SingleLenTarget::MaxWidth),
        "min-height" => single_len(SingleLenTarget::MinHeight),
        "position" => ParsedDecl::Position(match lv {
            "relative" => Position::Relative,
            "absolute" => Position::Absolute,
            "fixed" => Position::Fixed,
            "sticky" | "-webkit-sticky" => Position::Sticky,
            _ => Position::Static,
        }),
        "top" => single_len(SingleLenTarget::InsetTop),
        "right" => single_len(SingleLenTarget::InsetRight),
        "bottom" => single_len(SingleLenTarget::InsetBottom),
        "left" => single_len(SingleLenTarget::InsetLeft),
        "inset" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            let mut ls = [RawLen::AUTO; 4];
            let mut n = 0usize;
            for w in v.split_ascii_whitespace() {
                let l = if w.eq_ignore_ascii_case("auto") { Some(RawLen::AUTO) } else { parse_raw_len(w) };
                if let Some(l) = l {
                    if n < 4 { ls[n] = l; }
                    n += 1;
                }
            }
            if n == 0 { return ParsedDecl::Noop; }
            let t = ls[0];
            let r = if n > 1 { ls[1] } else { t };
            let b = if n > 2 { ls[2] } else { t };
            let l = if n > 3 { ls[3] } else { r };
            ParsedDecl::Inset4 {
                vals: [t.val, r.val, b.val, l.val],
                units: [t.unit, r.unit, b.unit, l.unit],
            }
        }
        "z-index" => ParsedDecl::ZIndex(lv.trim().parse().ok()),
        "clear" => ParsedDecl::Clear(match lv { "left" | "inline-start" => 1, "right" | "inline-end" => 2, "both" => 3, _ => 0 }),
        "overflow" | "overflow-x" | "overflow-y" => ParsedDecl::OverflowClip(lv.split_ascii_whitespace().any(|w| matches!(w, "hidden" | "auto" | "scroll" | "clip"))),
        "float" => ParsedDecl::Float(match lv { "left" => Float::Left, "right" => Float::Right, _ => Float::None }),
        "flex-direction" => ParsedDecl::FlexDirection { column: lv.starts_with("column"), reverse: lv.ends_with("-reverse") },
        "flex-wrap" => ParsedDecl::FlexWrap { wrap: lv == "wrap" || lv == "wrap-reverse", reverse: lv == "wrap-reverse" },
        "flex-flow" => ParsedDecl::FlexFlow {
            column: lv.contains("column"),
            reverse: lv.contains("-reverse"),
            wrap: lv.contains("wrap") && !lv.contains("nowrap"),
            wrap_reverse: lv.contains("wrap-reverse"),
        },
        "flex" => match lv {
            "none" | "initial" => ParsedDecl::Flex { grow: 0, shrink: 100, basis: RawLen::AUTO },
            "auto" => ParsedDecl::Flex { grow: 100, shrink: 100, basis: RawLen::AUTO },
            _ if lv.contains('(') => ParsedDecl::Raw,
            _ => {
                // `<grow> [<shrink>] [<basis>]`; `flex: 1` means a zero basis.
                let mut iter = lv.split_ascii_whitespace();
                let grow = iter.next().and_then(css::parse_number).unwrap_or(0);
                let mut shrink = 100;
                let mut basis = RawLen::ZERO_PX;
                if let Some(second) = iter.next() {
                    if let Some(sh) = css::parse_number(second) { shrink = sh; }
                    else if let Some(l) = parse_raw_len(second) { basis = l; }
                }
                if let Some(third) = iter.next() {
                    if let Some(l) = parse_raw_len(third) { basis = l; }
                }
                ParsedDecl::Flex { grow, shrink, basis }
            }
        },
        "flex-basis" => single_len(SingleLenTarget::FlexBasis),
        "border-collapse" => ParsedDecl::BorderCollapse(lv == "collapse"),
        "border-spacing" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            match v.split_ascii_whitespace().next().and_then(parse_raw_len) {
                Some(len) if len.unit != LenUnit::Auto && len.unit != LenUnit::Pct => {
                    ParsedDecl::SingleLen { target: SingleLenTarget::BorderSpacing, len }
                }
                _ => ParsedDecl::Noop,
            }
        }
        "flex-grow" => ParsedDecl::FlexGrow(css::parse_number(lv).unwrap_or(0)),
        "flex-shrink" => ParsedDecl::FlexShrink(css::parse_number(lv).unwrap_or(100)),
        "order" => match lv.trim().parse::<i32>() {
            Ok(ord) => ParsedDecl::FlexOrder(ord),
            Err(_) => ParsedDecl::Noop,
        },
        "justify-content" => ParsedDecl::Justify(match lv {
            "center" => Justify::Center,
            "flex-end" | "end" | "right" => Justify::End,
            "space-between" => Justify::SpaceBetween,
            "space-around" => Justify::SpaceAround,
            "space-evenly" => Justify::SpaceEvenly,
            _ => Justify::Start,
        }),
        "align-items" => ParsedDecl::AlignItems(match lv {
            "flex-start" | "start" => crate::flexbox_layout::AlignItems::FlexStart,
            "flex-end" | "end" => crate::flexbox_layout::AlignItems::FlexEnd,
            "center" => crate::flexbox_layout::AlignItems::Center,
            "baseline" => crate::flexbox_layout::AlignItems::Baseline,
            _ => crate::flexbox_layout::AlignItems::Stretch,
        }),
        "align-self" => ParsedDecl::AlignSelf(match lv {
            "flex-start" | "start" => crate::flexbox_layout::AlignSelf::FlexStart,
            "flex-end" | "end" => crate::flexbox_layout::AlignSelf::FlexEnd,
            "center" => crate::flexbox_layout::AlignSelf::Center,
            "baseline" => crate::flexbox_layout::AlignSelf::Baseline,
            "stretch" => crate::flexbox_layout::AlignSelf::Stretch,
            _ => crate::flexbox_layout::AlignSelf::Auto,
        }),
        "align-content" => ParsedDecl::AlignContent(match lv {
            "flex-start" | "start" => crate::flexbox_layout::AlignContent::FlexStart,
            "flex-end" | "end" => crate::flexbox_layout::AlignContent::FlexEnd,
            "center" => crate::flexbox_layout::AlignContent::Center,
            "space-between" => crate::flexbox_layout::AlignContent::SpaceBetween,
            "space-around" => crate::flexbox_layout::AlignContent::SpaceAround,
            _ => crate::flexbox_layout::AlignContent::Stretch,
        }),
        "container-type" => match crate::container_queries::ContainerType::parse(lv) {
            Some(ct) => ParsedDecl::ContainerType(ct),
            None => ParsedDecl::Noop,
        },
        "grid-auto-flow" => ParsedDecl::GridAutoFlow(match (lv.contains("column"), lv.contains("dense")) {
            (false, false) => crate::grid::AutoFlow::Row,
            (true, false) => crate::grid::AutoFlow::Column,
            (false, true) => crate::grid::AutoFlow::RowDense,
            (true, true) => crate::grid::AutoFlow::ColumnDense,
        }),
        "grid-column" | "grid-row" => {
            let mut g = GridPlace::default();
            if let Some((a, b)) = v.split_once('/') {
                grid_line(a, &mut g, true);
                grid_line(b.split('/').next().unwrap_or(""), &mut g, false);
            } else {
                grid_line(v, &mut g, true);
            }
            if name == "grid-column" { ParsedDecl::GridColumn(g) } else { ParsedDecl::GridRow(g) }
        }
        "grid-column-start" | "grid-column-end" | "grid-row-start" | "grid-row-end" => {
            let t = lv.trim();
            let is_row = name.starts_with("grid-row");
            let is_start = name.ends_with("start");
            if let Some(n) = t.strip_prefix("span").and_then(|n| n.trim().parse::<i32>().ok()) {
                ParsedDecl::GridLine { is_row, is_start, is_span: true, val: n.clamp(1, 1000) }
            } else if let Ok(n) = t.parse::<i32>() {
                if n != 0 { ParsedDecl::GridLine { is_row, is_start, is_span: false, val: n } } else { ParsedDecl::Noop }
            } else {
                ParsedDecl::Noop
            }
        }
        "transform" => {
            if lv == "none" {
                ParsedDecl::TransformNone
            } else if !lv.contains("calc(") && !lv.contains("min(") && !lv.contains("max(") && !lv.contains("clamp(") {
                // Fast path for single translate/translateX/translateY/translate3d calls.
                let trimmed = lv.trim();
                if let Some((fn_name, args)) = trimmed.strip_suffix(')').and_then(|f| f.split_once('(')) {
                    if !args.contains('(') && !args.contains(')') {
                        let parse_opt = |s: &str| parse_raw_len(s);
                        let mut parts = args.split(',');
                        let p0 = parts.next().map(str::trim);
                        let p1 = parts.next().map(str::trim);
                        match fn_name {
                            "translate" | "translate3d" => {
                                let x = p0.and_then(parse_opt).unwrap_or(RawLen::ZERO_PX);
                                let y = p1.and_then(parse_opt).unwrap_or(RawLen::ZERO_PX);
                                ParsedDecl::Translate2 { x, y, clear_linear: true }
                            }
                            "translatex" => {
                                let x = p0.and_then(parse_opt).unwrap_or(RawLen::ZERO_PX);
                                ParsedDecl::Translate2 { x, y: RawLen::ZERO_PX, clear_linear: true }
                            }
                            "translatey" => {
                                let y = p0.and_then(parse_opt).unwrap_or(RawLen::ZERO_PX);
                                ParsedDecl::Translate2 { x: RawLen::ZERO_PX, y, clear_linear: true }
                            }
                            _ => ParsedDecl::Raw,
                        }
                    } else {
                        ParsedDecl::Raw
                    }
                } else {
                    ParsedDecl::Raw
                }
            } else {
                ParsedDecl::Raw
            }
        }
        "translate" => {
            if !v.contains('(') {
                let mut iter = v.split_ascii_whitespace();
                let x = iter.next().and_then(parse_raw_len).unwrap_or(RawLen::ZERO_PX);
                let y = iter.next().and_then(parse_raw_len).unwrap_or(RawLen::ZERO_PX);
                ParsedDecl::Translate2 { x, y, clear_linear: false }
            } else {
                ParsedDecl::Raw
            }
        }
        "gap" | "column-gap" | "grid-gap" | "grid-column-gap" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            let set_row = matches!(name, "gap" | "grid-gap");
            let mut first = None;
            let mut last = None;
            for w in v.split_ascii_whitespace() {
                if first.is_none() { first = Some(w); }
                last = Some(w);
            }
            let px_raw = |opt: Option<&str>| {
                opt.and_then(parse_raw_len)
                    .filter(|l| l.unit != LenUnit::Auto && l.unit != LenUnit::Pct)
                    .unwrap_or(RawLen::AUTO)
            };
            ParsedDecl::Gap { set_row, row: if set_row { px_raw(first) } else { RawLen::AUTO }, col: px_raw(last) }
        }
        "row-gap" | "grid-row-gap" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            match parse_raw_len(v) {
                Some(len) if len.unit != LenUnit::Auto && len.unit != LenUnit::Pct => {
                    ParsedDecl::SingleLen { target: SingleLenTarget::RowGap, len }
                }
                _ => ParsedDecl::Noop,
            }
        }
        "opacity" => {
            let n = match lv.strip_suffix('%') {
                Some(p) => css::parse_number(p).map(|p| p / 100),
                None => css::parse_number(lv),
            };
            match n {
                Some(n) => ParsedDecl::Opacity((n.clamp(0, 100) * 255 / 100) as u8),
                None => ParsedDecl::Noop,
            }
        }
        "box-sizing" => ParsedDecl::BoxSizingBorder(lv == "border-box"),
        "letter-spacing" => {
            if v.contains('(') { return ParsedDecl::Raw; }
            let len = match parse_raw_len(v) {
                Some(l) if l.unit != LenUnit::Auto && l.unit != LenUnit::Pct => l,
                _ => RawLen::ZERO_PX,
            };
            ParsedDecl::SingleLen { target: SingleLenTarget::LetterSpacing, len }
        }
        "vertical-align" => ParsedDecl::VerticalSuper(match lv { "super" | "text-top" => 1, "sub" | "text-bottom" => -1, _ => 0 }),
        "rotate" | "scale" | "transform-origin" | "box-shadow"
        | "animation" | "animation-name" | "animation-duration" | "animation-delay"
        | "animation-iteration-count" | "animation-direction" | "animation-timing-function" | "animation-fill-mode"
        | "transition" | "transition-property" | "transition-duration" | "transition-delay" | "transition-timing-function"
        | "grid-template-columns" | "grid-template" | "grid-template-areas"
        | "grid-area"
        | "grid-template-rows" | "grid-auto-rows" | "grid-auto-columns"
        | "container-name" | "container" => ParsedDecl::Raw,
        _ => ParsedDecl::Noop,
    }
}

#[inline]
fn apply_inherit_prop(s: &mut Style, prop: InheritProp, p: &Style) {
    match prop {
        InheritProp::Color => s.color = p.color,
        InheritProp::PointerEvents => s.pointer_events = p.pointer_events,
        InheritProp::Visibility => s.hidden = p.hidden,
        InheritProp::Background => s.background = p.background,
        InheritProp::FontSize => s.font_size = p.font_size,
        InheritProp::FontWeight => s.bold = p.bold,
        InheritProp::FontFamily => { s.mono = p.mono; s.family = p.family; }
        InheritProp::Display => s.display = p.display,
        InheritProp::Width => s.width = p.width,
        InheritProp::TextAlign => s.align = p.align,
    }
}

#[inline]
fn apply_parsed_font(
    s: &mut Style,
    pd: ParsedDecl,
    gid: usize,
    decl_idx: usize,
    sheets: &CascadeSheets<'_>,
    index: &CascadeIndex,
    ctx: &Ctx,
    var_buf: &mut String,
    key_buf: &mut String,
    lower_buf: &mut String,
) {
    match pd {
        ParsedDecl::FontSize(rfs) => {
            let parent = ctx.parent.font_size;
            let px = match rfs {
                RawFontSize::KeywordPx(k) => zoomed_with(k as i32, ctx.zoom),
                RawFontSize::Smaller => parent * 5 / 6,
                RawFontSize::Larger => parent * 6 / 5,
                RawFontSize::Len(rl) => match resolve_raw_len(rl, parent, ctx) {
                    Len::Px(p) => p,
                    Len::Pct(p) => (parent as i64 * p as i64 / 10000).clamp(1, 400) as i32,
                    Len::Mix(px, p) => (px as i64 + parent as i64 * p as i64 / 10000).clamp(1, 400) as i32,
                    Len::Auto => return,
                },
            };
            s.font_size = px.clamp(1, 400);
        }
        ParsedDecl::Inherit(InheritProp::FontSize) => s.font_size = ctx.parent.font_size,
        ParsedDecl::FontRaw => {
            let (si, ri) = index.rule_sheet_idx[gid];
            let d = &sheets.get(si as usize).rules[ri as usize].declarations[decl_idx];
            apply_name_val(s, &d.name, &d.value, ctx, true, lower_buf);
        }
        ParsedDecl::Var => {
            let (si, ri) = index.rule_sheet_idx[gid];
            let d = &sheets.get(si as usize).rules[ri as usize].declarations[decl_idx];
            if d.name == "font-size" || d.name == "font" {
                var_buf.clear();
                if substitute_vars_into(&d.value, &s.vars, 0, var_buf, key_buf) {
                    apply_name_val(s, &d.name, var_buf, ctx, true, lower_buf);
                }
            }
        }
        _ => {}
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_parsed(
    s: &mut Style,
    pd: ParsedDecl,
    gid: usize,
    decl_idx: usize,
    sheets: &CascadeSheets<'_>,
    index: &CascadeIndex,
    ctx: &Ctx,
    bg_clip_text: &mut bool,
    var_buf: &mut String,
    key_buf: &mut String,
    lower_buf: &mut String,
) {
    match pd {
        ParsedDecl::Noop | ParsedDecl::CustomProp | ParsedDecl::FontSize(_) | ParsedDecl::FontRaw => {}
        ParsedDecl::Inherit(prop) => apply_inherit_prop(s, prop, ctx.parent),
        ParsedDecl::BgClipText(is_text) => *bg_clip_text = is_text,
        ParsedDecl::Display(d, flow_root) => {
            if flow_root { s.overflow_clip = true; }
            s.display = d;
        }
        ParsedDecl::Color(c) => s.color = resolve_raw_color(c, ctx.parent.color),
        ParsedDecl::BgColor(c) => s.background = resolve_raw_color(c, s.color),
        ParsedDecl::FontWeight(b) => s.bold = b,
        ParsedDecl::FontStyle(i) => s.italic = i,
        ParsedDecl::FontFamily { mono } => {
            s.mono = mono;
            s.family = if HAS_WEB_FONTS.load(core::sync::atomic::Ordering::Acquire) {
                let (si, ri) = index.rule_sheet_idx[gid];
                family_of(&sheets.get(si as usize).rules[ri as usize].declarations[decl_idx].value)
            } else {
                0
            };
        }
        ParsedDecl::LineHeightNormal => s.line_height = 0,
        ParsedDecl::LineHeightFactor(n) => s.line_height = (s.font_size as i64 * n as i64 / 100).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        ParsedDecl::LineHeightLen(rl) => match resolve_raw_len(rl, s.font_size, ctx) {
            Len::Px(p) => s.line_height = p,
            Len::Pct(p) => s.line_height = (s.font_size as i64 * p as i64 / 10000).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            _ => {}
        },
        ParsedDecl::TextAlign(a) => s.align = a,
        ParsedDecl::PixelatedImages(p) => s.pixelated_images = p,
        ParsedDecl::WhiteSpace(ws) => s.white_space = ws,
        ParsedDecl::TextDecoration(bits) => {
            if (bits & 1) != 0 { s.underline = false; s.strike = false; }
            if (bits & 2) != 0 { s.underline = true; }
            if (bits & 4) != 0 { s.strike = true; }
        }
        ParsedDecl::TextTransform(t) => s.transform = t,
        ParsedDecl::ListStyle(ls) => s.list_style = ls,
        ParsedDecl::PointerEvents(m) => s.pointer_events = match m { 0 => false, 1 => true, _ => ctx.parent.pointer_events },
        ParsedDecl::Visibility(m) => s.hidden = match m { 0 => false, 1 => true, _ => ctx.parent.hidden },
        ParsedDecl::Margin4 { vals, units } => {
            let fs = s.font_size;
            s.margin = [
                resolve_raw_len(RawLen { val: vals[0], unit: units[0] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[1], unit: units[1] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[2], unit: units[2] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[3], unit: units[3] }, fs, ctx),
            ];
        }
        ParsedDecl::Padding4 { vals, units } => {
            let fs = s.font_size;
            let nz = |l: Len| if l == Len::Auto { Len::Px(0) } else { l };
            s.padding = [
                nz(resolve_raw_len(RawLen { val: vals[0], unit: units[0] }, fs, ctx)),
                nz(resolve_raw_len(RawLen { val: vals[1], unit: units[1] }, fs, ctx)),
                nz(resolve_raw_len(RawLen { val: vals[2], unit: units[2] }, fs, ctx)),
                nz(resolve_raw_len(RawLen { val: vals[3], unit: units[3] }, fs, ctx)),
            ];
        }
        ParsedDecl::Inset4 { vals, units } => {
            let fs = s.font_size;
            s.inset = [
                resolve_raw_len(RawLen { val: vals[0], unit: units[0] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[1], unit: units[1] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[2], unit: units[2] }, fs, ctx),
                resolve_raw_len(RawLen { val: vals[3], unit: units[3] }, fs, ctx),
            ];
        }
        ParsedDecl::BoxAxis { is_padding, block, a, b } => {
            let fs = s.font_size;
            let mut la = resolve_raw_len(a, fs, ctx);
            let mut lb = resolve_raw_len(b, fs, ctx);
            let (i, j) = if block { (TOP, BOTTOM) } else { (LEFT, RIGHT) };
            if is_padding {
                if la == Len::Auto { la = Len::Px(0); }
                if lb == Len::Auto { lb = Len::Px(0); }
                s.padding[i] = la;
                s.padding[j] = lb;
            } else {
                s.margin[i] = la;
                s.margin[j] = lb;
            }
        }
        ParsedDecl::SingleLen { target, len } => {
            let l = resolve_raw_len(len, s.font_size, ctx);
            match target {
                SingleLenTarget::Width => s.width = l,
                SingleLenTarget::Height => s.height = l,
                SingleLenTarget::MinWidth => s.min_width = l,
                SingleLenTarget::MaxWidth => s.max_width = l,
                SingleLenTarget::MinHeight => s.min_height = l,
                SingleLenTarget::FlexBasis => s.flex_basis = l,
                SingleLenTarget::InsetTop => s.inset[TOP] = l,
                SingleLenTarget::InsetRight => s.inset[RIGHT] = l,
                SingleLenTarget::InsetBottom => s.inset[BOTTOM] = l,
                SingleLenTarget::InsetLeft => s.inset[LEFT] = l,
                SingleLenTarget::MarginTop => s.margin[TOP] = l,
                SingleLenTarget::MarginRight => s.margin[RIGHT] = l,
                SingleLenTarget::MarginBottom => s.margin[BOTTOM] = l,
                SingleLenTarget::MarginLeft => s.margin[LEFT] = l,
                SingleLenTarget::PaddingTop => s.padding[TOP] = if l == Len::Auto { Len::Px(0) } else { l },
                SingleLenTarget::PaddingRight => s.padding[RIGHT] = if l == Len::Auto { Len::Px(0) } else { l },
                SingleLenTarget::PaddingBottom => s.padding[BOTTOM] = if l == Len::Auto { Len::Px(0) } else { l },
                SingleLenTarget::PaddingLeft => s.padding[LEFT] = if l == Len::Auto { Len::Px(0) } else { l },
                SingleLenTarget::BorderRadius => if let Len::Px(p) = l { s.radius = p.max(0); },
                SingleLenTarget::RowGap => if let Len::Px(p) = l { s.row_gap = p; },
                SingleLenTarget::LetterSpacing => s.letter_spacing = match l { Len::Px(p) => p, _ => 0 },
                SingleLenTarget::BorderSpacing => if let Len::Px(p) = l { s.border_spacing = Some(p); },
            }
        }
        ParsedDecl::Border { target, visible, width, color } => {
            let w = if visible { resolve_raw_border_width(width, s.font_size, ctx) } else { 0 };
            let c = resolve_raw_color(color, s.color);
            match target {
                0..=3 => {
                    let i = target as usize;
                    s.border[i] = w;
                    s.border_color[i] = c;
                }
                4 => { s.border = [w; 4]; s.border_color = [c; 4]; }
                5 => { s.border[TOP] = w; s.border[BOTTOM] = w; s.border_color[TOP] = c; s.border_color[BOTTOM] = c; }
                _ => { s.border[LEFT] = w; s.border[RIGHT] = w; s.border_color[LEFT] = c; s.border_color[RIGHT] = c; }
            }
        }
        ParsedDecl::BorderClear => s.border = [0; 4],
        ParsedDecl::BorderWidth4 { vals, tags } => {
            let fs = s.font_size;
            s.border = [
                resolve_raw_border_width(RawBorderWidth { val: vals[0], tag: tags[0] }, fs, ctx),
                resolve_raw_border_width(RawBorderWidth { val: vals[1], tag: tags[1] }, fs, ctx),
                resolve_raw_border_width(RawBorderWidth { val: vals[2], tag: tags[2] }, fs, ctx),
                resolve_raw_border_width(RawBorderWidth { val: vals[3], tag: tags[3] }, fs, ctx),
            ];
        }
        ParsedDecl::BorderColor4 { colors, current_mask } => {
            let cur = s.color;
            s.border_color = [
                if (current_mask & 1) != 0 { cur } else { colors[0] },
                if (current_mask & 2) != 0 { cur } else { colors[1] },
                if (current_mask & 4) != 0 { cur } else { colors[2] },
                if (current_mask & 8) != 0 { cur } else { colors[3] },
            ];
        }
        ParsedDecl::BorderWidthSide { side, width } => {
            s.border[side as usize] = resolve_raw_border_width(width, s.font_size, ctx);
        }
        ParsedDecl::BorderColorSide { side, color } => {
            s.border_color[side as usize] = resolve_raw_color(color, s.color);
        }
        ParsedDecl::Position(p) => s.position = p,
        ParsedDecl::ZIndex(z) => s.z_index = z,
        ParsedDecl::Clear(c) => s.clear = c,
        ParsedDecl::OverflowClip(c) => s.overflow_clip = c,
        ParsedDecl::Float(f) => s.float = f,
        ParsedDecl::FlexDirection { column, reverse } => { s.flex_column = column; s.flex_reverse = reverse; }
        ParsedDecl::FlexWrap { wrap, reverse } => { s.flex_wrap = wrap; s.flex_wrap_reverse = reverse; }
        ParsedDecl::FlexFlow { column, reverse, wrap, wrap_reverse } => {
            s.flex_column = column;
            s.flex_reverse = reverse;
            s.flex_wrap = wrap;
            s.flex_wrap_reverse = wrap_reverse;
        }
        ParsedDecl::FlexGrow(g) => s.flex_grow = g,
        ParsedDecl::FlexShrink(sh) => s.flex_shrink = sh,
        ParsedDecl::FlexOrder(ord) => s.flex_order = ord,
        ParsedDecl::Flex { grow, shrink, basis } => {
            s.flex_grow = grow;
            s.flex_shrink = shrink;
            s.flex_basis = resolve_raw_len(basis, s.font_size, ctx);
        }
        ParsedDecl::BorderCollapse(c) => s.border_collapse = c,
        ParsedDecl::Justify(j) => s.justify = j,
        ParsedDecl::AlignItems(a) => {
            s.align_center = a == crate::flexbox_layout::AlignItems::Center;
            s.align_items = a;
        }
        ParsedDecl::AlignSelf(a) => s.align_self = a,
        ParsedDecl::AlignContent(a) => s.align_content = a,
        ParsedDecl::ContainerType(ct) => s.container_type = ct,
        ParsedDecl::GridAutoFlow(f) => s.grid_auto_flow = f,
        ParsedDecl::GridColumn(g) => s.grid_column = g,
        ParsedDecl::GridRow(g) => s.grid_row = g,
        ParsedDecl::GridLine { is_row, is_start, is_span, val } => {
            let target = if is_row { &mut s.grid_row } else { &mut s.grid_column };
            if is_span { target.span = val; } else if is_start { target.start = val; } else { target.end = val; }
        }
        ParsedDecl::TransformNone => { s.translate = None; s.linear = None; }
        ParsedDecl::Translate2 { x, y, clear_linear } => {
            let lx = resolve_raw_len(x, s.font_size, ctx);
            let ly = resolve_raw_len(y, s.font_size, ctx);
            s.translate = (lx != Len::Px(0) || ly != Len::Px(0)).then_some((lx, ly));
            if clear_linear { s.linear = None; }
        }
        ParsedDecl::Gap { set_row, row, col } => {
            let fs = s.font_size;
            if col.unit != LenUnit::Auto {
                if let Len::Px(p) = resolve_raw_len(col, fs, ctx) { s.gap = p; }
            }
            if set_row && row.unit != LenUnit::Auto {
                if let Len::Px(p) = resolve_raw_len(row, fs, ctx) { s.row_gap = p; }
            }
        }
        ParsedDecl::Opacity(o) => s.opacity = o,
        ParsedDecl::BoxSizingBorder(b) => s.box_sizing_border = b,
        ParsedDecl::VerticalSuper(v) => s.vertical_super = v,
        ParsedDecl::Raw => {
            let (si, ri) = index.rule_sheet_idx[gid];
            let d = &sheets.get(si as usize).rules[ri as usize].declarations[decl_idx];
            apply_name_val(s, &d.name, &d.value, ctx, false, lower_buf);
        }
        ParsedDecl::Var => {
            let (si, ri) = index.rule_sheet_idx[gid];
            let d = &sheets.get(si as usize).rules[ri as usize].declarations[decl_idx];
            var_buf.clear();
            if substitute_vars_into(&d.value, &s.vars, 0, var_buf, key_buf) {
                if d.name == "background-clip" || d.name == "-webkit-background-clip" {
                    *bg_clip_text = var_buf.trim().eq_ignore_ascii_case("text");
                } else {
                    apply_name_val(s, &d.name, var_buf, ctx, false, lower_buf);
                }
            }
        }
    }
}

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
    let z = ctx.zoom as i64;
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
    if let Some(n) = num {
        return if px == 0 && pct == 0 {
            Some(Len::Px(n.clamp(i32::MIN as i64, i32::MAX as i64) as i32))
        } else {
            None
        };
    }
    let px = px.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let pct = pct.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    Some(match (px, pct) { (p, 0) => Len::Px(p), (0, q) => Len::Pct(q), (p, q) => Len::Mix(p, q) })
}

/// A calc value: pixels, hundredths of a percent, or (when `Some`) a plain number
/// (hundredths, for `*` and `/`).
type CalcV = (i64, i64, Option<i64>);

fn calc_tokens<'a>(t: &'a str) -> Option<Vec<&'a str>> {
    let mut out = Vec::with_capacity(8);
    let b = t.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() { i += 1; continue; }
        if matches!(c, b'(' | b')' | b'*' | b'/' | b',') { out.push(&t[i..i + 1]); i += 1; continue; }
        // + and - are operators between whitespace; otherwise a number's sign.
        if (c == b'+' || c == b'-') && (i + 1 >= b.len() || b[i + 1].is_ascii_whitespace()) { out.push(&t[i..i + 1]); i += 1; continue; }
        let st = i;
        let mut depth = 0usize;
        while i < b.len() {
            let d = b[i];
            if d == b'(' { depth += 1; } else if d == b')' { if depth == 0 { break; } depth -= 1; }
            else if depth == 0 && (d.is_ascii_whitespace() || matches!(d, b'*' | b'/' | b',')) { break; }
            i += 1;
        }
        if i == st { return None; }
        out.push(&t[st..i]);
    }
    Some(out)
}

fn calc_sum(t: &[&str], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let mut v = calc_product(t, at, s, ctx, depth)?;
    while let Some(&op) = t.get(*at).filter(|&&o| o == "+" || o == "-") {
        *at += 1;
        let w = calc_product(t, at, s, ctx, depth)?;
        let k: i64 = if op == "+" { 1 } else { -1 };
        v = match (v.2, w.2) {
            (Some(a), Some(b)) => (0, 0, Some(a.saturating_add(k.saturating_mul(b)))),
            (None, None) => (v.0.saturating_add(k.saturating_mul(w.0)), v.1.saturating_add(k.saturating_mul(w.1)), None),
            // `0` mixes with lengths.
            (Some(0), None) => (k.saturating_mul(w.0), k.saturating_mul(w.1), None),
            (None, Some(0)) => v,
            _ => return None,
        };
    }
    Some(v)
}

fn calc_product(t: &[&str], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let mut v = calc_atom(t, at, s, ctx, depth)?;
    while let Some(&op) = t.get(*at).filter(|&&o| o == "*" || o == "/") {
        *at += 1;
        let w = calc_atom(t, at, s, ctx, depth)?;
        v = match (op, v.2, w.2) {
            ("*", Some(a), Some(b)) => (0, 0, Some(a.saturating_mul(b) / 100)),
            ("*", None, Some(b)) => (v.0.saturating_mul(b) / 100, v.1.saturating_mul(b) / 100, None),
            ("*", Some(a), None) => (w.0.saturating_mul(a) / 100, w.1.saturating_mul(a) / 100, None),
            ("/", Some(a), Some(b)) if b != 0 => (0, 0, Some(a.saturating_mul(100) / b)),
            ("/", None, Some(b)) if b != 0 => (v.0.saturating_mul(100) / b, v.1.saturating_mul(100) / b, None),
            _ => return None,
        };
    }
    Some(v)
}

#[inline]
fn strip_fn_ci<'a>(tok: &'a str, prefix_lower: &str) -> Option<&'a str> {
    let n = prefix_lower.len();
    if tok.len() > n && tok.ends_with(')') && tok.as_bytes()[..n].eq_ignore_ascii_case(prefix_lower.as_bytes()) {
        Some(&tok[n..tok.len() - 1])
    } else {
        None
    }
}

fn calc_atom(t: &[&str], at: &mut usize, s: &Style, ctx: &Ctx, depth: u8) -> Option<CalcV> {
    let tok = *t.get(*at)?;
    *at += 1;
    if tok == "(" {
        let v = calc_sum(t, at, s, ctx, depth.checked_sub(1)?)?;
        if t.get(*at).copied() != Some(")") { return None; }
        *at += 1;
        return Some(v);
    }
    if tok.ends_with(')') && tok.contains('(') {
        if let Some(inner) = strip_fn_ci(tok, "calc(") {
            let toks = calc_tokens(inner)?;
            let mut i = 0;
            let v = calc_sum(&toks, &mut i, s, ctx, depth.checked_sub(1)?)?;
            return (i == toks.len()).then_some(v);
        }
        for f in ["min(", "max(", "clamp("] {
            if let Some(inner) = strip_fn_ci(tok, f) {
                // Without the base they are relative to, mixed arguments take the first;
                // plain lengths compare.
                let toks = calc_tokens(inner)?;
                let mut args = Vec::with_capacity(3);
                let mut i = 0;
                loop {
                    args.push(calc_sum(&toks, &mut i, s, ctx, depth.checked_sub(1)?)?);
                    match toks.get(i).copied() { Some(",") => i += 1, None => break, _ => return None }
                }
                let all_px = args.iter().all(|a| a.1 == 0 && a.2.is_none());
                if !all_px { return args.first().copied(); }
                let px: Vec<i64> = args.iter().map(|a| a.0).collect();
                return Some((match f { "min(" => *px.iter().min()?, "max(" => *px.iter().max()?, _ => if px.len() == 3 { px[1].clamp(px[0], px[2].max(px[0])) } else { return None } }, 0, None));
            }
        }
    }
    if let Ok(n) = tok.parse::<f64>() {
        if !n.is_finite() { return None; }
        let scaled = n * 100.0;
        if !scaled.is_finite() { return None; }
        return Some((0, 0, Some(scaled.clamp(i64::MIN as f64 / 2.0, i64::MAX as f64 / 2.0) as i64)));
    }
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
    let px = if vt.eq_ignore_ascii_case("xx-small") { zoomed_with(9, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("x-small") { zoomed_with(10, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("small") { zoomed_with(13, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("medium") { zoomed_with(16, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("large") { zoomed_with(18, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("x-large") { zoomed_with(24, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("xx-large") { zoomed_with(32, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("xxx-large") { zoomed_with(48, ctx.zoom) }
    else if vt.eq_ignore_ascii_case("smaller") { parent * 5 / 6 }
    else if vt.eq_ignore_ascii_case("larger") { parent * 6 / 5 }
    else {
        let saved = s.font_size;
        s.font_size = parent;
        let parsed = parse_len(vt, s, ctx);
        s.font_size = saved;
        match parsed? {
            Len::Px(p) => p,
            Len::Pct(p) => (parent as i64 * p as i64 / 10000).clamp(1, 400) as i32,
            Len::Mix(px, p) => (px as i64 + parent as i64 * p as i64 / 10000).clamp(1, 400) as i32,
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
    let mut out = String::new();
    let mut key_buf = String::new();
    substitute_vars_into(v, vars, depth, &mut out, &mut key_buf).then_some(out)
}

/// Zero-alloc `var()` expansion into caller-owned scratch buffers `out` and `key_buf`.
/// Returns `false` (leaving `out` truncated back to its starting length) on missing
/// variable without fallback, malformed syntax, or recursion depth > 16.
fn substitute_vars_into(
    v: &str,
    vars: &BTreeMap<String, String>,
    depth: u32,
    out: &mut String,
    key_buf: &mut String,
) -> bool {
    if !v.contains("var(") {
        out.push_str(v);
        return true;
    }
    if depth > 16 {
        return false;
    }
    let saved = out.len();
    let mut rest = v;
    while let Some(at) = rest.find("var(") {
        out.push_str(&rest[..at]);
        let body = &rest[at + 4..];
        let mut level = 1;
        let mut end = None;
        for (i, c) in body.char_indices() {
            match c {
                '(' => level += 1,
                ')' => {
                    level -= 1;
                    if level == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            out.truncate(saved);
            return false;
        };
        let inner = &body[..end];
        let (name, fallback) = match inner.split_once(',') {
            Some((n, f)) => (n.trim(), Some(f.trim())),
            None => (inner.trim(), None),
        };
        let raw_name = name.strip_prefix("--").unwrap_or(name);
        let found: Option<&str> = if !raw_name.bytes().any(|b| b.is_ascii_uppercase()) {
            vars.get(raw_name).map(String::as_str)
        } else {
            key_buf.clear();
            key_buf.push_str(raw_name);
            key_buf.make_ascii_lowercase();
            vars.get(key_buf.as_str()).map(String::as_str)
        };
        if let Some(val) = found {
            if !substitute_vars_into(val, vars, depth + 1, out, key_buf) {
                out.truncate(saved);
                return false;
            }
        } else {
            let Some(fb) = fallback else {
                out.truncate(saved);
                return false;
            };
            let mark = out.len();
            if !substitute_vars_into(fb, vars, depth + 1, out, key_buf) {
                out.truncate(saved);
                return false;
            }
            if out[mark..].contains("var(") {
                let pasted = String::from(&out[mark..]);
                out.truncate(mark);
                if !substitute_vars_into(&pasted, vars, depth + 1, out, key_buf) {
                    out.truncate(saved);
                    return false;
                }
            }
        }
        rest = &body[end + 1..];
    }
    out.push_str(rest);
    true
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
    let has_running = !before.running.is_empty();
    let mut values = Vec::with_capacity(TRANSITIONED.len());
    for (i, name) in TRANSITIONED.iter().enumerate() {
        let value = computed_text(own, name);
        let t = timing_of[i];
        // Most properties of most elements are not transitioning: only compare.
        let key = || (node, String::from(*name));
        let mut run = if t.is_some() && has_running { before.running.get(&key()).cloned() } else { None };
        if let (Some(prev), Some(t)) = (prev_values.and_then(|v| v.get(i)), t) {
            if *prev != value && t.duration_ms > 0 {
                // From what is on screen now (mid-way through a running one).
                let from = run.as_ref().and_then(|r| progress(r, now).map(|p| interpolate(&r.from, &r.to, p))).unwrap_or_else(|| prev.clone());
                run = Some(Running { from, to: value.clone(), start: (now as i64 + t.delay_ms as i64).max(0) as u64, duration_ms: t.duration_ms, timing: t.timing });
            }
        }
        if let Some(r) = run.filter(|r| r.to == value && timing_of[i].is_some()) {
            if now < r.start.saturating_add(r.duration_ms as u64) {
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
    v.strip_suffix('s').and_then(css::parse_number).map(|n| n.saturating_mul(10))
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
    let t = (now_ms.min(i64::MAX as u64) as i64).saturating_sub(a.delay_ms as i64);
    let dur = a.duration_ms as i64;
    let total = if a.iterations == u32::MAX { i64::MAX } else { dur.saturating_mul(a.iterations as i64) / 100 };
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
    let num = |u: &str| v.strip_suffix(u).and_then(|n| n.trim().parse::<f32>().ok()).filter(|x| x.is_finite());
    const PI: f32 = core::f32::consts::PI;
    num("deg").map(|d| d * PI / 180.0).or_else(|| num("grad").map(|g| g * PI / 200.0)).or_else(|| num("rad"))
        .or_else(|| num("turn").map(|t| t * 2.0 * PI)).or_else(|| (v == "0").then_some(0.0))
}

/// sin and cos without a maths library: reduced to [-pi/4, pi/4], then series.
pub fn sin_cos(a: f32) -> (f32, f32) {
    if !a.is_finite() { return (0.0, 1.0); }
    const PI: f32 = core::f32::consts::PI;
    const TWO_PI: f32 = 2.0 * PI;
    let a = if a.abs() > 1e6 { a % TWO_PI } else { a };
    let q = (a / (PI / 2.0) + if a >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let r = a - q as f32 * (PI / 2.0);
    let r2 = r * r;
    let s = r * (1.0 - r2 / 6.0 * (1.0 - r2 / 20.0 * (1.0 - r2 / 42.0 * (1.0 - r2 / 72.0))));
    let c = 1.0 - r2 / 2.0 * (1.0 - r2 / 12.0 * (1.0 - r2 / 30.0 * (1.0 - r2 / 56.0)));
    match q.rem_euclid(4) { 0 => (s, c), 1 => (c, -s), 2 => (-s, -c), _ => (-c, s) }
}

/// One rotate/scale/skew function as a linear map.
fn linear_fn(name: &str, args: &str) -> Option<[f32; 4]> {
    let mut a = [""; 4];
    let mut n = 0usize;
    for part in args.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if n < a.len() { a[n] = part; }
        n += 1;
    }
    let a = &a[..n.min(4)];
    let num = |i: usize| {
        a.get(i).and_then(|v| {
            v.strip_suffix('%')
                .map_or_else(|| v.parse::<f32>().ok(), |p| p.parse::<f32>().ok().map(|p| p / 100.0))
                .filter(|x| x.is_finite())
        })
    };
    let tan = |t: f32| { let (s, c) = sin_cos(t); if c.abs() < 1e-6 { None } else { Some(s / c) } };
    Some(match name {
        "rotate" | "rotatez" => { let (s, c) = sin_cos(angle(*a.first()?)?); [c, s, -s, c] }
        "scale" => { let x = num(0)?; [x, 0.0, 0.0, num(1).unwrap_or(x)] }
        "scale3d" => [num(0)?, 0.0, 0.0, num(1)?],
        "scalex" => [num(0)?, 0.0, 0.0, 1.0],
        "scaley" => [1.0, 0.0, 0.0, num(0)?],
        "skew" => [1.0, a.get(1).and_then(|v| angle(v)).map_or(Some(0.0), tan)?, tan(angle(*a.first()?)?)?, 1.0],
        "skewx" => [1.0, 0.0, tan(angle(*a.first()?)?)?, 1.0],
        "skewy" => [1.0, tan(angle(*a.first()?)?)?, 0.0, 1.0],
        _ => return None,
    })
}

fn words(v: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (i, c) in v.char_indices() {
        match c {
            '(' => { depth += 1; if start.is_none() { start = Some(i); } }
            ')' => depth = depth.saturating_sub(1),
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
    let mut handle = |w: &str| {
        let mut stack_buf = [0u8; 32];
        let owned;
        let lw: &str = if !w.bytes().any(|b| b.is_ascii_uppercase()) {
            w
        } else if w.len() <= stack_buf.len() {
            for (dst, &src) in stack_buf.iter_mut().zip(w.as_bytes()) { *dst = src.to_ascii_lowercase(); }
            core::str::from_utf8(&stack_buf[..w.len()]).unwrap_or(w)
        } else {
            owned = w.to_ascii_lowercase();
            owned.as_str()
        };
        if matches!(lw, "none" | "hidden") { visible = false; }
        else if matches!(lw, "solid" | "dashed" | "dotted" | "double" | "groove" | "ridge" | "inset" | "outset") {}
        else if let Some(b) = border_width(lw, s, ctx) { width = b; }
        else if let Some(c) = parse_color_with(lw, s.color) { color = c; }
    };
    if !v.contains('(') {
        for w in v.split_ascii_whitespace() { handle(w); }
    } else {
        for w in words(v) { handle(w); }
    }
    if v.trim() == "0" { visible = false; }
    (if visible { width } else { 0 }, color)
}

fn apply(s: &mut Style, d: &Declaration, ctx: &Ctx, font_only: bool, lower_buf: &mut String) {
    apply_name_val(s, &d.name, &d.value, ctx, font_only, lower_buf);
}

fn apply_name_val(s: &mut Style, name: &str, v: &str, ctx: &Ctx, font_only: bool, lower_buf: &mut String) {
    let lv: &str = if !v.bytes().any(|b| b.is_ascii_uppercase()) {
        v
    } else {
        lower_buf.clear();
        lower_buf.push_str(v);
        lower_buf.make_ascii_lowercase();
        lower_buf.as_str()
    };
    if lv == "inherit" {
        inherit_one(s, name, ctx.parent);
        return;
    }
    if font_only {
        match name {
            "font-size" => if let Some(px) = font_size(v, s, ctx) { s.font_size = px },
            "font" => font_shorthand(s, v, ctx),
            _ => {}
        }
        return;
    }
    let len = |s: &Style| parse_len(v, s, ctx);
    match name {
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
        "font-family" => { s.mono = is_mono(lv); s.family = family_of(v); }
        "line-height" => {
            s.line_height = if lv == "normal" { 0 } else if let Some(n) = css::parse_number(lv) {
                (s.font_size as i64 * n as i64 / 100).clamp(i32::MIN as i64, i32::MAX as i64) as i32
            } else {
                match len(s) {
                    Some(Len::Px(p)) => p,
                    Some(Len::Pct(p)) => (s.font_size as i64 * p as i64 / 10000).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                    _ => s.line_height,
                }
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
                        if name == "margin" { s.margin = sd } else { s.padding = sd.map(|l| if l == Len::Auto { Len::Px(0) } else { l }) }
                    }
                }
            } else {
                let vals: Option<Vec<Len>> = words(v).iter().map(|w| parse_len(w, s, ctx)).collect();
                if let Some(sides) = vals.as_deref().and_then(sides) {
                    if name == "margin" { s.margin = sides } else { s.padding = sides.map(|l| if l == Len::Auto { Len::Px(0) } else { l }) }
                }
            }
        }
        "margin-top" | "margin-right" | "margin-bottom" | "margin-left" | "margin-block-start" | "margin-block-end" | "margin-inline-start" | "margin-inline-end"
        | "padding-top" | "padding-right" | "padding-bottom" | "padding-left" | "padding-block-start" | "padding-block-end" | "padding-inline-start" | "padding-inline-end" => {
            if let Some(l) = len(s) {
                let side = side_index(name);
                if name.starts_with("margin") { s.margin[side] = l } else { s.padding[side] = if l == Len::Auto { Len::Px(0) } else { l } }
            }
        }
        "margin-block" | "margin-inline" | "padding-block" | "padding-inline" => {
            let vals: Option<Vec<Len>> = words(v).iter().map(|w| parse_len(w, s, ctx)).collect();
            if let Some(vals) = vals.filter(|v| !v.is_empty()) {
                let (a, b) = (vals[0], *vals.get(1).unwrap_or(&vals[0]));
                let (i, j) = if name.ends_with("block") { (TOP, BOTTOM) } else { (LEFT, RIGHT) };
                let target = if name.starts_with("margin") { &mut s.margin } else { &mut s.padding };
                target[i] = a; target[j] = b;
            }
        }
        "border" => { let (w, c) = border_shorthand(v, s, ctx); s.border = [w; 4]; s.border_color = [c; 4]; }
        "border-top" | "border-right" | "border-bottom" | "border-left" | "border-block-start" | "border-block-end" | "border-inline-start" | "border-inline-end" => {
            let (w, c) = border_shorthand(v, s, ctx);
            let i = side_index(name);
            s.border[i] = w; s.border_color[i] = c;
        }
        "border-block" | "border-inline" => {
            let (w, c) = border_shorthand(v, s, ctx);
            let (i, j) = if name == "border-block" { (TOP, BOTTOM) } else { (LEFT, RIGHT) };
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
            if let Some(w) = border_width(lv, s, ctx) { s.border[side_index(name)] = w; }
        }
        "border-top-color" | "border-right-color" | "border-bottom-color" | "border-left-color" => {
            if let Some(c) = parse_color_with(lv, s.color) { s.border_color[side_index(name)] = c; }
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
        "top" | "right" | "bottom" | "left" => if let Some(l) = len(s) { s.inset[side_index(name)] = l },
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
            if matches!(name, "gap" | "grid-gap") { if let Some(Len::Px(p)) = w.first().and_then(|w| parse_len(w, s, ctx)) { s.row_gap = p } }
        }
        "rotate" => {
            s.linear = if lv == "none" { None } else { linear_fn("rotate", lv).filter(|m| *m != IDENTITY) };
        }
        "scale" => {
            if lv == "none" {
                s.linear = None;
            } else {
                let mut iter = lv.split_ascii_whitespace();
                let parse_s = |w: &str| {
                    w.strip_suffix('%')
                        .map_or_else(|| w.parse::<f32>().ok(), |p| p.parse::<f32>().ok().map(|p| p / 100.0))
                        .filter(|x| x.is_finite())
                };
                s.linear = iter.next().and_then(parse_s).map(|x| {
                    let y = iter.next().and_then(parse_s).unwrap_or(x);
                    [x, 0.0, 0.0, y]
                }).filter(|m| *m != IDENTITY);
            }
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
            if name == "translate" {
                let w = words(v);
                x = w.first().and_then(|w| parse_len(w, s, ctx)).unwrap_or(Len::Px(0));
                y = w.get(1).and_then(|w| parse_len(w, s, ctx)).unwrap_or(Len::Px(0));
            } else {
                for f in words(lv) {
                    let Some((fn_name, args)) = f.strip_suffix(')').and_then(|f| f.split_once('(')) else { continue };
                    let a: Vec<Option<Len>> = args.split(',').map(|a| parse_len(a.trim(), s, ctx)).collect();
                    match fn_name {
                        "translate" | "translate3d" => { x = add(x, a.first().copied().flatten()); y = add(y, a.get(1).copied().flatten()); }
                        "translatex" => x = add(x, a.first().copied().flatten()),
                        "translatey" => y = add(y, a.first().copied().flatten()),
                        "rotate" | "rotatez" | "scale" | "scalex" | "scaley" | "scale3d" | "skew" | "skewx" | "skewy" => {
                            if let Some(m) = linear_fn(fn_name, args) { lin = mul(lin, m); }
                        }
                        // The translation part of a 2D or 3D matrix (unitless pixels).
                        "matrix" | "matrix3d" => {
                            let mut n = [0.0f64; 16];
                            let mut cnt = 0usize;
                            for part in args.split(',') {
                                if let Ok(v) = part.trim().parse::<f64>() {
                                    if v.is_finite() {
                                        if cnt < 16 { n[cnt] = v; }
                                        cnt += 1;
                                    }
                                }
                            }
                            let (tx, ty) = match (fn_name, cnt) { ("matrix", 6) => (n[4], n[5]), ("matrix3d", 16) => (n[12], n[13]), _ => (0.0, 0.0) };
                            match (fn_name, cnt) {
                                ("matrix", 6) => lin = mul(lin, [n[0] as f32, n[1] as f32, n[2] as f32, n[3] as f32]),
                                ("matrix3d", 16) => lin = mul(lin, [n[0] as f32, n[1] as f32, n[4] as f32, n[5] as f32]),
                                _ => {}
                            }
                            let z = ctx.zoom as f64 / 100.0;
                            x = add(x, Some(Len::Px((tx * z).clamp(i32::MIN as f64, i32::MAX as f64) as i32)));
                            y = add(y, Some(Len::Px((ty * z).clamp(i32::MIN as f64, i32::MAX as f64) as i32)));
                        }
                        _ => {}
                    }
                }
            }
            s.translate = (x != Len::Px(0) || y != Len::Px(0)).then_some((x, y));
            if name == "transform" { s.linear = (lin != IDENTITY).then_some(lin); }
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
                    t => {
                        if let Some(tm) = timing(t) { a.timing = tm; }
                        else { a.name = String::from(w.trim_matches(|c| c == '"' || c == '\'')); }
                    }
                }
            }
            s.animation = (!a.name.is_empty() && a.duration_ms > 0).then_some(a);
        }
        "animation-name" | "animation-duration" | "animation-delay" | "animation-iteration-count" | "animation-direction" | "animation-timing-function" | "animation-fill-mode" => {
            let first = css::split_top(v, ',').into_iter().next().unwrap_or("").trim();
            let lf = first.to_ascii_lowercase();
            let mut a = s.animation.take().unwrap_or_default();
            match name {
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
            match name {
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
            if name == "grid-area" { s.grid_area = None; }
            let parts: Vec<&str> = v.split('/').map(str::trim).collect();
            if name == "grid-row" {
                let mut r = GridPlace::default();
                grid_line(parts[0], &mut r, true);
                grid_line(parts.get(1).copied().unwrap_or(""), &mut r, false);
                s.grid_row = r;
            } else if name == "grid-area" {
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

pub fn parse_color(v: &str) -> Option<u32> {
    let t = v.trim();
    if !t.bytes().any(|b| b.is_ascii_uppercase()) {
        return parse_color_with(t, 0xFF00_0000);
    }
    if t.len() <= 64 {
        let mut buf = [0u8; 64];
        for (dst, &src) in buf.iter_mut().zip(t.as_bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        if let Ok(s) = core::str::from_utf8(&buf[..t.len()]) {
            return parse_color_with(s, 0xFF00_0000);
        }
    }
    parse_color_with(&t.to_ascii_lowercase(), 0xFF00_0000)
}

/// `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb()`/`rgba()`, `hsl()`, named colours,
/// `transparent` and `currentcolor`; `v` must be lower case.
pub fn parse_color_with(v: &str, current: u32) -> Option<u32> {
    let v = v.trim();
    if let Some(hex) = v.strip_prefix('#') {
        let (r, g, b, a) = crate::servo_color::parse_hash_color(hex.as_bytes()).ok()?;
        return Some(u32::from_be_bytes([a, r, g, b]));
    }
    if let Some(args) = v.strip_prefix("rgba(").or(v.strip_prefix("rgb(")).and_then(|r| r.strip_suffix(')')) {
        let mut parts = [""; 4];
        let mut n = 0usize;
        for p in args.split(|c: char| c == ',' || c == '/' || c.is_whitespace()).filter(|p| !p.is_empty()) {
            if n < 4 { parts[n] = p; }
            n += 1;
        }
        if n < 3 { return None; }
        let chan = |p: &str| -> Option<u32> {
            Some(if let Some(pct) = p.strip_suffix('%') { (css::parse_number(pct)? as i64 * 255 / 10000).clamp(0, 255) as u32 } else { (css::parse_number(p)? / 100).clamp(0, 255) as u32 })
        };
        let alpha = if n >= 4 {
            let a = parts[3];
            if let Some(pct) = a.strip_suffix('%') { (css::parse_number(pct)? as i64 * 255 / 10000).clamp(0, 255) as u32 } else { (css::parse_number(a)? as i64 * 255 / 100).clamp(0, 255) as u32 }
        } else {
            255
        };
        return Some(alpha << 24 | chan(parts[0])? << 16 | chan(parts[1])? << 8 | chan(parts[2])?);
    }
    if let Some(args) = v.strip_prefix("hsla(").or(v.strip_prefix("hsl(")).and_then(|r| r.strip_suffix(')')) {
        let mut parts = [""; 4];
        let mut n = 0usize;
        for p in args.split(|c: char| c == ',' || c == '/' || c.is_whitespace()).filter(|p| !p.is_empty()) {
            if n < 4 { parts[n] = p; }
            n += 1;
        }
        if n < 3 { return None; }
        let h = css::parse_number(parts[0].trim_end_matches("deg"))? / 100;
        let s = css::parse_number(parts[1].trim_end_matches('%'))? / 100;
        let l = css::parse_number(parts[2].trim_end_matches('%'))? / 100;
        let alpha = if n >= 4 {
            let a = parts[3];
            if let Some(p) = a.strip_suffix('%') { css::parse_number(p).map(|n| (n as i64 * 255 / 10000).clamp(0, 255)) } else { css::parse_number(a).map(|n| (n as i64 * 255 / 100).clamp(0, 255)) }
                .unwrap_or(255) as u32
        } else {
            255
        };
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
