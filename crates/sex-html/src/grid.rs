// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` CSS Grid track sizer and auto-placement engine.
//!
//! Implements CSS Grid Layout Level 1 core primitives:
//! - Track sizing units: `Px(f32)`, `Pct(f32)`, `Fr(f32)`, `Auto`, `MinMax(min, max)`,
//!   and `repeat(n, track)` / `repeat_list(n, tracks)` expansion.
//! - Row and column `gap` spacing (including gaps spanned by multi-track items).
//! - Explicit line placement (`grid-column` / `grid-row`, positive & negative lines, `span N`).
//! - Sparse and dense auto-placement (`Row`, `Column`, `RowDense`, `ColumnDense`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

/// Maximum number of tracks allowed along either grid axis after expansion or placement clamping.
pub const MAX_GRID_TRACKS: usize = 10_000;
/// Maximum repetition count accepted for a single `repeat(count, ...)` directive.
pub const MAX_REPEAT_COUNT: usize = 10_000;
/// Maximum nesting depth for `repeat(...)` inside [`parse_track_list`].
pub const MAX_REPEAT_DEPTH: usize = 8;
/// Maximum nesting depth for `minmax(...)` inside track parsing.
const MAX_MINMAX_DEPTH: usize = 8;

/// Returns `v` when finite and positive, otherwise `0.0`.
#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Inline `no_std`-safe `f32` minimum (treats NaN conservatively by returning the non-NaN value).
#[inline]
fn f32_min(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else if b.is_nan() {
        a
    } else {
        b
    }
}

/// Inline `no_std`-safe `f32` maximum.
#[inline]
fn f32_max(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else if b.is_nan() {
        if a.is_nan() { 0.0 } else { a }
    } else {
        b
    }
}

/// A CSS Grid track sizing function.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackSize {
    /// Fixed length in CSS pixels.
    Px(f32),
    /// Percentage of the grid container's inner size along this axis (`50.0` = 50%).
    Pct(f32),
    /// Flexible fraction of remaining free space (`1fr`, `2fr`, ...).
    Fr(f32),
    /// Content-sized track (`auto`).
    Auto,
    /// Clamped sizing function `minmax(min, max)`.
    MinMax(Box<TrackSize>, Box<TrackSize>),
}

impl TrackSize {
    /// Convenience constructor for `TrackSize::MinMax(Box::new(min), Box::new(max))`.
    pub fn minmax(min: TrackSize, max: TrackSize) -> Self {
        TrackSize::MinMax(Box::new(min), Box::new(max))
    }

    /// Returns the flex factor if this track has a flexible maximum (`Fr` or `MinMax(_, Fr)`).
    pub fn flex_factor(&self) -> Option<f32> {
        let mut cur = self;
        loop {
            match cur {
                TrackSize::Fr(f) => return Some(sanitize_non_neg(*f)),
                TrackSize::MinMax(_, max) => cur = max.as_ref(),
                _ => return None,
            }
        }
    }

    /// True if this track is purely definite (`Px` or `Pct`).
    pub fn is_definite(&self) -> bool {
        matches!(self, TrackSize::Px(_) | TrackSize::Pct(_))
    }
}

/// Declarative track template element supporting `repeat(n, tracks)`.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackTemplate {
    /// A single track definition.
    Single(TrackSize),
    /// Repeats a sequence of track definitions `count` times (`repeat(count, ...)`).
    Repeat(usize, Vec<TrackSize>),
}

/// Expands `repeat(count, track)` into a flat `Vec<TrackSize>`, clamped to [`MAX_REPEAT_COUNT`]
/// and [`MAX_GRID_TRACKS`].
pub fn repeat(count: usize, track: TrackSize) -> Vec<TrackSize> {
    let n = count.min(MAX_REPEAT_COUNT).min(MAX_GRID_TRACKS);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(track.clone());
    }
    out
}

/// Expands `repeat(count, tracks)` for a multi-track pattern into a flat `Vec<TrackSize>`,
/// clamped to [`MAX_REPEAT_COUNT`] and [`MAX_GRID_TRACKS`].
pub fn repeat_list(count: usize, tracks: &[TrackSize]) -> Vec<TrackSize> {
    let mut out = Vec::new();
    extend_repeated(&mut out, count, tracks, MAX_GRID_TRACKS);
    out
}

fn extend_repeated(out: &mut Vec<TrackSize>, count: usize, tracks: &[TrackSize], limit: usize) {
    if count == 0 || tracks.is_empty() || out.len() >= limit {
        return;
    }
    let remaining = limit - out.len();
    let total = count
        .min(MAX_REPEAT_COUNT)
        .saturating_mul(tracks.len())
        .min(remaining);
    out.reserve(total);
    let mut added = 0usize;
    let reps = count.min(MAX_REPEAT_COUNT);
    for _ in 0..reps {
        for t in tracks {
            if added >= total {
                return;
            }
            out.push(t.clone());
            added += 1;
        }
    }
}

/// Flattens a slice of [`TrackTemplate`] items into a concrete `Vec<TrackSize>`, clamped to
/// [`MAX_REPEAT_COUNT`] per repeat and [`MAX_GRID_TRACKS`] overall.
pub fn expand_template(defs: &[TrackTemplate]) -> Vec<TrackSize> {
    let mut out = Vec::new();
    for d in defs {
        if out.len() >= MAX_GRID_TRACKS {
            break;
        }
        match d {
            TrackTemplate::Single(t) => out.push(t.clone()),
            TrackTemplate::Repeat(n, list) => extend_repeated(&mut out, *n, list, MAX_GRID_TRACKS),
        }
    }
    out
}

/// Parses a CSS `grid-template-columns` / `grid-template-rows` value such as
/// `"200px repeat(2, 1fr) minmax(80px, 1fr) auto 25%"`.
///
/// Enforces [`MAX_REPEAT_COUNT`], [`MAX_REPEAT_DEPTH`], [`MAX_GRID_TRACKS`], and rejects
/// non-finite lengths and unparseable repeat counts. `auto-fill` / `auto-fit` repetitions are
/// safely skipped here (container-width-dependent expansion is handled by `style.rs`).
pub fn parse_track_list(input: &str) -> Vec<TrackSize> {
    let mut out = Vec::new();
    parse_track_list_inner(input, 0, MAX_GRID_TRACKS, &mut out);
    out
}

fn parse_track_list_inner(input: &str, depth: usize, limit: usize, out: &mut Vec<TrackSize>) {
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() && out.len() < limit {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut paren_depth = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'(' {
                paren_depth = paren_depth.saturating_add(1);
            } else if b == b')' {
                paren_depth = paren_depth.saturating_sub(1);
            } else if b.is_ascii_whitespace() && paren_depth == 0 {
                break;
            }
            i += 1;
        }
        let token = input[start..i].trim();
        if token.is_empty() {
            continue;
        }
        if let Some(inner) = strip_func(token, "repeat") {
            if depth >= MAX_REPEAT_DEPTH {
                continue;
            }
            if let Some(comma) = find_top_level_comma(inner) {
                let count_str = inner[..comma].trim();
                if count_str.eq_ignore_ascii_case("auto-fill")
                    || count_str.eq_ignore_ascii_case("auto-fit")
                {
                    continue;
                }
                let body_str = inner[comma + 1..].trim();
                if let Ok(count) = count_str.parse::<usize>() {
                    if count == 0 {
                        continue;
                    }
                    let remaining = limit - out.len();
                    let mut pattern = Vec::new();
                    parse_track_list_inner(body_str, depth + 1, remaining, &mut pattern);
                    if !pattern.is_empty() {
                        extend_repeated(out, count, &pattern, limit);
                    }
                }
            }
        } else if let Some(track) = parse_single_track(token, 0) {
            out.push(track);
        }
    }
}

fn strip_func<'a>(token: &'a str, name: &str) -> Option<&'a str> {
    let bytes = token.as_bytes();
    let name_bytes = name.as_bytes();
    if bytes.len() < name_bytes.len() + 2 {
        return None;
    }
    if !bytes[..name_bytes.len()].eq_ignore_ascii_case(name_bytes) {
        return None;
    }
    if bytes[name_bytes.len()] != b'(' || bytes[bytes.len() - 1] != b')' {
        return None;
    }
    // Verify the opening '(' closes at the final ')' so `foo(a)(b)` is rejected.
    let mut depth = 0usize;
    for (idx, &b) in bytes[name_bytes.len()..].iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
            if depth == 0 && name_bytes.len() + idx + 1 != bytes.len() {
                return None;
            }
        }
    }
    if depth != 0 {
        return None;
    }
    Some(&token[name_bytes.len() + 1..bytes.len() - 1])
}

fn find_top_level_comma(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth = depth.saturating_add(1),
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

fn parse_single_track(token: &str, minmax_depth: usize) -> Option<TrackSize> {
    let t = token.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Some(TrackSize::Auto);
    }
    if let Some(inner) = strip_func(t, "minmax") {
        if minmax_depth >= MAX_MINMAX_DEPTH {
            return None;
        }
        let comma = find_top_level_comma(inner)?;
        let min = parse_single_track(inner[..comma].trim(), minmax_depth + 1)?;
        let max = parse_single_track(inner[comma + 1..].trim(), minmax_depth + 1)?;
        return Some(TrackSize::minmax(min, max));
    }
    if let Some(num) = strip_suffix_ci(t, "px") {
        return num.trim().parse::<f32>().ok().filter(|v| v.is_finite()).map(|v| TrackSize::Px(sanitize_non_neg(v)));
    }
    if let Some(num) = strip_suffix_ci(t, "fr") {
        return num.trim().parse::<f32>().ok().filter(|v| v.is_finite()).map(|v| TrackSize::Fr(sanitize_non_neg(v)));
    }
    if let Some(num) = t.strip_suffix('%') {
        return num.trim().parse::<f32>().ok().filter(|v| v.is_finite()).map(|v| TrackSize::Pct(sanitize_non_neg(v)));
    }
    if let Ok(v) = t.parse::<f32>() {
        if v == 0.0 {
            return Some(TrackSize::Px(0.0));
        }
    }
    None
}

fn strip_suffix_ci<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let s_bytes = s.as_bytes();
    let suf_bytes = suffix.as_bytes();
    if s_bytes.len() < suf_bytes.len() {
        return None;
    }
    let split = s_bytes.len() - suf_bytes.len();
    if s_bytes[split..].eq_ignore_ascii_case(suf_bytes) {
        Some(&s[..split])
    } else {
        None
    }
}

/// A single CSS Grid line endpoint (`grid-column-start`, `grid-column-end`, etc.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridLine {
    /// Auto-placed endpoint.
    #[default]
    Auto,
    /// Explicit 1-based line number (positive from start, negative from end of explicit grid).
    /// Line `0` is treated as `Auto` per CSS Grid spec.
    Line(i32),
    /// Relative span of `N` tracks (clamped to `>= 1`).
    Span(usize),
}

/// Start and end line placement along one axis (`grid-column` or `grid-row`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridPlacement {
    pub start: GridLine,
    pub end: GridLine,
}

impl GridPlacement {
    /// Fully automatic placement (`auto / auto`).
    pub const fn auto() -> Self {
        Self { start: GridLine::Auto, end: GridLine::Auto }
    }

    /// Explicit single-track start line (`grid-column: start`).
    pub const fn line(start: i32) -> Self {
        Self { start: GridLine::Line(start), end: GridLine::Auto }
    }

    /// Explicit start and end line (`grid-column: start / end`).
    pub const fn range(start: i32, end: i32) -> Self {
        Self { start: GridLine::Line(start), end: GridLine::Line(end) }
    }

    /// Auto start with explicit span (`grid-column: span count`).
    pub const fn span(count: usize) -> Self {
        let clamped = if count == 0 {
            1
        } else if count > MAX_GRID_TRACKS {
            MAX_GRID_TRACKS
        } else {
            count
        };
        Self { start: GridLine::Span(clamped), end: GridLine::Auto }
    }

    /// Explicit start line with span (`grid-column: start / span count`).
    pub const fn line_span(start: i32, count: usize) -> Self {
        let clamped = if count == 0 {
            1
        } else if count > MAX_GRID_TRACKS {
            MAX_GRID_TRACKS
        } else {
            count
        };
        Self { start: GridLine::Line(start), end: GridLine::Span(clamped) }
    }

    /// Parses CSS shorthand `grid-column` / `grid-row` syntax (`"1 / 3"`, `"2 / span 2"`,
    /// `"span 3"`, `"-1"`, `"auto"`).
    pub fn parse(input: &str) -> Self {
        let mut parts = input.splitn(2, '/');
        let first = parts.next().map(parse_grid_line).unwrap_or(GridLine::Auto);
        let second = parts.next().map(parse_grid_line).unwrap_or(GridLine::Auto);
        Self { start: first, end: second }
    }

    /// Resolves this placement against an explicit track count, returning either a definite
    /// `(start_track_0based, span)` or `Err(span)` when auto-placement is needed.
    ///
    /// Grid line indices are clamped to `0..=MAX_GRID_TRACKS` (since a `MAX_GRID_TRACKS`-track
    /// grid has `MAX_GRID_TRACKS + 1` lines), and resolved track starts/spans are clamped so
    /// `start < MAX_GRID_TRACKS` and `start + span <= MAX_GRID_TRACKS` without overflow.
    fn resolve(&self, explicit_tracks: usize) -> Result<(usize, usize), usize> {
        let explicit_lines = (explicit_tracks.min(MAX_GRID_TRACKS) as i64) + 1;
        let max_line = MAX_GRID_TRACKS as i64;
        let max_track = MAX_GRID_TRACKS - 1;
        let to_0based_line = |line: i32| -> Option<usize> {
            if line == 0 {
                return None;
            }
            let raw = if line > 0 {
                (line as i64) - 1
            } else {
                explicit_lines + (line as i64)
            };
            Some(raw.clamp(0, max_line) as usize)
        };
        let clamp_span = |start: usize, sp: usize| -> usize {
            sp.clamp(1, MAX_GRID_TRACKS.saturating_sub(start).max(1))
        };

        match (self.start, self.end) {
            (GridLine::Line(s), GridLine::Line(e)) => {
                match (to_0based_line(s), to_0based_line(e)) {
                    (Some(a), Some(b)) => {
                        if a == b {
                            Ok((a.min(max_track), 1))
                        } else if a < b {
                            let start = a.min(max_track);
                            Ok((start, clamp_span(start, b - start)))
                        } else {
                            let start = b.min(max_track);
                            Ok((start, clamp_span(start, a - start)))
                        }
                    }
                    (Some(a), None) => Ok((a.min(max_track), 1)),
                    (None, Some(b)) => Ok((b.saturating_sub(1).min(max_track), 1)),
                    (None, None) => Err(1),
                }
            }
            (GridLine::Line(s), GridLine::Span(sp)) => match to_0based_line(s) {
                Some(a) => {
                    let start = a.min(max_track);
                    Ok((start, clamp_span(start, sp)))
                }
                None => Err(sp.clamp(1, MAX_GRID_TRACKS)),
            },
            (GridLine::Span(sp), GridLine::Line(e)) => {
                let capped = sp.clamp(1, MAX_GRID_TRACKS);
                match to_0based_line(e) {
                    Some(b) => {
                        let start = b.saturating_sub(capped).min(max_track);
                        Ok((start, clamp_span(start, capped)))
                    }
                    None => Err(capped),
                }
            }
            (GridLine::Line(s), GridLine::Auto) => match to_0based_line(s) {
                Some(a) => Ok((a.min(max_track), 1)),
                None => Err(1),
            },
            (GridLine::Auto, GridLine::Line(e)) => match to_0based_line(e) {
                Some(b) => Ok((b.saturating_sub(1).min(max_track), 1)),
                None => Err(1),
            },
            (GridLine::Span(sp), GridLine::Auto)
            | (GridLine::Auto, GridLine::Span(sp))
            | (GridLine::Span(sp), GridLine::Span(_)) => Err(sp.clamp(1, MAX_GRID_TRACKS)),
            (GridLine::Auto, GridLine::Auto) => Err(1),
        }
    }
}

fn parse_grid_line(s: &str) -> GridLine {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("auto") {
        return GridLine::Auto;
    }
    if t.len() >= 4 && t.as_bytes()[..4].eq_ignore_ascii_case(b"span") {
        let rest = t[4..].trim();
        if let Ok(n) = rest.parse::<usize>() {
            return GridLine::Span(n.max(1));
        }
    }
    if let Ok(line) = t.parse::<i32>() {
        if line != 0 {
            return GridLine::Line(line);
        }
    }
    GridLine::Auto
}

/// Auto-placement flow direction and packing mode (`grid-auto-flow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoFlow {
    /// Fill row by row, advancing forward only (sparse).
    #[default]
    Row,
    /// Fill column by column, advancing forward only (sparse).
    Column,
    /// Fill row by row, backfilling earlier empty holes (dense).
    RowDense,
    /// Fill column by column, backfilling earlier empty holes (dense).
    ColumnDense,
}

impl AutoFlow {
    #[inline]
    pub const fn is_dense(self) -> bool {
        matches!(self, AutoFlow::RowDense | AutoFlow::ColumnDense)
    }

    #[inline]
    pub const fn is_column(self) -> bool {
        matches!(self, AutoFlow::Column | AutoFlow::ColumnDense)
    }
}

/// Input specification for a single child item in a CSS Grid container.
#[derive(Clone, Debug, PartialEq)]
pub struct GridItem {
    /// Caller-supplied identifier (e.g. DOM `NodeId` or child index).
    pub id: usize,
    /// `grid-column` placement.
    pub col: GridPlacement,
    /// `grid-row` placement.
    pub row: GridPlacement,
    /// Intrinsic minimum content width in px.
    pub min_width: f32,
    /// Intrinsic preferred/max content width in px.
    pub max_width: f32,
    /// Intrinsic minimum content height in px.
    pub min_height: f32,
    /// Intrinsic preferred/max content height in px.
    pub max_height: f32,
}

impl GridItem {
    /// Creates an auto-placed item with zero intrinsic size.
    pub const fn new(id: usize) -> Self {
        Self {
            id,
            col: GridPlacement::auto(),
            row: GridPlacement::auto(),
            min_width: 0.0,
            max_width: 0.0,
            min_height: 0.0,
            max_height: 0.0,
        }
    }

    /// Builder: sets `grid-column`.
    pub const fn with_col(mut self, col: GridPlacement) -> Self {
        self.col = col;
        self
    }

    /// Builder: sets `grid-row`.
    pub const fn with_row(mut self, row: GridPlacement) -> Self {
        self.row = row;
        self
    }

    /// Builder: sets intrinsic content width and height (`min == max`).
    pub const fn with_content_size(mut self, width: f32, height: f32) -> Self {
        self.min_width = width;
        self.max_width = width;
        self.min_height = height;
        self.max_height = height;
        self
    }

    /// Builder: sets distinct min and max intrinsic sizes.
    pub const fn with_intrinsic(
        mut self,
        min_w: f32,
        max_w: f32,
        min_h: f32,
        max_h: f32,
    ) -> Self {
        self.min_width = min_w;
        self.max_width = max_w;
        self.min_height = min_h;
        self.max_height = max_h;
        self
    }
}

/// Configuration for a CSS Grid container.
#[derive(Clone, Debug, PartialEq)]
pub struct GridContainer {
    /// Explicit column track list (`grid-template-columns`).
    pub columns: Vec<TrackSize>,
    /// Explicit row track list (`grid-template-rows`).
    pub rows: Vec<TrackSize>,
    /// Implicit column track sizing (`grid-auto-columns`).
    pub auto_columns: TrackSize,
    /// Implicit row track sizing (`grid-auto-rows`).
    pub auto_rows: TrackSize,
    /// Horizontal gap between columns (`column-gap`).
    pub col_gap: f32,
    /// Vertical gap between rows (`row-gap`).
    pub row_gap: f32,
    /// Auto-placement flow mode (`grid-auto-flow`).
    pub auto_flow: AutoFlow,
}

impl Default for GridContainer {
    fn default() -> Self {
        Self {
            columns: Vec::new(),
            rows: Vec::new(),
            auto_columns: TrackSize::Auto,
            auto_rows: TrackSize::Auto,
            col_gap: 0.0,
            row_gap: 0.0,
            auto_flow: AutoFlow::Row,
        }
    }
}

impl GridContainer {
    /// Creates a new grid container with explicit column and row templates.
    pub fn new(columns: Vec<TrackSize>, rows: Vec<TrackSize>) -> Self {
        Self { columns, rows, ..Self::default() }
    }

    /// Sets both `col_gap` and `row_gap` to the same pixel distance.
    pub fn with_gap(mut self, gap: f32) -> Self {
        let g = sanitize_non_neg(gap);
        self.col_gap = g;
        self.row_gap = g;
        self
    }

    /// Sets independent column and row gaps.
    pub fn with_gaps(mut self, col_gap: f32, row_gap: f32) -> Self {
        self.col_gap = sanitize_non_neg(col_gap);
        self.row_gap = sanitize_non_neg(row_gap);
        self
    }

    /// Sets `grid-auto-flow`.
    pub fn with_auto_flow(mut self, flow: AutoFlow) -> Self {
        self.auto_flow = flow;
        self
    }

    /// Sets `grid-auto-rows`.
    pub fn with_auto_rows(mut self, track: TrackSize) -> Self {
        self.auto_rows = track;
        self
    }

    /// Sets `grid-auto-columns`.
    pub fn with_auto_columns(mut self, track: TrackSize) -> Self {
        self.auto_columns = track;
        self
    }
}

/// Resolved position and size of a single grid track along one axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedTrack {
    /// Starting offset from the container's content-box origin (in px).
    pub offset: f32,
    /// Computed track breadth (in px).
    pub size: f32,
}

/// Final resolved placement and pixel rectangle of a grid item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedItem {
    /// Caller-supplied item ID.
    pub id: usize,
    /// 0-based starting column track index.
    pub col_start: usize,
    /// Number of columns spanned (`>= 1`).
    pub col_span: usize,
    /// 0-based starting row track index.
    pub row_start: usize,
    /// Number of rows spanned (`>= 1`).
    pub row_span: usize,
    /// Resolved x-coordinate relative to container origin.
    pub x: f32,
    /// Resolved y-coordinate relative to container origin.
    pub y: f32,
    /// Resolved width (sum of spanned column tracks + interior column gaps).
    pub width: f32,
    /// Resolved height (sum of spanned row tracks + interior row gaps).
    pub height: f32,
}

/// Complete resolved grid layout output.
#[derive(Clone, Debug, PartialEq)]
pub struct GridLayout {
    /// Resolved column tracks (explicit + implicit).
    pub cols: Vec<ResolvedTrack>,
    /// Resolved row tracks (explicit + implicit).
    pub rows: Vec<ResolvedTrack>,
    /// Placed items in the same order as the input `items` slice.
    pub items: Vec<PlacedItem>,
    /// Total occupied grid width (including gaps).
    pub total_width: f32,
    /// Total occupied grid height (including gaps).
    pub total_height: f32,
}

/// Contiguous bitset limit (rows) so sparse high rows like `grid-row: 5000` never materialize empty rows.
const SMALL_ROW_LIMIT: usize = 4_096;
/// Maximum forward gap allowed when growing `small_rows`.
const SMALL_ROW_GAP_LIMIT: usize = 16;
/// Items spanning more than this many rows stay unexpanded in `large_rects` (`O(1)` memory).
const SPARSE_ROW_EXPAND_LIMIT: usize = 32;

/// Half-open occupied rectangle `[row_start, row_end) × [col_start, col_end)`.
struct OccRect {
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
}

#[inline]
fn col_mask(col: usize, col_end: usize) -> u64 {
    let width = col_end.saturating_sub(col);
    if width == 0 {
        0
    } else if width >= 64 {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << col
    }
}

/// Inserts half-open interval `[start, end)` into a sorted, disjoint, non-adjacent interval slice.
fn insert_interval(intervals: &mut Vec<(usize, usize)>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first = intervals.partition_point(|&(_, b)| b < start);
    let last = intervals.partition_point(|&(a, _)| a <= end);
    if first < last {
        let new_start = start.min(intervals[first].0);
        let new_end = end.max(intervals[last - 1].1);
        intervals.splice(first..last, [(new_start, new_end)]);
    } else {
        intervals.insert(first, (start, end));
    }
}

#[inline]
fn find_overlap_end(intervals: &[(usize, usize)], col: usize, col_end: usize) -> Option<usize> {
    let idx = intervals.partition_point(|&(_, b)| b <= col);
    if let Some(&(a, b)) = intervals.get(idx) {
        if a < col_end {
            return Some(b);
        }
    }
    None
}

/// Hybrid sparse/bitset occupancy matrix using `O(occupied)` memory instead of `O(cols * rows)`.
///
/// - Contiguous dense grids up to 64 columns hit the `small_rows: Vec<u64>` bitset fast path.
/// - Sparse or wide rows (`grid-row: 5000`, `col >= 64`) store merged half-open column intervals.
/// - Large multi-row spans (`row_span > 32`) stay as unexpanded rectangles (`O(1)` memory each).
struct OccupancyGrid {
    cols: usize,
    rows: usize,
    small_rows: Vec<u64>,
    sparse_rows: BTreeMap<usize, Vec<(usize, usize)>>,
    large_rects: Vec<OccRect>,
}

impl OccupancyGrid {
    fn new(cols: usize, rows: usize) -> Self {
        Self {
            cols: cols.min(MAX_GRID_TRACKS),
            rows: rows.min(MAX_GRID_TRACKS),
            small_rows: Vec::new(),
            sparse_rows: BTreeMap::new(),
            large_rects: Vec::new(),
        }
    }

    /// Returns `Some(next_col)` strictly greater than `col` when `[row..row+row_span) ×
    /// [col..col+col_span)` is blocked, or `None` when free.
    fn blocker_col_end(&self, row: usize, col: usize, row_span: usize, col_span: usize) -> Option<usize> {
        let row_end = row.saturating_add(row_span.max(1));
        let col_end = col.saturating_add(col_span.max(1));
        let mut jump: Option<usize> = None;

        if col < 64 && !self.small_rows.is_empty() {
            let mask = col_mask(col, col_end.min(64));
            let r_limit = row_end.min(self.small_rows.len());
            for r in row..r_limit {
                let bits = self.small_rows[r] & mask;
                if bits != 0 {
                    let next = 64 - bits.leading_zeros() as usize;
                    jump = Some(jump.map_or(next, |j| j.max(next)));
                }
            }
        }

        if !self.sparse_rows.is_empty() {
            if row_end == row.saturating_add(1) {
                if let Some(intervals) = self.sparse_rows.get(&row) {
                    if let Some(b) = find_overlap_end(intervals, col, col_end) {
                        jump = Some(jump.map_or(b, |j| j.max(b)));
                    }
                }
            } else {
                for (_, intervals) in self.sparse_rows.range(row..row_end) {
                    if let Some(b) = find_overlap_end(intervals, col, col_end) {
                        jump = Some(jump.map_or(b, |j| j.max(b)));
                    }
                }
            }
        }

        for rect in &self.large_rects {
            if rect.row_start < row_end
                && rect.row_end > row
                && rect.col_start < col_end
                && rect.col_end > col
            {
                jump = Some(jump.map_or(rect.col_end, |j| j.max(rect.col_end)));
            }
        }

        jump
    }

    /// Returns `Some(next_row)` strictly greater than `row` when `[row..row+row_span) ×
    /// [col..col+col_span)` is blocked, or `None` when free.
    fn blocker_row_end(&self, row: usize, col: usize, row_span: usize, col_span: usize) -> Option<usize> {
        let row_end = row.saturating_add(row_span.max(1));
        let col_end = col.saturating_add(col_span.max(1));
        let mut jump: Option<usize> = None;

        if col < 64 && !self.small_rows.is_empty() {
            let mask = col_mask(col, col_end.min(64));
            let r_limit = row_end.min(self.small_rows.len());
            for r in (row..r_limit).rev() {
                if (self.small_rows[r] & mask) != 0 {
                    jump = Some(r.saturating_add(1));
                    break;
                }
            }
        }

        if !self.sparse_rows.is_empty() {
            if row_end == row.saturating_add(1) {
                if let Some(intervals) = self.sparse_rows.get(&row) {
                    if find_overlap_end(intervals, col, col_end).is_some() {
                        let next = row.saturating_add(1);
                        jump = Some(jump.map_or(next, |j| j.max(next)));
                    }
                }
            } else {
                for (&r, intervals) in self.sparse_rows.range(row..row_end).rev() {
                    if find_overlap_end(intervals, col, col_end).is_some() {
                        let next = r.saturating_add(1);
                        jump = Some(jump.map_or(next, |j| j.max(next)));
                        break;
                    }
                }
            }
        }

        for rect in &self.large_rects {
            if rect.row_start < row_end
                && rect.row_end > row
                && rect.col_start < col_end
                && rect.col_end > col
            {
                jump = Some(jump.map_or(rect.row_end, |j| j.max(rect.row_end)));
            }
        }

        jump
    }

    /// Fast full-row skip when a single large rectangle covers `[0, grid_cols)` across `row`.
    #[inline]
    fn full_row_blocker_end(&self, row: usize, grid_cols: usize) -> Option<usize> {
        let mut jump: Option<usize> = None;
        for rect in &self.large_rects {
            if rect.row_start <= row
                && rect.row_end > row
                && rect.col_start == 0
                && rect.col_end >= grid_cols
            {
                jump = Some(jump.map_or(rect.row_end, |j| j.max(rect.row_end)));
            }
        }
        jump
    }

    /// Fast full-column skip when a single large rectangle covers `[0, grid_rows)` across `col`.
    #[inline]
    fn full_col_blocker_end(&self, col: usize, grid_rows: usize) -> Option<usize> {
        let mut jump: Option<usize> = None;
        for rect in &self.large_rects {
            if rect.col_start <= col
                && rect.col_end > col
                && rect.row_start == 0
                && rect.row_end >= grid_rows
            {
                jump = Some(jump.map_or(rect.col_end, |j| j.max(rect.col_end)));
            }
        }
        jump
    }

    /// True if all columns `0..grid_cols` (for `grid_cols <= 64`) in `row` are already occupied
    /// in the `small_rows` bitset.
    #[inline]
    fn is_small_row_full(&self, row: usize, grid_cols: usize) -> bool {
        grid_cols <= 64
            && row < self.small_rows.len()
            && {
                let mask = col_mask(0, grid_cols);
                (self.small_rows[row] & mask) == mask
            }
    }

    fn mark(&mut self, row: usize, col: usize, row_span: usize, col_span: usize) {
        let row_start = row.min(MAX_GRID_TRACKS - 1);
        let col_start = col.min(MAX_GRID_TRACKS - 1);
        let row_end = row_start.saturating_add(row_span.max(1)).min(MAX_GRID_TRACKS);
        let col_end = col_start.saturating_add(col_span.max(1)).min(MAX_GRID_TRACKS);
        self.cols = self.cols.max(col_end);
        self.rows = self.rows.max(row_end);

        if row_end - row_start > SPARSE_ROW_EXPAND_LIMIT {
            self.large_rects.push(OccRect { row_start, row_end, col_start, col_end });
        } else if col_end <= 64
            && row_end <= SMALL_ROW_LIMIT
            && (row_end <= self.small_rows.len()
                || row_start <= self.small_rows.len().saturating_add(SMALL_ROW_GAP_LIMIT))
        {
            if row_end > self.small_rows.len() {
                self.small_rows.resize(row_end, 0);
            }
            let mask = col_mask(col_start, col_end);
            for r in row_start..row_end {
                self.small_rows[r] |= mask;
            }
        } else {
            for r in row_start..row_end {
                insert_interval(self.sparse_rows.entry(r).or_default(), col_start, col_end);
            }
        }
    }
}

/// Solves placement and track sizing for `container` and `items`.
///
/// - `container_width`: definite available width in px (used for `%` and `fr` columns).
/// - `container_height`: optional definite available height in px (`None` means indefinite
///   auto height, where `%` rows resolve to `0` and `fr` rows use intrinsic content height).
pub fn layout_grid(
    container: &GridContainer,
    items: &[GridItem],
    container_width: f32,
    container_height: Option<f32>,
) -> GridLayout {
    let explicit_cols = container.columns.len().min(MAX_GRID_TRACKS);
    let explicit_rows = container.rows.len().min(MAX_GRID_TRACKS);
    let mut occ = OccupancyGrid::new(explicit_cols.max(1), explicit_rows.max(1));

    // Step 1: Resolve each item's placement constraints (clamped to MAX_GRID_TRACKS).
    let mut col_res: Vec<Result<(usize, usize), usize>> = Vec::with_capacity(items.len());
    let mut row_res: Vec<Result<(usize, usize), usize>> = Vec::with_capacity(items.len());
    for item in items {
        col_res.push(item.col.resolve(explicit_cols));
        row_res.push(item.row.resolve(explicit_rows));
    }

    // Track final (col_start, col_span, row_start, row_span) for each item.
    let mut placed: Vec<Option<(usize, usize, usize, usize)>> = vec![None; items.len()];

    // Pass 1: Items with definite position on BOTH axes.
    for i in 0..items.len() {
        if let (Ok((cs, csp)), Ok((rs, rsp))) = (col_res[i], row_res[i]) {
            occ.mark(rs, cs, rsp, csp);
            placed[i] = Some((cs, csp, rs, rsp));
        }
    }

    let is_col_flow = container.auto_flow.is_column();
    let is_dense = container.auto_flow.is_dense();

    // Pass 2: Items locked to the primary axis (row for Row flow, column for Column flow).
    if !is_col_flow {
        for i in 0..items.len() {
            if placed[i].is_some() {
                continue;
            }
            if let (Err(csp), Ok((rs, rsp))) = (col_res[i], row_res[i]) {
                let mut c = 0usize;
                while let Some(next_c) = occ.blocker_col_end(rs, c, rsp, csp) {
                    if next_c.saturating_add(csp) > MAX_GRID_TRACKS {
                        c = MAX_GRID_TRACKS.saturating_sub(csp);
                        break;
                    }
                    c = next_c;
                }
                occ.mark(rs, c, rsp, csp);
                placed[i] = Some((c, csp, rs, rsp));
            }
        }
    } else {
        for i in 0..items.len() {
            if placed[i].is_some() {
                continue;
            }
            if let (Ok((cs, csp)), Err(rsp)) = (col_res[i], row_res[i]) {
                let mut r = 0usize;
                while let Some(next_r) = occ.blocker_row_end(r, cs, rsp, csp) {
                    if next_r.saturating_add(rsp) > MAX_GRID_TRACKS {
                        r = MAX_GRID_TRACKS.saturating_sub(rsp);
                        break;
                    }
                    r = next_r;
                }
                occ.mark(r, cs, rsp, csp);
                placed[i] = Some((cs, csp, r, rsp));
            }
        }
    }

    // Determine implicit wrap width/height for auto-placement.
    let max_cols_for_row_flow = occ.cols.max(explicit_cols).clamp(1, MAX_GRID_TRACKS);
    let max_rows_for_col_flow = occ.rows.max(explicit_rows).clamp(1, MAX_GRID_TRACKS);

    // Pass 3: Auto-place remaining items (either fully auto, or locked only on secondary axis).
    let mut cursor_row = 0usize;
    let mut cursor_col = 0usize;

    for i in 0..items.len() {
        if placed[i].is_some() {
            continue;
        }
        if !is_col_flow {
            // Row-major placement.
            match (col_res[i], row_res[i]) {
                (Ok((cs, csp)), Err(rsp)) => {
                    // Locked to a specific column, auto row.
                    let mut r = if is_dense { 0 } else { cursor_row }
                        .min(MAX_GRID_TRACKS.saturating_sub(rsp));
                    while let Some(next_r) = occ.blocker_row_end(r, cs, rsp, csp) {
                        if next_r.saturating_add(rsp) > MAX_GRID_TRACKS {
                            r = MAX_GRID_TRACKS.saturating_sub(rsp);
                            break;
                        }
                        r = next_r;
                    }
                    occ.mark(r, cs, rsp, csp);
                    placed[i] = Some((cs, csp, r, rsp));
                    if !is_dense {
                        cursor_row = r;
                        cursor_col = cs.saturating_add(csp).min(MAX_GRID_TRACKS);
                    }
                }
                (Err(csp), Err(rsp)) => {
                    // Fully auto.
                    let grid_cols = max_cols_for_row_flow.max(csp).min(MAX_GRID_TRACKS);
                    let (mut r, mut c) = if is_dense { (0, 0) } else { (cursor_row, cursor_col) };
                    loop {
                        if c.saturating_add(csp) > grid_cols {
                            c = 0;
                            r = r.saturating_add(1);
                        }
                        if r.saturating_add(rsp) > MAX_GRID_TRACKS {
                            r = MAX_GRID_TRACKS.saturating_sub(rsp);
                            c = 0;
                            occ.mark(r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cursor_row = MAX_GRID_TRACKS;
                                cursor_col = 0;
                            }
                            break;
                        }
                        if c == 0 {
                            if let Some(next_r) = occ.full_row_blocker_end(r, grid_cols) {
                                r = next_r;
                                continue;
                            }
                            if occ.is_small_row_full(r, grid_cols) {
                                r = r.saturating_add(1);
                                continue;
                            }
                        }
                        if let Some(next_c) = occ.blocker_col_end(r, c, rsp, csp) {
                            c = next_c;
                        } else {
                            occ.mark(r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cursor_row = r;
                                cursor_col = c.saturating_add(csp).min(MAX_GRID_TRACKS);
                            }
                            break;
                        }
                    }
                }
                _ => {}
            }
        } else {
            // Column-major placement.
            match (col_res[i], row_res[i]) {
                (Err(csp), Ok((rs, rsp))) => {
                    // Locked to a specific row, auto column.
                    let mut c = if is_dense { 0 } else { cursor_col }
                        .min(MAX_GRID_TRACKS.saturating_sub(csp));
                    while let Some(next_c) = occ.blocker_col_end(rs, c, rsp, csp) {
                        if next_c.saturating_add(csp) > MAX_GRID_TRACKS {
                            c = MAX_GRID_TRACKS.saturating_sub(csp);
                            break;
                        }
                        c = next_c;
                    }
                    occ.mark(rs, c, rsp, csp);
                    placed[i] = Some((c, csp, rs, rsp));
                    if !is_dense {
                        cursor_col = c;
                        cursor_row = rs.saturating_add(rsp).min(MAX_GRID_TRACKS);
                    }
                }
                (Err(csp), Err(rsp)) => {
                    // Fully auto.
                    let grid_rows = max_rows_for_col_flow.max(rsp).min(MAX_GRID_TRACKS);
                    let (mut r, mut c) = if is_dense { (0, 0) } else { (cursor_row, cursor_col) };
                    loop {
                        if r.saturating_add(rsp) > grid_rows {
                            r = 0;
                            c = c.saturating_add(1);
                        }
                        if c.saturating_add(csp) > MAX_GRID_TRACKS {
                            c = MAX_GRID_TRACKS.saturating_sub(csp);
                            r = 0;
                            occ.mark(r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cursor_col = MAX_GRID_TRACKS;
                                cursor_row = 0;
                            }
                            break;
                        }
                        if r == 0 {
                            if let Some(next_c) = occ.full_col_blocker_end(c, grid_rows) {
                                c = next_c;
                                continue;
                            }
                        }
                        if let Some(next_r) = occ.blocker_row_end(r, c, rsp, csp) {
                            r = next_r;
                        } else {
                            occ.mark(r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cursor_col = c;
                                cursor_row = r.saturating_add(rsp).min(MAX_GRID_TRACKS);
                            }
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Determine final track counts (at least explicit tracks, or maximum placed extent).
    let mut num_cols = explicit_cols;
    let mut num_rows = explicit_rows;
    for p in placed.iter().flatten() {
        num_cols = num_cols.max(p.0.saturating_add(p.1)).min(MAX_GRID_TRACKS);
        num_rows = num_rows.max(p.2.saturating_add(p.3)).min(MAX_GRID_TRACKS);
    }

    // Collect per-axis item spans & sanitized intrinsic sizes for track sizing.
    let col_items: Vec<(usize, usize, f32, f32)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            placed[i].map(|(cs, csp, _, _)| {
                (cs, csp, sanitize_non_neg(item.min_width), sanitize_non_neg(item.max_width))
            })
        })
        .collect();
    let row_items: Vec<(usize, usize, f32, f32)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            placed[i].map(|(_, _, rs, rsp)| {
                (rs, rsp, sanitize_non_neg(item.min_height), sanitize_non_neg(item.max_height))
            })
        })
        .collect();

    let col_tracks = resolve_axis_tracks(
        &container.columns[..explicit_cols],
        &container.auto_columns,
        num_cols,
        &col_items,
        Some(sanitize_non_neg(container_width)),
        sanitize_non_neg(container.col_gap),
    );
    let row_tracks = resolve_axis_tracks(
        &container.rows[..explicit_rows],
        &container.auto_rows,
        num_rows,
        &row_items,
        container_height.map(sanitize_non_neg),
        sanitize_non_neg(container.row_gap),
    );

    let total_width = col_tracks.last().map_or(0.0, |t| sanitize_non_neg(t.offset + t.size));
    let total_height = row_tracks.last().map_or(0.0, |t| sanitize_non_neg(t.offset + t.size));

    // Compute final item rectangles.
    let mut out_items = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (cs, csp, rs, rsp) = placed[i].unwrap_or((0, 1, 0, 1));
        let (x, width) = span_rect(&col_tracks, cs, csp);
        let (y, height) = span_rect(&row_tracks, rs, rsp);
        out_items.push(PlacedItem {
            id: item.id,
            col_start: cs,
            col_span: csp,
            row_start: rs,
            row_span: rsp,
            x,
            y,
            width,
            height,
        });
    }

    GridLayout { cols: col_tracks, rows: row_tracks, items: out_items, total_width, total_height }
}

fn span_rect(tracks: &[ResolvedTrack], start: usize, span: usize) -> (f32, f32) {
    if tracks.is_empty() || start >= tracks.len() {
        return (0.0, 0.0);
    }
    let end_idx = start.saturating_add(span).saturating_sub(1).min(tracks.len() - 1);
    let origin = sanitize_non_neg(tracks[start].offset);
    let end = sanitize_non_neg(tracks[end_idx].offset + tracks[end_idx].size);
    (origin, sanitize_non_neg(end - origin))
}

const FLAG_AUTO_MIN: u8 = 1 << 0;
const FLAG_AUTO_MAX: u8 = 1 << 1;

/// Resolves track sizes along a single axis (columns or rows) per CSS Grid Level 1.
fn resolve_axis_tracks(
    explicit: &[TrackSize],
    auto_track: &TrackSize,
    n: usize,
    items: &[(usize, usize, f32, f32)],
    container_size: Option<f32>,
    gap: f32,
) -> Vec<ResolvedTrack> {
    if n == 0 {
        return Vec::new();
    }
    let track_def = |i: usize| -> &TrackSize {
        explicit.get(i).unwrap_or(auto_track)
    };

    let mut base = vec![0.0f32; n];
    let mut limit = vec![f32::INFINITY; n];
    let mut flags = vec![0u8; n];

    // 1. Initialize base sizes and growth limits from definite track definitions.
    for i in 0..n {
        let mut is_auto_min = false;
        let mut is_auto_max = false;
        init_track_bounds(
            track_def(i),
            container_size,
            &mut base[i],
            &mut limit[i],
            &mut is_auto_min,
            &mut is_auto_max,
        );
        let mut f = 0u8;
        if is_auto_min {
            f |= FLAG_AUTO_MIN;
        }
        if is_auto_max {
            f |= FLAG_AUTO_MAX;
        }
        flags[i] = f;
    }

    // 2. Resolve intrinsic sizes from items: single-track items first, then multi-track spans.
    for &(start, span, min_c, max_c) in items {
        if span == 1 && start < n {
            if (flags[start] & FLAG_AUTO_MIN) != 0 {
                base[start] = sanitize_non_neg(f32_max(base[start], min_c));
            }
            if (flags[start] & FLAG_AUTO_MAX) != 0 {
                let target = sanitize_non_neg(f32_max(max_c, min_c));
                if limit[start].is_infinite() {
                    limit[start] = target;
                } else {
                    limit[start] = sanitize_non_neg(f32_max(limit[start], target));
                }
            }
        }
    }

    // Multi-track spanning items distribute deficit evenly across intrinsic tracks in their span.
    for &(start, span, min_c, max_c) in items {
        if span <= 1 || start >= n {
            continue;
        }
        let end = start.saturating_add(span).min(n);
        let spanned_gaps = sanitize_non_neg(gap * ((end - start).saturating_sub(1) as f32));

        // Distribute min_c deficit to auto-min tracks.
        let cur_base = sanitize_non_neg(base[start..end].iter().copied().sum::<f32>() + spanned_gaps);
        if min_c > cur_base {
            let flex_count = (start..end).filter(|&k| (flags[k] & FLAG_AUTO_MIN) != 0).count();
            if flex_count > 0 {
                let extra = sanitize_non_neg((min_c - cur_base) / (flex_count as f32));
                for k in start..end {
                    if (flags[k] & FLAG_AUTO_MIN) != 0 {
                        base[k] = sanitize_non_neg(base[k] + extra);
                    }
                }
            }
        }

        // Distribute max_c deficit to auto-max tracks.
        let cur_limit = sanitize_non_neg(
            (start..end)
                .map(|k| if limit[k].is_infinite() { base[k] } else { limit[k] })
                .sum::<f32>()
                + spanned_gaps,
        );
        let target_max = sanitize_non_neg(f32_max(max_c, min_c));
        if target_max > cur_limit {
            let max_count = (start..end).filter(|&k| (flags[k] & FLAG_AUTO_MAX) != 0).count();
            if max_count > 0 {
                let extra = sanitize_non_neg((target_max - cur_limit) / (max_count as f32));
                for k in start..end {
                    if (flags[k] & FLAG_AUTO_MAX) != 0 {
                        let cur = if limit[k].is_infinite() { base[k] } else { limit[k] };
                        limit[k] = sanitize_non_neg(cur + extra);
                    }
                }
            }
        }
    }

    // Clamp base <= limit where limit is finite; resolve Auto tracks to their growth limit if finite.
    for i in 0..n {
        if track_def(i).flex_factor().is_none() {
            if limit[i].is_finite() {
                if (flags[i] & FLAG_AUTO_MAX) != 0 {
                    base[i] = sanitize_non_neg(f32_max(base[i], limit[i]));
                } else {
                    // Explicit max bound (e.g. minmax(auto, 120px)): cap base at limit unless min > max.
                    base[i] = sanitize_non_neg(f32_max(base[i], f32_min(limit[i], base[i])));
                }
            }
        }
        if limit[i] < base[i] {
            limit[i] = base[i];
        }
    }

    // 3. Distribute remaining free space to `fr` tracks in O(N log N) via descending base/fr order.
    let total_gaps = (gap as f64) * (n.saturating_sub(1) as f64);
    let mut used_fixed = total_gaps;
    let mut sum_fr = 0.0f64;
    let mut flex: Vec<(f64, usize, f64, f64)> = Vec::new();
    for i in 0..n {
        match track_def(i).flex_factor() {
            Some(fr) if fr > 0.0 => {
                let b = base[i] as f64;
                let f = fr as f64;
                sum_fr += f;
                flex.push((b / f, i, b, f));
            }
            Some(_) => {
                // `0fr` track always freezes at its minimum base size.
                used_fixed += base[i] as f64;
            }
            None => {
                used_fixed += base[i] as f64;
            }
        }
    }

    if let Some(avail) = container_size {
        if !flex.is_empty() {
            let avail_f64 = sanitize_non_neg(avail) as f64;
            if flex.len() > 1 {
                flex.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
            let mut cursor = 0usize;
            while cursor < flex.len() && sum_fr > 0.0 {
                let free = (avail_f64 - used_fixed).max(0.0);
                // Per CSS Grid spec: when sum(fr) < 1, each fr gets free * fr (not free * fr / sum_fr).
                let unit_fr = if sum_fr < 1.0 { free } else { free / sum_fr };
                let (_, _, b, fr) = flex[cursor];
                if unit_fr * fr < b {
                    used_fixed += b;
                    sum_fr -= fr;
                    cursor += 1;
                } else {
                    for &(_, idx, _, f) in &flex[cursor..] {
                        base[idx] = sanitize_non_neg((unit_fr * f) as f32);
                    }
                    break;
                }
            }
        }
    } else if !flex.is_empty() {
        // Indefinite container: `fr` tracks keep their intrinsic/minimum base size,
        // and if all `fr` tracks have a common hypothetical 1fr size, scale proportionally.
        let mut hypothetical_1fr = 0.0f64;
        for &(ratio, _, _, _) in &flex {
            if ratio.is_finite() && ratio > hypothetical_1fr {
                hypothetical_1fr = ratio;
            }
        }
        for &(_, i, _, fr) in &flex {
            base[i] = sanitize_non_neg(f32_max(base[i], sanitize_non_neg((hypothetical_1fr * fr) as f32)));
        }
    }

    // 4. Compute cumulative track offsets.
    let mut out = Vec::with_capacity(n);
    let mut cursor = 0.0f32;
    for i in 0..n {
        let size = sanitize_non_neg(base[i]);
        out.push(ResolvedTrack { offset: cursor, size });
        cursor = sanitize_non_neg(cursor + size);
        if i + 1 < n {
            cursor = sanitize_non_neg(cursor + gap);
        }
    }
    out
}

fn init_track_bounds(
    def: &TrackSize,
    container_size: Option<f32>,
    base: &mut f32,
    limit: &mut f32,
    is_auto_min: &mut bool,
    is_auto_max: &mut bool,
) {
    match def {
        TrackSize::Px(px) => {
            let v = sanitize_non_neg(*px);
            *base = v;
            *limit = v;
        }
        TrackSize::Pct(pct) => {
            if let Some(avail) = container_size {
                let v = sanitize_non_neg(avail * (sanitize_non_neg(*pct) / 100.0));
                *base = v;
                *limit = v;
            } else {
                *is_auto_min = true;
                *is_auto_max = true;
            }
        }
        TrackSize::Fr(_) => {
            *base = 0.0;
            *limit = f32::INFINITY;
            *is_auto_min = false;
            *is_auto_max = false;
        }
        TrackSize::Auto => {
            *base = 0.0;
            *limit = f32::INFINITY;
            *is_auto_min = true;
            *is_auto_max = true;
        }
        TrackSize::MinMax(min, max) => {
            // Iteratively unwrap nested MinMax bounds so arbitrary nesting cannot overflow the stack.
            let mut cur_min = min.as_ref();
            while let TrackSize::MinMax(inner_min, _) = cur_min {
                cur_min = inner_min.as_ref();
            }
            match cur_min {
                TrackSize::Px(px) => *base = sanitize_non_neg(*px),
                TrackSize::Pct(pct) => {
                    if let Some(avail) = container_size {
                        *base = sanitize_non_neg(avail * (sanitize_non_neg(*pct) / 100.0));
                    } else {
                        *is_auto_min = true;
                    }
                }
                TrackSize::Auto => *is_auto_min = true,
                TrackSize::Fr(_) => *base = 0.0,
                TrackSize::MinMax(_, _) => {}
            }

            let mut cur_max = max.as_ref();
            while let TrackSize::MinMax(_, inner_max) = cur_max {
                cur_max = inner_max.as_ref();
            }
            match cur_max {
                TrackSize::Px(px) => *limit = sanitize_non_neg(*px),
                TrackSize::Pct(pct) => {
                    if let Some(avail) = container_size {
                        *limit = sanitize_non_neg(avail * (sanitize_non_neg(*pct) / 100.0));
                    } else {
                        *is_auto_max = true;
                    }
                }
                TrackSize::Auto => *is_auto_max = true,
                TrackSize::Fr(_) => *limit = f32::INFINITY,
                TrackSize::MinMax(_, _) => {}
            }
            if *limit < *base {
                *limit = *base;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        let d = a - b;
        (if d < 0.0 { -d } else { d }) < 0.05
    }

    #[test]
    fn resolves_px_pct_fr_auto_and_gap() {
        let container = GridContainer::new(
            vec![
                TrackSize::Px(100.0),
                TrackSize::Pct(20.0),
                TrackSize::Auto,
                TrackSize::Fr(1.0),
                TrackSize::Fr(2.0),
            ],
            vec![TrackSize::Px(40.0)],
        )
        .with_gaps(10.0, 10.0);

        let items = vec![
            GridItem::new(0),
            GridItem::new(1),
            GridItem::new(2).with_content_size(60.0, 30.0),
            GridItem::new(3),
            GridItem::new(4),
        ];

        // Container width = 1000px.
        // Gaps: 4 * 10 = 40px.
        // Px = 100, Pct = 200, Auto = 60 -> fixed = 360 + 40 = 400px.
        // Remaining free = 600px -> 1fr = 200px, 2fr = 400px.
        let layout = layout_grid(&container, &items, 1000.0, Some(40.0));
        assert_eq!(layout.cols.len(), 5);
        assert!(approx(layout.cols[0].size, 100.0));
        assert!(approx(layout.cols[1].size, 200.0));
        assert!(approx(layout.cols[2].size, 60.0));
        assert!(approx(layout.cols[3].size, 200.0));
        assert!(approx(layout.cols[4].size, 400.0));
        assert!(approx(layout.total_width, 1000.0));

        // Verify x offsets account for 10px gap.
        assert!(approx(layout.items[0].x, 0.0));
        assert!(approx(layout.items[1].x, 110.0));
        assert!(approx(layout.items[2].x, 320.0));
        assert!(approx(layout.items[3].x, 390.0));
        assert!(approx(layout.items[4].x, 600.0));
    }

    #[test]
    fn minmax_clamps_fr_tracks_and_redistributes_remaining_space() {
        // Container = 500px, no gap.
        // Track 0: minmax(250px, 1fr) -> flex share would be 166.7px < 250px, so freezes at 250px!
        // Track 1: 2fr -> gets remaining 250px!
        let container = GridContainer::new(
            vec![
                TrackSize::minmax(TrackSize::Px(250.0), TrackSize::Fr(1.0)),
                TrackSize::Fr(2.0),
            ],
            vec![TrackSize::Px(50.0)],
        );
        let items = vec![GridItem::new(0), GridItem::new(1)];
        let layout = layout_grid(&container, &items, 500.0, Some(50.0));
        assert!(approx(layout.cols[0].size, 250.0));
        assert!(approx(layout.cols[1].size, 250.0));
    }

    #[test]
    fn fractional_sum_below_one_does_not_expand_beyond_fraction() {
        // 0.25fr + 0.25fr = 0.5fr < 1.0 -> each gets 25% of 400px = 100px.
        let container = GridContainer::new(
            vec![TrackSize::Fr(0.25), TrackSize::Fr(0.25)],
            vec![TrackSize::Px(20.0)],
        );
        let items = vec![GridItem::new(0), GridItem::new(1)];
        let layout = layout_grid(&container, &items, 400.0, Some(20.0));
        assert!(approx(layout.cols[0].size, 100.0));
        assert!(approx(layout.cols[1].size, 100.0));
        assert!(approx(layout.total_width, 200.0));
    }

    #[test]
    fn repeat_and_parse_track_list() {
        let parsed = parse_track_list("100px repeat(2, 1fr 2fr) minmax(50px, 1fr) auto 10%");
        assert_eq!(
            parsed,
            vec![
                TrackSize::Px(100.0),
                TrackSize::Fr(1.0),
                TrackSize::Fr(2.0),
                TrackSize::Fr(1.0),
                TrackSize::Fr(2.0),
                TrackSize::minmax(TrackSize::Px(50.0), TrackSize::Fr(1.0)),
                TrackSize::Auto,
                TrackSize::Pct(10.0),
            ]
        );
        let rep = repeat(3, TrackSize::Fr(1.0));
        assert_eq!(rep.len(), 3);
    }

    #[test]
    fn explicit_line_placement_and_spanned_gaps() {
        let container = GridContainer::new(repeat(3, TrackSize::Px(100.0)), repeat(2, TrackSize::Px(50.0)))
            .with_gaps(10.0, 20.0);

        let items = vec![
            // Spans columns 1..3 (tracks 0 and 1, plus 10px gap = 210px wide)
            GridItem::new(10)
                .with_col(GridPlacement::parse("1 / 3"))
                .with_row(GridPlacement::parse("1 / 2")),
            // Negative line -1 is line 4 (end of 3-col grid), so "2 / -1" spans cols 1..3 (tracks 1,2)
            GridItem::new(20)
                .with_col(GridPlacement::parse("2 / -1"))
                .with_row(GridPlacement::parse("2 / span 1")),
        ];

        let layout = layout_grid(&container, &items, 320.0, Some(120.0));
        assert_eq!(layout.items[0].col_start, 0);
        assert_eq!(layout.items[0].col_span, 2);
        assert!(approx(layout.items[0].x, 0.0));
        assert!(approx(layout.items[0].width, 210.0));
        assert!(approx(layout.items[0].y, 0.0));
        assert!(approx(layout.items[0].height, 50.0));

        assert_eq!(layout.items[1].col_start, 1);
        assert_eq!(layout.items[1].col_span, 2);
        assert_eq!(layout.items[1].row_start, 1);
        assert!(approx(layout.items[1].x, 110.0));
        assert!(approx(layout.items[1].width, 210.0));
        assert!(approx(layout.items[1].y, 70.0));
    }

    #[test]
    fn sparse_vs_dense_auto_placement() {
        // 3 columns:
        // Item 0: span 2 (goes to row 0, col 0..2)
        // Item 1: span 2 (doesn't fit in row 0 col 2 -> wraps to row 1, col 0..2, leaving hole at (0, 2))
        // Item 2: span 1
        //   - Sparse: goes to (1, 2)
        //   - Dense:  backfills hole at (0, 2)!
        let items = vec![
            GridItem::new(0).with_col(GridPlacement::span(2)),
            GridItem::new(1).with_col(GridPlacement::span(2)),
            GridItem::new(2),
        ];

        let sparse = GridContainer::new(repeat(3, TrackSize::Px(100.0)), Vec::new())
            .with_auto_rows(TrackSize::Px(40.0))
            .with_auto_flow(AutoFlow::Row);
        let l_sparse = layout_grid(&sparse, &items, 300.0, None);
        assert_eq!((l_sparse.items[2].row_start, l_sparse.items[2].col_start), (1, 2));

        let dense = sparse.clone().with_auto_flow(AutoFlow::RowDense);
        let l_dense = layout_grid(&dense, &items, 300.0, None);
        assert_eq!((l_dense.items[2].row_start, l_dense.items[2].col_start), (0, 2));
    }

    #[test]
    fn column_dense_auto_placement() {
        let items = vec![
            GridItem::new(0).with_row(GridPlacement::span(2)),
            GridItem::new(1).with_row(GridPlacement::span(2)),
            GridItem::new(2),
        ];
        let dense_col = GridContainer::new(Vec::new(), repeat(3, TrackSize::Px(50.0)))
            .with_auto_columns(TrackSize::Px(80.0))
            .with_auto_flow(AutoFlow::ColumnDense);
        let layout = layout_grid(&dense_col, &items, 400.0, Some(150.0));
        // Item 0: col 0, rows 0..2. Item 1: col 1, rows 0..2. Item 2 backfills col 0, row 2!
        assert_eq!((layout.items[2].col_start, layout.items[2].row_start), (0, 2));
    }

    #[test]
    fn spanning_item_distributes_intrinsic_size_across_auto_tracks() {
        let container = GridContainer::new(vec![TrackSize::Auto, TrackSize::Auto], vec![TrackSize::Auto])
            .with_gaps(20.0, 0.0);
        // Spans both Auto columns with 220px intrinsic width; minus 20px gap = 200px -> 100px each.
        let items = vec![
            GridItem::new(0)
                .with_col(GridPlacement::range(1, 3))
                .with_content_size(220.0, 40.0),
        ];
        let layout = layout_grid(&container, &items, 500.0, None);
        assert!(approx(layout.cols[0].size, 100.0));
        assert!(approx(layout.cols[1].size, 100.0));
        assert!(approx(layout.items[0].width, 220.0));
        assert!(approx(layout.items[0].height, 40.0));
    }
}
