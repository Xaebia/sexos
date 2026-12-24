// SPDX-License-Identifier: GPL-3.0-only
//! The SexOS web engine core: HTML in, positioned display list out.
//!
//! `parse` builds a [`dom::Dom`] from any input, `css` and `style` run the cascade,
//! `layout` produces a [`layout::Page`]: rectangles, text runs, images and list
//! markers at integer pixel positions, plus link rectangles and anchors. Drawing is
//! the caller's: it only needs to measure text ([`layout::Host`]). No `std`, no
//! floating point, no authority.
#![no_std]
extern crate alloc;

pub mod a11y_tree;
pub mod aria_roles;
pub mod cascade_layers;
pub mod container_queries;
pub mod css;
pub mod css4_selectors_funcs;
pub mod css_animations;
pub mod css_modern;
pub mod dom;
pub mod editing_forms;
pub mod entities;
pub mod event_dispatch;
pub mod flexbox_layout;
pub mod grid;
pub mod html5_tree_builder;
pub mod invalidation;
mod query;
pub mod layout;
pub mod mutation_range;
pub mod observers_raf;
pub mod parse;
pub mod shadow_dom;
pub mod stacking_scroll;
mod servo_color;
pub mod style;
pub mod url;

pub use a11y_tree::{
    compute_accessible_description, compute_accessible_name, A11yNode, A11yNodeId, A11yTree,
    FocusWalker, LiveAnnouncement, LiveRegionDiff,
};
pub use aria_roles::{
    implicit_heading_level, implicit_role, parse_aria_props, parse_explicit_role, resolve_role,
    resolve_role_in_dom, AriaLive, AriaProps, AriaRole, TriState,
};

pub use cascade_layers::{
    parse_subgrid_template, CascadeEntry, LayerId, LayerTree, ParentGridAxis, ResolvedSubgridAxis,
    Specificity, SubgridAxis, SubgridItemContribution, SubgridPlacement, SubgridTemplate,
    SubgridTrackResolver,
};
pub use container_queries::{
    parse_container_length, parse_container_names, CompareOp, ContainerCondition, ContainerContext,
    ContainerQuery, ContainerQueryError, ContainerType, ContainerUnit, ContainmentRequirement,
    Orientation, QueryValue, SizeDimension, SizeFeature, StyleQuery, WritingMode,
};
pub use css_animations::{
    classify_property_dirty_flags, AnimatedValue, AnimationId, AnimationTimeline, CssTransition,
    DirtyFlags, FillMode, IterationCount, Keyframe, KeyframeAnimation, KeyframeTrack,
    PlaybackDirection, Rgba, TimelineSample, Transform2d,
};
pub use css_modern::{
    eval_cubic_bezier, eval_keyframes, DomRect, IntersectionEntry, IntersectionObserver,
    KeyframeStop, KeyframeValue, Keyframes, ResizeBox, ResizeObserver, ResizeObserverEntry,
    StepPosition, TimingFunction, Transform, TransformOp, VarScope,
};
pub use event_dispatch::{
    build_propagation_path, composed_path_for_listener, retarget, DispatchResult, DomEvent,
    EventDispatcher, EventPhase, ListenerId, ListenerOptions, PropagationStep,
};
pub use grid::{
    expand_template, layout_grid, parse_track_list, repeat, repeat_list, AutoFlow, GridContainer,
    GridItem, GridLayout, GridLine, GridPlacement, PlacedItem, ResolvedTrack, TrackSize,
    TrackTemplate,
};
pub use invalidation::{classify_style_change, InvalidationKind, LayoutInvalidation};
pub use layout::{render, FontKey, Host, Item, Link, Page};
pub use mutation_range::{
    compare_points, node_length, BoundaryCompare, BoundaryPoint, DomRange, DomSelection,
    MutationObserver, MutationObserverError, MutationObserverHub, MutationObserverInit,
    MutationRecord, MutationType, ObserverId, RangeError,
};
pub use shadow_dom::{
    can_style_match, flatten_composed_tree, flatten_composed_tree_detailed,
    is_valid_custom_element_name, is_valid_shadow_host_tag, parse_scoping_selector, ComposedNode,
    CustomElementDef, CustomElementError, CustomElementState, CustomElementsRegistry,
    LifecycleReaction, ScopingSelector, ShadowDom, ShadowError, ShadowRoot, ShadowRootInit,
    ShadowRootMode, SlotAssignment, SlotAssignmentMode,
};

use alloc::vec::Vec;
use dom::{Dom, Kind};
use style::Style;

/// Computed style for every element (text nodes and the document get `None`).
/// `extra_css` are external sheets fetched for the page, applied before its `<style>`s.
pub fn styles(dom: &Dom, extra_css: &[&str], width: i32, height: i32) -> Vec<Option<Style>> {
    styles_at(dom, extra_css, width, height, 0, &mut Timeline::default()).0
}

type SheetKey = ((u64, u64), usize, i32, Option<dom::NodeId>);

/// When each element's CSS animation started, kept from one styling to the next.
#[derive(Default)]
pub struct Timeline {
    starts: alloc::collections::BTreeMap<(dom::NodeId, alloc::string::String), u64>,
    transitions: style::TransitionState,
    /// When animations found by the first styling start; the time of that styling if None.
    pub begun: Option<u64>,
    /// Style sheets parsed by the last styling, by (128-bit text hash, length, viewport width, scope):
    /// covers UA, external, `<style>`, and `adoptedStyleSheets` so warm relayouts parse 0 sheets.
    parsed: Vec<(SheetKey, alloc::rc::Rc<css::Sheet>)>,
    /// Pre-indexed cascade rule buckets for the exact sheet sequence from the last styling.
    cached_index: Option<(Vec<alloc::rc::Rc<css::Sheet>>, alloc::rc::Rc<style::CascadeIndex>)>,
}

fn sheet_hash(text: &str) -> (u64, u64) {
    let b = text.as_bytes();
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h1 = (h1 ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        h2 = (h2 ^ w.wrapping_mul(0xbf58_476d_1ce4_e5b9)).wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(31);
    }
    for &x in chunks.remainder() {
        h1 = (h1 ^ x as u64).wrapping_mul(0x100_0000_01b3);
        h2 = (h2 ^ ((x as u64) << 7 | 1)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    (h1, h2)
}

impl Timeline {
    /// `text` parsed (with optional `scope`), reusing the cached `Rc<css::Sheet>` from the
    /// last styling when unchanged.
    fn sheet(
        &self,
        text: &str,
        width: i32,
        scope: Option<dom::NodeId>,
        kept: &mut Vec<(SheetKey, alloc::rc::Rc<css::Sheet>)>,
    ) -> alloc::rc::Rc<css::Sheet> {
        let h = sheet_hash(text);
        let key: SheetKey = (h, text.len(), width, scope);
        if let Some((_, sh)) = kept.iter().chain(self.parsed.iter()).find(|e| e.0 == key) {
            let sheet = alloc::rc::Rc::clone(sh);
            if !kept.iter().any(|e| e.0 == key) { kept.push((key, alloc::rc::Rc::clone(&sheet))); }
            return sheet;
        }
        // If another scope already parsed the exact same CSS at this width, clone its rules
        // instead of re-parsing raw CSS text.
        let sheet = if let Some((_, base)) = kept.iter().chain(self.parsed.iter()).find(|e| e.0 .0 == h && e.0 .1 == text.len() && e.0 .2 == width) {
            alloc::rc::Rc::new(css::Sheet {
                scope,
                rules: base.rules.clone(),
                keyframes: base.keyframes.clone(),
                font_faces: base.font_faces.clone(),
            })
        } else {
            let mut parsed = css::parse_sheet(text, width);
            parsed.scope = scope;
            alloc::rc::Rc::new(parsed)
        };
        kept.push((key, alloc::rc::Rc::clone(&sheet)));
        sheet
    }
}

impl Timeline {
    /// Animations that apply when first styled count from `ms`.
    pub fn starting_at(ms: u64) -> Self { Timeline { begun: Some(ms), ..Self::default() } }
}

/// [`styles`] at `now_ms`, with CSS animations at that moment: each runs from when it
/// first applied to its element (as `timeline` remembers). The flag is true while an
/// animation is still running (style again soon).
pub fn styles_at(dom: &Dom, extra_css: &[&str], width: i32, height: i32, now_ms: u64, timeline: &mut Timeline) -> (Vec<Option<Style>>, bool) {
    let mut kept = Vec::with_capacity(1 + extra_css.len() + dom.adopted_styles.len() + 4);
    let mut all_rcs: Vec<alloc::rc::Rc<css::Sheet>> = Vec::with_capacity(1 + extra_css.len() + dom.adopted_styles.len() + 4);
    all_rcs.push(timeline.sheet(style::USER_AGENT_CSS, width, None, &mut kept));
    for c in extra_css {
        all_rcs.push(timeline.sheet(c, width, None, &mut kept));
    }
    // Collect `<style>` elements via a compact stack walk (no full-DOM `descendants` Vec).
    let mut style_stack = Vec::with_capacity(64);
    style_stack.push(Dom::ROOT);
    while let Some(id) = style_stack.pop() {
        if let Kind::Element { tag, .. } = &dom.nodes[id].kind {
            if tag == "style" {
                let media_ok = dom.attr(id, "media").map_or(true, |m| css::media_matches(m, width));
                if media_ok {
                    let text = dom.text_content(id);
                    all_rcs.push(timeline.sheet(&text, width, None, &mut kept));
                }
                continue;
            }
        }
        for &c in dom.nodes[id].children.iter().rev() {
            if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                style_stack.push(c);
            }
        }
    }
    // Adopted sheets are cached by (hash, len, width, Some(root)) too.
    for (&root, text) in &dom.adopted_styles {
        all_rcs.push(timeline.sheet(text, width, Some(root), &mut kept));
    }
    timeline.parsed = kept;

    // Reuse the pre-indexed `CascadeIndex` when the sheet sequence is identical.
    let index = match &timeline.cached_index {
        Some((prev_sheets, idx))
            if prev_sheets.len() == all_rcs.len()
                && prev_sheets.iter().zip(&all_rcs).all(|(a, b)| alloc::rc::Rc::ptr_eq(a, b)) =>
        {
            alloc::rc::Rc::clone(idx)
        }
        _ => {
            let sheet_refs: Vec<&css::Sheet> = all_rcs.iter().map(|s| &**s).collect();
            let idx = alloc::rc::Rc::new(style::CascadeIndex::build(&sheet_refs));
            timeline.cached_index = Some((all_rcs.clone(), alloc::rc::Rc::clone(&idx)));
            idx
        }
    };

    let sheets: Vec<&css::Sheet> = all_rcs.iter().map(|s| &**s).collect();
    let mut cascade = style::Cascade::with_index(sheets, &index);
    cascade.now_ms = now_ms;
    cascade.start_default = timeline.begun.take().unwrap_or(now_ms);
    cascade.starts = core::cell::RefCell::new(core::mem::take(&mut timeline.starts));
    cascade.transitions_before = core::cell::RefCell::new(core::mem::take(&mut timeline.transitions));

    let mut out: Vec<Option<Style>> = alloc::vec![None; dom.nodes.len()];
    let root_style = Style::initial();
    let mut root_font = 16;
    let mut scratch = style::StyleScratch::default();
    let has_transitions = cascade.has_transitions;

    // Pre-order DFS maintaining the 128-bit ancestor bloom filter, active shadow scope,
    // and `display: none` subtree flag in a single pass with zero full-DOM allocation.
    struct Frame {
        id: dom::NodeId,
        bloom: [u64; 2],
        scope: dom::NodeId,
        parent_hidden: bool,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(64);
    for &c in dom.nodes[Dom::ROOT].children.iter().rev() {
        if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
            stack.push(Frame { id: c, bloom: [0, 0], scope: Dom::ROOT, parent_hidden: false });
        }
    }

    while let Some(Frame { id, bloom, scope, parent_hidden }) = stack.pop() {
        let Kind::Element { tag, attrs } = &dom.nodes[id].kind else {
            for &c in dom.nodes[id].children.iter().rev() {
                if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                    stack.push(Frame { id: c, bloom, scope, parent_hidden });
                }
            }
            continue;
        };

        let parent = dom.nodes[id].parent.and_then(|p| out[p].as_ref()).unwrap_or(&root_style);

        // Hidden subtree fast-path: when parent is `display: none` and the document has no
        // CSS transitions, every descendant is forced to `display: none` without cascade matching.
        if parent_hidden && !has_transitions {
            let mut s = Style::inherit(parent);
            s.display = style::Display::None;
            out[id] = Some(s);
            for &c in dom.nodes[id].children.iter().rev() {
                if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                    stack.push(Frame { id: c, bloom, scope, parent_hidden: true });
                }
            }
            continue;
        }

        let node_scope = if tag == "sx-shadow" { id } else { scope };
        let mut s = style::compute_with_scratch(
            dom,
            &cascade,
            id,
            parent,
            root_font,
            (width, height),
            bloom,
            node_scope,
            &mut scratch,
        );
        if parent_hidden { s.display = style::Display::None; }
        if tag == "html" { root_font = s.font_size; }
        let child_hidden = s.display == style::Display::None;
        out[id] = Some(s);

        let children = &dom.nodes[id].children;
        if children.is_empty() { continue; }
        let has_non_text = children.iter().any(|&c| !matches!(dom.nodes[c].kind, Kind::Text(_)));
        if !has_non_text { continue; }

        let child_bloom = if child_hidden && !has_transitions {
            bloom
        } else {
            let mut b = bloom;
            css::bloom_add(&mut b, b't', tag);
            let mut seen_id = false;
            let mut seen_class = false;
            for (n, v) in attrs {
                if !seen_id && n == "id" {
                    seen_id = true;
                    css::bloom_add(&mut b, b'#', v);
                } else if !seen_class && n == "class" {
                    seen_class = true;
                    for cls in v.split_ascii_whitespace() {
                        css::bloom_add(&mut b, b'.', cls);
                    }
                }
            }
            b
        };

        for &c in children.iter().rev() {
            if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                stack.push(Frame { id: c, bloom: child_bloom, scope: node_scope, parent_hidden: child_hidden });
            }
        }
    }

    timeline.starts = cascade.seen.take();
    timeline.transitions = cascade.transitions_after.take();
    (out, cascade.animating.get())
}

/// `<style>` contents with their `media` attribute.
fn page_styles(dom: &Dom) -> Vec<(alloc::string::String, Option<alloc::string::String>)> {
    dom.descendants(Dom::ROOT).into_iter().filter(|&i| dom.tag(i) == Some("style"))
        .map(|i| (dom.text_content(i), dom.attr(i, "media").map(alloc::string::String::from))).collect()
}

/// The `@font-face` rules of a style sheet's text (for the caller to fetch the fonts).
pub fn font_faces(css_text: &str, width: i32) -> Vec<css::FontFace> { css::parse_sheet(css_text, width).font_faces }

/// The `@font-face` rules in the page's own `<style>` elements.
pub fn page_font_faces(dom: &Dom, width: i32) -> Vec<css::FontFace> {
    page_styles(dom).into_iter().flat_map(|(t, _)| font_faces(&t, width)).collect()
}

/// `<link rel=stylesheet href=...>` addresses, in document order, for the caller to fetch.
pub fn stylesheet_links(dom: &Dom) -> Vec<&str> {
    dom.descendants(Dom::ROOT).into_iter().filter(|&i| dom.tag(i) == Some("link"))
        .filter(|&i| dom.attr(i, "rel").map_or(false, |r| r.to_ascii_lowercase().split_ascii_whitespace().any(|w| w == "stylesheet")))
        .filter(|&i| dom.attr(i, "media").map_or(true, |m| { let m = m.to_ascii_lowercase(); !m.contains("print") || m.contains("screen") || m.contains("all") }))
        .filter_map(|i| dom.attr(i, "href")).collect()
}

/// `<img src>` addresses, in document order.
pub fn image_sources(dom: &Dom) -> Vec<&str> {
    dom.descendants(Dom::ROOT).into_iter().filter(|&i| dom.tag(i) == Some("img")).filter_map(|i| dom.attr(i, "src")).collect()
}
