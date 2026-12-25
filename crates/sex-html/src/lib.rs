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
pub use invalidation::{
    classify_style_change, inherited_style_changed, InvalidationKind, LayoutInvalidation,
};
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
type SheetSig = ((u64, u64), usize);

#[inline]
fn sheet_sig(text: &str) -> SheetSig {
    (sheet_hash(text), text.len())
}

#[derive(Clone, Copy)]
struct StyleNodeMeta {
    id: dom::NodeId,
    media_ok: bool,
    media_sig: Option<SheetSig>,
    content_sig: Option<SheetSig>,
    multi_child: bool,
}

#[inline]
fn bloom_add_elem(bloom: &mut [u64; 2], tag: &str, attrs: &[(alloc::string::String, alloc::string::String)]) {
    css::bloom_add(bloom, b't', tag);
    let mut seen_id = false;
    let mut seen_class = false;
    for (n, v) in attrs {
        if !seen_id && n == "id" {
            seen_id = true;
            css::bloom_add(bloom, b'#', v);
        } else if !seen_class && n == "class" {
            seen_class = true;
            for cls in v.split_ascii_whitespace() {
                css::bloom_add(bloom, b'.', cls);
            }
        }
    }
}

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
    /// Snapshot metadata from the last full `styles_at`, used for `O(sheets)` cache validation
    /// in incremental [`Timeline::restyle_hover`] and [`Timeline::restyle_focus`].
    last_viewport: (i32, i32),
    last_zoom: u32,
    last_web_fonts_gen: u64,
    last_node_count: usize,
    last_root_font: i32,
    /// The last full styling saw shadow trees (incremental restyle then defers to a full one).
    last_had_shadows: bool,
    last_has_inline_non_inherited_inherit: bool,
    last_extra_sigs: Vec<SheetSig>,
    last_adopted_sigs: Vec<(dom::NodeId, SheetSig)>,
    last_style_nodes: Vec<StyleNodeMeta>,
    /// Reusable scratch buffers to keep warm `styles_at` and incremental `restyle_*` zero-alloc.
    scratch_core: style::StyleScratchCore,
    restyle_old_chain: Vec<dom::NodeId>,
    restyle_new_chain: Vec<dom::NodeId>,
    restyle_symdiff: Vec<dom::NodeId>,
    restyle_stack: Vec<RestyleFrame>,
}

#[derive(Clone, Copy)]
struct RestyleFrame {
    id: dom::NodeId,
    bloom: [u64; 2],
    scope: dom::NodeId,
    parent_hidden: bool,
    force_subtree: bool,
    parent_changed: bool,
}

fn sheet_hash(text: &str) -> (u64, u64) {
    let b = text.as_bytes();
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325 ^ (b.len() as u64);
    let mut h1: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h2: u64 = 0xbf58_476d_1ce4_e5b9;
    let mut h3: u64 = 0x94d0_49bb_1331_11eb;
    let mut wide = b.chunks_exact(32);
    for c in &mut wide {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        h0 = (h0 ^ w0).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        h1 = (h1 ^ w1).wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(31);
        h2 = (h2 ^ w2).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(27);
        h3 = (h3 ^ w3).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(33);
    }
    let mut chunks = wide.remainder().chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h0 = (h0 ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        h1 = (h1 ^ w.wrapping_mul(0xbf58_476d_1ce4_e5b9)).wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(31);
    }
    for &x in chunks.remainder() {
        h0 = (h0 ^ x as u64).wrapping_mul(0x100_0000_01b3);
        h1 = (h1 ^ ((x as u64) << 7 | 1)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    let a = (h0 ^ h2.rotate_left(17)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let b = (h1 ^ h3.rotate_left(23)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (a ^ (a >> 30), b ^ (b >> 31))
}

impl Timeline {
    /// `text` parsed (with optional `scope`), reusing the cached `Rc<css::Sheet>` from the
    /// last styling when unchanged.
    fn sheet_with_hash(
        &self,
        text: &str,
        h: (u64, u64),
        width: i32,
        scope: Option<dom::NodeId>,
        kept: &mut Vec<(SheetKey, alloc::rc::Rc<css::Sheet>)>,
    ) -> alloc::rc::Rc<css::Sheet> {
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
                layers: base.layers.clone(),
            })
        } else {
            let mut parsed = css::parse_sheet(text, width);
            parsed.scope = scope;
            alloc::rc::Rc::new(parsed)
        };
        kept.push((key, alloc::rc::Rc::clone(&sheet)));
        sheet
    }

    fn sheet(
        &self,
        text: &str,
        width: i32,
        scope: Option<dom::NodeId>,
        kept: &mut Vec<(SheetKey, alloc::rc::Rc<css::Sheet>)>,
    ) -> alloc::rc::Rc<css::Sheet> {
        self.sheet_with_hash(text, sheet_hash(text), width, scope, kept)
    }
}

impl Timeline {
    /// Animations that apply when first styled count from `ms`.
    pub fn starting_at(ms: u64) -> Self { Timeline { begun: Some(ms), ..Self::default() } }

    fn cache_valid_for(
        &self,
        dom: &Dom,
        extra_css: &[&str],
        width: i32,
        height: i32,
        zoom_pct: u32,
        web_fonts_gen: u64,
        styles_len: usize,
    ) -> bool {
        if self.cached_index.is_none()
            || styles_len != dom.nodes.len()
            || self.last_node_count != dom.nodes.len()
            || self.last_viewport != (width, height)
            || self.last_zoom != zoom_pct
            || self.last_web_fonts_gen != web_fonts_gen
            || self.last_extra_sigs.len() != extra_css.len()
            || self.last_adopted_sigs.len() != dom.adopted_styles.len()
        {
            return false;
        }
        for (s, &sig) in extra_css.iter().zip(&self.last_extra_sigs) {
            if sheet_sig(s) != sig {
                return false;
            }
        }
        for ((&root, text), &(prev_root, sig)) in dom.adopted_styles.iter().zip(&self.last_adopted_sigs) {
            if root != prev_root || sheet_sig(text) != sig {
                return false;
            }
        }
        for &meta in &self.last_style_nodes {
            let Some(node) = dom.nodes.get(meta.id) else { return false };
            if !matches!(&node.kind, Kind::Element { tag, .. } if tag == "style") {
                return false;
            }
            if dom.attr(meta.id, "media").map(sheet_sig) != meta.media_sig {
                return false;
            }
            if !meta.media_ok {
                continue;
            }
            if meta.multi_child {
                let text = dom.text_content(meta.id);
                if Some(sheet_sig(&text)) != meta.content_sig {
                    return false;
                }
            } else {
                match meta.content_sig {
                    Some(sig) => {
                        if node.children.len() != 1 {
                            return false;
                        }
                        let Some(Kind::Text(s)) = dom.nodes.get(node.children[0]).map(|n| &n.kind) else {
                            return false;
                        };
                        if sheet_sig(s) != sig {
                            return false;
                        }
                    }
                    None => {
                        if !node.children.is_empty() {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn full_restyle(
        &mut self,
        dom: &Dom,
        extra_css: &[&str],
        width: i32,
        height: i32,
        now_ms: u64,
        styles: &mut Vec<Option<Style>>,
        invalidation: &mut invalidation::LayoutInvalidation,
        force_full_invalidation: bool,
    ) -> (invalidation::InvalidationKind, bool) {
        let had_matching_len = !force_full_invalidation && styles.len() == dom.nodes.len();
        let (new_styles, anim) = styles_at(dom, extra_css, width, height, now_ms, self);
        if !had_matching_len {
            *styles = new_styles;
            invalidation.mark_full_layout();
            return (invalidation::InvalidationKind::FullLayout, anim);
        }
        let mut worst = invalidation::InvalidationKind::None;
        for id in 0..dom.nodes.len() {
            let old = styles[id].as_ref();
            let new = new_styles[id].as_ref();
            if old.is_none() && new.is_none() {
                continue;
            }
            let kind = invalidation.record_style_change(dom, id, old, new);
            worst = worst.max(kind);
            if worst == invalidation::InvalidationKind::FullLayout {
                break;
            }
        }
        *styles = new_styles;
        (worst, anim)
    }

    fn restyle_pseudo(
        &mut self,
        dom: &Dom,
        extra_css: &[&str],
        width: i32,
        height: i32,
        now_ms: u64,
        old_target: Option<dom::NodeId>,
        new_target: Option<dom::NodeId>,
        is_focus: bool,
        styles: &mut Vec<Option<Style>>,
        invalidation: &mut invalidation::LayoutInvalidation,
    ) -> (invalidation::InvalidationKind, bool) {
        let zoom_pct = style::zoom();
        let web_fonts_gen = style::web_fonts_gen();
        if !self.cache_valid_for(dom, extra_css, width, height, zoom_pct, web_fonts_gen, styles.len()) {
            return self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, false);
        }

        // Inspect cached index flags without cloning anything.
        let (has_transitions, pseudo_flags) = {
            let Some((_, idx)) = &self.cached_index else {
                return self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, false);
            };
            (idx.has_transitions || idx.has_container_queries, idx.pseudo_flags)
        };

        // Container queries and shadow trees need a full styling (container sizes, scoped matching).
        if has_transitions || self.last_had_shadows || !self.starts.is_empty() {
            return self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, false);
        }
        if old_target == new_target {
            return (invalidation::InvalidationKind::None, false);
        }

        let (has_pseudo, left_descendant, sibling_or_has) = if is_focus {
            (
                pseudo_flags.has_focus,
                pseudo_flags.focus_left_descendant,
                pseudo_flags.focus_sibling_or_has,
            )
        } else {
            (
                pseudo_flags.has_hover,
                pseudo_flags.hover_left_descendant,
                pseudo_flags.hover_sibling_or_has,
            )
        };

        if !has_pseudo {
            return (invalidation::InvalidationKind::None, false);
        }
        if sibling_or_has {
            return self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, false);
        }

        // Build top-down element ancestor chains into reusable `Timeline` buffers (zero alloc!).
        let fill_chain = |chain: &mut Vec<dom::NodeId>, target: Option<dom::NodeId>| -> bool {
            chain.clear();
            let Some(mut cur) = target else { return true };
            if cur >= dom.nodes.len() {
                return false;
            }
            loop {
                if matches!(dom.nodes[cur].kind, Kind::Element { .. }) {
                    chain.push(cur);
                }
                match dom.nodes[cur].parent {
                    Some(p) => cur = p,
                    None => {
                        if cur != Dom::ROOT {
                            return false;
                        }
                        break;
                    }
                }
            }
            chain.reverse();
            true
        };

        if !fill_chain(&mut self.restyle_old_chain, old_target)
            || !fill_chain(&mut self.restyle_new_chain, new_target)
        {
            return self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, false);
        }

        let mut lcp = 0usize;
        while lcp < self.restyle_old_chain.len()
            && lcp < self.restyle_new_chain.len()
            && self.restyle_old_chain[lcp] == self.restyle_new_chain[lcp]
        {
            lcp += 1;
        }
        // For focus, if one target is a strict ancestor of the other, that ancestor keeps
        // `:focus-within` true but flips `:focus`, so include it in the diff root.
        if is_focus && lcp > 0 && (lcp == self.restyle_old_chain.len() || lcp == self.restyle_new_chain.len()) {
            lcp -= 1;
        }

        let old_diff = &self.restyle_old_chain[lcp..];
        let new_diff = &self.restyle_new_chain[lcp..];
        if old_diff.is_empty() && new_diff.is_empty() {
            return (invalidation::InvalidationKind::None, false);
        }

        let r0 = old_diff.first().copied();
        let r1 = new_diff.first().copied().filter(|&r| Some(r) != r0);
        self.restyle_symdiff.clear();
        if !left_descendant {
            self.restyle_symdiff.extend_from_slice(old_diff);
            for &id in new_diff {
                if !self.restyle_symdiff.contains(&id) {
                    self.restyle_symdiff.push(id);
                }
            }
        }

        let root_font = self.last_root_font;
        let start_default = self.begun.take().unwrap_or(now_ms);
        let prev_inline_non_inh = self.last_has_inline_non_inherited_inherit;
        self.scratch_core.saw_inline_non_inherited_inherit = false;

        enum IncrementalOutcome {
            Done {
                worst: invalidation::InvalidationKind,
                animating: bool,
                seen: alloc::collections::BTreeMap<(dom::NodeId, alloc::string::String), u64>,
            },
            BailToFull,
        }

        let outcome = {
            let (prev_sheets, idx) = self.cached_index.as_ref().unwrap();
            let mut cascade = style::Cascade::with_rc_index(prev_sheets, idx);
            cascade.now_ms = now_ms;
            cascade.start_default = start_default;

            let mut scratch = style::StyleScratch::new(&mut self.scratch_core);
            let mut worst = invalidation::InvalidationKind::None;
            let mut lazy_root_style: Option<Style> = None;
            let stack = &mut self.restyle_stack;
            let symdiff = &self.restyle_symdiff;
            stack.clear();

            let mut bailed = false;
            'roots: for root in [r0, r1].into_iter().flatten() {
                let mut init_bloom = [0u64; 2];
                let mut init_scope = Dom::ROOT;
                let mut found_scope = false;
                let mut p = dom.nodes[root].parent;
                let init_parent_hidden = p
                    .and_then(|pid| styles[pid].as_ref())
                    .is_some_and(|s| s.display == style::Display::None);
                while let Some(anc) = p {
                    if let Kind::Element { tag, attrs } = &dom.nodes[anc].kind {
                        if !found_scope && tag == "sx-shadow" {
                            init_scope = anc;
                            found_scope = true;
                        }
                        bloom_add_elem(&mut init_bloom, tag, attrs);
                    }
                    p = dom.nodes[anc].parent;
                }

                stack.push(RestyleFrame {
                    id: root,
                    bloom: init_bloom,
                    scope: init_scope,
                    parent_hidden: init_parent_hidden,
                    force_subtree: left_descendant,
                    parent_changed: false,
                });

                while let Some(RestyleFrame { id, bloom, scope, parent_hidden, force_subtree, parent_changed }) = stack.pop() {
                    let Kind::Element { tag, attrs } = &dom.nodes[id].kind else { continue };
                    let node_scope = if tag == "sx-shadow" { id } else { scope };

                    // Subject-only skip: when neither descendant-combinator mode nor parent
                    // inheritance changed anything, skip restyling nodes whose tag/id/classes
                    // cannot match any `:hover`/`:focus` rule in the stylesheet.
                    if !force_subtree
                        && !parent_changed
                        && styles[id].is_some()
                        && !idx.pseudo_subject_may_match(is_focus, tag, attrs)
                    {
                        let children = &dom.nodes[id].children;
                        if children.is_empty() || !children.iter().any(|&c| symdiff.contains(&c)) {
                            continue;
                        }
                        let child_hidden = styles[id].as_ref().is_some_and(|s| s.display == style::Display::None);
                        let child_bloom = if child_hidden {
                            bloom
                        } else {
                            let mut b = bloom;
                            bloom_add_elem(&mut b, tag, attrs);
                            b
                        };
                        for &c in children.iter().rev() {
                            if symdiff.contains(&c) && matches!(dom.nodes[c].kind, Kind::Element { .. }) {
                                stack.push(RestyleFrame {
                                    id: c,
                                    bloom: child_bloom,
                                    scope: node_scope,
                                    parent_hidden: child_hidden,
                                    force_subtree: false,
                                    parent_changed: false,
                                });
                            }
                        }
                        continue;
                    }

                    let parent_style = match dom.nodes[id].parent.and_then(|pid| styles[pid].as_ref()) {
                        Some(ps) => ps,
                        None => lazy_root_style.get_or_insert_with(Style::initial),
                    };

                    let mut new_s = if parent_hidden {
                        let mut s = Style::inherit(parent_style);
                        s.display = style::Display::None;
                        s
                    } else {
                        style::compute_with_scratch(
                            dom,
                            &cascade,
                            id,
                            parent_style,
                            root_font,
                            (width, height),
                            zoom_pct,
                            bloom,
                            node_scope,
                            None,
                            &mut scratch,
                        )
                    };
                    if parent_hidden {
                        new_s.display = style::Display::None;
                    }
                    if tag == "html" && new_s.font_size != root_font {
                        bailed = true;
                        break 'roots;
                    }

                    let old_s = styles[id].as_ref();
                    let disp_toggled = old_s
                        .is_some_and(|o| (o.display == style::Display::None) != (new_s.display == style::Display::None));
                    let has_non_inh = idx.has_non_inherited_inherit
                        || prev_inline_non_inh
                        || scratch.saw_inline_non_inherited_inherit();
                    let inh_changed = if force_subtree || disp_toggled {
                        true
                    } else {
                        old_s.is_none_or(|o| {
                            invalidation::inherited_style_changed(o, &new_s)
                                || (has_non_inh
                                    && (o.background != new_s.background
                                        || o.width != new_s.width
                                        || o.display != new_s.display))
                        })
                    };

                    let kind = invalidation.record_style_change(dom, id, old_s, Some(&new_s));
                    worst = worst.max(kind);

                    let child_hidden = new_s.display == style::Display::None;
                    styles[id] = Some(new_s);

                    let children = &dom.nodes[id].children;
                    if children.is_empty() {
                        continue;
                    }
                    let push_all = force_subtree || disp_toggled || inh_changed;
                    let child_force = force_subtree || disp_toggled;
                    let any_child = if push_all {
                        children.iter().any(|&c| matches!(dom.nodes[c].kind, Kind::Element { .. }))
                    } else {
                        children.iter().any(|&c| symdiff.contains(&c))
                    };
                    if !any_child {
                        continue;
                    }

                    let child_bloom = if child_hidden {
                        bloom
                    } else {
                        let mut b = bloom;
                        bloom_add_elem(&mut b, tag, attrs);
                        b
                    };

                    for &c in children.iter().rev() {
                        if !matches!(dom.nodes[c].kind, Kind::Element { .. }) {
                            continue;
                        }
                        if push_all || symdiff.contains(&c) {
                            stack.push(RestyleFrame {
                                id: c,
                                bloom: child_bloom,
                                scope: node_scope,
                                parent_hidden: child_hidden,
                                force_subtree: child_force,
                                parent_changed: push_all,
                            });
                        }
                    }
                }
            }

            if bailed {
                IncrementalOutcome::BailToFull
            } else {
                IncrementalOutcome::Done {
                    worst,
                    animating: cascade.animating.get(),
                    seen: cascade.seen.take(),
                }
            }
        };

        match outcome {
            IncrementalOutcome::Done { worst, animating, seen } => {
                if self.scratch_core.saw_inline_non_inherited_inherit {
                    self.last_has_inline_non_inherited_inherit = true;
                }
                if !seen.is_empty() {
                    self.starts = seen;
                }
                (worst, animating)
            }
            IncrementalOutcome::BailToFull => {
                self.full_restyle(dom, extra_css, width, height, now_ms, styles, invalidation, true)
            }
        }
    }

    /// Incrementally updates `styles` and `invalidation` after `dom.hover` changed
    /// from `old_hover` to `dom.hover`.
    ///
    /// Returns `(InvalidationKind, animating)`.
    pub fn restyle_hover(
        &mut self,
        dom: &Dom,
        extra_css: &[&str],
        width: i32,
        height: i32,
        now_ms: u64,
        old_hover: Option<dom::NodeId>,
        styles: &mut Vec<Option<Style>>,
        invalidation: &mut invalidation::LayoutInvalidation,
    ) -> (invalidation::InvalidationKind, bool) {
        self.restyle_pseudo(
            dom,
            extra_css,
            width,
            height,
            now_ms,
            old_hover,
            dom.hover,
            false,
            styles,
            invalidation,
        )
    }

    /// Incrementally updates `styles` and `invalidation` after focus (`dom.caret`)
    /// changed from `old_focus` to `dom.caret.map(|(n, _)| n)`.
    ///
    /// Returns `(InvalidationKind, animating)`.
    pub fn restyle_focus(
        &mut self,
        dom: &Dom,
        extra_css: &[&str],
        width: i32,
        height: i32,
        now_ms: u64,
        old_focus: Option<dom::NodeId>,
        styles: &mut Vec<Option<Style>>,
        invalidation: &mut invalidation::LayoutInvalidation,
    ) -> (invalidation::InvalidationKind, bool) {
        self.restyle_pseudo(
            dom,
            extra_css,
            width,
            height,
            now_ms,
            old_focus,
            dom.caret.map(|(n, _)| n),
            true,
            styles,
            invalidation,
        )
    }
}

/// [`styles`] at `now_ms`, with CSS animations at that moment: each runs from when it
/// first applied to its element (as `timeline` remembers). The flag is true while an
/// animation is still running (style again soon).
pub fn styles_at(dom: &Dom, extra_css: &[&str], width: i32, height: i32, now_ms: u64, timeline: &mut Timeline) -> (Vec<Option<Style>>, bool) {
    let zoom_pct = style::zoom();
    let web_fonts_gen = style::web_fonts_gen();
    let mut kept = Vec::with_capacity(1 + extra_css.len() + dom.adopted_styles.len() + 4);
    let mut all_rcs: Vec<alloc::rc::Rc<css::Sheet>> = Vec::with_capacity(1 + extra_css.len() + dom.adopted_styles.len() + 4);
    all_rcs.push(timeline.sheet(style::USER_AGENT_CSS, width, None, &mut kept));
    timeline.last_extra_sigs.clear();
    timeline.last_extra_sigs.reserve(extra_css.len());
    for c in extra_css {
        let h = sheet_hash(c);
        timeline.last_extra_sigs.push((h, c.len()));
        all_rcs.push(timeline.sheet_with_hash(c, h, width, None, &mut kept));
    }
    // Collect `<style>` elements via a compact stack walk (no full-DOM `descendants` Vec).
    timeline.last_style_nodes.clear();
    let mut style_stack = Vec::with_capacity(64);
    style_stack.push(Dom::ROOT);
    while let Some(id) = style_stack.pop() {
        if let Kind::Element { tag, .. } = &dom.nodes[id].kind {
            if tag == "style" {
                let media_attr = dom.attr(id, "media");
                let media_sig = media_attr.map(sheet_sig);
                let media_ok = media_attr.map_or(true, |m| css::media_matches(m, width));
                if media_ok {
                    // A `<style>` inside a shadow tree styles only that tree.
                    let scope = match dom.style_scope(id) { Dom::ROOT => None, r => Some(r) };
                    let children = &dom.nodes[id].children;
                    if children.len() == 1 {
                        if let Kind::Text(s) = &dom.nodes[children[0]].kind {
                            let h = sheet_hash(s);
                            timeline.last_style_nodes.push(StyleNodeMeta {
                                id,
                                media_ok: true,
                                media_sig,
                                content_sig: Some((h, s.len())),
                                multi_child: false,
                            });
                            all_rcs.push(timeline.sheet_with_hash(s, h, width, scope, &mut kept));
                            continue;
                        }
                    }
                    if children.is_empty() {
                        timeline.last_style_nodes.push(StyleNodeMeta {
                            id,
                            media_ok: true,
                            media_sig,
                            content_sig: None,
                            multi_child: false,
                        });
                        all_rcs.push(timeline.sheet("", width, scope, &mut kept));
                    } else {
                        let text = dom.text_content(id);
                        let h = sheet_hash(&text);
                        timeline.last_style_nodes.push(StyleNodeMeta {
                            id,
                            media_ok: true,
                            media_sig,
                            content_sig: Some((h, text.len())),
                            multi_child: true,
                        });
                        all_rcs.push(timeline.sheet_with_hash(&text, h, width, scope, &mut kept));
                    }
                } else {
                    timeline.last_style_nodes.push(StyleNodeMeta {
                        id,
                        media_ok: false,
                        media_sig,
                        content_sig: None,
                        multi_child: false,
                    });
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
    timeline.last_adopted_sigs.clear();
    timeline.last_adopted_sigs.reserve(dom.adopted_styles.len());
    for (&root, text) in &dom.adopted_styles {
        let h = sheet_hash(text);
        timeline.last_adopted_sigs.push((root, (h, text.len())));
        all_rcs.push(timeline.sheet_with_hash(text, h, width, Some(root), &mut kept));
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

    let mut cascade = style::Cascade::with_rc_index(&all_rcs, &index).with_shadows(dom);
    cascade.now_ms = now_ms;
    cascade.start_default = timeline.begun.take().unwrap_or(now_ms);
    cascade.starts = core::cell::RefCell::new(core::mem::take(&mut timeline.starts));
    cascade.transitions_before = core::cell::RefCell::new(core::mem::take(&mut timeline.transitions));

    let mut out: Vec<Option<Style>> = alloc::vec![None; dom.nodes.len()];
    let root_style = Style::initial();
    let mut root_font = 16;
    timeline.scratch_core.saw_inline_non_inherited_inherit = false;
    let mut scratch = style::StyleScratch::new(&mut timeline.scratch_core);
    let has_transitions = cascade.has_transitions;

    // Pre-order DFS maintaining the 128-bit ancestor bloom filter, active shadow scope,
    // and `display: none` subtree flag in a single pass with zero full-DOM allocation.
    struct Frame {
        id: dom::NodeId,
        bloom: [u64; 2],
        scope: dom::NodeId,
        parent_hidden: bool,
        /// The container-query context the element's rules are evaluated in.
        cq: alloc::rc::Rc<container_queries::ContainerContext>,
    }
    let root_ctx = alloc::rc::Rc::new(container_queries::ContainerContext::new(
        container_queries::ContainerType::InlineSize,
        width.max(1) as f32,
        height.max(1) as f32,
    ));
    let mut stack: Vec<Frame> = Vec::with_capacity(64);
    for &c in dom.nodes[Dom::ROOT].children.iter().rev() {
        if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
            stack.push(Frame { id: c, bloom: [0, 0], scope: Dom::ROOT, parent_hidden: false, cq: root_ctx.clone() });
        }
    }

    while let Some(Frame { id, bloom, scope, parent_hidden, cq }) = stack.pop() {
        let Kind::Element { tag, attrs } = &dom.nodes[id].kind else {
            for &c in dom.nodes[id].children.iter().rev() {
                if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                    stack.push(Frame { id: c, bloom, scope, parent_hidden, cq: cq.clone() });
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
                    stack.push(Frame { id: c, bloom, scope, parent_hidden: true, cq: cq.clone() });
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
            zoom_pct,
            bloom,
            node_scope,
            Some(&cq),
            &mut scratch,
        );
        if parent_hidden { s.display = style::Display::None; }
        if tag == "html" { root_font = s.font_size; }
        let child_hidden = s.display == style::Display::None;
        // A container (or a box of another size) starts a new container-query context.
        let eff_w = s.width.resolve(cq.width as i32).unwrap_or(cq.width as i32).max(0) as f32;
        let eff_h = s.height.resolve(cq.height as i32).unwrap_or(cq.height as i32).max(0) as f32;
        let is_container = s.container_type != container_queries::ContainerType::Normal || !s.container_names.is_empty();
        let child_cq = if is_container || (eff_w - cq.width).abs() > 0.5 || (eff_h - cq.height).abs() > 0.5 {
            let mut next_cq = container_queries::ContainerContext::new(s.container_type, eff_w, eff_h)
                .with_font_sizes(s.font_size as f32, root_font as f32)
                .with_parent(cq.clone());
            if !s.container_names.is_empty() {
                next_cq.names = s.container_names.clone();
            }
            alloc::rc::Rc::new(next_cq)
        } else {
            cq.clone()
        };
        out[id] = Some(s);

        let children = &dom.nodes[id].children;
        if children.is_empty() { continue; }
        let has_non_text = children.iter().any(|&c| !matches!(dom.nodes[c].kind, Kind::Text(_)));
        if !has_non_text { continue; }

        let child_bloom = if child_hidden && !has_transitions {
            bloom
        } else {
            let mut b = bloom;
            bloom_add_elem(&mut b, tag, attrs);
            b
        };

        for &c in children.iter().rev() {
            if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                stack.push(Frame { id: c, bloom: child_bloom, scope: node_scope, parent_hidden: child_hidden, cq: child_cq.clone() });
            }
        }
    }

    timeline.last_viewport = (width, height);
    timeline.last_zoom = zoom_pct;
    timeline.last_web_fonts_gen = web_fonts_gen;
    timeline.last_node_count = dom.nodes.len();
    timeline.last_root_font = root_font;
    timeline.last_had_shadows = cascade.has_shadows();
    timeline.last_has_inline_non_inherited_inherit = timeline.scratch_core.saw_inline_non_inherited_inherit;
    timeline.starts = cascade.seen.take();
    timeline.transitions = cascade.transitions_after.take();
    (out, cascade.animating.get())
}

/// `<style>` contents with their `media` attribute and optional shadow scope.
fn page_styles(dom: &Dom) -> Vec<(alloc::string::String, Option<alloc::string::String>, Option<dom::NodeId>)> {
    dom.descendants(Dom::ROOT).into_iter().filter(|&i| dom.tag(i) == Some("style"))
        .map(|i| {
            let scope = match dom.style_scope(i) {
                Dom::ROOT => None,
                r => Some(r),
            };
            (dom.text_content(i), dom.attr(i, "media").map(alloc::string::String::from), scope)
        }).collect()
}

/// The `@font-face` rules of a style sheet's text (for the caller to fetch the fonts).
pub fn font_faces(css_text: &str, width: i32) -> Vec<css::FontFace> { css::parse_sheet(css_text, width).font_faces }

/// The `@font-face` rules in the page's own `<style>` elements.
pub fn page_font_faces(dom: &Dom, width: i32) -> Vec<css::FontFace> {
    page_styles(dom).into_iter().flat_map(|(t, _, _)| font_faces(&t, width)).collect()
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
