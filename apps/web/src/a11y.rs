// SPDX-License-Identifier: GPL-3.0-only
//! Browser DOM Accessibility Tree -> Whisper Screen Reader bridge.
//!
//! Builds `sex_html::A11yTree` from the active document DOM + computed styles,
//! tracks focus across both `FocusWalker` (Tab / Shift+Tab across all focusable
//! controls) and Kaleidoscope's visual link cursor (`Browser::tab` / clicks),
//! collects `LiveRegionDiff` announcements, and encodes compact `WA11` v1 tree
//! updates over `sex_pdx::a11y::OP_A11Y` to Silk Shell's `reader` + Whisper.

use super::{Browser, Doc};
use alloc::string::String;
use alloc::vec::Vec;
use sex_app::a11y::{self, WireNode};
use sex_web::sex_html::{self, style::Style, A11yNodeId, A11yTree, AriaRole, FocusWalker, LiveRegionDiff};

const MAX_NODES: usize = 48;
const MAX_LABEL_BYTES: usize = 160;
const MAX_DESC_BYTES: usize = 160;

fn role_to_accesskit(role: AriaRole) -> u8 {
    match role {
        AriaRole::RootWebArea | AriaRole::Document | AriaRole::Application => 104,
        AriaRole::StaticText | AriaRole::Paragraph | AriaRole::Caption
        | AriaRole::Code | AriaRole::Definition | AriaRole::Emphasis
        | AriaRole::Strong | AriaRole::Subscript | AriaRole::Superscript
        | AriaRole::Term | AriaRole::Time | AriaRole::Note
        | AriaRole::Insertion | AriaRole::Deletion | AriaRole::Math | AriaRole::Blockquote => 3,
        AriaRole::Img => 4,
        AriaRole::Link => 5,
        AriaRole::Row | AriaRole::RowGroup => 6,
        AriaRole::ListItem => 7,
        AriaRole::TreeItem => 9,
        AriaRole::Option => 10,
        AriaRole::MenuItem | AriaRole::MenuItemCheckbox | AriaRole::MenuItemRadio => 11,
        AriaRole::Checkbox => 15,
        AriaRole::Radio | AriaRole::RadioGroup => 16,
        AriaRole::TextBox => 17,
        AriaRole::Button => 18,
        AriaRole::Table | AriaRole::Grid | AriaRole::TreeGrid => 25,
        AriaRole::Switch => 29,
        AriaRole::Menu | AriaRole::MenuBar | AriaRole::Toolbar => 30,
        AriaRole::SearchBox => 32,
        AriaRole::Alert | AriaRole::AlertDialog => 44,
        AriaRole::ComboBox => 56,
        AriaRole::Dialog => 66,
        AriaRole::Heading => 80,
        AriaRole::List | AriaRole::ListBox | AriaRole::Feed | AriaRole::Directory => 87,
        AriaRole::Main | AriaRole::Article => 89,
        AriaRole::Navigation => 98,
        AriaRole::ProgressBar | AriaRole::Meter => 101,
        AriaRole::Search => 109,
        AriaRole::Slider => 113,
        AriaRole::SpinButton => 114,
        AriaRole::Status | AriaRole::Log | AriaRole::Marquee | AriaRole::Timer => 116,
        AriaRole::Tab => 120,
        AriaRole::TabList => 121,
        AriaRole::TabPanel => 122,
        AriaRole::Tooltip => 128,
        AriaRole::Tree => 129,
        AriaRole::Banner
        | AriaRole::Complementary
        | AriaRole::ContentInfo
        | AriaRole::Form
        | AriaRole::Region
        | AriaRole::GridCell
        | AriaRole::ScrollBar
        | AriaRole::Cell
        | AriaRole::ColumnHeader
        | AriaRole::Figure
        | AriaRole::Generic
        | AriaRole::Group
        | AriaRole::RowHeader
        | AriaRole::Separator => 14,
        AriaRole::Presentation | AriaRole::None => 0,
    }
}

fn clamp_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn wire_id(a11y_id: A11yNodeId) -> u64 {
    (a11y_id as u64).saturating_add(1)
}

fn dom_node_value(dom: &sex_html::dom::Dom, dom_id: usize) -> &str {
    dom.attr(dom_id, "value")
        .or_else(|| dom.attr(dom_id, "placeholder"))
        .unwrap_or("")
}

fn fallback_node_label(tree: &A11yTree, id: A11yNodeId, title: &str, url: &str) -> String {
    let node = &tree.nodes[id];
    if !node.name.is_empty() {
        return node.name.clone();
    }
    if id == A11yTree::ROOT {
        if !title.is_empty() {
            return String::from(title);
        }
        return if url.is_empty() {
            String::from("Kaleidoscope")
        } else {
            String::from(url)
        };
    }
    for &c in &node.children {
        if let Some(child) = tree.nodes.get(c) {
            if !child.name.is_empty() {
                return child.name.clone();
            }
        }
    }
    String::new()
}

fn select_nodes(tree: &A11yTree, focus_a11y: Option<A11yNodeId>) -> Vec<A11yNodeId> {
    let mut chosen = Vec::with_capacity(MAX_NODES);
    chosen.push(A11yTree::ROOT);
    if let Some(fid) = focus_a11y {
        if fid < tree.nodes.len() && fid != A11yTree::ROOT {
            chosen.push(fid);
        }
    }
    for node in &tree.nodes {
        if chosen.len() >= MAX_NODES {
            break;
        }
        if node.id == A11yTree::ROOT || Some(node.id) == focus_a11y {
            continue;
        }
        if node.props.hidden == Some(true) {
            continue;
        }
        let semantic = node.focusable
            || matches!(
                node.role,
                AriaRole::Heading
                    | AriaRole::Alert
                    | AriaRole::Main
                    | AriaRole::Navigation
                    | AriaRole::Search
                    | AriaRole::Link
                    | AriaRole::Button
                    | AriaRole::TextBox
                    | AriaRole::SearchBox
                    | AriaRole::Checkbox
                    | AriaRole::Radio
                    | AriaRole::ComboBox
                    | AriaRole::Switch
                    | AriaRole::Tab
            );
        if semantic && !node.name.is_empty() {
            chosen.push(node.id);
        }
    }
    chosen
}

fn encode_tree_payload(
    tree: &A11yTree,
    dom: &sex_html::dom::Dom,
    title: &str,
    url: &str,
    focus_a11y: Option<A11yNodeId>,
    live_alert: Option<&str>,
) -> Vec<u8> {
    let mut chosen = select_nodes(tree, focus_a11y);
    let mut child_ids: Vec<u64> = chosen.iter().skip(1).map(|&id| wire_id(id)).collect();
    let alert_wire_id = 0x10_0000u64;
    if live_alert.is_some() {
        child_ids.push(alert_wire_id);
    }

    let mut owned_labels: Vec<String> = Vec::with_capacity(chosen.len());
    for &id in &chosen {
        owned_labels.push(fallback_node_label(tree, id, title, url));
    }

    let focus_wire = if let Some(fid) = focus_a11y.filter(|&id| id < tree.nodes.len()) {
        wire_id(fid)
    } else if live_alert.is_some() {
        alert_wire_id
    } else {
        wire_id(A11yTree::ROOT)
    };

    let mut nodes: Vec<WireNode<'_>> = Vec::with_capacity(chosen.len() + 1);
    for (idx, &id) in chosen.iter().enumerate() {
        let n = &tree.nodes[id];
        let val = clamp_utf8(dom_node_value(dom, n.dom_id), MAX_LABEL_BYTES);
        nodes.push(WireNode {
            id: wire_id(id),
            role: role_to_accesskit(n.role),
            label: clamp_utf8(&owned_labels[idx], MAX_LABEL_BYTES),
            value: val,
            description: clamp_utf8(&n.description, MAX_DESC_BYTES),
            disabled: n.props.disabled,
            hidden: n.props.hidden == Some(true),
            children: if idx == 0 { &child_ids } else { &[] },
        });
    }
    if let Some(alert) = live_alert {
        nodes.push(WireNode {
            id: alert_wire_id,
            role: 44, // AccessKit Alert
            label: clamp_utf8(alert, MAX_LABEL_BYTES),
            value: "",
            description: "",
            disabled: false,
            hidden: false,
            children: &[],
        });
    }

    let mut bytes = a11y::encode_update(true, Some(wire_id(A11yTree::ROOT)), focus_wire, &nodes);
    if bytes.len() > sex_pdx::a11y::MAX_UPDATE {
        // Fallback: shrink to root + focused node so the active web element fits 4 KiB wire budget.
        let mut minimal = Vec::with_capacity(2);
        let focus_children = [focus_wire];
        minimal.push(WireNode {
            id: nodes[0].id,
            role: nodes[0].role,
            label: clamp_utf8(nodes[0].label, 64),
            value: "",
            description: "",
            disabled: false,
            hidden: false,
            children: if focus_wire != nodes[0].id { &focus_children } else { &[] },
        });
        if let Some(fnode) = nodes.iter().find(|n| n.id == focus_wire && n.id != nodes[0].id) {
            minimal.push(WireNode {
                id: fnode.id,
                role: fnode.role,
                label: clamp_utf8(fnode.label, 96),
                value: clamp_utf8(fnode.value, 64),
                description: clamp_utf8(fnode.description, 64),
                disabled: fnode.disabled,
                hidden: fnode.hidden,
                children: &[],
            });
        }
        bytes = a11y::encode_update(true, Some(nodes[0].id), focus_wire, &minimal);
        chosen.clear();
    }
    let _ = chosen;
    bytes
}

fn send_tree_payload(
    tree: &A11yTree,
    dom: &sex_html::dom::Dom,
    title: &str,
    url: &str,
    focus_a11y: Option<A11yNodeId>,
    live_alert: Option<&str>,
) -> bool {
    let bytes = encode_tree_payload(tree, dom, title, url, focus_a11y, live_alert);
    a11y::send_update(&bytes)
}

impl Browser {
    /// Rebuilds the cached DOM Accessibility Tree & FocusWalker after layout.
    pub(super) fn a11y_rebuild(&mut self, styles: &[Option<Style>]) {
        if self.in_frame.is_some() || self.visiting {
            return;
        }
        let dom = match &self.doc {
            Doc::Plain(d) => &d.dom,
            Doc::Scripted(s) => &s.page().dom,
        };
        let next_tree = A11yTree::build_from_nodes(dom, Some(styles));
        if let Some(prev_tree) = self.a11y_tree.as_ref() {
            let diff = LiveRegionDiff::diff(prev_tree, &next_tree);
            if let Some(first) = diff.announcements().first() {
                self.a11y_live_hint = Some(first.text.clone());
            }
        }
        let mut walker = FocusWalker::new(&next_tree);
        let mut restored_dom = None;
        if let Some(dom_id) = self.a11y_focus_dom {
            if let Some(node) = next_tree.nodes.iter().find(|n| n.dom_id == dom_id && n.focusable) {
                if walker.focus(node.id) {
                    restored_dom = Some(dom_id);
                }
            }
        }
        if restored_dom.is_none() {
            if let Some(link_dom) = self.focus.and_then(|i| self.page.links.get(i).map(|l| l.node)) {
                if let Some(node) = next_tree.nodes.iter().find(|n| n.dom_id == link_dom && n.focusable) {
                    let _ = walker.focus(node.id);
                }
                restored_dom = Some(link_dom);
            }
        }
        self.a11y_focus_dom = restored_dom;
        self.a11y_tree = Some(next_tree);
        self.a11y_walker = Some(walker);
        self.a11y_dirty = true;
    }

    /// Synchronizes `a11y_focus_dom` / `FocusWalker` from `self.focus` (`page.links`).
    pub(super) fn sync_a11y_link_focus(&mut self) {
        let link_dom = self.focus.and_then(|i| self.page.links.get(i).map(|l| l.node));
        self.a11y_focus_dom = link_dom;
        if let (Some(tree), Some(walker), Some(dom_id)) =
            (self.a11y_tree.as_ref(), self.a11y_walker.as_mut(), link_dom)
        {
            if let Some(node) = tree.nodes.iter().find(|n| n.dom_id == dom_id && n.focusable) {
                let _ = walker.focus(node.id);
            }
        }
        self.a11y_dirty = true;
    }

    /// Advances keyboard focus across the semantic `FocusWalker` (Tab / Shift+Tab).
    pub(super) fn step_a11y_focus(&mut self, back: bool) {
        let Some(next_id) = self.a11y_walker.as_mut().and_then(|w| {
            if back { w.prev_wrapping() } else { w.next_wrapping() }
        }) else {
            self.tab(back);
            return;
        };
        let Some(dom_id) = self
            .a11y_tree
            .as_ref()
            .and_then(|t| t.nodes.get(next_id).map(|n| n.dom_id))
        else {
            self.tab(back);
            return;
        };
        self.a11y_focus_dom = Some(dom_id);
        if let Some(link_idx) = self.page.links.iter().position(|l| l.node == dom_id) {
            self.focus = Some(link_idx);
            let l = &self.page.links[link_idx];
            let view = self.view.1;
            if l.y < self.scroll || l.y + l.h > self.scroll + view {
                self.scroll = (l.y - view / 3).clamp(0, self.max_scroll());
            }
        } else {
            self.focus = None;
            let doc_box = self.page.boxes.get(dom_id).copied().flatten();
            if let Some([_, by, _, bh]) = doc_box {
                let view = self.view.1;
                if by < self.scroll || by + bh > self.scroll + view {
                    self.scroll = (by - view / 3).clamp(0, self.max_scroll());
                }
            }
        }
        self.a11y_dirty = true;
        self.draw();
    }

    /// Emits `WA11` tree/focus updates to Whisper when screen reader is active.
    pub(super) fn a11y_flush(&mut self) {
        if self.in_frame.is_some() || self.visiting {
            return;
        }
        let state_changed = a11y::changed();
        if !a11y::on() {
            self.a11y_dirty = false;
            self.a11y_live_hint = None;
            return;
        }
        if !state_changed && !self.a11y_dirty {
            return;
        }
        let Some(tree) = self.a11y_tree.as_ref() else {
            return;
        };
        let focus_a11y = self
            .a11y_walker
            .as_ref()
            .and_then(|w| w.current())
            .or_else(|| {
                self.a11y_focus_dom.and_then(|dom_id| {
                    tree.nodes
                        .iter()
                        .find(|n| n.dom_id == dom_id)
                        .map(|n| n.id)
                })
            });
        let dom = match &self.doc {
            Doc::Plain(d) => &d.dom,
            Doc::Scripted(s) => &s.page().dom,
        };
        let live_alert = self.a11y_live_hint.take();
        if send_tree_payload(
            tree,
            dom,
            &self.page.title,
            &self.url,
            focus_a11y,
            live_alert.as_deref(),
        ) {
            self.a11y_dirty = false;
        }
    }
}
