//! SexOS System-Wide Accessibility Tree, Screen Reader & Magnifier Engine (`sex-a11y`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! and pure integer math (`+soft-float` safe, Q16.16 fixed-point zoom).
//!
//! # Components
//! - [`A11yTree`]: Unified accessibility tree with cycle-safe hierarchy validation
//!   and keyboard focus traversal skipping disabled/hidden nodes.
//! - [`ScreenReaderEngine`]: Priority speech queue with strict password redaction
//!   and immediate interruption of polite speech by assertive alerts and focus changes.
//! - [`ScreenMagnifier`]: Pure-integer Q16.16 (`1.5x..=8.0x`) screen magnifier computing
//!   exact screen-clamped source viewports tracking pointer or text caret positions.
//! - [`VisualAssistPolicy`]: High-contrast mode, reduced-motion policy, and minimum
//!   readable font-scale enforcement in permille.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

/// Unique identifier for a node in [`A11yTree`].
pub type NodeId = u64;

/// Q16.16 fixed-point representation of `1.0x`.
pub const Q16_ONE: u32 = 65_536;
/// Minimum allowed magnifier zoom: `1.5x` in Q16.16 (`1.5 * 65536 = 98_304`).
pub const MIN_ZOOM_Q16: u32 = 98_304;
/// Maximum allowed magnifier zoom: `8.0x` in Q16.16 (`8.0 * 65536 = 524_288`).
pub const MAX_ZOOM_Q16: u32 = 524_288;
/// Default zoom increment/decrement step: `0.5x` in Q16.16 (`32_768`).
pub const DEFAULT_ZOOM_STEP_Q16: u32 = 32_768;

/// Default minimum font scale in permille (`1000` = 100%).
pub const DEFAULT_MIN_FONT_SCALE_PERMILLE: u16 = 1000;
/// Lower clamp bound for readable font scale policy (`1000` = 100%).
pub const MIN_READABLE_FONT_SCALE_PERMILLE: u16 = 1000;
/// Upper clamp bound for readable font scale policy (`4000` = 400%).
pub const MAX_READABLE_FONT_SCALE_PERMILLE: u16 = 4000;

/// Integer axis-aligned screen rectangle in pixels.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// Creates a new rectangle.
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns the right edge (`x + width`, saturating).
    #[inline]
    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    /// Returns the bottom edge (`y + height`, saturating).
    #[inline]
    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// Returns the integer center point `(cx, cy)`.
    #[inline]
    pub const fn center(self) -> (u32, u32) {
        (
            self.x.saturating_add(self.width / 2),
            self.y.saturating_add(self.height / 2),
        )
    }
}

/// Semantic role of an accessibility node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum A11yRole {
    Window,
    Button,
    TextField,
    Menu,
    MenuItem,
    Link,
    Slider,
    Checkbox,
    Heading,
    LiveRegion,
    List,
    ListItem,
}

impl A11yRole {
    /// Returns the concise human-readable role label used by the screen reader.
    pub const fn spoken_name(self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Button => "button",
            Self::TextField => "text field",
            Self::Menu => "menu",
            Self::MenuItem => "menu item",
            Self::Link => "link",
            Self::Slider => "slider",
            Self::Checkbox => "checkbox",
            Self::Heading => "heading",
            Self::LiveRegion => "live region",
            Self::List => "list",
            Self::ListItem => "list item",
        }
    }

    /// Returns whether controls of this role are keyboard-focusable by default.
    pub const fn is_focusable_by_default(self) -> bool {
        matches!(
            self,
            Self::Button
                | Self::TextField
                | Self::MenuItem
                | Self::Link
                | Self::Slider
                | Self::Checkbox
                | Self::ListItem
        )
    }
}

/// Bitflag state mask for an accessibility node.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct A11yStateFlags(u32);

impl A11yStateFlags {
    pub const NONE: Self = Self(0);
    pub const FOCUSED: Self = Self(1 << 0);
    pub const DISABLED: Self = Self(1 << 1);
    pub const CHECKED: Self = Self(1 << 2);
    pub const EXPANDED: Self = Self(1 << 3);
    pub const PASSWORD_MASKED: Self = Self(1 << 4);
    pub const HIDDEN: Self = Self(1 << 5);

    const ALL_BITS: u32 = Self::FOCUSED.0
        | Self::DISABLED.0
        | Self::CHECKED.0
        | Self::EXPANDED.0
        | Self::PASSWORD_MASKED.0
        | Self::HIDDEN.0;

    /// Returns an empty flag set.
    #[inline]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Returns the raw bit representation.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Constructs flags from raw bits, truncating unknown bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    /// Returns `true` if no flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Inserts the specified flags.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Removes the specified flags.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Sets or clears `other` depending on `value`.
    #[inline]
    pub fn set(&mut self, other: Self, value: bool) {
        if value {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }

    /// Returns the bitwise union of two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise intersection of two flag sets.
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl BitOr for A11yStateFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for A11yStateFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl BitAnd for A11yStateFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for A11yStateFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Announcement politeness level for live regions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LivePoliteness {
    #[default]
    Off,
    Polite,
    Assertive,
}

/// Errors produced by [`A11yTree`] operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum A11yError {
    DuplicateNode(NodeId),
    NodeNotFound(NodeId),
    ParentNotFound(NodeId),
    CycleDetected { node: NodeId, parent: NodeId },
    NotFocusable(NodeId),
    BrokenLink { node: NodeId, parent: NodeId },
}

/// A single node in the unified accessibility tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A11yNode {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub role: A11yRole,
    pub name: String,
    pub value: Option<String>,
    pub description: Option<String>,
    pub states: A11yStateFlags,
    pub live: LivePoliteness,
    pub bounds: Rect,
    pub caret_pos: Option<(i32, i32)>,
    pub focusable: bool,
    pub heading_level: Option<u8>,
}

impl A11yNode {
    /// Creates a new accessibility node with sensible defaults for its role.
    pub fn new(id: NodeId, role: A11yRole, name: impl Into<String>) -> Self {
        Self {
            id,
            parent: None,
            children: Vec::new(),
            role,
            name: name.into(),
            value: None,
            description: None,
            states: A11yStateFlags::NONE,
            live: LivePoliteness::Off,
            bounds: Rect::default(),
            caret_pos: None,
            focusable: role.is_focusable_by_default(),
            heading_level: None,
        }
    }

    /// Sets the parent node ID.
    pub fn with_parent(mut self, parent: NodeId) -> Self {
        self.parent = Some(parent);
        self
    }

    /// Sets the node value (e.g. text field contents or slider reading).
    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value = Some(value.into());
        self
    }

    /// Sets the accessible description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Sets state flags.
    pub fn with_states(mut self, states: A11yStateFlags) -> Self {
        self.states = states;
        self
    }

    /// Sets live-region politeness.
    pub fn with_live(mut self, live: LivePoliteness) -> Self {
        self.live = live;
        self
    }

    /// Sets bounding rectangle in screen pixels.
    pub fn with_bounds(mut self, bounds: Rect) -> Self {
        self.bounds = bounds;
        self
    }

    /// Sets text caret position in screen coordinates.
    pub fn with_caret_pos(mut self, x: i32, y: i32) -> Self {
        self.caret_pos = Some((x, y));
        self
    }

    /// Overrides whether this node can receive keyboard focus.
    pub fn with_focusable(mut self, focusable: bool) -> Self {
        self.focusable = focusable;
        self
    }

    /// Sets heading level (typically `1..=6`).
    pub fn with_heading_level(mut self, level: u8) -> Self {
        self.heading_level = Some(level);
        self
    }
}

/// System-wide unified accessibility tree.
#[derive(Clone, Debug, Default)]
pub struct A11yTree {
    nodes: BTreeMap<NodeId, A11yNode>,
    roots: Vec<NodeId>,
    focused: Option<NodeId>,
}

impl A11yTree {
    /// Creates an empty accessibility tree.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of nodes in the tree.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the tree has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns the root node IDs in insertion order.
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// Returns an immutable reference to a node by ID.
    pub fn get(&self, id: NodeId) -> Option<&A11yNode> {
        self.nodes.get(&id)
    }

    /// Returns a mutable reference to a node by ID.
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut A11yNode> {
        self.nodes.get_mut(&id)
    }

    /// Returns the currently focused node ID, if any.
    pub fn focused_id(&self) -> Option<NodeId> {
        self.focused
    }

    /// Returns the currently focused node, if any.
    pub fn focused_node(&self) -> Option<&A11yNode> {
        self.focused.and_then(|id| self.nodes.get(&id))
    }

    /// Inserts a node into the tree, validating uniqueness, parent existence, and acyclicity.
    pub fn add_node(&mut self, mut node: A11yNode) -> Result<(), A11yError> {
        let id = node.id;
        if self.nodes.contains_key(&id) {
            return Err(A11yError::DuplicateNode(id));
        }

        if let Some(pid) = node.parent {
            if pid == id {
                return Err(A11yError::CycleDetected {
                    node: id,
                    parent: pid,
                });
            }
            if !self.nodes.contains_key(&pid) {
                return Err(A11yError::ParentNotFound(pid));
            }
            if self.would_create_cycle(id, pid) {
                return Err(A11yError::CycleDetected {
                    node: id,
                    parent: pid,
                });
            }
        }

        let requested_focus = node.states.contains(A11yStateFlags::FOCUSED);
        node.states.remove(A11yStateFlags::FOCUSED);
        node.children.clear();

        let parent = node.parent;
        self.nodes.insert(id, node);

        if let Some(pid) = parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.push(id);
            }
        } else {
            self.roots.push(id);
        }

        if requested_focus && self.is_navigable(id) {
            let _ = self.set_focus(id);
        }

        Ok(())
    }

    /// Reparents `node_id` under `new_parent` (or makes it a root if `None`), refusing any cycle.
    pub fn reparent(
        &mut self,
        node_id: NodeId,
        new_parent: Option<NodeId>,
    ) -> Result<(), A11yError> {
        let old_parent = self
            .nodes
            .get(&node_id)
            .ok_or(A11yError::NodeNotFound(node_id))?
            .parent;

        if old_parent == new_parent {
            return Ok(());
        }

        if let Some(pid) = new_parent {
            if pid == node_id {
                return Err(A11yError::CycleDetected {
                    node: node_id,
                    parent: pid,
                });
            }
            if !self.nodes.contains_key(&pid) {
                return Err(A11yError::ParentNotFound(pid));
            }
            if self.would_create_cycle(node_id, pid) {
                return Err(A11yError::CycleDetected {
                    node: node_id,
                    parent: pid,
                });
            }
        }

        // Detach from old parent or roots.
        if let Some(old_pid) = old_parent {
            if let Some(old_pnode) = self.nodes.get_mut(&old_pid) {
                old_pnode.children.retain(|&c| c != node_id);
            }
        } else {
            self.roots.retain(|&r| r != node_id);
        }

        // Attach to new parent or roots.
        if let Some(new_pid) = new_parent {
            if let Some(new_pnode) = self.nodes.get_mut(&new_pid) {
                new_pnode.children.push(node_id);
            }
        } else {
            self.roots.push(node_id);
        }

        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.parent = new_parent;
        }

        Ok(())
    }

    /// Checks whether setting `node`'s parent to `candidate_parent` would introduce a cycle.
    fn would_create_cycle(&self, node: NodeId, candidate_parent: NodeId) -> bool {
        let mut cursor = Some(candidate_parent);
        let mut steps = 0usize;
        let max_steps = self.nodes.len().saturating_add(1);

        while let Some(curr) = cursor {
            if curr == node {
                return true;
            }
            steps += 1;
            if steps > max_steps {
                return true;
            }
            cursor = self.nodes.get(&curr).and_then(|n| n.parent);
        }
        false
    }

    /// Validates the entire parent-child hierarchy for acyclicity and link consistency.
    pub fn validate_hierarchy(&self) -> Result<(), A11yError> {
        for (&id, node) in &self.nodes {
            // Walk ancestor chain with a visited set to guarantee acyclicity.
            let mut visited = BTreeSet::new();
            visited.insert(id);
            let mut cursor = node.parent;
            while let Some(pid) = cursor {
                if !visited.insert(pid) {
                    return Err(A11yError::CycleDetected {
                        node: id,
                        parent: pid,
                    });
                }
                let pnode = self.nodes.get(&pid).ok_or(A11yError::ParentNotFound(pid))?;
                cursor = pnode.parent;
            }

            // Verify parent's children list contains this node.
            if let Some(pid) = node.parent {
                let pnode = self.nodes.get(&pid).ok_or(A11yError::ParentNotFound(pid))?;
                if !pnode.children.contains(&id) {
                    return Err(A11yError::BrokenLink {
                        node: id,
                        parent: pid,
                    });
                }
            } else if !self.roots.contains(&id) {
                return Err(A11yError::BrokenLink {
                    node: id,
                    parent: 0,
                });
            }

            // Verify every child points back to this node.
            for &child_id in &node.children {
                let child = self
                    .nodes
                    .get(&child_id)
                    .ok_or(A11yError::NodeNotFound(child_id))?;
                if child.parent != Some(id) {
                    return Err(A11yError::BrokenLink {
                        node: child_id,
                        parent: id,
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if the node or any of its ancestors has the `HIDDEN` flag.
    pub fn is_effectively_hidden(&self, id: NodeId) -> bool {
        self.has_ancestor_flag(id, A11yStateFlags::HIDDEN)
    }

    /// Returns `true` if the node or any of its ancestors has the `DISABLED` flag.
    pub fn is_effectively_disabled(&self, id: NodeId) -> bool {
        self.has_ancestor_flag(id, A11yStateFlags::DISABLED)
    }

    fn has_ancestor_flag(&self, id: NodeId, flag: A11yStateFlags) -> bool {
        let mut cursor = Some(id);
        let mut steps = 0usize;
        let max_steps = self.nodes.len().saturating_add(1);

        while let Some(curr) = cursor {
            if steps > max_steps {
                return true;
            }
            steps += 1;
            let Some(node) = self.nodes.get(&curr) else {
                return false;
            };
            if node.states.contains(flag) {
                return true;
            }
            cursor = node.parent;
        }
        false
    }

    /// Returns `true` if the node exists, is focusable, and is neither hidden nor disabled.
    pub fn is_navigable(&self, id: NodeId) -> bool {
        let Some(node) = self.nodes.get(&id) else {
            return false;
        };
        node.focusable && !self.is_effectively_hidden(id) && !self.is_effectively_disabled(id)
    }

    /// Updates state flags on an existing node, keeping focus invariant consistent.
    pub fn set_node_states(
        &mut self,
        id: NodeId,
        states: A11yStateFlags,
    ) -> Result<(), A11yError> {
        let node = self.nodes.get_mut(&id).ok_or(A11yError::NodeNotFound(id))?;
        let was_focused = self.focused == Some(id);
        node.states = states;
        node.states.set(A11yStateFlags::FOCUSED, was_focused);
        Ok(())
    }

    /// Explicitly focuses a navigable node.
    pub fn set_focus(&mut self, id: NodeId) -> Result<&A11yNode, A11yError> {
        if !self.nodes.contains_key(&id) {
            return Err(A11yError::NodeNotFound(id));
        }
        if !self.is_navigable(id) {
            return Err(A11yError::NotFocusable(id));
        }
        if let Some(prev) = self.focused {
            if let Some(prev_node) = self.nodes.get_mut(&prev) {
                prev_node.states.remove(A11yStateFlags::FOCUSED);
            }
        }
        self.focused = Some(id);
        let node = self.nodes.get_mut(&id).ok_or(A11yError::NodeNotFound(id))?;
        node.states.insert(A11yStateFlags::FOCUSED);
        Ok(node)
    }

    /// Clears keyboard focus from the tree.
    pub fn clear_focus(&mut self) {
        if let Some(prev) = self.focused.take() {
            if let Some(prev_node) = self.nodes.get_mut(&prev) {
                prev_node.states.remove(A11yStateFlags::FOCUSED);
            }
        }
    }

    /// Returns all currently navigable node IDs in pre-order DFS traversal order.
    pub fn traversal_order(&self) -> Vec<NodeId> {
        let mut order = Vec::new();
        let mut visited = BTreeSet::new();
        let mut stack: Vec<NodeId> = Vec::new();

        for &root in self.roots.iter().rev() {
            stack.push(root);
        }

        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(node) = self.nodes.get(&id) else {
                continue;
            };
            // Hidden subtrees are skipped completely.
            if node.states.contains(A11yStateFlags::HIDDEN) {
                continue;
            }
            if node.focusable && !self.is_effectively_disabled(id) {
                order.push(id);
            }
            for &child in node.children.iter().rev() {
                stack.push(child);
            }
        }

        order
    }

    /// Moves keyboard focus to the next navigable node, skipping disabled/hidden nodes
    /// and wrapping cleanly from the last navigable node back to the first.
    pub fn focus_next(&mut self) -> Option<NodeId> {
        let order = self.traversal_order();
        if order.is_empty() {
            self.clear_focus();
            return None;
        }

        let next_id = match self.focused.and_then(|cur| order.iter().position(|&id| id == cur)) {
            Some(idx) => order[(idx + 1) % order.len()],
            None => order[0],
        };

        let _ = self.set_focus(next_id);
        Some(next_id)
    }

    /// Moves keyboard focus to the previous navigable node, skipping disabled/hidden nodes
    /// and wrapping cleanly from the first navigable node back to the last.
    pub fn focus_prev(&mut self) -> Option<NodeId> {
        let order = self.traversal_order();
        if order.is_empty() {
            self.clear_focus();
            return None;
        }

        let prev_id = match self.focused.and_then(|cur| order.iter().position(|&id| id == cur)) {
            Some(idx) => order[(idx + order.len() - 1) % order.len()],
            None => order[order.len() - 1],
        };

        let _ = self.set_focus(prev_id);
        Some(prev_id)
    }
}

/// Priority level for queued screen reader utterances.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpeechPriority {
    /// Queued in FIFO order; interrupted immediately by `Focus` or `Assertive`.
    Polite,
    /// Focus navigation announcement; interrupts queued `Polite` utterances immediately.
    Focus,
    /// High-priority live region alert; interrupts queued `Polite` utterances immediately.
    Assertive,
}

/// A single spoken utterance managed by [`ScreenReaderEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Utterance {
    pub text: String,
    pub priority: SpeechPriority,
    pub source_node: Option<NodeId>,
}

/// System-wide screen reader speech queue and node descriptor.
#[derive(Clone, Debug)]
pub struct ScreenReaderEngine {
    enabled: bool,
    queue: VecDeque<Utterance>,
    speaking: Option<Utterance>,
}

impl Default for ScreenReaderEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ScreenReaderEngine {
    /// Creates an enabled screen reader engine with an empty speech queue.
    pub fn new() -> Self {
        Self {
            enabled: true,
            queue: VecDeque::new(),
            speaking: None,
        }
    }

    /// Returns whether the screen reader is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables the screen reader. Disabling clears pending speech.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.clear();
        }
    }

    /// Clears all pending and currently speaking utterances.
    pub fn clear(&mut self) {
        self.queue.clear();
        self.speaking = None;
    }

    /// Returns the number of queued utterances waiting to be spoken.
    pub fn pending_len(&self) -> usize {
        self.queue.len()
    }

    /// Returns the pending utterance queue for inspection.
    pub fn pending(&self) -> &VecDeque<Utterance> {
        &self.queue
    }

    /// Returns the utterance currently being spoken, if any.
    pub fn currently_speaking(&self) -> Option<&Utterance> {
        self.speaking.as_ref()
    }

    /// Marks the currently speaking utterance as finished.
    pub fn finish_current(&mut self) {
        self.speaking = None;
    }

    /// Dequeues the next utterance to speak and marks it as currently speaking.
    pub fn next_utterance(&mut self) -> Option<Utterance> {
        let next = self.queue.pop_front()?;
        self.speaking = Some(next.clone());
        Some(next)
    }

    /// Generates a spoken description for an accessibility node.
    ///
    /// **Security guarantee:** When [`A11yStateFlags::PASSWORD_MASKED`] is set,
    /// `node.value` is strictly redacted and never spoken aloud.
    pub fn describe_node(node: &A11yNode) -> String {
        let mut parts: Vec<String> = Vec::new();

        if !node.name.is_empty() {
            parts.push(node.name.clone());
        }

        let is_password = node.states.contains(A11yStateFlags::PASSWORD_MASKED);
        if is_password && node.role == A11yRole::TextField {
            parts.push("password text field".to_string());
        } else if node.role == A11yRole::Heading {
            if let Some(level) = node.heading_level {
                parts.push(format!("heading level {}", level));
            } else {
                parts.push(node.role.spoken_name().to_string());
            }
        } else {
            parts.push(node.role.spoken_name().to_string());
        }

        if is_password {
            // Strictly redact password content: never leak characters or length.
            parts.push("password hidden".to_string());
        } else if let Some(ref val) = node.value {
            if !val.is_empty() {
                parts.push(val.clone());
            }
        }

        if node.role == A11yRole::Checkbox {
            if node.states.contains(A11yStateFlags::CHECKED) {
                parts.push("checked".to_string());
            } else {
                parts.push("unchecked".to_string());
            }
        } else if node.states.contains(A11yStateFlags::CHECKED) {
            parts.push("checked".to_string());
        }

        if node.states.contains(A11yStateFlags::EXPANDED) {
            parts.push("expanded".to_string());
        }

        if node.states.contains(A11yStateFlags::DISABLED) {
            parts.push("disabled".to_string());
        }

        if !is_password {
            if let Some(ref desc) = node.description {
                if !desc.is_empty() {
                    parts.push(desc.clone());
                }
            }
        }

        parts.join(", ")
    }

    /// Enqueues an utterance according to priority rules:
    /// - `Assertive` immediately drops all queued `Polite` utterances, interrupts any
    ///   currently speaking `Polite` or `Focus` utterance, and is placed ahead of non-assertive items.
    /// - `Focus` immediately drops all queued `Polite` and stale `Focus` utterances,
    ///   interrupts any currently speaking `Polite` or `Focus` utterance, and queues after
    ///   any pending `Assertive` alerts.
    /// - `Polite` appends to the back of the queue without interrupting anything.
    pub fn enqueue(
        &mut self,
        text: impl Into<String>,
        priority: SpeechPriority,
        source_node: Option<NodeId>,
    ) {
        if !self.enabled {
            return;
        }
        let text = text.into();
        if text.is_empty() {
            return;
        }

        let utterance = Utterance {
            text,
            priority,
            source_node,
        };

        match priority {
            SpeechPriority::Polite => {
                self.queue.push_back(utterance);
            }
            SpeechPriority::Focus => {
                // Interrupt any currently speaking polite or stale focus utterance.
                if let Some(ref current) = self.speaking {
                    if current.priority != SpeechPriority::Assertive {
                        self.speaking = None;
                    }
                }
                // Drop queued polite and superseded focus utterances immediately.
                self.queue
                    .retain(|u| u.priority == SpeechPriority::Assertive);
                self.queue.push_back(utterance);
            }
            SpeechPriority::Assertive => {
                // Interrupt any currently speaking polite or focus utterance.
                if let Some(ref current) = self.speaking {
                    if current.priority != SpeechPriority::Assertive {
                        self.speaking = None;
                    }
                }
                // Drop all queued polite utterances immediately.
                self.queue
                    .retain(|u| u.priority != SpeechPriority::Polite);

                // Insert right after any already-queued Assertive utterances (FIFO among Assertive),
                // ahead of any Focus utterances.
                let insert_pos = self
                    .queue
                    .iter()
                    .take_while(|u| u.priority == SpeechPriority::Assertive)
                    .count();
                self.queue.insert(insert_pos, utterance);
            }
        }
    }

    /// Announces a newly focused node, interrupting any queued `Polite` speech immediately.
    pub fn announce_focus(&mut self, node: &A11yNode) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let spoken = Self::describe_node(node);
        self.enqueue(spoken.clone(), SpeechPriority::Focus, Some(node.id));
        Some(spoken)
    }

    /// Announces a live-region update according to `node.live` politeness.
    /// Returns `true` if an utterance was queued.
    pub fn announce_live_region(&mut self, node: &A11yNode, message: &str) -> bool {
        if !self.enabled {
            return false;
        }
        let priority = match node.live {
            LivePoliteness::Off => return false,
            LivePoliteness::Polite => SpeechPriority::Polite,
            LivePoliteness::Assertive => SpeechPriority::Assertive,
        };
        let safe_text = if node.states.contains(A11yStateFlags::PASSWORD_MASKED) {
            "password hidden".to_string()
        } else {
            message.to_string()
        };
        if safe_text.is_empty() {
            return false;
        }
        self.enqueue(safe_text, priority, Some(node.id));
        true
    }
}

/// Tracking input for [`ScreenMagnifier`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrackingTarget {
    Pointer { x: i32, y: i32 },
    TextCaret { x: i32, y: i32 },
}

/// Pure-integer Q16.16 screen magnifier (`1.5x..=8.0x`).
///
/// Computes exact source viewport rectangles `(x, y, width, height)` clamped so they
/// never exceed screen bounds at any corner or zoom level.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScreenMagnifier {
    screen_width: u32,
    screen_height: u32,
    zoom_q16: u32,
    enabled: bool,
    focus_x: u32,
    focus_y: u32,
}

impl ScreenMagnifier {
    /// Creates a new magnifier for the given screen dimensions, defaulting to `2.0x` zoom
    /// centered on the screen.
    pub const fn new(screen_width: u32, screen_height: u32) -> Self {
        Self {
            screen_width,
            screen_height,
            zoom_q16: Q16_ONE * 2, // 2.0x default, within 1.5x..=8.0x
            enabled: true,
            focus_x: screen_width / 2,
            focus_y: screen_height / 2,
        }
    }

    /// Returns whether magnification is enabled.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables magnification.
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns the screen dimensions `(width, height)`.
    #[inline]
    pub const fn screen_size(&self) -> (u32, u32) {
        (self.screen_width, self.screen_height)
    }

    /// Updates screen dimensions and re-clamps the focus point.
    pub fn set_screen_size(&mut self, width: u32, height: u32) {
        self.screen_width = width;
        self.screen_height = height;
        self.focus_x = self.focus_x.min(width);
        self.focus_y = self.focus_y.min(height);
    }

    /// Returns the current Q16.16 zoom factor (always in `MIN_ZOOM_Q16..=MAX_ZOOM_Q16`).
    #[inline]
    pub const fn zoom_q16(&self) -> u32 {
        self.zoom_q16
    }

    /// Clamps a Q16.16 zoom factor into `1.5x..=8.0x` (`98_304..=524_288`).
    #[inline]
    pub const fn clamp_zoom_q16(zoom_q16: u32) -> u32 {
        if zoom_q16 < MIN_ZOOM_Q16 {
            MIN_ZOOM_Q16
        } else if zoom_q16 > MAX_ZOOM_Q16 {
            MAX_ZOOM_Q16
        } else {
            zoom_q16
        }
    }

    /// Sets the Q16.16 zoom factor, clamping strictly to `1.5x..=8.0x`.
    pub fn set_zoom_q16(&mut self, zoom_q16: u32) -> u32 {
        self.zoom_q16 = Self::clamp_zoom_q16(zoom_q16);
        self.zoom_q16
    }

    /// Increases zoom by `delta_q16`, saturating at `MAX_ZOOM_Q16` (`8.0x`).
    pub fn zoom_in(&mut self, delta_q16: u32) -> u32 {
        self.set_zoom_q16(self.zoom_q16.saturating_add(delta_q16))
    }

    /// Decreases zoom by `delta_q16`, saturating at `MIN_ZOOM_Q16` (`1.5x`).
    pub fn zoom_out(&mut self, delta_q16: u32) -> u32 {
        self.set_zoom_q16(self.zoom_q16.saturating_sub(delta_q16))
    }

    /// Advances zoom smoothly toward `target_zoom_q16` using pure-integer Q16.16 interpolation
    /// with blend factor `alpha_q16` (`0..=Q16_ONE`).
    pub fn smooth_zoom_step(&mut self, target_zoom_q16: u32, alpha_q16: u32) -> u32 {
        let target = Self::clamp_zoom_q16(target_zoom_q16);
        let alpha = alpha_q16.min(Q16_ONE) as u64;
        if alpha == 0 || self.zoom_q16 == target {
            return self.zoom_q16;
        }
        if alpha == Q16_ONE as u64 {
            self.zoom_q16 = target;
            return self.zoom_q16;
        }
        let next = if target > self.zoom_q16 {
            let diff = (target - self.zoom_q16) as u64;
            let step = ((diff * alpha) >> 16).max(1) as u32;
            self.zoom_q16.saturating_add(step).min(target)
        } else {
            let diff = (self.zoom_q16 - target) as u64;
            let step = ((diff * alpha) >> 16).max(1) as u32;
            self.zoom_q16.saturating_sub(step).max(target)
        };
        self.zoom_q16 = Self::clamp_zoom_q16(next);
        self.zoom_q16
    }

    /// Returns the current clamped focus point `(x, y)`.
    #[inline]
    pub const fn focus_point(&self) -> (u32, u32) {
        (self.focus_x, self.focus_y)
    }

    /// Clamps a signed coordinate to `0..=bound`.
    #[inline]
    const fn clamp_coord(coord: i32, bound: u32) -> u32 {
        if coord <= 0 {
            0
        } else {
            let u = coord as u32;
            if u > bound {
                bound
            } else {
                u
            }
        }
    }

    /// Updates the focus point to track a pointer or text caret and returns the clamped viewport.
    pub fn track(&mut self, target: TrackingTarget) -> Rect {
        let (x, y) = match target {
            TrackingTarget::Pointer { x, y } | TrackingTarget::TextCaret { x, y } => (x, y),
        };
        self.focus_x = Self::clamp_coord(x, self.screen_width);
        self.focus_y = Self::clamp_coord(y, self.screen_height);
        self.viewport_rect()
    }

    /// Convenience wrapper to track a pointer position.
    pub fn track_pointer(&mut self, x: i32, y: i32) -> Rect {
        self.track(TrackingTarget::Pointer { x, y })
    }

    /// Convenience wrapper to track a focused text caret position.
    pub fn track_caret(&mut self, x: i32, y: i32) -> Rect {
        self.track(TrackingTarget::TextCaret { x, y })
    }

    /// Tracks a focused accessibility node: uses its `caret_pos` if present, otherwise its bounds center.
    pub fn track_focused_node(&mut self, node: &A11yNode) -> Rect {
        if let Some((cx, cy)) = node.caret_pos {
            self.track_caret(cx, cy)
        } else {
            let (cx, cy) = node.bounds.center();
            self.focus_x = cx.min(self.screen_width);
            self.focus_y = cy.min(self.screen_height);
            self.viewport_rect()
        }
    }

    /// Smoothly pans the focus point toward `(target_x, target_y)` using Q16.16 `alpha_q16`
    /// and returns the clamped viewport rectangle.
    pub fn smooth_pan_step(&mut self, target_x: i32, target_y: i32, alpha_q16: u32) -> Rect {
        let tx = Self::clamp_coord(target_x, self.screen_width);
        let ty = Self::clamp_coord(target_y, self.screen_height);
        let alpha = alpha_q16.min(Q16_ONE) as u64;

        if alpha == Q16_ONE as u64 {
            self.focus_x = tx;
            self.focus_y = ty;
        } else if alpha > 0 {
            self.focus_x = Self::lerp_u32(self.focus_x, tx, alpha);
            self.focus_y = Self::lerp_u32(self.focus_y, ty, alpha);
        }

        self.viewport_rect()
    }

    #[inline]
    fn lerp_u32(cur: u32, target: u32, alpha_q16: u64) -> u32 {
        if cur == target {
            return cur;
        }
        if target > cur {
            let diff = (target - cur) as u64;
            let step = ((diff * alpha_q16) >> 16).max(1) as u32;
            cur.saturating_add(step).min(target)
        } else {
            let diff = (cur - target) as u64;
            let step = ((diff * alpha_q16) >> 16).max(1) as u32;
            cur.saturating_sub(step).max(target)
        }
    }

    /// Computes the exact source viewport rectangle `(x, y, width, height)` in screen pixels,
    /// guaranteed never to exceed `(screen_width, screen_height)`.
    pub const fn viewport_rect(&self) -> Rect {
        if self.screen_width == 0 || self.screen_height == 0 {
            return Rect::new(0, 0, 0, 0);
        }
        if !self.enabled {
            return Rect::new(0, 0, self.screen_width, self.screen_height);
        }

        let zoom = Self::clamp_zoom_q16(self.zoom_q16) as u64;
        let raw_w = ((self.screen_width as u64) * (Q16_ONE as u64)) / zoom;
        let raw_h = ((self.screen_height as u64) * (Q16_ONE as u64)) / zoom;

        let width = if raw_w == 0 {
            1
        } else if raw_w > self.screen_width as u64 {
            self.screen_width
        } else {
            raw_w as u32
        };

        let height = if raw_h == 0 {
            1
        } else if raw_h > self.screen_height as u64 {
            self.screen_height
        } else {
            raw_h as u32
        };

        let max_x = self.screen_width - width;
        let max_y = self.screen_height - height;

        let desired_x = self.focus_x.saturating_sub(width / 2);
        let desired_y = self.focus_y.saturating_sub(height / 2);

        let x = if desired_x > max_x { max_x } else { desired_x };
        let y = if desired_y > max_y { max_y } else { desired_y };

        Rect::new(x, y, width, height)
    }
}

/// System-wide visual accessibility policy.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VisualAssistPolicy {
    /// Enables high-contrast colors, stronger borders, and thicker focus rings.
    pub high_contrast: bool,
    /// Disables glass blur transitions and window open/close/move animations.
    pub reduced_motion: bool,
    /// Minimum readable font scale in permille (`1000` = 100%, `1500` = 150%, etc.).
    pub min_font_scale_permille: u16,
}

impl Default for VisualAssistPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualAssistPolicy {
    /// Creates a standard default visual policy.
    pub const fn new() -> Self {
        Self {
            high_contrast: false,
            reduced_motion: false,
            min_font_scale_permille: DEFAULT_MIN_FONT_SCALE_PERMILLE,
        }
    }

    /// Creates a preset enabling high contrast, reduced motion, and 125% minimum font scale.
    pub const fn high_contrast_preset() -> Self {
        Self {
            high_contrast: true,
            reduced_motion: true,
            min_font_scale_permille: 1250,
        }
    }

    /// Sets high-contrast mode.
    pub fn set_high_contrast(&mut self, enabled: bool) {
        self.high_contrast = enabled;
    }

    /// Sets reduced-motion mode (disables glass/window animations when `true`).
    pub fn set_reduced_motion(&mut self, enabled: bool) {
        self.reduced_motion = enabled;
    }

    /// Sets minimum readable font scale in permille, clamped to `1000..=4000`.
    pub fn set_min_font_scale_permille(&mut self, permille: u16) -> u16 {
        self.min_font_scale_permille = Self::clamp_font_scale_permille(permille);
        self.min_font_scale_permille
    }

    /// Clamps a permille value to `MIN_READABLE_FONT_SCALE_PERMILLE..=MAX_READABLE_FONT_SCALE_PERMILLE`.
    #[inline]
    pub const fn clamp_font_scale_permille(permille: u16) -> u16 {
        if permille < MIN_READABLE_FONT_SCALE_PERMILLE {
            MIN_READABLE_FONT_SCALE_PERMILLE
        } else if permille > MAX_READABLE_FONT_SCALE_PERMILLE {
            MAX_READABLE_FONT_SCALE_PERMILLE
        } else {
            permille
        }
    }

    /// Returns `true` if glass blur/translucency animations are permitted.
    #[inline]
    pub const fn allows_glass_animations(&self) -> bool {
        !self.reduced_motion
    }

    /// Returns `true` if window transition animations are permitted.
    #[inline]
    pub const fn allows_window_animations(&self) -> bool {
        !self.reduced_motion
    }

    /// Returns the effective font scale in permille, never dropping below `min_font_scale_permille`.
    #[inline]
    pub const fn effective_font_scale_permille(&self, requested_permille: u16) -> u16 {
        let floor = Self::clamp_font_scale_permille(self.min_font_scale_permille);
        if requested_permille < floor {
            floor
        } else if requested_permille > MAX_READABLE_FONT_SCALE_PERMILLE {
            MAX_READABLE_FONT_SCALE_PERMILLE
        } else {
            requested_permille
        }
    }

    /// Scales a base font pixel size using pure integer math (rounded to nearest pixel).
    #[inline]
    pub const fn scale_font_px(&self, base_px: u32, requested_permille: u16) -> u32 {
        if base_px == 0 {
            return 0;
        }
        let scale = self.effective_font_scale_permille(requested_permille) as u64;
        let scaled = ((base_px as u64) * scale + 500) / 1000;
        if scaled == 0 {
            1
        } else {
            scaled as u32
        }
    }

    /// Recommended keyboard focus-ring stroke width in pixels.
    #[inline]
    pub const fn focus_ring_width_px(&self) -> u32 {
        if self.high_contrast {
            3
        } else {
            2
        }
    }
}

/// Integrated facade combining the accessibility tree, screen reader, magnifier, and visual policy.
#[derive(Clone, Debug)]
pub struct AccessibilitySystem {
    pub tree: A11yTree,
    pub reader: ScreenReaderEngine,
    pub magnifier: ScreenMagnifier,
    pub visual_policy: VisualAssistPolicy,
}

impl AccessibilitySystem {
    /// Creates a new integrated accessibility subsystem for a display of `(width, height)`.
    pub fn new(screen_width: u32, screen_height: u32) -> Self {
        Self {
            tree: A11yTree::new(),
            reader: ScreenReaderEngine::new(),
            magnifier: ScreenMagnifier::new(screen_width, screen_height),
            visual_policy: VisualAssistPolicy::new(),
        }
    }

    /// Advances focus to the next navigable node, announces it via the screen reader,
    /// and updates the magnifier viewport to track it.
    pub fn focus_next_and_announce(&mut self) -> Option<(NodeId, Rect)> {
        let id = self.tree.focus_next()?;
        let node = self.tree.get(id)?.clone();
        self.reader.announce_focus(&node);
        let viewport = self.magnifier.track_focused_node(&node);
        Some((id, viewport))
    }

    /// Moves focus to the previous navigable node, announces it via the screen reader,
    /// and updates the magnifier viewport to track it.
    pub fn focus_prev_and_announce(&mut self) -> Option<(NodeId, Rect)> {
        let id = self.tree.focus_prev()?;
        let node = self.tree.get(id)?.clone();
        self.reader.announce_focus(&node);
        let viewport = self.magnifier.track_focused_node(&node);
        Some((id, viewport))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_tree() -> A11yTree {
        let mut tree = A11yTree::new();
        tree.add_node(A11yNode::new(1, A11yRole::Window, "Settings"))
            .unwrap();
        tree.add_node(
            A11yNode::new(2, A11yRole::Button, "Save")
                .with_parent(1)
                .with_bounds(Rect::new(100, 100, 80, 32)),
        )
        .unwrap();
        tree.add_node(
            A11yNode::new(3, A11yRole::Button, "Disabled Action")
                .with_parent(1)
                .with_states(A11yStateFlags::DISABLED),
        )
        .unwrap();
        tree.add_node(
            A11yNode::new(4, A11yRole::Button, "Hidden Action")
                .with_parent(1)
                .with_states(A11yStateFlags::HIDDEN),
        )
        .unwrap();
        tree.add_node(
            A11yNode::new(5, A11yRole::TextField, "Username")
                .with_parent(1)
                .with_value("alice")
                .with_bounds(Rect::new(100, 200, 240, 32))
                .with_caret_pos(160, 216),
        )
        .unwrap();
        tree.add_node(
            A11yNode::new(6, A11yRole::Checkbox, "Enable dark mode")
                .with_parent(1)
                .with_states(A11yStateFlags::CHECKED),
        )
        .unwrap();
        tree
    }

    #[test]
    fn focus_next_skips_disabled_and_hidden_and_wraps() {
        let mut tree = build_sample_tree();
        assert_eq!(tree.focus_next(), Some(2));
        assert!(tree.get(2).unwrap().states.contains(A11yStateFlags::FOCUSED));

        // Skips 3 (disabled) and 4 (hidden), lands on 5.
        assert_eq!(tree.focus_next(), Some(5));
        assert!(!tree.get(2).unwrap().states.contains(A11yStateFlags::FOCUSED));
        assert!(tree.get(5).unwrap().states.contains(A11yStateFlags::FOCUSED));

        assert_eq!(tree.focus_next(), Some(6));
        // Wraps cleanly back to 2.
        assert_eq!(tree.focus_next(), Some(2));
    }

    #[test]
    fn focus_prev_skips_disabled_and_hidden_and_wraps() {
        let mut tree = build_sample_tree();
        // Starting from unfocused, focus_prev selects the last navigable node (6).
        assert_eq!(tree.focus_prev(), Some(6));
        assert_eq!(tree.focus_prev(), Some(5));
        // Skips 4 (hidden) and 3 (disabled), lands on 2.
        assert_eq!(tree.focus_prev(), Some(2));
        // Wraps cleanly back to 6.
        assert_eq!(tree.focus_prev(), Some(6));
    }

    #[test]
    fn inherited_hidden_and_disabled_subtrees_are_skipped() {
        let mut tree = A11yTree::new();
        tree.add_node(A11yNode::new(1, A11yRole::Window, "Main"))
            .unwrap();
        tree.add_node(A11yNode::new(2, A11yRole::Button, "First").with_parent(1))
            .unwrap();
        tree.add_node(
            A11yNode::new(3, A11yRole::Menu, "Hidden Menu")
                .with_parent(1)
                .with_states(A11yStateFlags::HIDDEN),
        )
        .unwrap();
        tree.add_node(A11yNode::new(4, A11yRole::MenuItem, "Inside Hidden").with_parent(3))
            .unwrap();
        tree.add_node(
            A11yNode::new(5, A11yRole::List, "Disabled List")
                .with_parent(1)
                .with_states(A11yStateFlags::DISABLED),
        )
        .unwrap();
        tree.add_node(A11yNode::new(6, A11yRole::ListItem, "Inside Disabled").with_parent(5))
            .unwrap();
        tree.add_node(A11yNode::new(7, A11yRole::Link, "Last Link").with_parent(1))
            .unwrap();

        assert_eq!(tree.traversal_order(), alloc::vec![2, 7]);
        assert!(tree.set_focus(4).is_err());
        assert!(tree.set_focus(6).is_err());
        assert_eq!(tree.focus_next(), Some(2));
        assert_eq!(tree.focus_next(), Some(7));
        assert_eq!(tree.focus_next(), Some(2));
    }

    #[test]
    fn focus_recovers_when_focused_node_becomes_disabled() {
        let mut tree = build_sample_tree();
        assert_eq!(tree.focus_next(), Some(2));
        tree.set_node_states(2, A11yStateFlags::DISABLED).unwrap();
        // Next traversal skips disabled 2 and lands on first navigable node (5).
        assert_eq!(tree.focus_next(), Some(5));
    }

    #[test]
    fn cycle_refusal_self_parent_and_reparent_cycles() {
        let mut tree = A11yTree::new();
        // Self-parent on insert must be refused.
        let self_cycle = A11yNode::new(10, A11yRole::Window, "Loop").with_parent(10);
        assert_eq!(
            tree.add_node(self_cycle),
            Err(A11yError::CycleDetected {
                node: 10,
                parent: 10
            })
        );

        // Build chain 1 -> 2 -> 3.
        tree.add_node(A11yNode::new(1, A11yRole::Window, "Root"))
            .unwrap();
        tree.add_node(A11yNode::new(2, A11yRole::Menu, "Mid").with_parent(1))
            .unwrap();
        tree.add_node(A11yNode::new(3, A11yRole::MenuItem, "Leaf").with_parent(2))
            .unwrap();

        // Direct 2-node cycle (1 under 2) must be refused.
        assert_eq!(
            tree.reparent(1, Some(2)),
            Err(A11yError::CycleDetected { node: 1, parent: 2 })
        );
        // Deep 3-node cycle (1 under 3) must be refused.
        assert_eq!(
            tree.reparent(1, Some(3)),
            Err(A11yError::CycleDetected { node: 1, parent: 3 })
        );
        // Self-reparent must be refused.
        assert_eq!(
            tree.reparent(2, Some(2)),
            Err(A11yError::CycleDetected { node: 2, parent: 2 })
        );
        // Tree remains completely valid.
        assert_eq!(tree.validate_hierarchy(), Ok(()));
    }

    #[test]
    fn duplicate_node_and_missing_parent_refused() {
        let mut tree = A11yTree::new();
        tree.add_node(A11yNode::new(1, A11yRole::Window, "Win"))
            .unwrap();
        assert_eq!(
            tree.add_node(A11yNode::new(1, A11yRole::Button, "Dup")),
            Err(A11yError::DuplicateNode(1))
        );
        assert_eq!(
            tree.add_node(A11yNode::new(2, A11yRole::Button, "Orphan").with_parent(999)),
            Err(A11yError::ParentNotFound(999))
        );
    }

    #[test]
    fn valid_reparent_and_hierarchy_validation() {
        let mut tree = A11yTree::new();
        tree.add_node(A11yNode::new(1, A11yRole::Window, "Win A"))
            .unwrap();
        tree.add_node(A11yNode::new(2, A11yRole::Window, "Win B"))
            .unwrap();
        tree.add_node(A11yNode::new(3, A11yRole::Button, "Move Me").with_parent(1))
            .unwrap();

        tree.reparent(3, Some(2)).unwrap();
        assert_eq!(tree.get(3).unwrap().parent, Some(2));
        assert!(!tree.get(1).unwrap().children.contains(&3));
        assert!(tree.get(2).unwrap().children.contains(&3));
        assert_eq!(tree.validate_hierarchy(), Ok(()));
    }

    #[test]
    fn password_masked_text_field_strictly_redacted_never_spoken() {
        let secret = "S3cr3tP@ssw0rd!2026";
        let node = A11yNode::new(42, A11yRole::TextField, "Master Password")
            .with_value(secret)
            .with_description("Contains S3cr3tP@ssw0rd!2026")
            .with_states(A11yStateFlags::PASSWORD_MASKED);

        let mut reader = ScreenReaderEngine::new();
        let spoken = reader.announce_focus(&node).unwrap();
        let utterance = reader.next_utterance().unwrap();

        assert_eq!(spoken, utterance.text);
        assert!(!utterance.text.contains(secret));
        assert!(!utterance.text.contains("S3cr3t"));
        assert!(!utterance.text.contains("P@ssw0rd"));
        assert!(utterance.text.contains("Master Password"));
        assert!(utterance.text.contains("password text field"));
        assert!(utterance.text.contains("password hidden"));
    }

    #[test]
    fn password_masked_live_region_is_also_redacted() {
        let node = A11yNode::new(7, A11yRole::LiveRegion, "Auth Status")
            .with_live(LivePoliteness::Assertive)
            .with_states(A11yStateFlags::PASSWORD_MASKED);

        let mut reader = ScreenReaderEngine::new();
        assert!(reader.announce_live_region(&node, "my-secret-pin-9911"));
        let u = reader.next_utterance().unwrap();
        assert!(!u.text.contains("9911"));
        assert!(!u.text.contains("secret"));
        assert_eq!(u.text, "password hidden");
    }

    #[test]
    fn assertive_live_region_interrupts_polite_speech_immediately() {
        let polite_node =
            A11yNode::new(10, A11yRole::LiveRegion, "Status").with_live(LivePoliteness::Polite);
        let assertive_node =
            A11yNode::new(11, A11yRole::LiveRegion, "Alert").with_live(LivePoliteness::Assertive);

        let mut reader = ScreenReaderEngine::new();
        assert!(reader.announce_live_region(&polite_node, "Background sync started"));
        assert!(reader.announce_live_region(&polite_node, "Sync 50 percent"));

        // Start speaking the first polite utterance.
        let speaking = reader.next_utterance().unwrap();
        assert_eq!(speaking.text, "Background sync started");
        assert_eq!(reader.pending_len(), 1);

        // Assertive alert arrives: interrupts current polite speech and drops queued polite speech!
        assert!(reader.announce_live_region(&assertive_node, "Battery critically low"));
        assert!(reader.currently_speaking().is_none());
        assert_eq!(reader.pending_len(), 1);

        let next = reader.next_utterance().unwrap();
        assert_eq!(next.priority, SpeechPriority::Assertive);
        assert_eq!(next.text, "Battery critically low");
        assert!(reader.next_utterance().is_none());
    }

    #[test]
    fn focus_change_interrupts_queued_polite_speech_immediately() {
        let polite_node =
            A11yNode::new(10, A11yRole::LiveRegion, "Status").with_live(LivePoliteness::Polite);
        let button = A11yNode::new(20, A11yRole::Button, "Submit");

        let mut reader = ScreenReaderEngine::new();
        reader.announce_live_region(&polite_node, "Downloading update");
        reader.announce_live_region(&polite_node, "Verifying checksum");
        assert_eq!(reader.pending_len(), 2);

        // Focus change interrupts all queued polite utterances.
        reader.announce_focus(&button);
        assert_eq!(reader.pending_len(), 1);
        let u = reader.next_utterance().unwrap();
        assert_eq!(u.priority, SpeechPriority::Focus);
        assert_eq!(u.text, "Submit, button");
    }

    #[test]
    fn live_politeness_off_is_ignored_and_polite_preserves_fifo() {
        let off_node =
            A11yNode::new(1, A11yRole::LiveRegion, "Silent").with_live(LivePoliteness::Off);
        let polite_node =
            A11yNode::new(2, A11yRole::LiveRegion, "Toast").with_live(LivePoliteness::Polite);

        let mut reader = ScreenReaderEngine::new();
        assert!(!reader.announce_live_region(&off_node, "Should not speak"));
        assert_eq!(reader.pending_len(), 0);

        assert!(reader.announce_live_region(&polite_node, "First"));
        assert!(reader.announce_live_region(&polite_node, "Second"));
        assert_eq!(reader.next_utterance().unwrap().text, "First");
        assert_eq!(reader.next_utterance().unwrap().text, "Second");
    }

    #[test]
    fn describe_node_formats_roles_and_states() {
        let checkbox = A11yNode::new(1, A11yRole::Checkbox, "Auto-save")
            .with_states(A11yStateFlags::CHECKED);
        assert_eq!(
            ScreenReaderEngine::describe_node(&checkbox),
            "Auto-save, checkbox, checked"
        );

        let unchecked = A11yNode::new(2, A11yRole::Checkbox, "Auto-save");
        assert_eq!(
            ScreenReaderEngine::describe_node(&unchecked),
            "Auto-save, checkbox, unchecked"
        );

        let heading = A11yNode::new(3, A11yRole::Heading, "Display").with_heading_level(2);
        assert_eq!(
            ScreenReaderEngine::describe_node(&heading),
            "Display, heading level 2"
        );

        let slider = A11yNode::new(4, A11yRole::Slider, "Volume")
            .with_value("75%")
            .with_states(A11yStateFlags::EXPANDED);
        assert_eq!(
            ScreenReaderEngine::describe_node(&slider),
            "Volume, slider, 75%, expanded"
        );
    }

    #[test]
    fn magnifier_zoom_bounds_clamped_to_1_5x_through_8_0x() {
        let mut mag = ScreenMagnifier::new(1920, 1080);

        // Below 1.5x clamps to 98_304.
        assert_eq!(mag.set_zoom_q16(0), MIN_ZOOM_Q16);
        assert_eq!(mag.set_zoom_q16(Q16_ONE), MIN_ZOOM_Q16);
        assert_eq!(mag.set_zoom_q16(98_303), MIN_ZOOM_Q16);
        assert_eq!(mag.zoom_q16(), 98_304);

        // Above 8.0x clamps to 524_288.
        assert_eq!(mag.set_zoom_q16(524_289), MAX_ZOOM_Q16);
        assert_eq!(mag.set_zoom_q16(u32::MAX), MAX_ZOOM_Q16);
        assert_eq!(mag.zoom_q16(), 524_288);

        // zoom_out / zoom_in respect bounds without underflow/overflow.
        assert_eq!(mag.zoom_in(DEFAULT_ZOOM_STEP_Q16), MAX_ZOOM_Q16);
        assert_eq!(mag.zoom_out(u32::MAX), MIN_ZOOM_Q16);
    }

    #[test]
    fn magnifier_viewport_exact_q16_dimensions() {
        let mut mag = ScreenMagnifier::new(1920, 1080);

        // 1.5x -> 1920 / 1.5 = 1280, 1080 / 1.5 = 720
        mag.set_zoom_q16(MIN_ZOOM_Q16);
        let r15 = mag.track_pointer(960, 540);
        assert_eq!((r15.width, r15.height), (1280, 720));

        // 2.0x -> 960 x 540
        mag.set_zoom_q16(Q16_ONE * 2);
        let r2 = mag.track_pointer(960, 540);
        assert_eq!((r2.width, r2.height), (960, 540));

        // 4.0x -> 480 x 270
        mag.set_zoom_q16(Q16_ONE * 4);
        let r4 = mag.track_pointer(960, 540);
        assert_eq!((r4.width, r4.height), (480, 270));

        // 8.0x -> 240 x 135
        mag.set_zoom_q16(MAX_ZOOM_Q16);
        let r8 = mag.track_pointer(960, 540);
        assert_eq!((r8.width, r8.height), (240, 135));
    }

    #[test]
    fn magnifier_clamps_strictly_at_all_four_screen_corners() {
        let screen_w = 1920u32;
        let screen_h = 1080u32;
        let mut mag = ScreenMagnifier::new(screen_w, screen_h);
        mag.set_zoom_q16(Q16_ONE * 4); // 480 x 270 viewport

        // Top-left corner (including negative out-of-bounds pointer).
        let tl = mag.track_pointer(-50, -25);
        assert_eq!(tl, Rect::new(0, 0, 480, 270));
        assert!(tl.right() <= screen_w && tl.bottom() <= screen_h);

        // Top-right corner (including past-right pointer).
        let tr = mag.track_pointer(2500, 0);
        assert_eq!(tr, Rect::new(1440, 0, 480, 270));
        assert_eq!(tr.right(), screen_w);
        assert!(tr.bottom() <= screen_h);

        // Bottom-left corner.
        let bl = mag.track_pointer(0, 2000);
        assert_eq!(bl, Rect::new(0, 810, 480, 270));
        assert_eq!(bl.bottom(), screen_h);
        assert!(bl.right() <= screen_w);

        // Bottom-right corner.
        let br = mag.track_pointer(1920, 1080);
        assert_eq!(br, Rect::new(1440, 810, 480, 270));
        assert_eq!(br.right(), screen_w);
        assert_eq!(br.bottom(), screen_h);
    }

    #[test]
    fn magnifier_smooth_integer_zoom_and_pan_converge() {
        let mut mag = ScreenMagnifier::new(1920, 1080);
        mag.set_zoom_q16(MIN_ZOOM_Q16);
        let target_zoom = Q16_ONE * 4;

        for _ in 0..64 {
            mag.smooth_zoom_step(target_zoom, Q16_ONE / 4);
        }
        assert_eq!(mag.zoom_q16(), target_zoom);

        mag.track_pointer(0, 0);
        for _ in 0..64 {
            mag.smooth_pan_step(1920, 1080, Q16_ONE / 4);
        }
        let rect = mag.viewport_rect();
        assert_eq!(rect.right(), 1920);
        assert_eq!(rect.bottom(), 1080);
    }

    #[test]
    fn magnifier_tracks_focused_text_caret_over_bounds_center() {
        let mut mag = ScreenMagnifier::new(1920, 1080);
        mag.set_zoom_q16(Q16_ONE * 4); // 480 x 270

        let text_field = A11yNode::new(1, A11yRole::TextField, "Editor")
            .with_bounds(Rect::new(100, 100, 800, 600))
            .with_caret_pos(700, 500);

        let rect = mag.track_focused_node(&text_field);
        // Centered on caret (700, 500) -> x = 700 - 240 = 460, y = 500 - 135 = 365.
        assert_eq!(rect, Rect::new(460, 365, 480, 270));
    }

    #[test]
    fn visual_assist_policy_high_contrast_reduced_motion_and_font_scale() {
        let mut policy = VisualAssistPolicy::new();
        assert!(!policy.high_contrast);
        assert!(!policy.reduced_motion);
        assert!(policy.allows_glass_animations());
        assert!(policy.allows_window_animations());
        assert_eq!(policy.focus_ring_width_px(), 2);

        policy.set_high_contrast(true);
        policy.set_reduced_motion(true);
        assert!(!policy.allows_glass_animations());
        assert!(!policy.allows_window_animations());
        assert_eq!(policy.focus_ring_width_px(), 3);

        // Minimum font scale permille clamps below 1000 and above 4000.
        assert_eq!(policy.set_min_font_scale_permille(500), 1000);
        assert_eq!(policy.set_min_font_scale_permille(9000), 4000);
        assert_eq!(policy.set_min_font_scale_permille(1500), 1500);

        // Effective scale never drops below policy floor (1500).
        assert_eq!(policy.effective_font_scale_permille(1000), 1500);
        assert_eq!(policy.effective_font_scale_permille(2000), 2000);

        // Integer font pixel scaling: 16px * 1500 / 1000 = 24px.
        assert_eq!(policy.scale_font_px(16, 1000), 24);
        assert_eq!(policy.scale_font_px(16, 2000), 32);

        let preset = VisualAssistPolicy::high_contrast_preset();
        assert!(preset.high_contrast);
        assert!(preset.reduced_motion);
        assert_eq!(preset.min_font_scale_permille, 1250);
    }

    #[test]
    fn integrated_accessibility_system_focus_speaks_and_magnifies() {
        let mut sys = AccessibilitySystem::new(1920, 1080);
        sys.magnifier.set_zoom_q16(Q16_ONE * 2); // 960 x 540
        sys.tree = build_sample_tree();

        // First focusable node is button 2 ("Save") at (100, 100, 80, 32) -> center (140, 116).
        let (id1, vp1) = sys.focus_next_and_announce().unwrap();
        assert_eq!(id1, 2);
        assert_eq!(vp1, Rect::new(0, 0, 960, 540)); // clamped at top-left
        assert_eq!(sys.reader.next_utterance().unwrap().text, "Save, button");

        // Second focusable node skips disabled/hidden and lands on text field 5 ("Username").
        let (id2, vp2) = sys.focus_next_and_announce().unwrap();
        assert_eq!(id2, 5);
        assert!(vp2.right() <= 1920 && vp2.bottom() <= 1080);
        assert_eq!(
            sys.reader.next_utterance().unwrap().text,
            "Username, text field, alice"
        );
    }
}
