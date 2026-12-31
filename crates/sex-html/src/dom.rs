// SPDX-License-Identifier: GPL-3.0-only
//! The document tree: one arena of nodes, each knowing its parent and children.
use alloc::string::String;
use alloc::vec::Vec;

pub type NodeId = usize;

pub enum Kind {
    Document,
    Element { tag: String, attrs: Vec<(String, String)> },
    Text(String),
}

pub struct Node {
    pub kind: Kind,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
}

pub struct Dom {
    query_cache: core::cell::RefCell<crate::query::Cache>,
    /// Constructed sheets adopted by a document or shadow root; not DOM children.
    pub adopted_styles: alloc::collections::BTreeMap<NodeId, String>,
    pub nodes: Vec<Node>,
    /// Elements a script listens to for clicks, so the person can reach them.
    pub clickable: alloc::collections::BTreeSet<NodeId>,
    /// Form controls' current values once typed into or set by a script (the `value`
    /// attribute is only the default).
    pub values: alloc::collections::BTreeMap<NodeId, String>,
    /// The focused text control and its caret, in characters.
    pub caret: Option<(NodeId, usize)>,
    /// The element under the pointer, for `:hover`.
    pub hover: Option<NodeId>,
    /// What `:scope` is while a script's `querySelector`/`matches` runs: the element
    /// it was called on. `None` (style sheets) makes `:scope` the root element.
    pub scope: core::cell::Cell<Option<NodeId>>,
    /// Class keys and an ancestor filter per node, held only while a styling pass
    /// runs (the tree cannot change under it); selector matching uses it to turn
    /// most class tests and ancestor walks into a few integer compares.
    match_index: core::cell::RefCell<Option<MatchIndex>>,
    has_match_index: core::cell::Cell<bool>,
    /// Lazy per-parent element sibling index and bounded subsequent-sibling memo,
    /// turning `prev_element`, structural pseudo-classes, and `A ~ B` into O(1)/O(N).
    sibling_cache: core::cell::RefCell<SiblingCache>,
}

/// Parents with at most this many children use a zero-allocation inline scan.
const SIBLING_INDEX_THRESHOLD: usize = 8;

/// Sentinel value for absent `NodeId` in compact `u32` sibling tables.
pub(crate) const NO_NODE_U32: u32 = u32::MAX;

/// Precomputed element-sibling metadata for one element node under its parent.
#[derive(Clone, Copy, Default)]
pub(crate) struct SiblingEntry {
    pub(crate) prev_elem: u32,
    pub(crate) next_elem: u32,
    /// 1-based position among element children of its parent (`0` if unindexed/non-element).
    pub(crate) elem_pos: u32,
    /// Total element children of its parent.
    pub(crate) elem_total: u32,
    /// 1-based position among same-tag element children of its parent.
    pub(crate) of_type_pos: u32,
    /// Total same-tag element children of its parent.
    pub(crate) of_type_total: u32,
}

/// Outcome of probing the bounded `Combinator::Subsequent` (`A ~ B`) memo.
pub(crate) enum SubsequentProbe {
    Known(bool),
    Scan {
        parent: NodeId,
        pool_idx: usize,
        start: usize,
        node_idx: usize,
    },
    Fallback,
}

#[derive(Clone, Copy, Default)]
struct ParentSiblingMeta {
    stamp: u32,
    children_len: u32,
    elems_pool_idx: u32,
}

const SUB_MEMO_WAYS: usize = 2;
const SUB_MEMO_SETS: usize = 128;
const SUB_MEMO_SLOTS: usize = SUB_MEMO_SETS * SUB_MEMO_WAYS;

#[derive(Clone, Copy)]
struct SubMemoSlot {
    gen: u32,
    parent: u32,
    at: u16,
    hash0: u64,
    hash1: u64,
    scanned_up_to: u32,
    first_match: u32,
}

impl SubMemoSlot {
    const EMPTY: Self = Self {
        gen: 0,
        parent: 0,
        at: 0,
        hash0: 0,
        hash1: 0,
        scanned_up_to: 0,
        first_match: NO_NODE_U32,
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct SubMemoState {
    tree_epoch: u64,
    attr_epoch: u64,
    nodes_len: usize,
    hover: Option<NodeId>,
    caret_node: Option<NodeId>,
    scope: Option<NodeId>,
}

struct SiblingCache {
    tree_epoch: u64,
    attr_epoch: u64,
    stamp_gen: u32,
    parent_meta: Vec<ParentSiblingMeta>,
    entries: Vec<SiblingEntry>,
    parent_elems_pool: Vec<Vec<NodeId>>,
    sub_memo: Vec<SubMemoSlot>,
    sub_memo_gen: u32,
    sub_memo_state: SubMemoState,
    sub_memo_toggle: u8,
}

impl SiblingCache {
    fn new() -> Self {
        Self {
            tree_epoch: 1,
            attr_epoch: 1,
            stamp_gen: 1,
            parent_meta: Vec::new(),
            entries: Vec::new(),
            parent_elems_pool: Vec::new(),
            sub_memo: Vec::new(),
            sub_memo_gen: 1,
            sub_memo_state: SubMemoState::default(),
            sub_memo_toggle: 0,
        }
    }

    #[inline]
    fn parent_changed(&mut self, parent: NodeId) {
        self.tree_epoch = self.tree_epoch.wrapping_add(1);
        if let Some(meta) = self.parent_meta.get_mut(parent) {
            meta.stamp = 0;
        }
    }

    #[inline]
    fn node_created(&mut self) {
        self.tree_epoch = self.tree_epoch.wrapping_add(1);
    }

    #[inline]
    fn attr_changed(&mut self) {
        self.attr_epoch = self.attr_epoch.wrapping_add(1);
    }

    /// Ensures `parent`'s element children are indexed in `entries` and returns its
    /// index into `parent_elems_pool`.
    fn ensure_parent(&mut self, dom: &Dom, parent: NodeId) -> usize {
        let node_count = dom.nodes.len();
        if self.parent_meta.len() < node_count {
            self.parent_meta.resize(
                node_count,
                ParentSiblingMeta { stamp: 0, children_len: 0, elems_pool_idx: NO_NODE_U32 },
            );
        }
        if self.entries.len() < node_count {
            self.entries.resize(node_count, SiblingEntry::default());
        }
        let children = &dom.nodes[parent].children;
        let meta = self.parent_meta[parent];
        if meta.stamp == self.stamp_gen
            && meta.children_len as usize == children.len()
            && meta.elems_pool_idx != NO_NODE_U32
        {
            return meta.elems_pool_idx as usize;
        }

        let pool_idx = if meta.elems_pool_idx != NO_NODE_U32 {
            meta.elems_pool_idx as usize
        } else {
            let idx = self.parent_elems_pool.len();
            self.parent_elems_pool.push(Vec::new());
            idx
        };
        let elems = &mut self.parent_elems_pool[pool_idx];
        elems.clear();

        let mut small_tags: Vec<(&str, u32)> = Vec::new();
        let mut big_tags: Option<alloc::collections::BTreeMap<&str, usize>> = None;
        let mut prev_elem: u32 = NO_NODE_U32;
        for &c in children {
            let Kind::Element { tag, .. } = &dom.nodes[c].kind else { continue };
            let idx = elems.len() as u32;
            elems.push(c);
            if prev_elem != NO_NODE_U32 {
                self.entries[prev_elem as usize].next_elem = c as u32;
            }
            let tag_slot: u32 = if let Some(map) = &mut big_tags {
                if let Some(&slot) = map.get(tag.as_str()) {
                    small_tags[slot].1 += 1;
                    slot as u32
                } else {
                    let slot = small_tags.len();
                    small_tags.push((tag.as_str(), 1));
                    map.insert(tag.as_str(), slot);
                    slot as u32
                }
            } else if let Some(slot) = small_tags.iter().position(|(t, _)| *t == tag.as_str()) {
                small_tags[slot].1 += 1;
                slot as u32
            } else {
                let slot = small_tags.len();
                small_tags.push((tag.as_str(), 1));
                if small_tags.len() > 16 {
                    let mut map = alloc::collections::BTreeMap::new();
                    for (si, &(t, _)) in small_tags.iter().enumerate() {
                        map.insert(t, si);
                    }
                    big_tags = Some(map);
                }
                slot as u32
            };
            let of_type_pos = small_tags[tag_slot as usize].1;
            self.entries[c] = SiblingEntry {
                prev_elem,
                next_elem: NO_NODE_U32,
                elem_pos: idx + 1,
                elem_total: 0,
                of_type_pos,
                of_type_total: tag_slot,
            };
            prev_elem = c as u32;
        }
        let total = elems.len() as u32;
        for &c in elems.iter() {
            let e = &mut self.entries[c];
            e.elem_total = total;
            e.of_type_total = small_tags[e.of_type_total as usize].1;
        }
        self.parent_meta[parent] = ParentSiblingMeta {
            stamp: self.stamp_gen,
            children_len: children.len() as u32,
            elems_pool_idx: pool_idx as u32,
        };
        pool_idx
    }

    #[inline]
    fn sync_sub_memo(&mut self, dom: &Dom) {
        let state = SubMemoState {
            tree_epoch: self.tree_epoch,
            attr_epoch: self.attr_epoch,
            nodes_len: dom.nodes.len(),
            hover: dom.hover,
            caret_node: dom.caret.map(|(f, _)| f),
            scope: dom.scope.get(),
        };
        if self.sub_memo_state != state {
            self.sub_memo_state = state;
            self.sub_memo_gen = self.sub_memo_gen.wrapping_add(1);
            if self.sub_memo_gen == 0 {
                self.sub_memo_gen = 1;
                for s in &mut self.sub_memo {
                    s.gen = 0;
                }
            }
        }
        if self.sub_memo.is_empty() {
            self.sub_memo = alloc::vec![SubMemoSlot::EMPTY; SUB_MEMO_SLOTS];
        }
    }

    #[inline]
    fn sub_set_base(parent: NodeId, hash0: u64, at: usize) -> usize {
        let mix = hash0
            ^ (parent as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (at as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (((mix ^ (mix >> 32)) as usize) & (SUB_MEMO_SETS - 1)) * SUB_MEMO_WAYS
    }
}

/// See [`Dom::match_index`]. `filter[n]` has a bit for the tag, id and every class of
/// each ancestor of `n`: a selector part whose bits are not all there has no ancestor
/// to match, so the walk up the tree is skipped.
struct MatchIndex {
    /// `class_at[n]..class_at[n + 1]` are node n's class keys in `class_keys`.
    class_at: Vec<u32>,
    class_keys: Vec<u32>,
    filter: Vec<[u64; MatchIndex::WORDS]>,
    /// Nodes in the document when the index was made; others take the slow way.
    known: Vec<bool>,
}

impl MatchIndex {
    const WORDS: usize = 8;
    fn key(kind: u8, text: &str) -> u32 {
        text.bytes().fold(0x811c9dc5u32 ^ kind as u32, |h, b| (h ^ b as u32).wrapping_mul(0x01000193))
    }
    fn set(bits: &mut [u64; Self::WORDS], key: u32) { bits[(key as usize >> 6) % Self::WORDS] |= 1 << (key & 63); }
    fn has(bits: &[u64; Self::WORDS], key: u32) -> bool { bits[(key as usize >> 6) % Self::WORDS] & (1 << (key & 63)) != 0 }
}

/// Drops the styling pass's match index when the pass ends.
pub struct MatchIndexGuard<'a>(&'a Dom);
impl Drop for MatchIndexGuard<'_> {
    fn drop(&mut self) {
        self.0.has_match_index.set(false);
        *self.0.match_index.borrow_mut() = None;
    }
}

impl Dom {
    pub const ROOT: NodeId = 0;

    /// Direct edits through the public node arena must call this too. Ordinary
    /// DOM mutation methods keep the query indexes current themselves (see
    /// `query::Cache`). Matches are never cached.
    pub fn invalidate_queries(&mut self) {
        *self.query_cache.get_mut() = Default::default();
        *self.sibling_cache.get_mut() = SiblingCache::new();
    }

    pub fn query(&self, root: NodeId, selectors: &[crate::css::Selector], all: bool) -> Vec<NodeId> {
        if root >= self.nodes.len() || selectors.iter().any(|s| s.parts.is_empty()) { return Vec::new(); }
        let outer = self.scope.replace(Some(root));
        let found = self.query_cache.borrow_mut().query(self, root, selectors, all);
        self.scope.set(outer);
        found
    }

    /// `getElementById` under `root`: the first element in tree order with this exact id.
    pub fn by_id(&self, root: NodeId, id: &str) -> Option<NodeId> {
        if root >= self.nodes.len() { return None; }
        self.query_cache.borrow_mut().by_id(self, root, id)
    }

    /// Whether `a` is `n` or one of its ancestors.
    pub fn is_inclusive_ancestor(&self, a: NodeId, mut n: NodeId) -> bool {
        loop {
            if n == a { return true; }
            match self.nodes.get(n).and_then(|x| x.parent) { Some(p) => n = p, None => return false }
        }
    }

    pub fn new() -> Self {
        Self::with_capacity(1)
    }

    pub(crate) fn with_capacity(nodes: usize) -> Self {
        let mut v = Vec::with_capacity(nodes.max(1));
        v.push(Node { kind: Kind::Document, parent: None, children: Vec::new() });
        Self { match_index: Default::default(), has_match_index: core::cell::Cell::new(false), sibling_cache: core::cell::RefCell::new(SiblingCache::new()), query_cache: Default::default(), adopted_styles: Default::default(), nodes: v, clickable: Default::default(), values: Default::default(), caret: None, hover: None, scope: Default::default() }
    }

    pub fn style_scope(&self, mut node: NodeId) -> NodeId {
        loop {
            if self.tag(node) == Some("sx-shadow") { return node; }
            match self.nodes[node].parent { Some(p) => node = p, None => return Self::ROOT }
        }
    }

    pub fn add(&mut self, parent: NodeId, kind: Kind) -> NodeId {
        let id = self.nodes.len();
        self.query_cache.get_mut().element_created(id, &kind, true);
        self.sibling_cache.get_mut().parent_changed(parent);
        self.nodes.push(Node { kind, parent: Some(parent), children: Vec::new() });
        self.nodes[parent].children.push(id);
        id
    }

    /// Adds text, joined to the previous text child when there is one.
    pub fn add_text(&mut self, parent: NodeId, text: &str) {
        if let Some(&last) = self.nodes[parent].children.last() {
            if let Kind::Text(s) = &mut self.nodes[last].kind {
                s.push_str(text);
                return;
            }
        }
        self.add(parent, Kind::Text(String::from(text)));
    }

    /// Adds owned text without an extra allocation when creating a new text node.
    pub(crate) fn add_text_owned(&mut self, parent: NodeId, text: String) {
        if let Some(&last) = self.nodes[parent].children.last() {
            if let Kind::Text(s) = &mut self.nodes[last].kind {
                s.push_str(&text);
                return;
            }
        }
        self.add(parent, Kind::Text(text));
    }

    pub fn tag(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind { Kind::Element { tag, .. } => Some(tag), _ => None }
    }

    pub fn attr(&self, id: NodeId, name: &str) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str()),
            _ => None,
        }
    }

    /// Can the person activate this element: a link, a button, or one with a click handler?
    pub fn activatable(&self, id: NodeId) -> bool {
        match self.tag(id) {
            Some("a") if self.attr(id, "href").is_some() => true,
            Some("button") | Some("summary") => true,
            Some("input") => self.attr(id, "type").is_some_and(|t| {
                t.eq_ignore_ascii_case("button")
                    || t.eq_ignore_ascii_case("submit")
                    || t.eq_ignore_ascii_case("reset")
                    || t.eq_ignore_ascii_case("checkbox")
                    || t.eq_ignore_ascii_case("radio")
            }),
            Some(_) => self.attr(id, "onclick").is_some() || (!self.clickable.is_empty() && self.clickable.contains(&id)),
            None => false,
        }
    }

    /// A form control's current value: what was typed or set, else its default.
    pub fn control_value(&self, n: NodeId) -> String {
        if let Some(v) = self.values.get(&n) { return v.clone(); }
        if self.tag(n) == Some("textarea") { return self.text_content(n); }
        String::from(self.attr(n, "value").unwrap_or(""))
    }

    pub fn has_class(&self, id: NodeId, class: &str) -> bool {
        if class.is_empty() || class.bytes().any(|b| b.is_ascii_whitespace()) { return false; }
        if self.has_match_index.get() {
            if let Some(ix) = &*self.match_index.borrow() {
                if ix.known.get(id).copied().unwrap_or(false) {
                    let key = MatchIndex::key(b'.', class);
                    if !ix.class_keys[ix.class_at[id] as usize..ix.class_at[id + 1] as usize].contains(&key) { return false; }
                }
            }
        }
        let Some(c) = self.attr(id, "class") else { return false };
        if c.len() == class.len() { return c == class; }
        if c.len() < class.len() { return false; }
        c.split_ascii_whitespace().any(|w| w == class)
    }

    /// Builds the match index for a styling pass over `order` (the document's nodes,
    /// parents before children). It lives until the guard is dropped; the tree must
    /// not change meanwhile.
    pub fn index_for_matching(&self, order: &[NodeId]) -> MatchIndexGuard<'_> {
        let n = self.nodes.len();
        let mut ix = MatchIndex { class_at: alloc::vec![0; n + 1], class_keys: Vec::new(), filter: alloc::vec![[0; MatchIndex::WORDS]; n], known: alloc::vec![false; n] };
        let mut own: Vec<Vec<u32>> = alloc::vec![Vec::new(); n];
        for &id in order {
            if let Kind::Element { attrs, .. } = &self.nodes[id].kind {
                for (name, value) in attrs.iter() {
                    if name == "class" { own[id].extend(value.split_ascii_whitespace().map(|c| MatchIndex::key(b'.', c))); }
                }
            }
        }
        for id in 0..n {
            ix.class_at[id] = ix.class_keys.len() as u32;
            ix.class_keys.extend_from_slice(&own[id]);
        }
        ix.class_at[n] = ix.class_keys.len() as u32;
        ix.known[Self::ROOT] = true;
        for &id in order {
            ix.known[id] = true;
            let Some(p) = self.nodes[id].parent else { continue };
            let mut bits = ix.filter[p];
            if let Kind::Element { tag, .. } = &self.nodes[p].kind {
                MatchIndex::set(&mut bits, MatchIndex::key(b't', tag));
                if let Some(v) = self.attr(p, "id") { MatchIndex::set(&mut bits, MatchIndex::key(b'#', v)); }
                for &k in &own[p] { MatchIndex::set(&mut bits, k); }
            }
            ix.filter[id] = bits;
        }
        *self.match_index.borrow_mut() = Some(ix);
        self.has_match_index.set(true);
        MatchIndexGuard(self)
    }

    /// True when no ancestor of `id` can match a selector part with this tag, id and
    /// classes (only ever true inside a styling pass; false means "look").
    pub fn no_ancestor_has(&self, id: NodeId, tag: Option<&str>, elem_id: Option<&str>, classes: &[alloc::string::String]) -> bool {
        if !self.has_match_index.get() { return false; }
        let guard = self.match_index.borrow();
        let Some(ix) = &*guard else { return false };
        if !ix.known.get(id).copied().unwrap_or(false) { return false; }
        let bits = &ix.filter[id];
        tag.is_some_and(|t| !MatchIndex::has(bits, MatchIndex::key(b't', t)))
            || elem_id.is_some_and(|v| !MatchIndex::has(bits, MatchIndex::key(b'#', v)))
            || classes.iter().any(|c| !MatchIndex::has(bits, MatchIndex::key(b'.', c)))
    }

    /// Element children only, in order.
    pub fn element_children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.nodes[id].children.iter().copied().filter(move |c| matches!(self.nodes[*c].kind, Kind::Element { .. }))
    }

    pub fn prev_element(&self, id: NodeId) -> Option<NodeId> {
        if !matches!(self.nodes[id].kind, Kind::Element { .. }) {
            return None;
        }
        let parent = self.nodes[id].parent?;
        let children = &self.nodes[parent].children;
        if children.len() <= SIBLING_INDEX_THRESHOLD || self.nodes.len() >= NO_NODE_U32 as usize {
            let mut prev = None;
            for &c in children {
                if matches!(self.nodes[c].kind, Kind::Element { .. }) {
                    if c == id { return prev; }
                    prev = Some(c);
                }
            }
            return None;
        }
        let mut cache = self.sibling_cache.borrow_mut();
        cache.ensure_parent(self, parent);
        let e = cache.entries[id];
        (e.elem_pos != 0 && e.prev_elem != NO_NODE_U32).then_some(e.prev_elem as NodeId)
    }

    pub(crate) fn next_element(&self, id: NodeId) -> Option<NodeId> {
        if !matches!(self.nodes[id].kind, Kind::Element { .. }) {
            return None;
        }
        let parent = self.nodes[id].parent?;
        let children = &self.nodes[parent].children;
        if children.len() <= SIBLING_INDEX_THRESHOLD || self.nodes.len() >= NO_NODE_U32 as usize {
            let mut found = false;
            for &c in children {
                if matches!(self.nodes[c].kind, Kind::Element { .. }) {
                    if found { return Some(c); }
                    if c == id { found = true; }
                }
            }
            return None;
        }
        let mut cache = self.sibling_cache.borrow_mut();
        cache.ensure_parent(self, parent);
        let e = cache.entries[id];
        (e.elem_pos != 0 && e.next_elem != NO_NODE_U32).then_some(e.next_elem as NodeId)
    }

    /// Returns O(1) precomputed element-sibling metadata when `id`'s parent exceeds
    /// [`SIBLING_INDEX_THRESHOLD`] children; `None` for detached, non-element, or small parents.
    #[inline]
    pub(crate) fn sibling_entry_cached(&self, id: NodeId) -> Option<SiblingEntry> {
        if !matches!(self.nodes[id].kind, Kind::Element { .. }) {
            return None;
        }
        let parent = self.nodes[id].parent?;
        let children = &self.nodes[parent].children;
        if children.len() <= SIBLING_INDEX_THRESHOLD || self.nodes.len() >= NO_NODE_U32 as usize {
            return None;
        }
        let mut cache = self.sibling_cache.borrow_mut();
        cache.ensure_parent(self, parent);
        let e = cache.entries[id];
        (e.elem_pos != 0).then_some(e)
    }

    /// Probes the bounded `Combinator::Subsequent` (`A ~ B`) memo for `(parent, hash, at)`.
    pub(crate) fn subsequent_probe(&self, node: NodeId, hash: [u64; 2], at: usize) -> SubsequentProbe {
        if hash == [0, 0] || at > u16::MAX as usize {
            return SubsequentProbe::Fallback;
        }
        if !matches!(self.nodes[node].kind, Kind::Element { .. }) {
            return SubsequentProbe::Known(false);
        }
        let Some(parent) = self.nodes[node].parent else {
            return SubsequentProbe::Known(false);
        };
        if self.nodes[parent].children.len() <= SIBLING_INDEX_THRESHOLD
            || self.nodes.len() >= NO_NODE_U32 as usize
        {
            return SubsequentProbe::Fallback;
        }
        let mut cache = self.sibling_cache.borrow_mut();
        let pool_idx = cache.ensure_parent(self, parent);
        let e = cache.entries[node];
        if e.elem_pos == 0 {
            return SubsequentProbe::Known(false);
        }
        let node_idx = (e.elem_pos - 1) as usize;
        if node_idx == 0 {
            return SubsequentProbe::Known(false);
        }
        cache.sync_sub_memo(self);
        let gen = cache.sub_memo_gen;
        let base = SiblingCache::sub_set_base(parent, hash[0], at);
        let parent_u32 = parent as u32;
        let at_u16 = at as u16;
        for way in 0..SUB_MEMO_WAYS {
            let slot = cache.sub_memo[base + way];
            if slot.gen == gen
                && slot.parent == parent_u32
                && slot.at == at_u16
                && slot.hash0 == hash[0]
                && slot.hash1 == hash[1]
            {
                if slot.first_match != NO_NODE_U32 {
                    return SubsequentProbe::Known((slot.first_match as usize) < node_idx);
                }
                if node_idx <= slot.scanned_up_to as usize {
                    return SubsequentProbe::Known(false);
                }
                return SubsequentProbe::Scan {
                    parent,
                    pool_idx,
                    start: slot.scanned_up_to as usize,
                    node_idx,
                };
            }
        }
        SubsequentProbe::Scan { parent, pool_idx, start: 0, node_idx }
    }

    #[inline]
    pub(crate) fn sibling_elem_at(&self, pool_idx: usize, elem_idx: usize) -> Option<NodeId> {
        self.sibling_cache
            .borrow()
            .parent_elems_pool
            .get(pool_idx)
            .and_then(|v| v.get(elem_idx).copied())
    }

    pub(crate) fn subsequent_record(
        &self,
        parent: NodeId,
        hash: [u64; 2],
        at: usize,
        scanned_up_to: u32,
        first_match: u32,
    ) {
        let mut cache = self.sibling_cache.borrow_mut();
        cache.sync_sub_memo(self);
        let gen = cache.sub_memo_gen;
        let base = SiblingCache::sub_set_base(parent, hash[0], at);
        let parent_u32 = parent as u32;
        let at_u16 = at as u16;
        for way in 0..SUB_MEMO_WAYS {
            let slot = &mut cache.sub_memo[base + way];
            if slot.gen == gen
                && slot.parent == parent_u32
                && slot.at == at_u16
                && slot.hash0 == hash[0]
                && slot.hash1 == hash[1]
            {
                slot.scanned_up_to = slot.scanned_up_to.max(scanned_up_to);
                if first_match != NO_NODE_U32 {
                    slot.first_match = slot.first_match.min(first_match);
                }
                return;
            }
        }
        let target_way = if cache.sub_memo[base].gen != gen {
            0
        } else if cache.sub_memo[base + 1].gen != gen {
            1
        } else {
            let w = (cache.sub_memo_toggle & 1) as usize;
            cache.sub_memo_toggle = cache.sub_memo_toggle.wrapping_add(1);
            w
        };
        cache.sub_memo[base + target_way] = SubMemoSlot {
            gen,
            parent: parent_u32,
            at: at_u16,
            hash0: hash[0],
            hash1: hash[1],
            scanned_up_to,
            first_match,
        };
    }

    /// First element with this tag in document order.
    pub fn find(&self, tag: &str) -> Option<NodeId> {
        let mut stack = Vec::with_capacity(32);
        stack.push(Self::ROOT);
        while let Some(n) = stack.pop() {
            if self.tag(n) == Some(tag) { return Some(n); }
            let kids = &self.nodes[n].children;
            if !kids.is_empty() {
                stack.extend(kids.iter().rev().copied());
            }
        }
        None
    }

    /// All text below `id`, concatenated.
    pub fn text_content(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.collect_text(id, &mut out);
        out
    }

    /// A node in no tree yet, for scripts to place with [`Dom::insert`].
    pub fn create(&mut self, kind: Kind) -> NodeId {
        self.query_cache.get_mut().element_created(self.nodes.len(), &kind, false);
        self.sibling_cache.get_mut().node_created();
        self.nodes.push(Node { kind, parent: None, children: Vec::new() });
        self.nodes.len() - 1
    }

    /// Is `node` inside `ancestor` (or the same node)?
    pub fn contains(&self, ancestor: NodeId, mut node: NodeId) -> bool {
        loop {
            if node == ancestor { return true; }
            match self.nodes[node].parent { Some(p) => node = p, None => return false }
        }
    }

    /// Takes a node out of its parent; it and its subtree stay in the arena, detached.
    pub fn detach(&mut self, node: NodeId) {
        self.query_cache.get_mut().tree_changed();
        if let Some(p) = self.nodes[node].parent.take() {
            self.sibling_cache.get_mut().parent_changed(p);
            self.nodes[p].children.retain(|&c| c != node);
        }
    }

    /// Puts `child` under `parent`, before `before` when that is one of its children,
    /// otherwise last. Refuses (false) to put a node inside itself.
    pub fn insert(&mut self, parent: NodeId, child: NodeId, before: Option<NodeId>) -> bool {
        if child == Self::ROOT || self.contains(child, parent) || matches!(self.nodes[parent].kind, Kind::Text(_)) { return false; }
        self.detach(child);
        let at = before.and_then(|b| self.nodes[parent].children.iter().position(|&c| c == b)).unwrap_or(self.nodes[parent].children.len());
        self.nodes[parent].children.insert(at, child);
        self.nodes[child].parent = Some(parent);
        self.sibling_cache.get_mut().parent_changed(parent);
        true
    }

    /// Detaches every child of `node`.
    pub fn clear(&mut self, node: NodeId) {
        self.query_cache.get_mut().tree_changed();
        self.sibling_cache.get_mut().parent_changed(node);
        for c in core::mem::take(&mut self.nodes[node].children) { self.nodes[c].parent = None; }
    }

    pub fn set_attr(&mut self, id: NodeId, name: &str, value: &str) {
        if let Kind::Element { attrs, .. } = &mut self.nodes[id].kind {
            let cache = self.query_cache.get_mut();
            match attrs.iter_mut().find(|(n, _)| n == name) {
                Some(a) => {
                    if a.1 == value { return; }
                    cache.attr_changed(id, name, Some(&a.1), Some(value));
                    a.1 = String::from(value);
                }
                None => {
                    cache.attr_changed(id, name, None, Some(value));
                    attrs.push((String::from(name), String::from(value)));
                }
            }
            self.sibling_cache.get_mut().attr_changed();
        }
    }

    pub fn remove_attr(&mut self, id: NodeId, name: &str) {
        if let Kind::Element { attrs, .. } = &mut self.nodes[id].kind {
            let Some(i) = attrs.iter().position(|(n, _)| n == name) else { return };
            self.query_cache.get_mut().attr_changed(id, name, Some(&attrs[i].1), None);
            attrs.retain(|(n, _)| n != name);
            self.sibling_cache.get_mut().attr_changed();
        }
    }

    /// Replaces a text node's text, or an element's children with one text node.
    pub fn set_text(&mut self, id: NodeId, text: &str) {
        if let Kind::Text(t) = &mut self.nodes[id].kind { *t = String::from(text); return; }
        if let Kind::Document = self.nodes[id].kind { return; }
        self.clear(id);
        if !text.is_empty() {
            let t = self.create(Kind::Text(String::from(text)));
            self.insert(id, t, None);
        }
    }

    /// Nodes in document order from `id`, `id` first.
    pub fn descendants(&self, id: NodeId) -> Vec<NodeId> {
        let cap = if id == Self::ROOT { self.nodes.len() } else { 16.min(self.nodes.len()) };
        let mut out = Vec::with_capacity(cap);
        let mut stack = Vec::with_capacity(if id == Self::ROOT { 64 } else { 16 });
        stack.push(id);
        while let Some(n) = stack.pop() {
            out.push(n);
            let kids = &self.nodes[n].children;
            if !kids.is_empty() {
                stack.extend(kids.iter().rev().copied());
            }
        }
        out
    }

    /// The node's children as HTML.
    pub fn inner_html(&self, id: NodeId) -> String {
        let mut out = String::new();
        for &c in &self.nodes[id].children { self.write_html(c, &mut out); }
        out
    }

    /// The node itself as HTML.
    pub fn outer_html(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.write_html(id, &mut out);
        out
    }

    fn write_html(&self, id: NodeId, out: &mut String) {
        match &self.nodes[id].kind {
            Kind::Document => for &c in &self.nodes[id].children { self.write_html(c, out) },
            Kind::Text(t) => {
                let raw = self.nodes[id].parent.and_then(|p| self.tag(p)).map_or(false, |t| matches!(t, "script" | "style"));
                if raw { out.push_str(t) } else { escape(t, false, out) }
            }
            Kind::Element { tag, attrs } => {
                out.push('<');
                out.push_str(tag);
                for (n, v) in attrs {
                    out.push(' ');
                    out.push_str(n);
                    out.push_str("=\"");
                    escape(v, true, out);
                    out.push('"');
                }
                out.push('>');
                if crate::parse::is_void(tag) { return; }
                for &c in &self.nodes[id].children { self.write_html(c, out); }
                out.push_str("</");
                out.push_str(tag);
                out.push('>');
            }
        }
    }

    fn collect_text(&self, id: NodeId, out: &mut String) {
        match &self.nodes[id].kind {
            Kind::Text(t) => out.push_str(t),
            _ => for &c in &self.nodes[id].children { self.collect_text(c, out) },
        }
    }
}

fn escape(text: &str, attr: bool, out: &mut String) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' if !attr => out.push_str("&lt;"),
            '>' if !attr => out.push_str("&gt;"),
            '"' if attr => out.push_str("&quot;"),
            '\u{a0}' => out.push_str("&nbsp;"),
            c => out.push(c),
        }
    }
}

impl Default for Dom {
    fn default() -> Self { Self::new() }
}
