// SPDX-License-Identifier: GPL-3.0-only
//! Bounded candidate indexes. Matching always reads the current DOM, not cached results.
//!
//! Two parts, kept apart because pages change them at different rates:
//! - `Keys`: the elements carrying each id, class and tag. DOM mutation methods update
//!   it in place (an attribute change touches one node), so it survives the
//!   set-attribute/create/insert churn of script start-up. Each bucket also remembers the
//!   `order_gen` at which it was sorted by preorder rank so repeated queries slice
//!   subtrees by binary search without re-sorting or running full `css::matches` for
//!   pure `#id`, `.class`, or `tag` selectors.
//! - `Order`: preorder ranks for tree order and subtree ranges. Any move of a node
//!   makes it stale; it is rebuilt only when a query needs it. A query whose
//!   candidates are few checks ancestry and sorts them directly instead.
use alloc::{collections::BTreeMap, string::String, vec, vec::Vec};
use crate::{css::{self, Selector}, dom::{Dom, Kind, NodeId}};

/// Most candidates checked by ancestor walks before the tree order is rebuilt.
const FEW: usize = 64;
/// Subtrees up to this many nodes are walked rather than ordering the whole document.
const SMALL: usize = 1024;
const MAX_NODES: usize = 32768;
const MAX_TOKENS: usize = 131072;
const MAX_BYTES: usize = 2 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct Cache {
    keys: Option<Keys>,
    attempted: bool,
    order: Option<Order>,
    order_gen: u64,
}

/// Candidate bucket: node list plus the `order_gen` at which it was last sorted in
/// strictly increasing `Order::rank` order (`0` means unsorted).
struct Bucket {
    nodes: Vec<NodeId>,
    sorted_gen: u64,
}

/// Candidate lists per key.
struct Keys {
    ids: BTreeMap<String, Bucket>,
    classes: BTreeMap<String, Bucket>,
    tags: BTreeMap<String, Bucket>,
    tokens: usize,
    bytes: usize,
}

struct Order { rank: Vec<usize>, end: Vec<usize>, order: Vec<NodeId> }

#[derive(Clone, Copy)]
enum BucketKey<'a> {
    Id(&'a str),
    Class(&'a str),
    Tag(&'a str),
}

/// Callers add a node under a key at most once (a node is indexed when it is made, and
/// an attribute's old tokens are taken before its new ones are put), so no scan here.
fn put(map: &mut BTreeMap<String, Bucket>, key: &str, n: NodeId) {
    match map.get_mut(key) {
        Some(b) => { b.nodes.push(n); b.sorted_gen = 0; }
        None => { map.insert(String::from(key), Bucket { nodes: vec![n], sorted_gen: 0 }); }
    }
}

fn take(map: &mut BTreeMap<String, Bucket>, key: &str, n: NodeId) {
    if let Some(b) = map.get_mut(key) {
        if let Some(i) = b.nodes.iter().position(|&x| x == n) {
            b.nodes.swap_remove(i);
            b.sorted_gen = 0;
        }
        if b.nodes.is_empty() { map.remove(key); }
    }
}

/// Recognizes a pure single-compound `#id`, `.class`, or `tag` selector that needs no
/// further `css::matches` checks beyond bucket membership.
#[inline]
fn pure_key(sel: &Selector) -> Option<BucketKey<'_>> {
    if sel.parts.len() != 1 { return None; }
    let c = &sel.parts[0];
    if c.never || c.generated.is_some() || !c.attrs.is_empty() || !c.pseudo.is_empty() {
        return None;
    }
    match (c.id.as_deref(), c.tag.as_deref(), c.classes.as_slice()) {
        (Some(id), None, []) => Some(BucketKey::Id(id)),
        (None, Some(tag), []) => Some(BucketKey::Tag(tag)),
        (None, None, [cls]) => Some(BucketKey::Class(cls.as_str())),
        _ => None,
    }
}

#[inline]
fn bucket_range(list: &[NodeId], rank: &[usize], lo: usize, hi: usize) -> (usize, usize) {
    if list.is_empty() || lo >= hi { return (0, 0); }
    let start = if rank[list[0]] >= lo {
        0
    } else {
        list.partition_point(|&n| rank[n] < lo)
    };
    if start >= list.len() || rank[list[start]] >= hi {
        return (start, start);
    }
    let end = if rank[*list.last().unwrap()] < hi {
        list.len()
    } else {
        start + list[start..].partition_point(|&n| rank[n] < hi)
    };
    (start, end)
}

impl Keys {
    fn build(dom: &Dom) -> Option<Self> {
        if dom.nodes.len() > MAX_NODES { return None; }
        let mut keys = Self { ids: BTreeMap::new(), classes: BTreeMap::new(), tags: BTreeMap::new(), tokens: 0, bytes: 0 };
        for (n, node) in dom.nodes.iter().enumerate() {
            if let Kind::Element { tag, attrs } = &node.kind {
                keys.add(n, tag, attrs);
                if keys.tokens > MAX_TOKENS || keys.bytes > MAX_BYTES { return None; }
            }
        }
        Some(keys)
    }

    fn add(&mut self, n: NodeId, tag: &str, attrs: &[(String, String)]) {
        self.tokens += 1; self.bytes = self.bytes.saturating_add(tag.len());
        put(&mut self.tags, tag, n);
        let mut seen_id = false;
        let mut seen_class = false;
        for (name, value) in attrs {
            match name.as_str() {
                "id" if !seen_id => { seen_id = true; self.attr(n, "id", value, true); }
                "class" if !seen_class => { seen_class = true; self.attr(n, "class", value, true); }
                _ => {}
            }
        }
    }

    fn attr(&mut self, n: NodeId, name: &str, value: &str, add: bool) {
        let each = |map: &mut BTreeMap<String, Bucket>, key: &str, tokens: &mut usize, bytes: &mut usize| {
            if add { *tokens += 1; *bytes = bytes.saturating_add(key.len()); put(map, key, n) } else { take(map, key, n) }
        };
        match name {
            "id" => each(&mut self.ids, value, &mut self.tokens, &mut self.bytes),
            "class" => for (i, c) in value.split_ascii_whitespace().enumerate() {
                // A token repeated in one class attribute counts once.
                if value.split_ascii_whitespace().take(i).any(|p| p == c) { continue; }
                each(&mut self.classes, c, &mut self.tokens, &mut self.bytes)
            },
            _ => {}
        }
    }

    #[inline]
    fn get_slice(&self, key: BucketKey<'_>) -> &[NodeId] {
        let b = match key {
            BucketKey::Id(k) => self.ids.get(k),
            BucketKey::Class(k) => self.classes.get(k),
            BucketKey::Tag(k) => self.tags.get(k),
        };
        b.map_or(&[], |b| b.nodes.as_slice())
    }

    #[inline]
    fn get_sorted<'a>(&'a mut self, key: BucketKey<'_>, rank: &[usize], order_gen: u64) -> &'a [NodeId] {
        let b = match key {
            BucketKey::Id(k) => self.ids.get_mut(k),
            BucketKey::Class(k) => self.classes.get_mut(k),
            BucketKey::Tag(k) => self.tags.get_mut(k),
        };
        let Some(b) = b else { return &[] };
        if b.sorted_gen != order_gen {
            if b.nodes.len() > 1 {
                b.nodes.sort_unstable_by_key(|&n| rank[n]);
                b.nodes.dedup();
            }
            b.sorted_gen = order_gen;
        }
        b.nodes.as_slice()
    }

    /// Shortest candidate bucket key (and its length) for the selector's rightmost
    /// compound, or None when it names no id, tag, or class.
    fn best_key<'a>(&self, selector: &'a Selector) -> Option<(BucketKey<'a>, usize)> {
        let right = selector.parts.last()?;
        let mut best: Option<(BucketKey<'a>, usize)> = None;
        let mut choose = |k: BucketKey<'a>, len: usize| {
            if best.is_none_or(|(_, bl)| len < bl) { best = Some((k, len)); }
        };
        if let Some(id) = &right.id {
            let len = self.ids.get(id).map_or(0, |b| b.nodes.len());
            if len <= 1 { return Some((BucketKey::Id(id), len)); }
            choose(BucketKey::Id(id), len);
        }
        if let Some(tag) = &right.tag {
            choose(BucketKey::Tag(tag), self.tags.get(tag).map_or(0, |b| b.nodes.len()));
        }
        for c in &right.classes {
            choose(BucketKey::Class(c), self.classes.get(c).map_or(0, |b| b.nodes.len()));
        }
        best
    }

    /// The shortest candidate list for the selector's rightmost compound, or None when
    /// it names no id, tag or class.
    fn candidates<'a>(&'a self, selector: &Selector) -> Option<&'a [NodeId]> {
        let (key, _) = self.best_key(selector)?;
        Some(self.get_slice(key))
    }
}

impl Order {
    fn build(dom: &Dom) -> Self {
        let n = dom.nodes.len();
        let mut o = Self { rank: vec![0; n], end: vec![0; n], order: Vec::with_capacity(n) };
        // Each detached subtree is also queryable. Preorder intervals preserve
        // tree order after reparenting; arena allocation order is not tree order.
        let mut stack = Vec::with_capacity(64);
        for root in 0..n {
            if dom.nodes[root].parent.is_some() { continue; }
            stack.push((root, false));
            while let Some((node, leave)) = stack.pop() {
                if leave { o.end[node] = o.order.len(); continue; }
                o.rank[node] = o.order.len(); o.order.push(node);
                stack.push((node, true));
                let kids = &dom.nodes[node].children;
                if !kids.is_empty() {
                    stack.extend(kids.iter().rev().map(|&c| (c, false)));
                }
            }
        }
        o
    }
}

/// Tree-order key: the top of the node's tree, then its child index at each level.
fn position(dom: &Dom, mut n: NodeId) -> Vec<usize> {
    let mut path = Vec::with_capacity(8);
    while let Some(p) = dom.nodes[n].parent {
        path.push(dom.nodes[p].children.iter().position(|&c| c == n).unwrap_or(0));
        n = p;
    }
    path.push(n);
    path.reverse();
    path
}

impl Cache {
    fn ensure_order(&mut self, dom: &Dom) {
        if self.order.is_none() {
            self.order = Some(Order::build(dom));
            self.order_gen = self.order_gen.wrapping_add(1).max(1);
        }
    }

    /// Ordinary DOM methods report their changes here so the indexes stay usable.
    pub(crate) fn element_created(&mut self, n: NodeId, kind: &Kind, attached: bool) {
        if let (Some(keys), Kind::Element { tag, attrs }) = (&mut self.keys, kind) {
            keys.add(n, tag, attrs);
            if keys.tokens > MAX_TOKENS || keys.bytes > MAX_BYTES || n >= MAX_NODES { self.keys = None; self.attempted = false; }
        }
        match &mut self.order {
            // A new detached node is its own tree, after every existing one.
            Some(o) if !attached && o.rank.len() == n => { o.rank.push(o.order.len()); o.order.push(n); o.end.push(o.order.len()); }
            _ => self.order = None,
        }
    }

    pub(crate) fn attr_changed(&mut self, n: NodeId, name: &str, old: Option<&str>, new: Option<&str>) {
        if name != "id" && name != "class" { return; }
        let Some(keys) = &mut self.keys else { self.attempted = false; return };
        if let Some(old) = old { keys.attr(n, name, old, false); }
        if let Some(new) = new { keys.attr(n, name, new, true); }
        if keys.tokens > MAX_TOKENS || keys.bytes > MAX_BYTES { self.keys = None; self.attempted = false; }
    }

    pub(crate) fn tree_changed(&mut self) { self.order = None; }

    /// The first element in tree order under `root` (inclusive) whose id is exactly `id`,
    /// from the id index when there is one; otherwise a walk.
    pub(crate) fn by_id(&mut self, dom: &Dom, root: NodeId, id: &str) -> Option<NodeId> {
        if !self.attempted { self.keys = Keys::build(dom); self.attempted = true; }
        let Some(keys) = &mut self.keys else {
            return dom.descendants(root).into_iter().find(|&n| dom.attr(n, "id") == Some(id));
        };
        let list = keys.get_slice(BucketKey::Id(id));
        if list.is_empty() { return None; }
        if list.len() == 1 {
            let n = list[0];
            let ok = match &self.order {
                Some(ix) => ix.rank[n] >= ix.rank[root] && ix.rank[n] < ix.end[root],
                None => dom.is_inclusive_ancestor(root, n),
            };
            return ok.then_some(n);
        }
        if let Some(ix) = &self.order {
            let lo = ix.rank[root];
            let hi = ix.end[root];
            let sorted = keys.get_sorted(BucketKey::Id(id), &ix.rank, self.order_gen);
            let (start, end) = bucket_range(sorted, &ix.rank, lo, hi);
            return (start < end).then(|| sorted[start]);
        }
        let mut found: Vec<NodeId> = list.iter().copied().filter(|&n| dom.is_inclusive_ancestor(root, n)).collect();
        if found.len() > 1 {
            found.sort_unstable_by_key(|&n| position(dom, n));
        }
        found.first().copied()
    }

    pub(crate) fn query(&mut self, dom: &Dom, root: NodeId, selectors: &[Selector], all: bool) -> Vec<NodeId> {
        if selectors.is_empty() { return Vec::new(); }
        if !self.attempted { self.keys = Keys::build(dom); self.attempted = true; }
        if self.keys.is_none() { return walk(dom, root, selectors, all); }
        if selectors.len() == 1 {
            return self.query_single(dom, root, &selectors[0], all);
        }
        self.query_multi(dom, root, selectors, all)
    }

    fn query_single(&mut self, dom: &Dom, root: NodeId, selector: &Selector, all: bool) -> Vec<NodeId> {
        if selector.parts.last().is_none_or(|last| last.generated.is_some() || last.never) {
            return Vec::new();
        }
        if let Some(key) = pure_key(selector) {
            return self.query_pure(dom, root, key, all);
        }
        let best = self.keys.as_ref().unwrap().best_key(selector);
        if let Some((_, 0)) = best {
            return Vec::new();
        }
        if self.order.is_none() {
            match best {
                None => {
                    if dom.nodes[root].parent.is_some() { return walk(dom, root, core::slice::from_ref(selector), all); }
                    if root != Dom::ROOT {
                        if let Some(found) = walk_small(dom, root, core::slice::from_ref(selector), all) { return found; }
                    }
                }
                Some((key, len)) if len <= FEW => {
                    let list = self.keys.as_ref().unwrap().get_slice(key);
                    return few_single(dom, root, selector, list, all, false);
                }
                Some(_) if root != Dom::ROOT => {
                    if let Some(found) = walk_small(dom, root, core::slice::from_ref(selector), all) { return found; }
                }
                _ => {}
            }
            self.ensure_order(dom);
        }
        let ix = self.order.as_ref().unwrap();
        let lo = ix.rank[root] + 1;
        let hi = ix.end[root];
        if lo >= hi { return Vec::new(); }
        let subtree_len = hi - lo;
        if let Some((key, len)) = best {
            if len <= subtree_len {
                let keys = self.keys.as_mut().unwrap();
                let list = keys.get_sorted(key, &ix.rank, self.order_gen);
                let (start, end) = bucket_range(list, &ix.rank, lo, hi);
                if !all {
                    for &n in &list[start..end] {
                        if css::matches(dom, n, selector) { return vec![n]; }
                    }
                    return Vec::new();
                }
                let mut found = Vec::new();
                for &n in &list[start..end] {
                    if css::matches(dom, n, selector) { found.push(n); }
                }
                return found;
            }
        }
        if !all {
            for &n in &ix.order[lo..hi] {
                if css::matches(dom, n, selector) { return vec![n]; }
            }
            Vec::new()
        } else {
            let mut found = Vec::new();
            for &n in &ix.order[lo..hi] {
                if css::matches(dom, n, selector) { found.push(n); }
            }
            found
        }
    }

    /// Direct zero-`css::matches` fast-path for pure `#id`, `.class`, or `tag` selectors.
    fn query_pure(&mut self, dom: &Dom, root: NodeId, key: BucketKey<'_>, all: bool) -> Vec<NodeId> {
        if let Some(ix) = &self.order {
            let lo = ix.rank[root] + 1;
            let hi = ix.end[root];
            if lo >= hi { return Vec::new(); }
            let list = self.keys.as_mut().unwrap().get_sorted(key, &ix.rank, self.order_gen);
            if list.is_empty() { return Vec::new(); }
            if list.len() == 1 {
                let n = list[0];
                return if ix.rank[n] >= lo && ix.rank[n] < hi { vec![n] } else { Vec::new() };
            }
            let (start, end) = bucket_range(list, &ix.rank, lo, hi);
            if start >= end { return Vec::new(); }
            return if !all { vec![list[start]] } else { list[start..end].to_vec() };
        }
        let len = self.keys.as_ref().unwrap().get_slice(key).len();
        if len == 0 { return Vec::new(); }
        if len == 1 {
            let n = self.keys.as_ref().unwrap().get_slice(key)[0];
            return if n != root && dom.is_inclusive_ancestor(root, n) { vec![n] } else { Vec::new() };
        }
        if len <= FEW {
            let list = self.keys.as_ref().unwrap().get_slice(key);
            return few_pure(dom, root, list, all);
        }
        if root != Dom::ROOT {
            if let Some(found) = walk_small_pure(dom, root, key, all) { return found; }
        }
        self.ensure_order(dom);
        let ix = self.order.as_ref().unwrap();
        let lo = ix.rank[root] + 1;
        let hi = ix.end[root];
        if lo >= hi { return Vec::new(); }
        let list = self.keys.as_mut().unwrap().get_sorted(key, &ix.rank, self.order_gen);
        let (start, end) = bucket_range(list, &ix.rank, lo, hi);
        if start >= end { return Vec::new(); }
        if !all { vec![list[start]] } else { list[start..end].to_vec() }
    }

    fn query_multi(&mut self, dom: &Dom, root: NodeId, selectors: &[Selector], all: bool) -> Vec<NodeId> {
        let keys = self.keys.as_ref().unwrap();
        let lists: Vec<Option<&[NodeId]>> = selectors.iter().map(|s| keys.candidates(s)).collect();
        if self.order.is_none() {
            if lists.iter().any(Option::is_none) {
                if dom.nodes[root].parent.is_some() { return walk(dom, root, selectors, all); }
                if root != Dom::ROOT { if let Some(found) = walk_small(dom, root, selectors, all) { return found; } }
            } else if lists.iter().map(|l| l.map_or(0, <[_]>::len)).sum::<usize>() <= FEW {
                return few(dom, root, selectors, &lists, all);
            } else if root != Dom::ROOT {
                if let Some(found) = walk_small(dom, root, selectors, all) { return found; }
            }
            self.ensure_order(dom);
        }
        let ix = self.order.as_ref().unwrap();
        let lo = ix.rank[root] + 1; let hi = ix.end[root];
        if lo >= hi { return Vec::new(); }
        let keys = self.keys.as_ref().unwrap();
        let mut found: Vec<(usize, NodeId)> = Vec::new();
        let mut best_rank = usize::MAX;
        let mut best_node: Option<NodeId> = None;
        for selector in selectors {
            let list = keys.candidates(selector);
            let is_pure = pure_key(selector).is_some();
            let in_order = list.is_none_or(|l| l.len() > hi - lo);
            let candidates = if in_order { &ix.order[lo..hi] } else { list.unwrap() };
            for &n in candidates {
                let rank = ix.rank[n];
                if rank < lo || rank >= hi || (!all && rank >= best_rank) { continue; }
                let matched = (!in_order && is_pure) || css::matches(dom, n, selector);
                if matched {
                    if all { found.push((rank, n)); } else { best_rank = rank; best_node = Some(n); }
                    if !all && in_order { break; }
                }
            }
        }
        if !all {
            return best_node.map_or_else(Vec::new, |n| vec![n]);
        }
        found.sort_unstable();
        found.dedup();
        found.into_iter().map(|(_, n)| n).collect()
    }
}

fn few_pure(dom: &Dom, root: NodeId, list: &[NodeId], all: bool) -> Vec<NodeId> {
    let mut found: Vec<NodeId> = Vec::new();
    for &n in list {
        if n != root && !found.contains(&n) && dom.is_inclusive_ancestor(root, n) {
            found.push(n);
        }
    }
    if found.len() > 1 {
        let mut keyed: Vec<(Vec<usize>, NodeId)> = found.into_iter().map(|n| (position(dom, n), n)).collect();
        keyed.sort_unstable();
        found = keyed.into_iter().map(|(_, n)| n).collect();
    }
    if !all { found.truncate(1); }
    found
}

fn few_single(dom: &Dom, root: NodeId, selector: &Selector, list: &[NodeId], all: bool, is_pure: bool) -> Vec<NodeId> {
    let mut found: Vec<NodeId> = Vec::new();
    for &n in list {
        if n != root && !found.contains(&n) && dom.is_inclusive_ancestor(root, n) && (is_pure || css::matches(dom, n, selector)) {
            found.push(n);
        }
    }
    if found.len() > 1 {
        let mut keyed: Vec<(Vec<usize>, NodeId)> = found.into_iter().map(|n| (position(dom, n), n)).collect();
        keyed.sort_unstable();
        found = keyed.into_iter().map(|(_, n)| n).collect();
    }
    if !all { found.truncate(1); }
    found
}

/// Candidates checked by ancestry, then put in tree order.
fn few(dom: &Dom, root: NodeId, selectors: &[Selector], lists: &[Option<&[NodeId]>], all: bool) -> Vec<NodeId> {
    let mut found: Vec<NodeId> = Vec::new();
    for (selector, list) in selectors.iter().zip(lists) {
        let is_pure = pure_key(selector).is_some();
        for &n in list.unwrap_or(&[]) {
            if n != root && !found.contains(&n) && dom.is_inclusive_ancestor(root, n) && (is_pure || css::matches(dom, n, selector)) { found.push(n); }
        }
    }
    if found.len() > 1 {
        let mut keyed: Vec<(Vec<usize>, NodeId)> = found.into_iter().map(|n| (position(dom, n), n)).collect();
        keyed.sort_unstable();
        found = keyed.into_iter().map(|(_, n)| n).collect();
    }
    if !all { found.truncate(1); }
    found
}

/// Direct subtree walk for pure `#id`/`.class`/`tag` on small subtrees when `Order` is stale.
fn walk_small_pure(dom: &Dom, root: NodeId, key: BucketKey<'_>, all: bool) -> Option<Vec<NodeId>> {
    let mut visited = 0usize;
    let mut found = Vec::new();
    let mut stack: Vec<NodeId> = dom.nodes[root].children.iter().rev().copied().collect();
    while let Some(n) = stack.pop() {
        if visited == SMALL { return None; }
        visited += 1;
        let matched = match key {
            BucketKey::Id(id) => dom.attr(n, "id") == Some(id),
            BucketKey::Class(cls) => dom.has_class(n, cls),
            BucketKey::Tag(tag) => dom.tag(n) == Some(tag),
        };
        if matched {
            found.push(n);
            if !all { return Some(found); }
        }
        let kids = &dom.nodes[n].children;
        if !kids.is_empty() {
            stack.extend(kids.iter().rev().copied());
        }
    }
    Some(found)
}

/// [`walk`] for a subtree of at most `SMALL` nodes; None for a larger one.
fn walk_small(dom: &Dom, root: NodeId, selectors: &[Selector], all: bool) -> Option<Vec<NodeId>> {
    let mut nodes = Vec::with_capacity(64);
    let mut stack: Vec<NodeId> = dom.nodes[root].children.iter().rev().copied().collect();
    while let Some(n) = stack.pop() {
        if nodes.len() == SMALL { return None; }
        nodes.push(n);
        let kids = &dom.nodes[n].children;
        if !kids.is_empty() {
            stack.extend(kids.iter().rev().copied());
        }
    }
    let found = nodes.into_iter().filter(|&n| selectors.iter().any(|s| css::matches(dom, n, s)));
    Some(if all { found.collect() } else { found.take(1).collect() })
}

fn walk(dom: &Dom, root: NodeId, selectors: &[Selector], all: bool) -> Vec<NodeId> {
    let found = dom.descendants(root).into_iter().skip(1).filter(|&n| selectors.iter().any(|s| css::matches(dom, n, s)));
    if all { found.collect() } else { found.take(1).collect() }
}
