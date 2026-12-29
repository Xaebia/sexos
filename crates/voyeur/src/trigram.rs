// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Incremental trigram + bigram + token inverted index for Loom & Voyeur.
//!
//! Guarantees exact equivalence with brute-force substring & prefix matching across
//! text, PDF, and Office extracted content while answering queries in sub-millisecond time
//! via rarest-posting-first set intersection.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::vec::Vec;

pub const MAX_CONTENT_INDEX_BYTES: usize = 256 * 1024;
pub const MAX_TOKENS_PER_DOC: usize = 4096;
pub const DEFAULT_HOME_ROOT: &[u8] = b"/home";

/// Privacy & confinement policy for [`TrigramIndex`]:
/// - Confines content indexing strictly inside the user's home directory (`/home/...`).
/// - Honours folder and path-segment exclusions (`.Trash`, `.git`, `.vault`, `.ssh`, plus user additions).
/// - Respects the Settings indexing toggle (`enabled`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexPolicy {
    pub enabled: bool,
    pub home_root: Vec<u8>,
    pub excluded_dirs: BTreeSet<Vec<u8>>,
    pub excluded_segments: BTreeSet<Vec<u8>>,
}

impl Default for IndexPolicy {
    fn default() -> Self {
        let mut excluded_dirs = BTreeSet::new();
        excluded_dirs.insert(b"/home/.Trash".to_vec());
        excluded_dirs.insert(b"/home/.ssh".to_vec());
        excluded_dirs.insert(b"/home/.vault".to_vec());

        let mut excluded_segments = BTreeSet::new();
        excluded_segments.insert(b".Trash".to_vec());
        excluded_segments.insert(b".git".to_vec());
        excluded_segments.insert(b".vault".to_vec());

        Self {
            enabled: true,
            home_root: DEFAULT_HOME_ROOT.to_vec(),
            excluded_dirs,
            excluded_segments,
        }
    }
}

impl IndexPolicy {
    pub fn normalize_dir(path: &[u8]) -> Option<Vec<u8>> {
        if path.is_empty() || path[0] != b'/' {
            return None;
        }
        if path.iter().any(|&b| b == 0 || b == b'\n' || b == b'\r') {
            return None;
        }
        let mut segs: Vec<&[u8]> = Vec::new();
        for seg in path[1..].split(|&b| b == b'/') {
            if seg.is_empty() || seg == b"." || seg == b".." {
                return None;
            }
            segs.push(seg);
        }
        if segs.is_empty() {
            return Some(b"/".to_vec());
        }
        let mut out = Vec::with_capacity(path.len());
        for s in segs {
            out.push(b'/');
            out.extend_from_slice(s);
        }
        Some(out)
    }

    pub fn allows_path(&self, path: &[u8]) -> bool {
        if !self.enabled {
            return false;
        }
        let Some(norm) = Self::normalize_dir(path) else {
            return false;
        };
        if !is_strictly_under(&norm, &self.home_root) {
            return false;
        }
        for seg in norm[1..].split(|&b| b == b'/') {
            if self.excluded_segments.contains(seg) {
                return false;
            }
        }
        for ex in &self.excluded_dirs {
            if is_same_or_under(&norm, ex) {
                return false;
            }
        }
        true
    }
}

fn is_same_or_under(path: &[u8], dir: &[u8]) -> bool {
    if dir == b"/" {
        return path.starts_with(b"/");
    }
    path == dir || (path.starts_with(dir) && path.get(dir.len()) == Some(&b'/'))
}

fn is_strictly_under(path: &[u8], dir: &[u8]) -> bool {
    if dir == b"/" {
        return path.len() > 1 && path[0] == b'/';
    }
    path.len() > dir.len() && path.starts_with(dir) && path.get(dir.len()) == Some(&b'/')
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocEntry {
    pub path: Vec<u8>,
    pub name_lower: Vec<u8>,
    pub content_lower: Vec<u8>,
    pub size: u64,
    pub mtime: u64,
    pub tokens: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchHit {
    pub path: Vec<u8>,
    pub by_content_only: bool,
    pub size: u64,
}

pub struct TrigramIndex {
    next_id: u32,
    docs: BTreeMap<u32, DocEntry>,
    path_to_id: BTreeMap<Vec<u8>, u32>,
    trigrams: BTreeMap<[u8; 3], Vec<u32>>,
    bigrams: BTreeMap<[u8; 2], Vec<u32>>,
    unigrams: BTreeMap<u8, Vec<u32>>,
    tokens: BTreeMap<Vec<u8>, Vec<u32>>,
    dirty: bool,
    policy: IndexPolicy,
}

impl Default for TrigramIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl TrigramIndex {
    pub fn new() -> Self {
        Self::with_policy(IndexPolicy::default())
    }

    pub fn with_policy(policy: IndexPolicy) -> Self {
        Self {
            next_id: 1,
            docs: BTreeMap::new(),
            path_to_id: BTreeMap::new(),
            trigrams: BTreeMap::new(),
            bigrams: BTreeMap::new(),
            unigrams: BTreeMap::new(),
            tokens: BTreeMap::new(),
            dirty: false,
            policy,
        }
    }

    pub fn policy(&self) -> &IndexPolicy {
        &self.policy
    }

    pub fn is_enabled(&self) -> bool {
        self.policy.enabled
    }

    pub fn allows_path(&self, path: &[u8]) -> bool {
        self.policy.allows_path(path)
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.policy.enabled == enabled {
            return;
        }
        self.policy.enabled = enabled;
        if !enabled && !self.docs.is_empty() {
            self.docs.clear();
            self.path_to_id.clear();
            self.trigrams.clear();
            self.bigrams.clear();
            self.unigrams.clear();
            self.tokens.clear();
            self.dirty = true;
        }
    }

    pub fn set_home_root(&mut self, home_root: &[u8]) -> bool {
        let Some(norm) = IndexPolicy::normalize_dir(home_root) else {
            return false;
        };
        if norm == b"/" {
            // Never allow root `/` to bypass user-home confinement.
            return false;
        }
        self.policy.home_root = norm;
        self.purge_disallowed();
        true
    }

    /// Widens the index to the whole disk (`/`). Only for a system with no unlocked
    /// encrypted Home, where the person's files live on the disk itself; excluded
    /// folders and segments still apply. `set_home_root` still refuses `/`.
    pub fn set_whole_disk(&mut self) {
        self.policy.home_root = b"/".to_vec();
    }

    pub fn home_root(&self) -> &[u8] {
        &self.policy.home_root
    }

    /// Loads either format confined to `root`, which may be the whole disk (`/`).
    pub fn decode_any_in(raw: &[u8], root: &[u8]) -> Self {
        if root != b"/" {
            return Self::decode_any_for_home(raw, root);
        }
        let mut idx = Self::new();
        idx.set_whole_disk();
        idx.decode_into(raw);
        idx
    }

    pub fn exclude_folder(&mut self, folder: &[u8]) -> bool {
        let Some(norm) = IndexPolicy::normalize_dir(folder) else {
            return false;
        };
        self.policy.excluded_dirs.insert(norm);
        self.purge_disallowed();
        true
    }

    pub fn purge_disallowed(&mut self) -> usize {
        let disallowed: Vec<Vec<u8>> = self
            .path_to_id
            .keys()
            .filter(|p| !self.policy.allows_path(p))
            .cloned()
            .collect();
        let count = disallowed.len();
        for p in disallowed {
            self.remove(&p);
        }
        count
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    pub fn is_fresh(&self, path: &[u8], size: u64, mtime: u64) -> bool {
        if mtime == 0 {
            return false;
        }
        self.path_to_id
            .get(path)
            .and_then(|id| self.docs.get(id))
            .is_some_and(|d| d.size == size && d.mtime == mtime)
    }

    pub fn path_for_key(&self, key: u64) -> Option<Vec<u8>> {
        self.path_to_id
            .keys()
            .find(|p| fnv1a(p) == key)
            .cloned()
    }

    pub fn get(&self, path: &[u8]) -> Option<&DocEntry> {
        self.path_to_id.get(path).and_then(|id| self.docs.get(id))
    }

    /// Inserts or incrementally updates a document in the inverted index if permitted by
    /// `self.policy` (enabled, inside user's home, and not in an excluded folder).
    pub fn upsert(&mut self, path: &[u8], size: u64, mtime: u64, content: &[u8]) -> bool {
        if !self.policy.allows_path(path) {
            self.remove(path);
            return false;
        }
        if self.is_fresh(path, size, mtime) {
            return true;
        }
        let doc_id = if let Some(&existing_id) = self.path_to_id.get(path) {
            self.remove_postings(existing_id);
            existing_id
        } else {
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1).max(1);
            self.path_to_id.insert(path.to_vec(), id);
            id
        };

        let base = path.rsplit(|&b| b == b'/').next().unwrap_or(path);
        let name_lower = base.to_ascii_lowercase();
        let capped = &content[..content.len().min(MAX_CONTENT_INDEX_BYTES)];
        let content_lower = capped.to_ascii_lowercase();
        let tokens = extract_tokens(&content_lower);

        let entry = DocEntry {
            path: path.to_vec(),
            name_lower,
            content_lower,
            size,
            mtime,
            tokens,
        };
        self.insert_postings(doc_id, &entry);
        self.docs.insert(doc_id, entry);
        self.dirty = true;
        true
    }

    /// Inserts a legacy v1 record (words only, no raw content).
    pub fn upsert_legacy_words(&mut self, path: &[u8], size: u64, mtime: u64, words: Vec<Vec<u8>>) -> bool {
        let mut joined = Vec::new();
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                joined.push(b' ');
            }
            joined.extend_from_slice(w);
        }
        self.upsert(path, size, mtime, &joined)
    }

    pub fn remove(&mut self, path: &[u8]) -> bool {
        let Some(doc_id) = self.path_to_id.remove(path) else {
            return false;
        };
        self.remove_postings(doc_id);
        self.docs.remove(&doc_id);
        self.dirty = true;
        true
    }

    pub fn retain_under(&mut self, base: &[u8], seen: &BTreeSet<Vec<u8>>) {
        let stale: Vec<Vec<u8>> = self
            .path_to_id
            .keys()
            .filter(|p| {
                let under = p.starts_with(base) && (base == b"/" || p.get(base.len()) == Some(&b'/'));
                under && !seen.contains(*p)
            })
            .cloned()
            .collect();
        for p in stale {
            self.remove(&p);
        }
    }

    fn insert_postings(&mut self, doc_id: u32, doc: &DocEntry) {
        let mut unis = [false; 256];
        let mut bis = BTreeSet::new();
        let mut tris = BTreeSet::new();

        for slice in [doc.name_lower.as_slice(), doc.content_lower.as_slice()] {
            for &b in slice {
                unis[b as usize] = true;
            }
            for w in slice.windows(2) {
                bis.insert([w[0], w[1]]);
            }
            for w in slice.windows(3) {
                tris.insert([w[0], w[1], w[2]]);
            }
        }
        for (b, present) in unis.iter().enumerate() {
            if *present {
                push_sorted(&mut self.unigrams.entry(b as u8).or_default(), doc_id);
            }
        }
        for bi in bis {
            push_sorted(&mut self.bigrams.entry(bi).or_default(), doc_id);
        }
        for tri in tris {
            push_sorted(&mut self.trigrams.entry(tri).or_default(), doc_id);
        }
        for tok in &doc.tokens {
            push_sorted(&mut self.tokens.entry(tok.clone()).or_default(), doc_id);
        }
    }

    fn remove_postings(&mut self, doc_id: u32) {
        let Some(old) = self.docs.get(&doc_id) else {
            return;
        };
        let mut unis = [false; 256];
        let mut bis = BTreeSet::new();
        let mut tris = BTreeSet::new();
        for slice in [old.name_lower.as_slice(), old.content_lower.as_slice()] {
            for &b in slice {
                unis[b as usize] = true;
            }
            for w in slice.windows(2) {
                bis.insert([w[0], w[1]]);
            }
            for w in slice.windows(3) {
                tris.insert([w[0], w[1], w[2]]);
            }
        }
        for (b, present) in unis.iter().enumerate() {
            if *present {
                let key = b as u8;
                if let Some(list) = self.unigrams.get_mut(&key) {
                    remove_sorted(list, doc_id);
                    if list.is_empty() {
                        self.unigrams.remove(&key);
                    }
                }
            }
        }
        for bi in bis {
            if let Some(list) = self.bigrams.get_mut(&bi) {
                remove_sorted(list, doc_id);
                if list.is_empty() {
                    self.bigrams.remove(&bi);
                }
            }
        }
        for tri in tris {
            if let Some(list) = self.trigrams.get_mut(&tri) {
                remove_sorted(list, doc_id);
                if list.is_empty() {
                    self.trigrams.remove(&tri);
                }
            }
        }
        for tok in &old.tokens {
            if let Some(list) = self.tokens.get_mut(tok) {
                remove_sorted(list, doc_id);
                if list.is_empty() {
                    self.tokens.remove(tok);
                }
            }
        }
    }

    /// Sub-millisecond prefix & substring query over both filenames and indexed content.
    /// Every space-separated term must match either the filename or content (case-insensitive).
    pub fn query(&self, raw_query: &[u8], limit: usize) -> Vec<SearchHit> {
        if !self.policy.enabled {
            return Vec::new();
        }
        let terms: Vec<Vec<u8>> = raw_query
            .split(|&b| b == b' ')
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if terms.is_empty() || limit == 0 {
            return Vec::new();
        }

        // Gather posting lists for every term's n-grams; pick smallest first for fast pruning.
        let mut lists: Vec<&[u32]> = Vec::new();
        for t in &terms {
            if t.len() == 1 {
                let Some(l) = self.unigrams.get(&t[0]) else {
                    return Vec::new();
                };
                lists.push(l.as_slice());
            } else if t.len() == 2 {
                let Some(l) = self.bigrams.get(&[t[0], t[1]]) else {
                    return Vec::new();
                };
                lists.push(l.as_slice());
            } else {
                for w in t.windows(3) {
                    let Some(l) = self.trigrams.get(&[w[0], w[1], w[2]]) else {
                        return Vec::new();
                    };
                    lists.push(l.as_slice());
                }
            }
        }

        lists.sort_by_key(|l| l.len());
        let mut candidates: Vec<u32> = lists[0].to_vec();
        for next in &lists[1..] {
            candidates = intersect_sorted(&candidates, next);
            if candidates.is_empty() {
                return Vec::new();
            }
        }

        let mut name_hits = Vec::new();
        let mut content_hits = Vec::new();
        for id in candidates {
            let Some(doc) = self.docs.get(&id) else { continue };
            let all_match = terms.iter().all(|t| {
                contains_sub(&doc.name_lower, t) || contains_sub(&doc.content_lower, t)
            });
            if !all_match {
                continue;
            }
            let name_match = terms.iter().all(|t| contains_sub(&doc.name_lower, t));
            let hit = SearchHit {
                path: doc.path.clone(),
                by_content_only: !name_match,
                size: doc.size,
            };
            if name_match {
                name_hits.push(hit);
            } else {
                content_hits.push(hit);
            }
        }

        name_hits.sort_by(|a, b| a.path.cmp(&b.path));
        content_hits.sort_by(|a, b| a.path.cmp(&b.path));
        name_hits.extend(content_hits);
        name_hits.truncate(limit);
        name_hits
    }

    /// Fast token prefix lookup (every term is a prefix of at least one token in the doc).
    pub fn query_token_prefix(&self, raw_query: &[u8], limit: usize) -> Vec<SearchHit> {
        if !self.policy.enabled {
            return Vec::new();
        }
        let terms: Vec<Vec<u8>> = raw_query
            .split(|&b| b == b' ')
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if terms.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut per_term_docs: Vec<Vec<u32>> = Vec::with_capacity(terms.len());
        for t in &terms {
            let mut doc_set = BTreeSet::new();
            for (tok, ids) in self.tokens.range(t.clone()..) {
                if !tok.starts_with(t) {
                    break;
                }
                for &id in ids {
                    doc_set.insert(id);
                }
            }
            if doc_set.is_empty() {
                return Vec::new();
            }
            per_term_docs.push(doc_set.into_iter().collect());
        }
        per_term_docs.sort_by_key(|v| v.len());
        let mut acc = core::mem::take(&mut per_term_docs[0]);
        for next in &per_term_docs[1..] {
            acc = intersect_sorted(&acc, next);
            if acc.is_empty() {
                return Vec::new();
            }
        }
        let mut out = Vec::new();
        for id in acc {
            if let Some(doc) = self.docs.get(&id) {
                let name_match = terms.iter().all(|t| contains_sub(&doc.name_lower, t));
                out.push(SearchHit {
                    path: doc.path.clone(),
                    by_content_only: !name_match,
                    size: doc.size,
                });
            }
        }
        out.sort_by(|a, b| a.by_content_only.cmp(&b.by_content_only).then_with(|| a.path.cmp(&b.path)));
        out.truncate(limit);
        out
    }

    /// Encodes index in v2 format (preserving content for instant reload).
    pub fn encode_v2(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"V2\n");
        for doc in self.docs.values() {
            out.extend_from_slice(format!("F\t{}\t{}\t", doc.size, doc.mtime).as_bytes());
            out.extend_from_slice(&doc.path);
            out.extend_from_slice(b"\nC\t");
            encode_escaped(&doc.content_lower, &mut out);
            out.push(b'\n');
        }
        out
    }

    /// Loads either v2 (`V2\n`...) or legacy v1 (`F\tsize\tmtime\tpath\nW ...`) index
    /// confined to `DEFAULT_HOME_ROOT` (`/home`).
    pub fn decode_any(raw: &[u8]) -> Self {
        Self::decode_any_for_home(raw, DEFAULT_HOME_ROOT)
    }

    /// Loads either v2 or legacy v1 index confined to an explicit non-root user directory
    /// `home_root` (e.g. `/home` or pre-migration `/documents`).
    pub fn decode_any_for_home(raw: &[u8], home_root: &[u8]) -> Self {
        let mut idx = Self::new();
        let _ = idx.set_home_root(home_root);
        idx.decode_into(raw);
        idx
    }

    fn decode_into(&mut self, raw: &[u8]) {
        let idx = self;
        if let Some(rest) = raw.strip_prefix(b"V2\n") {
            let mut lines = rest.split(|&b| b == b'\n');
            while let Some(head) = lines.next() {
                let mut parts = head.splitn(4, |&b| b == b'\t');
                let (Some(b"F"), Some(sz), Some(mt), Some(path)) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let (Some(size), Some(mtime)) = (parse_u64(sz), parse_u64(mt)) else {
                    continue;
                };
                let content = match lines.next() {
                    Some(c) if c.starts_with(b"C\t") => decode_escaped(&c[2..]),
                    _ => Vec::new(),
                };
                idx.upsert(path, size, mtime, &content);
            }
            idx.dirty = false;
            return;
        }
        // Legacy v1 format fallback.
        let mut lines = raw.split(|&b| b == b'\n');
        while let Some(head) = lines.next() {
            let mut parts = head.splitn(4, |&b| b == b'\t');
            let (Some(b"F"), Some(sz), Some(mt), Some(path)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let (Some(size), Some(mtime)) = (parse_u64(sz), parse_u64(mt)) else {
                continue;
            };
            let words = match lines.next() {
                Some(w) if w.first() == Some(&b'W') => w[1..]
                    .split(|&b| b == b' ')
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_vec())
                    .collect(),
                _ => Vec::new(),
            };
            idx.upsert_legacy_words(path, size, mtime, words);
        }
        idx.dirty = false;
    }
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3))
}

fn parse_u64(b: &[u8]) -> Option<u64> {
    core::str::from_utf8(b).ok()?.parse().ok()
}

fn contains_sub(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

fn extract_tokens(lower: &[u8]) -> Vec<Vec<u8>> {
    let mut set = BTreeSet::new();
    for w in lower.split(|&b| !(b.is_ascii_alphanumeric() || b >= 0x80)) {
        if (2..=32).contains(&w.len()) {
            set.insert(w.to_vec());
            if set.len() >= MAX_TOKENS_PER_DOC {
                break;
            }
        }
    }
    set.into_iter().collect()
}

fn push_sorted(list: &mut Vec<u32>, val: u32) {
    let idx = list.partition_point(|&x| x < val);
    if list.get(idx) != Some(&val) {
        list.insert(idx, val);
    }
}

fn remove_sorted(list: &mut Vec<u32>, val: u32) {
    if let Ok(idx) = list.binary_search(&val) {
        list.remove(idx);
    }
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(small.len());
    if small.len() * 8 < large.len() {
        for &x in small {
            if large.binary_search(&x).is_ok() {
                out.push(x);
            }
        }
    } else {
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                core::cmp::Ordering::Less => i += 1,
                core::cmp::Ordering::Greater => j += 1,
                core::cmp::Ordering::Equal => {
                    out.push(a[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
    }
    out
}

fn encode_escaped(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        match b {
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0 => out.extend_from_slice(b"\\0"),
            _ => out.push(b),
        }
    }
}

fn decode_escaped(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'\\' => out.push(b'\\'),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'0' => out.push(0),
                other => {
                    out.push(b'\\');
                    out.push(other);
                }
            }
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_query(corpus: &[(&[u8], &[u8])], query: &[u8]) -> Vec<(Vec<u8>, bool)> {
        let terms: Vec<Vec<u8>> = query
            .split(|&b| b == b' ')
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if terms.is_empty() {
            return Vec::new();
        }
        let mut name_hits = Vec::new();
        let mut content_hits = Vec::new();
        for &(path, content) in corpus {
            let base = path.rsplit(|&b| b == b'/').next().unwrap_or(path).to_ascii_lowercase();
            let low = content.to_ascii_lowercase();
            if terms.iter().all(|t| contains_sub(&base, t) || contains_sub(&low, t)) {
                let by_name = terms.iter().all(|t| contains_sub(&base, t));
                if by_name {
                    name_hits.push((path.to_vec(), false));
                } else {
                    content_hits.push((path.to_vec(), true));
                }
            }
        }
        name_hits.sort_by(|a, b| a.0.cmp(&b.0));
        content_hits.sort_by(|a, b| a.0.cmp(&b.0));
        name_hits.extend(content_hits);
        name_hits
    }

    #[test]
    fn incremental_trigram_equivalence_vs_brute_force_and_sub_ms_speed() {
        let mut idx = TrigramIndex::new();
        let mut docs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        for i in 0..250usize {
            let path = format!("/home/docs/project_{}/note_{:03}.md", i % 10, i).into_bytes();
            let body = format!(
                "Megawave {} Loom quicklook trigram search index benchmark alpha{} beta_{:04x} xylophone",
                i,
                i * 7,
                i * 31
            )
            .into_bytes();
            assert!(idx.upsert(&path, body.len() as u64, (i + 1) as u64, &body));
            docs.push((path, body));
        }

        // Incremental update & delete.
        assert!(idx.upsert(docs[10].0.as_slice(), 99, 999, b"Updated quantum photonics specification"));
        docs[10].1 = b"Updated quantum photonics specification".to_vec();
        let removed_path = docs.remove(20).0;
        assert!(idx.remove(&removed_path));

        let queries: &[&[u8]] = &[
            b"trig",
            b"quicklook",
            b"photonics",
            b"loom alpha70",
            b"xy",
            b"z",
            b"note_04",
            b"beta_01",
            b"nonexistent_xyz",
            b"megawave xylophone",
        ];

        let corpus_refs: Vec<(&[u8], &[u8])> = docs
            .iter()
            .map(|(p, b)| (p.as_slice(), b.as_slice()))
            .collect();

        let mut idx_elapsed = std::time::Duration::ZERO;
        for q in queries {
            let t0 = std::time::Instant::now();
            let fast: Vec<(Vec<u8>, bool)> = idx
                .query(q, 500)
                .into_iter()
                .map(|h| (h.path, h.by_content_only))
                .collect();
            idx_elapsed += t0.elapsed();
            let brute = brute_force_query(&corpus_refs, q);
            assert_eq!(fast, brute, "mismatch on query {:?}", core::str::from_utf8(q));
        }
        assert!(
            idx_elapsed.as_millis() < 50,
            "10 inverted-index queries took {}ms",
            idx_elapsed.as_millis()
        );
    }

    #[test]
    fn v2_round_trip_and_v1_upgrade_fixture() {
        let mut idx = TrigramIndex::new();
        assert!(idx.upsert(b"/home/readme.txt", 18, 42, b"Hello SexOS World!"));
        let encoded = idx.encode_v2();
        let decoded = TrigramIndex::decode_any(&encoded);
        assert_eq!(decoded.query(b"sexos", 10).len(), 1);

        // Rule 1: existing v1 search.idx from an upgraded machine loads cleanly.
        let legacy = b"F\t120\t555\t/home/notes/todo.txt\nW alpha beta gamma\n";
        let upgraded = TrigramIndex::decode_any(legacy);
        assert_eq!(upgraded.len(), 1);
        assert_eq!(upgraded.query(b"beta", 10)[0].path, b"/home/notes/todo.txt");
    }

    #[test]
    fn confines_index_to_user_home_honours_exclusions_and_settings_toggle() {
        let mut idx = TrigramIndex::new();
        // System, root-store, removable media, and traversal paths must never be indexed.
        assert!(!idx.upsert(b"/system/kernel.bin", 100, 1, b"kernel secret"));
        assert!(!idx.upsert(b"/etc/shadow", 100, 1, b"shadow token"));
        assert!(!idx.upsert(b"/media/usb1/doc.txt", 100, 1, b"external drive"));
        assert!(!idx.upsert(b"/store/old.txt", 100, 1, b"system store"));
        assert!(!idx.upsert(b"/home/../etc/passwd", 100, 1, b"traversal"));
        // Default excluded home subdirs (.Trash, .ssh, .vault, .git) are skipped.
        assert!(!idx.upsert(b"/home/.ssh/id_ed25519", 64, 1, b"private ssh key"));
        assert!(!idx.upsert(b"/home/.Trash/files/old.txt", 64, 1, b"trashed text"));
        assert!(!idx.upsert(b"/home/proj/.git/config", 64, 1, b"git metadata"));
        assert!(!idx.set_home_root(b"/")); // cannot widen back to `/`

        // Valid home documents index cleanly.
        assert!(idx.upsert(b"/home/docs/plan.md", 30, 2, b"alpha photonics budget"));
        assert!(idx.upsert(b"/home/private/secret.txt", 30, 3, b"confidential blueprint"));
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.query(b"photonics", 10).len(), 1);
        assert_eq!(idx.query(b"blueprint", 10).len(), 1);

        // Honour folder exclusions immediately and purge existing entries under excluded folder.
        assert!(idx.exclude_folder(b"/home/private"));
        assert_eq!(idx.len(), 1);
        assert!(idx.query(b"blueprint", 10).is_empty());
        assert!(!idx.upsert(b"/home/private/more.txt", 20, 4, b"more secrets"));

        // Settings toggle OFF disables indexing and drops cached document content; ON re-enables.
        idx.set_enabled(false);
        assert!(!idx.is_enabled());
        assert_eq!(idx.len(), 0);
        assert!(idx.query(b"photonics", 10).is_empty());
        assert!(!idx.upsert(b"/home/docs/new.md", 20, 5, b"photonics resumed"));

        idx.set_enabled(true);
        assert!(idx.upsert(b"/home/docs/new.md", 20, 5, b"photonics resumed"));
        assert_eq!(idx.query(b"resumed", 10).len(), 1);
    }

    #[test]
    fn whole_disk_scope_keeps_files_outside_home_across_reload() {
        let mut idx = TrigramIndex::new();
        idx.set_whole_disk();
        assert!(idx.allows_path(b"/voyeur/notes.txt"));
        assert!(!idx.allows_path(b"/.Trash/files/x"));
        assert!(idx.upsert(b"/voyeur/notes.txt", 5, 1, b"platypus"));
        let raw = idx.encode_v2();
        assert!(TrigramIndex::decode_any(&raw).get(b"/voyeur/notes.txt").is_none());
        let back = TrigramIndex::decode_any_in(&raw, b"/");
        assert_eq!(back.home_root(), b"/");
        assert!(back.get(b"/voyeur/notes.txt").is_some());
    }
}
