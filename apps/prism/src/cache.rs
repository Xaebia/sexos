// SPDX-License-Identifier: GPL-3.0-only
//! The HTTP cache, kept in Files under `Prism/cache/` so a page seen before comes back
//! without the network (RFC 9111, the part a private browser cache needs): GET answers
//! with status 200, fresh for as long as the server said (`max-age`, `Expires`, or a
//! tenth of the answer's age since `Last-Modified`), then asked about again with
//! `If-None-Match` / `If-Modified-Since`, where a 304 renews what is kept.
//!
//! Each answer is one file (`<id>.bin`: the header lines the engine was given, an empty
//! line, the body); `index.tsv` lists them. The engine's own memory cache sits in front
//! of this one and answers repeats within a page; this one outlives the run.
use sex_app::{files, Window};
use std::collections::{BTreeMap, HashMap};

const DIR: &[u8] = b"Prism";
const CACHE_DIR: &[u8] = b"Prism/cache";
const INDEX: &[u8] = b"Prism/cache/index.tsv";
/// The largest answer kept, the most kept in all, and the most entries.
pub const MAX_ENTRY: usize = 8 << 20;
const MAX_BYTES: u64 = 192 << 20;
const MAX_ENTRIES: usize = 4096;
const MAX_INDEX: usize = 4 << 20;

/// What the rules say about one answer: how long it is fresh and what to ask with later.
#[derive(Debug, PartialEq)]
pub struct Plan { pub fresh_for: u64, pub etag: String, pub modified: String }

/// Whether a request may be answered from the cache or its answer kept at all.
pub fn request_fits(method: &str, body_empty: bool, headers: &[(String, String)]) -> bool {
    method.eq_ignore_ascii_case("GET") && body_empty && !headers.iter().any(|(k, _)| {
        let k = k.to_ascii_lowercase();
        matches!(k.as_str(), "range" | "authorization" | "if-none-match" | "if-modified-since" | "if-match" | "if-range" | "if-unmodified-since")
    })
}

/// A reload: the page wants the network's answer, not ours.
pub fn request_bypasses(headers: &[(String, String)]) -> bool {
    headers.iter().any(|(k, v)| {
        let v = v.to_ascii_lowercase();
        (k.eq_ignore_ascii_case("cache-control") && (v.contains("no-cache") || v.contains("no-store") || v.contains("max-age=0"))) || (k.eq_ignore_ascii_case("pragma") && v.contains("no-cache"))
    })
}

/// The plan for an answer with these headers (names lowercased), or None when it must
/// not be kept or keeping it could never save a request.
pub fn plan(status: u16, headers: &[(String, String)], now: u64, date: fn(&str) -> Option<u64>) -> Option<Plan> {
    if status != 200 { return None; }
    let get = |name: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str());
    // An answer that differs by anything but the packing we always ask for is not one answer.
    if headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("vary")).any(|(_, v)| v.split(',').any(|t| !t.trim().eq_ignore_ascii_case("accept-encoding") && !t.trim().is_empty())) { return None; }
    let mut max_age = None;
    let mut ask_always = false;
    for (_, value) in headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("cache-control")) {
        for part in value.split(',') {
            let part = part.trim().to_ascii_lowercase();
            if part == "no-store" { return None; }
            if part == "no-cache" || part.starts_with("no-cache=") || part == "must-understand" { ask_always = true; }
            if let Some(n) = part.strip_prefix("max-age=") { max_age = n.trim_matches('"').parse::<u64>().ok().or(max_age); }
        }
    }
    let etag = get("etag").unwrap_or("").to_string();
    let modified = get("last-modified").unwrap_or("").to_string();
    let sent = get("date").and_then(date).unwrap_or(now);
    let age = get("age").and_then(|a| a.trim().parse::<u64>().ok()).unwrap_or(0);
    let fresh_for = if ask_always { 0 }
        else if let Some(n) = max_age { n.saturating_sub(age) }
        else if let Some(expires) = get("expires") { date(expires).map_or(0, |at| at.saturating_sub(sent)) }
        else if let Some(at) = date(&modified) { (sent.saturating_sub(at) / 10).min(86_400) }
        else { 0 };
    if fresh_for == 0 && etag.is_empty() && modified.is_empty() { return None; }
    Some(Plan { fresh_for: fresh_for.min(365 * 86_400), etag, modified })
}

struct Meta { id: u64, size: u64, stored: u64, fresh_for: u64, used: u64, lru_seq: u64, etag: String, modified: String }

pub enum Look {
    /// Header lines and body, to give the engine as they are.
    Fresh(String, Vec<u8>),
    /// Kept but old: ask the server with these (`If-None-Match`, `If-Modified-Since`).
    Stale(String, String),
    Miss,
}

pub struct Cache {
    index: HashMap<String, Meta>,
    /// Exact O(log N) LRU order: `(used_epoch_sec, monotonic_seq) -> url`.
    lru: BTreeMap<(u64, u64), String>,
    next_seq: u64,
    bytes: u64,
    next_id: u64,
    /// False once Files refused: nothing is kept from then on.
    files: bool,
    loaded: bool,
    changed: bool,
    saved_at: u64,
    pub hits: u64,
    pub renewed: u64,
    pub kept: u64,
}

fn entry_file(id: u64) -> Vec<u8> { format!("Prism/cache/{id:08x}.bin").into_bytes() }

fn split(bytes: Vec<u8>) -> Option<(String, Vec<u8>)> {
    let at = bytes.windows(2).position(|w| w == b"\n\n")?;
    Some((String::from_utf8(bytes[..at + 1].to_vec()).ok()?, bytes[at + 2..].to_vec()))
}

impl Cache {
    pub fn new() -> Cache {
        Cache { index: HashMap::new(), lru: BTreeMap::new(), next_seq: 1, bytes: 0, next_id: 1, files: true, loaded: false, changed: false, saved_at: 0, hits: 0, renewed: 0, kept: 0 }
    }

    fn insert_meta(&mut self, url: String, mut meta: Meta) {
        if let Some(prev) = self.index.remove(&url) {
            self.lru.remove(&(prev.used, prev.lru_seq));
            self.bytes = self.bytes.saturating_sub(prev.size);
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        meta.lru_seq = seq;
        self.bytes += meta.size;
        self.lru.insert((meta.used, seq), url.clone());
        self.index.insert(url, meta);
    }

    fn touch(&mut self, url: &str, now: u64) -> bool {
        let Some(meta) = self.index.get_mut(url) else { return false };
        let old = (meta.used, meta.lru_seq);
        self.lru.remove(&old);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        meta.used = now;
        meta.lru_seq = seq;
        self.lru.insert((now, seq), url.to_string());
        true
    }

    fn pop_oldest(&mut self, window: &mut Window) -> bool {
        let Some((_, url)) = self.lru.pop_first() else { return false };
        if let Some(meta) = self.index.remove(&url) {
            self.bytes = self.bytes.saturating_sub(meta.size);
            self.changed = true;
            if self.files { let _ = files::remove(window, &entry_file(meta.id)); }
        }
        true
    }

    fn refused(&mut self, e: files::Error) {
        self.files = false;
        sex_std::record(&format!("[prism.cache] files=0 reason={}", String::from_utf8_lossy(files::message(e))));
    }

    fn load(&mut self, window: &mut Window) {
        if self.loaded { return; }
        self.loaded = true;
        let Ok(size) = files::size(window, INDEX) else { return };
        if size == 0 || size as usize > MAX_INDEX { return; }
        let mut bytes = vec![0u8; size as usize];
        if files::read(window, INDEX, &mut bytes).ok() != Some(size as usize) { return; }
        for line in String::from_utf8_lossy(&bytes).lines() {
            let f: Vec<&str> = line.splitn(8, '\t').collect();
            if f.len() != 8 { continue; }
            let n = |i: usize| f[i].parse::<u64>().ok();
            let (Some(id), Some(size), Some(stored), Some(fresh_for), Some(used)) = (n(0), n(1), n(2), n(3), n(4)) else { continue };
            self.next_id = self.next_id.max(id + 1);
            self.insert_meta(f[7].to_string(), Meta { id, size, stored, fresh_for, used, lru_seq: 0, etag: f[5].to_string(), modified: f[6].to_string() });
        }
        sex_std::record(&format!("[prism.cache] entries={} bytes={}", self.index.len(), self.bytes));
    }

    fn drop_entry(&mut self, window: &mut Window, url: &str) {
        if let Some(meta) = self.index.remove(url) {
            self.lru.remove(&(meta.used, meta.lru_seq));
            self.bytes = self.bytes.saturating_sub(meta.size);
            self.changed = true;
            if self.files { let _ = files::remove(window, &entry_file(meta.id)); }
        }
    }

    fn read(&mut self, window: &mut Window, url: &str) -> Option<(String, Vec<u8>)> {
        let meta = self.index.get(url)?;
        let mut bytes = vec![0u8; meta.size as usize];
        let whole = files::read(window, &entry_file(meta.id), &mut bytes).ok() == Some(bytes.len());
        let found = if whole { split(bytes) } else { None };
        if found.is_none() { self.drop_entry(window, url); }
        found
    }

    pub fn lookup(&mut self, window: &mut Window, url: &str, now: u64) -> Look {
        if !self.files { return Look::Miss; }
        self.load(window);
        if !self.touch(url, now) { return Look::Miss; }
        let Some(meta) = self.index.get(url) else { return Look::Miss };
        // A clock set back leaves `stored` ahead of now: such an entry is asked about again.
        if now >= meta.stored && now - meta.stored < meta.fresh_for {
            return match self.read(window, url) {
                Some((lines, body)) => { self.hits += 1; Look::Fresh(lines, body) }
                None => Look::Miss,
            };
        }
        if meta.etag.is_empty() && meta.modified.is_empty() { self.drop_entry(window, url); return Look::Miss; }
        Look::Stale(meta.etag.clone(), meta.modified.clone())
    }

    /// The server said "not modified": what is kept is good again, under the freshness
    /// the 304 states (or the old one when it states none).
    pub fn renewed(&mut self, window: &mut Window, url: &str, headers: &[(String, String)], now: u64, date: fn(&str) -> Option<u64>) -> Option<(String, Vec<u8>)> {
        let found = self.read(window, url)?;
        let (old_etag, old_modified) = {
            let meta = self.index.get(url)?;
            (meta.etag.clone(), meta.modified.clone())
        };
        let mut merged: Vec<(String, String)> = headers.to_vec();
        if !merged.iter().any(|(k, _)| k.eq_ignore_ascii_case("etag")) && !old_etag.is_empty() { merged.push(("etag".into(), old_etag)); }
        if !merged.iter().any(|(k, _)| k.eq_ignore_ascii_case("last-modified")) && !old_modified.is_empty() { merged.push(("last-modified".into(), old_modified)); }
        match plan(200, &merged, now, date) {
            Some(p) => {
                if let Some(meta) = self.index.get_mut(url) {
                    meta.stored = now;
                    meta.fresh_for = p.fresh_for;
                    meta.etag = p.etag;
                    meta.modified = p.modified;
                }
                self.touch(url, now);
                self.changed = true;
                self.renewed += 1;
            }
            None => self.drop_entry(window, url),
        }
        Some(found)
    }

    pub fn store(&mut self, window: &mut Window, url: &str, plan: &Plan, lines: &str, body: &[u8], now: u64) {
        if !self.files || body.len() > MAX_ENTRY || url.contains(['\t', '\n']) || lines.contains("\n\n") { return; }
        self.load(window);
        if self.next_id == 1 && self.index.is_empty() { let _ = files::mkdir(window, DIR); let _ = files::mkdir(window, CACHE_DIR); }
        self.drop_entry(window, url);
        let mut bytes = Vec::with_capacity(lines.len() + 1 + body.len());
        bytes.extend_from_slice(lines.as_bytes());
        if !lines.ends_with('\n') { bytes.push(b'\n'); }
        bytes.push(b'\n');
        bytes.extend_from_slice(body);
        // Room first: the entries longest unused go, in O(log N) per eviction.
        while self.index.len() >= MAX_ENTRIES || self.bytes + bytes.len() as u64 > MAX_BYTES {
            if !self.pop_oldest(window) { break; }
        }
        let id = self.next_id;
        self.next_id += 1;
        if let Err(e) = files::write(window, &entry_file(id), &bytes) { self.refused(e); return; }
        let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
        self.insert_meta(url.to_string(), Meta { id, size: bytes.len() as u64, stored: now, fresh_for: plan.fresh_for, used: now, lru_seq: 0, etag: clean(&plan.etag), modified: clean(&plan.modified) });
        self.changed = true;
        self.kept += 1;
    }

    /// Writes the index when it changed: at most every few seconds, and when `now` is
    /// None (the program is ending).
    pub fn save(&mut self, window: &mut Window, now: Option<u64>) {
        if !self.changed || !self.files { return; }
        if let Some(now) = now { if now < self.saved_at + 5 { return; } self.saved_at = now; }
        self.changed = false;
        let mut text = String::new();
        for (url, m) in &self.index {
            text.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", m.id, m.size, m.stored, m.fresh_for, m.used, m.etag, m.modified, url));
        }
        if text.len() > MAX_INDEX { return; }
        if let Err(e) = files::write(window, INDEX, text.as_bytes()) { self.refused(e); }
    }
}
