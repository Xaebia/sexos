// SPDX-License-Identifier: GPL-3.0-only
//! Cookies (RFC 6265): kept per window by the browser, sent back to the site that set
//! them. `HttpOnly` cookies never reach page scripts; `Secure` ones only travel over
//! TLS. Sizes and counts are capped so a site can't fill the program's memory.

use crate::{parse_http_date, Url};
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

const MAX_COOKIES: usize = 3000;
const MAX_PER_DOMAIN: usize = 180;
const MAX_BYTES: usize = 4096;
const NONE: usize = usize::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cookie {
    pub name: String,
    pub value: String,
    /// Lowercase, without a leading dot.
    pub domain: String,
    /// Sent only to exactly `domain` (no `Domain` attribute was given).
    pub host_only: bool,
    pub path: String,
    pub secure: bool,
    pub http_only: bool,
    /// Seconds since 1970; `None` lasts for the session.
    pub expires: Option<u64>,
    created: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    cookie: Cookie,
    /// Intrusive doubly-linked list links for global FIFO/LRU eviction order (head = oldest, tail = newest).
    prev: usize,
    next: usize,
    /// Intrusive doubly-linked list links for per-domain FIFO/LRU eviction order.
    dom_prev: usize,
    dom_next: usize,
    /// Position in `Bucket::index` for O(1) swap-remove.
    dom_vec_pos: usize,
    /// Monotonic generation stamp for lazy expiry-heap invalidation.
    stamp: u64,
}

#[derive(Clone, Debug)]
enum Slot {
    Occupied(Entry),
    Vacant { next_free: usize },
}

#[derive(Clone, Debug)]
struct Bucket {
    head: usize,
    tail: usize,
    len: usize,
    /// Count of cookies in this bucket with `!host_only` (domain-wide cookies reachable by subdomains).
    domain_wide: usize,
    /// Contiguous `(key_hash, slot_idx)` index for cache-friendly lookup and O(1) swap-remove.
    index: Vec<(u64, usize)>,
}

impl Bucket {
    fn new() -> Self {
        Bucket {
            head: NONE,
            tail: NONE,
            len: 0,
            domain_wide: 0,
            index: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Jar {
    slots: Vec<Slot>,
    free_head: usize,
    head: usize,
    tail: usize,
    len: usize,
    by_domain: BTreeMap<String, Bucket>,
    /// Min-heap of `(expires, slot_idx, stamp)` for O(1) no-expiry check and O(k log N) expiry purge.
    exp_heap: Vec<(u64, usize, u64)>,
    serial: u64,
    stamp: u64,
    /// Every store, replacement or removal adds one.
    edits: u64,
}

impl Default for Jar {
    fn default() -> Self {
        Self::new()
    }
}

struct JarIter<'a> {
    slots: &'a [Slot],
    cur: usize,
    remaining: usize,
}

impl<'a> Iterator for JarIter<'a> {
    type Item = &'a Cookie;

    fn next(&mut self) -> Option<Self::Item> {
        while self.cur != NONE {
            let idx = self.cur;
            match self.slots.get(idx) {
                Some(Slot::Occupied(e)) => {
                    self.cur = e.next;
                    self.remaining = self.remaining.saturating_sub(1);
                    return Some(&e.cookie);
                }
                _ => {
                    self.cur = NONE;
                    return None;
                }
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for JarIter<'_> {}

#[inline]
fn key_hash(name: &str, path: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn heap_push(heap: &mut Vec<(u64, usize, u64)>, item: (u64, usize, u64)) {
    let mut i = heap.len();
    heap.push(item);
    while i > 0 {
        let p = (i - 1) >> 1;
        if heap[p].0 <= heap[i].0 {
            break;
        }
        heap.swap(p, i);
        i = p;
    }
}

fn heap_sift_down(heap: &mut [(u64, usize, u64)], mut i: usize) {
    let len = heap.len();
    loop {
        let l = (i << 1) + 1;
        if l >= len {
            break;
        }
        let r = l + 1;
        let smallest = if r < len && heap[r].0 < heap[l].0 { r } else { l };
        if heap[i].0 <= heap[smallest].0 {
            break;
        }
        heap.swap(i, smallest);
        i = smallest;
    }
}

fn heap_pop(heap: &mut Vec<(u64, usize, u64)>) -> Option<(u64, usize, u64)> {
    if heap.is_empty() {
        return None;
    }
    let top = heap.swap_remove(0);
    if !heap.is_empty() {
        heap_sift_down(heap, 0);
    }
    Some(top)
}

fn is_ip(host: &str) -> bool {
    host.bytes().all(|b| b.is_ascii_digit() || b == b'.') || host.contains(':')
}

fn domain_match(host: &str, domain: &str) -> bool {
    host == domain
        || (!is_ip(host)
            && host.len() > domain.len()
            && host.ends_with(domain)
            && host.as_bytes()[host.len() - domain.len() - 1] == b'.')
}

fn path_match(request: &str, cookie: &str) -> bool {
    request == cookie
        || (request.starts_with(cookie)
            && (cookie.ends_with('/') || request.as_bytes().get(cookie.len()) == Some(&b'/')))
}

fn default_path(url: &Url) -> String {
    let p = url.path();
    match p.rfind('/') {
        Some(0) | None => String::from("/"),
        Some(i) => String::from(&p[..i]),
    }
}

/// Visits every domain key that could hold cookies reaching `host`:
/// `(host, true)` first, then each dot-suffix `(suffix, false)` when `!is_ip(host)`.
#[inline]
fn for_each_host_domain(host: &str, mut f: impl FnMut(&str, bool)) {
    f(host, true);
    if !is_ip(host) {
        let bytes = host.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'.' {
                let suffix = &host[i + 1..];
                if !suffix.is_empty() {
                    f(suffix, false);
                }
            }
            i += 1;
        }
    }
}

impl Jar {
    pub const fn new() -> Self {
        Jar {
            slots: Vec::new(),
            free_head: NONE,
            head: NONE,
            tail: NONE,
            len: 0,
            by_domain: BTreeMap::new(),
            exp_heap: Vec::new(),
            serial: 0,
            stamp: 0,
            edits: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = &Cookie> {
        JarIter {
            slots: &self.slots,
            cur: self.head,
            remaining: self.len,
        }
    }

    /// Cookies cleared for this host, including parent-domain cookies.
    pub fn count_site(&self, host: &str) -> usize {
        let mut count = 0usize;
        for_each_host_domain(host, |dom, exact| {
            if let Some(bucket) = self.by_domain.get(dom) {
                count += if exact { bucket.len } else { bucket.domain_wide };
            }
        });
        count
    }

    /// Takes one `Set-Cookie` header from a reply for `url`.
    pub fn store(&mut self, url: &Url, header: &str, now: u64) {
        self.set(url, header, now, true);
    }

    /// Takes a `document.cookie = ...` assignment from a page at `url`.
    pub fn store_from_script(&mut self, url: &Url, text: &str, now: u64) {
        self.set(url, text, now, false);
    }

    /// Grows with every change to the jar: the browser saves it when this moved.
    pub fn changes(&self) -> u64 {
        self.edits
    }

    /// The cookies that outlast the session (those with an expiry), one per line,
    /// for the browser to keep in Files. Session cookies are not saved.
    pub fn save(&self, now: u64) -> String {
        let mut out = String::new();
        for c in self.iter() {
            let Some(e) = c.expires.filter(|e| *e > now) else { continue };
            out.push_str(&alloc::format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                c.name,
                c.value,
                c.domain,
                c.host_only as u8,
                c.path,
                c.secure as u8,
                c.http_only as u8,
                e
            ));
        }
        out
    }

    /// Reads back what [`save`](Self::save) wrote, dropping expired or malformed lines.
    pub fn load(text: &str, now: u64) -> Jar {
        let mut jar = Jar::new();
        for line in text.lines() {
            let mut it = line.split('\t');
            let (
                Some(name),
                Some(value),
                Some(domain),
                Some(host_only),
                Some(path),
                Some(secure),
                Some(http_only),
                Some(expires),
                None,
            ) = (
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
                it.next(),
            )
            else {
                continue;
            };
            let Ok(e) = expires.parse::<u64>() else { continue };
            if e <= now || domain.is_empty() || !path.starts_with('/') || name.len() + value.len() > MAX_BYTES {
                continue;
            }
            if name.bytes().chain(value.bytes()).any(|b| b < 0x20 || b == 0x7f) {
                continue;
            }
            jar.serial += 1;
            jar.insert_slot(Cookie {
                name: name.to_string(),
                value: value.to_string(),
                domain: domain.to_ascii_lowercase(),
                host_only: host_only == "1",
                path: path.to_string(),
                secure: secure == "1",
                http_only: http_only == "1",
                expires: Some(e),
                created: jar.serial,
            });
            if jar.len >= MAX_COOKIES {
                break;
            }
        }
        jar
    }

    /// Forgets the cookies of `host` and of the domains above it (clearing a site's data).
    pub fn clear_site(&mut self, host: &str) {
        let mut to_remove: Vec<usize> = Vec::new();
        for_each_host_domain(host, |dom, exact| {
            let Some(bucket) = self.by_domain.get(dom) else { return };
            if !exact && bucket.domain_wide == 0 {
                return;
            }
            for &(_, idx) in &bucket.index {
                if exact {
                    to_remove.push(idx);
                } else if let Some(Slot::Occupied(e)) = self.slots.get(idx) {
                    if !e.cookie.host_only {
                        to_remove.push(idx);
                    }
                }
            }
        });
        if to_remove.is_empty() {
            return;
        }
        for idx in to_remove {
            self.remove_slot(idx);
        }
        if self.len == 0 {
            self.slots.clear();
            self.free_head = NONE;
            self.exp_heap.clear();
        }
        self.edits += 1;
    }

    fn insert_slot(&mut self, cookie: Cookie) {
        let kh = key_hash(&cookie.name, &cookie.path);
        let host_only = cookie.host_only;
        let exp_opt = cookie.expires;
        self.stamp = self.stamp.wrapping_add(1);
        let stamp = self.stamp;

        let idx = if self.free_head != NONE {
            let free_idx = self.free_head;
            match self.slots.get(free_idx) {
                Some(&Slot::Vacant { next_free }) => {
                    self.free_head = next_free;
                    free_idx
                }
                _ => {
                    self.free_head = NONE;
                    self.slots.len()
                }
            }
        } else {
            self.slots.len()
        };

        let prev = self.tail;
        let (dom_prev, dom_vec_pos) = {
            let bucket = match self.by_domain.get_mut(&cookie.domain) {
                Some(b) => b,
                None => self.by_domain.entry(cookie.domain.clone()).or_insert_with(Bucket::new),
            };
            let dp = bucket.tail;
            let pos = bucket.index.len();
            bucket.index.push((kh, idx));
            bucket.len += 1;
            if !host_only {
                bucket.domain_wide += 1;
            }
            if dp == NONE {
                bucket.head = idx;
            }
            bucket.tail = idx;
            (dp, pos)
        };

        let entry = Slot::Occupied(Entry {
            cookie,
            prev,
            next: NONE,
            dom_prev,
            dom_next: NONE,
            dom_vec_pos,
            stamp,
        });

        if idx < self.slots.len() {
            self.slots[idx] = entry;
        } else {
            self.slots.push(entry);
        }

        if prev != NONE {
            if let Some(Slot::Occupied(p)) = self.slots.get_mut(prev) {
                p.next = idx;
            }
        } else {
            self.head = idx;
        }
        self.tail = idx;

        if dom_prev != NONE {
            if let Some(Slot::Occupied(dp)) = self.slots.get_mut(dom_prev) {
                dp.dom_next = idx;
            }
        }

        self.len += 1;

        if let Some(exp) = exp_opt {
            heap_push(&mut self.exp_heap, (exp, idx, stamp));
            if self.exp_heap.len() > MAX_COOKIES * 2 {
                self.compact_exp_heap();
            }
        }
    }

    fn remove_slot(&mut self, idx: usize) {
        let Some(slot_ref) = self.slots.get_mut(idx) else { return };
        if !matches!(slot_ref, Slot::Occupied(_)) {
            return;
        }
        let old = core::mem::replace(slot_ref, Slot::Vacant { next_free: self.free_head });
        let Slot::Occupied(entry) = old else { return };
        self.free_head = idx;
        self.len = self.len.saturating_sub(1);

        if entry.prev != NONE {
            if let Some(Slot::Occupied(p)) = self.slots.get_mut(entry.prev) {
                p.next = entry.next;
            }
        } else {
            self.head = entry.next;
        }
        if entry.next != NONE {
            if let Some(Slot::Occupied(n)) = self.slots.get_mut(entry.next) {
                n.prev = entry.prev;
            }
        } else {
            self.tail = entry.prev;
        }

        if entry.dom_prev != NONE {
            if let Some(Slot::Occupied(dp)) = self.slots.get_mut(entry.dom_prev) {
                dp.dom_next = entry.dom_next;
            }
        }
        if entry.dom_next != NONE {
            if let Some(Slot::Occupied(dn)) = self.slots.get_mut(entry.dom_next) {
                dn.dom_prev = entry.dom_prev;
            }
        }

        let mut moved_slot: Option<(usize, usize)> = None;
        let mut drop_bucket = false;
        if let Some(bucket) = self.by_domain.get_mut(&entry.cookie.domain) {
            if bucket.head == idx {
                bucket.head = entry.dom_next;
            }
            if bucket.tail == idx {
                bucket.tail = entry.dom_prev;
            }
            bucket.len = bucket.len.saturating_sub(1);
            if !entry.cookie.host_only {
                bucket.domain_wide = bucket.domain_wide.saturating_sub(1);
            }
            let pos = entry.dom_vec_pos;
            if pos < bucket.index.len() {
                bucket.index.swap_remove(pos);
                if let Some(&(_, swapped)) = bucket.index.get(pos) {
                    moved_slot = Some((swapped, pos));
                }
            }
            drop_bucket = bucket.len == 0;
        }
        if drop_bucket {
            self.by_domain.remove(&entry.cookie.domain);
        }
        if let Some((swapped, pos)) = moved_slot {
            if let Some(Slot::Occupied(e)) = self.slots.get_mut(swapped) {
                e.dom_vec_pos = pos;
            }
        }
    }

    fn compact_exp_heap(&mut self) {
        let slots = &self.slots;
        self.exp_heap.retain(|&(_, idx, stamp)| {
            matches!(slots.get(idx), Some(Slot::Occupied(e)) if e.stamp == stamp)
        });
        let len = self.exp_heap.len();
        for i in (0..len / 2).rev() {
            heap_sift_down(&mut self.exp_heap, i);
        }
    }

    fn purge_expired(&mut self, now: u64) {
        while let Some(&(exp, _, _)) = self.exp_heap.first() {
            if exp > now {
                break;
            }
            let Some((_, idx, stamp)) = heap_pop(&mut self.exp_heap) else { break };
            let live = matches!(self.slots.get(idx), Some(Slot::Occupied(e)) if e.stamp == stamp);
            if live {
                self.remove_slot(idx);
            }
        }
    }

    fn set(&mut self, url: &Url, header: &str, now: u64, from_http: bool) {
        if header.len() > MAX_BYTES {
            return;
        }
        let mut parts = header.split(';');
        let pair = parts.next().unwrap_or("");
        let (name, value) = match pair.find('=') {
            Some(i) => (pair[..i].trim(), pair[i + 1..].trim()),
            None => ("", pair.trim()),
        };
        if name.is_empty() && value.is_empty() {
            return;
        }
        if name.bytes().chain(value.bytes()).any(|b| b < 0x20 || b == 0x7f) {
            return;
        }
        let mut c = Cookie {
            name: name.to_string(),
            value: value.to_string(),
            domain: url.host.clone(),
            host_only: true,
            path: default_path(url),
            secure: false,
            http_only: false,
            expires: None,
            created: 0,
        };
        let mut max_age: Option<i64> = None;
        for attr in parts {
            let (k, v) = match attr.find('=') {
                Some(i) => (attr[..i].trim(), attr[i + 1..].trim()),
                None => (attr.trim(), ""),
            };
            if k.eq_ignore_ascii_case("expires") {
                if max_age.is_none() {
                    c.expires = parse_http_date(v).or(Some(0));
                }
            } else if k.eq_ignore_ascii_case("max-age") {
                if let Ok(n) = v.parse::<i64>() {
                    max_age = Some(n);
                    c.expires = Some(if n <= 0 { 0 } else { now.saturating_add(n as u64) });
                }
            } else if k.eq_ignore_ascii_case("domain") {
                let d = v.trim_start_matches('.').to_ascii_lowercase();
                if d.is_empty() {
                    continue;
                }
                // A cookie for someone else is refused.
                if !domain_match(&url.host, &d) {
                    return;
                }
                // So is one for a whole public suffix (com, co.uk, github.io), which
                // would reach every site under it; on that very host it stays host-only.
                if !d.contains('.') || psl::suffix_str(&d) == Some(d.as_str()) {
                    if d == url.host {
                        continue;
                    }
                    return;
                }
                c.domain = d;
                c.host_only = false;
            } else if k.eq_ignore_ascii_case("path") {
                if v.starts_with('/') {
                    c.path = v.to_string();
                }
            } else if k.eq_ignore_ascii_case("secure") {
                c.secure = true;
            } else if k.eq_ignore_ascii_case("httponly") {
                c.http_only = true;
            }
        }
        if c.http_only && !from_http {
            return;
        }
        // __Secure- and __Host- prefixes promise more; hold sites to them.
        if (c.name.starts_with("__Secure-") || c.name.starts_with("__Host-")) && (!c.secure || !url.secure) {
            return;
        }
        if c.name.starts_with("__Host-") && (!c.host_only || c.path != "/") {
            return;
        }
        if c.secure && !url.secure {
            return;
        }

        let kh = key_hash(&c.name, &c.path);
        let old = self.by_domain.get(&c.domain).and_then(|bucket| {
            bucket.index.iter().find_map(|&(h, idx)| {
                if h != kh {
                    return None;
                }
                match self.slots.get(idx) {
                    Some(Slot::Occupied(e)) if e.cookie.name == c.name && e.cookie.path == c.path => Some(idx),
                    _ => None,
                }
            })
        });

        self.edits += 1;
        if let Some(idx) = old {
            let (is_http_only, created) = match self.slots.get(idx) {
                Some(Slot::Occupied(e)) => (e.cookie.http_only, e.cookie.created),
                _ => return,
            };
            if is_http_only && !from_http {
                return;
            }
            c.created = created;
            self.remove_slot(idx);
        } else {
            self.serial += 1;
            c.created = self.serial;
        }
        if c.expires.is_some_and(|e| e <= now) {
            return;
        }
        self.insert_slot(c);
        self.trim(now);
    }

    fn trim(&mut self, now: u64) {
        self.purge_expired(now);
        loop {
            let oldest = match self.slots.get(self.tail) {
                Some(Slot::Occupied(e)) => match self.by_domain.get(&e.cookie.domain) {
                    Some(b) if b.len > MAX_PER_DOMAIN => b.head,
                    _ => NONE,
                },
                _ => NONE,
            };
            if oldest == NONE {
                break;
            }
            self.remove_slot(oldest);
        }
        while self.len > MAX_COOKIES {
            let oldest = self.head;
            if oldest == NONE {
                break;
            }
            self.remove_slot(oldest);
        }
    }

    fn matching(&self, url: &Url, now: u64, scripts: bool) -> Vec<&Cookie> {
        let path = url.path();
        let mut v: Vec<&Cookie> = Vec::new();
        for_each_host_domain(&url.host, |dom, exact| {
            let Some(bucket) = self.by_domain.get(dom) else { return };
            if !exact && bucket.domain_wide == 0 {
                return;
            }
            for &(_, idx) in &bucket.index {
                let Some(Slot::Occupied(e)) = self.slots.get(idx) else { continue };
                let c = &e.cookie;
                if (exact || !c.host_only)
                    && c.expires.map_or(true, |exp| exp > now)
                    && (!c.secure || url.secure)
                    && !(scripts && c.http_only)
                    && path_match(path, &c.path)
                {
                    v.push(c);
                }
            }
        });
        // Longer paths first, then older cookies first (`created` is unique, so total order).
        v.sort_unstable_by(|a, b| b.path.len().cmp(&a.path.len()).then(a.created.cmp(&b.created)));
        v
    }

    fn join(list: Vec<&Cookie>) -> String {
        if list.is_empty() {
            return String::new();
        }
        let cap: usize = list.iter().map(|c| c.name.len() + c.value.len() + 3).sum();
        let mut s = String::with_capacity(cap);
        for c in list {
            if !s.is_empty() {
                s.push_str("; ");
            }
            if !c.name.is_empty() {
                s.push_str(&c.name);
                s.push('=');
            }
            s.push_str(&c.value);
        }
        s
    }

    /// The `Cookie` header value for a request to `url`, or `None` when nothing applies.
    pub fn header(&self, url: &Url, now: u64) -> Option<String> {
        let s = Self::join(self.matching(url, now, false));
        (!s.is_empty()).then_some(s)
    }

    /// What `document.cookie` reads on a page at `url`.
    pub fn script_view(&self, url: &Url, now: u64) -> String {
        Self::join(self.matching(url, now, true))
    }
}
