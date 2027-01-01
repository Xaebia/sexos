// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive differential parity and `--release` BEFORE->AFTER benchmarks for `sex-shields`.
//!
//! `mod baseline` is the verbatim `origin/master` implementation of `crates/sex-shields/src/lib.rs`
//! (adapted only for inline module inclusion in an integration test) so every parity check and
//! benchmark compares BEFORE vs AFTER directly in a single pass.

use core::hint::black_box;
use sex_shields::{Engine, Kind, Request, Verdict, STARTER_LIST};
use std::time::Instant;

#[allow(dead_code)]
mod baseline {
    // SPDX-License-Identifier: GPL-3.0-only



    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    /// What a request is for, as filter options name it (`$script`, `$image`...).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u16)]
    pub enum Kind {
        /// The page itself (a tab's main load). Never blocked; `@@...$document` exceptions
        /// turn Shields off for the page.
        Document = 1,
        Subdocument = 1 << 1,
        Script = 1 << 2,
        Stylesheet = 1 << 3,
        Image = 1 << 4,
        Font = 1 << 5,
        Media = 1 << 6,
        Xhr = 1 << 7,
        WebSocket = 1 << 8,
        Ping = 1 << 9,
        Object = 1 << 10,
        Other = 1 << 11,
    }

    const ALL_BUT_DOCUMENT: u16 = 0x0ffe;

    impl Kind {
        /// A guess from the address alone, for a request whose purpose the caller doesn't
        /// know: its file extension, else [`Kind::Other`].
        pub fn guess(url: &str) -> Kind {
            let path = url.split(['?', '#']).next().unwrap_or(url);
            let last = path.rsplit('/').next().unwrap_or("");
            let ext = match last.rfind('.') { Some(i) => &last[i + 1..], None => return Kind::Other };
            let mut low = [0u8; 8];
            if ext.len() > low.len() { return Kind::Other; }
            for (d, s) in low.iter_mut().zip(ext.bytes()) { *d = s.to_ascii_lowercase(); }
            match &low[..ext.len()] {
                b"js" | b"mjs" => Kind::Script,
                b"css" => Kind::Stylesheet,
                b"png" | b"jpg" | b"jpeg" | b"gif" | b"webp" | b"svg" | b"ico" | b"avif" | b"bmp" => Kind::Image,
                b"woff" | b"woff2" | b"ttf" | b"otf" | b"eot" => Kind::Font,
                b"mp4" | b"webm" | b"mp3" | b"ogg" | b"m4a" | b"m3u8" | b"ts" | b"m4s" | b"wav" | b"flac" | b"opus" => Kind::Media,
                b"html" | b"htm" => Kind::Subdocument,
                _ => Kind::Other,
            }
        }

        pub fn name(self) -> &'static str {
            match self {
                Kind::Document => "document", Kind::Subdocument => "subdocument", Kind::Script => "script",
                Kind::Stylesheet => "stylesheet", Kind::Image => "image", Kind::Font => "font", Kind::Media => "media",
                Kind::Xhr => "xmlhttprequest", Kind::WebSocket => "websocket", Kind::Ping => "ping",
                Kind::Object => "object", Kind::Other => "other",
            }
        }
    }

    /// A request to judge: where it goes, the page asking, and what for.
    #[derive(Clone, Copy, Debug)]
    pub struct Request<'a> {
        pub url: &'a str,
        /// The address of the page (or frame) making the request.
        pub page: &'a str,
        pub kind: Kind,
    }

    /// The answer for one request.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Verdict {
        /// No filter matched.
        Pass,
        /// A blocking filter matched; the text is that filter as written in its list.
        Block(u32),
        /// A blocking filter matched but an `@@` exception let it through.
        Excepted(u32),
    }

    impl Verdict {
        pub fn blocked(self) -> bool { matches!(self, Verdict::Block(_)) }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MatchMode {
        /// `||domain.tld^` (case-insensitive host suffix match, `pattern` omits trailing `^`).
        PureDomain,
        /// Unanchored literal substring (case-insensitive, no `*` or `^`).
        PureSubstr,
        /// General ABP wildcard/anchor glob.
        Glob,
    }

    /// One network filter.
    struct Net {
        /// Pattern bytes, lower-case unless `match_case`. `*` any run, `^` a separator.
        /// When `mode == MatchMode::PureDomain`, holds the bare domain bytes (without trailing `^`).
        pattern: Vec<u8>,
        mode: MatchMode,
        host_anchor: bool,
        start_anchor: bool,
        end_anchor: bool,
        match_case: bool,
        exception: bool,
        important: bool,
        dead: bool,
        kinds: u16,
        /// `Some(true)`: third-party requests only; `Some(false)`: first-party only.
        third: Option<bool>,
        domains: Domains,
        /// `$to=`: the request's own host must be (or not be) one of these.
        to: Domains,
        /// Exceptions only: `$document`, `$elemhide`, `$generichide`.
        document: bool,
        elemhide: bool,
        generichide: bool,
        /// Where the filter text is kept, for [`Engine::filter_text`].
        text: u32,
    }

    /// A `domain=`/cosmetic domain list: the filter applies on these sites and not those.
    #[derive(Default)]
    struct Domains { on: Vec<String>, off: Vec<String> }

    impl Domains {
        fn parse(list: &str, sep: char) -> Domains {
            let mut d = Domains::default();
            for e in list.split(sep).map(str::trim).filter(|e| !e.is_empty()) {
                match e.strip_prefix('~') {
                    Some(n) if !n.is_empty() => d.off.push(n.to_ascii_lowercase()),
                    None => d.on.push(e.to_ascii_lowercase()),
                    _ => {}
                }
            }
            d
        }
        #[inline]
        fn is_empty(&self) -> bool { self.on.is_empty() && self.off.is_empty() }
        /// Whether a page on `host` is covered.
        fn applies(&self, host: &str) -> bool {
            if self.off.iter().any(|d| domain_matches(host, d)) { return false; }
            self.on.is_empty() || self.on.iter().any(|d| domain_matches(host, d))
        }
    }

    /// `host` is `d` or below it; `d` ending in `.*` is any public suffix (`google.*`).
    fn domain_matches(host: &str, d: &str) -> bool {
        if d.is_empty() || host.is_empty() { return false; }
        if let Some(base) = d.strip_suffix(".*") {
            if base.is_empty() { return false; }
            let Some(suffix) = psl::suffix_str(host) else { return false };
            let Some(rest) = host.strip_suffix(suffix).and_then(|r| r.strip_suffix('.')) else { return false };
            return rest == base || rest.len() > base.len() && rest.ends_with(base) && rest.as_bytes()[rest.len() - base.len() - 1] == b'.';
        }
        host == d || host.len() > d.len() && host.ends_with(d) && host.as_bytes()[host.len() - d.len() - 1] == b'.'
    }

    /// High bit in `Slot::val` / `StrEntry::val` indicates `val & !MULTI_BIT` indexes `overflow`.
    const MULTI_BIT: u32 = 0x8000_0000;

    /// Hard ingestion bounds so hostile filter lists cannot trigger OOM or `u32` truncation.
    const MAX_FILTER_LINE_BYTES: usize = 16 * 1024;
    const MAX_NETWORK_RULES: usize = 1_000_000;
    const MAX_COSMETIC_RULES: usize = 1_000_000;
    const MAX_TEXT_ARENA_BYTES: usize = 64 * 1024 * 1024;
    /// Duality cap: every `*`-free segment must have `<= DUAL_K` `^` wildcards OR `<= DUAL_K`
    /// literal separator bytes, guaranteeing provable O(DUAL_K * (|s| + |seg|)) matching.
    const DUAL_K: usize = 16;

    /// Returns `true` if any `*`-separated segment in `pattern` has both `> DUAL_K` `^`
    /// wildcards and `> DUAL_K` literal separator bytes (including UTF-8 bytes >= 0x80).
    fn exceeds_caret_lit_sep_duality(pattern: &[u8]) -> bool {
        for seg in pattern.split(|&b| b == b'*') {
            let (mut n_carets, mut n_lit_seps) = (0usize, 0usize);
            for &b in seg {
                if b == b'^' {
                    n_carets += 1;
                } else if separator(b) {
                    n_lit_seps += 1;
                }
                if n_carets > DUAL_K && n_lit_seps > DUAL_K {
                    return true;
                }
            }
        }
        false
    }

    /// Byte span inside a contiguous `String` arena.
    #[derive(Clone, Copy, Default)]
    struct Span {
        start: u32,
        len: u32,
    }

    impl Span {
        #[inline(always)]
        fn slice<'a>(self, arena: &'a str) -> &'a str {
            let s = self.start as usize;
            &arena[s..s + self.len as usize]
        }
    }

    #[inline]
    fn push_span(arena: &mut String, text: &str) -> Option<Span> {
        let start = u32::try_from(arena.len()).ok()?;
        let len = u32::try_from(text.len()).ok()?;
        start.checked_add(len)?;
        arena.push_str(text);
        Some(Span { start, len })
    }

    #[inline]
    fn hash_exact(bytes: &[u8]) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for &c in bytes {
            h = (h ^ c as u32).wrapping_mul(0x0100_0193);
        }
        finalize_hash(h)
    }

    #[derive(Clone, Copy, Default)]
    struct SetSlot {
        hash: u32,
        span: Span,
    }

    /// Flat open-addressed exact-match string set backed by a contiguous arena (`no_std`).
    #[derive(Default)]
    struct FlatStrSet {
        arena: String,
        slots: Vec<SetSlot>,
        len: usize,
    }

    impl FlatStrSet {
        #[inline]
        fn is_empty(&self) -> bool { self.len == 0 }

        fn insert(&mut self, s: &str) -> bool {
            if self.slots.is_empty() {
                self.slots = vec![SetSlot::default(); 32];
            } else if (self.len + 1) * 2 > self.slots.len() {
                self.grow();
            }
            let h = hash_exact(s.as_bytes());
            let mask = self.slots.len() - 1;
            let mut idx = (h as usize) & mask;
            loop {
                let slot = self.slots[idx];
                if slot.hash == 0 {
                    let Some(span) = push_span(&mut self.arena, s) else { return false };
                    self.slots[idx] = SetSlot { hash: h, span };
                    self.len += 1;
                    return true;
                }
                if slot.hash == h && slot.span.slice(&self.arena) == s {
                    return false;
                }
                idx = (idx + 1) & mask;
            }
        }

        fn grow(&mut self) {
            let new_cap = self.slots.len() * 2;
            let mut new_slots = vec![SetSlot::default(); new_cap];
            let mask = new_cap - 1;
            for &slot in &self.slots {
                if slot.hash == 0 { continue; }
                let mut idx = (slot.hash as usize) & mask;
                while new_slots[idx].hash != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = slot;
            }
            self.slots = new_slots;
        }

        #[inline]
        fn contains(&self, s: &str) -> bool {
            if self.len == 0 { return false; }
            let h = hash_exact(s.as_bytes());
            let mask = self.slots.len() - 1;
            let mut idx = (h as usize) & mask;
            loop {
                let slot = self.slots[idx];
                if slot.hash == 0 { return false; }
                if slot.hash == h && slot.span.slice(&self.arena) == s {
                    return true;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[derive(Clone, Copy)]
    struct StrEntry {
        key: Span,
        val: u32,
    }

    #[derive(Clone, Copy, Default)]
    struct StrBucket {
        hash: u32,
        entry: u32,
    }

    /// Flat open-addressed string -> `u32` multi-map with dense sequential iteration.
    /// Single-value keys store their ID inline without an overflow `Vec`.
    #[derive(Default)]
    struct StrIdMap {
        keys: String,
        entries: Vec<StrEntry>,
        buckets: Vec<StrBucket>,
        overflow: Vec<Vec<u32>>,
    }

    impl StrIdMap {
        #[inline]
        fn is_empty(&self) -> bool { self.entries.is_empty() }

        fn insert(&mut self, key: &str, id: u32) {
            if id & MULTI_BIT != 0 { return; }
            if self.buckets.is_empty() {
                self.buckets = vec![StrBucket::default(); 64];
            } else if (self.entries.len() + 1) * 2 > self.buckets.len() {
                self.grow();
            }
            let h = hash_exact(key.as_bytes());
            let mask = self.buckets.len() - 1;
            let mut idx = (h as usize) & mask;
            loop {
                let b = self.buckets[idx];
                if b.hash == 0 {
                    let Some(span) = push_span(&mut self.keys, key) else { return };
                    let Some(entry_idx) = u32::try_from(self.entries.len()).ok() else { return };
                    self.entries.push(StrEntry { key: span, val: id });
                    self.buckets[idx] = StrBucket { hash: h, entry: entry_idx };
                    return;
                }
                if b.hash == h {
                    let e = &mut self.entries[b.entry as usize];
                    if e.key.slice(&self.keys) == key {
                        if e.val & MULTI_BIT == 0 {
                            if e.val == id { return; }
                            let Ok(oidx) = u32::try_from(self.overflow.len()) else { return };
                            if oidx & MULTI_BIT != 0 { return; }
                            self.overflow.push(vec![e.val, id]);
                            e.val = MULTI_BIT | oidx;
                        } else {
                            let list = &mut self.overflow[(e.val & !MULTI_BIT) as usize];
                            if list.last() != Some(&id) { list.push(id); }
                        }
                        return;
                    }
                }
                idx = (idx + 1) & mask;
            }
        }

        fn grow(&mut self) {
            let new_cap = self.buckets.len() * 2;
            let mut new_buckets = vec![StrBucket::default(); new_cap];
            let mask = new_cap - 1;
            for &b in &self.buckets {
                if b.hash == 0 { continue; }
                let mut idx = (b.hash as usize) & mask;
                while new_buckets[idx].hash != 0 {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = b;
            }
            self.buckets = new_buckets;
        }

        #[inline(always)]
        fn entry_ids<'a>(&'a self, e: &'a StrEntry) -> &'a [u32] {
            if e.val & MULTI_BIT == 0 {
                core::slice::from_ref(&e.val)
            } else {
                &self.overflow[(e.val & !MULTI_BIT) as usize]
            }
        }

        #[inline]
        fn get(&self, key: &str) -> &[u32] {
            if self.entries.is_empty() { return &[]; }
            let h = hash_exact(key.as_bytes());
            let mask = self.buckets.len() - 1;
            let mut idx = (h as usize) & mask;
            loop {
                let b = self.buckets[idx];
                if b.hash == 0 { return &[]; }
                if b.hash == h {
                    let e = &self.entries[b.entry as usize];
                    if e.key.slice(&self.keys) == key {
                        return self.entry_ids(e);
                    }
                }
                idx = (idx + 1) & mask;
            }
        }

        #[inline]
        fn for_each_entry<'a>(&'a self, mut f: impl FnMut(&'a str, &'a [u32])) {
            for e in &self.entries {
                f(e.key.slice(&self.keys), self.entry_ids(e));
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Slot {
        key: u32,
        val: u32,
    }

    /// Flat open-addressed hash table mapping non-zero token hashes to rule IDs.
    /// Single-rule tokens are stored inline in `Slot::val` with zero per-bucket allocation;
    /// multi-rule buckets spill into `overflow`.
    #[derive(Default)]
    struct TokenMap {
        slots: Vec<Slot>,
        len: usize,
        overflow: Vec<Vec<u32>>,
    }

    impl TokenMap {
        fn is_empty(&self) -> bool { self.len == 0 }

        #[inline]
        fn bucket_len(&self, key: u32) -> usize {
            if self.slots.is_empty() { return 0; }
            let mask = self.slots.len() - 1;
            let mut idx = (key as usize) & mask;
            loop {
                let s = self.slots[idx];
                if s.key == 0 { return 0; }
                if s.key == key {
                    return if s.val & MULTI_BIT == 0 {
                        1
                    } else {
                        self.overflow[(s.val & !MULTI_BIT) as usize].len()
                    };
                }
                idx = (idx + 1) & mask;
            }
        }

        fn insert(&mut self, key: u32, id: u32) {
            if id & MULTI_BIT != 0 { return; }
            if self.slots.is_empty() {
                self.slots = vec![Slot::default(); 64];
            } else if (self.len + 1) * 3 > self.slots.len() {
                self.grow();
            }
            let mask = self.slots.len() - 1;
            let mut idx = (key as usize) & mask;
            loop {
                let s = self.slots[idx];
                if s.key == 0 {
                    self.slots[idx] = Slot { key, val: id };
                    self.len += 1;
                    return;
                }
                if s.key == key {
                    if s.val & MULTI_BIT == 0 {
                        if s.val == id { return; }
                        let Ok(oidx) = u32::try_from(self.overflow.len()) else { return };
                        if oidx & MULTI_BIT != 0 { return; }
                        self.overflow.push(vec![s.val, id]);
                        self.slots[idx].val = MULTI_BIT | oidx;
                    } else {
                        let list = &mut self.overflow[(s.val & !MULTI_BIT) as usize];
                        if list.last() != Some(&id) { list.push(id); }
                    }
                    return;
                }
                idx = (idx + 1) & mask;
            }
        }

        fn grow(&mut self) {
            let new_cap = self.slots.len() * 2;
            let mut new_slots = vec![Slot::default(); new_cap];
            let mask = new_cap - 1;
            for &s in &self.slots {
                if s.key == 0 { continue; }
                let mut idx = (s.key as usize) & mask;
                while new_slots[idx].key != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = s;
            }
            self.slots = new_slots;
        }

        #[inline(always)]
        fn get(&self, key: u32) -> &[u32] {
            if self.slots.is_empty() { return &[]; }
            let mask = self.slots.len() - 1;
            let mut idx = (key as usize) & mask;
            loop {
                let s = self.slots[idx];
                if s.key == 0 { return &[]; }
                if s.key == key {
                    return if s.val & MULTI_BIT == 0 {
                        core::slice::from_ref(&self.slots[idx].val)
                    } else {
                        &self.overflow[(s.val & !MULTI_BIT) as usize]
                    };
                }
                idx = (idx + 1) & mask;
            }
        }

        fn retain_ids(&mut self, keep: impl Fn(u32) -> bool) {
            if self.len == 0 { return; }
            let old_slots = core::mem::take(&mut self.slots);
            let mut old_overflow = core::mem::take(&mut self.overflow);
            let cap = old_slots.len();
            self.slots = vec![Slot::default(); cap];
            self.len = 0;
            let mask = cap - 1;
            for s in old_slots {
                if s.key == 0 { continue; }
                let new_val = if s.val & MULTI_BIT == 0 {
                    if !keep(s.val) { continue; }
                    s.val
                } else {
                    let mut list = core::mem::take(&mut old_overflow[(s.val & !MULTI_BIT) as usize]);
                    list.retain(|&id| keep(id));
                    match list.len() {
                        0 => continue,
                        1 => list[0],
                        _ => {
                            let Ok(oidx) = u32::try_from(self.overflow.len()) else { continue };
                            if oidx & MULTI_BIT != 0 { continue; }
                            self.overflow.push(list);
                            MULTI_BIT | oidx
                        }
                    }
                };
                let mut idx = (s.key as usize) & mask;
                while self.slots[idx].key != 0 {
                    idx = (idx + 1) & mask;
                }
                self.slots[idx] = Slot { key: s.key, val: new_val };
                self.len += 1;
            }
        }

        fn for_each_id(&self, mut f: impl FnMut(u32)) {
            for &s in &self.slots {
                if s.key == 0 { continue; }
                if s.val & MULTI_BIT == 0 {
                    f(s.val);
                } else {
                    for &id in &self.overflow[(s.val & !MULTI_BIT) as usize] {
                        f(id);
                    }
                }
            }
        }
    }

    /// One element hiding rule that names its sites.
    struct Specific { domains: Domains, selector: Span, exception: bool }

    /// Filter counts, for a settings page.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Counts { pub network: usize, pub cosmetic: usize, pub skipped: usize }

    /// The filters of every list added, ready to answer.
    #[derive(Default)]
    pub struct Engine {
        nets: Vec<Net>,
        /// Network filters by the hash of their least-crowded whole token.
        index: TokenMap,
        /// Network filters with no usable token: tried on every request.
        untokened: Vec<u32>,
        /// `$document` / `$elemhide` / `$generichide` exception filters by token.
        doc_index: TokenMap,
        /// Untokened `$document` / `$elemhide` / `$generichide` exception filters.
        doc_untokened: Vec<u32>,
        has_doc_exceptions: bool,
        has_net_exceptions: bool,
        /// Filter texts, one string, for reporting which filter matched.
        texts: String,
        text_ends: Vec<u32>,
        /// Contiguous arena for all cosmetic selector strings (generic & specific).
        cosmetic_texts: String,
        /// Spans of keyed generic selectors referenced by `generic_by_class` / `generic_by_id`.
        generic_spans: Vec<Span>,
        /// Generic hiding selectors keyed by class name (without leading `.`).
        generic_by_class: StrIdMap,
        /// Generic hiding selectors keyed by id name (without leading `#`).
        generic_by_id: StrIdMap,
        /// Generic hiding selectors that need no particular class or id.
        generic_always: Vec<Span>,
        /// Generic selectors excepted everywhere (`#@#.x`), indexed for O(1) lookup.
        generic_off: FlatStrSet,
        /// Hiding rules naming sites, by each site named (`google.*` kept as written).
        specific: Vec<Specific>,
        specific_by_domain: StrIdMap,
        has_specific_entity: bool,
        /// Hiding rules naming only sites they don't apply on (`~a.com##.x`).
        specific_negated: Vec<u32>,
        counts: Counts,
        /// Newly added `$badfilter` targets awaiting application in [`Engine::apply_badfilters`].
        pending_badfilters: Vec<String>,
        /// Persistent set of all `$badfilter` targets already applied.
        applied_badfilters: FlatStrSet,
    }

    const SEPARATORS: &[&str] = &["##", "#@#", "#@?#", "#@$#", "#?#", "#$#", "#%#"];

    impl Engine {
        pub fn new() -> Engine { Engine::default() }

        /// Adds every filter of a list (text in Adblock Plus syntax, or a hosts file).
        pub fn add_list(&mut self, text: &str) {
            for line in text.lines() { self.add_filter(line); }
            self.apply_badfilters();
        }

        pub fn counts(&self) -> Counts { self.counts }

        /// Adds one filter line. Returns whether it is honoured.
        pub fn add_filter(&mut self, line: &str) -> bool {
            let line = line.trim();
            if line.is_empty() || line.starts_with('!') || line.starts_with('[') { return false; }
            if line.len() > MAX_FILTER_LINE_BYTES {
                self.counts.skipped += 1;
                return false;
            }
            // Hosts file lines: `0.0.0.0 tracker.example` or `127.0.0.1\ttracker.example`.
            if let Some(host) = line
                .strip_prefix("0.0.0.0")
                .or_else(|| line.strip_prefix("127.0.0.1"))
                .filter(|rest| rest.starts_with([' ', '\t']))
            {
                let host = host.split('#').next().unwrap_or("").trim();
                if host.is_empty()
                    || host == "."
                    || host == "localhost"
                    || host == "localhost.localdomain"
                    || host == "broadcasthost"
                    || host == "0.0.0.0"
                    || host == "127.0.0.1"
                    || host.contains(|c: char| {
                        c.is_whitespace()
                            || c.is_control()
                            || matches!(c, '*' | '^' | '|' | '$' | '/' | '\\' | '@' | '?' | '#' | ':')
                    })
                {
                    self.counts.skipped += 1;
                    return false;
                }
                let mut f = String::with_capacity(host.len() + 3);
                f.push_str("||");
                f.push_str(host);
                f.push('^');
                return self.add_filter(&f);
            }
            let ok = match cosmetic_split(line) {
                Some((domains, sep, body)) => self.add_cosmetic(domains, sep, body),
                None => self.add_network(line),
            };
            if !ok { self.counts.skipped += 1; }
            ok
        }

        fn keep_text(&mut self, text: &str) -> Option<u32> {
            let new_len = self.texts.len().checked_add(text.len())?;
            if new_len > MAX_TEXT_ARENA_BYTES { return None; }
            let end = u32::try_from(new_len).ok()?;
            let id = u32::try_from(self.text_ends.len()).ok()?;
            self.texts.push_str(text);
            self.text_ends.push(end);
            Some(id)
        }

        /// The text of the filter a [`Verdict`] names.
        pub fn filter_text(&self, id: u32) -> &str {
            let Some(net) = self.nets.get(id as usize) else { return "" };
            let i = net.text as usize;
            let Some(&end) = self.text_ends.get(i) else { return "" };
            let start = if i == 0 { 0 } else { self.text_ends[i - 1] as usize };
            self.texts.get(start..end as usize).unwrap_or("")
        }

        fn add_network(&mut self, line: &str) -> bool {
            let mut rest = line;
            let exception = if let Some(r) = rest.strip_prefix("@@") { rest = r; true } else { false };
            // Options follow the last `$`, unless the filter is a /regex/ that holds one.
            let (mut pattern, options) = match rest.rfind('$') {
                Some(i) if !(rest.starts_with('/') && rest[i..].contains('/')) => (&rest[..i], Some(&rest[i + 1..])),
                _ => (rest, None),
            };
            if pattern.len() > 1 && pattern.starts_with('/') && pattern.ends_with('/') { return false; }
            let mut f = Net {
                pattern: Vec::new(), mode: MatchMode::Glob, host_anchor: false, start_anchor: false,
                end_anchor: false, match_case: false, exception, important: false, dead: false,
                kinds: 0, third: None, domains: Domains::default(), to: Domains::default(),
                document: false, elemhide: false, generichide: false, text: 0,
            };
            let (mut on, mut off) = (0u16, 0u16);
            let mut badfilter = false;
            if let Some(options) = options {
                for opt in options.split(',') {
                    let opt = opt.trim();
                    let (neg, name) = match opt.strip_prefix('~') { Some(n) => (true, n), None => (false, opt) };
                    let (key, value) = match name.find('=') { Some(i) => (&name[..i], Some(&name[i + 1..])), None => (name, None) };
                    let kind = match key {
                        "script" => Some(Kind::Script as u16),
                        "image" => Some(Kind::Image as u16),
                        "stylesheet" | "css" => Some(Kind::Stylesheet as u16),
                        "object" | "object-subrequest" => Some(Kind::Object as u16),
                        "xmlhttprequest" | "xhr" => Some(Kind::Xhr as u16),
                        "subdocument" | "frame" => Some(Kind::Subdocument as u16),
                        "font" => Some(Kind::Font as u16),
                        "media" => Some(Kind::Media as u16),
                        "websocket" => Some(Kind::WebSocket as u16),
                        "ping" | "beacon" => Some(Kind::Ping as u16),
                        "other" => Some(Kind::Other as u16),
                        "document" | "doc" => Some(Kind::Document as u16),
                        "all" => Some(ALL_BUT_DOCUMENT | Kind::Document as u16),
                        _ => None,
                    };
                    if let Some(k) = kind {
                        if neg { off |= k } else { on |= k }
                        continue;
                    }
                    match (key, neg) {
                        ("third-party" | "3p", false) | ("first-party" | "1p", true) => f.third = Some(true),
                        ("third-party" | "3p", true) | ("first-party" | "1p", false) => f.third = Some(false),
                        ("domain" | "from", false) => {
                            let parsed = Domains::parse(value.unwrap_or(""), '|');
                            if parsed.is_empty() { return false; }
                            f.domains = parsed;
                        }
                        ("to", false) => {
                            let parsed = Domains::parse(value.unwrap_or(""), '|');
                            if parsed.is_empty() { return false; }
                            f.to = parsed;
                        }
                        ("match-case", false) => f.match_case = true,
                        ("important", false) => f.important = true,
                        ("elemhide" | "ehide", false) if exception => f.elemhide = true,
                        ("generichide" | "ghide", false) if exception => f.generichide = true,
                        // Pages can't open pop-ups here; a rule only about them is moot.
                        ("popup", false) => return false,
                        // A blocked request is blocked; there is no stand-in resource yet.
                        ("redirect", false) => {}
                        ("badfilter", false) => badfilter = true,
                        _ => return false,
                    }
                }
            }
            if badfilter {
                let mut target = String::from(&line[..line.len() - options.map_or(0, |o| o.len() + 1)]);
                let mut first_opt = true;
                for o in options.unwrap_or("").split(',').filter(|o| o.trim() != "badfilter") {
                    target.push(if first_opt { '$' } else { ',' });
                    first_opt = false;
                    target.push_str(o);
                }
                if !self.applied_badfilters.contains(&target) {
                    self.pending_badfilters.push(target);
                }
                return true;
            }
            f.kinds = if on != 0 { on & !off } else if off != 0 { (ALL_BUT_DOCUMENT | Kind::Document as u16) & !off & !(Kind::Document as u16) } else { ALL_BUT_DOCUMENT };
            if !exception { f.kinds &= !(Kind::Document as u16); }
            // A blocking filter for whole pages only: tabs are never blocked.
            if f.kinds == 0 { return false; }
            f.document = exception && (on & Kind::Document as u16) != 0 && (off & Kind::Document as u16) == 0;
            if f.elemhide || f.generichide {
                if on == 0 && off == 0 { f.kinds = Kind::Document as u16; } else { f.kinds |= Kind::Document as u16; }
            }
            if let Some(p) = pattern.strip_prefix("||") { f.host_anchor = true; pattern = p; }
            else if let Some(p) = pattern.strip_prefix('|') { f.start_anchor = true; pattern = p; }
            if let Some(p) = pattern.strip_suffix('|') { f.end_anchor = true; pattern = p; }
            let pattern = if f.host_anchor || f.start_anchor { pattern } else { pattern.trim_start_matches('*') };
            let pattern = if f.end_anchor { pattern } else { pattern.trim_end_matches('*') };
            if pattern.bytes().all(|b| b == b'*') && f.domains.is_empty() && f.to.is_empty() && f.third.is_none() && !(f.elemhide || f.generichide) { return false; }
            // Suppress rules already cancelled by a previously applied `$badfilter`.
            if !self.applied_badfilters.is_empty() && self.applied_badfilters.contains(line) {
                return true;
            }
            // Lowercase (unless match_case) and collapse consecutive `*` wildcards in one pass.
            f.pattern = Vec::with_capacity(pattern.len());
            let mut prev_star = false;
            for &b in pattern.as_bytes() {
                if b == b'*' {
                    if prev_star { continue; }
                    prev_star = true;
                    f.pattern.push(b'*');
                } else {
                    prev_star = false;
                    f.pattern.push(if f.match_case { b } else { b.to_ascii_lowercase() });
                }
            }
            if f.pattern.iter().any(|&b| b == b'^') && exceeds_caret_lit_sep_duality(&f.pattern) {
                return false;
            }
            let anchored_start = f.host_anchor || f.start_anchor;
            let anchored_end = f.end_anchor;
            let is_doc_exc = f.exception && (f.kinds & Kind::Document as u16) != 0;
            let is_net_rule = !f.exception || (f.kinds & ALL_BUT_DOCUMENT) != 0;
            // Select least-crowded whole token BEFORE stripping trailing `^` for PureDomain.
            let doc_token = if is_doc_exc {
                best_token(&f.pattern, anchored_start, anchored_end, &self.doc_index)
            } else {
                None
            };
            let net_token = if is_net_rule {
                best_token(&f.pattern, anchored_start, anchored_end, &self.index)
            } else {
                None
            };
            // Classify fast-path match modes.
            if f.host_anchor && !f.end_anchor && !f.match_case && f.pattern.len() >= 2 && f.pattern.ends_with(b"^") {
                let dom = &f.pattern[..f.pattern.len() - 1];
                if dom.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-') {
                    f.pattern.pop();
                    f.mode = MatchMode::PureDomain;
                }
            } else if !f.host_anchor && !f.start_anchor && !f.end_anchor && !f.match_case && !f.pattern.is_empty()
                && !f.pattern.iter().any(|&b| b == b'*' || b == b'^')
            {
                f.mode = MatchMode::PureSubstr;
            }
            if self.nets.len() >= MAX_NETWORK_RULES { return false; }
            let Ok(id) = u32::try_from(self.nets.len()) else { return false };
            if id & MULTI_BIT != 0 { return false; }
            let Some(text_id) = self.keep_text(line) else { return false };
            if is_doc_exc {
                self.has_doc_exceptions = true;
                match doc_token {
                    Some(t) => self.doc_index.insert(t, id),
                    None => self.doc_untokened.push(id),
                }
            }
            if is_net_rule {
                if f.exception { self.has_net_exceptions = true; }
                match net_token {
                    Some(t) => self.index.insert(t, id),
                    None => self.untokened.push(id),
                }
            }
            f.text = text_id;
            self.nets.push(f);
            self.counts.network += 1;
            true
        }

        fn apply_badfilters(&mut self) {
            if self.pending_badfilters.is_empty() { return; }
            let pending = core::mem::take(&mut self.pending_badfilters);
            let mut batch = FlatStrSet::default();
            for target in &pending {
                if self.applied_badfilters.insert(target) {
                    batch.insert(target);
                }
            }
            if batch.is_empty() { return; }

            let mut dead_count = 0usize;
            let mut killed_net = false;
            let mut killed_doc = false;
            let mut killed_net_exc = false;
            for i in 0..self.nets.len() {
                if self.nets[i].dead { continue; }
                let ti = self.nets[i].text as usize;
                let start = if ti == 0 { 0 } else { self.text_ends[ti - 1] as usize };
                let text = &self.texts[start..self.text_ends[ti] as usize];
                if batch.contains(text) {
                    let f = &mut self.nets[i];
                    f.dead = true;
                    dead_count += 1;
                    if f.exception && (f.kinds & Kind::Document as u16) != 0 {
                        killed_doc = true;
                    }
                    if !f.exception || (f.kinds & ALL_BUT_DOCUMENT) != 0 {
                        killed_net = true;
                        if f.exception { killed_net_exc = true; }
                    }
                }
            }
            if dead_count == 0 { return; }
            let nets = &self.nets;
            if killed_net {
                self.index.retain_ids(|id| !nets[id as usize].dead);
                self.untokened.retain(|&id| !nets[id as usize].dead);
                if killed_net_exc {
                    let mut has_net_exc = false;
                    self.index.for_each_id(|id| { if nets[id as usize].exception { has_net_exc = true; } });
                    for &id in &self.untokened { if nets[id as usize].exception { has_net_exc = true; } }
                    self.has_net_exceptions = has_net_exc;
                }
            }
            if killed_doc {
                self.doc_index.retain_ids(|id| !nets[id as usize].dead);
                self.doc_untokened.retain(|&id| !nets[id as usize].dead);
                self.has_doc_exceptions = !self.doc_index.is_empty() || !self.doc_untokened.is_empty();
            }
            self.counts.network -= dead_count;
        }

        fn add_cosmetic(&mut self, domains: &str, sep: &str, selector: &str) -> bool {
            let exception = sep.starts_with("#@");
            // Procedural (`#?#`), style injection (`#$#`), scriptlets and HTML filters.
            if sep != "##" && sep != "#@#" { return false; }
            let selector = selector.trim();
            if selector.is_empty() || selector.starts_with("+js(") || selector.starts_with('^') || !plain_selector(selector) { return false; }
            let has_domain_text = !domains.trim().is_empty();
            let domains = Domains::parse(domains, ',');
            if has_domain_text && domains.is_empty() { return false; }
            if self.counts.cosmetic >= MAX_COSMETIC_RULES { return false; }
            if domains.is_empty() {
                if exception {
                    self.generic_off.insert(selector);
                    self.counts.cosmetic += 1;
                    return true;
                }
                if let Some(key) = selector_key(selector) {
                    let Ok(sel_id) = u32::try_from(self.generic_spans.len()) else { return false };
                    if sel_id & MULTI_BIT != 0 { return false; }
                    let Some(span) = push_span(&mut self.cosmetic_texts, selector) else { return false };
                    self.generic_spans.push(span);
                    if key.as_bytes()[0] == b'.' {
                        self.generic_by_class.insert(&key[1..], sel_id);
                    } else {
                        self.generic_by_id.insert(&key[1..], sel_id);
                    }
                } else {
                    let Some(span) = push_span(&mut self.cosmetic_texts, selector) else { return false };
                    self.generic_always.push(span);
                }
                self.counts.cosmetic += 1;
                return true;
            }
            let Ok(id) = u32::try_from(self.specific.len()) else { return false };
            if id & MULTI_BIT != 0 { return false; }
            let Some(span) = push_span(&mut self.cosmetic_texts, selector) else { return false };
            if domains.on.is_empty() { self.specific_negated.push(id); }
            for d in &domains.on {
                if d.ends_with(".*") { self.has_specific_entity = true; }
                self.specific_by_domain.insert(d, id);
            }
            self.specific.push(Specific { domains, selector: span, exception });
            self.counts.cosmetic += 1;
            true
        }

        /// Judges one request. A page an `@@...$document` exception covers passes all.
        pub fn check(&self, r: &Request) -> Verdict {
            let Some(url) = ParsedUrl::parse(r.url) else { return Verdict::Pass };
            // `@@||site^$document`: the person's lists trust this page with everything.
            if self.has_doc_exceptions && self.page_exceptions(r.page).0 { return Verdict::Pass; }
            let kind = r.kind as u16;
            let can_early_block = !self.has_net_exceptions;
            let (mut block, mut except, mut important) = (None, None, None);
            let mut ctx = MatchCtx::new(url.raw_host(), r.page);

            let mut eval = |ids: &[u32]| -> bool {
                for &id in ids {
                    let f = &self.nets[id as usize];
                    if f.kinds & kind == 0 { continue; }
                    if f.exception {
                        if except.is_some() { continue; }
                    } else if block.is_some() && !f.important {
                        continue;
                    }
                    // Match URL pattern BEFORE costly PSL / page-host checks!
                    if !f.matches(&url) { continue; }
                    if let Some(want_third) = f.third {
                        if ctx.is_third() != want_third { continue; }
                    }
                    if !f.domains.is_empty() && !ctx.domains_apply(&f.domains) { continue; }
                    if !f.to.is_empty() && !ctx.to_apply(&f.to) { continue; }
                    if f.exception {
                        except = Some(id);
                    } else if f.important {
                        important = Some(id);
                        return true;
                    } else {
                        block = Some(id);
                        if can_early_block { return true; }
                    }
                }
                false
            };

            let mut done = false;
            let mut seen: Option<[u32; 64]> = None;
            for_each_token_hash_no_frag(url.full.as_bytes(), |t| {
                let ids = self.index.get(t);
                if !ids.is_empty() {
                    if !seen_token_insert(&mut seen, t) {
                        return true;
                    }
                    if eval(ids) {
                        done = true;
                        return false;
                    }
                }
                true
            });
            if !done && !self.untokened.is_empty() {
                eval(&self.untokened);
            }
            match (important, block, except) {
                (Some(b), _, _) => Verdict::Block(b),
                (None, Some(b), Some(_)) => Verdict::Excepted(b),
                (None, Some(b), None) => Verdict::Block(b),
                _ => Verdict::Pass,
            }
        }

        /// What an `@@...$document`/`$elemhide`/`$generichide` exception allows on a page:
        /// (requests all allowed, no hiding at all, no generic hiding).
        pub fn page_exceptions(&self, page: &str) -> (bool, bool, bool) {
            if !self.has_doc_exceptions { return (false, false, false); }
            let Some(url) = ParsedUrl::parse(page) else { return (false, false, false) };
            self.page_exceptions_parsed(&url)
        }

        fn page_exceptions_parsed(&self, url: &ParsedUrl) -> (bool, bool, bool) {
            let (mut all, mut elem, mut generic) = (false, false, false);
            let mut eval = |ids: &[u32]| -> bool {
                for &id in ids {
                    let f = &self.nets[id as usize];
                    if !f.matches(url) { continue; }
                    if !f.domains.is_empty() {
                        let host = HostBuf::from_raw(url.raw_host());
                        if !f.domains.applies(host.as_str()) { continue; }
                    }
                    if f.document { all = true; elem = true; }
                    if f.elemhide { elem = true; }
                    if f.generichide { generic = true; }
                    if all && elem && generic { return true; }
                }
                false
            };
            let mut done = false;
            let mut seen: Option<[u32; 64]> = None;
            for_each_token_hash_no_frag(url.full.as_bytes(), |t| {
                let ids = self.doc_index.get(t);
                if !ids.is_empty() {
                    if !seen_token_insert(&mut seen, t) {
                        return true;
                    }
                    if eval(ids) {
                        done = true;
                        return false;
                    }
                }
                true
            });
            if !done && !self.doc_untokened.is_empty() {
                eval(&self.doc_untokened);
            }
            (all, elem, generic)
        }

        fn hidden_impl<'a>(&'a self, page: &str, collect_generic: impl FnOnce(&mut Vec<&'a str>)) -> Vec<&'a str> {
            let Some(url) = ParsedUrl::parse(page) else { return Vec::new() };
            let (_, no_hiding, no_generic) = if self.has_doc_exceptions {
                self.page_exceptions_parsed(&url)
            } else {
                (false, false, false)
            };
            if no_hiding { return Vec::new() };
            let host_buf = HostBuf::from_raw(url.raw_host());
            let host = host_buf.as_str();
            let mut out: Vec<&'a str> = Vec::new();
            let mut site_unhide: Vec<&'a str> = Vec::new();

            // Site rules with only negated domains (`~a.com##.x`) are disjoint from `specific_by_domain`.
            for &id in &self.specific_negated {
                let s = &self.specific[id as usize];
                if !s.domains.applies(host) { continue; }
                let sel = s.selector.slice(&self.cosmetic_texts);
                if s.exception { site_unhide.push(sel); } else { out.push(sel); }
            }

            // Site rules naming domains: every suffix of `host`, and the `name.*` forms.
            if !self.specific_by_domain.is_empty() && !host.is_empty() {
                let suffix = if self.has_specific_entity { psl::suffix_str(host).unwrap_or("") } else { "" };
                let mut entity_buf = [0u8; 256];
                let mut first_slice: Option<&'a [u32]> = None;
                let mut multi_ids: Vec<u32> = Vec::new();
                let mut record_slice = |l: &'a [u32]| {
                    if l.is_empty() { return; }
                    if multi_ids.is_empty() {
                        if let Some(prev) = first_slice {
                            multi_ids.reserve(prev.len() + l.len());
                            multi_ids.extend_from_slice(prev);
                            multi_ids.extend_from_slice(l);
                        } else {
                            first_slice = Some(l);
                        }
                    } else {
                        multi_ids.extend_from_slice(l);
                    }
                };
                let mut h = host;
                loop {
                    record_slice(self.specific_by_domain.get(h));
                    if self.has_specific_entity && !suffix.is_empty() {
                        if let Some(base) = h.strip_suffix(suffix).and_then(|b| b.strip_suffix('.')).filter(|b| !b.is_empty()) {
                            if base.len() + 2 <= entity_buf.len() {
                                entity_buf[..base.len()].copy_from_slice(base.as_bytes());
                                entity_buf[base.len()] = b'.';
                                entity_buf[base.len() + 1] = b'*';
                                if let Ok(entity) = core::str::from_utf8(&entity_buf[..base.len() + 2]) {
                                    record_slice(self.specific_by_domain.get(entity));
                                }
                            } else {
                                let mut entity = String::with_capacity(base.len() + 2);
                                entity.push_str(base);
                                entity.push_str(".*");
                                record_slice(self.specific_by_domain.get(entity.as_str()));
                            }
                        }
                    }
                    match h.find('.') { Some(i) => h = &h[i + 1..], None => break }
                }
                let slice: &[u32] = if !multi_ids.is_empty() {
                    multi_ids.sort_unstable();
                    multi_ids.dedup();
                    &multi_ids
                } else {
                    first_slice.unwrap_or(&[])
                };
                for &id in slice {
                    let s = &self.specific[id as usize];
                    if !s.domains.applies(host) { continue; }
                    let sel = s.selector.slice(&self.cosmetic_texts);
                    if s.exception { site_unhide.push(sel); } else { out.push(sel); }
                }
            }

            if !no_generic {
                out.extend(self.generic_always.iter().map(|sp| sp.slice(&self.cosmetic_texts)));
                collect_generic(&mut out);
            }

            let has_generic_off = !self.generic_off.is_empty();
            let has_site_unhide = !site_unhide.is_empty();
            if has_generic_off || has_site_unhide {
                if has_site_unhide { site_unhide.sort_unstable(); }
                out.retain(|s| {
                    if has_generic_off && self.generic_off.contains(s) { return false; }
                    if has_site_unhide && site_unhide.binary_search(s).is_ok() { return false; }
                    true
                });
            }
            out.sort_unstable();
            out.dedup();
            out
        }

        /// The selectors to hide on `page`, querying ONLY the page's active `classes` and `ids`
        /// in O(|classes| + |ids|) time instead of scanning every generic cosmetic rule.
        pub fn hidden_for<'a>(&'a self, page: &str, classes: &[&str], ids: &[&str]) -> Vec<&'a str> {
            self.hidden_impl(page, |out| {
                if !self.generic_by_class.is_empty() {
                    for &c in classes {
                        if c.is_empty() { continue; }
                        for &sel_id in self.generic_by_class.get(c) {
                            out.push(self.generic_spans[sel_id as usize].slice(&self.cosmetic_texts));
                        }
                    }
                }
                if !self.generic_by_id.is_empty() {
                    for &id in ids {
                        if id.is_empty() { continue; }
                        for &sel_id in self.generic_by_id.get(id) {
                            out.push(self.generic_spans[sel_id as usize].slice(&self.cosmetic_texts));
                        }
                    }
                }
            })
        }

        /// [`Engine::hidden_for`] as a style sheet: one rule per selector.
        pub fn css_for(&self, page: &str, classes: &[&str], ids: &[&str]) -> String {
            format_css(&self.hidden_for(page, classes, ids))
        }

        /// The selectors to hide on `page`, given which classes and ids its document has.
        ///
        /// Prefer [`Engine::hidden_for`] when the caller already has the page's active class
        /// and id lists, to avoid scanning every generic rule in the engine.
        pub fn hidden<'a>(&'a self, page: &str, has_class: &dyn Fn(&str) -> bool, has_id: &dyn Fn(&str) -> bool) -> Vec<&'a str> {
            self.hidden_impl(page, |out| {
                self.generic_by_class.for_each_entry(|key, sel_ids| {
                    if has_class(key) {
                        for &sel_id in sel_ids {
                            out.push(self.generic_spans[sel_id as usize].slice(&self.cosmetic_texts));
                        }
                    }
                });
                self.generic_by_id.for_each_entry(|key, sel_ids| {
                    if has_id(key) {
                        for &sel_id in sel_ids {
                            out.push(self.generic_spans[sel_id as usize].slice(&self.cosmetic_texts));
                        }
                    }
                });
            })
        }

        /// [`Engine::hidden`] as a style sheet: one rule per selector, so a selector the
        /// page's style engine can't read drops only itself.
        pub fn css(&self, page: &str, has_class: &dyn Fn(&str) -> bool, has_id: &dyn Fn(&str) -> bool) -> String {
            format_css(&self.hidden(page, has_class, has_id))
        }
    }

    fn format_css(rules: &[&str]) -> String {
        const RULE_SUFFIX: &str = "{display:none!important}\n";
        let cap: usize = rules.iter().map(|s| s.len() + RULE_SUFFIX.len()).sum();
        let mut css = String::with_capacity(cap);
        for &s in rules {
            css.push_str(s);
            css.push_str(RULE_SUFFIX);
        }
        css
    }

    /// Splits `domains##selector` at its separator, if the line is a cosmetic filter.
    fn cosmetic_split(line: &str) -> Option<(&str, &'static str, &str)> {
        let mut from = 0;
        while let Some(i) = line[from..].find('#').map(|i| i + from) {
            for sep in SEPARATORS {
                if line[i..].starts_with(sep) {
                    let domains = &line[..i];
                    // Network filters may hold `#` in a URL; a domain list can't hold these.
                    if domains.contains(['/', '|', '$', '^']) { return None; }
                    // `*` is only legal in a cosmetic domain list as a trailing `.*` entity suffix.
                    if domains.contains('*')
                        && !domains.split(',').map(str::trim).filter(|d| !d.is_empty()).all(|d| {
                            let d = d.strip_prefix('~').unwrap_or(d);
                            let body = d.strip_suffix(".*").unwrap_or(d);
                            !body.is_empty() && !body.contains('*')
                        })
                    {
                        return None;
                    }
                    return Some((domains, sep, &line[i + sep.len()..]));
                }
            }
            from = i + 1;
        }
        None
    }

    /// Whether a hiding selector is plain CSS (no uBlock or Adblock Plus extensions).
    fn plain_selector(s: &str) -> bool {
        const EXTENDED: &[&str] = &[
            ":has(", ":has-text(", ":-abp-", ":xpath(", ":style(", ":matches-css",
            ":upward(", ":remove(", ":watch-attr(", ":min-text-length(",
            ":matches-path(", ":matches-attr(", ":others(", ":if(", ":if-not(",
            ":contains(", ":nth-ancestor(", ":remove-attr(", ":remove-class(",
            ":matches-media(", ":matches-prop(",
        ];
        let bytes = s.as_bytes();
        let mut has_colon = false;
        for &b in bytes {
            if b == b'{' { return false; }
            if b == b':' { has_colon = true; }
        }
        if !has_colon { return true; }
        let mut i = 0;
        while let Some(rel) = s[i..].find(':') {
            let pos = i + rel;
            let tail = &s[pos..];
            if EXTENDED.iter().any(|e| {
                tail.len() >= e.len() && tail.as_bytes()[..e.len()].eq_ignore_ascii_case(e.as_bytes())
            }) {
                return false;
            }
            i = pos + 1;
        }
        true
    }

    /// A class (`.x`) or id (`#x`) every element the selector matches needs to exist on
    /// the page: the first one outside brackets and parentheses. Zero-copy slice of `s`.
    fn selector_key(s: &str) -> Option<&str> {
        let b = s.as_bytes();
        let (mut depth, mut i) = (0i32, 0);
        let mut key: Option<&str> = None;
        while i < b.len() {
            match b[i] {
                b'[' | b'(' => depth += 1,
                b']' | b')' => {
                    if depth == 0 { return None; }
                    depth -= 1;
                }
                b'\\' => i += 1,
                b'"' | b'\'' => {
                    let q = b[i];
                    i += 1;
                    while i < b.len() && b[i] != q {
                        if b[i] == b'\\' { i += 1; }
                        if i < b.len() { i += 1; }
                    }
                }
                b',' if depth == 0 => return None,
                b'.' | b'#' if depth == 0 && key.is_none() => {
                    let start = i + 1;
                    let mut e = start;
                    while e < b.len() && (b[e].is_ascii_alphanumeric() || b[e] == b'-' || b[e] == b'_' || b[e] >= 0x80) { e += 1; }
                    // An escape inside the name: the key would be wrong, so use none.
                    if e > start && b.get(e) != Some(&b'\\') {
                        key = Some(&s[i..e]);
                        i = e;
                        continue;
                    }
                    return None;
                }
                _ => {}
            }
            i += 1;
        }
        key
    }

    /// Zero-copy parsed URL slice + host byte range; scans only through the authority.
    struct ParsedUrl<'a> {
        full: &'a str,
        host: core::ops::Range<usize>,
    }

    impl<'a> ParsedUrl<'a> {
        #[inline]
        fn parse(url: &'a str) -> Option<ParsedUrl<'a>> {
            let bytes = url.as_bytes();
            // Require a valid RFC 3986 scheme before `://` so relative paths, `javascript:`,
            // and `data:` URLs cannot spoof a host via an embedded `://`.
            if bytes.len() < 4 || !bytes[0].is_ascii_alphabetic() { return None; }
            let mut i = 1;
            let scheme_end = loop {
                if i + 2 >= bytes.len() { return None; }
                let b = bytes[i];
                if b == b':' {
                    if bytes[i + 1] == b'/' && bytes[i + 2] == b'/' {
                        break i;
                    }
                    return None;
                }
                if !(b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
                    return None;
                }
                i += 1;
            };
            let mut start = scheme_end + 3;
            let scheme = &bytes[..scheme_end];
            // WHATWG URL special schemes ignore consecutive `/` and `\` immediately after `://`.
            if scheme.eq_ignore_ascii_case(b"http")
                || scheme.eq_ignore_ascii_case(b"https")
                || scheme.eq_ignore_ascii_case(b"ws")
                || scheme.eq_ignore_ascii_case(b"wss")
                || scheme.eq_ignore_ascii_case(b"ftp")
            {
                while start < bytes.len() && matches!(bytes[start], b'/' | b'\\') {
                    start += 1;
                }
            }
            let mut end = start;
            let mut host_start = start;
            while end < bytes.len() {
                let b = bytes[end];
                // Treat `\` as an authority terminator per WHATWG URL so `evil.com\good.com`
                // and `good.com\@evil.com` cannot spoof hosts.
                if b == b'/' || b == b'?' || b == b'#' || b == b'\\' { break; }
                if b == b'@' { host_start = end + 1; }
                end += 1;
            }
            let host_end = if bytes.get(host_start) == Some(&b'[') {
                match bytes[host_start..end].iter().position(|&b| b == b']') {
                    Some(j) => host_start + j + 1,
                    None => end,
                }
            } else {
                match bytes[host_start..end].iter().position(|&b| b == b':') {
                    Some(j) => host_start + j,
                    None => end,
                }
            };
            Some(ParsedUrl { full: url, host: host_start..host_end })
        }

        #[inline(always)]
        fn raw_host(&self) -> &'a str { &self.full[self.host.clone()] }

        /// URL bytes truncated at `#` (only scanned when a non-pure-domain pattern matches).
        #[inline]
        fn no_frag_bytes(&self) -> &'a [u8] {
            let bytes = self.full.as_bytes();
            let after_host = self.host.end;
            match bytes[after_host..].iter().position(|&b| b == b'#') {
                Some(i) => &bytes[..after_host + i],
                None => bytes,
            }
        }
    }

    /// Stack-buffered lowercase hostname (zero-copy when already lowercase; heap fallback only >256B).
    enum HostBuf<'a> {
        Borrowed(&'a str),
        Stack { buf: [u8; 256], len: usize },
        Heap(String),
    }

    impl<'a> HostBuf<'a> {
        #[inline]
        fn from_raw(raw_host: &'a str) -> Self {
            let trimmed = raw_host.trim_end_matches('.');
            let bytes = trimmed.as_bytes();
            if !bytes.iter().any(|b| b.is_ascii_uppercase()) {
                return HostBuf::Borrowed(trimmed);
            }
            if bytes.len() <= 256 {
                let mut buf = [0u8; 256];
                for (d, &s) in buf.iter_mut().zip(bytes) {
                    *d = s.to_ascii_lowercase();
                }
                HostBuf::Stack { buf, len: bytes.len() }
            } else {
                HostBuf::Heap(trimmed.to_ascii_lowercase())
            }
        }

        #[inline]
        fn as_str(&self) -> &str {
            match self {
                HostBuf::Borrowed(s) => s,
                HostBuf::Stack { buf, len } => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
                HostBuf::Heap(s) => s.as_str(),
            }
        }
    }

    /// Tiny lazy context for `third`, `$domain=`, and `$to=`.
    /// Avoids placing 512B host buffers on `Engine::check`'s hot stack frame.
    struct MatchCtx<'a> {
        raw_url_host: &'a str,
        page: &'a str,
        raw_page_host: Option<&'a str>,
        third: Option<bool>,
    }

    impl<'a> MatchCtx<'a> {
        #[inline(always)]
        fn new(raw_url_host: &'a str, page: &'a str) -> Self {
            Self { raw_url_host, page, raw_page_host: None, third: None }
        }

        #[inline]
        fn raw_page_host(&mut self) -> &'a str {
            *self.raw_page_host.get_or_insert_with(|| {
                ParsedUrl::parse(self.page).map_or("", |p| p.raw_host())
            })
        }

        #[inline(never)]
        fn is_third(&mut self) -> bool {
            if let Some(t) = self.third { return t; }
            let uh_buf = HostBuf::from_raw(self.raw_url_host);
            let ph_buf = HostBuf::from_raw(self.raw_page_host());
            let uh = uh_buf.as_str();
            let ph = ph_buf.as_str();
            let t = if uh == ph {
                false
            } else {
                match (psl::domain_str(uh), psl::domain_str(ph)) {
                    (Some(a), Some(b)) => a != b,
                    _ => true,
                }
            };
            self.third = Some(t);
            t
        }

        #[inline(never)]
        fn domains_apply(&mut self, domains: &Domains) -> bool {
            let ph_buf = HostBuf::from_raw(self.raw_page_host());
            domains.applies(ph_buf.as_str())
        }

        #[inline(never)]
        fn to_apply(&self, to: &Domains) -> bool {
            let uh_buf = HostBuf::from_raw(self.raw_url_host);
            to.applies(uh_buf.as_str())
        }
    }

    #[inline(always)]
    fn matches_pure_domain(host: &[u8], dom: &[u8]) -> bool {
        let mut hl = host.len();
        while hl > 0 && host[hl - 1] == b'.' { hl -= 1; }
        let host = &host[..hl];
        let dl = dom.len();
        if hl < dl { return false; }
        if hl > dl && host[hl - dl - 1] != b'.' { return false; }
        host[hl - dl..].eq_ignore_ascii_case(dom)
    }

    #[inline(always)]
    fn norm<const MATCH_CASE: bool, const CANON_SEP: bool>(b: u8) -> u8 {
        if CANON_SEP && separator(b) {
            b'^'
        } else if MATCH_CASE {
            b
        } else {
            b.to_ascii_lowercase()
        }
    }

    #[inline(always)]
    fn eq_byte<const MATCH_CASE: bool, const CANON_SEP: bool>(s_byte: u8, p_byte: u8) -> bool {
        if CANON_SEP {
            norm::<MATCH_CASE, true>(s_byte) == norm::<MATCH_CASE, true>(p_byte)
        } else if MATCH_CASE {
            s_byte == p_byte
        } else {
            s_byte.to_ascii_lowercase() == p_byte
        }
    }

    #[inline]
    fn eq_slice<const MATCH_CASE: bool, const CANON_SEP: bool>(a: &[u8], b: &[u8]) -> bool {
        if CANON_SEP {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(&x, &y)| norm::<MATCH_CASE, true>(x) == norm::<MATCH_CASE, true>(y))
        } else if MATCH_CASE {
            a == b
        } else {
            a.eq_ignore_ascii_case(b)
        }
    }

    #[inline(always)]
    fn pat_byte<const DOT_PREFIX: bool>(needle: &[u8], idx: usize) -> u8 {
        if DOT_PREFIX {
            if idx == 0 { b'.' } else { needle[idx - 1] }
        } else {
            needle[idx]
        }
    }

    #[inline(always)]
    fn pat_len<const DOT_PREFIX: bool>(needle: &[u8]) -> usize {
        needle.len() + usize::from(DOT_PREFIX)
    }

    #[inline]
    fn eq_pat_slice<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
        haystack_slice: &[u8],
        needle: &[u8],
        n_start: usize,
    ) -> bool {
        if !DOT_PREFIX && n_start == 0 {
            return eq_slice::<MATCH_CASE, CANON_SEP>(haystack_slice, needle);
        }
        haystack_slice.iter().enumerate().all(|(k, &hb)| {
            eq_byte::<MATCH_CASE, CANON_SEP>(hb, pat_byte::<DOT_PREFIX>(needle, n_start + k))
        })
    }

    /// Computes the maximal suffix `(left, period)` of `needle` for Crochemore-Perrin Two-Way.
    fn maximal_suffix<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
        needle: &[u8],
        reverse: bool,
    ) -> (usize, usize) {
        let nl = pat_len::<DOT_PREFIX>(needle);
        let mut left = 0usize;
        let mut right = 1usize;
        let mut offset = 0usize;
        let mut period = 1usize;
        while right + offset < nl {
            let a = norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, right + offset));
            let b = norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, left + offset));
            if a == b {
                if offset + 1 == period {
                    right += period;
                    offset = 0;
                } else {
                    offset += 1;
                }
            } else if (a < b) ^ reverse {
                right += offset + 1;
                offset = 0;
                period = right - left;
            } else {
                left = right;
                right = left + 1;
                offset = 0;
                period = 1;
            }
        }
        (left, period)
    }

    /// Guaranteed O(|haystack| + |needle|) time, O(1) space, zero-allocation substring search.
    /// Uses a fast first+last byte scan for short needles and Crochemore-Perrin Two-Way for
    /// longer needles so adversarial repetitive patterns cannot trigger quadratic blowup.
    /// When `CANON_SEP` is true, every separator byte (and `^`) maps to `b'^'`.
    #[inline]
    fn find_bytes<const MATCH_CASE: bool, const CANON_SEP: bool>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        find_bytes_impl::<MATCH_CASE, CANON_SEP, false>(haystack, needle)
    }

    #[inline]
    fn find_bytes_impl<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
        haystack: &[u8],
        needle: &[u8],
    ) -> Option<usize> {
        let nl = pat_len::<DOT_PREFIX>(needle);
        if nl == 0 { return Some(0); }
        if haystack.len() < nl { return None; }
        if nl == 1 {
            let b0 = norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, 0));
            return haystack.iter().position(|&b| eq_byte::<MATCH_CASE, CANON_SEP>(b, b0));
        }
        if nl <= 32 {
            let first = norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, 0));
            let last = norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, nl - 1));
            let end = haystack.len() - nl;
            let mut i = 0;
            while i <= end {
                if eq_byte::<MATCH_CASE, CANON_SEP>(haystack[i], first)
                    && eq_byte::<MATCH_CASE, CANON_SEP>(haystack[i + nl - 1], last)
                    && eq_pat_slice::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(&haystack[i..i + nl], needle, 0)
                {
                    return Some(i);
                }
                i += 1;
            }
            return None;
        }
        two_way_find::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(haystack, needle)
    }

    /// Streaming Crochemore-Perrin Two-Way cursor: precomputes factorization once and
    /// advances monotonically through `haystack` with zero heap allocations.
    #[derive(Clone, Copy)]
    struct TwoWayCursor {
        nl: usize,
        crit_pos: usize,
        period: usize,
        long_period: usize,
        is_periodic: bool,
        pos: usize,
        memory: usize,
    }

    impl TwoWayCursor {
        #[inline]
        fn new<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
            needle: &[u8],
            start_pos: usize,
        ) -> Self {
            let nl = pat_len::<DOT_PREFIX>(needle);
            let (ms1, p1) = maximal_suffix::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(needle, false);
            let (ms2, p2) = maximal_suffix::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(needle, true);
            let (crit_pos, period) = if ms1 >= ms2 { (ms1, p1) } else { (ms2, p2) };
            let is_periodic = period + crit_pos <= nl
                && (0..crit_pos).all(|k| {
                    norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, k))
                        == norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, period + k))
                });
            let long_period = crit_pos.max(nl.saturating_sub(crit_pos)) + 1;
            Self { nl, crit_pos, period, long_period, is_periodic, pos: start_pos, memory: 0 }
        }

        #[inline]
        fn next_at_or_after<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
            &mut self,
            haystack: &[u8],
            needle: &[u8],
            min_pos: usize,
        ) -> Option<usize> {
            let nl = self.nl;
            if nl == 0 {
                let p = self.pos.max(min_pos);
                if p <= haystack.len() {
                    self.pos = p + 1;
                    return Some(p);
                }
                return None;
            }
            if min_pos > self.pos {
                self.pos = min_pos;
                self.memory = 0;
            }
            if self.is_periodic {
                while self.pos + nl <= haystack.len() {
                    let mut i = self.crit_pos.max(self.memory);
                    while i < nl
                        && eq_byte::<MATCH_CASE, CANON_SEP>(
                            haystack[self.pos + i],
                            norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, i)),
                        )
                    {
                        i += 1;
                    }
                    if i < nl {
                        self.pos += i - self.crit_pos + 1;
                        self.memory = 0;
                    } else {
                        let mut j = self.crit_pos;
                        while j > self.memory
                            && eq_byte::<MATCH_CASE, CANON_SEP>(
                                haystack[self.pos + j - 1],
                                norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, j - 1)),
                            )
                        {
                            j -= 1;
                        }
                        if j <= self.memory {
                            let hit = self.pos;
                            self.pos += self.period;
                            self.memory = nl - self.period;
                            return Some(hit);
                        }
                        self.pos += self.period;
                        self.memory = nl - self.period;
                    }
                }
            } else {
                while self.pos + nl <= haystack.len() {
                    let mut i = self.crit_pos;
                    while i < nl
                        && eq_byte::<MATCH_CASE, CANON_SEP>(
                            haystack[self.pos + i],
                            norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, i)),
                        )
                    {
                        i += 1;
                    }
                    if i < nl {
                        self.pos += i - self.crit_pos + 1;
                    } else {
                        let mut j = self.crit_pos;
                        while j > 0
                            && eq_byte::<MATCH_CASE, CANON_SEP>(
                                haystack[self.pos + j - 1],
                                norm::<MATCH_CASE, CANON_SEP>(pat_byte::<DOT_PREFIX>(needle, j - 1)),
                            )
                        {
                            j -= 1;
                        }
                        if j == 0 {
                            let hit = self.pos;
                            self.pos = hit + 1;
                            return Some(hit);
                        }
                        self.pos += self.long_period;
                    }
                }
            }
            None
        }
    }

    #[inline(never)]
    fn two_way_find<const MATCH_CASE: bool, const CANON_SEP: bool, const DOT_PREFIX: bool>(
        haystack: &[u8],
        needle: &[u8],
    ) -> Option<usize> {
        TwoWayCursor::new::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(needle, 0)
            .next_at_or_after::<MATCH_CASE, CANON_SEP, DOT_PREFIX>(haystack, needle, 0)
    }

    #[inline]
    fn matches_pure_substr(haystack: &[u8], needle: &[u8]) -> bool {
        find_bytes::<false, false>(haystack, needle).is_some()
    }

    /// Finds the earliest match of `*`-free `seg` at a host boundary (`h_start` or immediately
    /// after a `.` inside `h_start..h_end`), returning its end offset in `s`.
    /// Provably O(DUAL_K * (|seg| + |s|)) with zero heap allocations via the K=16 duality theorem.
    #[inline]
    fn find_seg_host_aligned<const MATCH_CASE: bool>(
        seg: &[u8],
        s: &[u8],
        h_start: usize,
        h_end: usize,
    ) -> Option<usize> {
        if seg.is_empty() { return Some(h_start); }
        if let Some(end_pos) = match_seg_at::<MATCH_CASE>(seg, s, h_start) {
            return Some(end_pos);
        }
        find_seg_dual::<MATCH_CASE, true>(seg, s, h_start, h_end).map(|(_, end_pos)| end_pos)
    }

    /// Checks whether `*`-free `seg` matches starting at a host boundary inside `[h_start, h_end)`
    /// and ending exactly at `s.len()`.
    #[inline]
    fn match_seg_end_host_aligned<const MATCH_CASE: bool>(
        seg: &[u8],
        s: &[u8],
        h_start: usize,
        h_end: usize,
    ) -> bool {
        let trailing = usize::from(seg.ends_with(b"^"));
        let min_len = seg.len() - trailing;
        if s.len() < min_len { return false; }
        let lo = s.len().saturating_sub(seg.len()).max(h_start);
        let hi = (s.len() - min_len).min(h_end.saturating_sub(1));
        if lo > hi { return false; }
        for pos in lo..=hi {
            if (pos == h_start || (pos > h_start && s[pos - 1] == b'.'))
                && match_seg_at::<MATCH_CASE>(seg, s, pos) == Some(s.len())
            {
                return true;
            }
        }
        false
    }

    impl Net {
        #[inline]
        fn matches(&self, t: &ParsedUrl) -> bool {
            match self.mode {
                MatchMode::PureDomain => matches_pure_domain(t.raw_host().as_bytes(), &self.pattern),
                MatchMode::PureSubstr => matches_pure_substr(t.no_frag_bytes(), &self.pattern),
                MatchMode::Glob => {
                    if self.match_case {
                        self.matches_glob::<true>(t)
                    } else {
                        self.matches_glob::<false>(t)
                    }
                }
            }
        }

        fn matches_glob<const MATCH_CASE: bool>(&self, t: &ParsedUrl) -> bool {
            let s = t.no_frag_bytes();
            let p = &self.pattern[..];
            if self.start_anchor { return glob::<MATCH_CASE>(p, s, 0, self.end_anchor, false); }
            if self.host_anchor {
                let h = t.host.clone();
                if let Some(star_pos) = p.iter().position(|&b| b == b'*') {
                    // Monotonicity: matching `first_seg` at the earliest host boundary maximizes
                    // the remaining suffix for `*rest`, so checking `*rest` once is exact.
                    let first_seg = &p[..star_pos];
                    let rest = &p[star_pos + 1..];
                    let Some(next) = find_seg_host_aligned::<MATCH_CASE>(first_seg, s, h.start, h.end) else {
                        return false;
                    };
                    return glob::<MATCH_CASE>(rest, s, next, self.end_anchor, true);
                }
                if self.end_anchor {
                    return match_seg_end_host_aligned::<MATCH_CASE>(p, s, h.start, h.end);
                }
                return find_seg_host_aligned::<MATCH_CASE>(p, s, h.start, h.end).is_some();
            }
            if p.is_empty() { return true; }
            glob::<MATCH_CASE>(p, s, 0, self.end_anchor, true)
        }
    }

    /// A separator for `^`: anything but a letter, digit or `_ - . %`.
    #[inline(always)]
    fn separator(c: u8) -> bool { !(c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b'%')) }

    #[inline(always)]
    fn seg_byte_matches<const MATCH_CASE: bool>(seg: &[u8], idx: usize, s: &[u8], si: usize) -> bool {
        let c = seg[idx];
        if c == b'^' {
            if si < s.len() { separator(s[si]) } else { idx + 1 == seg.len() }
        } else {
            si < s.len() && eq_byte::<MATCH_CASE, false>(s[si], c)
        }
    }

    /// Matches a `*`-free segment (may contain `^`) anchored at `s[at..]`.
    /// Only the final `^` of `seg` may match end-of-string; interior `^` require a real separator.
    /// Returns `Some(end_pos)` on match.
    #[inline]
    fn match_seg_at<const MATCH_CASE: bool>(seg: &[u8], s: &[u8], at: usize) -> Option<usize> {
        let mut si = at;
        for (idx, &c) in seg.iter().enumerate() {
            if c == b'^' {
                if si < s.len() {
                    if !separator(s[si]) { return None; }
                    si += 1;
                } else if idx + 1 != seg.len() {
                    return None;
                }
            } else if si < s.len() && eq_byte::<MATCH_CASE, false>(s[si], c) {
                si += 1;
            } else {
                return None;
            }
        }
        Some(si)
    }

    /// Exact K=16 duality matcher for `*`-free `seg` in `s`, with `pos` in `[from + DOT_PREFIX, max_start)`.
    /// Provably O(DUAL_K * (|s| + |seg|)) worst-case time, zero heap allocations, 100% sound.
    #[inline]
    fn find_seg_dual<const MATCH_CASE: bool, const DOT_PREFIX: bool>(
        seg: &[u8],
        s: &[u8],
        from: usize,
        max_start: usize,
    ) -> Option<(usize, usize)> {
        let prefix = usize::from(DOT_PREFIX);
        let mut lit_seps = [0usize; DUAL_K];
        let mut n_lit_seps = 0usize;
        let mut carets = [0usize; DUAL_K];
        let mut n_carets = 0usize;
        for (i, &b) in seg.iter().enumerate() {
            if b == b'^' {
                if n_carets < DUAL_K { carets[n_carets] = i; }
                n_carets += 1;
            } else if separator(b) {
                if n_lit_seps < DUAL_K { lit_seps[n_lit_seps] = i; }
                n_lit_seps += 1;
            }
        }

        // Fast path: no `^` wildcards at all -> single Two-Way scan.
        if n_carets == 0 {
            let off = find_bytes_impl::<MATCH_CASE, false, DOT_PREFIX>(&s[from..], seg)?;
            let pos = from + off + prefix;
            return if pos < max_start { Some((pos, pos + seg.len())) } else { None };
        }

        // Branch 1 (`n_lit_seps <= DUAL_K`): stream canonical-separator Two-Way cursor and
        // verify ONLY the <= DUAL_K literal-separator indices.
        if n_lit_seps <= DUAL_K {
            let mut canon_cur = TwoWayCursor::new::<MATCH_CASE, true, DOT_PREFIX>(seg, from);
            while let Some(hit) = canon_cur.next_at_or_after::<MATCH_CASE, true, DOT_PREFIX>(s, seg, from) {
                let pos = hit + prefix;
                if pos >= max_start { break; }
                if lit_seps[..n_lit_seps]
                    .iter()
                    .all(|&idx| eq_byte::<MATCH_CASE, false>(s[pos + idx], seg[idx]))
                {
                    return Some((pos, pos + seg.len()));
                }
            }
            if seg.ends_with(b"^") {
                let min_pos = from.saturating_add(prefix);
                if let Some(pos) = s.len().checked_sub(seg.len() - 1).filter(|&p| p >= min_pos && p < max_start) {
                    if !DOT_PREFIX || s[pos - 1] == b'.' {
                        if let Some(end_pos) = match_seg_at::<MATCH_CASE>(seg, s, pos) {
                            return Some((pos, end_pos));
                        }
                    }
                }
            }
            return None;
        }

        // Branch 2 (`n_carets <= DUAL_K`): intersect <= DUAL_K + 1 `^`-free literal-chunk
        // TwoWayCursors on stack and verify ONLY the <= DUAL_K `^` positions when aligned.
        if n_carets <= DUAL_K {
            let mut chunks = [(0usize, 0usize); DUAL_K + 1];
            let mut n_chunks = 0usize;
            let mut i = 0usize;
            while i < seg.len() {
                while i < seg.len() && seg[i] == b'^' { i += 1; }
                let st = i;
                while i < seg.len() && seg[i] != b'^' { i += 1; }
                if i > st {
                    chunks[n_chunks] = (st, i);
                    n_chunks += 1;
                }
            }
            let dummy = TwoWayCursor {
                nl: 0, crit_pos: 0, period: 0, long_period: 1, is_periodic: false, pos: 0, memory: 0,
            };
            let mut cursors = [dummy; DUAL_K + 1];
            let min_start = from.saturating_add(prefix);
            for k in 0..n_chunks {
                let (cs, ce) = chunks[k];
                let chunk = &seg[cs..ce];
                cursors[k] = if k == 0 && DOT_PREFIX && cs == 0 {
                    TwoWayCursor::new::<MATCH_CASE, false, true>(chunk, from)
                } else {
                    TwoWayCursor::new::<MATCH_CASE, false, false>(chunk, min_start.saturating_add(cs))
                };
            }

            let mut search = min_start;
            let mut skip_k = usize::MAX;
            while search < max_start {
                let mut restarted = false;
                for k in 0..n_chunks {
                    if k == skip_k { continue; }
                    let (cs, ce) = chunks[k];
                    let chunk = &seg[cs..ce];
                    let c_pos = if k == 0 && DOT_PREFIX && cs == 0 {
                        let hit = cursors[k].next_at_or_after::<MATCH_CASE, false, true>(
                            s,
                            chunk,
                            search.saturating_sub(1),
                        )?;
                        hit + 1
                    } else {
                        let c_from = search.saturating_add(cs);
                        if c_from + chunk.len() > s.len() { return None; }
                        let hit = cursors[k].next_at_or_after::<MATCH_CASE, false, false>(s, chunk, c_from)?;
                        hit - cs
                    };
                    if c_pos >= max_start { return None; }
                    if c_pos > search {
                        search = c_pos;
                        skip_k = k;
                        restarted = true;
                        break;
                    }
                }
                if restarted { continue; }
                if DOT_PREFIX && chunks[0].0 != 0 && s[search - 1] != b'.' {
                    let rel = s[search..max_start].iter().position(|&b| b == b'.')?;
                    search += rel + 1;
                    skip_k = usize::MAX;
                    continue;
                }
                if carets[..n_carets]
                    .iter()
                    .all(|&idx| seg_byte_matches::<MATCH_CASE>(seg, idx, s, search + idx))
                {
                    return Some((search, (search + seg.len()).min(s.len())));
                }
                search += 1;
                skip_k = usize::MAX;
            }
            return None;
        }

        // Branch 3 (`n_carets > DUAL_K && n_lit_seps > DUAL_K`): rejected at ingestion in `add_network`.
        debug_assert!(false, "segment exceeding DUAL_K duality must be rejected at ingestion");
        None
    }

    /// Finds the earliest match of `*`-free `seg` at or after `from`, returning `(start, end)`.
    #[inline]
    fn find_seg_span<const MATCH_CASE: bool>(seg: &[u8], s: &[u8], from: usize) -> Option<(usize, usize)> {
        if seg.is_empty() { return Some((from, from)); }
        let max_start = s.len().saturating_add(1);
        find_seg_dual::<MATCH_CASE, false>(seg, s, from, max_start)
    }

    /// Finds the earliest match of `*`-free `seg` at or after `from`, returning its end offset.
    #[inline]
    fn find_seg<const MATCH_CASE: bool>(seg: &[u8], s: &[u8], from: usize) -> Option<usize> {
        find_seg_span::<MATCH_CASE>(seg, s, from).map(|(_, end_pos)| end_pos)
    }

    /// Checks whether `*`-free `seg` matches ending at `s.len()`, starting at `>= min_start`.
    #[inline]
    fn match_seg_end<const MATCH_CASE: bool>(seg: &[u8], s: &[u8], min_start: usize) -> bool {
        let trailing = usize::from(seg.ends_with(b"^"));
        let min_len = seg.len() - trailing;
        if s.len() < min_len { return false; }
        let lo = s.len().saturating_sub(seg.len()).max(min_start);
        let hi = s.len() - min_len;
        if lo > hi { return false; }
        for pos in lo..=hi {
            if match_seg_at::<MATCH_CASE>(seg, s, pos) == Some(s.len()) {
                return true;
            }
        }
        false
    }

    /// Whether pattern `p` matches `s` starting at `at` (to the end when `end`).
    /// Splits on `*` greedily and searches each segment via Two-Way, guaranteeing
    /// O(|p| + |s|) worst-case time with zero heap allocations.
    fn glob<const MATCH_CASE: bool>(p: &[u8], s: &[u8], at: usize, end: bool, unanchored: bool) -> bool {
        if p.is_empty() {
            return !end || unanchored || at == s.len();
        }
        let mut cur = at;
        let mut p_idx = 0;
        let mut is_first = true;
        loop {
            let seg_start = p_idx;
            while p_idx < p.len() && p[p_idx] != b'*' {
                p_idx += 1;
            }
            let seg = &p[seg_start..p_idx];
            let has_more = p_idx < p.len();
            let anchored_left = is_first && !unanchored;
            let anchored_right = !has_more && end;

            if anchored_left && anchored_right {
                return match_seg_at::<MATCH_CASE>(seg, s, cur) == Some(s.len());
            } else if anchored_left {
                let Some(next) = match_seg_at::<MATCH_CASE>(seg, s, cur) else { return false };
                cur = next;
            } else if anchored_right {
                return match_seg_end::<MATCH_CASE>(seg, s, cur);
            } else {
                let Some(next) = find_seg::<MATCH_CASE>(seg, s, cur) else { return false };
                cur = next;
            }

            if !has_more {
                return true;
            }
            while p_idx < p.len() && p[p_idx] == b'*' {
                p_idx += 1;
            }
            if p_idx == p.len() {
                return true;
            }
            is_first = false;
        }
    }

    /// Lazy stack-resident 2-way set-associative cache of non-zero token hashes seen in a
    /// single URL, preventing repeated-token DoS without heap allocations.
    /// Returns `true` if `t` was not yet seen and was inserted.
    #[inline]
    fn seen_token_insert(cache: &mut Option<[u32; 64]>, t: u32) -> bool {
        let slots = cache.get_or_insert([0u32; 64]);
        let base = ((t as usize) & 31) * 2;
        if slots[base] == t || slots[base + 1] == t {
            return false;
        }
        if slots[base] == 0 {
            slots[base] = t;
        } else {
            slots[base + 1] = slots[base];
            slots[base] = t;
        }
        true
    }

    /// LUT mapping each byte to its lower-case ASCII token byte, or `0` if not a token byte.
    const TOKEN_LOWER: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0usize;
        while i < 256 {
            let b = i as u8;
            if b.is_ascii_alphanumeric() || b == b'%' {
                t[i] = b.to_ascii_lowercase();
            }
            i += 1;
        }
        t
    };

    #[inline(always)]
    fn finalize_hash(mut h: u32) -> u32 {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        if h == 0 { 1 } else { h }
    }

    fn hash(t: &[u8]) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for &c in t {
            h = (h ^ c.to_ascii_lowercase() as u32).wrapping_mul(0x0100_0193);
        }
        finalize_hash(h)
    }

    /// Streams token hashes directly from raw URL bytes (stopping at `#`) with zero
    /// allocations or copies. Stops early if `f` returns `false`.
    #[inline]
    fn for_each_token_hash_no_frag(s: &[u8], mut f: impl FnMut(u32) -> bool) {
        let mut h: u32 = 0x811c_9dc5;
        let mut len: usize = 0;
        for &b in s {
            let lc = TOKEN_LOWER[b as usize];
            if lc != 0 {
                h = (h ^ lc as u32).wrapping_mul(0x0100_0193);
                len += 1;
            } else {
                if len > 1 && !f(finalize_hash(h)) {
                    return;
                }
                if b == b'#' { return; }
                h = 0x811c_9dc5;
                len = 0;
            }
        }
        if len > 1 {
            f(finalize_hash(h));
        }
    }

    /// Common tokens are poor keys: nearly every address has them.
    #[inline]
    fn is_common_token(t: &[u8]) -> bool {
        let list: &[&[u8]] = match t.len() {
            2 => &[b"js", b"ad", b"v1", b"v2"],
            3 => &[b"www", b"com", b"css", b"php", b"net", b"org", b"img", b"ads", b"api", b"cdn", b"min", b"web"],
            4 => &[b"http", b"html"],
            5 => &[b"https", b"image", b"media", b"video"],
            6 => &[b"images", b"static", b"assets", b"script"],
            7 => &[b"scripts"],
            _ => return false,
        };
        list.iter().any(|&c| t.eq_ignore_ascii_case(c))
    }

    /// The filter's best index key: a whole token (one a matching address must hold exactly)
    /// chosen to minimize bucket crowding in `map`, breaking ties by length and specificity.
    /// `None` if the pattern has no whole token.
    fn best_token(p: &[u8], anchored_start: bool, anchored_end: bool, map: &TokenMap) -> Option<u32> {
        let mut best: Option<(u32, usize, i32)> = None;
        let first_slash = p.iter().position(|&b| b == b'/');
        let mut i = 0;
        while i < p.len() {
            if TOKEN_LOWER[p[i] as usize] == 0 { i += 1; continue; }
            let start = i;
            while i < p.len() && TOKEN_LOWER[p[i] as usize] != 0 { i += 1; }
            let t = &p[start..i];
            let whole_left = if start == 0 { anchored_start } else { p[start - 1] != b'*' };
            let whole_right = if i == p.len() { anchored_end } else { p[i] != b'*' };
            if !whole_left || !whole_right || t.len() < 2 { continue; }
            let is_common = is_common_token(t);
            let path_bonus = if !is_common && t.len() >= 5 && first_slash.is_some_and(|sl| start > sl) { 3 } else { 0 };
            let tie_score = t.len() as i32 + path_bonus - if is_common { 100 } else { 0 };
            let h = hash(t);
            let base_penalty = if is_common {
                64
            } else if t.len() == 2 {
                6
            } else if t.len() == 3 {
                2
            } else {
                0
            };
            let cost = map.bucket_len(h) + base_penalty;
            if best.is_none_or(|(_, bc, bs)| cost < bc || (cost == bc && tie_score > bs)) {
                best = Some((h, cost, tie_score));
            }
        }
        best.map(|(h, _, _)| h)
    }

    /// Shields' own small list, for before any list is downloaded: the commonest ad and
    /// tracking hosts and ad slots. Written for SexOS (GPL-3.0).

    /// Where Kaleidoscope downloads the full lists from (EasyList and EasyPrivacy,
    /// GPL-3.0 / CC BY-SA 3.0, the same lists Brave and Adblock Plus start from).
    pub const LISTS: &[(&str, &str)] = &[
        ("easylist.txt", "https://raw.githubusercontent.com/easylist/easylist/gh-pages/easylist.txt"),
        ("easyprivacy.txt", "https://raw.githubusercontent.com/easylist/easylist/gh-pages/easyprivacy.txt"),
    ];
}

fn to_base_kind(k: Kind) -> baseline::Kind {
    match k {
        Kind::Document => baseline::Kind::Document,
        Kind::Subdocument => baseline::Kind::Subdocument,
        Kind::Script => baseline::Kind::Script,
        Kind::Stylesheet => baseline::Kind::Stylesheet,
        Kind::Image => baseline::Kind::Image,
        Kind::Font => baseline::Kind::Font,
        Kind::Media => baseline::Kind::Media,
        Kind::Xhr => baseline::Kind::Xhr,
        Kind::WebSocket => baseline::Kind::WebSocket,
        Kind::Ping => baseline::Kind::Ping,
        Kind::Object => baseline::Kind::Object,
        Kind::Other => baseline::Kind::Other,
    }
}

fn assert_verdict_parity(
    base: &baseline::Engine,
    opt: &Engine,
    url: &str,
    page: &str,
    kind: Kind,
    ctx: &str,
) {
    let bv = base.check(&baseline::Request { url, page, kind: to_base_kind(kind) });
    let ov = opt.check(&Request { url, page, kind });
    match (bv, ov) {
        (baseline::Verdict::Pass, Verdict::Pass) => {}
        (baseline::Verdict::Block(bid), Verdict::Block(oid)) => {
            let bt = base.filter_text(bid);
            let ot = opt.filter_text(oid);
            assert!(!bt.is_empty() && !ot.is_empty(), "{ctx}: empty filter text for {url}");
            // If baseline matched an $important rule, optimized must also match an $important rule.
            if bt.contains("important") {
                assert!(
                    ot.contains("important"),
                    "{ctx}: baseline matched $important ({bt}) but opt matched non-important ({ot}) on {url}"
                );
            }
        }
        (baseline::Verdict::Excepted(bid), Verdict::Excepted(oid)) => {
            assert!(!base.filter_text(bid).is_empty() && !opt.filter_text(oid).is_empty());
        }
        _ => panic!(
            "{ctx}: VERDICT MISMATCH on url={url:?} page={page:?} kind={kind:?}: baseline={bv:?} ({:?}) vs opt={ov:?} ({:?})",
            match bv {
                baseline::Verdict::Block(id) | baseline::Verdict::Excepted(id) => base.filter_text(id),
                baseline::Verdict::Pass => "",
            },
            match ov {
                Verdict::Block(id) | Verdict::Excepted(id) => opt.filter_text(id),
                Verdict::Pass => "",
            },
        ),
    }
}

fn assert_counts_parity(base: &baseline::Engine, opt: &Engine, ctx: &str) {
    let bc = base.counts();
    let oc = opt.counts();
    assert_eq!(
        (bc.network, bc.cosmetic, bc.skipped),
        (oc.network, oc.cosmetic, oc.skipped),
        "{ctx}: counts mismatch: baseline={bc:?} vs opt={oc:?}"
    );
}

fn build_easylist_scale(
    net_count: usize,
    bad_count: usize,
    generic_cosmetic: usize,
    generic_off: usize,
    specific_cosmetic: usize,
) -> String {
    let mut s = String::with_capacity((net_count + bad_count + generic_cosmetic + specific_cosmetic) * 40);
    for i in 0..net_count {
        match i % 5 {
            0 => s.push_str(&format!("||tracker{i}.adnet{}.example^\n", i % 97)),
            1 => s.push_str(&format!("||cdn{i}.metrics{}.org^$script,third-party\n", i % 53)),
            2 => s.push_str(&format!("/banner/slot_{i}/img.gif$image\n")),
            3 => s.push_str(&format!(
                "||pixel{i}.telemetry.net/collect?$ping,domain=news{}.com|~clean.news{}.com\n",
                i % 41,
                i % 41
            )),
            _ => s.push_str(&format!("@@||tracker{i}.adnet{}.example/safe/$image\n", i % 97)),
        }
    }
    for i in 0..bad_count {
        let target_idx = (i * 17) % net_count;
        match target_idx % 5 {
            0 => s.push_str(&format!("||tracker{target_idx}.adnet{}.example^$badfilter\n", target_idx % 97)),
            1 => s.push_str(&format!(
                "||cdn{target_idx}.metrics{}.org^$script,third-party,badfilter\n",
                target_idx % 53
            )),
            2 => s.push_str(&format!("/banner/slot_{target_idx}/img.gif$image,badfilter\n")),
            3 => s.push_str(&format!(
                "||pixel{target_idx}.telemetry.net/collect?$ping,domain=news{}.com|~clean.news{}.com,badfilter\n",
                target_idx % 41,
                target_idx % 41
            )),
            _ => s.push_str(&format!(
                "@@||tracker{target_idx}.adnet{}.example/safe/$image,badfilter\n",
                target_idx % 97
            )),
        }
    }
    for i in 0..generic_cosmetic {
        if i % 4 == 0 {
            s.push_str(&format!("###ad-banner-slot-{i}\n"));
        } else if i % 4 == 1 {
            s.push_str(&format!("##.ad-widget-box-{i}\n"));
        } else if i % 4 == 2 {
            s.push_str(&format!("##div.sponsored-card-{i} > a.cta\n"));
        } else {
            s.push_str(&format!("##section#promo-rail-{i} .inner\n"));
        }
    }
    for i in 0..generic_off {
        s.push_str(&format!("#@#.ad-widget-box-{}\n", i * 4 + 1));
    }
    for i in 0..specific_cosmetic {
        let dom = i % 500;
        if i % 10 == 0 {
            s.push_str(&format!("site{dom}.example#@#.ad-widget-box-1\n"));
        } else {
            s.push_str(&format!("site{dom}.example##.site-promo-{i}\n"));
        }
    }
    s
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn parity_exhaustive_network_and_cosmetic_rules() {
    let mut rng = Rng(0x5eed_cafe_1234_9876);
    let hosts = [
        "ads.example.com",
        "tracker.io",
        "doubleclick.net",
        "sub.youtube.com",
        "news.co.uk",
        "shop.news.co.uk",
        "google.fr",
        "google.co.uk",
        "clean.org",
        "localhost",
        "münchen.de",
        "日本語.jp",
        "upper.EXAMPLE.COM",
        "a..b.example",
        "evil.com",
        "ok.evil.com",
        "forced.evil.com",
        "scheme-test.net",
        "ipv6-test.local",
        "analytics.x.com",
    ];
    let paths = [
        "/ads.js",
        "/pagead/js/adsbygoogle.js",
        "/api/stats/ads?ns=yt&v=1",
        "/api/stats/ads",
        "/api/stats/ads#frag",
        "/api/stats/ads2",
        "/safe/banner.png",
        "/banner/mid/img?k=1",
        "/banner/mid/img",
        "/banner/mid/imgs",
        "/collect?v=2&adid=9&b=1",
        "/A/B/CasePath/Item.JS",
        "/a/b/casepath/item.js",
        "/file.swf",
        "/file.swf?q=1",
        "/foo%20bar/baz%2fqux",
        "/%24special$path?a=1#hash",
        "/?q=doubleclick.net",
        "/normal/app.bundle.js",
        "/static/hero.webp",
    ];
    let kinds = [
        Kind::Document,
        Kind::Subdocument,
        Kind::Script,
        Kind::Stylesheet,
        Kind::Image,
        Kind::Font,
        Kind::Media,
        Kind::Xhr,
        Kind::WebSocket,
        Kind::Ping,
        Kind::Object,
        Kind::Other,
    ];

    // Build a rich rule list covering EVERY syntax corner case + 1,200 generated rules.
    let mut rules = String::from(STARTER_LIST);
    rules.push('\n');
    let edge_rules = [
        // Pure domain, single label, malformed dot domains, case-sensitive domain
        "||localhost^",
        "||.dotlead.example^",
        "||dottrail.example.^",
        "||a..b.example^",
        "||evil.com^",
        "||EVIL.COM^$match-case",
        "||ok.evil.com^$image",
        "@@||ok.evil.com^",
        "||forced.evil.com^$important",
        "@@||forced.evil.com^",
        // Host + path / query / port / glob / end anchor / match-case
        "||youtube.com/api/stats/ads^",
        "||youtube.com/api/stats/ads2|",
        "||youtube.com/CasePath/$match-case",
        "||tracker.io?track=1^",
        "||tracker.io:8080/port",
        "||ads.example.com/*banner^$image",
        "||*ads.example.com^",
        // Start / end / pure substr / scheme-token rules
        "|https://scheme-test.net/",
        "|http://scheme-test.net/raw|",
        "|https://",
        "|http://",
        "|*evil.com/wild",
        "swf|$object",
        "&adid=*&",
        "/banner/*/img^$image",
        "/CasePath/$match-case",
        "%20bar/baz%2f",
        // Document / elemhide / generichide exceptions
        "@@||clean.org^$document",
        "@@||news.co.uk^$elemhide",
        "@@||shop.news.co.uk^$generichide",
        "@@||google.fr/search$document,generichide",
        "@@|https://scheme-test.net/trust/$document",
        // Domain / to / third-party / first-party / entity wildcards
        "/collect$domain=news.co.uk|~shop.news.co.uk,third-party",
        "/collect$to=tracker.io|google.*",
        "||news.co.uk^$first-party,script",
        "||news.co.uk^$third-party,image",
        // Hosts file + badfilters (before and after, duplicate, doc exception badfilter)
        "0.0.0.0 hosts-blocked.example",
        "127.0.0.1\thosts-tab.example # comment",
        "0.0.0.0 localhost",
        "||cancel-after.example^$script",
        "||cancel-after.example^$script,badfilter",
        "||cancel-after.example^$script,badfilter",
        "||cancel-before.example^$badfilter",
        "||cancel-before.example^",
        "@@||cancel-doc.example^$document",
        "@@||cancel-doc.example^$document,badfilter",
        // Non-ASCII & malformed & unsupported (skipped)
        "||münchen.de^",
        "||日本語.jp^$domain=google.*|clean.org",
        "/ads[0-9]+\\.js/",
        "||skip.example^$csp=default-src 'none'",
        "||skip.example^$removeparam=utm",
        "||skip.example^$popup",
        "||skip.example^$domain=",
        "||skip.example^$to=~",
        "||*",
        "0.0.0.0 evil.com/path",
        // Cosmetics: generic class, id, always, exception, specific, negated, entity, unicode
        "##.gen-class-a",
        "###gen-id-a",
        "##div[data-ad=\"1\"]",
        "##.ad-one, .ad-two",
        "#@#.gen-class-exempt",
        "##.gen-class-exempt",
        "news.co.uk##.uk-banner",
        "news.co.uk#@#.gen-class-a",
        "~shop.news.co.uk##.not-shop",
        "google.*,clean.org##.entity-ad",
        "münchen.de##.広告-バナー",
        "日本語.jp###réclame",
        "##div:has(.ad)",
        "example.com##+js(nobab)",
        "~##.bad-neg",
    ];
    for r in edge_rules {
        rules.push_str(r);
        rules.push('\n');
    }

    // Add 1,200 procedurally generated rules (network, exceptions, badfilters, cosmetics).
    for i in 0..1_200usize {
        match i % 10 {
            0 => rules.push_str(&format!("||gen{i}.ad{}.example^\n", i % 31)),
            1 => rules.push_str(&format!("||gen{i}.ad{}.example/p/{i}/x^$script,third-party\n", i % 31)),
            2 => rules.push_str(&format!("||gen{i}.ad{}.example?k={i}$image\n", i % 31)),
            3 => rules.push_str(&format!("/subpath_{i}/asset.js$script\n")),
            4 => rules.push_str(&format!("@@||gen{}.ad{}.example/safe/$image\n", i.saturating_sub(4), i.saturating_sub(4) % 31)),
            5 => rules.push_str(&format!("||gen{i}.imp.example^$important,xhr\n")),
            6 => rules.push_str(&format!("@@||gen{i}.imp.example^\n")),
            7 => rules.push_str(&format!("||gen{i}.dom.example^$domain=news.co.uk|~shop.news.co.uk\n")),
            8 => rules.push_str(&format!("##.gen-cos-{i}\n")),
            _ => rules.push_str(&format!("news.co.uk##.site-cos-{i}\n")),
        }
    }
    // Cancel some generated rules with $badfilter
    for i in (0..1_200usize).step_by(30) {
        rules.push_str(&format!("||gen{i}.ad{}.example^$badfilter\n", i % 31));
    }

    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&rules);
    opt.add_list(&rules);
    assert_counts_parity(&base, &opt, "initial_load");

    // Second list load testing persistent applied_badfilters + duplicate badfilters!
    let extra = "||gen0.ad0.example^\n||cancel-after.example^$script\n||cancel-after.example^$script,badfilter\n||fresh-rule.example^$ping\n";
    base.add_list(extra);
    opt.add_list(extra);
    assert_counts_parity(&base, &opt, "second_load");

    // 1. Test 2,500+ URLs across schemes, userinfo, backslashes, trailing dots, ports, IPv6, unicode, fragments.
    let mut test_urls: Vec<(String, String, Kind)> = vec![
        ("https://evil.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://EVIL.COM/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://evil.com./x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://ok.evil.com/x.png".into(), "https://news.co.uk/".into(), Kind::Image),
        ("https://forced.evil.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://good.com@evil.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://evil.com@good.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://evil.com\\good.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://good.com\\@evil.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https:///\\evil.com/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://user:pass@youtube.com/api/stats/ads?a=1".into(), "https://news.co.uk/".into(), Kind::Ping),
        ("https://youtube.com./api/stats/ads".into(), "https://news.co.uk/".into(), Kind::Ping),
        ("https://youtube.com:443/api/stats/ads".into(), "https://news.co.uk/".into(), Kind::Ping),
        ("https://tracker.io:8080/port".into(), "https://news.co.uk/".into(), Kind::Other),
        ("https://tracker.io?track=1&x=2".into(), "https://news.co.uk/".into(), Kind::Other),
        ("https://localhost/foo.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://a..b.example/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://sub..dotlead.example/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://dottrail.example./x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://scheme-test.net/foo".into(), "https://news.co.uk/".into(), Kind::Other),
        ("http://scheme-test.net/raw".into(), "https://news.co.uk/".into(), Kind::Other),
        ("http://scheme-test.net/raw?x=1".into(), "https://news.co.uk/".into(), Kind::Other),
        ("https://scheme-test.net/trust/page".into(), "https://scheme-test.net/trust/page".into(), Kind::Script),
        ("https://[::1]:8080/ads.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("http://[evil.com:1]/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("ws://evil.com/sock".into(), "https://news.co.uk/".into(), Kind::WebSocket),
        ("wss://evil.com/sock".into(), "https://news.co.uk/".into(), Kind::WebSocket),
        ("ftp://evil.com/file".into(), "https://news.co.uk/".into(), Kind::Other),
        ("HTTPS://EVIL.COM/UPPER".into(), "HTTPS://NEWS.CO.UK/".into(), Kind::Script),
        ("javascript:fetch('https://clean.org/')".into(), "javascript:fetch('https://clean.org/')".into(), Kind::Script),
        ("data:text/html,https://clean.org/".into(), "data:text/html,https://clean.org/".into(), Kind::Script),
        ("/relative/path?u=https://clean.org/".into(), "/relative".into(), Kind::Script),
        ("https://evil.com/x.js".into(), "https://clean.org/article".into(), Kind::Script),
        ("https://evil.com/x.js".into(), "https://cancel-doc.example/article".into(), Kind::Script),
        ("https://hosts-blocked.example/a.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://hosts-tab.example/a.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://cancel-after.example/a.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://cancel-before.example/a.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://münchen.de/track.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://日本語.jp/track.js".into(), "https://google.fr/".into(), Kind::Script),
        ("https://日本語.jp/track.js".into(), "https://other.org/".into(), Kind::Script),
        ("https://ads.example.com/foo%20bar/baz%2fqux".into(), "https://news.co.uk/".into(), Kind::Other),
        ("https://clean-site.org/foo%20bar/baz%2fqux".into(), "https://news.co.uk/".into(), Kind::Other),
        ("https://gen0.ad0.example/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://gen10.ad10.example/x.js".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://gen11.ad11.example/p/11/x?a=1".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://gen12.ad12.example?k=12".into(), "https://news.co.uk/".into(), Kind::Image),
        ("https://gen5.imp.example/x".into(), "https://news.co.uk/".into(), Kind::Xhr),
        ("https://gen7.dom.example/x".into(), "https://news.co.uk/".into(), Kind::Script),
        ("https://gen7.dom.example/x".into(), "https://shop.news.co.uk/".into(), Kind::Script),
        ("https://fresh-rule.example/p".into(), "https://news.co.uk/".into(), Kind::Ping),
    ];

    for _ in 0..2_500 {
        let scheme = match rng.usize(6) {
            0 => "http://",
            1 => "HTTPS://",
            2 => "ws://",
            _ => "https://",
        };
        let host = if rng.usize(3) == 0 {
            let idx = rng.usize(1_200);
            format!("sub.gen{idx}.ad{}.example", idx % 31)
        } else {
            hosts[rng.usize(hosts.len())].to_string()
        };
        let port = if rng.usize(8) == 0 { ":8443" } else { "" };
        let dot = if rng.usize(10) == 0 { "." } else { "" };
        let path = if rng.usize(4) == 0 {
            format!("/subpath_{}/asset.js", rng.usize(1_200))
        } else {
            paths[rng.usize(paths.len())].to_string()
        };
        let url = format!("{scheme}{host}{dot}{port}{path}");
        let page_host = hosts[rng.usize(hosts.len())];
        let page = format!("https://{page_host}/page/{}", rng.usize(20));
        let kind = kinds[rng.usize(kinds.len())];
        test_urls.push((url, page, kind));
    }

    for (i, (url, page, kind)) in test_urls.iter().enumerate() {
        assert_verdict_parity(&base, &opt, url, page, *kind, &format!("case#{i}"));
        assert_eq!(
            base.page_exceptions(page),
            opt.page_exceptions(page),
            "page_exceptions mismatch on {page}"
        );
        assert_eq!(
            baseline::Kind::guess(url).name(),
            Kind::guess(url).name(),
            "Kind::guess mismatch on {url}"
        );
    }

    // 2. Exhaustive cosmetic parity across pages, classes, IDs, exceptions, entities, unicode.
    let cos_pages = [
        "https://news.co.uk/article",
        "https://www.news.co.uk/article",
        "https://shop.news.co.uk/cart",
        "https://google.fr/search?q=1",
        "https://images.google.co.uk/search",
        "https://clean.org/home",
        "https://münchen.de/home",
        "https://日本語.jp/home",
        "https://other.example/page",
        "not-a-url",
    ];
    let classes = ["gen-class-a", "gen-class-exempt", "ad-one", "gen-cos-8", "gen-cos-118", "missing", ""];
    let ids = ["gen-id-a", "missing-id", ""];
    let has_c = |c: &str| classes.contains(&c);
    let has_i = |id: &str| ids.contains(&id);
    for page in cos_pages {
        assert_eq!(base.hidden(page, &has_c, &has_i), opt.hidden(page, &has_c, &has_i), "hidden({page})");
        assert_eq!(base.hidden_for(page, &classes, &ids), opt.hidden_for(page, &classes, &ids), "hidden_for({page})");
        assert_eq!(base.css(page, &has_c, &has_i), opt.css(page, &has_c, &has_i), "css({page})");
        assert_eq!(base.css_for(page, &classes, &ids), opt.css_for(page, &classes, &ids), "css_for({page})");
    }
}

#[test]
fn parity_swar_token_boundary_and_special_bytes() {
    // Verify token scanning around every single ASCII & non-ASCII byte (especially `%`, `$`, `&`, `#`, `0-9`, `A-Z`, `a-z`)
    // produces 100% identical results to baseline across all 8 byte-lane alignments.
    let mut rules = String::new();
    for tok in ["ab", "abc", "abcd", "abcdefg", "abcdefgh", "abcdefghi", "a%20b", "0123456789", "tok%2fend"] {
        rules.push_str(tok);
        rules.push('\n');
    }
    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&rules);
    opt.add_list(&rules);

    let seps = ['/', '?', '&', '=', '$', '-', '_', '.', ':', ';', '@', '!', '~', '#', 'é'];
    let toks = ["ab", "AB", "abc", "ABC", "a%20b", "A%20B", "a%20$b", "a%$b", "tok%2Fend", "0123456789", "x", "zz"];
    for pad in 0..8usize {
        let prefix = format!("https://x.com/{}", "z".repeat(pad));
        for &s1 in &seps {
            for &t in &toks {
                for &s2 in &['/', '$', '&', '#', '?'] {
                    let url = format!("{prefix}{s1}{t}{s2}tail");
                    assert_verdict_parity(&base, &opt, &url, "https://p.org/", Kind::Other, "swar_align");
                }
            }
        }
    }
}

#[test]
fn parity_easylist_scale_25k_differential() {
    let list = build_easylist_scale(25_000, 1_000, 15_000, 100, 5_000);
    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&list);
    opt.add_list(&list);
    assert_counts_parity(&base, &opt, "easylist_25k");

    let page = "https://www.news5.com/article";
    let clean_page = "https://clean.news5.com/article";
    for i in (0..25_000).step_by(37) {
        let u0 = format!("https://tracker{i}.adnet{}.example/x.js", i % 97);
        let u1 = format!("https://cdn{i}.metrics{}.org/app.js", i % 53);
        let u2 = format!("https://host.org/banner/slot_{i}/img.gif");
        let u3 = format!("https://pixel{i}.telemetry.net/collect?v=1");
        let u4 = format!("https://tracker{i}.adnet{}.example/safe/ok.png", i % 97);
        assert_verdict_parity(&base, &opt, &u0, page, Kind::Script, "el_0");
        assert_verdict_parity(&base, &opt, &u1, page, Kind::Script, "el_1");
        assert_verdict_parity(&base, &opt, &u2, page, Kind::Image, "el_2");
        assert_verdict_parity(&base, &opt, &u3, page, Kind::Ping, "el_3_hit");
        assert_verdict_parity(&base, &opt, &u3, clean_page, Kind::Ping, "el_3_neg");
        assert_verdict_parity(&base, &opt, &u4, page, Kind::Image, "el_4_exc");
    }
}

#[test]
fn parity_knuth_backward_shift_badfilter_stress() {
    // Stress-test in-place backward-shift deletion across small/medium/large tables,
    // multi-rule overflow buckets, wraparound clusters, and 10%/50%/90%/100% kill waves.
    let mut rules = String::new();
    for i in 0..300usize {
        rules.push_str(&format!("||d{i}.z.example^\n"));
        rules.push_str(&format!("/tok{i}/x.js$script\n"));
        rules.push_str(&format!("@@||doc{i}.z.example^$document\n"));
    }
    // Multi-rule overflow buckets (same domain, different options/kinds)
    for k in ["script", "image", "xhr", "ping"] {
        rules.push_str(&format!("||shared.z.example^${k}\n"));
    }
    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&rules);
    opt.add_list(&rules);
    assert_counts_parity(&base, &opt, "bf_init");

    let waves: &[&[usize]] = &[
        &(0..300).step_by(10).collect::<Vec<_>>(),
        &(0..300).step_by(2).collect::<Vec<_>>(),
        &(0..270).collect::<Vec<_>>(),
        &(0..300).collect::<Vec<_>>(),
    ];
    for (w_idx, kill_ids) in waves.iter().enumerate() {
        let mut bf = String::new();
        for &i in *kill_ids {
            bf.push_str(&format!("||d{i}.z.example^$badfilter\n"));
            bf.push_str(&format!("/tok{i}/x.js$script,badfilter\n"));
            bf.push_str(&format!("@@||doc{i}.z.example^$document,badfilter\n"));
        }
        if w_idx == 1 {
            bf.push_str("||shared.z.example^$image,badfilter\n||shared.z.example^$xhr,badfilter\n");
        } else if w_idx == 3 {
            bf.push_str("||shared.z.example^$script,badfilter\n||shared.z.example^$ping,badfilter\n");
        }
        base.add_list(&bf);
        opt.add_list(&bf);
        assert_counts_parity(&base, &opt, &format!("bf_wave_{w_idx}"));
        for i in 0..300usize {
            let ud = format!("https://d{i}.z.example/a.js");
            let ut = format!("https://clean.example/tok{i}/x.js");
            let pd = format!("https://doc{i}.z.example/");
            assert_verdict_parity(&base, &opt, &ud, "https://p.org/", Kind::Script, "bf_d");
            assert_verdict_parity(&base, &opt, &ut, "https://p.org/", Kind::Script, "bf_t");
            assert_eq!(base.page_exceptions(&pd), opt.page_exceptions(&pd), "bf_doc_{w_idx}_{i}");
        }
        for kind in [Kind::Script, Kind::Image, Kind::Xhr, Kind::Ping] {
            assert_verdict_parity(&base, &opt, "https://shared.z.example/x", "https://p.org/", kind, "bf_shared");
        }
    }
}

#[test]
fn bench_before_after_moonshot() {
    let is_dbg = cfg!(debug_assertions);
    // 1. Starter 200-URL realistic workload
    let mut base_starter = baseline::Engine::new();
    let mut opt_starter = Engine::new();
    base_starter.add_list(STARTER_LIST);
    opt_starter.add_list(STARTER_LIST);

    let yt_page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    let x_page = "https://x.com/home";
    let wiki_page = "https://en.wikipedia.org/wiki/Rust_(programming_language)";
    let starter_urls: Vec<(&str, &str, Kind)> = vec![
        ("https://www.youtube.com/youtubei/v1/player?key=AIzaSyTestKey&prettyPrint=false", yt_page, Kind::Xhr),
        ("https://rr1---sn-4g5e6nze.googlevideo.com/videoplayback?expire=1735000000&itag=248&mime=video%2Fwebm&range=0-1048575", yt_page, Kind::Media),
        ("https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg?sqp=-oaymwEcCNACELwBSFXyq4qpAw4IARUAAIhCGAFwAcABBg==", yt_page, Kind::Image),
        ("https://www.youtube.com/s/desktop/a1b2c3d4/jsbin/desktop_polymer.vflset/desktop_polymer.js", yt_page, Kind::Script),
        ("https://www.youtube.com/api/stats/ads?ns=yt&el=detailpage&cpn=abc123", yt_page, Kind::Ping),
        ("https://www.youtube.com/pagead/interaction/?ai=Ctest&label=videoplaytime", yt_page, Kind::Ping),
        ("https://googleads.g.doubleclick.net/pagead/id?slf_rd=1", yt_page, Kind::Xhr),
        ("https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js", yt_page, Kind::Script),
        ("https://www.google-analytics.com/analytics.js", yt_page, Kind::Script),
        ("https://x.com/i/api/graphql/AbCdEf123456/HomeTimeline?variables=%7B%22count%22%3A20%7D", x_page, Kind::Xhr),
        ("https://abs.twimg.com/responsive-web/client-web/main.8a7b6c5d.js", x_page, Kind::Script),
        ("https://pbs.twimg.com/media/GTestMediaImage01.jpg?format=jpg&name=medium", x_page, Kind::Image),
        ("https://ads-api.x.com/0/measurement/events", x_page, Kind::Xhr),
        ("https://analytics.x.com/i/adsct?bci=3&eci=2", x_page, Kind::Image),
        ("https://sb.scorecardresearch.com/beacon.js", x_page, Kind::Script),
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=startup&only=scripts&raw=1", wiki_page, Kind::Script),
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/d/d5/Rust_programming_language_black_logo.svg/220px-Rust_programming_language_black_logo.svg.png", wiki_page, Kind::Image),
        ("https://cdn.segment.com/analytics.js/v1/abc/analytics.min.js", wiki_page, Kind::Script),
        ("https://static.hotjar.com/c/hotjar-123456.js?sv=6", wiki_page, Kind::Script),
        ("https://c.amazon-adsystem.com/aax2/apstag.js", wiki_page, Kind::Script),
    ];

    let starter_iters = if is_dbg { 20usize } else { 5_000usize };
    let t0 = Instant::now();
    let mut b_sum = 0usize;
    for _ in 0..starter_iters {
        for &(u, p, k) in &starter_urls {
            b_sum += black_box(base_starter.check(black_box(&baseline::Request { url: u, page: p, kind: to_base_kind(k) })).blocked()) as usize;
        }
    }
    let base_starter_ns = t0.elapsed().as_nanos() as f64 / (starter_iters * starter_urls.len()) as f64;

    let t1 = Instant::now();
    let mut o_sum = 0usize;
    for _ in 0..starter_iters {
        for &(u, p, k) in &starter_urls {
            o_sum += black_box(opt_starter.check(black_box(&Request { url: u, page: p, kind: k })).blocked()) as usize;
        }
    }
    let opt_starter_ns = t1.elapsed().as_nanos() as f64 / (starter_iters * starter_urls.len()) as f64;
    assert_eq!(b_sum, o_sum);

    // 2. EasyList-scale (25k net + 1k badfilter + 20k cosmetic) load benchmarks
    let n_net = if is_dbg { 1_000 } else { 25_000 };
    let n_bad = if is_dbg { 100 } else { 1_000 };
    let n_gcos = if is_dbg { 1_000 } else { 15_000 };
    let n_scos = if is_dbg { 500 } else { 5_000 };
    let list_net_bad = build_easylist_scale(n_net, n_bad, 0, 0, 0);
    let list_cosmetic = build_easylist_scale(0, 0, n_gcos, 100, n_scos);
    let list_full = build_easylist_scale(n_net, n_bad, n_gcos, 100, n_scos);

    let mut base_bad_us = u128::MAX;
    let mut opt_bad_us = u128::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_net_bad));
        base_bad_us = base_bad_us.min(t.elapsed().as_micros());
        black_box(e.counts());

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_net_bad));
        opt_bad_us = opt_bad_us.min(t.elapsed().as_micros());
        black_box(e.counts());
    }

    let mut base_cos_us = u128::MAX;
    let mut opt_cos_us = u128::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_cosmetic));
        base_cos_us = base_cos_us.min(t.elapsed().as_micros());
        black_box(e.counts());

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_cosmetic));
        opt_cos_us = opt_cos_us.min(t.elapsed().as_micros());
        black_box(e.counts());
    }

    let mut base_full_us = u128::MAX;
    let mut opt_full_us = u128::MAX;
    let mut base_full = baseline::Engine::new();
    let mut opt_full = Engine::new();
    for _ in 0..3 {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_full));
        base_full_us = base_full_us.min(t.elapsed().as_micros());
        base_full = e;

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_full));
        opt_full_us = opt_full_us.min(t.elapsed().as_micros());
        opt_full = e;
    }
    assert_counts_parity(&base_full, &opt_full, "bench_full");

    // 3. 25k-rule network check: mixed, clean-only, and image-path (forces SWAR token scan)
    let page = "https://www.site42.example/article/123";
    let mixed_urls = [
        ("https://tracker100.adnet3.example/x.js", Kind::Script),
        ("https://cdn501.metrics24.org/app.js", Kind::Script),
        ("https://clean.example.org/assets/main.bundle.js", Kind::Script),
        ("https://cdn.jsdelivr.net/npm/lib/index.min.js", Kind::Script),
        ("https://static.example.org/images/hero-banner.webp", Kind::Image),
        ("https://pixel303.telemetry.net/collect?v=2", Kind::Ping),
    ];
    let clean_urls = [
        ("https://clean.example.org/assets/main.bundle.js?v=20261231&chunk=42", Kind::Script),
        ("https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js", Kind::Script),
        ("https://static.example.org/images/hero-banner-large-2048px.webp", Kind::Image),
        ("https://api.example.org/v2/feed/articles?limit=25&offset=50&sort=recent", Kind::Xhr),
        ("https://fonts.gstatic.com/s/inter/v13/UcCO3FwrK3iLTeHuS_fvQtMwCp50KnMw2boKoduKmMEVuLyfAZ9hiA.woff2", Kind::Font),
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Example.jpg/640px-Example.jpg", Kind::Image),
    ];

    let check_iters = if is_dbg { 50usize } else { 10_000usize };
    let t = Instant::now();
    let mut bm = 0usize;
    for _ in 0..check_iters {
        for &(u, k) in &mixed_urls {
            bm += black_box(base_full.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
        }
    }
    let base_25k_mixed_ns = t.elapsed().as_nanos() as f64 / (check_iters * mixed_urls.len()) as f64;

    let t = Instant::now();
    let mut om = 0usize;
    for _ in 0..check_iters {
        for &(u, k) in &mixed_urls {
            om += black_box(opt_full.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
        }
    }
    let opt_25k_mixed_ns = t.elapsed().as_nanos() as f64 / (check_iters * mixed_urls.len()) as f64;
    assert_eq!(bm, om);

    let t = Instant::now();
    let mut bc = 0usize;
    for _ in 0..check_iters {
        for &(u, k) in &clean_urls {
            bc += black_box(base_full.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
        }
    }
    let base_25k_clean_ns = t.elapsed().as_nanos() as f64 / (check_iters * clean_urls.len()) as f64;

    let t = Instant::now();
    let mut oc = 0usize;
    for _ in 0..check_iters {
        for &(u, k) in &clean_urls {
            oc += black_box(opt_full.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
        }
    }
    let opt_25k_clean_ns = t.elapsed().as_nanos() as f64 / (check_iters * clean_urls.len()) as f64;
    assert_eq!(bc, oc);

    // 4. hidden_for (200 classes + 50 IDs against 20k cosmetic rules)
    let mut page_classes: Vec<String> = (0..195).map(|i| format!("app-layout-class-{i}")).collect();
    page_classes.extend([
        "ad-widget-box-1".into(),
        "ad-widget-box-5".into(),
        "ad-widget-box-9997".into(),
        "sponsored-card-4002".into(),
        "sponsored-card-14002".into(),
    ]);
    let page_class_refs: Vec<&str> = page_classes.iter().map(String::as_str).collect();
    let mut page_ids: Vec<String> = (0..47).map(|i| format!("app-root-node-{i}")).collect();
    page_ids.extend([
        "ad-banner-slot-0".into(),
        "ad-banner-slot-8000".into(),
        "promo-rail-12003".into(),
    ]);
    let page_id_refs: Vec<&str> = page_ids.iter().map(String::as_str).collect();
    assert_eq!(
        base_full.hidden_for(page, &page_class_refs, &page_id_refs),
        opt_full.hidden_for(page, &page_class_refs, &page_id_refs)
    );

    let hid_iters = if is_dbg { 50usize } else { 5_000usize };
    let t = Instant::now();
    let mut bh = 0usize;
    for _ in 0..hid_iters {
        bh += black_box(base_full.hidden_for(black_box(page), black_box(&page_class_refs), black_box(&page_id_refs))).len();
    }
    let base_hidden_ns = t.elapsed().as_nanos() as f64 / hid_iters as f64;

    let t = Instant::now();
    let mut oh = 0usize;
    for _ in 0..hid_iters {
        oh += black_box(opt_full.hidden_for(black_box(page), black_box(&page_class_refs), black_box(&page_id_refs))).len();
    }
    let opt_hidden_ns = t.elapsed().as_nanos() as f64 / hid_iters as f64;
    assert_eq!(bh, oh);

    // 5. page_exceptions with 2,000 $document/$elemhide rules
    let mut doc_list = String::new();
    for i in 0..2_000 {
        doc_list.push_str(&format!("@@||trusted{i}.site{}.org^$document\n", i % 50));
    }
    let mut base_doc = baseline::Engine::new();
    let mut opt_doc = Engine::new();
    base_doc.add_list(&doc_list);
    opt_doc.add_list(&doc_list);
    let doc_pages = [
        "https://www.trusted42.site42.org/article/long/path/with/many/segments?a=1&b=2&c=3",
        "https://untrusted.example.com/article/long/path/with/many/segments?a=1&b=2&c=3",
    ];
    let doc_iters = if is_dbg { 50usize } else { 20_000usize };
    let t = Instant::now();
    let mut bd = 0usize;
    for _ in 0..doc_iters {
        for &p in &doc_pages {
            bd += black_box(base_doc.page_exceptions(black_box(p)).0) as usize;
        }
    }
    let base_doc_ns = t.elapsed().as_nanos() as f64 / (doc_iters * doc_pages.len()) as f64;

    let t = Instant::now();
    let mut od = 0usize;
    for _ in 0..doc_iters {
        for &p in &doc_pages {
            od += black_box(opt_doc.page_exceptions(black_box(p)).0) as usize;
        }
    }
    let opt_doc_ns = t.elapsed().as_nanos() as f64 / (doc_iters * doc_pages.len()) as f64;
    assert_eq!(bd, od);

    // 6. 50,000-entry hosts blocklist load & check (real-world DNS/hosts ad-blocking workload)
    let n_hosts = if is_dbg { 2_000usize } else { 50_000usize };
    let mut hosts_list = String::with_capacity(n_hosts * 34);
    for i in 0..n_hosts {
        hosts_list.push_str(&format!("0.0.0.0 tracker{i}.adhost{}.example\n", i % 251));
    }
    let mut base_hosts_load_us = u128::MAX;
    let mut opt_hosts_load_us = u128::MAX;
    let mut base_hosts = baseline::Engine::new();
    let mut opt_hosts = Engine::new();
    for _ in 0..2 {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&hosts_list));
        base_hosts_load_us = base_hosts_load_us.min(t.elapsed().as_micros());
        base_hosts = e;

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&hosts_list));
        opt_hosts_load_us = opt_hosts_load_us.min(t.elapsed().as_micros());
        opt_hosts = e;
    }
    assert_counts_parity(&base_hosts, &opt_hosts, "hosts_50k");
    let hosts_urls = [
        ("https://sub.tracker12345.adhost46.example/very/long/path/with/many/query/params?a=1&b=2&c=3&d=4&e=5", Kind::Script),
        ("https://clean.wikipedia.org/wiki/Rust_(programming_language)?section=12&action=view&lang=en&theme=dark", Kind::Script),
        ("https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js?integrity=sha256-abcdef123456", Kind::Script),
        ("https://tracker49999.adhost50.example/pixel.gif?uid=0123456789abcdef&ts=1735000000", Kind::Image),
    ];
    let hosts_iters = if is_dbg { 50usize } else { 20_000usize };
    let t = Instant::now();
    let mut bho = 0usize;
    for _ in 0..hosts_iters {
        for &(u, k) in &hosts_urls {
            bho += black_box(base_hosts.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
        }
    }
    let base_hosts_check_ns = t.elapsed().as_nanos() as f64 / (hosts_iters * hosts_urls.len()) as f64;

    let t = Instant::now();
    let mut oho = 0usize;
    for _ in 0..hosts_iters {
        for &(u, k) in &hosts_urls {
            oho += black_box(opt_hosts.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
        }
    }
    let opt_hosts_check_ns = t.elapsed().as_nanos() as f64 / (hosts_iters * hosts_urls.len()) as f64;
    assert_eq!(bho, oho);

    // 7. Third-party tracker burst (tests 2-label PSL short-circuit on `$third-party` rules)
    let tp_urls = [
        ("https://static.hotjar.com/c/hotjar-123456.js?sv=6&site=abc", wiki_page, Kind::Script),
        ("https://cdn.segment.com/analytics.js/v1/abc/analytics.min.js", yt_page, Kind::Script),
        ("https://api.mixpanel.com/track/?data=eyJldmVudCI6InZpZXcifQ==", x_page, Kind::Xhr),
        ("https://us.i.posthog.com/static/array.js?v=1.2.3", wiki_page, Kind::Script),
        ("https://www.clarity.ms/tag/test1234?ref=home", yt_page, Kind::Script),
    ];
    let tp_iters = if is_dbg { 50usize } else { 20_000usize };
    let t = Instant::now();
    let mut btp = 0usize;
    for _ in 0..tp_iters {
        for &(u, p, k) in &tp_urls {
            btp += black_box(base_starter.check(black_box(&baseline::Request { url: u, page: p, kind: to_base_kind(k) })).blocked()) as usize;
        }
    }
    let base_tp_ns = t.elapsed().as_nanos() as f64 / (tp_iters * tp_urls.len()) as f64;

    let t = Instant::now();
    let mut otp = 0usize;
    for _ in 0..tp_iters {
        for &(u, p, k) in &tp_urls {
            otp += black_box(opt_starter.check(black_box(&Request { url: u, page: p, kind: k })).blocked()) as usize;
        }
    }
    let opt_tp_ns = t.elapsed().as_nanos() as f64 / (tp_iters * tp_urls.len()) as f64;
    assert_eq!(btp, otp);

    println!("=== SEX-SHIELDS MOONSHOT BEFORE -> AFTER ===");
    println!("hosts_50k_check:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_hosts_check_ns, opt_hosts_check_ns, base_hosts_check_ns / opt_hosts_check_ns);
    println!("hosts_50k_load:      {:>7} us     -> {:>7} us      ({:.2}x)", base_hosts_load_us, opt_hosts_load_us, base_hosts_load_us as f64 / opt_hosts_load_us as f64);
    println!("third_party_burst:   {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_tp_ns, opt_tp_ns, base_tp_ns / opt_tp_ns);
    println!("page_exc_2k:         {:>7.1} ns/pg  -> {:>7.1} ns/pg   ({:.2}x)", base_doc_ns, opt_doc_ns, base_doc_ns / opt_doc_ns);
    println!("check_25k_clean:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_25k_clean_ns, opt_25k_clean_ns, base_25k_clean_ns / opt_25k_clean_ns);
    println!("check_25k_mixed:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_25k_mixed_ns, opt_25k_mixed_ns, base_25k_mixed_ns / opt_25k_mixed_ns);
    println!("starter_200_check:   {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_starter_ns, opt_starter_ns, base_starter_ns / opt_starter_ns);
    println!("hidden_for_20k:      {:>7.1} ns/pg  -> {:>7.1} ns/pg   ({:.2}x)", base_hidden_ns, opt_hidden_ns, base_hidden_ns / opt_hidden_ns);
    println!("load_25k_1kbad:      {:>7} us     -> {:>7} us      ({:.2}x)", base_bad_us, opt_bad_us, base_bad_us as f64 / opt_bad_us as f64);
    println!("load_20k_cosmetic:   {:>7} us     -> {:>7} us      ({:.2}x)", base_cos_us, opt_cos_us, base_cos_us as f64 / opt_cos_us as f64);
    println!("load_45k_full:       {:>7} us     -> {:>7} us      ({:.2}x)", base_full_us, opt_full_us, base_full_us as f64 / opt_full_us as f64);
}
