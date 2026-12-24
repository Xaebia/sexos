// SPDX-License-Identifier: GPL-3.0-only
//! Shields: ad and tracker blocking for SexOS programs, without any I/O.
//!
//! Reads filter lists in the Adblock Plus / uBlock Origin syntax that EasyList and
//! EasyPrivacy are written in, and answers two questions:
//!
//! * may this request go out? ([`Engine::check`]): network filters (`||ads.example^`,
//!   `/banner/*$image,third-party`, `@@` exceptions, `$domain=`, `$important`), found
//!   through an open-addressed token index with zero per-request heap allocations on
//!   the hot path;
//! * what should a page hide? ([`Engine::hidden`], [`Engine::css`]): element hiding
//!   (`##.ad-slot`, `example.com##.promo`, `#@#` exceptions). Generic selectors are
//!   kept by the class or id they need, so only those whose class or id is on the
//!   page are sent to its style sheets.
//!
//! Kaleidoscope uses it for every request a page makes, Qupid for the media requests
//! it makes. Both own their lists and settings; this crate only decides.
//!
//! Filters this engine can't honour exactly (regular expressions, `$csp`,
//! `$removeparam`, procedural cosmetics such as `:has-text()`, scriptlets) are left
//! out and counted in [`Engine::skipped`], never guessed at: a guessed filter blocks
//! the wrong things.
#![no_std]

extern crate alloc;

#[cfg(test)]
mod tests;

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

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
            match e.strip_prefix('~') { Some(n) => d.off.push(n.to_ascii_lowercase()), None => d.on.push(e.to_ascii_lowercase()) }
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
    if let Some(base) = d.strip_suffix(".*") {
        let Some(suffix) = psl::suffix_str(host) else { return false };
        let Some(rest) = host.strip_suffix(suffix).and_then(|r| r.strip_suffix('.')) else { return false };
        return rest == base || rest.ends_with(base) && rest.as_bytes()[rest.len() - base.len() - 1] == b'.';
    }
    host == d || host.len() > d.len() && host.ends_with(d) && host.as_bytes()[host.len() - d.len() - 1] == b'.'
}

/// High bit in `Slot::val` indicates `val & !MULTI_BIT` indexes `TokenMap::overflow`.
const MULTI_BIT: u32 = 0x8000_0000;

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

    fn insert(&mut self, key: u32, id: u32) {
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
                    let oidx = self.overflow.len() as u32;
                    self.overflow.push(vec![s.val, id]);
                    self.slots[idx].val = MULTI_BIT | oidx;
                } else {
                    let list = &mut self.overflow[(s.val & !MULTI_BIT) as usize];
                    if !list.contains(&id) { list.push(id); }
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

    fn retain_ids(&mut self, dead: &[u32]) {
        if self.len == 0 { return; }
        let old_slots = core::mem::take(&mut self.slots);
        let old_overflow = core::mem::take(&mut self.overflow);
        self.len = 0;
        for s in old_slots {
            if s.key == 0 { continue; }
            if s.val & MULTI_BIT == 0 {
                if !dead.contains(&s.val) {
                    self.insert(s.key, s.val);
                }
            } else {
                for &id in &old_overflow[(s.val & !MULTI_BIT) as usize] {
                    if !dead.contains(&id) {
                        self.insert(s.key, id);
                    }
                }
            }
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
struct Specific { domains: Domains, selector: String, exception: bool }

/// Filter counts, for a settings page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts { pub network: usize, pub cosmetic: usize, pub skipped: usize }

/// The filters of every list added, ready to answer.
#[derive(Default)]
pub struct Engine {
    nets: Vec<Net>,
    /// Network filters by the hash of their rarest-looking token.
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
    /// Generic hiding selectors keyed by a class (`.x`) or id (`#x`) they need.
    generic_keyed: BTreeMap<String, Vec<String>>,
    /// Generic hiding selectors that need no particular class or id.
    generic_always: Vec<String>,
    /// Generic selectors excepted everywhere (`#@#.x`).
    generic_off: Vec<String>,
    /// Hiding rules naming sites, by each site named (`google.*` kept as written).
    specific: Vec<Specific>,
    specific_by_domain: BTreeMap<String, Vec<u32>>,
    has_specific_entity: bool,
    /// Hiding rules naming only sites they don't apply on (`~a.com##.x`).
    specific_negated: Vec<u32>,
    counts: Counts,
    badfilters: Vec<String>,
}

const SEPARATORS: &[&str] = &["#@?#", "#@$#", "#@#", "#?#", "#$#", "#%#", "##"];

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
        // Hosts file lines: `0.0.0.0 tracker.example`.
        if let Some(host) = line.strip_prefix("0.0.0.0 ").or_else(|| line.strip_prefix("127.0.0.1 ")) {
            let host = host.split('#').next().unwrap_or("").trim();
            if host.is_empty() || host.contains(char::is_whitespace) || host == "localhost" || host == "0.0.0.0" { return false; }
            let mut f = String::from("||");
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

    fn keep_text(&mut self, text: &str) -> u32 {
        self.texts.push_str(text);
        self.text_ends.push(self.texts.len() as u32);
        self.text_ends.len() as u32 - 1
    }

    /// The text of the filter a [`Verdict`] names.
    pub fn filter_text(&self, id: u32) -> &str {
        let net = &self.nets[id as usize];
        let i = net.text as usize;
        let start = if i == 0 { 0 } else { self.text_ends[i - 1] as usize };
        &self.texts[start..self.text_ends[i] as usize]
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
                    ("domain" | "from", false) => f.domains = Domains::parse(value.unwrap_or(""), '|'),
                    ("to", false) => f.to = Domains::parse(value.unwrap_or(""), '|'),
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
            let kept: Vec<&str> = options.unwrap_or("").split(',').filter(|o| o.trim() != "badfilter").collect();
            if !kept.is_empty() { target.push('$'); target.push_str(&kept.join(",")); }
            self.badfilters.push(target);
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
        if pattern.is_empty() && f.domains.is_empty() && f.to.is_empty() && f.third.is_none() && !(f.elemhide || f.generichide) { return false; }
        f.pattern = if f.match_case { Vec::from(pattern.as_bytes()) } else { pattern.as_bytes().to_ascii_lowercase() };
        let token = best_token(&f.pattern, f.host_anchor || f.start_anchor, f.end_anchor);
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
        let id = self.nets.len() as u32;
        let is_doc_exc = f.exception && (f.kinds & Kind::Document as u16) != 0;
        let is_net_rule = !f.exception || (f.kinds & ALL_BUT_DOCUMENT) != 0;
        if is_doc_exc {
            self.has_doc_exceptions = true;
            match token {
                Some(t) => self.doc_index.insert(t, id),
                None => self.doc_untokened.push(id),
            }
        }
        if is_net_rule {
            if f.exception { self.has_net_exceptions = true; }
            match token {
                Some(t) => self.index.insert(t, id),
                None => self.untokened.push(id),
            }
        }
        f.text = self.keep_text(line);
        self.nets.push(f);
        self.counts.network += 1;
        true
    }

    fn apply_badfilters(&mut self) {
        if self.badfilters.is_empty() { return; }
        let bad = core::mem::take(&mut self.badfilters);
        let dead: Vec<u32> = (0..self.nets.len() as u32)
            .filter(|&i| !self.nets[i as usize].dead && bad.iter().any(|b| b == self.filter_text(i)))
            .collect();
        if dead.is_empty() { return; }
        for &id in &dead { self.nets[id as usize].dead = true; }
        self.index.retain_ids(&dead);
        self.untokened.retain(|i| !dead.contains(i));
        self.doc_index.retain_ids(&dead);
        self.doc_untokened.retain(|i| !dead.contains(i));
        self.has_doc_exceptions = !self.doc_index.is_empty() || !self.doc_untokened.is_empty();
        let mut has_net_exc = false;
        self.index.for_each_id(|id| { if self.nets[id as usize].exception { has_net_exc = true; } });
        for &id in &self.untokened { if self.nets[id as usize].exception { has_net_exc = true; } }
        self.has_net_exceptions = has_net_exc;
        self.counts.network -= dead.len();
    }

    fn add_cosmetic(&mut self, domains: &str, sep: &str, selector: &str) -> bool {
        let exception = sep.starts_with("#@");
        // Procedural (`#?#`), style injection (`#$#`), scriptlets and HTML filters.
        if sep != "##" && sep != "#@#" { return false; }
        let selector = selector.trim();
        if selector.is_empty() || selector.starts_with("+js(") || selector.starts_with('^') || !plain_selector(selector) { return false; }
        let domains = Domains::parse(domains, ',');
        self.counts.cosmetic += 1;
        if domains.is_empty() {
            if exception { self.generic_off.push(String::from(selector)); return true; }
            match selector_key(selector) {
                Some(key) => self.generic_keyed.entry(key).or_default().push(String::from(selector)),
                None => self.generic_always.push(String::from(selector)),
            }
            return true;
        }
        let id = self.specific.len() as u32;
        if domains.on.is_empty() { self.specific_negated.push(id); }
        for d in &domains.on {
            if d.ends_with(".*") { self.has_specific_entity = true; }
            self.specific_by_domain.entry(d.clone()).or_default().push(id);
        }
        self.specific.push(Specific { domains, selector: String::from(selector), exception });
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

    /// The selectors to hide on `page`, given which classes and ids its document has.
    pub fn hidden<'a>(&'a self, page: &str, has_class: &dyn Fn(&str) -> bool, has_id: &dyn Fn(&str) -> bool) -> Vec<&'a str> {
        let Some(url) = ParsedUrl::parse(page) else { return Vec::new() };
        let (_, no_hiding, no_generic) = if self.has_doc_exceptions {
            self.page_exceptions_parsed(&url)
        } else {
            (false, false, false)
        };
        if no_hiding { return Vec::new() };
        let host_buf = HostBuf::from_raw(url.raw_host());
        let host = host_buf.as_str();
        let mut out: Vec<&str> = Vec::new();
        let mut unhide: Vec<&str> = self.generic_off.iter().map(String::as_str).collect();
        // Site rules: every suffix of the host, and the `name.*` forms.
        let mut ids: Vec<u32> = self.specific_negated.clone();
        if !self.specific_by_domain.is_empty() {
            let suffix = if self.has_specific_entity { psl::suffix_str(host).unwrap_or("") } else { "" };
            let mut entity_buf = [0u8; 256];
            let mut h = host;
            loop {
                if let Some(l) = self.specific_by_domain.get(h) { ids.extend_from_slice(l); }
                if self.has_specific_entity {
                    if let Some(base) = h.strip_suffix(suffix).and_then(|b| b.strip_suffix('.')).filter(|b| !b.is_empty()) {
                        if base.len() + 2 <= entity_buf.len() {
                            entity_buf[..base.len()].copy_from_slice(base.as_bytes());
                            entity_buf[base.len()] = b'.';
                            entity_buf[base.len() + 1] = b'*';
                            if let Ok(entity) = core::str::from_utf8(&entity_buf[..base.len() + 2]) {
                                if let Some(l) = self.specific_by_domain.get(entity) { ids.extend_from_slice(l); }
                            }
                        } else {
                            let mut entity = String::with_capacity(base.len() + 2);
                            entity.push_str(base);
                            entity.push_str(".*");
                            if let Some(l) = self.specific_by_domain.get(entity.as_str()) { ids.extend_from_slice(l); }
                        }
                    }
                }
                match h.find('.') { Some(i) => h = &h[i + 1..], None => break }
            }
        }
        if ids.len() > 1 {
            ids.sort_unstable();
            ids.dedup();
        }
        for id in ids {
            let s = &self.specific[id as usize];
            if !s.domains.applies(host) { continue; }
            if s.exception { unhide.push(&s.selector) } else { out.push(&s.selector) }
        }
        if !no_generic {
            out.extend(self.generic_always.iter().map(String::as_str));
            for (key, sels) in &self.generic_keyed {
                let present = match key.as_bytes()[0] { b'.' => has_class(&key[1..]), _ => has_id(&key[1..]) };
                if present { out.extend(sels.iter().map(String::as_str)); }
            }
        }
        if !unhide.is_empty() {
            unhide.sort_unstable();
            out.retain(|s| unhide.binary_search(s).is_err());
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// [`Engine::hidden`] as a style sheet: one rule per selector, so a selector the
    /// page's style engine can't read drops only itself.
    pub fn css(&self, page: &str, has_class: &dyn Fn(&str) -> bool, has_id: &dyn Fn(&str) -> bool) -> String {
        const RULE_SUFFIX: &str = "{display:none!important}\n";
        let rules = self.hidden(page, has_class, has_id);
        let cap: usize = rules.iter().map(|s| s.len() + RULE_SUFFIX.len()).sum();
        let mut css = String::with_capacity(cap);
        for s in rules {
            css.push_str(s);
            css.push_str(RULE_SUFFIX);
        }
        css
    }
}

/// Splits `domains##selector` at its separator, if the line is a cosmetic filter.
fn cosmetic_split(line: &str) -> Option<(&str, &'static str, &str)> {
    let mut from = 0;
    while let Some(i) = line[from..].find('#').map(|i| i + from) {
        for sep in SEPARATORS {
            if line[i..].starts_with(sep) {
                let domains = &line[..i];
                // Network filters may hold `#` in a URL; a domain list can't hold these.
                if domains.contains(['/', '|', '$', '^', '*']) && !domains.ends_with(".*") { return None; }
                return Some((domains, sep, &line[i + sep.len()..]));
            }
        }
        from = i + 1;
    }
    None
}

/// Whether a hiding selector is plain CSS (no uBlock or Adblock Plus extensions).
fn plain_selector(s: &str) -> bool {
    const EXTENDED: &[&str] = &[":has(", ":has-text(", ":-abp-", ":xpath(", ":style(", ":matches-css", ":upward(", ":remove(", ":watch-attr(", ":min-text-length(", ":matches-path(", ":matches-attr(", ":others(", ":if(", ":if-not(", ":contains(", ":nth-ancestor(", ":remove-attr(", ":remove-class(", ":matches-media(", ":matches-prop("];
    !s.contains('{') && !EXTENDED.iter().any(|e| s.contains(e))
}

/// A class (`.x`) or id (`#x`) every element the selector matches needs to exist on
/// the page: the first one outside brackets and parentheses.
fn selector_key(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let (mut depth, mut i) = (0i32, 0);
    let mut key: Option<String> = None;
    while i < b.len() {
        match b[i] {
            b'[' | b'(' => depth += 1,
            b']' | b')' => depth -= 1,
            b'\\' => i += 1,
            b'"' | b'\'' => { let q = b[i]; i += 1; while i < b.len() && b[i] != q { i += 1; } }
            b',' if depth == 0 => return None,
            c @ (b'.' | b'#') if depth == 0 && key.is_none() => {
                let start = i + 1;
                let mut e = start;
                while e < b.len() && (b[e].is_ascii_alphanumeric() || b[e] == b'-' || b[e] == b'_' || b[e] >= 0x80) { e += 1; }
                // An escape inside the name: the key would be wrong, so use none.
                if e > start && b.get(e) != Some(&b'\\') {
                    let mut k = String::with_capacity(1 + (e - start));
                    k.push(c as char);
                    k.push_str(&s[start..e]);
                    key = Some(k);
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
        let mut i = 0;
        let scheme_end = loop {
            if i + 2 >= bytes.len() { return None; }
            let b = bytes[i];
            if b == b'#' { return None; }
            if b == b':' && bytes[i + 1] == b'/' && bytes[i + 2] == b'/' {
                break i;
            }
            i += 1;
        };
        let start = scheme_end + 3;
        let mut end = start;
        let mut host_start = start;
        while end < bytes.len() {
            let b = bytes[end];
            if b == b'/' || b == b'?' || b == b'#' { break; }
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

/// Tiny (40-byte) lazy context for `third`, `$domain=`, and `$to=`.
/// Avoids placing 512B host buffers on `Engine::check`'s hot stack frame.
struct MatchCtx<'a> {
    raw_url_host: &'a str,
    page: &'a str,
    third: Option<bool>,
}

impl<'a> MatchCtx<'a> {
    #[inline(always)]
    fn new(raw_url_host: &'a str, page: &'a str) -> Self {
        Self { raw_url_host, page, third: None }
    }

    #[inline(never)]
    fn is_third(&mut self) -> bool {
        if let Some(t) = self.third { return t; }
        let uh_buf = HostBuf::from_raw(self.raw_url_host);
        let ph_buf = ParsedUrl::parse(self.page)
            .map(|p| HostBuf::from_raw(p.raw_host()))
            .unwrap_or(HostBuf::Borrowed(""));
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
    fn domains_apply(&self, domains: &Domains) -> bool {
        let ph_buf = ParsedUrl::parse(self.page)
            .map(|p| HostBuf::from_raw(p.raw_host()))
            .unwrap_or(HostBuf::Borrowed(""));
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

#[inline]
fn matches_pure_substr(haystack: &[u8], needle: &[u8]) -> bool {
    let nl = needle.len();
    if haystack.len() < nl { return false; }
    let first = needle[0];
    let last = needle[nl - 1];
    let end = haystack.len() - nl;
    let mut i = 0;
    while i <= end {
        if haystack[i].to_ascii_lowercase() == first
            && haystack[i + nl - 1].to_ascii_lowercase() == last
            && haystack[i..i + nl].eq_ignore_ascii_case(needle)
        {
            return true;
        }
        i += 1;
    }
    false
}

#[inline(always)]
fn eq_byte<const MATCH_CASE: bool>(s_byte: u8, p_byte: u8) -> bool {
    if MATCH_CASE { s_byte == p_byte } else { s_byte.to_ascii_lowercase() == p_byte }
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
            if glob::<MATCH_CASE>(p, s, h.start, self.end_anchor, false) { return true; }
            let first = p.first().copied();
            let mut i = h.start + 1;
            while i < h.end {
                if s[i - 1] == b'.' {
                    if let Some(c) = first {
                        if c != b'*' && c != b'^' && !eq_byte::<MATCH_CASE>(s[i], c) {
                            i += 1;
                            continue;
                        }
                    }
                    if glob::<MATCH_CASE>(p, s, i, self.end_anchor, false) { return true; }
                }
                i += 1;
            }
            return false;
        }
        if p.is_empty() { return true; }
        glob::<MATCH_CASE>(p, s, 0, self.end_anchor, true)
    }
}

/// A separator for `^`: anything but a letter, digit or `_ - . %`.
#[inline(always)]
fn separator(c: u8) -> bool { !(c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b'%')) }

/// Whether pattern `p` matches `s` starting at `at` (to the end when `end`).
/// When `unanchored` is true, behaves as if preceded by an implicit `*`, guaranteeing
/// single-pass O(|p| * |s|) matching without outer-loop re-scanning.
fn glob<const MATCH_CASE: bool>(p: &[u8], s: &[u8], at: usize, end: bool, unanchored: bool) -> bool {
    let (mut pi, mut si) = (0, at);
    // `(resume_pi, resume_si)` for the last `*` (or implicit leading `*` when `unanchored`).
    let mut star: Option<(usize, usize)> = if unanchored { Some((0, at)) } else { None };
    loop {
        if pi == p.len() {
            if !end || si == s.len() { return true; }
        } else {
            match p[pi] {
                b'*' => { pi += 1; star = Some((pi, si)); continue; }
                b'^' if si == s.len() => { pi += 1; continue; }
                b'^' if separator(s[si]) => { pi += 1; si += 1; continue; }
                c if si < s.len() && eq_byte::<MATCH_CASE>(s[si], c) => { pi += 1; si += 1; continue; }
                _ => {}
            }
        }
        match star {
            Some((sp, ss)) if ss < s.len() => {
                let next_ss = ss + 1;
                star = Some((sp, next_ss));
                pi = sp;
                si = next_ss;
            }
            _ => return false,
        }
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
const COMMON: &[&[u8]] = &[
    b"http", b"https", b"www", b"com", b"js", b"css", b"html", b"php", b"net", b"org",
    b"img", b"image", b"images", b"media", b"video", b"ad", b"ads", b"api", b"cdn",
    b"static", b"assets", b"script", b"scripts", b"min", b"web", b"v1", b"v2",
];

/// The filter's best index key: its longest whole token (one a matching address must
/// hold exactly), avoiding the commonest. `None` if the pattern has no whole token.
fn best_token(p: &[u8], anchored_start: bool, anchored_end: bool) -> Option<u32> {
    let mut best: Option<(&[u8], i32)> = None;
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
        let is_common = COMMON.iter().any(|&c| t.eq_ignore_ascii_case(c));
        let path_bonus = if !is_common && t.len() >= 5 && first_slash.is_some_and(|sl| start > sl) { 3 } else { 0 };
        let score = t.len() as i32 + path_bonus - if is_common { 100 } else { 0 };
        if best.is_none_or(|(_, s)| score > s) { best = Some((t, score)); }
    }
    best.map(|(t, _)| hash(t))
}

/// Shields' own small list, for before any list is downloaded: the commonest ad and
/// tracking hosts and ad slots. Written for SexOS (GPL-3.0).
pub const STARTER_LIST: &str = include_str!("starter.txt");

/// Where Kaleidoscope downloads the full lists from (EasyList and EasyPrivacy,
/// GPL-3.0 / CC BY-SA 3.0, the same lists Brave and Adblock Plus start from).
pub const LISTS: &[(&str, &str)] = &[
    ("easylist.txt", "https://raw.githubusercontent.com/easylist/easylist/gh-pages/easylist.txt"),
    ("easyprivacy.txt", "https://raw.githubusercontent.com/easylist/easylist/gh-pages/easyprivacy.txt"),
];
