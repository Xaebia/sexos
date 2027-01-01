// SPDX-License-Identifier: GPL-3.0-only
//! Wave 12 differential parity, edge-case, and paired median `--release` microbenchmarks
//! comparing `sex-shields` against the verbatim `origin/master` baseline implementation.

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
            let bytes = url.as_bytes();
            let end = bytes.iter().position(|&b| b == b'?' || b == b'#').unwrap_or(bytes.len());
            let mut dot = None;
            let mut i = end;
            while i > 0 {
                i -= 1;
                let b = bytes[i];
                if b == b'/' { break; }
                if b == b'.' {
                    dot = Some(i + 1);
                    break;
                }
            }
            let Some(ext_start) = dot else { return Kind::Other };
            let ext = &bytes[ext_start..end];
            let mut low = [0u8; 8];
            if ext.is_empty() || ext.len() > low.len() { return Kind::Other; }
            for (d, &s) in low.iter_mut().zip(ext) { *d = s.to_ascii_lowercase(); }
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

    const FLAG_HOST_ANCHOR: u16 = 1 << 0;
    const FLAG_START_ANCHOR: u16 = 1 << 1;
    const FLAG_END_ANCHOR: u16 = 1 << 2;
    const FLAG_MATCH_CASE: u16 = 1 << 3;
    const FLAG_EXCEPTION: u16 = 1 << 4;
    const FLAG_IMPORTANT: u16 = 1 << 5;
    const FLAG_DEAD: u16 = 1 << 6;
    const FLAG_DOCUMENT: u16 = 1 << 7;
    const FLAG_ELEMHIDE: u16 = 1 << 8;
    const FLAG_GENERICHIDE: u16 = 1 << 9;
    /// `third`: 0 = None, 1 = Some(false), 2 = Some(true).
    const FLAG_THIRD_SHIFT: u16 = 10;
    const FLAG_THIRD_MASK: u16 = 0b11 << FLAG_THIRD_SHIFT;
    /// `MatchMode`: 0 = PureDomain, 1 = PureSubstr, 2 = HostPrefix, 3 = Glob.
    const FLAG_MODE_SHIFT: u16 = 12;
    const FLAG_MODE_MASK: u16 = 0b11 << FLAG_MODE_SHIFT;
    /// Rule is stored in `domain_index` / `doc_domain_index` (for targeted badfilter cleanup).
    const FLAG_IN_DOMAIN_IDX: u16 = 1 << 14;

    const MODE_PURE_DOMAIN: u16 = 0 << FLAG_MODE_SHIFT;
    const MODE_PURE_SUBSTR: u16 = 1 << FLAG_MODE_SHIFT;
    const MODE_HOST_PREFIX: u16 = 2 << FLAG_MODE_SHIFT;
    const MODE_GLOB: u16 = 3 << FLAG_MODE_SHIFT;

    const NO_DOMAINS: u32 = u32::MAX;

    /// Compact 24-byte arena-backed network filter (zero per-rule heap allocations).
    #[derive(Clone, Copy)]
    struct Net {
        /// Span inside `Engine::pattern_arena`.
        /// When mode is `MODE_PURE_DOMAIN`, holds the bare domain bytes (without trailing `^`).
        pat: Span,
        /// Where the filter text is kept, for [`Engine::filter_text`].
        text: u32,
        /// Index into `Engine::domain_store`, or `NO_DOMAINS`.
        domains_idx: u32,
        /// `$to=`: index into `Engine::domain_store`, or `NO_DOMAINS`.
        to_idx: u32,
        kinds: u16,
        flags: u16,
    }

    impl Net {
        #[inline(always)] fn host_anchor(self) -> bool { self.flags & FLAG_HOST_ANCHOR != 0 }
        #[inline(always)] fn start_anchor(self) -> bool { self.flags & FLAG_START_ANCHOR != 0 }
        #[inline(always)] fn end_anchor(self) -> bool { self.flags & FLAG_END_ANCHOR != 0 }
        #[inline(always)] fn match_case(self) -> bool { self.flags & FLAG_MATCH_CASE != 0 }
        #[inline(always)] fn exception(self) -> bool { self.flags & FLAG_EXCEPTION != 0 }
        #[inline(always)] fn important(self) -> bool { self.flags & FLAG_IMPORTANT != 0 }
        #[inline(always)] fn dead(self) -> bool { self.flags & FLAG_DEAD != 0 }
        #[inline(always)] fn document(self) -> bool { self.flags & FLAG_DOCUMENT != 0 }
        #[inline(always)] fn elemhide(self) -> bool { self.flags & FLAG_ELEMHIDE != 0 }
        #[inline(always)] fn generichide(self) -> bool { self.flags & FLAG_GENERICHIDE != 0 }
        #[inline(always)] fn in_domain_idx(self) -> bool { self.flags & FLAG_IN_DOMAIN_IDX != 0 }
        #[inline(always)] fn mode(self) -> u16 { self.flags & FLAG_MODE_MASK }
        #[inline(always)]
        fn third(self) -> Option<bool> {
            match (self.flags & FLAG_THIRD_MASK) >> FLAG_THIRD_SHIFT {
                1 => Some(false),
                2 => Some(true),
                _ => None,
            }
        }
        #[inline(always)]
        fn set_third(&mut self, v: bool) {
            self.flags = (self.flags & !FLAG_THIRD_MASK) | (if v { 2 } else { 1 } << FLAG_THIRD_SHIFT);
        }
        #[inline(always)]
        fn set_mode(&mut self, m: u16) {
            self.flags = (self.flags & !FLAG_MODE_MASK) | m;
        }
    }

    /// Arena-backed `domain=`/cosmetic domain list: zero per-rule or per-domain heap allocations.
    #[derive(Clone, Copy, Default)]
    struct DomainSet {
        on_start: u32,
        on_len: u32,
        off_start: u32,
        off_len: u32,
    }

    #[derive(Default)]
    struct DomainStore {
        arena: String,
        spans: Vec<Span>,
        sets: Vec<DomainSet>,
    }

    impl DomainStore {
        #[inline]
        fn reserve_hint(&mut self, est_domains: usize) {
            self.arena.reserve(est_domains * 16);
            self.spans.reserve(est_domains);
            self.sets.reserve(est_domains);
        }

        #[inline]
        fn checkpoint(&self) -> (usize, usize, usize) {
            (self.arena.len(), self.spans.len(), self.sets.len())
        }

        #[inline]
        fn rollback(&mut self, ckpt: (usize, usize, usize)) {
            self.arena.truncate(ckpt.0);
            self.spans.truncate(ckpt.1);
            self.sets.truncate(ckpt.2);
        }

        fn parse(&mut self, list: &str, sep: char) -> Option<u32> {
            // Fast path: single domain (no separator) — ~85% of cosmetic rules.
            if !list.contains(sep) {
                let e = list.trim();
                if e.is_empty() { return None; }
                let ckpt = self.checkpoint();
                if let Some(n) = e.strip_prefix('~') {
                    if n.is_empty() { return None; }
                    let on_start = u32::try_from(self.spans.len()).ok()?;
                    let Some(sp) = push_lower_span(&mut self.arena, n) else {
                        self.rollback(ckpt);
                        return None;
                    };
                    self.spans.push(sp);
                    let Ok(idx) = u32::try_from(self.sets.len()) else { self.rollback(ckpt); return None; };
                    if idx == NO_DOMAINS { self.rollback(ckpt); return None; }
                    self.sets.push(DomainSet { on_start, on_len: 0, off_start: on_start, off_len: 1 });
                    return Some(idx);
                } else {
                    let on_start = u32::try_from(self.spans.len()).ok()?;
                    let Some(sp) = push_lower_span(&mut self.arena, e) else {
                        self.rollback(ckpt);
                        return None;
                    };
                    self.spans.push(sp);
                    let Ok(idx) = u32::try_from(self.sets.len()) else { self.rollback(ckpt); return None; };
                    if idx == NO_DOMAINS { self.rollback(ckpt); return None; }
                    self.sets.push(DomainSet { on_start, on_len: 1, off_start: on_start + 1, off_len: 0 });
                    return Some(idx);
                }
            }
            let ckpt = self.checkpoint();
            let on_start = u32::try_from(self.spans.len()).ok()?;
            let mut on_len = 0u32;
            let mut off_stack = [""; 8];
            let mut off_stack_len = 0usize;
            let mut off_overflow = false;
            for e in list.split(sep).map(str::trim).filter(|e| !e.is_empty()) {
                if let Some(n) = e.strip_prefix('~') {
                    if !n.is_empty() {
                        if off_stack_len < off_stack.len() {
                            off_stack[off_stack_len] = n;
                            off_stack_len += 1;
                        } else {
                            off_overflow = true;
                        }
                    }
                } else {
                    let Some(sp) = push_lower_span(&mut self.arena, e) else {
                        self.rollback(ckpt);
                        return None;
                    };
                    self.spans.push(sp);
                    on_len += 1;
                }
            }
            let off_start = u32::try_from(self.spans.len()).ok()?;
            let mut off_len = 0u32;
            if !off_overflow {
                for &n in &off_stack[..off_stack_len] {
                    let Some(sp) = push_lower_span(&mut self.arena, n) else {
                        self.rollback(ckpt);
                        return None;
                    };
                    self.spans.push(sp);
                    off_len += 1;
                }
            } else {
                for e in list.split(sep).map(str::trim).filter(|e| !e.is_empty()) {
                    if let Some(n) = e.strip_prefix('~') {
                        if !n.is_empty() {
                            let Some(sp) = push_lower_span(&mut self.arena, n) else {
                                self.rollback(ckpt);
                                return None;
                            };
                            self.spans.push(sp);
                            off_len += 1;
                        }
                    }
                }
            }
            if on_len == 0 && off_len == 0 {
                self.rollback(ckpt);
                return None;
            }
            let Ok(idx) = u32::try_from(self.sets.len()) else {
                self.rollback(ckpt);
                return None;
            };
            if idx == NO_DOMAINS {
                self.rollback(ckpt);
                return None;
            }
            self.sets.push(DomainSet { on_start, on_len, off_start, off_len });
            Some(idx)
        }

        #[inline]
        fn on_spans(&self, idx: u32) -> &[Span] {
            let s = self.sets[idx as usize];
            let st = s.on_start as usize;
            &self.spans[st..st + s.on_len as usize]
        }

        #[inline]
        fn applies(&self, idx: u32, host: &str) -> bool {
            let s = self.sets[idx as usize];
            let off_st = s.off_start as usize;
            let off = &self.spans[off_st..off_st + s.off_len as usize];
            for &sp in off {
                if domain_matches(host, sp.slice(&self.arena)) {
                    return false;
                }
            }
            if s.on_len == 0 { return true; }
            let on_st = s.on_start as usize;
            let on = &self.spans[on_st..on_st + s.on_len as usize];
            for &sp in on {
                if domain_matches(host, sp.slice(&self.arena)) {
                    return true;
                }
            }
            false
        }
    }

    /// `host` is `d` or below it; `d` ending in `.*` is any public suffix (`google.*`).
    #[inline]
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

    /// Byte span inside a contiguous `String` or `Vec<u8>` arena.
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

        #[inline(always)]
        fn bytes<'a>(self, arena: &'a [u8]) -> &'a [u8] {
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
    fn push_lower_span(arena: &mut String, text: &str) -> Option<Span> {
        let start = u32::try_from(arena.len()).ok()?;
        let len = u32::try_from(text.len()).ok()?;
        start.checked_add(len)?;
        let base = arena.len();
        arena.push_str(text);
        if text.bytes().any(|b| b.is_ascii_uppercase()) {
            arena[base..].make_ascii_lowercase();
        }
        Some(Span { start, len })
    }

    /// Fast 8-byte chunked Fx/SplitMix non-zero hash for exact byte slices (case-sensitive).
    #[inline(always)]
    fn hash_exact(bytes: &[u8]) -> u32 {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let n = bytes.len();
        let mut h: u64 = (n as u64).wrapping_mul(K);
        let mut i = 0usize;
        if n >= 8 {
            while i + 8 <= n {
                let w = u64::from_le_bytes([
                    bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
                    bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
                ]);
                h = (h.rotate_left(5) ^ w).wrapping_mul(K);
                i += 8;
            }
            if i < n {
                let t = n - 8;
                let w = u64::from_le_bytes([
                    bytes[t], bytes[t + 1], bytes[t + 2], bytes[t + 3],
                    bytes[t + 4], bytes[t + 5], bytes[t + 6], bytes[t + 7],
                ]);
                h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            }
        } else if n >= 4 {
            let w1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let t = n - 4;
            let w2 = u32::from_le_bytes([bytes[t], bytes[t + 1], bytes[t + 2], bytes[t + 3]]);
            h = (h ^ ((w1 as u64) | ((w2 as u64) << 32))).wrapping_mul(K);
        } else if n > 0 {
            let w = match n {
                1 => bytes[0] as u64,
                2 => u16::from_le_bytes([bytes[0], bytes[1]]) as u64,
                _ => (u16::from_le_bytes([bytes[0], bytes[1]]) as u64) | ((bytes[2] as u64) << 16),
            };
            h = (h ^ w).wrapping_mul(K);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        let res = (h ^ (h >> 32)) as u32;
        if res == 0 { 1 } else { res }
    }

    /// Fast 1-multiply non-zero hash finalizer with full low+high bit avalanche.
    #[inline(always)]
    fn finalize_hash(mut h: u32) -> u32 {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 15;
        if h == 0 { 1 } else { h }
    }

    /// ASCII lowercase LUT (1-cycle load on ARM64).
    const ASCII_LOWER: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0usize;
        while i < 256 {
            t[i] = (i as u8).to_ascii_lowercase();
            i += 1;
        }
        t
    };

    /// 1-cycle/byte streaming hash step (`ADD w0, w1, w0, ROR #27` on ARM64).
    #[inline(always)]
    fn stream_hash_step(h: u32, b: u8) -> u32 {
        h.rotate_left(5).wrapping_add(b as u32)
    }

    #[inline(always)]
    fn hash_token_bytes(tok: &[u8]) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for &b in tok {
            h = stream_hash_step(h, TOKEN_LOWER[b as usize]);
        }
        finalize_hash(h ^ (tok.len() as u32))
    }

    #[inline]
    fn hash_domain_rev(bytes: &[u8]) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        let mut i = bytes.len();
        while i > 0 {
            i -= 1;
            h = stream_hash_step(h, ASCII_LOWER[bytes[i] as usize]);
        }
        finalize_hash(h ^ (bytes.len() as u32))
    }

    /// Maps valid ASCII token bytes (`a-z`, `0-9`, `%`) bijectively to 1-bit masks in bits `0..=36`.
    const FIRST_CHAR_BIT: [u64; 256] = {
        let mut t = [0u64; 256];
        let mut i = 0usize;
        while i < 256 {
            let b = (i as u8).to_ascii_lowercase();
            if b >= b'a' && b <= b'z' {
                t[i] = 1u64 << (b - b'a');
            } else if b >= b'0' && b <= b'9' {
                t[i] = 1u64 << (26 + (b - b'0'));
            } else if b == b'%' {
                t[i] = 1u64 << 36;
            }
            i += 1;
        }
        t
    };

    #[inline(always)]
    fn len_bit(len: usize) -> u64 {
        1u64 << len.min(63)
    }

    /// Adaptive L1-resident cache-line-blocked 2-bit Bloom filter (`u64` words).
    /// Inactive (`words.is_empty()`) when the backing table fits comfortably in L1d (`<= 2048` slots),
    /// and automatically activates once the table spills L1d to reject ~98.5% of misses in 1 L1 load.
    const BLOOM_MIN_TABLE_CAP: usize = 2048;

    #[derive(Default)]
    struct BlockedBloom {
        words: Vec<u64>,
    }

    impl BlockedBloom {
        #[inline]
        fn reset(&mut self, table_cap: usize) {
            if table_cap <= BLOOM_MIN_TABLE_CAP {
                self.words.clear();
                return;
            }
            let num_words = (table_cap >> 3).max(64);
            self.words.clear();
            self.words.resize(num_words, 0);
        }

        #[inline(always)]
        fn is_active(&self) -> bool { !self.words.is_empty() }

        #[inline(always)]
        fn mask_for(h: u32) -> u64 {
            let b1 = (h >> 20) & 63;
            let b2 = (h >> 26) & 63;
            (1u64 << b1) | (1u64 << b2)
        }

        #[inline(always)]
        fn insert(&mut self, h: u32) {
            if self.words.is_empty() { return; }
            let idx = (h as usize) & (self.words.len() - 1);
            self.words[idx] |= Self::mask_for(h);
        }

        #[inline(always)]
        fn may_contain(&self, h: u32) -> bool {
            let idx = (h as usize) & (self.words.len() - 1);
            let m = Self::mask_for(h);
            (self.words[idx] & m) == m
        }
    }

    #[derive(Clone, Copy, Default)]
    struct SetSlot {
        hash: u32,
        span: Span,
    }

    /// Flat open-addressed exact-match string set backed by a contiguous arena (`no_std`)
    /// and fronted by an adaptive L1-resident blocked Bloom filter.
    #[derive(Default)]
    struct FlatStrSet {
        arena: String,
        slots: Vec<SetSlot>,
        bloom: BlockedBloom,
        len: usize,
    }

    impl FlatStrSet {
        #[inline]
        fn is_empty(&self) -> bool { self.len == 0 }

        fn reserve_hint(&mut self, expected: usize) {
            if expected == 0 { return; }
            let cap = (expected * 2 + 1).next_power_of_two().max(32);
            if self.slots.len() < cap && self.len == 0 {
                self.slots = vec![SetSlot::default(); cap];
                self.bloom.reset(cap);
            }
        }

        fn insert(&mut self, s: &str) -> bool {
            if self.slots.is_empty() {
                self.slots = vec![SetSlot::default(); 32];
                self.bloom.reset(32);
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
                    self.bloom.insert(h);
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
            self.bloom.reset(new_cap);
            let mask = new_cap - 1;
            for &slot in &self.slots {
                if slot.hash == 0 { continue; }
                self.bloom.insert(slot.hash);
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
            if self.bloom.is_active() && !self.bloom.may_contain(h) { return false; }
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

    /// Flat open-addressed string -> `u32` multi-map with dense sequential iteration
    /// and an adaptive L1-resident blocked Bloom filter.
    /// Single-value keys store their ID inline without an overflow `Vec`.
    #[derive(Default)]
    struct StrIdMap {
        keys: String,
        entries: Vec<StrEntry>,
        buckets: Vec<StrBucket>,
        bloom: BlockedBloom,
        len_mask: u64,
        overflow: Vec<Vec<u32>>,
    }

    impl StrIdMap {
        #[inline]
        fn is_empty(&self) -> bool { self.entries.is_empty() }

        fn reserve_hint(&mut self, expected: usize) {
            if expected == 0 || !self.entries.is_empty() { return; }
            let cap = (expected * 2 + 1).next_power_of_two().max(64);
            self.buckets = vec![StrBucket::default(); cap];
            self.bloom.reset(cap);
            self.entries.reserve(expected);
            self.keys.reserve(expected * 16);
        }

        fn insert(&mut self, key: &str, id: u32) {
            if id & MULTI_BIT != 0 { return; }
            if self.buckets.is_empty() {
                self.buckets = vec![StrBucket::default(); 64];
                self.bloom.reset(64);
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
                    self.bloom.insert(h);
                    self.len_mask |= len_bit(key.len());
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
            self.bloom.reset(new_cap);
            let mask = new_cap - 1;
            for &b in &self.buckets {
                if b.hash == 0 { continue; }
                self.bloom.insert(b.hash);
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
            if (self.len_mask & len_bit(key.len())) == 0 { return &[]; }
            let h = hash_exact(key.as_bytes());
            if self.bloom.is_active() && !self.bloom.may_contain(h) { return &[]; }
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

    /// Flat open-addressed hash table mapping non-zero 32-bit hashes to rule IDs,
    /// fronted by an adaptive L1-resident blocked Bloom filter.
    /// Single-rule keys are stored inline in `Slot::val` with zero per-bucket allocation;
    /// multi-rule buckets spill into `overflow`.
    #[derive(Default)]
    struct TokenMap {
        slots: Vec<Slot>,
        bloom: BlockedBloom,
        len: usize,
        overflow: Vec<Vec<u32>>,
    }

    impl TokenMap {
        #[inline]
        fn is_empty(&self) -> bool { self.len == 0 }

        fn reserve_hint(&mut self, expected: usize) {
            if expected == 0 || self.len != 0 { return; }
            let cap = (expected * 3 + 1).next_power_of_two().max(64);
            if self.slots.len() < cap {
                self.slots = vec![Slot::default(); cap];
                self.bloom.reset(cap);
            }
        }

        #[inline]
        fn bucket_len(&self, key: u32) -> usize {
            if self.slots.is_empty() { return 0; }
            if self.bloom.is_active() && !self.bloom.may_contain(key) { return 0; }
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
                self.bloom.reset(64);
            } else if (self.len + 1) * 3 > self.slots.len() {
                self.grow();
            }
            let mask = self.slots.len() - 1;
            let mut idx = (key as usize) & mask;
            loop {
                let s = self.slots[idx];
                if s.key == 0 {
                    self.slots[idx] = Slot { key, val: id };
                    self.bloom.insert(key);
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
            self.bloom.reset(new_cap);
            let mask = new_cap - 1;
            for &s in &self.slots {
                if s.key == 0 { continue; }
                self.bloom.insert(s.key);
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
            if self.bloom.is_active() && !self.bloom.may_contain(key) { return &[]; }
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

        /// Retains IDs where `keep(id)` is true in-place via Knuth Algorithm R backward-shift
        /// deletion (zero table reallocation) and visits every surviving ID once.
        fn retain_ids_and_visit(&mut self, keep: impl Fn(u32) -> bool, mut on_kept: impl FnMut(u32)) {
            if self.len == 0 { return; }
            let cap = self.slots.len();
            let mask = cap - 1;
            let mut i = 0usize;
            let mut deleted = 0usize;
            while i < cap {
                let s = self.slots[i];
                if s.key == 0 {
                    i += 1;
                    continue;
                }
                let remove_slot = if s.val & MULTI_BIT == 0 {
                    !keep(s.val)
                } else {
                    let oidx = (s.val & !MULTI_BIT) as usize;
                    let list = &mut self.overflow[oidx];
                    list.retain(|&id| keep(id));
                    match list.len() {
                        0 => true,
                        1 => {
                            self.slots[i].val = list[0];
                            list.clear();
                            false
                        }
                        _ => false,
                    }
                };
                if !remove_slot {
                    i += 1;
                    continue;
                }
                self.slots[i] = Slot::default();
                self.len -= 1;
                deleted += 1;
                let mut hole = i;
                let mut j = (i + 1) & mask;
                while self.slots[j].key != 0 {
                    let home = (self.slots[j].key as usize) & mask;
                    let dist_hole = hole.wrapping_sub(home) & mask;
                    let dist_j = j.wrapping_sub(home) & mask;
                    if dist_hole < dist_j {
                        self.slots[hole] = self.slots[j];
                        self.slots[j] = Slot::default();
                        hole = j;
                    }
                    j = (j + 1) & mask;
                }
            }
            let rebuild_bloom = deleted * 4 > self.len.saturating_add(deleted) && self.bloom.is_active();
            if rebuild_bloom {
                self.bloom.reset(cap);
            }
            for &s in &self.slots {
                if s.key == 0 { continue; }
                if rebuild_bloom { self.bloom.insert(s.key); }
                if s.val & MULTI_BIT == 0 {
                    on_kept(s.val);
                } else {
                    for &id in &self.overflow[(s.val & !MULTI_BIT) as usize] {
                        on_kept(id);
                    }
                }
            }
        }
    }

    /// One element hiding rule that names its sites (16 bytes, arena-backed).
    #[derive(Clone, Copy)]
    struct Specific {
        domains_idx: u32,
        selector: Span,
        exception: bool,
    }

    /// Filter counts, for a settings page.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Counts { pub network: usize, pub cosmetic: usize, pub skipped: usize }

    /// The filters of every list added, ready to answer.
    #[derive(Default)]
    pub struct Engine {
        nets: Vec<Net>,
        /// Contiguous arena for all network filter pattern bytes.
        pattern_arena: Vec<u8>,
        /// Contiguous arena for all `$domain=`, `$to=`, and specific cosmetic domain lists.
        domain_store: DomainStore,
        /// Pure-domain (`||domain.tld^`) network rules by reversed domain hash.
        domain_index: TokenMap,
        domain_kinds_mask: u16,
        domain_len_mask: u64,
        domain_has_single_label: bool,
        has_domain_exceptions: bool,
        /// Remaining network filters by the hash of their least-crowded whole token.
        index: TokenMap,
        token_kinds_mask: u16,
        tok_len_mask: u64,
        tok_first_mask: u64,
        has_http_scheme_token: bool,
        /// Network filters with no usable domain or token key: tried on every request.
        untokened: Vec<u32>,
        untokened_kinds_mask: u16,
        /// Pure-domain `$document` / `$elemhide` / `$generichide` exception filters.
        doc_domain_index: TokenMap,
        doc_domain_len_mask: u64,
        doc_domain_has_single_label: bool,
        /// Remaining `$document` / `$elemhide` / `$generichide` exception filters by token.
        doc_index: TokenMap,
        doc_tok_len_mask: u64,
        doc_tok_first_mask: u64,
        doc_has_http_scheme_token: bool,
        /// Untokened `$document` / `$elemhide` / `$generichide` exception filters.
        doc_untokened: Vec<u32>,
        has_doc_exceptions: bool,
        has_net_exceptions: bool,
        has_token_exceptions: bool,
        has_token_important: bool,
        has_untokened_exceptions: bool,
        has_untokened_important: bool,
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
        pending_bad_arena: String,
        pending_bad_spans: Vec<Span>,
        /// Persistent set of all `$badfilter` targets already applied.
        applied_badfilters: FlatStrSet,
    }

    impl Engine {
        pub fn new() -> Engine { Engine::default() }

        /// Adds every filter of a list (text in Adblock Plus syntax, or a hosts file).
        pub fn add_list(&mut self, text: &str) {
            if text.len() >= 4096 {
                let est_lines = text.len() / 42;
                self.texts.reserve(text.len() / 2);
                self.text_ends.reserve(est_lines);
                self.nets.reserve(est_lines / 2);
                self.pattern_arena.reserve(text.len() / 3);
                self.cosmetic_texts.reserve(text.len() / 3);
                self.domain_store.reserve_hint(est_lines / 4);
                // Pre-size hash tables on fresh bulk loads to eliminate 8-10 grow+rehash passes.
                if self.nets.is_empty() && self.counts.cosmetic == 0 {
                    // Sample first 128 lines to distinguish network-heavy vs cosmetic-heavy lists.
                    let (mut s_net, mut s_dom, mut s_cos) = (0usize, 0usize, 0usize);
                    for l in text.lines().take(128) {
                        let b = l.as_bytes();
                        if b.is_empty() || b[0] == b'!' || b[0] == b'[' { continue; }
                        if b[0] == b'#' {
                            s_cos += 1;
                        } else if b[0] == b'|' {
                            s_net += 1;
                            if b.ends_with(b"^") || l.contains("^$") { s_dom += 1; }
                        } else if l.contains("##") || l.contains("#@#") {
                            s_cos += 1;
                        } else {
                            s_net += 1;
                        }
                    }
                    let tot = (s_net + s_cos).max(1);
                    let est_net = est_lines * s_net / tot;
                    let est_dom = est_lines * s_dom / tot;
                    let est_cos = est_lines * s_cos / tot;
                    if est_dom >= 64 { self.domain_index.reserve_hint(est_dom); }
                    if est_net > est_dom + 64 { self.index.reserve_hint(est_net - est_dom); }
                    if est_cos >= 128 {
                        self.generic_by_class.reserve_hint(est_cos / 3);
                        self.generic_by_id.reserve_hint(est_cos / 3);
                        self.generic_spans.reserve(est_cos);
                        self.specific.reserve(est_cos / 3);
                        self.specific_by_domain.reserve_hint(est_cos / 8);
                    }
                }
            }
            for line in text.lines() { self.add_filter(line); }
            self.apply_badfilters();
        }

        pub fn counts(&self) -> Counts { self.counts }

        /// Adds one filter line. Returns whether it is honoured.
        pub fn add_filter(&mut self, line: &str) -> bool {
            let line = line.trim();
            let bytes = line.as_bytes();
            if bytes.is_empty() || bytes[0] == b'!' || bytes[0] == b'[' { return false; }
            if bytes.len() > MAX_FILTER_LINE_BYTES {
                self.counts.skipped += 1;
                return false;
            }
            // Fast path for global generic cosmetic rules (`##...`, `#@#...`).
            if bytes[0] == b'#' && bytes.len() >= 2 {
                let ok = if bytes[1] == b'#' {
                    self.add_cosmetic("", "##", &line[2..])
                } else if bytes.len() >= 3 && bytes[1] == b'@' && bytes[2] == b'#' {
                    self.add_cosmetic("", "#@#", &line[3..])
                } else {
                    match cosmetic_split(line) {
                        Some((domains, sep, body)) => self.add_cosmetic(domains, sep, body),
                        None => self.add_network(line),
                    }
                };
                if !ok { self.counts.skipped += 1; }
                return ok;
            }
            // Hosts file lines: `0.0.0.0 tracker.example` or `127.0.0.1\ttracker.example`.
            if bytes[0] == b'0' || bytes[0] == b'1' {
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
                    if host.len() + 3 <= 256 {
                        let mut buf = [0u8; 256];
                        buf[0] = b'|';
                        buf[1] = b'|';
                        buf[2..2 + host.len()].copy_from_slice(host.as_bytes());
                        buf[2 + host.len()] = b'^';
                        if let Ok(s) = core::str::from_utf8(&buf[..host.len() + 3]) {
                            let ok = self.add_network(s);
                            if !ok { self.counts.skipped += 1; }
                            return ok;
                        }
                    }
                    let mut f = String::with_capacity(host.len() + 3);
                    f.push_str("||");
                    f.push_str(host);
                    f.push('^');
                    let ok = self.add_network(&f);
                    if !ok { self.counts.skipped += 1; }
                    return ok;
                }
            }
            // Lines starting with `|`, `/`, `$`, or `^` cannot have a valid cosmetic domain prefix.
            let ok = if matches!(bytes[0], b'|' | b'/' | b'$' | b'^') {
                self.add_network(line)
            } else {
                match cosmetic_split(line) {
                    Some((domains, sep, body)) => self.add_cosmetic(domains, sep, body),
                    None => self.add_network(line),
                }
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
            let bytes = line.as_bytes();
            // Ultra-fast path for optionless `||domain.tld^` rules (40-80% of EasyList & hosts files).
            if bytes.len() >= 4 && bytes[0] == b'|' && bytes[1] == b'|' && bytes[bytes.len() - 1] == b'^' {
                let dom_raw = &bytes[2..bytes.len() - 1];
                if is_clean_index_domain(dom_raw) {
                    if !self.applied_badfilters.is_empty() && self.applied_badfilters.contains(line) {
                        return true;
                    }
                    if self.nets.len() >= MAX_NETWORK_RULES { return false; }
                    let Ok(id) = u32::try_from(self.nets.len()) else { return false };
                    if id & MULTI_BIT != 0 { return false; }
                    let pat_start = self.pattern_arena.len();
                    let (Ok(ps), Ok(pl)) = (u32::try_from(pat_start), u32::try_from(dom_raw.len())) else { return false };
                    if ps.checked_add(pl).is_none() { return false; }
                    let Some(text_id) = self.keep_text(line) else { return false };
                    self.pattern_arena.reserve(dom_raw.len());
                    let mut has_dot = false;
                    for &b in dom_raw {
                        if b == b'.' { has_dot = true; }
                        self.pattern_arena.push(b.to_ascii_lowercase());
                    }
                    let dk = hash_domain_rev(&self.pattern_arena[pat_start..pat_start + dom_raw.len()]);
                    self.domain_index.insert(dk, id);
                    self.domain_kinds_mask |= ALL_BUT_DOCUMENT;
                    self.domain_len_mask |= len_bit(dom_raw.len());
                    if !has_dot { self.domain_has_single_label = true; }
                    self.nets.push(Net {
                        pat: Span { start: ps, len: pl },
                        text: text_id,
                        domains_idx: NO_DOMAINS,
                        to_idx: NO_DOMAINS,
                        kinds: ALL_BUT_DOCUMENT,
                        flags: FLAG_HOST_ANCHOR | MODE_PURE_DOMAIN | FLAG_IN_DOMAIN_IDX,
                    });
                    self.counts.network += 1;
                    return true;
                }
            }

            let mut rest = line;
            let exception = if let Some(r) = rest.strip_prefix("@@") { rest = r; true } else { false };
            // Options follow the last `$`, unless the filter is a /regex/ that holds one.
            let (mut pattern, options) = match rest.rfind('$') {
                Some(i) if !(rest.starts_with('/') && rest[i..].contains('/')) => (&rest[..i], Some(&rest[i + 1..])),
                _ => (rest, None),
            };
            if pattern.len() > 1 && pattern.starts_with('/') && pattern.ends_with('/') { return false; }

            let dom_ckpt = self.domain_store.checkpoint();
            let mut f = Net {
                pat: Span::default(),
                text: 0,
                domains_idx: NO_DOMAINS,
                to_idx: NO_DOMAINS,
                kinds: 0,
                flags: MODE_GLOB | if exception { FLAG_EXCEPTION } else { 0 },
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
                        ("third-party" | "3p", false) | ("first-party" | "1p", true) => f.set_third(true),
                        ("third-party" | "3p", true) | ("first-party" | "1p", false) => f.set_third(false),
                        ("domain" | "from", false) => {
                            let Some(idx) = self.domain_store.parse(value.unwrap_or(""), '|') else {
                                self.domain_store.rollback(dom_ckpt);
                                return false;
                            };
                            f.domains_idx = idx;
                        }
                        ("to", false) => {
                            let Some(idx) = self.domain_store.parse(value.unwrap_or(""), '|') else {
                                self.domain_store.rollback(dom_ckpt);
                                return false;
                            };
                            f.to_idx = idx;
                        }
                        ("match-case", false) => f.flags |= FLAG_MATCH_CASE,
                        ("important", false) => f.flags |= FLAG_IMPORTANT,
                        ("elemhide" | "ehide", false) if exception => f.flags |= FLAG_ELEMHIDE,
                        ("generichide" | "ghide", false) if exception => f.flags |= FLAG_GENERICHIDE,
                        // Pages can't open pop-ups here; a rule only about them is moot.
                        ("popup", false) => {
                            self.domain_store.rollback(dom_ckpt);
                            return false;
                        }
                        // A blocked request is blocked; there is no stand-in resource yet.
                        ("redirect", false) => {}
                        ("badfilter", false) => badfilter = true,
                        _ => {
                            self.domain_store.rollback(dom_ckpt);
                            return false;
                        }
                    }
                }
            }
            if badfilter {
                self.domain_store.rollback(dom_ckpt);
                let arena_ckpt = self.pending_bad_arena.len();
                let prefix_len = line.len() - options.map_or(0, |o| o.len() + 1);
                self.pending_bad_arena.push_str(&line[..prefix_len]);
                let mut first_opt = true;
                for o in options.unwrap_or("").split(',').filter(|o| o.trim() != "badfilter") {
                    self.pending_bad_arena.push(if first_opt { '$' } else { ',' });
                    first_opt = false;
                    self.pending_bad_arena.push_str(o);
                }
                let target = &self.pending_bad_arena[arena_ckpt..];
                if !self.applied_badfilters.contains(target) {
                    if let (Ok(start), Ok(len)) = (u32::try_from(arena_ckpt), u32::try_from(target.len())) {
                        if start.checked_add(len).is_some() {
                            self.pending_bad_spans.push(Span { start, len });
                            return true;
                        }
                    }
                }
                self.pending_bad_arena.truncate(arena_ckpt);
                return true;
            }
            f.kinds = if on != 0 { on & !off } else if off != 0 { (ALL_BUT_DOCUMENT | Kind::Document as u16) & !off & !(Kind::Document as u16) } else { ALL_BUT_DOCUMENT };
            if !exception { f.kinds &= !(Kind::Document as u16); }
            // A blocking filter for whole pages only: tabs are never blocked.
            if f.kinds == 0 {
                self.domain_store.rollback(dom_ckpt);
                return false;
            }
            if exception && (on & Kind::Document as u16) != 0 && (off & Kind::Document as u16) == 0 {
                f.flags |= FLAG_DOCUMENT;
            }
            if f.elemhide() || f.generichide() {
                if on == 0 && off == 0 { f.kinds = Kind::Document as u16; } else { f.kinds |= Kind::Document as u16; }
            }
            if let Some(p) = pattern.strip_prefix("||") { f.flags |= FLAG_HOST_ANCHOR; pattern = p; }
            else if let Some(p) = pattern.strip_prefix('|') { f.flags |= FLAG_START_ANCHOR; pattern = p; }
            if let Some(p) = pattern.strip_suffix('|') { f.flags |= FLAG_END_ANCHOR; pattern = p; }
            let pattern = if f.host_anchor() || f.start_anchor() { pattern } else { pattern.trim_start_matches('*') };
            let pattern = if f.end_anchor() { pattern } else { pattern.trim_end_matches('*') };
            if pattern.bytes().all(|b| b == b'*')
                && f.domains_idx == NO_DOMAINS
                && f.to_idx == NO_DOMAINS
                && f.third().is_none()
                && !(f.elemhide() || f.generichide())
            {
                self.domain_store.rollback(dom_ckpt);
                return false;
            }
            // Suppress rules already cancelled by a previously applied `$badfilter`.
            if !self.applied_badfilters.is_empty() && self.applied_badfilters.contains(line) {
                self.domain_store.rollback(dom_ckpt);
                return true;
            }
            if self.nets.len() >= MAX_NETWORK_RULES {
                self.domain_store.rollback(dom_ckpt);
                return false;
            }
            let Ok(id) = u32::try_from(self.nets.len()) else {
                self.domain_store.rollback(dom_ckpt);
                return false;
            };
            if id & MULTI_BIT != 0 {
                self.domain_store.rollback(dom_ckpt);
                return false;
            }

            // Single-pass copy into `pattern_arena`: lowercase (unless match_case), collapse `*`,
            // and simultaneously collect metadata for mode & domain classification.
            let pat_start = self.pattern_arena.len();
            let match_case = f.match_case();
            let mut prev_star = false;
            let mut has_star = false;
            let mut caret_count = 0usize;
            let mut first_slash_or_q: Option<usize> = None;
            self.pattern_arena.reserve(pattern.len());
            for &raw_b in pattern.as_bytes() {
                if raw_b == b'*' {
                    has_star = true;
                    if prev_star { continue; }
                    prev_star = true;
                    self.pattern_arena.push(b'*');
                } else {
                    prev_star = false;
                    let b = if match_case { raw_b } else { raw_b.to_ascii_lowercase() };
                    if b == b'^' { caret_count += 1; }
                    if first_slash_or_q.is_none() && (b == b'/' || b == b'?') {
                        first_slash_or_q = Some(self.pattern_arena.len() - pat_start);
                    }
                    self.pattern_arena.push(b);
                }
            }
            let pat_len = self.pattern_arena.len() - pat_start;
            if caret_count > 0 && exceeds_caret_lit_sep_duality(&self.pattern_arena[pat_start..]) {
                self.pattern_arena.truncate(pat_start);
                self.domain_store.rollback(dom_ckpt);
                return false;
            }

            // Classify fast-path match modes.
            // ONLY `PureDomain` (`||domain.tld^`) goes into `domain_index` so high-traffic sites
            // with path rules (`||youtube.com/api/stats/ads^`) stay indexed by their rare path tokens.
            let pat_slice = &self.pattern_arena[pat_start..pat_start + pat_len];
            let mut domain_key: Option<(u32, usize, bool)> = None;
            let mut is_pure_domain = false;
            if f.host_anchor() && !f.end_anchor() && !match_case && pat_len >= 2 && pat_slice[pat_len - 1] == b'^' {
                let dom = &pat_slice[..pat_len - 1];
                if dom.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-') {
                    is_pure_domain = true;
                    f.set_mode(MODE_PURE_DOMAIN);
                    if is_clean_index_domain(dom) {
                        domain_key = Some((hash_domain_rev(dom), dom.len(), !dom.contains(&b'.')));
                    }
                }
            }
            if !is_pure_domain {
                if f.host_anchor() {
                    if let Some(sep) = first_slash_or_q {
                        if sep > 0
                            && !match_case
                            && !f.end_anchor()
                            && !has_star
                            && (caret_count == 0 || (caret_count == 1 && pat_slice[pat_len - 1] == b'^'))
                            && is_clean_index_domain(&pat_slice[..sep])
                        {
                            f.set_mode(MODE_HOST_PREFIX);
                        }
                    }
                } else if !f.start_anchor() && !f.end_anchor() && !match_case && pat_len > 0 && !has_star && caret_count == 0 {
                    f.set_mode(MODE_PURE_SUBSTR);
                }
            }

            let anchored_start = f.host_anchor() || f.start_anchor();
            let anchored_end = f.end_anchor();
            let is_doc_exc = f.exception() && (f.kinds & Kind::Document as u16) != 0;
            let is_net_rule = !f.exception() || (f.kinds & ALL_BUT_DOCUMENT) != 0;

            let (doc_token, net_token) = if domain_key.is_some() {
                (None, None)
            } else {
                let pat_full = &self.pattern_arena[pat_start..pat_start + pat_len];
                let dt = if is_doc_exc {
                    best_token(pat_full, anchored_start, anchored_end, &self.doc_index)
                } else {
                    None
                };
                let nt = if is_net_rule {
                    best_token(pat_full, anchored_start, anchored_end, &self.index)
                } else {
                    None
                };
                (dt, nt)
            };

            if is_pure_domain {
                self.pattern_arena.pop();
            }
            let final_pat_len = self.pattern_arena.len() - pat_start;
            let (Ok(ps), Ok(pl)) = (u32::try_from(pat_start), u32::try_from(final_pat_len)) else {
                self.pattern_arena.truncate(pat_start);
                self.domain_store.rollback(dom_ckpt);
                return false;
            };
            if ps.checked_add(pl).is_none() {
                self.pattern_arena.truncate(pat_start);
                self.domain_store.rollback(dom_ckpt);
                return false;
            }
            let Some(text_id) = self.keep_text(line) else {
                self.pattern_arena.truncate(pat_start);
                self.domain_store.rollback(dom_ckpt);
                return false;
            };

            if domain_key.is_some() {
                f.flags |= FLAG_IN_DOMAIN_IDX;
            }
            if is_doc_exc {
                self.has_doc_exceptions = true;
                if let Some((dk, dlen, single)) = domain_key {
                    self.doc_domain_index.insert(dk, id);
                    self.doc_domain_len_mask |= len_bit(dlen);
                    if single { self.doc_domain_has_single_label = true; }
                } else if let Some((t, tlen, first_bit, is_http)) = doc_token {
                    self.doc_index.insert(t, id);
                    self.doc_tok_len_mask |= len_bit(tlen);
                    self.doc_tok_first_mask |= first_bit;
                    if is_http { self.doc_has_http_scheme_token = true; }
                } else {
                    self.doc_untokened.push(id);
                }
            }
            if is_net_rule {
                let net_kinds = f.kinds & ALL_BUT_DOCUMENT;
                if f.exception() { self.has_net_exceptions = true; }
                if let Some((dk, dlen, single)) = domain_key {
                    self.domain_index.insert(dk, id);
                    self.domain_kinds_mask |= net_kinds;
                    self.domain_len_mask |= len_bit(dlen);
                    if single { self.domain_has_single_label = true; }
                    if f.exception() { self.has_domain_exceptions = true; }
                } else if let Some((t, tlen, first_bit, is_http)) = net_token {
                    self.index.insert(t, id);
                    self.token_kinds_mask |= net_kinds;
                    self.tok_len_mask |= len_bit(tlen);
                    self.tok_first_mask |= first_bit;
                    if is_http { self.has_http_scheme_token = true; }
                    if f.exception() { self.has_token_exceptions = true; }
                    if f.important() { self.has_token_important = true; }
                } else {
                    self.untokened.push(id);
                    self.untokened_kinds_mask |= net_kinds;
                    if f.exception() { self.has_untokened_exceptions = true; }
                    if f.important() { self.has_untokened_important = true; }
                }
            }
            f.pat = Span { start: ps, len: pl };
            f.text = text_id;
            self.nets.push(f);
            self.counts.network += 1;
            true
        }

        fn apply_badfilters(&mut self) {
            if self.pending_bad_spans.is_empty() { return; }
            let pending_arena = core::mem::take(&mut self.pending_bad_arena);
            let pending_spans = core::mem::take(&mut self.pending_bad_spans);
            let mut batch = FlatStrSet::default();
            batch.reserve_hint(pending_spans.len());
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            let mut batch_len_mask = 0u64;
            for sp in pending_spans {
                let target = sp.slice(&pending_arena);
                if self.applied_badfilters.insert(target) {
                    batch.insert(target);
                    min_len = min_len.min(target.len());
                    max_len = max_len.max(target.len());
                    batch_len_mask |= len_bit(target.len());
                }
            }
            if batch.is_empty() { return; }

            let mut dead_count = 0usize;
            let mut killed_net_dom = false;
            let mut killed_net_tok = false;
            let mut killed_doc_dom = false;
            let mut killed_doc_tok = false;
            for i in 0..self.nets.len() {
                if self.nets[i].dead() { continue; }
                let ti = self.nets[i].text as usize;
                let start = if ti == 0 { 0 } else { self.text_ends[ti - 1] as usize };
                let end = self.text_ends[ti] as usize;
                let tlen = end - start;
                if tlen < min_len || tlen > max_len || (batch_len_mask & len_bit(tlen)) == 0 { continue; }
                let text = &self.texts[start..end];
                if batch.contains(text) {
                    let f = &mut self.nets[i];
                    f.flags |= FLAG_DEAD;
                    dead_count += 1;
                    let in_dom = f.in_domain_idx();
                    if f.exception() && (f.kinds & Kind::Document as u16) != 0 {
                        if in_dom { killed_doc_dom = true; } else { killed_doc_tok = true; }
                    }
                    if !f.exception() || (f.kinds & ALL_BUT_DOCUMENT) != 0 {
                        if in_dom { killed_net_dom = true; } else { killed_net_tok = true; }
                    }
                }
            }
            if dead_count == 0 { return; }
            let nets = &self.nets;
            if killed_net_dom {
                let mut dom_kinds = 0u16;
                let mut dom_exc = false;
                self.domain_index.retain_ids_and_visit(
                    |id| !nets[id as usize].dead(),
                    |id| {
                        let f = nets[id as usize];
                        dom_kinds |= f.kinds & ALL_BUT_DOCUMENT;
                        if f.exception() { dom_exc = true; }
                    },
                );
                self.domain_kinds_mask = dom_kinds;
                self.has_domain_exceptions = dom_exc;
            }
            if killed_net_tok {
                let mut tok_kinds = 0u16;
                let mut tok_exc = false;
                let mut tok_imp = false;
                self.index.retain_ids_and_visit(
                    |id| !nets[id as usize].dead(),
                    |id| {
                        let f = nets[id as usize];
                        tok_kinds |= f.kinds & ALL_BUT_DOCUMENT;
                        if f.exception() { tok_exc = true; }
                        if f.important() { tok_imp = true; }
                    },
                );
                self.token_kinds_mask = tok_kinds;
                self.has_token_exceptions = tok_exc;
                self.has_token_important = tok_imp;

                self.untokened.retain(|&id| !nets[id as usize].dead());
                let mut untok_kinds = 0u16;
                let mut untok_exc = false;
                let mut untok_imp = false;
                for &id in &self.untokened {
                    let f = nets[id as usize];
                    untok_kinds |= f.kinds & ALL_BUT_DOCUMENT;
                    if f.exception() { untok_exc = true; }
                    if f.important() { untok_imp = true; }
                }
                self.untokened_kinds_mask = untok_kinds;
                self.has_untokened_exceptions = untok_exc;
                self.has_untokened_important = untok_imp;
            }
            if killed_net_dom || killed_net_tok {
                self.has_net_exceptions =
                    self.has_domain_exceptions || self.has_token_exceptions || self.has_untokened_exceptions;
            }
            if killed_doc_dom {
                self.doc_domain_index.retain_ids_and_visit(|id| !nets[id as usize].dead(), |_| {});
            }
            if killed_doc_tok {
                self.doc_index.retain_ids_and_visit(|id| !nets[id as usize].dead(), |_| {});
                self.doc_untokened.retain(|&id| !nets[id as usize].dead());
            }
            if killed_doc_dom || killed_doc_tok {
                self.has_doc_exceptions =
                    !self.doc_domain_index.is_empty() || !self.doc_index.is_empty() || !self.doc_untokened.is_empty();
            }
            self.counts.network -= dead_count;
        }

        fn add_cosmetic(&mut self, domains: &str, sep: &str, selector: &str) -> bool {
            let exception = sep.starts_with("#@");
            // Procedural (`#?#`), style injection (`#$#`), scriptlets and HTML filters.
            if sep != "##" && sep != "#@#" { return false; }
            let selector = selector.trim();
            let sb = selector.as_bytes();
            if sb.is_empty() || sb[0] == b'^' || selector.starts_with("+js(") { return false; }
            if self.counts.cosmetic >= MAX_COSMETIC_RULES { return false; }

            let has_domain_text = !domains.trim().is_empty();
            // Ultra-fast single-pass path for simple generic `.class-name` / `#id-name` selectors.
            if !has_domain_text && !exception && sb.len() >= 2 && (sb[0] == b'.' || sb[0] == b'#') {
                if sb[1..].iter().all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_' || c >= 0x80) {
                    let Ok(sel_id) = u32::try_from(self.generic_spans.len()) else { return false };
                    if sel_id & MULTI_BIT != 0 { return false; }
                    let Some(span) = push_span(&mut self.cosmetic_texts, selector) else { return false };
                    self.generic_spans.push(span);
                    if sb[0] == b'.' {
                        self.generic_by_class.insert(&selector[1..], sel_id);
                    } else {
                        self.generic_by_id.insert(&selector[1..], sel_id);
                    }
                    self.counts.cosmetic += 1;
                    return true;
                }
            }

            if !plain_selector(selector) { return false; }
            if !has_domain_text {
                if exception {
                    self.generic_off.insert(selector);
                    self.counts.cosmetic += 1;
                    return true;
                }
                if let Some(key) = selector_key(selector) {
                    let Ok(sel_id) = u32::try_from(self.generic_spans.len()) else { return false };
                    if sel_id & MULTI_BIT != 0 { return false };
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
            let dom_ckpt = self.domain_store.checkpoint();
            let Some(domains_idx) = self.domain_store.parse(domains, ',') else {
                self.domain_store.rollback(dom_ckpt);
                return false;
            };
            let Ok(id) = u32::try_from(self.specific.len()) else {
                self.domain_store.rollback(dom_ckpt);
                return false;
            };
            if id & MULTI_BIT != 0 {
                self.domain_store.rollback(dom_ckpt);
                return false;
            }
            let Some(span) = push_span(&mut self.cosmetic_texts, selector) else {
                self.domain_store.rollback(dom_ckpt);
                return false;
            };
            let on_spans = self.domain_store.on_spans(domains_idx);
            if on_spans.is_empty() {
                self.specific_negated.push(id);
            } else {
                let arena = &self.domain_store.arena;
                for &sp in on_spans {
                    let d = sp.slice(arena);
                    if d.ends_with(".*") { self.has_specific_entity = true; }
                    self.specific_by_domain.insert(d, id);
                }
            }
            self.specific.push(Specific { domains_idx, selector: span, exception });
            self.counts.cosmetic += 1;
            true
        }

        #[inline(always)]
        fn net_matches<'a>(&self, f: Net, url: &ParsedUrl<'a>, ctx: &mut MatchCtx<'a>) -> bool {
            let pat = f.pat.bytes(&self.pattern_arena);
            match f.mode() {
                MODE_PURE_DOMAIN => matches_pure_domain(url.raw_host().as_bytes(), pat),
                MODE_PURE_SUBSTR => matches_pure_substr(ctx.no_frag_bytes(url), pat),
                MODE_HOST_PREFIX => matches_host_prefix(url, ctx.no_frag_bytes(url), pat),
                _ => {
                    let s = ctx.no_frag_bytes(url);
                    if f.match_case() {
                        matches_glob::<true>(f, pat, url, s)
                    } else {
                        matches_glob::<false>(f, pat, url, s)
                    }
                }
            }
        }

        /// Judges one request. A page an `@@...$document` exception covers passes all.
        pub fn check(&self, r: &Request) -> Verdict {
            let Some(url) = ParsedUrl::parse(r.url) else { return Verdict::Pass };
            // `@@||site^$document`: the person's lists trust this page with everything.
            if self.has_doc_exceptions && self.page_exceptions(r.page).0 { return Verdict::Pass; }
            let kind = r.kind as u16;
            let can_early_block = !self.has_net_exceptions;
            let mut st = CheckState::default();
            let mut ctx = MatchCtx::new(url.raw_host(), r.page);
            let mut done = false;

            // Stage 1: O(labels) right-to-left domain suffix lookup for pure-domain `||domain^` rules.
            if (self.domain_kinds_mask & kind) != 0 {
                for_each_domain_suffix_hash(
                    url.raw_host().as_bytes(),
                    self.domain_has_single_label,
                    self.domain_len_mask,
                    |dh| {
                        let ids = self.domain_index.get(dh);
                        if !ids.is_empty() && self.eval_net_ids(ids, kind, can_early_block, &url, &mut ctx, &mut st) {
                            done = true;
                            return false;
                        }
                        true
                    },
                );
                // If a pure-domain block matched and neither `token_index` nor `untokened` can
                // except or override via `$important`, return immediately without scanning path/query!
                if !done
                    && st.block.is_some()
                    && !self.has_token_exceptions
                    && !self.has_token_important
                    && !self.has_untokened_exceptions
                    && !self.has_untokened_important
                {
                    done = true;
                }
            }

            // Stage 2: 1-cycle/byte streaming token scan + first-char/length-mask & adaptive Bloom token index.
            if !done && (self.token_kinds_mask & kind) != 0 {
                let scan_start = if !self.has_http_scheme_token {
                    url.skip_http_scheme_offset()
                } else {
                    0
                };
                let mut first_hit: u32 = 0;
                let mut seen: Option<[u32; 64]> = None;
                for_each_token_hash_no_frag(
                    &url.full.as_bytes()[scan_start..],
                    self.tok_len_mask,
                    self.tok_first_mask,
                    |t| {
                        let ids = self.index.get(t);
                        if !ids.is_empty() {
                            if !seen_token_insert(&mut first_hit, &mut seen, t) {
                                return true;
                            }
                            if self.eval_net_ids(ids, kind, can_early_block, &url, &mut ctx, &mut st) {
                                done = true;
                                return false;
                            }
                        }
                        true
                    },
                );
            }

            // Stage 3: Untokened rules (only when needed for `kind`).
            if !done && (self.untokened_kinds_mask & kind) != 0 {
                self.eval_net_ids(&self.untokened, kind, can_early_block, &url, &mut ctx, &mut st);
            }

            match (st.important, st.block, st.except) {
                (Some(b), _, _) => Verdict::Block(b),
                (None, Some(b), Some(_)) => Verdict::Excepted(b),
                (None, Some(b), None) => Verdict::Block(b),
                _ => Verdict::Pass,
            }
        }

        #[inline(always)]
        fn eval_net_ids<'a>(
            &self,
            ids: &[u32],
            kind: u16,
            can_early_block: bool,
            url: &ParsedUrl<'a>,
            ctx: &mut MatchCtx<'a>,
            st: &mut CheckState,
        ) -> bool {
            for &id in ids {
                let f = self.nets[id as usize];
                if f.kinds & kind == 0 { continue; }
                if f.exception() {
                    if st.except.is_some() { continue; }
                } else if st.block.is_some() && !f.important() {
                    continue;
                }
                // Match URL pattern BEFORE costly PSL / page-host checks!
                if !self.net_matches(f, url, ctx) { continue; }
                if let Some(want_third) = f.third() {
                    if ctx.is_third() != want_third { continue; }
                }
                if f.domains_idx != NO_DOMAINS && !ctx.domains_apply(&self.domain_store, f.domains_idx) { continue; }
                if f.to_idx != NO_DOMAINS && !ctx.to_apply(&self.domain_store, f.to_idx) { continue; }
                if f.exception() {
                    st.except = Some(id);
                } else if f.important() {
                    st.important = Some(id);
                    return true;
                } else {
                    st.block = Some(id);
                    if can_early_block { return true; }
                }
            }
            false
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
            let mut ctx = MatchCtx::new(url.raw_host(), url.full);
            let mut eval = |ids: &[u32]| -> bool {
                for &id in ids {
                    let f = self.nets[id as usize];
                    if !self.net_matches(f, url, &mut ctx) { continue; }
                    if f.domains_idx != NO_DOMAINS {
                        let host = HostBuf::from_raw(url.raw_host());
                        if !self.domain_store.applies(f.domains_idx, host.as_str()) { continue; }
                    }
                    if f.document() { all = true; elem = true; }
                    if f.elemhide() { elem = true; }
                    if f.generichide() { generic = true; }
                    if all && elem && generic { return true; }
                }
                false
            };
            let mut done = false;
            if !self.doc_domain_index.is_empty() {
                for_each_domain_suffix_hash(
                    url.raw_host().as_bytes(),
                    self.doc_domain_has_single_label,
                    self.doc_domain_len_mask,
                    |dh| {
                        let ids = self.doc_domain_index.get(dh);
                        if !ids.is_empty() && eval(ids) {
                            done = true;
                            return false;
                        }
                        true
                    },
                );
            }
            if !done && !self.doc_index.is_empty() {
                let scan_start = if !self.doc_has_http_scheme_token {
                    url.skip_http_scheme_offset()
                } else {
                    0
                };
                let mut first_hit: u32 = 0;
                let mut seen: Option<[u32; 64]> = None;
                for_each_token_hash_no_frag(
                    &url.full.as_bytes()[scan_start..],
                    self.doc_tok_len_mask,
                    self.doc_tok_first_mask,
                    |t| {
                        let ids = self.doc_index.get(t);
                        if !ids.is_empty() {
                            if !seen_token_insert(&mut first_hit, &mut seen, t) {
                                return true;
                            }
                            if eval(ids) {
                                done = true;
                                return false;
                            }
                        }
                        true
                    },
                );
            }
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
            let mut out: Vec<&'a str> = if !no_generic && !self.generic_always.is_empty() {
                Vec::with_capacity(self.generic_always.len() + 16)
            } else {
                Vec::with_capacity(24)
            };
            let mut site_unhide: Vec<&'a str> = Vec::new();

            // Site rules with only negated domains (`~a.com##.x`) are disjoint from `specific_by_domain`.
            for &id in &self.specific_negated {
                let s = self.specific[id as usize];
                if !self.domain_store.applies(s.domains_idx, host) { continue; }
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
                    let s = self.specific[id as usize];
                    if !self.domain_store.applies(s.domains_idx, host) { continue; }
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
            if out.len() > 1 {
                out.sort_unstable();
                out.dedup();
            }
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

    /// Returns `true` if `dom` is a clean dot-separated ASCII hostname suitable for `domain_index`.
    #[inline]
    fn is_clean_index_domain(dom: &[u8]) -> bool {
        if dom.is_empty() || dom[0] == b'.' || dom[dom.len() - 1] == b'.' {
            return false;
        }
        let mut prev_dot = false;
        for &b in dom {
            if b == b'.' {
                if prev_dot { return false; }
                prev_dot = true;
            } else if b.is_ascii_alphanumeric() || b == b'-' {
                prev_dot = false;
            } else {
                return false;
            }
        }
        true
    }

    /// Streams reversed domain-suffix hashes right-to-left over `raw_host` (ignoring trailing `.`).
    /// Skips finalization & probing for suffix lengths absent from `len_mask`.
    /// Stops early if `f` returns `false`.
    #[inline]
    fn for_each_domain_suffix_hash(
        raw_host: &[u8],
        include_single_label: bool,
        len_mask: u64,
        mut f: impl FnMut(u32) -> bool,
    ) {
        let mut hl = raw_host.len();
        while hl > 0 && raw_host[hl - 1] == b'.' {
            hl -= 1;
        }
        if hl == 0 { return; }
        let host = &raw_host[..hl];
        let mut h: u32 = 0x811c_9dc5;
        let mut dots: usize = 0;
        let mut i = hl;
        while i > 0 {
            i -= 1;
            let b = host[i];
            if b == b'.' {
                let slen = hl - i - 1;
                if (dots > 0 || include_single_label)
                    && (len_mask & len_bit(slen)) != 0
                    && !f(finalize_hash(h ^ (slen as u32)))
                {
                    return;
                }
                dots += 1;
                h = stream_hash_step(h, b'.');
            } else {
                h = stream_hash_step(h, ASCII_LOWER[b as usize]);
            }
        }
        if (dots > 0 || include_single_label) && (len_mask & len_bit(hl)) != 0 {
            f(finalize_hash(h ^ (hl as u32)));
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
        let bytes = line.as_bytes();
        let mut from = 0;
        while let Some(rel) = line[from..].find('#') {
            let i = from + rel;
            let sep: Option<&'static str> = if i + 1 < bytes.len() {
                match bytes[i + 1] {
                    b'#' => Some("##"),
                    b'@' => {
                        if i + 2 < bytes.len() {
                            match bytes[i + 2] {
                                b'#' => Some("#@#"),
                                b'?' if i + 3 < bytes.len() && bytes[i + 3] == b'#' => Some("#@?#"),
                                b'$' if i + 3 < bytes.len() && bytes[i + 3] == b'#' => Some("#@$#"),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }
                    b'?' if i + 2 < bytes.len() && bytes[i + 2] == b'#' => Some("#?#"),
                    b'$' if i + 2 < bytes.len() && bytes[i + 2] == b'#' => Some("#$#"),
                    b'%' if i + 2 < bytes.len() && bytes[i + 2] == b'#' => Some("#%#"),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(sep) = sep {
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

    /// Authority byte classification LUT for single-branch URL host scanning:
    /// 0 = host char, 1 = authority terminator (`/`, `?`, `#`, `\`), 2 = `@`, 3 = `:`.
    const AUTH_CLASS: [u8; 256] = {
        let mut t = [0u8; 256];
        t[b'/' as usize] = 1;
        t[b'?' as usize] = 1;
        t[b'#' as usize] = 1;
        t[b'\\' as usize] = 1;
        t[b'@' as usize] = 2;
        t[b':' as usize] = 3;
        t
    };

    /// Zero-copy parsed URL slice + host byte range; scans only through the authority.
    struct ParsedUrl<'a> {
        full: &'a str,
        host: core::ops::Range<usize>,
        /// 8 for `https://`, 7 for `http://`, 0 otherwise.
        http_scheme_len: u8,
    }

    impl<'a> ParsedUrl<'a> {
        #[inline]
        fn parse(url: &'a str) -> Option<ParsedUrl<'a>> {
            let bytes = url.as_bytes();
            let (mut start, is_special, http_scheme_len) = if bytes.starts_with(b"https://") {
                (8usize, true, 8u8)
            } else if bytes.starts_with(b"http://") {
                (7usize, true, 7u8)
            } else {
                // General RFC 3986 scheme check before `://` so relative paths, `javascript:`,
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
                let scheme = &bytes[..scheme_end];
                let special = scheme.eq_ignore_ascii_case(b"http")
                    || scheme.eq_ignore_ascii_case(b"https")
                    || scheme.eq_ignore_ascii_case(b"ws")
                    || scheme.eq_ignore_ascii_case(b"wss")
                    || scheme.eq_ignore_ascii_case(b"ftp");
                (scheme_end + 3, special, 0u8)
            };
            // WHATWG URL special schemes ignore consecutive `/` and `\` immediately after `://`.
            if is_special {
                while start < bytes.len() && matches!(bytes[start], b'/' | b'\\') {
                    start += 1;
                }
            }
            // Single-pass LUT-driven authority scan tracking last `@` and first `:` after it.
            let mut end = start;
            let mut host_start = start;
            let mut first_colon: usize = usize::MAX;
            while end < bytes.len() {
                let cls = AUTH_CLASS[bytes[end] as usize];
                if cls != 0 {
                    if cls == 1 { break; }
                    if cls == 2 {
                        host_start = end + 1;
                        first_colon = usize::MAX;
                    } else if first_colon == usize::MAX {
                        first_colon = end;
                    }
                }
                end += 1;
            }
            let host_end = if bytes.get(host_start) == Some(&b'[') {
                match bytes[host_start..end].iter().position(|&b| b == b']') {
                    Some(j) => host_start + j + 1,
                    None => end,
                }
            } else if first_colon != usize::MAX {
                first_colon
            } else {
                end
            };
            Some(ParsedUrl { full: url, host: host_start..host_end, http_scheme_len })
        }

        #[inline(always)]
        fn raw_host(&self) -> &'a str { &self.full[self.host.clone()] }

        #[inline(always)]
        fn skip_http_scheme_offset(&self) -> usize { self.http_scheme_len as usize }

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

    #[derive(Default)]
    struct CheckState {
        block: Option<u32>,
        except: Option<u32>,
        important: Option<u32>,
    }

    /// Returns the trailing two dot-separated labels of `host` (with trailing dots already trimmed),
    /// e.g. `"static.hotjar.com"` -> `Some(b"hotjar.com")`, or `None` if fewer than 2 labels.
    #[inline]
    fn last_two_labels(host: &[u8]) -> Option<&[u8]> {
        let mut dots = 0usize;
        let mut i = host.len();
        while i > 0 {
            i -= 1;
            if host[i] == b'.' {
                dots += 1;
                if dots == 2 {
                    return Some(&host[i + 1..]);
                }
            }
        }
        if dots == 1 { Some(host) } else { None }
    }

    /// Tiny lazy context for `no_frag`, `third`, `$domain=`, and `$to=`.
    /// Avoids placing 512B host buffers on `Engine::check`'s hot stack frame.
    struct MatchCtx<'a> {
        raw_url_host: &'a str,
        page: &'a str,
        raw_page_host: Option<&'a str>,
        no_frag: Option<&'a [u8]>,
        third: Option<bool>,
    }

    impl<'a> MatchCtx<'a> {
        #[inline(always)]
        fn new(raw_url_host: &'a str, page: &'a str) -> Self {
            Self { raw_url_host, page, raw_page_host: None, no_frag: None, third: None }
        }

        #[inline(always)]
        fn no_frag_bytes(&mut self, url: &ParsedUrl<'a>) -> &'a [u8] {
            *self.no_frag.get_or_insert_with(|| url.no_frag_bytes())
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
            let rph = self.raw_page_host();
            if self.raw_url_host == rph {
                self.third = Some(false);
                return false;
            }
            let uh_trim = self.raw_url_host.trim_end_matches('.');
            let ph_trim = rph.trim_end_matches('.');
            if uh_trim.eq_ignore_ascii_case(ph_trim) {
                self.third = Some(false);
                return false;
            }
            // Sound PSL short-circuit: `psl::domain_str` always returns at least 2 dot-separated
            // labels (`<reg>.<suffix>`). If both hosts have >=2 labels and their trailing 2 labels
            // differ case-insensitively, their eTLD+1 domains CANNOT be equal -> guaranteed third-party!
            if let (Some(u2), Some(p2)) = (last_two_labels(uh_trim.as_bytes()), last_two_labels(ph_trim.as_bytes())) {
                if !u2.eq_ignore_ascii_case(p2) {
                    self.third = Some(true);
                    return true;
                }
            }
            let uh_buf = HostBuf::from_raw(self.raw_url_host);
            let ph_buf = HostBuf::from_raw(rph);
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
        fn domains_apply(&mut self, store: &DomainStore, idx: u32) -> bool {
            let ph_buf = HostBuf::from_raw(self.raw_page_host());
            store.applies(idx, ph_buf.as_str())
        }

        #[inline(never)]
        fn to_apply(&self, store: &DomainStore, idx: u32) -> bool {
            let uh_buf = HostBuf::from_raw(self.raw_url_host);
            store.applies(idx, uh_buf.as_str())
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
    fn matches_host_prefix(t: &ParsedUrl, no_frag: &[u8], pat: &[u8]) -> bool {
        let Some(sep) = pat.iter().position(|&b| b == b'/' || b == b'?') else { return false };
        let dom = &pat[..sep];
        let host = t.raw_host().as_bytes();
        let hl = host.len();
        let dl = dom.len();
        if hl < dl { return false; }
        if hl > dl && host[hl - dl - 1] != b'.' { return false; }
        if !host[hl - dl..].eq_ignore_ascii_case(dom) { return false; }
        let rest = &pat[sep..];
        let tail = &no_frag[t.host.end..];
        if rest.last() == Some(&b'^') {
            let prefix = &rest[..rest.len() - 1];
            if tail.len() < prefix.len() { return false; }
            if !tail[..prefix.len()].eq_ignore_ascii_case(prefix) { return false; }
            tail.len() == prefix.len() || separator(tail[prefix.len()])
        } else {
            tail.len() >= rest.len() && tail[..rest.len()].eq_ignore_ascii_case(rest)
        }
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

    /// SWAR zero-byte test: non-zero iff `w` contains `byte`; lowest set `0x80` bit
    /// (`trailing_zeros() >> 3`) is always the exact index of the first matching byte.
    #[inline(always)]
    fn has_byte_u64(w: u64, byte: u8) -> u64 {
        const H: u64 = 0x8080_8080_8080_8080;
        const L: u64 = 0x0101_0101_0101_0101;
        let x = w ^ (byte as u64 * L);
        x.wrapping_sub(L) & !x & H
    }

    /// Guaranteed O(|haystack| + |needle|) time, O(1) space, zero-allocation substring search.
    /// Uses SWAR 8-byte rare-endpoint acceleration + other-endpoint guard for short needles and
    /// Crochemore-Perrin Two-Way for longer needles so adversarial repetitive patterns
    /// cannot trigger quadratic blowup.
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
            if !CANON_SEP {
                // Most URL filter substrings start with `/` or `.`; scan the rarer last byte with SWAR!
                let scan_last = matches!(first, b'/' | b'.' | b'?' | b'&' | b'=');
                let (probe_byte, probe_off) = if scan_last { (last, nl - 1) } else { (first, 0) };
                let or_mask = if !MATCH_CASE && probe_byte.is_ascii_lowercase() {
                    0x2020_2020_2020_2020u64
                } else {
                    0u64
                };
                while i + 8 <= end + 1 {
                    let p = i + probe_off;
                    let w = u64::from_le_bytes([
                        haystack[p], haystack[p + 1], haystack[p + 2], haystack[p + 3],
                        haystack[p + 4], haystack[p + 5], haystack[p + 6], haystack[p + 7],
                    ]);
                    let mask = has_byte_u64(w | or_mask, probe_byte);
                    if mask == 0 {
                        i += 8;
                        continue;
                    }
                    i += (mask.trailing_zeros() >> 3) as usize;
                    let other_ok = if scan_last {
                        eq_byte::<MATCH_CASE, false>(haystack[i], first)
                    } else {
                        eq_byte::<MATCH_CASE, false>(haystack[i + nl - 1], last)
                    };
                    if other_ok && eq_pat_slice::<MATCH_CASE, false, DOT_PREFIX>(&haystack[i..i + nl], needle, 0) {
                        return Some(i);
                    }
                    i += 1;
                }
            }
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

    fn matches_glob<const MATCH_CASE: bool>(f: Net, p: &[u8], t: &ParsedUrl, s: &[u8]) -> bool {
        if f.start_anchor() { return glob::<MATCH_CASE>(p, s, 0, f.end_anchor(), false); }
        if f.host_anchor() {
            let h = t.host.clone();
            if let Some(star_pos) = p.iter().position(|&b| b == b'*') {
                // Monotonicity: matching `first_seg` at the earliest host boundary maximizes
                // the remaining suffix for `*rest`, so checking `*rest` once is exact.
                let first_seg = &p[..star_pos];
                let rest = &p[star_pos + 1..];
                let Some(next) = find_seg_host_aligned::<MATCH_CASE>(first_seg, s, h.start, h.end) else {
                    return false;
                };
                return glob::<MATCH_CASE>(rest, s, next, f.end_anchor(), true);
            }
            if f.end_anchor() {
                return match_seg_end_host_aligned::<MATCH_CASE>(p, s, h.start, h.end);
            }
            return find_seg_host_aligned::<MATCH_CASE>(p, s, h.start, h.end).is_some();
        }
        if p.is_empty() { return true; }
        glob::<MATCH_CASE>(p, s, 0, f.end_anchor(), true)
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

    /// Lazy register + stack-resident 2-way set-associative cache of non-zero token hashes seen
    /// in a single URL, preventing repeated-token DoS without heap allocations or eager stack zeroing.
    /// Returns `true` if `t` was not yet seen and was inserted.
    #[inline]
    fn seen_token_insert(first_hit: &mut u32, cache: &mut Option<[u32; 64]>, t: u32) -> bool {
        if *first_hit == 0 {
            *first_hit = t;
            return true;
        }
        if *first_hit == t {
            return false;
        }
        let slots = cache.get_or_insert_with(|| {
            let mut arr = [0u32; 64];
            let b0 = ((*first_hit as usize) & 31) * 2;
            arr[b0] = *first_hit;
            arr
        });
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

    /// Streams token hashes directly from raw URL bytes (stopping at `#`) using a tight nested
    /// 1-cycle/byte rotate-add loop with first-byte + length bitmask pre-filtering and zero allocations.
    /// Stops early if `f` returns `false`.
    #[inline]
    fn for_each_token_hash_no_frag(
        s: &[u8],
        len_mask: u64,
        first_mask: u64,
        mut f: impl FnMut(u32) -> bool,
    ) {
        let n = s.len();
        let mut i = 0usize;
        while i < n {
            let mut lc = TOKEN_LOWER[s[i] as usize];
            if lc == 0 {
                if s[i] == b'#' { return; }
                i += 1;
                continue;
            }
            let first_lc = lc;
            let mut h = stream_hash_step(0x811c_9dc5, lc);
            let mut len = 1usize;
            i += 1;
            while i < n {
                lc = TOKEN_LOWER[s[i] as usize];
                if lc == 0 { break; }
                h = stream_hash_step(h, lc);
                len += 1;
                i += 1;
            }
            if len > 1
                && (first_mask & FIRST_CHAR_BIT[first_lc as usize]) != 0
                && (len_mask & len_bit(len)) != 0
                && !f(finalize_hash(h ^ (len as u32)))
            {
                return;
            }
            if i < n {
                if s[i] == b'#' { return; }
                i += 1;
            }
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

    /// The filter's best index key: `(token_hash, token_len, first_char_bit, is_http_scheme_token)`
    /// chosen to minimize bucket crowding in `map`, breaking ties by length and specificity.
    /// `None` if the pattern has no whole token.
    fn best_token(p: &[u8], anchored_start: bool, anchored_end: bool, map: &TokenMap) -> Option<(u32, usize, u64, bool)> {
        let mut best: Option<(u32, usize, u64, usize, i32, bool)> = None;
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
            let h = hash_token_bytes(t);
            let base_penalty = if is_common {
                64
            } else if t.len() == 2 {
                2
            } else if t.len() == 3 {
                1
            } else {
                0
            };
            let cost = map.bucket_len(h) + base_penalty;
            if cost == 0 && !is_common && t.len() >= 6 && (first_slash.is_none() || first_slash.is_some_and(|sl| start > sl)) {
                let is_http = t.eq_ignore_ascii_case(b"http") || t.eq_ignore_ascii_case(b"https");
                return Some((h, t.len(), FIRST_CHAR_BIT[t[0] as usize], is_http));
            }
            if best.is_none_or(|(_, _, _, bc, bs, _)| cost < bc || (cost == bc && tie_score > bs)) {
                let is_http = t.eq_ignore_ascii_case(b"http") || t.eq_ignore_ascii_case(b"https");
                best = Some((h, t.len(), FIRST_CHAR_BIT[t[0] as usize], cost, tie_score, is_http));
            }
        }
        best.map(|(h, tlen, fbit, _, _, is_http)| (h, tlen, fbit, is_http))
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
            if bt.contains("important") {
                assert!(
                    ot.contains("important"),
                    "{ctx}: baseline matched $important ({bt}) but opt matched ({ot}) on {url}"
                );
            }
        }
        (baseline::Verdict::Excepted(bid), Verdict::Excepted(oid)) => {
            assert!(!base.filter_text(bid).is_empty() && !opt.filter_text(oid).is_empty());
        }
        _ => panic!(
            "{ctx}: VERDICT MISMATCH on url={url:?} page={page:?} kind={kind:?}: base={bv:?} ({:?}) vs opt={ov:?} ({:?})",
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
        "{ctx}: counts mismatch: base={bc:?} vs opt={oc:?}"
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

#[test]
fn parity_host_prefix_spill_and_per_kind_precedence() {
    // High-fanout host with 20 MODE_HOST_PREFIX rules (first 8 go to domain_index, rest spill
    // into token index) plus exceptions, $important overrides, and per-kind masks.
    let mut rules = String::new();
    for i in 0..20usize {
        rules.push_str(&format!("||mega.example.com/ad/slot_{i}^\n"));
    }
    rules.push_str(
        "||mega.example.com/ad/slot_3/allow^$script\n\
         @@||mega.example.com/ad/slot_3^$script\n\
         ||mega.example.com/ad/slot_15^$important,image\n\
         @@||mega.example.com/ad/slot_15^$image\n\
         ||imp-only.example^\n\
         ||imp-only.example^$important,script\n\
         ||exc-kind.example^\n\
         @@||exc-kind.example^$image\n\
         ||multi.example/a^\n\
         ||multi.example?q=1^\n\
         ||multi.example/^\n\
         @@||doc-hp.example/trust/$document\n\
         @@||doc-hp.example/elem/$elemhide\n\
         @@||doc-hp.example/gen/$generichide\n\
         ||doc-hp.example/ad.js\n",
    );

    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&rules);
    opt.add_list(&rules);
    assert_counts_parity(&base, &opt, "hp_spill");

    let page = "https://news.example/";
    let kinds = [Kind::Script, Kind::Image, Kind::Xhr, Kind::Ping, Kind::Other];
    let mut urls = vec![
        "https://mega.example.com/ad/slot_0".to_string(),
        "https://mega.example.com/ad/slot_0?x=1".to_string(),
        "https://mega.example.com/ad/slot_00".to_string(),
        "https://mega.example.com/ad/slot_3/allow".to_string(),
        "https://mega.example.com/ad/slot_3".to_string(),
        "https://mega.example.com/ad/slot_15".to_string(),
        "https://mega.example.com/ad/slot_19/x".to_string(),
        "https://MEGA.EXAMPLE.COM/AD/SLOT_12".to_string(),
        "https://mega.example.com./ad/slot_0".to_string(),
        "https://mega.example.com:443/ad/slot_0".to_string(),
        "https://sub.mega.example.com/ad/slot_14".to_string(),
        "https://notmega.example.com/ad/slot_0".to_string(),
        "https://mega.example.com/clean/app.js".to_string(),
        "https://imp-only.example/a.js".to_string(),
        "https://exc-kind.example/a.png".to_string(),
        "https://exc-kind.example/a.js".to_string(),
        "https://multi.example/a".to_string(),
        "https://multi.example?q=1&b=2".to_string(),
        "https://multi.example/".to_string(),
        "https://multi.example/other".to_string(),
    ];
    for i in 0..20usize {
        urls.push(format!("https://sub.mega.example.com/ad/slot_{i}?v=1"));
    }

    for url in &urls {
        for &kind in &kinds {
            assert_verdict_parity(&base, &opt, url, page, kind, "hp_spill");
        }
    }

    // Document / elemhide / generichide host-prefix exceptions.
    for doc_page in [
        "https://doc-hp.example/trust/article",
        "https://doc-hp.example/elem/article",
        "https://doc-hp.example/gen/article",
        "https://doc-hp.example/other/article",
        "https://sub.doc-hp.example/trust/x",
    ] {
        assert_eq!(base.page_exceptions(doc_page), opt.page_exceptions(doc_page), "{doc_page}");
        assert_verdict_parity(&base, &opt, "https://doc-hp.example/ad.js", doc_page, Kind::Script, "doc_hp");
    }

    // Kill spilled + domain_index rules via $badfilter and re-verify parity!
    let bf = "||mega.example.com/ad/slot_0^$badfilter\n\
              ||mega.example.com/ad/slot_15^$important,image,badfilter\n\
              @@||exc-kind.example^$image,badfilter\n\
              @@||doc-hp.example/trust/$document,badfilter\n";
    base.add_list(bf);
    opt.add_list(bf);
    assert_counts_parity(&base, &opt, "hp_spill_after_bf");
    for url in &urls {
        for &kind in &kinds {
            assert_verdict_parity(&base, &opt, url, page, kind, "hp_spill_bf");
        }
    }
    assert_eq!(
        base.page_exceptions("https://doc-hp.example/trust/article"),
        opt.page_exceptions("https://doc-hp.example/trust/article")
    );
}

#[test]
fn kintsugi_add_filter_badfilter_applies_immediately() {
    // Regression: calling `add_filter("...$badfilter")` directly (without `add_list`) must
    // immediately cancel existing rules AND suppress rules added afterward.
    let mut e = Engine::new();
    assert!(e.add_filter("||ads.example^$script"));
    assert!(e.check(&Request { url: "https://ads.example/a.js", page: "https://p.org/", kind: Kind::Script }).blocked());
    assert!(e.add_filter("||ads.example^$script,badfilter"));
    assert_eq!(e.counts().network, 0);
    assert_eq!(
        e.check(&Request { url: "https://ads.example/a.js", page: "https://p.org/", kind: Kind::Script }),
        Verdict::Pass
    );

    // Pre-emptive badfilter via direct `add_filter`.
    assert!(e.add_filter("||future.example^$badfilter"));
    assert!(e.add_filter("||future.example^"));
    assert_eq!(e.counts().network, 0);
    assert_eq!(
        e.check(&Request { url: "https://future.example/x.js", page: "https://p.org/", kind: Kind::Script }),
        Verdict::Pass
    );
}

#[test]
fn parity_cosmetic_site_unhide_small_and_large_and_domain_min_dots() {
    let mut rules = String::new();
    // 3-label hosts only first, then 2-label, then single-label, then kill single-label via badfilter!
    rules.push_str("0.0.0.0 a.b.three.example\n");
    rules.push_str("||singlelabel^\n");
    rules.push_str("||two.example^\n");
    // Cosmetic rules with 2 site unhides (<=4 fast linear path) and 8 site unhides (>4 binary search path).
    for i in 0..10usize {
        rules.push_str(&format!("##.cls-{i}\n"));
        rules.push_str(&format!("###id-{i}\n"));
    }
    rules.push_str("small.example#@#.cls-1\nsmall.example#@#.cls-2\n");
    for i in 0..8usize {
        rules.push_str(&format!("large.example#@#.cls-{i}\n"));
    }
    rules.push_str("google.*##.g-banner\n~skip.example##.neg-ad\n#@#.cls-9\n");

    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    base.add_list(&rules);
    opt.add_list(&rules);
    assert_counts_parity(&base, &opt, "cos_dots_init");

    let classes: Vec<&str> = vec!["cls-0", "cls-1", "cls-2", "cls-5", "cls-7", "cls-8", "cls-9", "miss", ""];
    let ids: Vec<&str> = vec!["id-0", "id-3", "miss-id", ""];
    let has_c = |c: &str| classes.contains(&c);
    let has_i = |id: &str| ids.contains(&id);
    for page in [
        "https://small.example/",
        "https://large.example/",
        "https://www.google.co.uk/",
        "https://skip.example/",
        "https://other.example/",
        "https://a.b.three.example/",
    ] {
        assert_eq!(base.hidden(page, &has_c, &has_i), opt.hidden(page, &has_c, &has_i), "hidden({page})");
        assert_eq!(base.hidden_for(page, &classes, &ids), opt.hidden_for(page, &classes, &ids), "hidden_for({page})");
        assert_eq!(base.css_for(page, &classes, &ids), opt.css_for(page, &classes, &ids), "css_for({page})");
    }

    for u in [
        "https://singlelabel/x",
        "https://two.example/x",
        "https://a.b.three.example/x",
        "https://sub.a.b.three.example/x",
        "https://clean.org/x",
    ] {
        assert_verdict_parity(&base, &opt, u, "https://p.org/", Kind::Script, "dots_init");
    }

    // Kill single-label & 2-label via badfilter so domain_min_dots tightens cleanly to 2!
    let bf = "||singlelabel^$badfilter\n||two.example^$badfilter\n";
    base.add_list(bf);
    opt.add_list(bf);
    assert_counts_parity(&base, &opt, "dots_after_bf");
    for u in [
        "https://singlelabel/x",
        "https://two.example/x",
        "https://a.b.three.example/x",
        "https://sub.a.b.three.example/x",
        "https://clean.org/x",
    ] {
        assert_verdict_parity(&base, &opt, u, "https://p.org/", Kind::Script, "dots_bf");
    }
}

#[test]
fn parity_malformed_long_urls_and_edge_cases() {
    let mut base = baseline::Engine::new();
    let mut opt = Engine::new();
    let list = format!(
        "{}\n\
         ||evil.com^$third-party\n\
         ||evil.com/path^$domain=news.co.uk|~clean.news.co.uk\n\
         /track?id=$to=metrics.io|google.*\n\
         @@||trusted.org^$document\n\
         ||EVIL.COM^$match-case\n\
         0.0.0.0\thosts-tab.example # inline comment\n\
         0.0.0.0 münchen.de\n\
         ||a.co.uk^$third-party\n",
        STARTER_LIST
    );
    base.add_list(&list);
    opt.add_list(&list);
    assert_counts_parity(&base, &opt, "edge_list");

    let long_clean = format!("https://clean.example.org/{}?q={}", "seg/".repeat(200), "a".repeat(2000));
    let long_hit = format!("https://sub.doubleclick.net/{}?q={}", "seg/".repeat(200), "a".repeat(2000));
    let long_hp = format!("https://www.youtube.com/api/stats/ads?{}", "k=1&".repeat(500));

    let cases: &[(&str, &str, Kind)] = &[
        ("", "https://p.org/", Kind::Script),
        ("://", "https://p.org/", Kind::Script),
        ("http://", "https://p.org/", Kind::Script),
        ("https://good.com@evil.com/x.js", "https://p.org/", Kind::Script),
        ("https://evil.com\\good.com/x.js", "https://p.org/", Kind::Script),
        ("https:///\\evil.com/x.js", "https://p.org/", Kind::Script),
        ("https://a.co.uk/x.js", "https://b.co.uk/", Kind::Script),
        ("https://a.co.uk/x.js", "https://www.a.co.uk/", Kind::Script),
        ("https://A.CO.UK./x.js", "https://WWW.A.CO.UK./", Kind::Script),
        ("https://evil.com/path?a=1", "https://news.co.uk/", Kind::Xhr),
        ("https://evil.com/path?a=1", "https://clean.news.co.uk/", Kind::Xhr),
        ("https://EVIL.COM/x.js", "https://evil.com/", Kind::Script),
        ("https://metrics.io/track?id=9", "https://p.org/", Kind::Ping),
        ("https://www.google.de/track?id=9", "https://p.org/", Kind::Ping),
        ("https://hosts-tab.example/a.js", "https://p.org/", Kind::Script),
        ("https://münchen.de/a.js", "https://p.org/", Kind::Script),
        ("https://evil.com/x.js", "https://trusted.org/", Kind::Script),
        ("javascript:fetch('https://trusted.org/')", "javascript:fetch('https://trusted.org/')", Kind::Script),
        (&long_clean, "https://p.org/", Kind::Script),
        (&long_hit, "https://p.org/", Kind::Script),
        (&long_hp, "https://www.youtube.com/watch?v=1", Kind::Ping),
    ];
    for &(url, page, kind) in cases {
        assert_verdict_parity(&base, &opt, url, page, kind, "malformed_edge");
    }
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn median_u128(vals: &mut [u128]) -> u128 {
    vals.sort_unstable();
    vals[vals.len() / 2]
}

#[test]
fn bench_shields_engine_paired_median() {
    let is_dbg = cfg!(debug_assertions);
    let trials = if is_dbg { 1usize } else { 5usize };

    // 1. Starter realistic 20-URL workload
    let mut base_starter = baseline::Engine::new();
    let mut opt_starter = Engine::new();
    base_starter.add_list(STARTER_LIST);
    opt_starter.add_list(STARTER_LIST);
    assert_counts_parity(&base_starter, &opt_starter, "starter");

    let yt_page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    let x_page = "https://x.com/home";
    let wiki_page = "https://en.wikipedia.org/wiki/Rust_(programming_language)";
    let starter_urls: &[(&str, &str, Kind)] = &[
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
    for &(u, p, k) in starter_urls {
        assert_verdict_parity(&base_starter, &opt_starter, u, p, k, "bench_starter");
    }

    let starter_iters = if is_dbg { 20usize } else { 4_000usize };
    let mut b_st = Vec::with_capacity(trials);
    let mut o_st = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut bs = 0usize;
        for _ in 0..starter_iters {
            for &(u, p, k) in starter_urls {
                bs += black_box(base_starter.check(black_box(&baseline::Request { url: u, page: p, kind: to_base_kind(k) })).blocked()) as usize;
            }
        }
        b_st.push(t0.elapsed().as_nanos() as f64 / (starter_iters * starter_urls.len()) as f64);

        let t1 = Instant::now();
        let mut os = 0usize;
        for _ in 0..starter_iters {
            for &(u, p, k) in starter_urls {
                os += black_box(opt_starter.check(black_box(&Request { url: u, page: p, kind: k })).blocked()) as usize;
            }
        }
        o_st.push(t1.elapsed().as_nanos() as f64 / (starter_iters * starter_urls.len()) as f64);
        assert_eq!(bs, os);
    }
    let base_starter_ns = median_f64(&mut b_st);
    let opt_starter_ns = median_f64(&mut o_st);

    // 2. EasyList-scale (25k net + 1k badfilter + 20k cosmetic) load & check
    let n_net = if is_dbg { 1_000 } else { 25_000 };
    let n_bad = if is_dbg { 100 } else { 1_000 };
    let n_gcos = if is_dbg { 1_000 } else { 15_000 };
    let n_scos = if is_dbg { 500 } else { 5_000 };
    let list_net_bad = build_easylist_scale(n_net, n_bad, 0, 0, 0);
    let list_cosmetic = build_easylist_scale(0, 0, n_gcos, 100, n_scos);
    let list_full = build_easylist_scale(n_net, n_bad, n_gcos, 100, n_scos);

    let load_trials = if is_dbg { 1usize } else { 5usize };
    let mut b_bad = Vec::with_capacity(load_trials);
    let mut o_bad = Vec::with_capacity(load_trials);
    for _ in 0..load_trials {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_net_bad));
        b_bad.push(t.elapsed().as_micros());
        black_box(e.counts());

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_net_bad));
        o_bad.push(t.elapsed().as_micros());
        black_box(e.counts());
    }
    let base_bad_us = median_u128(&mut b_bad);
    let opt_bad_us = median_u128(&mut o_bad);

    let mut b_cos = Vec::with_capacity(load_trials);
    let mut o_cos = Vec::with_capacity(load_trials);
    for _ in 0..load_trials {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_cosmetic));
        b_cos.push(t.elapsed().as_micros());
        black_box(e.counts());

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_cosmetic));
        o_cos.push(t.elapsed().as_micros());
        black_box(e.counts());
    }
    let base_cos_us = median_u128(&mut b_cos);
    let opt_cos_us = median_u128(&mut o_cos);

    let mut b_full_l = Vec::with_capacity(load_trials);
    let mut o_full_l = Vec::with_capacity(load_trials);
    let mut base_full = baseline::Engine::new();
    let mut opt_full = Engine::new();
    for _ in 0..load_trials {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&list_full));
        b_full_l.push(t.elapsed().as_micros());
        base_full = e;

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_full));
        o_full_l.push(t.elapsed().as_micros());
        opt_full = e;
    }
    assert_counts_parity(&base_full, &opt_full, "bench_full");
    let base_full_us = median_u128(&mut b_full_l);
    let opt_full_us = median_u128(&mut o_full_l);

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
    for &(u, k) in mixed_urls.iter().chain(clean_urls.iter()) {
        assert_verdict_parity(&base_full, &opt_full, u, page, k, "bench_25k");
    }

    let check_iters = if is_dbg { 50usize } else { 8_000usize };
    let mut b_mix = Vec::with_capacity(trials);
    let mut o_mix = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        let mut bm = 0usize;
        for _ in 0..check_iters {
            for &(u, k) in &mixed_urls {
                bm += black_box(base_full.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
            }
        }
        b_mix.push(t.elapsed().as_nanos() as f64 / (check_iters * mixed_urls.len()) as f64);

        let t = Instant::now();
        let mut om = 0usize;
        for _ in 0..check_iters {
            for &(u, k) in &mixed_urls {
                om += black_box(opt_full.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
            }
        }
        o_mix.push(t.elapsed().as_nanos() as f64 / (check_iters * mixed_urls.len()) as f64);
        assert_eq!(bm, om);
    }
    let base_25k_mixed_ns = median_f64(&mut b_mix);
    let opt_25k_mixed_ns = median_f64(&mut o_mix);

    let mut b_cln = Vec::with_capacity(trials);
    let mut o_cln = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        let mut bc = 0usize;
        for _ in 0..check_iters {
            for &(u, k) in &clean_urls {
                bc += black_box(base_full.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
            }
        }
        b_cln.push(t.elapsed().as_nanos() as f64 / (check_iters * clean_urls.len()) as f64);

        let t = Instant::now();
        let mut oc = 0usize;
        for _ in 0..check_iters {
            for &(u, k) in &clean_urls {
                oc += black_box(opt_full.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
            }
        }
        o_cln.push(t.elapsed().as_nanos() as f64 / (check_iters * clean_urls.len()) as f64);
        assert_eq!(bc, oc);
    }
    let base_25k_clean_ns = median_f64(&mut b_cln);
    let opt_25k_clean_ns = median_f64(&mut o_cln);

    // 3. Cosmetic hidden_for (200 classes + 50 IDs against 20k rules)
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

    let hid_iters = if is_dbg { 50usize } else { 4_000usize };
    let mut b_hid = Vec::with_capacity(trials);
    let mut o_hid = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        let mut bh = 0usize;
        for _ in 0..hid_iters {
            bh += black_box(base_full.hidden_for(black_box(page), black_box(&page_class_refs), black_box(&page_id_refs))).len();
        }
        b_hid.push(t.elapsed().as_nanos() as f64 / hid_iters as f64);

        let t = Instant::now();
        let mut oh = 0usize;
        for _ in 0..hid_iters {
            oh += black_box(opt_full.hidden_for(black_box(page), black_box(&page_class_refs), black_box(&page_id_refs))).len();
        }
        o_hid.push(t.elapsed().as_nanos() as f64 / hid_iters as f64);
        assert_eq!(bh, oh);
    }
    let base_hidden_ns = median_f64(&mut b_hid);
    let opt_hidden_ns = median_f64(&mut o_hid);

    // 4. 50k hosts load & check
    let n_hosts = if is_dbg { 2_000usize } else { 50_000usize };
    let mut hosts_list = String::with_capacity(n_hosts * 34);
    for i in 0..n_hosts {
        hosts_list.push_str(&format!("0.0.0.0 tracker{i}.adhost{}.example\n", i % 251));
    }
    let mut b_hl = Vec::with_capacity(load_trials);
    let mut o_hl = Vec::with_capacity(load_trials);
    let mut base_hosts = baseline::Engine::new();
    let mut opt_hosts = Engine::new();
    for _ in 0..load_trials {
        let t = Instant::now();
        let mut e = baseline::Engine::new();
        e.add_list(black_box(&hosts_list));
        b_hl.push(t.elapsed().as_micros());
        base_hosts = e;

        let t = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&hosts_list));
        o_hl.push(t.elapsed().as_micros());
        opt_hosts = e;
    }
    assert_counts_parity(&base_hosts, &opt_hosts, "hosts_50k");
    let base_hosts_load_us = median_u128(&mut b_hl);
    let opt_hosts_load_us = median_u128(&mut o_hl);

    let hosts_urls = [
        ("https://sub.tracker12345.adhost46.example/very/long/path/with/many/query/params?a=1&b=2&c=3&d=4&e=5", Kind::Script),
        ("https://clean.wikipedia.org/wiki/Rust_(programming_language)?section=12&action=view&lang=en&theme=dark", Kind::Script),
        ("https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js?integrity=sha256-abcdef123456", Kind::Script),
        ("https://tracker49999.adhost50.example/pixel.gif?uid=0123456789abcdef&ts=1735000000", Kind::Image),
    ];
    for &(u, k) in &hosts_urls {
        assert_verdict_parity(&base_hosts, &opt_hosts, u, page, k, "hosts_50k");
    }
    let hosts_iters = if is_dbg { 50usize } else { 15_000usize };
    let mut b_hc = Vec::with_capacity(trials);
    let mut o_hc = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        let mut bho = 0usize;
        for _ in 0..hosts_iters {
            for &(u, k) in &hosts_urls {
                bho += black_box(base_hosts.check(black_box(&baseline::Request { url: u, page, kind: to_base_kind(k) })).blocked()) as usize;
            }
        }
        b_hc.push(t.elapsed().as_nanos() as f64 / (hosts_iters * hosts_urls.len()) as f64);

        let t = Instant::now();
        let mut oho = 0usize;
        for _ in 0..hosts_iters {
            for &(u, k) in &hosts_urls {
                oho += black_box(opt_hosts.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
            }
        }
        o_hc.push(t.elapsed().as_nanos() as f64 / (hosts_iters * hosts_urls.len()) as f64);
        assert_eq!(bho, oho);
    }
    let base_hosts_check_ns = median_f64(&mut b_hc);
    let opt_hosts_check_ns = median_f64(&mut o_hc);

    // 5. Third-party burst
    let tp_urls = [
        ("https://static.hotjar.com/c/hotjar-123456.js?sv=6&site=abc", wiki_page, Kind::Script),
        ("https://cdn.segment.com/analytics.js/v1/abc/analytics.min.js", yt_page, Kind::Script),
        ("https://api.mixpanel.com/track/?data=eyJldmVudCI6InZpZXcifQ==", x_page, Kind::Xhr),
        ("https://us.i.posthog.com/static/array.js?v=1.2.3", wiki_page, Kind::Script),
        ("https://www.clarity.ms/tag/test1234?ref=home", yt_page, Kind::Script),
    ];
    let tp_iters = if is_dbg { 50usize } else { 15_000usize };
    let mut b_tp = Vec::with_capacity(trials);
    let mut o_tp = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        let mut bt = 0usize;
        for _ in 0..tp_iters {
            for &(u, p, k) in &tp_urls {
                bt += black_box(base_starter.check(black_box(&baseline::Request { url: u, page: p, kind: to_base_kind(k) })).blocked()) as usize;
            }
        }
        b_tp.push(t.elapsed().as_nanos() as f64 / (tp_iters * tp_urls.len()) as f64);

        let t = Instant::now();
        let mut ot = 0usize;
        for _ in 0..tp_iters {
            for &(u, p, k) in &tp_urls {
                ot += black_box(opt_starter.check(black_box(&Request { url: u, page: p, kind: k })).blocked()) as usize;
            }
        }
        o_tp.push(t.elapsed().as_nanos() as f64 / (tp_iters * tp_urls.len()) as f64);
        assert_eq!(bt, ot);
    }
    let base_tp_ns = median_f64(&mut b_tp);
    let opt_tp_ns = median_f64(&mut o_tp);

    if !is_dbg {
        println!("=== SEX-SHIELDS WAVE 12 MEDIAN (origin/master -> optimized) ===");
        println!("hosts_50k_check:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_hosts_check_ns, opt_hosts_check_ns, base_hosts_check_ns / opt_hosts_check_ns);
        println!("hosts_50k_load:      {:>7} us     -> {:>7} us      ({:.2}x)", base_hosts_load_us, opt_hosts_load_us, base_hosts_load_us as f64 / opt_hosts_load_us as f64);
        println!("third_party_burst:   {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_tp_ns, opt_tp_ns, base_tp_ns / opt_tp_ns);
        println!("check_25k_clean:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_25k_clean_ns, opt_25k_clean_ns, base_25k_clean_ns / opt_25k_clean_ns);
        println!("check_25k_mixed:     {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_25k_mixed_ns, opt_25k_mixed_ns, base_25k_mixed_ns / opt_25k_mixed_ns);
        println!("starter_20_check:    {:>7.1} ns/req -> {:>7.1} ns/req  ({:.2}x)", base_starter_ns, opt_starter_ns, base_starter_ns / opt_starter_ns);
        println!("hidden_for_20k:      {:>7.1} ns/pg  -> {:>7.1} ns/pg   ({:.2}x)", base_hidden_ns, opt_hidden_ns, base_hidden_ns / opt_hidden_ns);
        println!("load_25k_1kbad:      {:>7} us     -> {:>7} us      ({:.2}x)", base_bad_us, opt_bad_us, base_bad_us as f64 / opt_bad_us as f64);
        println!("load_20k_cosmetic:   {:>7} us     -> {:>7} us      ({:.2}x)", base_cos_us, opt_cos_us, base_cos_us as f64 / opt_cos_us as f64);
        println!("load_45k_full:       {:>7} us     -> {:>7} us      ({:.2}x)", base_full_us, opt_full_us, base_full_us as f64 / opt_full_us as f64);
    }
}
