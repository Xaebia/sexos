// SPDX-License-Identifier: GPL-3.0-only
//! Collar Capability-Gated Web Permissions Broker (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`)
//! for Kaleidoscope.
//!
//! Bridges the W3C Permissions API to SexOS Collar capabilities with strict origin/tab isolation,
//! privacy-shutter enforcement (shutter state is reported by the caller), background-tab capture
//! auto-revocation, and a tamper-evident hash-chained audit ring:
//!
//! - **W3C Permissions API -> Collar Capability Mapper** ([`WebPermission`], [`CollarCapability`],
//!   [`GrantScope`], [`CollarWebToken`], [`CollarWebPermissionsBroker`]):
//!   - Maps W3C permissions (`Camera`, `Microphone`, `Geolocation`, `Notifications`,
//!     `ClipboardRead`, `ClipboardWrite`, `Usb`, `Midi`, `WebXr`, `PersistentStorage`,
//!     `ScreenWakeLock`) to SexOS Collar capabilities.
//!   - Enforces **Secure Context** (`https://` or `localhost` / loopback) unconditionally for
//!     sensitive permissions (`Camera`, `Microphone`, `Geolocation`, `ClipboardRead`, `Usb`,
//!     `WebXr`, plus screen capture).
//!   - Supports per-origin grant scopes: `AllowOnce` (single-use), `AllowSession` (pruned on
//!     tab or browser close), `AllowAlways`, `Deny`, and `Prompt`.
//!   - Mints HMAC-SHA256 signed, nonce-bound [`CollarWebToken`]s tied to `(origin, permission,
//!     tab_id)` with TTL enforcement to prevent confused-deputy token reuse across origins or tabs.
//! - **Privacy Shutter & Background-Tab Auto-Revocation** ([`PrivacyIndicatorState`],
//!   [`TabVisibility`], [`MediaStreamKind`], [`CollarWebPermissionsBroker::on_tab_visibility_change`]):
//!   - Automatically suspends active `Camera` and `Microphone` streams when a tab moves to the
//!     background (unless explicitly opted into active call mode).
//!   - Immediately cuts off all active `Camera` and `Microphone` streams and prunes active tokens
//!     when the Collar privacy shutter is reported engaged.
//!   - Exposes live [`PrivacyIndicatorState`] (`camera_active`, `mic_active`,
//!     `screen_share_active`, `active_origins`) for the Silk-Shell status bar LED pill.
//! - **Tamper-Evident Audit Ring** ([`PermissionAuditRing`], [`AuditEntry`], [`AuditAction`]):
//!   - Bounded ring buffer recording every prompt, grant (`graft`), denial, revocation (`prune`),
//!     token mint/check, stream lifecycle event, and hardware shutter change with SHA-256 hash
//!     chaining (`prev_hash -> entry_hash`) for tamper detection.

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Default token time-to-live in milliseconds (5 minutes).
pub const DEFAULT_TOKEN_TTL_MS: u64 = 300_000;
/// Default maximum entries retained in [`PermissionAuditRing`].
pub const DEFAULT_AUDIT_RING_CAPACITY: usize = 256;
/// Default maximum issued token IDs tracked before oldest-first pruning.
pub const DEFAULT_MAX_TRACKED_TOKENS: usize = 4_096;
/// Genesis `prev_hash` for the first entry in [`PermissionAuditRing`].
pub const AUDIT_GENESIS_HASH: [u8; 32] = [0u8; 32];

const PERM_COUNT: usize = 11;
const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

// ============================================================================
// Compact Zero-Unsafe `no_std` Open-Addressed Hash Maps (O(1) Permission Lookup)
// ============================================================================

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

#[inline]
fn mix_u64(x: u64) -> usize {
    let mut z = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (z ^ (z >> 27)) as usize
}

/// Compact open-addressed hash map keyed by canonicalized origin `String` with O(1) `&str` lookup.
#[derive(Clone, Debug)]
struct OriginMap<V> {
    slots: Vec<Option<(u64, String, V)>>,
    len: usize,
}

impl<V> Default for OriginMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> OriginMap<V> {
    #[inline]
    fn new() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn get_hashed(&self, hash: u64, key: &str) -> Option<&V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((h, k, v)) => {
                    if *h == hash && k.as_str() == key {
                        return Some(v);
                    }
                    idx = (idx + 1) & mask;
                }
                None => return None,
            }
        }
    }

    #[inline]
    fn get_mut_hashed(&mut self, hash: u64, key: &str) -> Option<&mut V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((h, k, _)) if *h == hash && k.as_str() == key => {
                    return self.slots[idx].as_mut().map(|(_, _, v)| v);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn insert_hashed(&mut self, hash: u64, key: String, value: V) {
        if self.slots.is_empty() {
            self.grow(8);
        } else if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &mut self.slots[idx] {
                Some((h, k, v)) if *h == hash && *k == key => {
                    *v = value;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((hash, key, value));
                    self.len += 1;
                    return;
                }
            }
        }
    }

    fn remove_hashed(&mut self, hash: u64, key: &str) -> Option<V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            match &self.slots[idx] {
                Some((h, k, _)) if *h == hash && k.as_str() == key => break,
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
        let removed = self.slots[idx].take().map(|(_, _, v)| v);
        self.len -= 1;
        // Backward-shift deletion preserves probe chains with zero tombstones
        let mut hole = idx;
        let mut cur = (idx + 1) & mask;
        while let Some((h, _, _)) = &self.slots[cur] {
            let natural = (*h as usize) & mask;
            let dist_cur = cur.wrapping_sub(natural) & mask;
            let dist_hole = hole.wrapping_sub(natural) & mask;
            if dist_hole < dist_cur {
                self.slots[hole] = self.slots[cur].take();
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        removed
    }

    fn grow(&mut self, new_cap: usize) {
        let cap = new_cap.max(8).next_power_of_two();
        let mut new_slots: Vec<Option<(u64, String, V)>> = Vec::with_capacity(cap);
        new_slots.resize_with(cap, || None);
        let mask = cap - 1;
        for entry in self.slots.drain(..) {
            if let Some((h, k, v)) = entry {
                let mut idx = (h as usize) & mask;
                while new_slots[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = Some((h, k, v));
            }
        }
        self.slots = new_slots;
    }

    fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|(_, k, v)| (k.as_str(), v)))
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (u64, &str, &mut V)> {
        self.slots
            .iter_mut()
            .filter_map(|s| s.as_mut().map(|(h, k, v)| (*h, k.as_str(), v)))
    }
}

/// Compact open-addressed hash map keyed by `u64` (`tab_id`) for O(1) tab grant lookup/removal.
#[derive(Clone, Debug)]
struct TabMap<V> {
    slots: Vec<Option<(u64, V)>>,
    len: usize,
}

impl<V> Default for TabMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> TabMap<V> {
    #[inline]
    fn new() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn get(&self, key: u64) -> Option<&V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = mix_u64(key) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, v)) if *k == key => return Some(v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = mix_u64(key) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, _)) if *k == key => return self.slots[idx].as_mut().map(|(_, v)| v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn get_or_insert_with<F: FnOnce() -> V>(&mut self, key: u64, f: F) -> &mut V {
        if self.slots.is_empty() {
            self.grow(8);
        } else if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow(self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut idx = mix_u64(key) & mask;
        loop {
            let found_or_empty = match &self.slots[idx] {
                Some((k, _)) => *k == key,
                None => true,
            };
            if found_or_empty {
                if self.slots[idx].is_none() {
                    self.len += 1;
                }
                return &mut self.slots[idx].get_or_insert_with(|| (key, f())).1;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn remove(&mut self, key: u64) -> Option<V> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = mix_u64(key) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, _)) if *k == key => break,
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
        let removed = self.slots[idx].take().map(|(_, v)| v);
        self.len -= 1;
        let mut hole = idx;
        let mut cur = (idx + 1) & mask;
        while let Some((k, _)) = &self.slots[cur] {
            let natural = mix_u64(*k) & mask;
            let dist_cur = cur.wrapping_sub(natural) & mask;
            let dist_hole = hole.wrapping_sub(natural) & mask;
            if dist_hole < dist_cur {
                self.slots[hole] = self.slots[cur].take();
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        removed
    }

    fn grow(&mut self, new_cap: usize) {
        let cap = new_cap.max(8).next_power_of_two();
        let mut new_slots: Vec<Option<(u64, V)>> = Vec::with_capacity(cap);
        new_slots.resize_with(cap, || None);
        let mask = cap - 1;
        for entry in self.slots.drain(..) {
            if let Some((k, v)) = entry {
                let mut idx = mix_u64(k) & mask;
                while new_slots[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = Some((k, v));
            }
        }
        self.slots = new_slots;
    }

    fn iter(&self) -> impl Iterator<Item = (u64, &V)> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|(k, v)| (*k, v)))
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (u64, &mut V)> {
        self.slots
            .iter_mut()
            .filter_map(|s| s.as_mut().map(|(k, v)| (*k, v)))
    }
}

// ============================================================================
// Pure `no_std` SHA-256 & Precomputed-Midstate HMAC-SHA256 (zero unsafe)
// ============================================================================

#[derive(Clone)]
struct Sha256(sha2::Sha256);

impl Sha256 {
    #[inline]
    fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::new())
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    #[inline]
    fn finalize(self) -> [u8; 32] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

#[derive(Clone)]
struct HmacSha256Key {
    inner_init: Sha256,
    outer_init: Sha256,
}

impl HmacSha256Key {
    fn new(key: &[u8; 32]) -> Self {
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..32 {
            ipad[i] ^= key[i];
            opad[i] ^= key[i];
        }
        let mut inner_init = Sha256::new();
        inner_init.update(&ipad);
        let mut outer_init = Sha256::new();
        outer_init.update(&opad);
        Self { inner_init, outer_init }
    }

    #[inline]
    fn sign_token(&self, token: &CollarWebToken) -> [u8; 32] {
        let mut inner = self.inner_init.clone();
        let origin_bytes = token.origin.as_bytes();
        if origin_bytes.len() <= 176 {
            let mut buf = [0u8; 256];
            buf[0..25].copy_from_slice(b"sexos.collar.web.token.v1");
            buf[25..33].copy_from_slice(&token.token_id.to_be_bytes());
            buf[33..37].copy_from_slice(&(origin_bytes.len() as u32).to_be_bytes());
            let o_end = 37 + origin_bytes.len();
            buf[37..o_end].copy_from_slice(origin_bytes);
            buf[o_end] = token.permission as u8;
            buf[o_end + 1] = token.capability as u8;
            buf[o_end + 2..o_end + 10].copy_from_slice(&token.tab_id.to_be_bytes());
            buf[o_end + 10..o_end + 18].copy_from_slice(&token.issued_at_ms.to_be_bytes());
            buf[o_end + 18..o_end + 26].copy_from_slice(&token.expires_at_ms.to_be_bytes());
            buf[o_end + 26..o_end + 42].copy_from_slice(&token.nonce);
            buf[o_end + 42] = u8::from(token.single_use);
            inner.update(&buf[..o_end + 43]);
        } else {
            let mut head = [0u8; 37];
            head[0..25].copy_from_slice(b"sexos.collar.web.token.v1");
            head[25..33].copy_from_slice(&token.token_id.to_be_bytes());
            head[33..37].copy_from_slice(&(origin_bytes.len() as u32).to_be_bytes());
            inner.update(&head);
            inner.update(origin_bytes);
            let mut tail = [0u8; 43];
            tail[0] = token.permission as u8;
            tail[1] = token.capability as u8;
            tail[2..10].copy_from_slice(&token.tab_id.to_be_bytes());
            tail[10..18].copy_from_slice(&token.issued_at_ms.to_be_bytes());
            tail[18..26].copy_from_slice(&token.expires_at_ms.to_be_bytes());
            tail[26..42].copy_from_slice(&token.nonce);
            tail[42] = u8::from(token.single_use);
            inner.update(&tail);
        }
        let inner_digest = inner.finalize();
        let mut outer = self.outer_init.clone();
        outer.update(&inner_digest);
        outer.finalize()
    }
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Origin Normalization & Secure Context Enforcement (Single-Pass Zero-Alloc)
// ============================================================================

#[inline]
fn has_control_byte(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

#[inline]
fn default_port_for_scheme(scheme: &str) -> Option<(u16, &'static str)> {
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("ws") {
        Some((80, "80"))
    } else if scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("wss") {
        Some((443, "443"))
    } else if scheme.eq_ignore_ascii_case("ftp") {
        Some((21, "21"))
    } else {
        None
    }
}

#[inline]
fn is_secure_parts(scheme: &str, authority: &str) -> bool {
    if authority.is_empty()
        || authority.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'@' || b == b'\\')
    {
        return false;
    }
    let Some((host, port_opt)) = parse_secure_authority(authority) else {
        return false;
    };
    if let Some(p) = port_opt {
        if !p.is_empty() && (!p.bytes().all(|b| b.is_ascii_digit()) || p.parse::<u16>().is_err()) {
            return false;
        }
    }
    if scheme.eq_ignore_ascii_case("https") {
        return !host.is_empty();
    }
    if scheme.eq_ignore_ascii_case("http") {
        if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]" {
            return true;
        }
        if host.len() > ".localhost".len() {
            let prefix_len = host.len() - ".localhost".len();
            let suffix = &host[prefix_len..];
            let prefix = &host[..prefix_len];
            if suffix.eq_ignore_ascii_case(".localhost")
                && !prefix.starts_with('.')
                && !prefix.ends_with('.')
            {
                return true;
            }
        }
    }
    false
}

#[inline]
fn parse_secure_authority(authority: &str) -> Option<(&str, Option<&str>)> {
    if authority.starts_with('[') {
        let close = authority.find(']')?;
        let inner = &authority[1..close];
        if inner.is_empty()
            || !inner.bytes().all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return None;
        }
        let after = &authority[close + 1..];
        if after.is_empty() {
            return Some((&authority[..=close], None));
        }
        let port = after.strip_prefix(':')?;
        return Some((&authority[..=close], Some(port)));
    }
    if authority.contains('[') || authority.contains(']') {
        return None;
    }
    match authority.find(':') {
        Some(idx) => {
            let host = &authority[..idx];
            let port = &authority[idx + 1..];
            if host.is_empty() || port.contains(':') {
                return None;
            }
            Some((host, Some(port)))
        }
        None => Some((authority, None)),
    }
}

/// Splits raw origin into `(scheme, host, optional_non_default_port, raw_authority)` without allocating.
#[inline]
fn split_origin_canonical<'a>(raw: &'a str) -> Option<(&'a str, &'a str, Option<&'a str>, &'a str)> {
    let trimmed = raw.trim().trim_end_matches('/');
    let scheme_sep = trimmed.find("://")?;
    let scheme = &trimmed[..scheme_sep];
    let rest = &trimmed[scheme_sep + 3..];
    let auth_end = rest
        .as_bytes()
        .iter()
        .position(|&b| b == b'/' || b == b'?' || b == b'#')
        .unwrap_or(rest.len());
    let authority = &rest[..auth_end];

    let host_start = authority.rfind('@').map_or(0, |i| i + 1);
    let hostport = &authority[host_start..];
    let (host, port_opt) = if hostport.starts_with('[') {
        if let Some(close) = hostport.find(']') {
            let after = &hostport[close + 1..];
            if let Some(p) = after.strip_prefix(':') {
                (&authority[..host_start + close + 1], Some(p))
            } else {
                (authority, None)
            }
        } else {
            (authority, None)
        }
    } else if let Some(colon) = hostport.rfind(':') {
        let host_part = &hostport[..colon];
        if !host_part.contains(':') {
            (&authority[..host_start + colon], Some(&hostport[colon + 1..]))
        } else {
            (authority, None)
        }
    } else {
        (authority, None)
    };

    let keep_port = match port_opt {
        None | Some("") => None,
        Some(p) => {
            let is_default = default_port_for_scheme(scheme).is_some_and(|(dp_num, dp_str)| {
                p == dp_str
                    || (p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().ok() == Some(dp_num))
            });
            if is_default { None } else { Some(p) }
        }
    };

    Some((scheme, host, keep_port, authority))
}

enum NormStorage<'a> {
    Borrowed(&'a str),
    Inline { buf: [u8; 96], len: usize },
    Heap(String),
}

struct ParsedOrigin<'a> {
    storage: NormStorage<'a>,
    hash: u64,
    secure: bool,
}

impl<'a> ParsedOrigin<'a> {
    #[inline]
    fn parse(raw: &'a str) -> Self {
        let raw_has_ctrl = has_control_byte(raw);
        let trimmed = raw.trim().trim_end_matches('/');
        if let Some((scheme, host, port, raw_authority)) = split_origin_canonical(trimmed) {
            let secure = !raw_has_ctrl && is_secure_parts(scheme, raw_authority);
            let total = scheme.len() + 3 + host.len() + port.map_or(0, |p| 1 + p.len());

            // Zero-copy fast path: already lowercase ASCII, no default port stripped
            let stripped_port = total != scheme.len() + 3 + raw_authority.len();
            if !stripped_port {
                let candidate = &trimmed[..total];
                if !candidate.bytes().any(|b| b.is_ascii_uppercase()) {
                    let hash = fnv1a_bytes(candidate.as_bytes());
                    return Self {
                        storage: NormStorage::Borrowed(candidate),
                        hash,
                        secure,
                    };
                }
            }

            if total <= 96
                && scheme.is_ascii()
                && host.is_ascii()
                && port.map_or(true, |p| p.is_ascii())
            {
                let mut buf = [0u8; 96];
                let mut pos = 0;
                let mut h = FNV1A_OFFSET;
                for &b in scheme.as_bytes() {
                    let lb = b.to_ascii_lowercase();
                    buf[pos] = lb;
                    pos += 1;
                    h ^= lb as u64;
                    h = h.wrapping_mul(FNV1A_PRIME);
                }
                for &b in b"://" {
                    buf[pos] = b;
                    pos += 1;
                    h ^= b as u64;
                    h = h.wrapping_mul(FNV1A_PRIME);
                }
                for &b in host.as_bytes() {
                    let lb = b.to_ascii_lowercase();
                    buf[pos] = lb;
                    pos += 1;
                    h ^= lb as u64;
                    h = h.wrapping_mul(FNV1A_PRIME);
                }
                if let Some(p) = port {
                    buf[pos] = b':';
                    pos += 1;
                    h ^= b':' as u64;
                    h = h.wrapping_mul(FNV1A_PRIME);
                    for &b in p.as_bytes() {
                        let lb = b.to_ascii_lowercase();
                        buf[pos] = lb;
                        pos += 1;
                        h ^= lb as u64;
                        h = h.wrapping_mul(FNV1A_PRIME);
                    }
                }
                return Self {
                    storage: NormStorage::Inline { buf, len: pos },
                    hash: h,
                    secure,
                };
            }

            let mut out = String::with_capacity(total);
            for c in scheme.chars() {
                out.push(c.to_ascii_lowercase());
            }
            out.push_str("://");
            for c in host.chars() {
                out.push(c.to_ascii_lowercase());
            }
            if let Some(p) = port {
                out.push(':');
                for c in p.chars() {
                    out.push(c.to_ascii_lowercase());
                }
            }
            let hash = fnv1a_bytes(out.as_bytes());
            Self { storage: NormStorage::Heap(out), hash, secure }
        } else {
            if !trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                let hash = fnv1a_bytes(trimmed.as_bytes());
                return Self {
                    storage: NormStorage::Borrowed(trimmed),
                    hash,
                    secure: false,
                };
            }
            if trimmed.len() <= 96 && trimmed.is_ascii() {
                let mut buf = [0u8; 96];
                let mut h = FNV1A_OFFSET;
                for (i, &b) in trimmed.as_bytes().iter().enumerate() {
                    let lb = b.to_ascii_lowercase();
                    buf[i] = lb;
                    h ^= lb as u64;
                    h = h.wrapping_mul(FNV1A_PRIME);
                }
                Self {
                    storage: NormStorage::Inline { buf, len: trimmed.len() },
                    hash: h,
                    secure: false,
                }
            } else {
                let out = trimmed.to_ascii_lowercase();
                let hash = fnv1a_bytes(out.as_bytes());
                Self { storage: NormStorage::Heap(out), hash, secure: false }
            }
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match &self.storage {
            NormStorage::Borrowed(s) => s,
            NormStorage::Inline { buf, len } => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
            NormStorage::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    fn into_string(self) -> String {
        match self.storage {
            NormStorage::Borrowed(s) => String::from(s),
            NormStorage::Inline { buf, len } => {
                String::from(core::str::from_utf8(&buf[..len]).unwrap_or(""))
            }
            NormStorage::Heap(s) => s,
        }
    }
}

/// Normalizes a web origin string to lowercase `scheme://host[:port]` without trailing slashes
/// and with default scheme ports (`:80` for `http`/`ws`, `:443` for `https`/`wss`, `:21` for `ftp`)
/// canonicalized away.
pub fn normalize_origin(raw: &str) -> String {
    ParsedOrigin::parse(raw).into_string()
}

/// Returns `true` if `origin` qualifies as a W3C Secure Context (`https://`, `localhost`,
/// `*.localhost`, or loopback `127.0.0.1` / `[::1]`) with zero heap allocations.
pub fn is_secure_context(origin: &str) -> bool {
    if has_control_byte(origin) {
        return false;
    }
    let trimmed = origin.trim().trim_end_matches('/');
    let Some(scheme_sep) = trimmed.find("://") else {
        return false;
    };
    let scheme = &trimmed[..scheme_sep];
    let rest = &trimmed[scheme_sep + 3..];
    let auth_end = rest
        .as_bytes()
        .iter()
        .position(|&b| b == b'/' || b == b'?' || b == b'#')
        .unwrap_or(rest.len());
    is_secure_parts(scheme, &rest[..auth_end])
}

// ============================================================================
// W3C Permissions API -> SexOS Collar Capability Types
// ============================================================================

/// W3C Permissions API permission descriptors managed by Kaleidoscope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum WebPermission {
    Camera = 1,
    Microphone = 2,
    Geolocation = 3,
    Notifications = 4,
    ClipboardRead = 5,
    ClipboardWrite = 6,
    Usb = 7,
    Midi = 8,
    WebXr = 9,
    PersistentStorage = 10,
    ScreenWakeLock = 11,
}

impl WebPermission {
    #[inline]
    const fn index(self) -> usize {
        (self as usize) - 1
    }

    #[inline]
    const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Camera),
            1 => Some(Self::Microphone),
            2 => Some(Self::Geolocation),
            3 => Some(Self::Notifications),
            4 => Some(Self::ClipboardRead),
            5 => Some(Self::ClipboardWrite),
            6 => Some(Self::Usb),
            7 => Some(Self::Midi),
            8 => Some(Self::WebXr),
            9 => Some(Self::PersistentStorage),
            10 => Some(Self::ScreenWakeLock),
            _ => None,
        }
    }

    /// Returns the corresponding SexOS Collar capability for this web permission.
    pub const fn collar_capability(self) -> CollarCapability {
        match self {
            Self::Camera => CollarCapability::VideoCapture,
            Self::Microphone => CollarCapability::AudioCapture,
            Self::Geolocation => CollarCapability::LocationSensor,
            Self::Notifications => CollarCapability::NotificationBridge,
            Self::ClipboardRead => CollarCapability::ClipboardRead,
            Self::ClipboardWrite => CollarCapability::ClipboardWrite,
            Self::Usb => CollarCapability::UsbDevice,
            Self::Midi => CollarCapability::MidiDevice,
            Self::WebXr => CollarCapability::SpatialXr,
            Self::PersistentStorage => CollarCapability::PersistentQuota,
            Self::ScreenWakeLock => CollarCapability::PowerWakeLock,
        }
    }

    /// Returns `true` if this permission is sensitive and unconditionally requires a Secure
    /// Context (`https://` or `localhost`/loopback).
    pub const fn requires_secure_context(self) -> bool {
        matches!(
            self,
            Self::Camera | Self::Microphone | Self::Geolocation
                | Self::ClipboardRead | Self::Usb | Self::WebXr
        )
    }

    /// Returns `true` if this permission is gated by the hardware Collar privacy shutter.
    pub const fn gated_by_privacy_shutter(self) -> bool {
        matches!(self, Self::Camera | Self::Microphone)
    }

    /// Returns the canonical W3C permission name string.
    pub const fn as_w3c_name(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Microphone => "microphone",
            Self::Geolocation => "geolocation",
            Self::Notifications => "notifications",
            Self::ClipboardRead => "clipboard-read",
            Self::ClipboardWrite => "clipboard-write",
            Self::Usb => "usb",
            Self::Midi => "midi",
            Self::WebXr => "xr-spatial-tracking",
            Self::PersistentStorage => "persistent-storage",
            Self::ScreenWakeLock => "screen-wake-lock",
        }
    }

    /// Parses a W3C permission descriptor name into a [`WebPermission`].
    pub fn from_w3c_name(name: &str) -> Option<Self> {
        match name {
            "camera" => Some(Self::Camera),
            "microphone" => Some(Self::Microphone),
            "geolocation" => Some(Self::Geolocation),
            "notifications" => Some(Self::Notifications),
            "clipboard-read" => Some(Self::ClipboardRead),
            "clipboard-write" => Some(Self::ClipboardWrite),
            "usb" => Some(Self::Usb),
            "midi" => Some(Self::Midi),
            "xr-spatial-tracking" | "webxr" => Some(Self::WebXr),
            "persistent-storage" => Some(Self::PersistentStorage),
            "screen-wake-lock" => Some(Self::ScreenWakeLock),
            _ => None,
        }
    }
}

/// SexOS Collar kernel/shell capability mapped from a [`WebPermission`] or capture stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CollarCapability {
    VideoCapture = 1,
    AudioCapture = 2,
    DisplayCapture = 3,
    LocationSensor = 4,
    NotificationBridge = 5,
    ClipboardRead = 6,
    ClipboardWrite = 7,
    UsbDevice = 8,
    MidiDevice = 9,
    SpatialXr = 10,
    PersistentQuota = 11,
    PowerWakeLock = 12,
}

impl CollarCapability {
    /// Canonical SexOS Collar capability path used in policy inspection and Silk-Shell UI.
    pub const fn as_collar_path(self) -> &'static str {
        match self {
            Self::VideoCapture => "collar.media.camera",
            Self::AudioCapture => "collar.media.microphone",
            Self::DisplayCapture => "collar.media.screen_share",
            Self::LocationSensor => "collar.sensor.geolocation",
            Self::NotificationBridge => "collar.shell.notifications",
            Self::ClipboardRead => "collar.clipboard.read",
            Self::ClipboardWrite => "collar.clipboard.write",
            Self::UsbDevice => "collar.device.usb",
            Self::MidiDevice => "collar.device.midi",
            Self::SpatialXr => "collar.xr.spatial",
            Self::PersistentQuota => "collar.storage.persistent",
            Self::PowerWakeLock => "collar.power.wake_lock",
        }
    }
}

/// Per-origin grant scope in the Collar permissions store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum GrantScope {
    /// Consumed on single use (one token mint + verification, then pruned back to `Prompt`).
    AllowOnce = 1,
    /// Valid until the bound tab closes or the browser session ends.
    AllowSession = 2,
    /// Persistent origin grant until explicitly pruned by the user.
    AllowAlways = 3,
    /// Explicitly denied.
    Deny = 4,
    /// Unset / requires interactive user prompt.
    Prompt = 5,
}

/// W3C `PermissionState` surfaced to `navigator.permissions.query()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionState {
    Granted,
    Denied,
    Prompt,
}

/// Result of requesting a permission for `(origin, permission, tab_id)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermissionDecision {
    Granted(CollarWebToken),
    PromptRequired,
    Denied(DenyReason),
}

/// Reason a permission request or grant attempt was denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DenyReason {
    InsecureContext = 1,
    ExplicitlyDenied = 2,
    HardwareShutterEngaged = 3,
}

/// Reason a permission grant or stream was pruned/revoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RevokeReason {
    AllowOnceConsumed = 1,
    TabClosed = 2,
    BrowserClosed = 3,
    TabBackgrounded = 4,
    HardwareShutterEngaged = 5,
    UserPruned = 6,
}

/// Errors returned when validating a [`CollarWebToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenError {
    InvalidSignature,
    OriginMismatch,
    TabMismatch,
    PermissionMismatch,
    Expired,
    Revoked,
    AlreadyConsumed,
    InsecureContext,
    HardwareShutterEngaged,
}

/// Signed, nonce-bound Collar capability token minted for a specific `(origin, permission, tab_id)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollarWebToken {
    pub token_id: u64,
    pub origin: String,
    pub permission: WebPermission,
    pub capability: CollarCapability,
    pub tab_id: u64,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub nonce: [u8; 16],
    pub single_use: bool,
    pub signature: [u8; 32],
}

// ============================================================================
// Hardware Privacy Shutter, Tab Visibility & Live Media Indicator State
// ============================================================================

/// Visibility state of a Kaleidoscope browser tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TabVisibility {
    Foreground,
    Background,
}

/// Kind of live capture stream tracked for the Silk-Shell privacy LED pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum MediaStreamKind {
    Camera = 1,
    Microphone = 2,
    ScreenShare = 3,
}

impl MediaStreamKind {
    pub const fn collar_capability(self) -> CollarCapability {
        match self {
            Self::Camera => CollarCapability::VideoCapture,
            Self::Microphone => CollarCapability::AudioCapture,
            Self::ScreenShare => CollarCapability::DisplayCapture,
        }
    }

    pub const fn web_permission(self) -> Option<WebPermission> {
        match self {
            Self::Camera => Some(WebPermission::Camera),
            Self::Microphone => Some(WebPermission::Microphone),
            Self::ScreenShare => None,
        }
    }
}

/// Lifecycle state of an active media capture stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamState {
    Active,
    SuspendedBackground,
    RevokedShutter,
    Stopped,
}

/// Tracked media capture stream bound to a tab and origin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveMediaStream {
    pub stream_id: u64,
    pub tab_id: u64,
    pub origin: String,
    pub kind: MediaStreamKind,
    pub active_call_mode: bool,
    pub state: StreamState,
}

/// Errors when attempting to start a live media capture stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStartError {
    InsecureContext,
    HardwareShutterEngaged,
    InvalidToken(TokenError),
    TabBackgrounded,
}

/// Live privacy indicator snapshot consumed by the Silk-Shell status bar LED pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivacyIndicatorState {
    pub camera_active: bool,
    pub mic_active: bool,
    pub screen_share_active: bool,
    pub active_origins: Vec<String>,
}

// ============================================================================
// Tamper-Evident Audit Ring (SHA-256 Hash Chain, Zero Steady-State Alloc)
// ============================================================================

/// Action recorded in [`PermissionAuditRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditAction {
    Prompt,
    Grant { scope: GrantScope },
    Deny { reason: DenyReason },
    Revoke { reason: RevokeReason },
    TokenMint { token_id: u64 },
    TokenCheck { token_id: u64, allowed: bool },
    StreamStart { stream_id: u64, kind: MediaStreamKind },
    StreamSuspend { stream_id: u64, kind: MediaStreamKind },
    StreamRevoke { stream_id: u64, kind: MediaStreamKind },
    HardwareShutterChange { engaged: bool },
}

impl AuditAction {
    #[inline]
    fn encode_slice(&self, out: &mut [u8; 10]) -> usize {
        match *self {
            Self::Prompt => {
                out[0] = 1;
                1
            }
            Self::Grant { scope } => {
                out[0] = 2;
                out[1] = scope as u8;
                2
            }
            Self::Deny { reason } => {
                out[0] = 3;
                out[1] = reason as u8;
                2
            }
            Self::Revoke { reason } => {
                out[0] = 4;
                out[1] = reason as u8;
                2
            }
            Self::TokenMint { token_id } => {
                out[0] = 5;
                out[1..9].copy_from_slice(&token_id.to_be_bytes());
                9
            }
            Self::TokenCheck { token_id, allowed } => {
                out[0] = 6;
                out[1..9].copy_from_slice(&token_id.to_be_bytes());
                out[9] = u8::from(allowed);
                10
            }
            Self::StreamStart { stream_id, kind } => {
                out[0] = 7;
                out[1..9].copy_from_slice(&stream_id.to_be_bytes());
                out[9] = kind as u8;
                10
            }
            Self::StreamSuspend { stream_id, kind } => {
                out[0] = 8;
                out[1..9].copy_from_slice(&stream_id.to_be_bytes());
                out[9] = kind as u8;
                10
            }
            Self::StreamRevoke { stream_id, kind } => {
                out[0] = 9;
                out[1..9].copy_from_slice(&stream_id.to_be_bytes());
                out[9] = kind as u8;
                10
            }
            Self::HardwareShutterChange { engaged } => {
                out[0] = 10;
                out[1] = u8::from(engaged);
                2
            }
        }
    }
}

/// Single tamper-evident entry in [`PermissionAuditRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub origin: String,
    pub tab_id: Option<u64>,
    pub permission: Option<WebPermission>,
    pub action: AuditAction,
    pub prev_hash: [u8; 32],
    pub entry_hash: [u8; 32],
}

impl AuditEntry {
    /// Computes the canonical SHA-256 digest for this entry from `prev_hash` and all fields.
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        let origin_bytes = self.origin.as_bytes();
        if origin_bytes.len() <= 162 {
            let mut buf = [0u8; 256];
            buf[0..21].copy_from_slice(b"sexos.collar.audit.v1");
            buf[21..53].copy_from_slice(&self.prev_hash);
            buf[53..61].copy_from_slice(&self.seq.to_be_bytes());
            buf[61..69].copy_from_slice(&self.timestamp_ms.to_be_bytes());
            buf[69..73].copy_from_slice(&(origin_bytes.len() as u32).to_be_bytes());
            let mut pos = 73;
            buf[pos..pos + origin_bytes.len()].copy_from_slice(origin_bytes);
            pos += origin_bytes.len();
            match self.tab_id {
                Some(id) => {
                    buf[pos] = 1;
                    buf[pos + 1..pos + 9].copy_from_slice(&id.to_be_bytes());
                    pos += 9;
                }
                None => {
                    buf[pos] = 0;
                    pos += 1;
                }
            }
            match self.permission {
                Some(p) => {
                    buf[pos] = 1;
                    buf[pos + 1] = p as u8;
                    pos += 2;
                }
                None => {
                    buf[pos] = 0;
                    pos += 1;
                }
            }
            let mut act_buf = [0u8; 10];
            let act_len = self.action.encode_slice(&mut act_buf);
            buf[pos..pos + act_len].copy_from_slice(&act_buf[..act_len]);
            pos += act_len;
            h.update(&buf[..pos]);
        } else {
            let mut head = [0u8; 73];
            head[0..21].copy_from_slice(b"sexos.collar.audit.v1");
            head[21..53].copy_from_slice(&self.prev_hash);
            head[53..61].copy_from_slice(&self.seq.to_be_bytes());
            head[61..69].copy_from_slice(&self.timestamp_ms.to_be_bytes());
            head[69..73].copy_from_slice(&(origin_bytes.len() as u32).to_be_bytes());
            h.update(&head);
            h.update(origin_bytes);
            let mut tail = [0u8; 21];
            let mut pos = 0;
            match self.tab_id {
                Some(id) => {
                    tail[pos] = 1;
                    tail[pos + 1..pos + 9].copy_from_slice(&id.to_be_bytes());
                    pos += 9;
                }
                None => {
                    tail[pos] = 0;
                    pos += 1;
                }
            }
            match self.permission {
                Some(p) => {
                    tail[pos] = 1;
                    tail[pos + 1] = p as u8;
                    pos += 2;
                }
                None => {
                    tail[pos] = 0;
                    pos += 1;
                }
            }
            let mut act_buf = [0u8; 10];
            let act_len = self.action.encode_slice(&mut act_buf);
            tail[pos..pos + act_len].copy_from_slice(&act_buf[..act_len]);
            pos += act_len;
            h.update(&tail[..pos]);
        }
        h.finalize()
    }
}

/// Tamper-detection failure returned by [`PermissionAuditRing::verify_chain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditTamperError {
    BrokenChain { seq: u64 },
    HashMismatch { seq: u64 },
    SequenceGap { expected: u64, found: u64 },
}

/// Bounded ring buffer of hash-chained [`AuditEntry`] records.
///
/// Reuses evicted slot `String` buffers in steady state for zero-allocation audit logging.
#[derive(Debug, Clone)]
pub struct PermissionAuditRing {
    capacity: usize,
    entries: Vec<AuditEntry>,
    head: usize,
    next_seq: u64,
    anchor_prev_hash: [u8; 32],
    last_hash: [u8; 32],
}

impl PermissionAuditRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entries: Vec::with_capacity(cap.min(256)),
            head: 0,
            next_seq: 1,
            anchor_prev_hash: AUDIT_GENESIS_HASH,
            last_hash: AUDIT_GENESIS_HASH,
        }
    }

    pub fn record(
        &mut self,
        timestamp_ms: u64,
        origin: &str,
        tab_id: Option<u64>,
        permission: Option<WebPermission>,
        action: AuditAction,
    ) -> &AuditEntry {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let prev_hash = self.last_hash;

        if self.entries.len() < self.capacity {
            let mut entry = AuditEntry {
                seq,
                timestamp_ms,
                origin: String::from(origin),
                tab_id,
                permission,
                action,
                prev_hash,
                entry_hash: [0u8; 32],
            };
            let hash = entry.compute_hash();
            entry.entry_hash = hash;
            self.last_hash = hash;
            let idx = self.entries.len();
            self.entries.push(entry);
            &self.entries[idx]
        } else {
            let idx = self.head;
            self.head += 1;
            if self.head == self.capacity {
                self.head = 0;
            }
            let slot = &mut self.entries[idx];
            self.anchor_prev_hash = slot.entry_hash;
            slot.seq = seq;
            slot.timestamp_ms = timestamp_ms;
            slot.origin.clear();
            slot.origin.push_str(origin);
            slot.tab_id = tab_id;
            slot.permission = permission;
            slot.action = action;
            slot.prev_hash = prev_hash;
            let hash = slot.compute_hash();
            slot.entry_hash = hash;
            self.last_hash = hash;
            &self.entries[idx]
        }
    }

    /// Verifies the integrity of every retained entry and every `prev_hash -> entry_hash` link.
    pub fn verify_chain(&self) -> Result<(), AuditTamperError> {
        let mut expected_prev = self.anchor_prev_hash;
        let mut expected_seq: Option<u64> = None;
        for entry in self.iter() {
            if let Some(exp_seq) = expected_seq {
                if entry.seq != exp_seq {
                    return Err(AuditTamperError::SequenceGap { expected: exp_seq, found: entry.seq });
                }
            }
            if !ct_eq_32(&entry.prev_hash, &expected_prev) {
                return Err(AuditTamperError::BrokenChain { seq: entry.seq });
            }
            if !ct_eq_32(&entry.entry_hash, &entry.compute_hash()) {
                return Err(AuditTamperError::HashMismatch { seq: entry.seq });
            }
            expected_prev = entry.entry_hash;
            expected_seq = Some(entry.seq.wrapping_add(1));
        }
        if let Some(last) = self.latest() {
            if !ct_eq_32(&last.entry_hash, &self.last_hash) {
                return Err(AuditTamperError::HashMismatch { seq: last.seq });
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn iter(&self) -> impl Iterator<Item = &AuditEntry> {
        let (front, back) = if self.entries.len() < self.capacity || self.head == 0 {
            (self.entries.as_slice(), &[][..])
        } else {
            (&self.entries[self.head..], &self.entries[..self.head])
        };
        front.iter().chain(back.iter())
    }
    pub fn latest(&self) -> Option<&AuditEntry> {
        if self.entries.is_empty() {
            None
        } else if self.entries.len() < self.capacity {
            self.entries.last()
        } else {
            let idx = if self.head == 0 { self.entries.len() - 1 } else { self.head - 1 };
            self.entries.get(idx)
        }
    }
    pub fn head_hash(&self) -> [u8; 32] {
        self.last_hash
    }

    #[cfg(test)]
    fn entry_mut_for_test(&mut self, index: usize) -> Option<&mut AuditEntry> {
        let len = self.entries.len();
        if index >= len {
            return None;
        }
        let phys = if len < self.capacity || self.head == 0 {
            index
        } else {
            (self.head + index) % len
        };
        self.entries.get_mut(phys)
    }
}

// ============================================================================
// Collar Web Permissions Broker
// ============================================================================

type PermSlots = [Option<GrantScope>; PERM_COUNT];

#[inline]
fn slots_all_none(slots: &PermSlots) -> bool {
    slots.iter().all(|s| s.is_none())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IssuedTokenSlot {
    token_id: u64,
    permission: WebPermission,
    browser_epoch: u64,
    tab_epoch: u64,
    shutter_epoch: u64,
    single_use: bool,
    consumed: bool,
    revoked: bool,
}

#[derive(Debug, Clone)]
struct NonceGenerator {
    state: u64,
}

impl NonceGenerator {
    fn new(seed_key: &[u8; 32]) -> Self {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for c in seed_key.chunks_exact(8) {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            s = (s ^ w).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_nonce(&mut self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.next_u64().to_be_bytes());
        out[8..].copy_from_slice(&self.next_u64().to_be_bytes());
        out
    }
}

/// Kaleidoscope's Collar Capability-Gated Web Permissions Broker.
pub struct CollarWebPermissionsBroker {
    hmac_key: HmacSha256Key,
    nonce_gen: NonceGenerator,
    default_ttl_ms: u64,
    next_token_id: u64,
    next_stream_id: u64,
    origin_grants: OriginMap<PermSlots>,
    tab_grants: TabMap<OriginMap<PermSlots>>,
    token_ring: VecDeque<IssuedTokenSlot>,
    token_base_id: u64,
    max_tracked_tokens: usize,
    browser_epoch: u64,
    camera_shutter_epoch: u64,
    mic_shutter_epoch: u64,
    tab_epochs: TabMap<u64>,
    streams: BTreeMap<u64, ActiveMediaStream>,
    live_stream_ids: BTreeSet<u64>,
    tab_live_streams: TabMap<Vec<u64>>,
    active_stream_ids: Vec<u64>,
    active_cam_count: usize,
    active_mic_count: usize,
    active_screen_count: usize,
    tab_visibility: TabMap<TabVisibility>,
    camera_shutter_engaged: bool,
    mic_shutter_engaged: bool,
    audit_ring: PermissionAuditRing,
}

impl CollarWebPermissionsBroker {
    pub fn new(signing_key: [u8; 32]) -> Self {
        Self::with_config(
            signing_key,
            DEFAULT_TOKEN_TTL_MS,
            DEFAULT_AUDIT_RING_CAPACITY,
            DEFAULT_MAX_TRACKED_TOKENS,
        )
    }

    pub fn with_config(
        signing_key: [u8; 32],
        default_ttl_ms: u64,
        audit_capacity: usize,
        max_tracked_tokens: usize,
    ) -> Self {
        let max_tok = max_tracked_tokens.max(16);
        Self {
            hmac_key: HmacSha256Key::new(&signing_key),
            nonce_gen: NonceGenerator::new(&signing_key),
            default_ttl_ms: default_ttl_ms.max(1),
            next_token_id: 1,
            next_stream_id: 1,
            origin_grants: OriginMap::new(),
            tab_grants: TabMap::new(),
            token_ring: VecDeque::new(),
            token_base_id: 1,
            max_tracked_tokens: max_tok,
            browser_epoch: 0,
            camera_shutter_epoch: 0,
            mic_shutter_epoch: 0,
            tab_epochs: TabMap::new(),
            streams: BTreeMap::new(),
            live_stream_ids: BTreeSet::new(),
            tab_live_streams: TabMap::new(),
            active_stream_ids: Vec::new(),
            active_cam_count: 0,
            active_mic_count: 0,
            active_screen_count: 0,
            tab_visibility: TabMap::new(),
            camera_shutter_engaged: false,
            mic_shutter_engaged: false,
            audit_ring: PermissionAuditRing::new(audit_capacity),
        }
    }

    pub fn audit_ring(&self) -> &PermissionAuditRing {
        &self.audit_ring
    }

    #[inline]
    pub fn is_shutter_engaged_for(&self, permission: WebPermission) -> bool {
        match permission {
            WebPermission::Camera => self.camera_shutter_engaged,
            WebPermission::Microphone => self.mic_shutter_engaged,
            _ => false,
        }
    }

    pub fn is_hardware_shutter_engaged(&self) -> bool {
        self.camera_shutter_engaged && self.mic_shutter_engaged
    }

    /// Queries the W3C `PermissionState` for `(origin, permission, tab_id)` with O(1) hash lookup
    /// and zero heap allocations.
    #[inline]
    pub fn query_permission(&self, origin: &str, permission: WebPermission, tab_id: u64) -> PermissionState {
        if self.is_shutter_engaged_for(permission) {
            return PermissionState::Denied;
        }
        let parsed = ParsedOrigin::parse(origin);
        if permission.requires_secure_context() && !parsed.secure {
            return PermissionState::Denied;
        }
        match self.effective_scope_hashed(parsed.hash, parsed.as_str(), permission, tab_id) {
            GrantScope::AllowOnce | GrantScope::AllowSession | GrantScope::AllowAlways => PermissionState::Granted,
            GrantScope::Deny => PermissionState::Denied,
            GrantScope::Prompt => PermissionState::Prompt,
        }
    }

    /// Grafts (grants or updates) a per-origin permission scope.
    pub fn set_grant(
        &mut self,
        origin: &str,
        permission: WebPermission,
        scope: GrantScope,
        tab_id: Option<u64>,
        now_ms: u64,
    ) -> Result<(), DenyReason> {
        let parsed = ParsedOrigin::parse(origin);
        let norm_str = parsed.as_str();
        let hash = parsed.hash;
        let is_allow = matches!(scope, GrantScope::AllowOnce | GrantScope::AllowSession | GrantScope::AllowAlways);
        if permission.requires_secure_context() && !parsed.secure && is_allow {
            self.audit_ring.record(
                now_ms,
                norm_str,
                tab_id,
                Some(permission),
                AuditAction::Deny { reason: DenyReason::InsecureContext },
            );
            return Err(DenyReason::InsecureContext);
        }

        let p_idx = permission.index();
        match scope {
            GrantScope::AllowOnce | GrantScope::AllowSession => {
                if let Some(tid) = tab_id {
                    let tab_map = self.tab_grants.get_or_insert_with(tid, OriginMap::new);
                    if let Some(slots) = tab_map.get_mut_hashed(hash, norm_str) {
                        slots[p_idx] = Some(scope);
                    } else {
                        let mut slots = [None; PERM_COUNT];
                        slots[p_idx] = Some(scope);
                        tab_map.insert_hashed(hash, norm_str.to_string(), slots);
                    }
                } else if let Some(slots) = self.origin_grants.get_mut_hashed(hash, norm_str) {
                    slots[p_idx] = Some(scope);
                } else {
                    let mut slots = [None; PERM_COUNT];
                    slots[p_idx] = Some(scope);
                    self.origin_grants.insert_hashed(hash, norm_str.to_string(), slots);
                }
                self.audit_ring.record(now_ms, norm_str, tab_id, Some(permission), AuditAction::Grant { scope });
            }
            GrantScope::AllowAlways => {
                if let Some(slots) = self.origin_grants.get_mut_hashed(hash, norm_str) {
                    slots[p_idx] = Some(scope);
                } else {
                    let mut slots = [None; PERM_COUNT];
                    slots[p_idx] = Some(scope);
                    self.origin_grants.insert_hashed(hash, norm_str.to_string(), slots);
                }
                self.audit_ring.record(now_ms, norm_str, tab_id, Some(permission), AuditAction::Grant { scope });
            }
            GrantScope::Deny => {
                if let Some(slots) = self.origin_grants.get_mut_hashed(hash, norm_str) {
                    slots[p_idx] = Some(scope);
                } else {
                    let mut slots = [None; PERM_COUNT];
                    slots[p_idx] = Some(scope);
                    self.origin_grants.insert_hashed(hash, norm_str.to_string(), slots);
                }
                self.clear_tab_grant_across_all_tabs(hash, norm_str, p_idx);
                self.audit_ring.record(
                    now_ms,
                    norm_str,
                    tab_id,
                    Some(permission),
                    AuditAction::Deny { reason: DenyReason::ExplicitlyDenied },
                );
            }
            GrantScope::Prompt => {
                self.prune_origin_permission(hash, norm_str, permission, tab_id, RevokeReason::UserPruned, now_ms);
            }
        }
        Ok(())
    }

    /// Requests a permission for `(origin, permission, tab_id)` and mints a signed [`CollarWebToken`].
    pub fn request_permission(&mut self, origin: &str, permission: WebPermission, tab_id: u64, now_ms: u64) -> PermissionDecision {
        self.request_permission_with_ttl(origin, permission, tab_id, self.default_ttl_ms, now_ms)
    }

    pub fn request_permission_with_ttl(
        &mut self,
        origin: &str,
        permission: WebPermission,
        tab_id: u64,
        ttl_ms: u64,
        now_ms: u64,
    ) -> PermissionDecision {
        let parsed = ParsedOrigin::parse(origin);
        let norm_str = parsed.as_str();
        let hash = parsed.hash;
        if permission.requires_secure_context() && !parsed.secure {
            self.audit_ring.record(
                now_ms,
                norm_str,
                Some(tab_id),
                Some(permission),
                AuditAction::Deny { reason: DenyReason::InsecureContext },
            );
            return PermissionDecision::Denied(DenyReason::InsecureContext);
        }
        if self.is_shutter_engaged_for(permission) {
            self.audit_ring.record(
                now_ms,
                norm_str,
                Some(tab_id),
                Some(permission),
                AuditAction::Deny { reason: DenyReason::HardwareShutterEngaged },
            );
            return PermissionDecision::Denied(DenyReason::HardwareShutterEngaged);
        }

        let p_idx = permission.index();
        match self.effective_scope_hashed(hash, norm_str, permission, tab_id) {
            GrantScope::AllowOnce => {
                let mut removed_tab = false;
                let mut remove_tab_entry = false;
                if let Some(tab_map) = self.tab_grants.get_mut(tab_id) {
                    let mut remove_origin = false;
                    if let Some(slots) = tab_map.get_mut_hashed(hash, norm_str) {
                        if slots[p_idx].take().is_some() {
                            removed_tab = true;
                            remove_origin = slots_all_none(slots);
                        }
                    }
                    if remove_origin {
                        tab_map.remove_hashed(hash, norm_str);
                    }
                    remove_tab_entry = tab_map.is_empty();
                }
                if remove_tab_entry {
                    self.tab_grants.remove(tab_id);
                }
                if !removed_tab {
                    let mut remove_origin = false;
                    if let Some(slots) = self.origin_grants.get_mut_hashed(hash, norm_str) {
                        if slots[p_idx] == Some(GrantScope::AllowOnce) {
                            slots[p_idx] = None;
                            remove_origin = slots_all_none(slots);
                        }
                    }
                    if remove_origin {
                        self.origin_grants.remove_hashed(hash, norm_str);
                    }
                }
                let token = self.mint_token(norm_str, permission, tab_id, ttl_ms.max(1), true, now_ms);
                self.audit_ring.record(
                    now_ms,
                    norm_str,
                    Some(tab_id),
                    Some(permission),
                    AuditAction::Revoke { reason: RevokeReason::AllowOnceConsumed },
                );
                PermissionDecision::Granted(token)
            }
            GrantScope::AllowSession | GrantScope::AllowAlways => {
                PermissionDecision::Granted(self.mint_token(norm_str, permission, tab_id, ttl_ms.max(1), false, now_ms))
            }
            GrantScope::Deny => {
                self.audit_ring.record(
                    now_ms,
                    norm_str,
                    Some(tab_id),
                    Some(permission),
                    AuditAction::Deny { reason: DenyReason::ExplicitlyDenied },
                );
                PermissionDecision::Denied(DenyReason::ExplicitlyDenied)
            }
            GrantScope::Prompt => {
                self.audit_ring.record(now_ms, norm_str, Some(tab_id), Some(permission), AuditAction::Prompt);
                PermissionDecision::PromptRequired
            }
        }
    }

    /// Validates a [`CollarWebToken`] against `(origin, permission, tab_id)`, HMAC signature,
    /// TTL, revocation state, single-use replay protection, and hardware privacy shutter state.
    pub fn verify_token(
        &mut self,
        token: &CollarWebToken,
        expected_origin: &str,
        expected_permission: WebPermission,
        expected_tab_id: u64,
        now_ms: u64,
    ) -> Result<(), TokenError> {
        let parsed = ParsedOrigin::parse(expected_origin);
        let norm_str = parsed.as_str();
        let res = self.verify_token_inner(token, norm_str, parsed.secure, expected_permission, expected_tab_id, now_ms);
        self.audit_ring.record(
            now_ms,
            norm_str,
            Some(expected_tab_id),
            Some(expected_permission),
            AuditAction::TokenCheck { token_id: token.token_id, allowed: res.is_ok() },
        );
        res
    }

    fn verify_token_inner(
        &mut self,
        token: &CollarWebToken,
        norm_expected: &str,
        expected_secure: bool,
        expected_permission: WebPermission,
        expected_tab_id: u64,
        now_ms: u64,
    ) -> Result<(), TokenError> {
        let expected_sig = self.hmac_key.sign_token(token);
        if !ct_eq_32(&token.signature, &expected_sig) {
            return Err(TokenError::InvalidSignature);
        }
        if token.origin != norm_expected {
            return Err(TokenError::OriginMismatch);
        }
        if token.tab_id != expected_tab_id {
            return Err(TokenError::TabMismatch);
        }
        if token.permission != expected_permission || token.capability != expected_permission.collar_capability() {
            return Err(TokenError::PermissionMismatch);
        }
        if expected_permission.requires_secure_context() && !expected_secure {
            return Err(TokenError::InsecureContext);
        }
        if self.is_shutter_engaged_for(expected_permission) {
            return Err(TokenError::HardwareShutterEngaged);
        }
        if now_ms < token.issued_at_ms || now_ms >= token.expires_at_ms {
            return Err(TokenError::Expired);
        }

        let delta = token.token_id.wrapping_sub(self.token_base_id);
        if delta >= self.token_ring.len() as u64 {
            return Err(TokenError::Revoked);
        }
        let offset = delta as usize;
        let current_browser_epoch = self.browser_epoch;
        let current_cam_epoch = self.camera_shutter_epoch;
        let current_mic_epoch = self.mic_shutter_epoch;
        let current_tab_epoch = self.tab_epochs.get(expected_tab_id).copied().unwrap_or(0);

        let Some(meta) = self.token_ring.get_mut(offset) else {
            return Err(TokenError::Revoked);
        };
        if meta.token_id != token.token_id {
            return Err(TokenError::Revoked);
        }
        let shutter_revoked = match meta.permission {
            WebPermission::Camera => meta.shutter_epoch != current_cam_epoch,
            WebPermission::Microphone => meta.shutter_epoch != current_mic_epoch,
            _ => false,
        };
        if meta.revoked
            || meta.browser_epoch != current_browser_epoch
            || meta.tab_epoch != current_tab_epoch
            || shutter_revoked
        {
            meta.revoked = true;
            return Err(TokenError::Revoked);
        }
        if meta.single_use {
            if meta.consumed {
                return Err(TokenError::AlreadyConsumed);
            }
            meta.consumed = true;
        }
        Ok(())
    }

    /// Starts a tracked live media capture stream (`Camera`, `Microphone`, or `ScreenShare`).
    pub fn start_media_stream(
        &mut self,
        origin: &str,
        tab_id: u64,
        kind: MediaStreamKind,
        token: Option<&CollarWebToken>,
        active_call_mode: bool,
        now_ms: u64,
    ) -> Result<u64, StreamStartError> {
        let parsed = ParsedOrigin::parse(origin);
        let norm_str = parsed.as_str();
        if !parsed.secure {
            self.audit_ring.record(
                now_ms,
                norm_str,
                Some(tab_id),
                kind.web_permission(),
                AuditAction::Deny { reason: DenyReason::InsecureContext },
            );
            return Err(StreamStartError::InsecureContext);
        }
        if let Some(perm) = kind.web_permission() {
            if self.is_shutter_engaged_for(perm) {
                self.audit_ring.record(
                    now_ms,
                    norm_str,
                    Some(tab_id),
                    Some(perm),
                    AuditAction::Deny { reason: DenyReason::HardwareShutterEngaged },
                );
                return Err(StreamStartError::HardwareShutterEngaged);
            }
            let Some(tok) = token else {
                return Err(StreamStartError::InvalidToken(TokenError::InvalidSignature));
            };
            if let Err(err) = self.verify_token(tok, norm_str, perm, tab_id, now_ms) {
                return Err(StreamStartError::InvalidToken(err));
            }
        }
        let vis = self.tab_visibility.get(tab_id).copied().unwrap_or(TabVisibility::Foreground);
        if vis == TabVisibility::Background
            && !active_call_mode
            && matches!(kind, MediaStreamKind::Camera | MediaStreamKind::Microphone)
        {
            return Err(StreamStartError::TabBackgrounded);
        }
        let stream_id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1);
        self.streams.insert(
            stream_id,
            ActiveMediaStream {
                stream_id,
                tab_id,
                origin: norm_str.to_string(),
                kind,
                active_call_mode,
                state: StreamState::Active,
            },
        );
        self.live_stream_ids.insert(stream_id);
        self.tab_live_streams.get_or_insert_with(tab_id, Vec::new).push(stream_id);
        self.mark_stream_active(stream_id, kind);
        self.audit_ring.record(
            now_ms,
            norm_str,
            Some(tab_id),
            kind.web_permission(),
            AuditAction::StreamStart { stream_id, kind },
        );
        Ok(stream_id)
    }

    /// Explicitly stops a live media stream.
    pub fn stop_media_stream(&mut self, stream_id: u64, now_ms: u64) -> bool {
        let Some(stream) = self.streams.get_mut(&stream_id) else {
            return false;
        };
        if stream.state == StreamState::Stopped {
            return false;
        }
        let was_active = stream.state == StreamState::Active;
        stream.state = StreamState::Stopped;
        let tab_id = stream.tab_id;
        let kind = stream.kind;
        self.audit_ring.record(
            now_ms,
            &stream.origin,
            Some(tab_id),
            kind.web_permission(),
            AuditAction::StreamRevoke { stream_id, kind },
        );
        if was_active {
            self.unmark_stream_active(stream_id, kind);
        }
        self.live_stream_ids.remove(&stream_id);
        let mut remove_tab = false;
        if let Some(vec) = self.tab_live_streams.get_mut(tab_id) {
            if let Some(pos) = vec.iter().position(|&id| id == stream_id) {
                vec.swap_remove(pos);
            }
            remove_tab = vec.is_empty();
        }
        if remove_tab {
            self.tab_live_streams.remove(tab_id);
        }
        true
    }

    /// Suspends active `Camera`/`Microphone` streams when a tab moves to background unless
    /// opted into `active_call_mode`. Returns IDs of suspended streams.
    pub fn on_tab_visibility_change(&mut self, tab_id: u64, visibility: TabVisibility, now_ms: u64) -> Vec<u64> {
        *self.tab_visibility.get_or_insert_with(tab_id, || visibility) = visibility;
        if visibility == TabVisibility::Foreground {
            return Vec::new();
        }
        let Some(tab_streams) = self.tab_live_streams.get(tab_id) else {
            return Vec::new();
        };
        let mut suspended = Vec::new();
        let mut to_unmark = Vec::new();
        for &sid in tab_streams {
            if let Some(s) = self.streams.get_mut(&sid) {
                if s.state == StreamState::Active
                    && !s.active_call_mode
                    && matches!(s.kind, MediaStreamKind::Camera | MediaStreamKind::Microphone)
                {
                    s.state = StreamState::SuspendedBackground;
                    suspended.push(sid);
                    to_unmark.push((sid, s.kind));
                    self.audit_ring.record(
                        now_ms,
                        &s.origin,
                        Some(tab_id),
                        s.kind.web_permission(),
                        AuditAction::StreamSuspend { stream_id: sid, kind: s.kind },
                    );
                }
            }
        }
        for (sid, kind) in to_unmark {
            self.unmark_stream_active(sid, kind);
        }
        suspended.sort_unstable();
        suspended
    }

    /// Engages or releases the hardware Collar privacy shutter for both camera and microphone.
    pub fn set_hardware_privacy_shutter(&mut self, engaged: bool, now_ms: u64) -> Vec<u64> {
        self.camera_shutter_engaged = engaged;
        self.mic_shutter_engaged = engaged;
        self.audit_ring.record(
            now_ms,
            "collar://hardware-shutter",
            None,
            None,
            AuditAction::HardwareShutterChange { engaged },
        );
        if engaged { self.enforce_shutter_cutoff(true, true, now_ms) } else { Vec::new() }
    }

    /// Engages or releases the camera-only hardware privacy shutter.
    pub fn set_camera_shutter(&mut self, engaged: bool, now_ms: u64) -> Vec<u64> {
        self.camera_shutter_engaged = engaged;
        self.audit_ring.record(
            now_ms,
            "collar://hardware-shutter/camera",
            None,
            Some(WebPermission::Camera),
            AuditAction::HardwareShutterChange { engaged },
        );
        if engaged { self.enforce_shutter_cutoff(true, false, now_ms) } else { Vec::new() }
    }

    /// Engages or releases the microphone-only hardware privacy shutter.
    pub fn set_microphone_shutter(&mut self, engaged: bool, now_ms: u64) -> Vec<u64> {
        self.mic_shutter_engaged = engaged;
        self.audit_ring.record(
            now_ms,
            "collar://hardware-shutter/microphone",
            None,
            Some(WebPermission::Microphone),
            AuditAction::HardwareShutterChange { engaged },
        );
        if engaged { self.enforce_shutter_cutoff(false, true, now_ms) } else { Vec::new() }
    }

    fn enforce_shutter_cutoff(&mut self, cut_cam: bool, cut_mic: bool, now_ms: u64) -> Vec<u64> {
        if cut_cam {
            self.camera_shutter_epoch = self.camera_shutter_epoch.wrapping_add(1);
        }
        if cut_mic {
            self.mic_shutter_epoch = self.mic_shutter_epoch.wrapping_add(1);
        }

        if self.live_stream_ids.is_empty() {
            return Vec::new();
        }
        let mut cut = Vec::new();
        let mut to_remove_live: Vec<(u64, u64, MediaStreamKind, bool)> = Vec::new();
        for &sid in &self.live_stream_ids {
            if let Some(s) = self.streams.get_mut(&sid) {
                let matches_kind = (cut_cam && s.kind == MediaStreamKind::Camera)
                    || (cut_mic && s.kind == MediaStreamKind::Microphone);
                if matches_kind && matches!(s.state, StreamState::Active | StreamState::SuspendedBackground) {
                    let was_active = s.state == StreamState::Active;
                    s.state = StreamState::RevokedShutter;
                    cut.push(sid);
                    to_remove_live.push((sid, s.tab_id, s.kind, was_active));
                    self.audit_ring.record(
                        now_ms,
                        &s.origin,
                        Some(s.tab_id),
                        s.kind.web_permission(),
                        AuditAction::StreamRevoke { stream_id: sid, kind: s.kind },
                    );
                }
            }
        }
        for (sid, tab_id, kind, was_active) in to_remove_live {
            if was_active {
                self.unmark_stream_active(sid, kind);
            }
            self.live_stream_ids.remove(&sid);
            let mut remove_tab = false;
            if let Some(vec) = self.tab_live_streams.get_mut(tab_id) {
                if let Some(pos) = vec.iter().position(|&id| id == sid) {
                    vec.swap_remove(pos);
                }
                remove_tab = vec.is_empty();
            }
            if remove_tab {
                self.tab_live_streams.remove(tab_id);
            }
        }
        cut
    }

    /// Prunes tab-scoped grants, active streams, and tokens bound to `tab_id` on tab close.
    pub fn on_tab_closed(&mut self, tab_id: u64, now_ms: u64) {
        self.tab_visibility.remove(tab_id);
        if let Some(tab_map) = self.tab_grants.remove(tab_id) {
            for (origin, slots) in tab_map.iter() {
                for (idx, rec) in slots.iter().enumerate() {
                    if rec.is_some() {
                        if let Some(perm) = WebPermission::from_index(idx) {
                            self.audit_ring.record(
                                now_ms,
                                origin,
                                Some(tab_id),
                                Some(perm),
                                AuditAction::Revoke { reason: RevokeReason::TabClosed },
                            );
                        }
                    }
                }
            }
        }
        let entry = self.tab_epochs.get_or_insert_with(tab_id, || 0);
        *entry = entry.wrapping_add(1);

        if let Some(mut sids) = self.tab_live_streams.remove(tab_id) {
            sids.sort_unstable();
            for sid in sids {
                self.live_stream_ids.remove(&sid);
                if let Some(s) = self.streams.get_mut(&sid) {
                    if s.state != StreamState::Stopped {
                        let was_active = s.state == StreamState::Active;
                        let kind = s.kind;
                        s.state = StreamState::Stopped;
                        self.audit_ring.record(
                            now_ms,
                            &s.origin,
                            Some(tab_id),
                            kind.web_permission(),
                            AuditAction::StreamRevoke { stream_id: sid, kind },
                        );
                        if was_active {
                            self.unmark_stream_active(sid, kind);
                        }
                    }
                }
            }
        }
    }

    /// Prunes all session/once grants, active streams, and tokens when the browser closes.
    pub fn on_browser_close(&mut self, now_ms: u64) {
        let taken_tab_grants = core::mem::take(&mut self.tab_grants);
        for (tid, tab_map) in taken_tab_grants.iter() {
            for (origin, slots) in tab_map.iter() {
                for (idx, rec) in slots.iter().enumerate() {
                    if rec.is_some() {
                        if let Some(perm) = WebPermission::from_index(idx) {
                            self.audit_ring.record(
                                now_ms,
                                origin,
                                Some(tid),
                                Some(perm),
                                AuditAction::Revoke { reason: RevokeReason::BrowserClosed },
                            );
                        }
                    }
                }
            }
        }

        let mut empty_origins: Vec<(u64, String)> = Vec::new();
        for (h, origin, slots) in self.origin_grants.iter_mut() {
            for (idx, slot) in slots.iter_mut().enumerate() {
                if slot.is_some_and(|s| matches!(s, GrantScope::AllowSession | GrantScope::AllowOnce)) {
                    *slot = None;
                    if let Some(perm) = WebPermission::from_index(idx) {
                        self.audit_ring.record(
                            now_ms,
                            origin,
                            None,
                            Some(perm),
                            AuditAction::Revoke { reason: RevokeReason::BrowserClosed },
                        );
                    }
                }
            }
            if slots_all_none(slots) {
                empty_origins.push((h, origin.to_string()));
            }
        }
        for (h, origin) in empty_origins {
            self.origin_grants.remove_hashed(h, &origin);
        }

        self.browser_epoch = self.browser_epoch.wrapping_add(1);
        self.token_ring.clear();
        self.token_base_id = self.next_token_id;

        let live_ids = core::mem::take(&mut self.live_stream_ids);
        self.tab_live_streams = TabMap::new();
        self.active_stream_ids.clear();
        self.active_cam_count = 0;
        self.active_mic_count = 0;
        self.active_screen_count = 0;
        for sid in live_ids {
            if let Some(s) = self.streams.get_mut(&sid) {
                if s.state != StreamState::Stopped {
                    s.state = StreamState::Stopped;
                    self.audit_ring.record(
                        now_ms,
                        &s.origin,
                        Some(s.tab_id),
                        s.kind.web_permission(),
                        AuditAction::StreamRevoke { stream_id: sid, kind: s.kind },
                    );
                }
            }
        }
        self.tab_visibility = TabMap::new();
    }

    /// Computes the live [`PrivacyIndicatorState`] for the Silk-Shell status bar LED pill.
    pub fn privacy_indicator_state(&self) -> PrivacyIndicatorState {
        if self.active_stream_ids.is_empty() {
            return PrivacyIndicatorState {
                camera_active: false,
                mic_active: false,
                screen_share_active: false,
                active_origins: Vec::new(),
            };
        }
        let mut active_origins: Vec<String> = Vec::with_capacity(self.active_stream_ids.len());
        for &sid in &self.active_stream_ids {
            if let Some(s) = self.streams.get(&sid) {
                if !active_origins.iter().any(|o| o == &s.origin) {
                    active_origins.push(s.origin.clone());
                }
            }
        }
        active_origins.sort();
        PrivacyIndicatorState {
            camera_active: self.active_cam_count > 0,
            mic_active: self.active_mic_count > 0,
            screen_share_active: self.active_screen_count > 0,
            active_origins,
        }
    }

    pub fn stream(&self, stream_id: u64) -> Option<&ActiveMediaStream> {
        self.streams.get(&stream_id)
    }

    pub fn prune_grant(&mut self, origin: &str, permission: WebPermission, tab_id: Option<u64>, now_ms: u64) {
        let parsed = ParsedOrigin::parse(origin);
        self.prune_origin_permission(parsed.hash, parsed.as_str(), permission, tab_id, RevokeReason::UserPruned, now_ms);
    }

    fn clear_tab_grant_across_all_tabs(&mut self, hash: u64, norm_origin: &str, p_idx: usize) {
        if self.tab_grants.is_empty() {
            return;
        }
        let mut empty_tabs = Vec::new();
        for (tid, tab_map) in self.tab_grants.iter_mut() {
            let mut remove_origin = false;
            if let Some(slots) = tab_map.get_mut_hashed(hash, norm_origin) {
                slots[p_idx] = None;
                remove_origin = slots_all_none(slots);
            }
            if remove_origin {
                tab_map.remove_hashed(hash, norm_origin);
            }
            if tab_map.is_empty() {
                empty_tabs.push(tid);
            }
        }
        for tid in empty_tabs {
            self.tab_grants.remove(tid);
        }
    }

    fn prune_origin_permission(
        &mut self,
        hash: u64,
        norm_origin: &str,
        permission: WebPermission,
        tab_id: Option<u64>,
        reason: RevokeReason,
        now_ms: u64,
    ) {
        let p_idx = permission.index();
        if let Some(tid) = tab_id {
            let mut remove_tab = false;
            if let Some(tab_map) = self.tab_grants.get_mut(tid) {
                let mut remove_origin = false;
                if let Some(slots) = tab_map.get_mut_hashed(hash, norm_origin) {
                    slots[p_idx] = None;
                    remove_origin = slots_all_none(slots);
                }
                if remove_origin {
                    tab_map.remove_hashed(hash, norm_origin);
                }
                remove_tab = tab_map.is_empty();
            }
            if remove_tab {
                self.tab_grants.remove(tid);
            }
        } else {
            let mut remove_origin = false;
            if let Some(slots) = self.origin_grants.get_mut_hashed(hash, norm_origin) {
                slots[p_idx] = None;
                remove_origin = slots_all_none(slots);
            }
            if remove_origin {
                self.origin_grants.remove_hashed(hash, norm_origin);
            }
            self.clear_tab_grant_across_all_tabs(hash, norm_origin, p_idx);
        }
        self.audit_ring.record(now_ms, norm_origin, tab_id, Some(permission), AuditAction::Revoke { reason });
    }

    #[inline]
    fn effective_scope_hashed(&self, hash: u64, norm_origin: &str, permission: WebPermission, tab_id: u64) -> GrantScope {
        let p_idx = permission.index();
        if !self.tab_grants.is_empty() {
            if let Some(scope) = self
                .tab_grants
                .get(tab_id)
                .and_then(|m| m.get_hashed(hash, norm_origin))
                .and_then(|slots| slots[p_idx])
            {
                return scope;
            }
        }
        if let Some(scope) = self
            .origin_grants
            .get_hashed(hash, norm_origin)
            .and_then(|slots| slots[p_idx])
        {
            return scope;
        }
        GrantScope::Prompt
    }

    fn mint_token(
        &mut self,
        norm_origin: &str,
        permission: WebPermission,
        tab_id: u64,
        ttl_ms: u64,
        single_use: bool,
        now_ms: u64,
    ) -> CollarWebToken {
        let token_id = self.next_token_id;
        self.next_token_id = self.next_token_id.wrapping_add(1);
        let nonce = self.nonce_gen.next_nonce();
        let mut token = CollarWebToken {
            token_id,
            origin: String::from(norm_origin),
            permission,
            capability: permission.collar_capability(),
            tab_id,
            issued_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl_ms),
            nonce,
            single_use,
            signature: [0u8; 32],
        };
        token.signature = self.hmac_key.sign_token(&token);

        if self.token_ring.is_empty() {
            self.token_base_id = token_id;
        } else if self.token_ring.len() >= self.max_tracked_tokens {
            let _ = self.token_ring.pop_front();
            self.token_base_id = self.token_base_id.wrapping_add(1);
        }
        let shutter_epoch = match permission {
            WebPermission::Camera => self.camera_shutter_epoch,
            WebPermission::Microphone => self.mic_shutter_epoch,
            _ => 0,
        };
        let tab_epoch = self.tab_epochs.get(tab_id).copied().unwrap_or(0);
        self.token_ring.push_back(IssuedTokenSlot {
            token_id,
            permission,
            browser_epoch: self.browser_epoch,
            tab_epoch,
            shutter_epoch,
            single_use,
            consumed: false,
            revoked: false,
        });
        self.audit_ring.record(
            now_ms,
            norm_origin,
            Some(tab_id),
            Some(permission),
            AuditAction::TokenMint { token_id },
        );
        token
    }

    #[inline]
    fn mark_stream_active(&mut self, stream_id: u64, kind: MediaStreamKind) {
        self.active_stream_ids.push(stream_id);
        match kind {
            MediaStreamKind::Camera => self.active_cam_count += 1,
            MediaStreamKind::Microphone => self.active_mic_count += 1,
            MediaStreamKind::ScreenShare => self.active_screen_count += 1,
        }
    }

    #[inline]
    fn unmark_stream_active(&mut self, stream_id: u64, kind: MediaStreamKind) {
        if let Some(pos) = self.active_stream_ids.iter().position(|&id| id == stream_id) {
            self.active_stream_ids.swap_remove(pos);
            match kind {
                MediaStreamKind::Camera => self.active_cam_count = self.active_cam_count.saturating_sub(1),
                MediaStreamKind::Microphone => self.active_mic_count = self.active_mic_count.saturating_sub(1),
                MediaStreamKind::ScreenShare => self.active_screen_count = self.active_screen_count.saturating_sub(1),
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn test_key() -> [u8; 32] {
        *b"Kaleidoscope-Collar-W34-L5-Key!1"
    }

    #[test]
    fn test_insecure_http_origin_unconditionally_denied_sensitive_permissions() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let sensitive = [
            WebPermission::Camera, WebPermission::Microphone, WebPermission::Geolocation,
            WebPermission::ClipboardRead, WebPermission::Usb, WebPermission::WebXr,
        ];
        for &perm in &sensitive {
            assert_eq!(
                broker.set_grant("http://insecure.example.com", perm, GrantScope::AllowAlways, None, 1_000),
                Err(DenyReason::InsecureContext)
            );
            assert_eq!(broker.query_permission("http://insecure.example.com", perm, 1), PermissionState::Denied);
            assert_eq!(
                broker.request_permission("http://insecure.example.com", perm, 1, 1_001),
                PermissionDecision::Denied(DenyReason::InsecureContext)
            );
        }
        assert!(!is_secure_context("http://localhost.evil.example"));
        assert!(is_secure_context("http://localhost:8080"));
        assert!(is_secure_context("http://127.0.0.1:3000"));
        assert!(is_secure_context("http://[::1]:5173"));
        assert!(is_secure_context("https://meet.example.com"));
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_allow_once_single_use_consumption_and_replay_rejection() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://photo.example.com";
        broker.set_grant(origin, WebPermission::Camera, GrantScope::AllowOnce, Some(7), 2_000).unwrap();

        let token = match broker.request_permission(origin, WebPermission::Camera, 7, 2_010) {
            PermissionDecision::Granted(tok) => tok,
            other => panic!("expected Granted, got {:?}", other),
        };
        assert!(token.single_use);
        assert_eq!(token.capability, CollarCapability::VideoCapture);
        assert_eq!(broker.request_permission(origin, WebPermission::Camera, 7, 2_015), PermissionDecision::PromptRequired);
        assert_eq!(broker.verify_token(&token, origin, WebPermission::Camera, 7, 2_020), Ok(()));
        assert_eq!(broker.verify_token(&token, origin, WebPermission::Camera, 7, 2_025), Err(TokenError::AlreadyConsumed));
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_allow_session_tab_close_and_browser_close_revocation() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://docs.example.com";
        broker.set_grant(origin, WebPermission::ClipboardRead, GrantScope::AllowSession, Some(10), 3_000).unwrap();
        broker.set_grant(origin, WebPermission::Notifications, GrantScope::AllowAlways, None, 3_001).unwrap();

        let tok = match broker.request_permission(origin, WebPermission::ClipboardRead, 10, 3_010) {
            PermissionDecision::Granted(t) => t,
            other => panic!("expected Granted, got {:?}", other),
        };
        assert_eq!(broker.verify_token(&tok, origin, WebPermission::ClipboardRead, 10, 3_020), Ok(()));

        broker.on_tab_closed(10, 3_050);
        assert_eq!(broker.query_permission(origin, WebPermission::ClipboardRead, 10), PermissionState::Prompt);
        assert_eq!(broker.verify_token(&tok, origin, WebPermission::ClipboardRead, 10, 3_060), Err(TokenError::Revoked));

        broker.set_grant(origin, WebPermission::Midi, GrantScope::AllowSession, None, 3_070).unwrap();
        broker.on_browser_close(3_100);
        assert_eq!(broker.query_permission(origin, WebPermission::Midi, 11), PermissionState::Prompt);
        assert_eq!(broker.query_permission(origin, WebPermission::Notifications, 11), PermissionState::Granted);
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_cross_origin_and_cross_tab_token_rejection() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin_a = "https://app-a.example.com";
        let origin_b = "https://evil-b.example.com";
        broker.set_grant(origin_a, WebPermission::Geolocation, GrantScope::AllowSession, Some(42), 4_000).unwrap();

        let tok = match broker.request_permission(origin_a, WebPermission::Geolocation, 42, 4_010) {
            PermissionDecision::Granted(t) => t,
            other => panic!("expected Granted, got {:?}", other),
        };
        assert_eq!(broker.verify_token(&tok, origin_b, WebPermission::Geolocation, 42, 4_020), Err(TokenError::OriginMismatch));
        assert_eq!(broker.verify_token(&tok, origin_a, WebPermission::Geolocation, 99, 4_021), Err(TokenError::TabMismatch));
        assert_eq!(broker.verify_token(&tok, origin_a, WebPermission::Usb, 42, 4_022), Err(TokenError::PermissionMismatch));

        let mut tampered = tok.clone();
        tampered.tab_id = 99;
        assert_eq!(broker.verify_token(&tampered, origin_a, WebPermission::Geolocation, 99, 4_023), Err(TokenError::InvalidSignature));
        assert_eq!(broker.verify_token(&tok, origin_a, WebPermission::Geolocation, 42, 4_024), Ok(()));
    }

    #[test]
    fn test_token_ttl_expiry() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://xr.example.com";
        broker.set_grant(origin, WebPermission::WebXr, GrantScope::AllowAlways, None, 5_000).unwrap();

        let tok = match broker.request_permission_with_ttl(origin, WebPermission::WebXr, 3, 1_000, 5_000) {
            PermissionDecision::Granted(t) => t,
            other => panic!("expected Granted, got {:?}", other),
        };
        assert_eq!(broker.verify_token(&tok, origin, WebPermission::WebXr, 3, 5_999), Ok(()));
        assert_eq!(broker.verify_token(&tok, origin, WebPermission::WebXr, 3, 6_000), Err(TokenError::Expired));
        assert_eq!(broker.verify_token(&tok, origin, WebPermission::WebXr, 3, 4_999), Err(TokenError::Expired));
    }

    #[test]
    fn test_hardware_privacy_shutter_immediate_cutoff() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://call.example.com";
        broker.set_grant(origin, WebPermission::Camera, GrantScope::AllowAlways, None, 6_000).unwrap();
        broker.set_grant(origin, WebPermission::Microphone, GrantScope::AllowAlways, None, 6_000).unwrap();

        let cam_tok = match broker.request_permission(origin, WebPermission::Camera, 1, 6_010) {
            PermissionDecision::Granted(t) => t,
            _ => unreachable!(),
        };
        let mic_tok = match broker.request_permission(origin, WebPermission::Microphone, 1, 6_010) {
            PermissionDecision::Granted(t) => t,
            _ => unreachable!(),
        };

        let cam_stream = broker.start_media_stream(origin, 1, MediaStreamKind::Camera, Some(&cam_tok), true, 6_020).unwrap();
        let mic_stream = broker.start_media_stream(origin, 1, MediaStreamKind::Microphone, Some(&mic_tok), true, 6_020).unwrap();

        let cut = broker.set_hardware_privacy_shutter(true, 6_050);
        assert_eq!(cut.len(), 2);
        assert!(cut.contains(&cam_stream) && cut.contains(&mic_stream));
        assert_eq!(broker.stream(cam_stream).unwrap().state, StreamState::RevokedShutter);
        assert_eq!(broker.stream(mic_stream).unwrap().state, StreamState::RevokedShutter);

        let led = broker.privacy_indicator_state();
        assert!(!led.camera_active && !led.mic_active && led.active_origins.is_empty());
        assert_eq!(broker.request_permission(origin, WebPermission::Camera, 1, 6_060), PermissionDecision::Denied(DenyReason::HardwareShutterEngaged));
        assert_eq!(broker.verify_token(&cam_tok, origin, WebPermission::Camera, 1, 6_061), Err(TokenError::HardwareShutterEngaged));

        broker.set_hardware_privacy_shutter(false, 6_100);
        assert_eq!(broker.verify_token(&cam_tok, origin, WebPermission::Camera, 1, 6_105), Err(TokenError::Revoked));
        assert!(matches!(broker.request_permission(origin, WebPermission::Camera, 1, 6_110), PermissionDecision::Granted(_)));
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_background_tab_camera_and_mic_suspension_respects_active_call_mode() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let o_norm = "https://studio.example.com";
        let o_call = "https://meet.example.com";
        broker.set_grant(o_norm, WebPermission::Camera, GrantScope::AllowAlways, None, 7_000).unwrap();
        broker.set_grant(o_call, WebPermission::Microphone, GrantScope::AllowAlways, None, 7_000).unwrap();

        let cam_tok = match broker.request_permission(o_norm, WebPermission::Camera, 20, 7_010) {
            PermissionDecision::Granted(t) => t,
            _ => unreachable!(),
        };
        let mic_tok = match broker.request_permission(o_call, WebPermission::Microphone, 21, 7_010) {
            PermissionDecision::Granted(t) => t,
            _ => unreachable!(),
        };

        let cam_id = broker.start_media_stream(o_norm, 20, MediaStreamKind::Camera, Some(&cam_tok), false, 7_020).unwrap();
        let mic_id = broker.start_media_stream(o_call, 21, MediaStreamKind::Microphone, Some(&mic_tok), true, 7_020).unwrap();

        assert_eq!(broker.on_tab_visibility_change(20, TabVisibility::Background, 7_050), vec![cam_id]);
        assert_eq!(broker.stream(cam_id).unwrap().state, StreamState::SuspendedBackground);
        assert!(broker.on_tab_visibility_change(21, TabVisibility::Background, 7_055).is_empty());
        assert_eq!(broker.stream(mic_id).unwrap().state, StreamState::Active);
        assert_eq!(broker.start_media_stream(o_norm, 20, MediaStreamKind::Camera, Some(&cam_tok), false, 7_060), Err(StreamStartError::TabBackgrounded));
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_privacy_indicator_state_accuracy() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let o1 = "https://zeta.example.com";
        let o2 = "https://alpha.example.com";
        broker.set_grant(o1, WebPermission::Camera, GrantScope::AllowAlways, None, 8_000).unwrap();
        broker.set_grant(o2, WebPermission::Microphone, GrantScope::AllowAlways, None, 8_000).unwrap();

        let t1 = match broker.request_permission(o1, WebPermission::Camera, 1, 8_010) { PermissionDecision::Granted(t) => t, _ => unreachable!() };
        let t2 = match broker.request_permission(o2, WebPermission::Microphone, 2, 8_010) { PermissionDecision::Granted(t) => t, _ => unreachable!() };

        let s_cam = broker.start_media_stream(o1, 1, MediaStreamKind::Camera, Some(&t1), false, 8_020).unwrap();
        let s_mic = broker.start_media_stream(o2, 2, MediaStreamKind::Microphone, Some(&t2), false, 8_021).unwrap();
        let s_scr = broker.start_media_stream(o1, 1, MediaStreamKind::ScreenShare, None, false, 8_022).unwrap();

        let led = broker.privacy_indicator_state();
        assert!(led.camera_active && led.mic_active && led.screen_share_active);
        assert_eq!(led.active_origins, vec![o2.to_string(), o1.to_string()]);

        assert!(broker.stop_media_stream(s_cam, 8_050));
        assert!(broker.stop_media_stream(s_scr, 8_051));
        let led2 = broker.privacy_indicator_state();
        assert!(!led2.camera_active && led2.mic_active && !led2.screen_share_active);
        assert_eq!(led2.active_origins, vec![o2.to_string()]);

        assert!(broker.stop_media_stream(s_mic, 8_060));
        let led3 = broker.privacy_indicator_state();
        assert!(!led3.camera_active && !led3.mic_active && !led3.screen_share_active && led3.active_origins.is_empty());
    }

    #[test]
    fn test_audit_ring_hash_chain_wraparound_and_tamper_detection() {
        let mut ring = PermissionAuditRing::new(4);
        for i in 0..7u64 {
            ring.record(9_000 + i, "https://audit.example.com", Some(1), Some(WebPermission::Camera), AuditAction::Prompt);
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.verify_chain(), Ok(()));

        let mut tampered_field = ring.clone();
        tampered_field.entry_mut_for_test(1).unwrap().origin = "https://forged.example.com".to_string();
        assert!(matches!(tampered_field.verify_chain(), Err(AuditTamperError::HashMismatch { .. })));

        let mut tampered_link = ring.clone();
        tampered_link.entry_mut_for_test(2).unwrap().prev_hash[0] ^= 0xff;
        assert!(matches!(tampered_link.verify_chain(), Err(AuditTamperError::BrokenChain { .. })));

        let mut tampered_seq = ring.clone();
        tampered_seq.entry_mut_for_test(2).unwrap().seq += 10;
        assert!(matches!(tampered_seq.verify_chain(), Err(AuditTamperError::SequenceGap { .. })));
    }

    #[test]
    fn test_w3c_permission_to_collar_capability_mapping_and_names() {
        let all = [
            (WebPermission::Camera, "camera", CollarCapability::VideoCapture),
            (WebPermission::Microphone, "microphone", CollarCapability::AudioCapture),
            (WebPermission::Geolocation, "geolocation", CollarCapability::LocationSensor),
            (WebPermission::Notifications, "notifications", CollarCapability::NotificationBridge),
            (WebPermission::ClipboardRead, "clipboard-read", CollarCapability::ClipboardRead),
            (WebPermission::ClipboardWrite, "clipboard-write", CollarCapability::ClipboardWrite),
            (WebPermission::Usb, "usb", CollarCapability::UsbDevice),
            (WebPermission::Midi, "midi", CollarCapability::MidiDevice),
            (WebPermission::WebXr, "xr-spatial-tracking", CollarCapability::SpatialXr),
            (WebPermission::PersistentStorage, "persistent-storage", CollarCapability::PersistentQuota),
            (WebPermission::ScreenWakeLock, "screen-wake-lock", CollarCapability::PowerWakeLock),
        ];
        for (perm, w3c_name, expected_cap) in all {
            assert_eq!(perm.as_w3c_name(), w3c_name);
            assert_eq!(WebPermission::from_w3c_name(w3c_name), Some(perm));
            assert_eq!(perm.collar_capability(), expected_cap);
            assert!(expected_cap.as_collar_path().starts_with("collar."));
        }
        assert_eq!(WebPermission::from_w3c_name("unknown-perm"), None);
    }

    #[test]
    fn test_granular_camera_vs_microphone_shutter_isolation() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://podcast.example.com";
        broker.set_grant(origin, WebPermission::Camera, GrantScope::AllowAlways, None, 10_000).unwrap();
        broker.set_grant(origin, WebPermission::Microphone, GrantScope::AllowAlways, None, 10_000).unwrap();

        let cam_tok = match broker.request_permission(origin, WebPermission::Camera, 5, 10_010) { PermissionDecision::Granted(t) => t, _ => unreachable!() };
        let mic_tok = match broker.request_permission(origin, WebPermission::Microphone, 5, 10_010) { PermissionDecision::Granted(t) => t, _ => unreachable!() };

        let cam_s = broker.start_media_stream(origin, 5, MediaStreamKind::Camera, Some(&cam_tok), true, 10_020).unwrap();
        let mic_s = broker.start_media_stream(origin, 5, MediaStreamKind::Microphone, Some(&mic_tok), true, 10_020).unwrap();

        assert_eq!(broker.set_camera_shutter(true, 10_050), vec![cam_s]);
        assert_eq!(broker.stream(cam_s).unwrap().state, StreamState::RevokedShutter);
        assert_eq!(broker.stream(mic_s).unwrap().state, StreamState::Active);
        let led = broker.privacy_indicator_state();
        assert!(!led.camera_active && led.mic_active && led.active_origins == vec![origin.to_string()]);
        assert!(broker.audit_ring().verify_chain().is_ok());
    }

    #[test]
    fn test_explicit_deny_overrides_and_prunes_tab_grants() {
        let mut broker = CollarWebPermissionsBroker::new(test_key());
        let origin = "https://tracker.example.com";
        broker.set_grant(origin, WebPermission::Geolocation, GrantScope::AllowSession, Some(3), 11_000).unwrap();
        assert_eq!(broker.query_permission(origin, WebPermission::Geolocation, 3), PermissionState::Granted);

        broker.set_grant(origin, WebPermission::Geolocation, GrantScope::Deny, None, 11_010).unwrap();
        assert_eq!(broker.query_permission(origin, WebPermission::Geolocation, 3), PermissionState::Denied);
        assert_eq!(broker.request_permission(origin, WebPermission::Geolocation, 3, 11_020), PermissionDecision::Denied(DenyReason::ExplicitlyDenied));
        assert!(broker.audit_ring().verify_chain().is_ok());
    }
}
