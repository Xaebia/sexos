// SPDX-License-Identifier: GPL-3.0-only
//! Strict PKU Site Isolation & Out-of-Process `<iframe>` (OOPIF) Architecture
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Provides:
//! - **Origin-Keyed Agent Clusters & PKU Domain Allocation** ([`OriginTuple`],
//!   [`Origin`], [`SiteInstance`], [`SiteIsolationManager`]): maps each distinct
//!   `(scheme, host, port)` tuple or unique opaque sandbox origin to an isolated
//!   [`SiteInstance`] owning a dedicated PKU protection key number (bookkeeping only; nothing
//!   programs the hardware yet)
//!   (`pku_key: u8` in `1..=15`), process ID, protection-domain ID, and JS heap
//!   ID. Two cross-origin frames never share a PKU key or JS heap.
//! - **Frame Tree & OOPIF `<iframe>` Manager** ([`FrameTree`], [`FrameNode`],
//!   [`SandboxFlags`], [`XFrameOptions`], [`CspFrameAncestors`]): manages nested
//!   browsing contexts up to [`MAX_IFRAME_DEPTH`] (`16`), enforces HTML
//!   `sandbox` origin isolation (any sandboxed iframe without
//!   `ALLOW_SAME_ORIGIN` receives a unique opaque origin even when its URL
//!   matches its parent), and validates `X-Frame-Options` and CSP
//!   `frame-ancestors` across the entire ancestor chain before committing any
//!   subframe navigation.
//! - **Cross-Frame `window.postMessage` Router** ([`PostMessageEnvelope`],
//!   [`TargetOrigin`], [`Transferable`], [`FrameTree::post_message`]): stamps
//!   an authoritative `source_origin`, checks `target_origin` against the
//!   recipient frame's *current* active origin (dropping mismatched messages
//!   with [`PostMessageError::OriginMismatch`] to prevent post-navigation
//!   credential leaks), and carries `MessagePort` / `ArrayBuffer` transfer
//!   metadata across PKU domains.

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate alloc;

use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

#[inline]
fn hash_origin(origin: &Origin) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    match origin {
        Origin::Tuple(t) => {
            h ^= 1;
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &b in t.scheme.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &b in t.host.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h ^= u64::from(t.port);
            h.wrapping_mul(0x0100_0000_01b3)
        }
        Origin::Opaque(id) => id.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5555_5555_aaaa_aaaa,
    }
}

/// Minimum hardware PKU key assignable to site instances (key `0` is reserved
/// for shared read-only browser/kernel tables).
pub const PKU_KEY_MIN: u8 = 1;

/// Maximum hardware PKU key assignable to site instances (x86_64 has 16 keys: `0..=15`).
pub const PKU_KEY_MAX: u8 = 15;

/// Total number of distinct PKU keys available for site isolation (`1..=15`).
pub const MAX_PKU_DOMAINS: usize = (PKU_KEY_MAX - PKU_KEY_MIN + 1) as usize;

/// Maximum allowed `<iframe>` nesting depth beneath the top-level root frame.
pub const MAX_IFRAME_DEPTH: usize = 16;

/// Maximum `postMessage` payload size in bytes (16 MiB).
pub const MAX_POST_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of transferable objects (`MessagePort` / `ArrayBuffer`) per
/// `postMessage` call.
pub const MAX_POST_MESSAGE_TRANSFERS: usize = 64;

/// PKRU 2-bit permission field: Read + Write permitted (`AD=0, WD=0`).
pub const PKRU_READ_WRITE: u32 = 0b00;

/// PKRU 2-bit permission field: Read-Only (`AD=0, WD=1`).
pub const PKRU_READ_ONLY: u32 = 0b10;

/// PKRU 2-bit permission field: Access-Disable + Write-Disable (`AD=1, WD=1`).
pub const PKRU_DENY_ALL: u32 = 0b11;

/// Computes the x86_64 `PKRU` register mask for an isolated [`SiteInstance`]
/// owning `active_pku_key` (`1..=15`):
/// - Key `0` is set to [`PKRU_READ_ONLY`] (shared immutable tables).
/// - `active_pku_key` is set to [`PKRU_READ_WRITE`].
/// - Every other key in `1..=15` is set to [`PKRU_DENY_ALL`].
#[inline]
pub const fn compute_site_pkru_mask(active_pku_key: u8) -> u32 {
    // Start with all 16 keys set to DENY_ALL (0xFFFF_FFFF).
    let mut mask = u32::MAX;
    // Key 0 -> READ_ONLY.
    mask = (mask & !(0b11u32)) | PKRU_READ_ONLY;
    if active_pku_key >= PKU_KEY_MIN && active_pku_key <= PKU_KEY_MAX {
        let shift = (active_pku_key as u32) * 2;
        mask = (mask & !(0b11u32 << shift)) | (PKRU_READ_WRITE << shift);
    }
    mask
}

/// Extracts the 2-bit PKRU permission field for `key` (`0..=15`).
#[inline]
pub const fn pkru_key_perm(pkru_mask: u32, key: u8) -> u32 {
    if key > PKU_KEY_MAX {
        return PKRU_DENY_ALL;
    }
    (pkru_mask >> ((key as u32) * 2)) & 0b11
}

// ============================================================================
// 1. Origin-Keyed Agent Clusters & PKU Domain Allocation
// ============================================================================

/// Default port for well-known URL schemes.
#[inline]
pub fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("ws") {
        Some(80)
    } else if scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("wss") {
        Some(443)
    } else if scheme.eq_ignore_ascii_case("ftp") {
        Some(21)
    } else {
        None
    }
}

/// A canonical web tuple origin `(scheme, host, port)` per WHATWG URL / HTML.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OriginTuple {
    /// ASCII-lowercased scheme (e.g. `"https"`).
    pub scheme: String,
    /// ASCII-lowercased host (e.g. `"example.com"` or `"[::1]"`).
    pub host: String,
    /// Effective port (e.g. `443` for `https`, `80` for `http`).
    pub port: u16,
}

impl OriginTuple {
    /// Creates a normalized [`OriginTuple`] with ASCII-lowercased `scheme` and `host`.
    pub fn new(scheme: &str, host: &str, port: u16) -> Self {
        Self {
            scheme: scheme.trim().to_ascii_lowercase(),
            host: host.trim().to_ascii_lowercase(),
            port,
        }
    }

    /// Parses a tuple origin from a URL or serialized origin string such as
    /// `"https://example.com/path"`, `"http://localhost:8080"`, or
    /// `"https://[::1]:8443/app"`.
    pub fn parse_url(input: &str) -> Option<Self> {
        let trimmed = input.trim();
        let scheme_end = trimmed.find("://")?;
        let scheme_raw = &trimmed[..scheme_end];
        if scheme_raw.is_empty()
            || !scheme_raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            return None;
        }

        let after_scheme = &trimmed[scheme_end + 3..];
        let authority_end = after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if authority.is_empty() {
            return None;
        }

        // Strip optional userinfo (`user:pass@`).
        let host_port = match authority.rfind('@') {
            Some(at) => &authority[at + 1..],
            None => authority,
        };
        if host_port.is_empty() {
            return None;
        }

        let (host_raw, port_opt) = if host_port.starts_with('[') {
            let close = host_port.find(']')?;
            if close <= 1 {
                // Reject empty IPv6 literal `[]`.
                return None;
            }
            let host_part = &host_port[..=close];
            let rest = &host_port[close + 1..];
            if rest.is_empty() {
                (host_part, None)
            } else if let Some(port_str) = rest.strip_prefix(':') {
                let port = port_str.parse::<u16>().ok()?;
                (host_part, Some(port))
            } else {
                return None;
            }
        } else if let Some(colon) = host_port.rfind(':') {
            let host_part = &host_port[..colon];
            let port_str = &host_port[colon + 1..];
            let port = port_str.parse::<u16>().ok()?;
            (host_part, Some(port))
        } else {
            (host_port, None)
        };

        if host_raw.is_empty()
            || host_raw
                .bytes()
                .any(|b| b <= 0x20 || b == 0x7f)
        {
            return None;
        }

        let port = port_opt.or_else(|| default_port_for_scheme(scheme_raw))?;
        Some(Self {
            scheme: scheme_raw.to_ascii_lowercase(),
            host: host_raw.to_ascii_lowercase(),
            port,
        })
    }

    /// Returns `true` if `self` and `other` have identical `(scheme, host, port)`.
    #[inline]
    pub fn is_same_origin(&self, other: &Self) -> bool {
        self == other
    }

    /// Serializes the origin per HTML's "serialization of an origin" algorithm.
    pub fn serialize(&self) -> String {
        let is_default = default_port_for_scheme(&self.scheme) == Some(self.port);
        let extra = if is_default { 3 } else { 9 };
        let mut out = String::with_capacity(self.scheme.len() + self.host.len() + extra);
        out.push_str(&self.scheme);
        out.push_str("://");
        out.push_str(&self.host);
        if !is_default {
            out.push(':');
            let mut n = self.port;
            let mut buf = [0u8; 5];
            let mut pos = buf.len();
            if n == 0 {
                pos -= 1;
                buf[pos] = b'0';
            } else {
                while n > 0 {
                    pos -= 1;
                    buf[pos] = b'0' + (n % 10) as u8;
                    n /= 10;
                }
            }
            if let Ok(ps) = core::str::from_utf8(&buf[pos..]) {
                out.push_str(ps);
            }
        }
        out
    }
}

impl fmt::Display for OriginTuple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.scheme)?;
        f.write_str("://")?;
        f.write_str(&self.host)?;
        if default_port_for_scheme(&self.scheme) != Some(self.port) {
            write!(f, ":{}", self.port)?;
        }
        Ok(())
    }
}

/// Unique identifier for an opaque origin (e.g. sandboxed `<iframe>` without
/// `allow-same-origin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpaqueOriginId(pub u64);

/// Security origin of a document/frame: either a tuple origin or a unique opaque origin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Origin {
    /// Standard `(scheme, host, port)` tuple origin.
    Tuple(OriginTuple),
    /// Unique opaque origin (serializes to `"null"` and never matches any tuple origin).
    Opaque(OpaqueOriginId),
}

impl Origin {
    /// Returns `true` if this is an opaque origin.
    #[inline]
    pub const fn is_opaque(&self) -> bool {
        matches!(self, Self::Opaque(_))
    }

    /// Returns the underlying [`OriginTuple`] if this is a tuple origin.
    #[inline]
    pub fn as_tuple(&self) -> Option<&OriginTuple> {
        match self {
            Self::Tuple(t) => Some(t),
            Self::Opaque(_) => None,
        }
    }

    /// Serializes the origin (`"null"` for opaque origins).
    pub fn serialize(&self) -> String {
        match self {
            Self::Tuple(t) => t.serialize(),
            Self::Opaque(_) => "null".to_string(),
        }
    }
}

/// Unique identifier for an origin-keyed [`SiteInstance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SiteInstanceId(pub u64);

/// Unique identifier for the isolated renderer process hosting a [`SiteInstance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProcessId(pub u64);

/// Unique identifier for the SASOS hardware protection domain backing a [`SiteInstance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProtectionDomainId(pub u64);

/// Unique identifier for the isolated JS engine heap bound to a [`SiteInstance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JsHeapId(pub u64);

/// An origin-keyed agent cluster and hardware PKU isolation domain.
///
/// Every distinct active [`Origin`] gets its own `SiteInstance` with a unique
/// `pku_key` in `1..=15`, `process_id`, `pd_id`, and `js_heap_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteInstance {
    /// Stable ID of this site instance.
    pub id: SiteInstanceId,
    /// Origin bound to this agent cluster.
    pub origin: Origin,
    /// Dedicated x86_64 PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// Dedicated renderer process ID.
    pub process_id: ProcessId,
    /// Dedicated protection-domain ID.
    pub pd_id: ProtectionDomainId,
    /// Dedicated JS heap ID (never shared across origins).
    pub js_heap_id: JsHeapId,
    /// Number of active frames currently hosted in this site instance.
    pub frame_count: usize,
}

impl SiteInstance {
    /// Returns the x86_64 `PKRU` register mask that enables read/write only for
    /// this `SiteInstance`'s `pku_key`, read-only for key `0`, and denies all
    /// other keys.
    #[inline]
    pub const fn pkru_mask(&self) -> u32 {
        compute_site_pkru_mask(self.pku_key)
    }
}

/// Errors returned by [`SiteIsolationManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SiteIsolationError {
    /// All 15 hardware PKU keys (`1..=15`) are occupied by distinct live origins.
    /// Strict site isolation refuses to alias cross-origin frames onto one key.
    PkuKeysExhausted,
}

/// Bitmask with bits `1..=15` set (all 15 hardware PKU keys available).
const ALL_PKU_KEYS_MASK: u16 = 0xFFFE;

/// Manages origin-keyed agent clusters and strict 1-to-1 hardware PKU key
/// allocation across all frames.
///
/// Since at most [`MAX_PKU_DOMAINS`] (`15`) distinct hardware PKU domains can
/// exist simultaneously, all active instances and free-key state live inline in
/// fixed-size stack/struct arrays with zero heap tree overhead.
#[derive(Debug, Clone)]
pub struct SiteIsolationManager {
    /// Active instances indexed directly by `pku_key` (`1..=15`; slot `0` unused).
    slots: [Option<SiteInstance>; 16],
    /// Parallel `SiteInstanceId` cache for O(1) L1-cache scans without touching `SiteInstance`.
    slot_ids: [u64; 16],
    /// Parallel origin hash cache for fast `get_by_origin` / `acquire_site_instance`.
    slot_origin_hashes: [u64; 16],
    /// Bit `k` (`1..=15`) is `1` when hardware PKU key `k` is free.
    free_pku_mask: u16,
    next_site_id: u64,
    next_process_id: u64,
    next_pd_id: u64,
    next_heap_id: u64,
    next_opaque_id: u64,
}

impl Default for SiteIsolationManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SiteIsolationManager {
    /// Creates a new [`SiteIsolationManager`] with all 15 PKU keys (`1..=15`) free.
    pub fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| None),
            slot_ids: [0; 16],
            slot_origin_hashes: [0; 16],
            free_pku_mask: ALL_PKU_KEYS_MASK,
            next_site_id: 1,
            next_process_id: 100,
            next_pd_id: 1_000,
            next_heap_id: 10_000,
            next_opaque_id: 1,
        }
    }

    #[inline]
    fn active_mask(&self) -> u16 {
        (!self.free_pku_mask) & ALL_PKU_KEYS_MASK
    }

    #[inline]
    fn find_slot_by_id(&self, id: SiteInstanceId) -> Option<usize> {
        let mut active = self.active_mask();
        while active != 0 {
            let k = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.slot_ids[k] == id.0 {
                return Some(k);
            }
        }
        None
    }

    #[inline]
    fn find_slot_by_origin(&self, origin: &Origin, origin_hash: u64) -> Option<usize> {
        let mut active = self.active_mask();
        while active != 0 {
            let k = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.slot_origin_hashes[k] == origin_hash {
                if let Some(ref inst) = self.slots[k] {
                    if inst.origin == *origin {
                        return Some(k);
                    }
                }
            }
        }
        None
    }

    /// Mints a brand-new unique [`Origin::Opaque`] for a sandboxed document.
    pub fn mint_opaque_origin(&mut self) -> Origin {
        let id = OpaqueOriginId(self.next_opaque_id);
        self.next_opaque_id += 1;
        Origin::Opaque(id)
    }

    /// Acquires (or reuses if same-origin) a [`SiteInstance`] for `origin`,
    /// incrementing its `frame_count`.
    ///
    /// Guarantees that two distinct origins NEVER share a `pku_key`,
    /// `process_id`, `pd_id`, or `js_heap_id`.
    pub fn acquire_site_instance(
        &mut self,
        origin: Origin,
    ) -> Result<SiteInstance, SiteIsolationError> {
        let origin_hash = hash_origin(&origin);
        if let Some(slot) = self.find_slot_by_origin(&origin, origin_hash) {
            if let Some(inst) = self.slots[slot].as_mut() {
                inst.frame_count += 1;
                return Ok(inst.clone());
            }
        }

        if self.free_pku_mask == 0 {
            return Err(SiteIsolationError::PkuKeysExhausted);
        }
        let pku_key = self.free_pku_mask.trailing_zeros() as u8;
        self.free_pku_mask &= !(1u16 << pku_key);

        let id = SiteInstanceId(self.next_site_id);
        self.next_site_id += 1;
        let process_id = ProcessId(self.next_process_id);
        self.next_process_id += 1;
        let pd_id = ProtectionDomainId(self.next_pd_id);
        self.next_pd_id += 1;
        let js_heap_id = JsHeapId(self.next_heap_id);
        self.next_heap_id += 1;

        let instance = SiteInstance {
            id,
            origin,
            pku_key,
            process_id,
            pd_id,
            js_heap_id,
            frame_count: 1,
        };
        let slot = pku_key as usize;
        self.slot_ids[slot] = id.0;
        self.slot_origin_hashes[slot] = origin_hash;
        self.slots[slot] = Some(instance.clone());
        Ok(instance)
    }

    /// Decrements `frame_count` for `id`. When `frame_count` reaches `0`, the
    /// [`SiteInstance`] is destroyed and its hardware PKU key is returned to the
    /// free pool.
    pub fn release_site_instance(&mut self, id: SiteInstanceId) -> bool {
        let Some(slot) = self.find_slot_by_id(id) else {
            return false;
        };
        let should_remove = match self.slots[slot].as_mut() {
            Some(inst) => {
                inst.frame_count = inst.frame_count.saturating_sub(1);
                inst.frame_count == 0
            }
            None => return false,
        };

        if should_remove {
            self.slots[slot] = None;
            self.slot_ids[slot] = 0;
            self.slot_origin_hashes[slot] = 0;
            self.free_pku_mask |= 1u16 << slot;
        }
        true
    }

    /// Looks up an active [`SiteInstance`] by ID.
    #[inline]
    pub fn get(&self, id: SiteInstanceId) -> Option<&SiteInstance> {
        let slot = self.find_slot_by_id(id)?;
        self.slots[slot].as_ref()
    }

    /// Looks up an active [`SiteInstance`] by [`Origin`].
    #[inline]
    pub fn get_by_origin(&self, origin: &Origin) -> Option<&SiteInstance> {
        let h = hash_origin(origin);
        let slot = self.find_slot_by_origin(origin, h)?;
        self.slots[slot].as_ref()
    }

    /// Number of currently active [`SiteInstance`]s.
    #[inline]
    pub fn active_instance_count(&self) -> usize {
        self.active_mask().count_ones() as usize
    }

    /// Number of free hardware PKU keys remaining (`0..=15`).
    #[inline]
    pub fn free_pku_key_count(&self) -> usize {
        self.free_pku_mask.count_ones() as usize
    }

    /// Returns `true` if `a` and `b` resolve to active instances sharing the
    /// same `pku_key` (which only holds when `a == b`).
    pub fn shares_pku_key(&self, a: SiteInstanceId, b: SiteInstanceId) -> bool {
        match (self.find_slot_by_id(a), self.find_slot_by_id(b)) {
            (Some(sa), Some(sb)) => sa == sb,
            _ => false,
        }
    }

    /// Audits the strict PKU isolation invariant across all active instances:
    /// - every `pku_key` is in `1..=15` and disjoint from `free_pku_keys`,
    /// - no two distinct instances share `pku_key`, `process_id`, `pd_id`,
    ///   `js_heap_id`, or `origin`,
    /// - every active instance has `frame_count >= 1`.
    pub fn verify_isolation_invariant(&self) -> bool {
        if (self.free_pku_mask & !ALL_PKU_KEYS_MASK) != 0 {
            return false;
        }
        let mut seen_keys_mask = 0u16;
        let mut procs = [0u64; MAX_PKU_DOMAINS];
        let mut pds = [0u64; MAX_PKU_DOMAINS];
        let mut heaps = [0u64; MAX_PKU_DOMAINS];
        let mut active_slots = [0usize; MAX_PKU_DOMAINS];
        let mut count = 0usize;

        for slot in (PKU_KEY_MIN as usize)..=(PKU_KEY_MAX as usize) {
            let is_free = (self.free_pku_mask & (1u16 << slot)) != 0;
            match &self.slots[slot] {
                None => {
                    if !is_free {
                        return false;
                    }
                }
                Some(inst) => {
                    if is_free
                        || inst.pku_key as usize != slot
                        || inst.pku_key < PKU_KEY_MIN
                        || inst.pku_key > PKU_KEY_MAX
                        || inst.frame_count == 0
                    {
                        return false;
                    }
                    let bit = 1u16 << inst.pku_key;
                    if (seen_keys_mask & bit) != 0 {
                        return false;
                    }
                    seen_keys_mask |= bit;
                    for prev in 0..count {
                        if procs[prev] == inst.process_id.0
                            || pds[prev] == inst.pd_id.0
                            || heaps[prev] == inst.js_heap_id.0
                        {
                            return false;
                        }
                        if let Some(ref other) = self.slots[active_slots[prev]] {
                            if other.origin == inst.origin {
                                return false;
                            }
                        }
                    }
                    procs[count] = inst.process_id.0;
                    pds[count] = inst.pd_id.0;
                    heaps[count] = inst.js_heap_id.0;
                    active_slots[count] = slot;
                    count += 1;
                }
            }
        }

        (seen_keys_mask | self.free_pku_mask) == ALL_PKU_KEYS_MASK
            && (seen_keys_mask & self.free_pku_mask) == 0
            && count + self.free_pku_key_count() == MAX_PKU_DOMAINS
    }
}

// ============================================================================
// 2. Frame Tree, Sandbox Flags, X-Frame-Options & CSP frame-ancestors
// ============================================================================

/// HTML `<iframe sandbox="...">` permission bitflags.
///
/// When an iframe carries a `sandbox` attribute (`Some(flags)`), it is forced
/// into a unique opaque origin UNLESS [`SandboxFlags::ALLOW_SAME_ORIGIN`] is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SandboxFlags(u32);

impl SandboxFlags {
    /// Empty sandbox (`sandbox=""`): maximally restricted, unique opaque origin.
    pub const NONE: Self = Self(0);
    /// `allow-scripts`: permits script execution inside the sandboxed frame.
    pub const ALLOW_SCRIPTS: Self = Self(1 << 0);
    /// `allow-same-origin`: preserves the document's tuple origin instead of
    /// forcing a unique opaque origin.
    pub const ALLOW_SAME_ORIGIN: Self = Self(1 << 1);
    /// `allow-forms`: permits HTML form submission.
    pub const ALLOW_FORMS: Self = Self(1 << 2);
    /// `allow-popups`: permits opening auxiliary browsing contexts (`window.open`).
    pub const ALLOW_POPUPS: Self = Self(1 << 3);
    /// `allow-modals`: permits modal dialogs (`alert`, `confirm`, `prompt`).
    pub const ALLOW_MODALS: Self = Self(1 << 4);

    /// Returns an empty [`SandboxFlags`] bitmask.
    #[inline]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Constructs flags from raw bits (masking unknown bits).
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        let valid = Self::ALLOW_SCRIPTS.0
            | Self::ALLOW_SAME_ORIGIN.0
            | Self::ALLOW_FORMS.0
            | Self::ALLOW_POPUPS.0
            | Self::ALLOW_MODALS.0;
        Self(bits & valid)
    }

    /// Returns the raw bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the bitwise union of `self` and `other`.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Inserts `other` bits into `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Removes `other` bits from `self`.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Parses an HTML `sandbox` attribute value (ASCII whitespace-separated tokens).
    pub fn parse_attribute(attr: &str) -> Self {
        let mut flags = Self::NONE;
        for token in attr.split_ascii_whitespace() {
            if token.eq_ignore_ascii_case("allow-scripts") {
                flags.insert(Self::ALLOW_SCRIPTS);
            } else if token.eq_ignore_ascii_case("allow-same-origin") {
                flags.insert(Self::ALLOW_SAME_ORIGIN);
            } else if token.eq_ignore_ascii_case("allow-forms") {
                flags.insert(Self::ALLOW_FORMS);
            } else if token.eq_ignore_ascii_case("allow-popups") {
                flags.insert(Self::ALLOW_POPUPS);
            } else if token.eq_ignore_ascii_case("allow-modals") {
                flags.insert(Self::ALLOW_MODALS);
            }
        }
        flags
    }
}

/// Parsed `X-Frame-Options` response header policy (RFC 7034 / HTML Living Standard).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XFrameOptions {
    /// Header absent (no `X-Frame-Options` restriction).
    #[default]
    None,
    /// `X-Frame-Options: DENY` — never embeddable in any frame.
    Deny,
    /// `X-Frame-Options: SAMEORIGIN` — embeddable only if EVERY ancestor in
    /// the frame tree is same-origin with the target document.
    SameOrigin,
}

impl XFrameOptions {
    /// Parses an `X-Frame-Options` header value (`"DENY"` or `"SAMEORIGIN"`,
    /// case-insensitive).
    pub fn parse_header(value: &str) -> Option<Self> {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("deny") {
            Some(Self::Deny)
        } else if trimmed.eq_ignore_ascii_case("sameorigin") {
            Some(Self::SameOrigin)
        } else {
            None
        }
    }
}

/// A single source expression inside a CSP `frame-ancestors` directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameAncestorSource {
    /// `'none'` — forbids all framing.
    None,
    /// `'self'` — permits only ancestors whose active origin equals the target
    /// document's tuple origin.
    SelfOrigin,
    /// Exact tuple origin (e.g. `https://parent.example`).
    Origin(OriginTuple),
    /// Scheme-source (e.g. `https:` -> `"https"`).
    Scheme(String),
    /// `*` — permits any non-opaque tuple origin.
    Wildcard,
}

/// Parsed CSP `frame-ancestors` directive.
///
/// Per CSP Level 2 / 3, whenever `frame-ancestors` is present on a response,
/// it **overrides** `X-Frame-Options`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CspFrameAncestors {
    /// Allowed ancestor source expressions.
    pub sources: Vec<FrameAncestorSource>,
}

impl CspFrameAncestors {
    /// Creates `frame-ancestors 'none'`.
    pub fn none() -> Self {
        Self {
            sources: alloc::vec![FrameAncestorSource::None],
        }
    }

    /// Creates `frame-ancestors 'self'`.
    pub fn self_only() -> Self {
        Self {
            sources: alloc::vec![FrameAncestorSource::SelfOrigin],
        }
    }

    /// Creates `frame-ancestors <origin1> <origin2> ...`.
    pub fn allow_origins(origins: Vec<OriginTuple>) -> Self {
        Self {
            sources: origins
                .into_iter()
                .map(FrameAncestorSource::Origin)
                .collect(),
        }
    }

    /// Extracts and parses the `frame-ancestors` directive from a full
    /// `Content-Security-Policy` header string (semicolon-delimited directives).
    /// Returns `None` if no `frame-ancestors` directive is present.
    pub fn parse_csp(header: &str) -> Option<Self> {
        for directive in header.split(';') {
            let trimmed = directive.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_ascii_whitespace();
            let name = parts.next()?;
            if !name.eq_ignore_ascii_case("frame-ancestors") {
                continue;
            }

            let mut sources = Vec::new();
            for token in parts {
                if token.eq_ignore_ascii_case("'none'") {
                    sources.push(FrameAncestorSource::None);
                } else if token.eq_ignore_ascii_case("'self'") {
                    sources.push(FrameAncestorSource::SelfOrigin);
                } else if token == "*" {
                    sources.push(FrameAncestorSource::Wildcard);
                } else if let Some(scheme) = token.strip_suffix(':') {
                    if !scheme.is_empty()
                        && scheme
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
                    {
                        sources.push(FrameAncestorSource::Scheme(scheme.to_ascii_lowercase()));
                    }
                } else if let Some(origin) = OriginTuple::parse_url(token) {
                    sources.push(FrameAncestorSource::Origin(origin));
                }
            }
            return Some(Self { sources });
        }
        None
    }

    /// Evaluates whether a single `ancestor_origin` is permitted when embedding
    /// a document from `target_origin`.
    pub fn allows_ancestor(&self, ancestor_origin: &Origin, target_origin: &OriginTuple) -> bool {
        if self.sources.is_empty()
            || self
                .sources
                .iter()
                .any(|s| matches!(s, FrameAncestorSource::None))
        {
            return false;
        }

        // Opaque ancestor origins never satisfy 'self', exact origin, scheme, or wildcard.
        let ancestor_tuple = match ancestor_origin {
            Origin::Tuple(t) => t,
            Origin::Opaque(_) => return false,
        };

        self.sources.iter().any(|src| match src {
            FrameAncestorSource::None => false,
            FrameAncestorSource::SelfOrigin => ancestor_tuple.is_same_origin(target_origin),
            FrameAncestorSource::Origin(allowed) => ancestor_tuple.is_same_origin(allowed),
            FrameAncestorSource::Scheme(scheme) => ancestor_tuple.scheme == *scheme,
            FrameAncestorSource::Wildcard => true,
        })
    }
}

/// Embedding / framing policy headers delivered with a navigation response.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FrameNavigationPolicy {
    /// Optional `X-Frame-Options` policy (ignored if `csp_frame_ancestors` is `Some`).
    pub x_frame_options: XFrameOptions,
    /// Optional CSP `frame-ancestors` directive (takes precedence over `x_frame_options`).
    pub csp_frame_ancestors: Option<CspFrameAncestors>,
}

impl FrameNavigationPolicy {
    /// Unrestricted framing policy (no `X-Frame-Options`, no `frame-ancestors`).
    pub fn allow_all() -> Self {
        Self::default()
    }

    /// Policy with `X-Frame-Options` only.
    pub fn with_x_frame_options(xfo: XFrameOptions) -> Self {
        Self {
            x_frame_options: xfo,
            csp_frame_ancestors: None,
        }
    }

    /// Policy with CSP `frame-ancestors` only.
    pub fn with_csp(csp: CspFrameAncestors) -> Self {
        Self {
            x_frame_options: XFrameOptions::None,
            csp_frame_ancestors: Some(csp),
        }
    }
}

/// Unique identifier for a browsing context / frame in [`FrameTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameId(pub u64);

/// A single browsing context node in the [`FrameTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameNode {
    /// Stable ID of this frame.
    pub id: FrameId,
    /// Parent frame ID (`None` for the top-level root frame).
    pub parent: Option<FrameId>,
    /// Direct child `<iframe>` IDs in insertion order.
    pub children: Vec<FrameId>,
    /// Nesting depth (`0` for root, `parent.depth + 1` for children, `<= MAX_IFRAME_DEPTH`).
    pub depth: usize,
    /// Current committed URL string.
    pub url: String,
    /// URL's tuple origin before sandbox transformation.
    pub document_origin: OriginTuple,
    /// Effective active security origin (`Origin::Opaque` if sandboxed without
    /// `ALLOW_SAME_ORIGIN`).
    pub active_origin: Origin,
    /// [`SiteInstanceId`] owning this frame's PKU domain and JS heap.
    pub site_instance_id: SiteInstanceId,
    /// `Some(flags)` if this frame has a `sandbox` attribute; `None` if unsandboxed.
    pub sandbox: Option<SandboxFlags>,
    /// `true` when this frame runs out-of-process (different [`SiteInstance`]
    /// and PKU key) relative to its parent frame.
    pub is_oopif: bool,
    /// Monotonic counter incremented on every committed navigation.
    pub navigation_generation: u64,
    /// Queued `window.postMessage` deliveries awaiting consumption by this frame.
    pub inbox: VecDeque<DeliveredPostMessage>,
}

/// Errors returned by [`FrameTree`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    /// Referenced frame ID does not exist.
    FrameNotFound(FrameId),
    /// Attempted to nest an `<iframe>` deeper than [`MAX_IFRAME_DEPTH`].
    MaxDepthExceeded {
        /// Maximum permitted iframe nesting depth.
        max_depth: usize,
    },
    /// Navigation blocked by `X-Frame-Options` (`DENY` or `SAMEORIGIN` mismatch
    /// anywhere in the ancestor chain).
    BlockedByXFrameOptions {
        /// Policy that rejected the navigation.
        policy: XFrameOptions,
        /// Ancestor frame ID that violated the policy.
        violating_ancestor: FrameId,
    },
    /// Navigation blocked by CSP `frame-ancestors` anywhere in the ancestor chain.
    BlockedByCspFrameAncestors {
        /// Ancestor frame ID that violated `frame-ancestors`.
        violating_ancestor: FrameId,
    },
    /// Underlying PKU site isolation manager failed to allocate a domain.
    Isolation(SiteIsolationError),
    /// Attempted to remove the root top-level frame.
    CannotRemoveRoot,
}

impl From<SiteIsolationError> for FrameError {
    fn from(err: SiteIsolationError) -> Self {
        Self::Isolation(err)
    }
}

// ============================================================================
// 3. Cross-Frame `window.postMessage` Router
// ============================================================================

/// Target-origin filter for [`PostMessageEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetOrigin {
    /// Deliver ONLY if the recipient frame's current active origin equals this
    /// exact [`OriginTuple`] (never matches opaque origins).
    Exact(OriginTuple),
    /// Wildcard `"*"` — deliver regardless of recipient origin.
    Any,
}

/// Transferable object metadata attached to a cross-frame `postMessage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transferable {
    /// Transferred `MessagePort` channel endpoint.
    MessagePort {
        /// Unique port identifier.
        port_id: u64,
        /// Optional entangled peer port identifier.
        entangled_peer_id: Option<u64>,
    },
    /// Transferred `ArrayBuffer` backing-store descriptor.
    ArrayBuffer {
        /// Unique buffer identifier.
        buffer_id: u64,
        /// Byte length of the transferred buffer.
        byte_len: usize,
        /// PKU key currently owning the buffer (updated to recipient's PKU key on delivery).
        owner_pku_key: u8,
    },
}

impl Transferable {
    /// Returns the unique object ID used to detect duplicate transfers in one message.
    #[inline]
    pub const fn transfer_id(&self) -> u64 {
        match self {
            Self::MessagePort { port_id, .. } => *port_id,
            Self::ArrayBuffer { buffer_id, .. } => *buffer_id,
        }
    }
}

/// Outbound `window.postMessage` envelope submitted to [`FrameTree::post_message`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostMessageEnvelope {
    /// Sending frame ID.
    pub source_frame: FrameId,
    /// Recipient frame ID.
    pub target_frame: FrameId,
    /// Required recipient origin (`Exact` or `Any`).
    pub target_origin: TargetOrigin,
    /// Structured-clone serialized payload bytes.
    pub payload: Vec<u8>,
    /// Optional `MessagePort` / `ArrayBuffer` transferables.
    pub transfers: Vec<Transferable>,
}

/// Authoritatively routed `MessageEvent` delivered to a recipient frame's inbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveredPostMessage {
    /// Unique monotonic message ID assigned by the router.
    pub message_id: u64,
    /// Sending frame ID.
    pub source_frame: FrameId,
    /// Authoritative `source_frame.active_origin` stamped by the router.
    pub source_origin: Origin,
    /// Recipient frame ID.
    pub target_frame: FrameId,
    /// Structured-clone payload bytes.
    pub payload: Vec<u8>,
    /// Transferred objects (with `ArrayBuffer::owner_pku_key` reassigned to the
    /// recipient frame's PKU key).
    pub transfers: Vec<Transferable>,
}

/// Errors returned by [`FrameTree::post_message`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostMessageError {
    /// Sender frame does not exist.
    SourceFrameNotFound(FrameId),
    /// Recipient frame does not exist.
    TargetFrameNotFound(FrameId),
    /// Recipient frame's *current* active origin did not match `target_origin`.
    /// Message was dropped with zero credential leakage.
    OriginMismatch {
        /// Expected origin supplied by sender.
        expected: OriginTuple,
        /// Recipient frame's actual current active origin.
        actual: Origin,
    },
    /// Payload exceeded [`MAX_POST_MESSAGE_BYTES`].
    PayloadTooLarge {
        /// Actual payload size in bytes.
        size: usize,
        /// Maximum permitted size in bytes.
        max_size: usize,
    },
    /// Transfer list exceeded [`MAX_POST_MESSAGE_TRANSFERS`].
    TooManyTransfers {
        /// Actual transfer count.
        count: usize,
        /// Maximum permitted transfer count.
        max_transfers: usize,
    },
    /// The same transferable object ID appeared more than once in `transfers`.
    DuplicateTransferId(u64),
}

/// Telemetry counters for the `postMessage` router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PostMessageStats {
    /// Total messages successfully delivered.
    pub delivered: u64,
    /// Total messages dropped due to [`PostMessageError::OriginMismatch`].
    pub dropped_origin_mismatch: u64,
    /// Total transferable objects routed across frames.
    pub transfers_routed: u64,
}

/// Compact open-addressed O(1) map for `FrameId -> FrameNode` with backward-shift
/// deletion (zero tombstones, zero `unsafe`, `#![no_std]` + `alloc`).
#[derive(Debug, Clone)]
struct FrameMap {
    slots: Vec<Option<FrameNode>>,
    len: usize,
}

impl FrameMap {
    fn with_capacity_pow2(cap: usize) -> Self {
        let size = cap.max(16).next_power_of_two();
        let mut slots = Vec::with_capacity(size);
        slots.resize_with(size, || None);
        Self { slots, len: 0 }
    }

    #[inline]
    fn bucket(id: FrameId, mask: usize) -> usize {
        ((id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as usize & mask
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mut new_slots = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || None);
        let mask = new_cap - 1;
        for entry in self.slots.drain(..).flatten() {
            let mut idx = Self::bucket(entry.id, mask);
            while new_slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Some(entry);
        }
        self.slots = new_slots;
    }

    #[inline]
    fn get(&self, id: &FrameId) -> Option<&FrameNode> {
        let mask = self.slots.len() - 1;
        let mut idx = Self::bucket(*id, mask);
        loop {
            match &self.slots[idx] {
                Some(node) if node.id == *id => return Some(node),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn get_mut(&mut self, id: &FrameId) -> Option<&mut FrameNode> {
        let mask = self.slots.len() - 1;
        let mut idx = Self::bucket(*id, mask);
        loop {
            match &self.slots[idx] {
                Some(node) if node.id == *id => return self.slots[idx].as_mut(),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn insert(&mut self, id: FrameId, node: FrameNode) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::bucket(id, mask);
        loop {
            match &self.slots[idx] {
                Some(existing) if existing.id == id => {
                    self.slots[idx] = Some(node);
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.slots[idx] = Some(node);
                    self.len += 1;
                    return;
                }
            }
        }
    }

    fn remove(&mut self, id: &FrameId) -> Option<FrameNode> {
        let mask = self.slots.len() - 1;
        let mut idx = Self::bucket(*id, mask);
        loop {
            match &self.slots[idx] {
                Some(node) if node.id == *id => break,
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
        let removed = self.slots[idx].take();
        self.len -= 1;

        // Backward-shift deletion preserves probe invariants with zero tombstones.
        let mut hole = idx;
        let mut scan = (idx + 1) & mask;
        while let Some(ref node) = self.slots[scan] {
            let ideal = Self::bucket(node.id, mask);
            let dist_scan = scan.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_scan {
                self.slots.swap(hole, scan);
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        removed
    }
}

/// Manages the hierarchical frame tree, OOPIF site isolation, ancestor framing
/// policy enforcement, and cross-frame `postMessage` routing.
#[derive(Debug, Clone)]
pub struct FrameTree {
    isolation: SiteIsolationManager,
    frames: FrameMap,
    root_id: FrameId,
    next_frame_id: u64,
    next_message_id: u64,
    post_message_stats: PostMessageStats,
}

impl FrameTree {
    /// Creates a new [`FrameTree`] with a top-level root document at `root_url`
    /// and `root_origin`.
    pub fn new(root_url: &str, root_origin: OriginTuple) -> Result<Self, FrameError> {
        let mut isolation = SiteIsolationManager::new();
        let active_origin = Origin::Tuple(root_origin.clone());
        let site = isolation.acquire_site_instance(active_origin.clone())?;

        let root_id = FrameId(1);
        let root_node = FrameNode {
            id: root_id,
            parent: None,
            children: Vec::new(),
            depth: 0,
            url: root_url.to_string(),
            document_origin: root_origin,
            active_origin,
            site_instance_id: site.id,
            sandbox: None,
            is_oopif: false,
            navigation_generation: 1,
            inbox: VecDeque::new(),
        };

        let mut frames = FrameMap::with_capacity_pow2(16);
        frames.insert(root_id, root_node);

        Ok(Self {
            isolation,
            frames,
            root_id,
            next_frame_id: 2,
            next_message_id: 1,
            post_message_stats: PostMessageStats::default(),
        })
    }

    /// Returns the root top-level [`FrameId`].
    #[inline]
    pub const fn root_id(&self) -> FrameId {
        self.root_id
    }

    /// Returns the total number of frames currently in the tree.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Looks up a [`FrameNode`] by ID.
    #[inline]
    pub fn frame(&self, id: FrameId) -> Option<&FrameNode> {
        self.frames.get(&id)
    }

    /// Returns the [`SiteInstance`] currently hosting `frame_id`.
    #[inline]
    pub fn site_instance_for_frame(&self, frame_id: FrameId) -> Option<&SiteInstance> {
        let node = self.frames.get(&frame_id)?;
        self.isolation.get(node.site_instance_id)
    }

    /// Borrows the underlying [`SiteIsolationManager`].
    #[inline]
    pub fn isolation_manager(&self) -> &SiteIsolationManager {
        &self.isolation
    }

    /// Returns `postMessage` routing telemetry.
    #[inline]
    pub const fn post_message_stats(&self) -> PostMessageStats {
        self.post_message_stats
    }

    /// Returns the ancestor chain of `frame_id` ordered from immediate parent
    /// up to the root frame (excluding `frame_id` itself).
    pub fn ancestor_chain(&self, frame_id: FrameId) -> Vec<FrameId> {
        let mut chain = Vec::new();
        let mut cursor = self.frames.get(&frame_id).and_then(|n| n.parent);
        // Guard against any hypothetical cycle with frame_count bound.
        let max_steps = self.frames.len();
        while let Some(pid) = cursor {
            if chain.len() >= max_steps {
                break;
            }
            chain.push(pid);
            cursor = self.frames.get(&pid).and_then(|n| n.parent);
        }
        chain
    }

    /// Zero-allocation ancestor framing policy validator walking directly from
    /// `first_ancestor` up to the root frame.
    fn check_ancestor_policy_from(
        &self,
        first_ancestor: Option<FrameId>,
        target_origin: &OriginTuple,
        policy: &FrameNavigationPolicy,
    ) -> Result<(), FrameError> {
        let Some(start_id) = first_ancestor else {
            return Ok(());
        };

        // Per CSP Level 2/3, `frame-ancestors` overrides `X-Frame-Options`.
        if let Some(ref csp) = policy.csp_frame_ancestors {
            let max_steps = self.frames.len();
            let mut steps = 0usize;
            let mut cursor = Some(start_id);
            while let Some(anc_id) = cursor {
                if steps >= max_steps {
                    break;
                }
                let anc = self
                    .frames
                    .get(&anc_id)
                    .ok_or(FrameError::FrameNotFound(anc_id))?;
                if !csp.allows_ancestor(&anc.active_origin, target_origin) {
                    return Err(FrameError::BlockedByCspFrameAncestors {
                        violating_ancestor: anc_id,
                    });
                }
                cursor = anc.parent;
                steps += 1;
            }
            return Ok(());
        }

        match policy.x_frame_options {
            XFrameOptions::None => Ok(()),
            XFrameOptions::Deny => Err(FrameError::BlockedByXFrameOptions {
                policy: XFrameOptions::Deny,
                violating_ancestor: start_id,
            }),
            XFrameOptions::SameOrigin => {
                let max_steps = self.frames.len();
                let mut steps = 0usize;
                let mut cursor = Some(start_id);
                while let Some(anc_id) = cursor {
                    if steps >= max_steps {
                        break;
                    }
                    let anc = self
                        .frames
                        .get(&anc_id)
                        .ok_or(FrameError::FrameNotFound(anc_id))?;
                    let same = match &anc.active_origin {
                        Origin::Tuple(t) => t.is_same_origin(target_origin),
                        Origin::Opaque(_) => false,
                    };
                    if !same {
                        return Err(FrameError::BlockedByXFrameOptions {
                            policy: XFrameOptions::SameOrigin,
                            violating_ancestor: anc_id,
                        });
                    }
                    cursor = anc.parent;
                    steps += 1;
                }
                Ok(())
            }
        }
    }

    /// Computes the effective [`Origin`] for a frame with `document_origin` and
    /// optional `sandbox` attribute.
    fn compute_effective_origin(
        &mut self,
        document_origin: &OriginTuple,
        sandbox: Option<SandboxFlags>,
    ) -> Origin {
        match sandbox {
            Some(flags) if !flags.contains(SandboxFlags::ALLOW_SAME_ORIGIN) => {
                self.isolation.mint_opaque_origin()
            }
            _ => Origin::Tuple(document_origin.clone()),
        }
    }

    /// Creates and commits a child `<iframe>` beneath `parent_id`.
    ///
    /// Enforces:
    /// 1. `parent.depth + 1 <= MAX_IFRAME_DEPTH`
    /// 2. `X-Frame-Options` / CSP `frame-ancestors` across the full ancestor chain
    /// 3. Sandbox opaque-origin isolation when `sandbox` is `Some` without `ALLOW_SAME_ORIGIN`
    /// 4. Strict PKU `SiteInstance` isolation for cross-origin or opaque frames
    pub fn create_iframe(
        &mut self,
        parent_id: FrameId,
        url: &str,
        target_origin: OriginTuple,
        sandbox: Option<SandboxFlags>,
        policy: &FrameNavigationPolicy,
    ) -> Result<FrameId, FrameError> {
        let (parent_depth, parent_site_id) = {
            let parent = self
                .frames
                .get(&parent_id)
                .ok_or(FrameError::FrameNotFound(parent_id))?;
            (parent.depth, parent.site_instance_id)
        };

        let child_depth = parent_depth + 1;
        if child_depth > MAX_IFRAME_DEPTH {
            return Err(FrameError::MaxDepthExceeded {
                max_depth: MAX_IFRAME_DEPTH,
            });
        }

        self.check_ancestor_policy_from(Some(parent_id), &target_origin, policy)?;

        let active_origin = self.compute_effective_origin(&target_origin, sandbox);
        let site = self.isolation.acquire_site_instance(active_origin.clone())?;
        let is_oopif = site.id != parent_site_id;

        let child_id = FrameId(self.next_frame_id);
        self.next_frame_id += 1;

        let node = FrameNode {
            id: child_id,
            parent: Some(parent_id),
            children: Vec::new(),
            depth: child_depth,
            url: url.to_string(),
            document_origin: target_origin,
            active_origin,
            site_instance_id: site.id,
            sandbox,
            is_oopif,
            navigation_generation: 1,
            inbox: VecDeque::new(),
        };

        self.frames.insert(child_id, node);
        if let Some(parent) = self.frames.get_mut(&parent_id) {
            parent.children.push(child_id);
        }

        Ok(child_id)
    }

    /// Navigates an existing frame to `new_url` / `new_origin`, enforcing
    /// framing policies across all ancestors and swapping [`SiteInstance`] /
    /// PKU key on cross-origin or opaque-sandbox navigation.
    pub fn navigate_frame(
        &mut self,
        frame_id: FrameId,
        new_url: &str,
        new_origin: OriginTuple,
        policy: &FrameNavigationPolicy,
    ) -> Result<SiteInstance, FrameError> {
        let (parent_id, old_site_id, sandbox, has_children) = {
            let node = self
                .frames
                .get(&frame_id)
                .ok_or(FrameError::FrameNotFound(frame_id))?;
            (
                node.parent,
                node.site_instance_id,
                node.sandbox,
                !node.children.is_empty(),
            )
        };

        self.check_ancestor_policy_from(parent_id, &new_origin, policy)?;

        let new_active_origin = self.compute_effective_origin(&new_origin, sandbox);

        // Acquire the new SiteInstance. If all 15 PKU keys are busy AND this
        // frame was the sole occupant of its old SiteInstance, release the old
        // SiteInstance first so same-tab navigation can reuse a freed PKU key.
        let new_site = match self
            .isolation
            .acquire_site_instance(new_active_origin.clone())
        {
            Ok(site) => {
                self.isolation.release_site_instance(old_site_id);
                site
            }
            Err(SiteIsolationError::PkuKeysExhausted) => {
                let sole_occupant = self
                    .isolation
                    .get(old_site_id)
                    .map(|s| s.frame_count == 1)
                    .unwrap_or(false);
                if sole_occupant {
                    self.isolation.release_site_instance(old_site_id);
                    self.isolation
                        .acquire_site_instance(new_active_origin.clone())?
                } else {
                    return Err(FrameError::Isolation(SiteIsolationError::PkuKeysExhausted));
                }
            }
        };

        let parent_site_id =
            parent_id.and_then(|pid| self.frames.get(&pid).map(|p| p.site_instance_id));

        let children_to_update = if let Some(node) = self.frames.get_mut(&frame_id) {
            node.url.clear();
            node.url.push_str(new_url);
            node.document_origin = new_origin;
            node.active_origin = new_active_origin;
            node.site_instance_id = new_site.id;
            node.is_oopif = parent_site_id
                .map(|psid| psid != new_site.id)
                .unwrap_or(false);
            node.navigation_generation += 1;
            if has_children && new_site.id != old_site_id {
                Some(node.children.clone())
            } else {
                None
            }
        } else {
            None
        };

        // Recompute `is_oopif` for direct children only when parent's SiteInstance actually changed.
        if let Some(children_ids) = children_to_update {
            for child_id in children_ids {
                if let Some(child) = self.frames.get_mut(&child_id) {
                    child.is_oopif = child.site_instance_id != new_site.id;
                }
            }
        }

        Ok(new_site)
    }

    /// Removes `frame_id` and its entire descendant subtree, releasing all
    /// associated [`SiteInstance`] references and reclaiming unused PKU keys.
    /// Returns the total number of frames removed.
    pub fn remove_frame(&mut self, frame_id: FrameId) -> Result<usize, FrameError> {
        if frame_id == self.root_id {
            return Err(FrameError::CannotRemoveRoot);
        }
        let parent_id = self
            .frames
            .get(&frame_id)
            .ok_or(FrameError::FrameNotFound(frame_id))?
            .parent;

        // Detach from parent's child list.
        if let Some(pid) = parent_id {
            if let Some(parent) = self.frames.get_mut(&pid) {
                parent.children.retain(|&c| c != frame_id);
            }
        }

        // BFS/stack traversal to remove frame and all descendants.
        let mut stack = alloc::vec![frame_id];
        let mut removed_count = 0;
        while let Some(curr) = stack.pop() {
            if let Some(node) = self.frames.remove(&curr) {
                removed_count += 1;
                self.isolation.release_site_instance(node.site_instance_id);
                for child in node.children {
                    stack.push(child);
                }
            }
        }
        Ok(removed_count)
    }

    /// Routes a cross-frame `window.postMessage` from `source_frame` to
    /// `target_frame`.
    ///
    /// Security guarantees:
    /// - Validates `target_origin` against the recipient frame's **current**
    ///   `active_origin` (if the recipient navigated to another origin or is
    ///   opaque-sandboxed, `TargetOrigin::Exact` is dropped with
    ///   [`PostMessageError::OriginMismatch`]).
    /// - Authoritatively stamps `source_origin` from `source_frame.active_origin`.
    /// - Rejects duplicate transfer IDs and re-tags transferred `ArrayBuffer`
    ///   descriptors to the recipient's PKU key.
    pub fn post_message(&mut self, mut envelope: PostMessageEnvelope) -> Result<u64, PostMessageError> {
        if envelope.payload.len() > MAX_POST_MESSAGE_BYTES {
            return Err(PostMessageError::PayloadTooLarge {
                size: envelope.payload.len(),
                max_size: MAX_POST_MESSAGE_BYTES,
            });
        }
        if envelope.transfers.len() > MAX_POST_MESSAGE_TRANSFERS {
            return Err(PostMessageError::TooManyTransfers {
                count: envelope.transfers.len(),
                max_transfers: MAX_POST_MESSAGE_TRANSFERS,
            });
        }

        // Stack-only duplicate transfer ID check (N <= 64): zero heap allocation,
        // preserving exact first-duplicate reporting order.
        if envelope.transfers.len() > 1 {
            let mut seen = [0u64; MAX_POST_MESSAGE_TRANSFERS];
            for (i, t) in envelope.transfers.iter().enumerate() {
                let tid = t.transfer_id();
                if seen[..i].contains(&tid) {
                    return Err(PostMessageError::DuplicateTransferId(tid));
                }
                seen[i] = tid;
            }
        }

        // Verify source and target existence and check targetOrigin BEFORE cloning any origins.
        let source_exists = self.frames.get(&envelope.source_frame).is_some();
        if !source_exists {
            return Err(PostMessageError::SourceFrameNotFound(envelope.source_frame));
        }

        let target_site_id = {
            let target = self
                .frames
                .get(&envelope.target_frame)
                .ok_or(PostMessageError::TargetFrameNotFound(envelope.target_frame))?;

            if let TargetOrigin::Exact(ref expected) = envelope.target_origin {
                let matched = match &target.active_origin {
                    Origin::Tuple(actual_tuple) => actual_tuple.is_same_origin(expected),
                    Origin::Opaque(_) => false,
                };
                if !matched {
                    let actual = target.active_origin.clone();
                    self.post_message_stats.dropped_origin_mismatch += 1;
                    return Err(PostMessageError::OriginMismatch {
                        expected: expected.clone(),
                        actual,
                    });
                }
            }
            target.site_instance_id
        };

        let source_origin = self
            .frames
            .get(&envelope.source_frame)
            .expect("source verified")
            .active_origin
            .clone();

        let target_pku_key = self
            .isolation
            .get(target_site_id)
            .map(|s| s.pku_key)
            .unwrap_or(0);

        // Update transferred ArrayBuffer ownership in-place without reallocating `transfers`.
        let transfer_count = envelope.transfers.len() as u64;
        for t in &mut envelope.transfers {
            if let Transferable::ArrayBuffer { owner_pku_key, .. } = t {
                *owner_pku_key = target_pku_key;
            }
        }

        let message_id = self.next_message_id;
        self.next_message_id += 1;

        let delivered = DeliveredPostMessage {
            message_id,
            source_frame: envelope.source_frame,
            source_origin,
            target_frame: envelope.target_frame,
            payload: envelope.payload,
            transfers: envelope.transfers,
        };

        if let Some(target) = self.frames.get_mut(&envelope.target_frame) {
            target.inbox.push_back(delivered);
        }

        self.post_message_stats.delivered += 1;
        self.post_message_stats.transfers_routed += transfer_count;
        Ok(message_id)
    }

    /// Drains all delivered `postMessage` items from `frame_id`'s inbox.
    pub fn drain_inbox(&mut self, frame_id: FrameId) -> Vec<DeliveredPostMessage> {
        match self.frames.get_mut(&frame_id) {
            Some(node) => node.inbox.drain(..).collect(),
            None => Vec::new(),
        }
    }

    /// Peeks at `frame_id`'s pending `postMessage` inbox without draining it.
    pub fn peek_inbox(&self, frame_id: FrameId) -> Option<&VecDeque<DeliveredPostMessage>> {
        self.frames.get(&frame_id).map(|n| &n.inbox)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    fn origin_a() -> OriginTuple {
        OriginTuple::new("https", "bank.example", 443)
    }

    fn origin_b() -> OriginTuple {
        OriginTuple::new("https", "ads.tracker.example", 443)
    }

    fn origin_c() -> OriginTuple {
        OriginTuple::new("https", "payments.partner.example", 443)
    }

    #[test]
    fn test_cross_origin_iframe_gets_distinct_pku_key_and_site_instance() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();
        let child = tree
            .create_iframe(root, "https://ads.tracker.example/banner", origin_b(), None, &allow)
            .unwrap();

        let root_site = tree.site_instance_for_frame(root).unwrap().clone();
        let child_site = tree.site_instance_for_frame(child).unwrap().clone();

        assert_ne!(root_site.id, child_site.id);
        assert_ne!(root_site.pku_key, child_site.pku_key);
        assert_ne!(root_site.process_id, child_site.process_id);
        assert_ne!(root_site.pd_id, child_site.pd_id);
        assert_ne!(root_site.js_heap_id, child_site.js_heap_id);
        assert!((PKU_KEY_MIN..=PKU_KEY_MAX).contains(&root_site.pku_key));
        assert!((PKU_KEY_MIN..=PKU_KEY_MAX).contains(&child_site.pku_key));
        assert!(!tree.isolation_manager().shares_pku_key(root_site.id, child_site.id));
        assert!(tree.frame(child).unwrap().is_oopif);

        // Verify hardware PKRU masks mutually deny access to each other's key.
        let root_mask = root_site.pkru_mask();
        let child_mask = child_site.pkru_mask();
        assert_eq!(pkru_key_perm(root_mask, 0), PKRU_READ_ONLY);
        assert_eq!(pkru_key_perm(root_mask, root_site.pku_key), PKRU_READ_WRITE);
        assert_eq!(pkru_key_perm(root_mask, child_site.pku_key), PKRU_DENY_ALL);
        assert_eq!(pkru_key_perm(child_mask, child_site.pku_key), PKRU_READ_WRITE);
        assert_eq!(pkru_key_perm(child_mask, root_site.pku_key), PKRU_DENY_ALL);
        assert!(tree.isolation_manager().verify_isolation_invariant());
    }

    #[test]
    fn test_same_origin_iframe_shares_cluster_unless_sandboxed_without_allow_same_origin() {
        let mut tree = FrameTree::new("https://bank.example/app", origin_a()).unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();

        // 1. Unsandboxed same-origin iframe shares SiteInstance & PKU key.
        let same_plain = tree
            .create_iframe(root, "https://bank.example/widget", origin_a(), None, &allow)
            .unwrap();
        // 2. Sandboxed WITH allow-same-origin also shares SiteInstance & PKU key.
        let same_sandbox_allowed = tree
            .create_iframe(
                root,
                "https://bank.example/sandbox-ok",
                origin_a(),
                Some(SandboxFlags::ALLOW_SCRIPTS.union(SandboxFlags::ALLOW_SAME_ORIGIN)),
                &allow,
            )
            .unwrap();
        // 3. Sandboxed WITHOUT allow-same-origin gets a unique opaque origin & distinct PKU key!
        let sandbox_opaque_1 = tree
            .create_iframe(
                root,
                "https://bank.example/untrusted-preview",
                origin_a(),
                Some(SandboxFlags::ALLOW_SCRIPTS),
                &allow,
            )
            .unwrap();
        // 4. Second sandboxed iframe with same URL gets a DIFFERENT opaque origin & PKU key!
        let sandbox_opaque_2 = tree
            .create_iframe(
                root,
                "https://bank.example/untrusted-preview",
                origin_a(),
                Some(SandboxFlags::parse_attribute("allow-scripts allow-forms")),
                &allow,
            )
            .unwrap();

        let root_site = tree.site_instance_for_frame(root).unwrap();
        let plain_site = tree.site_instance_for_frame(same_plain).unwrap();
        let allowed_site = tree.site_instance_for_frame(same_sandbox_allowed).unwrap();
        let opaque_site_1 = tree.site_instance_for_frame(sandbox_opaque_1).unwrap();
        let opaque_site_2 = tree.site_instance_for_frame(sandbox_opaque_2).unwrap();

        assert_eq!(root_site.id, plain_site.id);
        assert_eq!(root_site.pku_key, plain_site.pku_key);
        assert!(!tree.frame(same_plain).unwrap().is_oopif);
        assert_eq!(root_site.id, allowed_site.id);
        assert_eq!(root_site.pku_key, allowed_site.pku_key);
        assert!(!tree.frame(same_sandbox_allowed).unwrap().is_oopif);
        assert_eq!(root_site.frame_count, 3);

        assert!(tree.frame(sandbox_opaque_1).unwrap().active_origin.is_opaque());
        assert!(tree.frame(sandbox_opaque_2).unwrap().active_origin.is_opaque());
        assert_ne!(
            tree.frame(sandbox_opaque_1).unwrap().active_origin,
            tree.frame(sandbox_opaque_2).unwrap().active_origin
        );
        assert_ne!(root_site.pku_key, opaque_site_1.pku_key);
        assert_ne!(root_site.pku_key, opaque_site_2.pku_key);
        assert_ne!(opaque_site_1.pku_key, opaque_site_2.pku_key);
        assert!(tree.frame(sandbox_opaque_1).unwrap().is_oopif);
        assert!(tree.frame(sandbox_opaque_2).unwrap().is_oopif);
        assert!(tree.isolation_manager().verify_isolation_invariant());
    }

    #[test]
    fn test_x_frame_options_deny_blocks_same_and_cross_origin() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let deny = FrameNavigationPolicy::with_x_frame_options(XFrameOptions::Deny);
        let expected = FrameError::BlockedByXFrameOptions {
            policy: XFrameOptions::Deny,
            violating_ancestor: root,
        };

        assert_eq!(
            tree.create_iframe(root, "https://bank.example/login", origin_a(), None, &deny),
            Err(expected.clone())
        );
        assert_eq!(
            tree.create_iframe(root, "https://ads.tracker.example/f", origin_b(), None, &deny),
            Err(expected)
        );
        assert_eq!(tree.frame_count(), 1);
    }

    #[test]
    fn test_x_frame_options_sameorigin_blocks_nested_a_b_a_clickjacking() {
        // Classic A -> B -> A double-framing clickjacking defense:
        // Root is A, child is B, B tries to frame A with X-Frame-Options: SAMEORIGIN.
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root_a = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();
        let same_org = FrameNavigationPolicy::with_x_frame_options(XFrameOptions::SameOrigin);

        let child_b = tree
            .create_iframe(root_a, "https://ads.tracker.example/evil", origin_b(), None, &allow)
            .unwrap();
        assert_eq!(
            tree.create_iframe(child_b, "https://bank.example/transfer", origin_a(), None, &same_org),
            Err(FrameError::BlockedByXFrameOptions {
                policy: XFrameOptions::SameOrigin,
                violating_ancestor: child_b,
            })
        );

        // B -> A -> A: middle matches A, but root B != A -> MUST still be blocked!
        let mut tree2 = FrameTree::new("https://ads.tracker.example/", origin_b()).unwrap();
        let root_b = tree2.root_id();
        let mid_a = tree2
            .create_iframe(root_b, "https://bank.example/embed", origin_a(), None, &allow)
            .unwrap();
        assert_eq!(
            tree2.create_iframe(mid_a, "https://bank.example/transfer", origin_a(), None, &same_org),
            Err(FrameError::BlockedByXFrameOptions {
                policy: XFrameOptions::SameOrigin,
                violating_ancestor: root_b,
            })
        );

        // A -> A -> A with SAMEORIGIN succeeds because every ancestor is A.
        let mid_ok = tree
            .create_iframe(root_a, "https://bank.example/step1", origin_a(), None, &same_org)
            .unwrap();
        let leaf_ok = tree
            .create_iframe(mid_ok, "https://bank.example/step2", origin_a(), None, &same_org)
            .unwrap();
        assert_eq!(tree.frame(leaf_ok).unwrap().depth, 2);
    }

    #[test]
    fn test_csp_frame_ancestors_overrides_x_frame_options() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();

        // Both X-Frame-Options: DENY and CSP `frame-ancestors https://bank.example`
        // are present. Per CSP Level 2/3, frame-ancestors overrides XFO -> ALLOWED!
        let csp = CspFrameAncestors::parse_csp(
            "default-src 'self'; frame-ancestors https://bank.example https://payments.partner.example",
        )
        .unwrap();
        let policy_allow = FrameNavigationPolicy {
            x_frame_options: XFrameOptions::Deny,
            csp_frame_ancestors: Some(csp),
        };
        let allowed = tree
            .create_iframe(root, "https://payments.partner.example/pay", origin_c(), None, &policy_allow)
            .unwrap();
        assert!(tree.frame(allowed).unwrap().is_oopif);

        // CSP `frame-ancestors 'none'` blocks even when X-Frame-Options is absent.
        let policy_none = FrameNavigationPolicy::with_csp(CspFrameAncestors::none());
        assert_eq!(
            tree.create_iframe(root, "https://bank.example/secret", origin_a(), None, &policy_none),
            Err(FrameError::BlockedByCspFrameAncestors { violating_ancestor: root })
        );

        // Nested A -> B -> C with `frame-ancestors https://bank.example` is blocked by B.
        let child_b = tree
            .create_iframe(root, "https://ads.tracker.example/", origin_b(), None, &allow)
            .unwrap();
        assert_eq!(
            tree.create_iframe(child_b, "https://payments.partner.example/pay", origin_c(), None, &policy_allow),
            Err(FrameError::BlockedByCspFrameAncestors { violating_ancestor: child_b })
        );
    }

    #[test]
    fn test_post_message_exact_origin_delivery_and_mismatch_drop_after_navigation() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();
        let iframe = tree
            .create_iframe(root, "https://payments.partner.example/pay", origin_c(), None, &allow)
            .unwrap();

        let root_pku = tree.site_instance_for_frame(root).unwrap().pku_key;
        let iframe_pku = tree.site_instance_for_frame(iframe).unwrap().pku_key;

        // 1. Exact origin matches -> delivered with authoritative source_origin & transferred PKU key.
        let msg_id = tree
            .post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: iframe,
                target_origin: TargetOrigin::Exact(origin_c()),
                payload: b"oauth_token=secret123".to_vec(),
                transfers: vec![
                    Transferable::MessagePort { port_id: 42, entangled_peer_id: Some(43) },
                    Transferable::ArrayBuffer { buffer_id: 99, byte_len: 4096, owner_pku_key: root_pku },
                ],
            })
            .unwrap();
        assert_eq!(msg_id, 1);

        let delivered = tree.drain_inbox(iframe);
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].source_origin, Origin::Tuple(origin_a()));
        assert_eq!(delivered[0].payload, b"oauth_token=secret123");
        assert_eq!(
            delivered[0].transfers[1],
            Transferable::ArrayBuffer { buffer_id: 99, byte_len: 4096, owner_pku_key: iframe_pku }
        );

        // 2. Recipient navigates to untrusted origin B!
        let new_site = tree
            .navigate_frame(iframe, "https://ads.tracker.example/phish", origin_b(), &allow)
            .unwrap();
        assert_ne!(new_site.pku_key, iframe_pku);
        assert_ne!(new_site.pku_key, root_pku);

        // 3. Sender still targets origin C -> dropped with OriginMismatch (zero credential leak!).
        let err = tree
            .post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: iframe,
                target_origin: TargetOrigin::Exact(origin_c()),
                payload: b"top_secret_credentials".to_vec(),
                transfers: Vec::new(),
            })
            .unwrap_err();
        assert_eq!(
            err,
            PostMessageError::OriginMismatch { expected: origin_c(), actual: Origin::Tuple(origin_b()) }
        );
        assert!(tree.drain_inbox(iframe).is_empty());
        assert_eq!(tree.post_message_stats().delivered, 1);
        assert_eq!(tree.post_message_stats().dropped_origin_mismatch, 1);
        assert_eq!(tree.post_message_stats().transfers_routed, 2);
    }

    #[test]
    fn test_post_message_wildcard_and_opaque_sandbox_rejection() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let sandboxed = tree
            .create_iframe(
                root,
                "https://bank.example/sandboxed",
                origin_a(),
                Some(SandboxFlags::ALLOW_SCRIPTS),
                &FrameNavigationPolicy::allow_all(),
            )
            .unwrap();

        let err = tree
            .post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: sandboxed,
                target_origin: TargetOrigin::Exact(origin_a()),
                payload: b"private".to_vec(),
                transfers: Vec::new(),
            })
            .unwrap_err();
        assert!(matches!(err, PostMessageError::OriginMismatch { actual: Origin::Opaque(_), .. }));

        let id = tree
            .post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: sandboxed,
                target_origin: TargetOrigin::Any,
                payload: b"public_broadcast".to_vec(),
                transfers: Vec::new(),
            })
            .unwrap();
        assert_eq!(id, 1);
        assert_eq!(tree.drain_inbox(sandboxed)[0].payload, b"public_broadcast");
    }

    #[test]
    fn test_max_iframe_depth_cap_enforced() {
        let mut tree = FrameTree::new("https://bank.example/d0", origin_a()).unwrap();
        let allow = FrameNavigationPolicy::allow_all();
        let mut current = tree.root_id();

        for depth in 1..=MAX_IFRAME_DEPTH {
            let url = format!("https://bank.example/d{}", depth);
            current = tree.create_iframe(current, &url, origin_a(), None, &allow).unwrap();
            assert_eq!(tree.frame(current).unwrap().depth, depth);
        }

        assert_eq!(
            tree.create_iframe(current, "https://bank.example/d17", origin_a(), None, &allow),
            Err(FrameError::MaxDepthExceeded { max_depth: MAX_IFRAME_DEPTH })
        );
        assert_eq!(tree.frame_count(), MAX_IFRAME_DEPTH + 1);
    }

    #[test]
    fn test_pku_key_exhaustion_and_reclamation_on_frame_removal() {
        let mut tree = FrameTree::new(
            "https://origin0.example/",
            OriginTuple::new("https", "origin0.example", 443),
        )
        .unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();

        let mut children = Vec::new();
        for i in 1..MAX_PKU_DOMAINS {
            let host = format!("origin{}.example", i);
            let url = format!("https://{}/", host);
            let c = tree
                .create_iframe(root, &url, OriginTuple::new("https", &host, 443), None, &allow)
                .unwrap();
            children.push(c);
        }
        assert_eq!(tree.isolation_manager().active_instance_count(), MAX_PKU_DOMAINS);
        assert_eq!(tree.isolation_manager().free_pku_key_count(), 0);
        assert!(tree.isolation_manager().verify_isolation_invariant());

        // 16th distinct origin MUST fail rather than aliasing a PKU key!
        assert_eq!(
            tree.create_iframe(
                root,
                "https://origin15.example/",
                OriginTuple::new("https", "origin15.example", 443),
                None,
                &allow,
            ),
            Err(FrameError::Isolation(SiteIsolationError::PkuKeysExhausted))
        );

        let removed_pku = tree.site_instance_for_frame(children[0]).unwrap().pku_key;
        assert_eq!(tree.remove_frame(children[0]).unwrap(), 1);
        assert_eq!(tree.isolation_manager().free_pku_key_count(), 1);

        let new_child = tree
            .create_iframe(
                root,
                "https://origin15.example/",
                OriginTuple::new("https", "origin15.example", 443),
                None,
                &allow,
            )
            .unwrap();
        assert_eq!(tree.site_instance_for_frame(new_child).unwrap().pku_key, removed_pku);
        assert!(tree.isolation_manager().verify_isolation_invariant());
    }

    #[test]
    fn test_origin_tuple_parsing_normalization_and_serialization() {
        let a = OriginTuple::parse_url("HTTPS://Example.COM:443/a/b?x=1#h").unwrap();
        let b = OriginTuple::parse_url("https://example.com/other").unwrap();
        let c = OriginTuple::parse_url("https://example.com:8443/").unwrap();
        let ipv6 = OriginTuple::parse_url("http://[::1]:8080/api").unwrap();

        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.serialize(), "https://example.com");
        assert_eq!(c.serialize(), "https://example.com:8443");
        assert_eq!(ipv6.host, "[::1]");
        assert_eq!(ipv6.port, 8080);
        assert_eq!(ipv6.serialize(), "http://[::1]:8080");
        assert!(OriginTuple::parse_url("not-a-url").is_none());
    }

    #[test]
    fn test_post_message_rejects_duplicate_transfers_and_oversized_payload() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();

        assert_eq!(
            tree.post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: root,
                target_origin: TargetOrigin::Any,
                payload: b"hi".to_vec(),
                transfers: vec![
                    Transferable::MessagePort { port_id: 7, entangled_peer_id: None },
                    Transferable::ArrayBuffer { buffer_id: 7, byte_len: 16, owner_pku_key: 1 },
                ],
            }),
            Err(PostMessageError::DuplicateTransferId(7))
        );

        assert_eq!(
            tree.post_message(PostMessageEnvelope {
                source_frame: root,
                target_frame: root,
                target_origin: TargetOrigin::Any,
                payload: vec![0u8; MAX_POST_MESSAGE_BYTES + 1],
                transfers: Vec::new(),
            }),
            Err(PostMessageError::PayloadTooLarge {
                size: MAX_POST_MESSAGE_BYTES + 1,
                max_size: MAX_POST_MESSAGE_BYTES,
            })
        );
    }

    #[test]
    fn test_subtree_removal_and_opaque_ancestor_blocks_sameorigin() {
        let mut tree = FrameTree::new("https://bank.example/", origin_a()).unwrap();
        let root = tree.root_id();
        let allow = FrameNavigationPolicy::allow_all();

        let opaque_parent = tree
            .create_iframe(
                root,
                "https://bank.example/sandbox",
                origin_a(),
                Some(SandboxFlags::ALLOW_SCRIPTS),
                &allow,
            )
            .unwrap();

        assert_eq!(
            tree.create_iframe(
                opaque_parent,
                "https://bank.example/inner",
                origin_a(),
                None,
                &FrameNavigationPolicy::with_x_frame_options(XFrameOptions::SameOrigin),
            ),
            Err(FrameError::BlockedByXFrameOptions {
                policy: XFrameOptions::SameOrigin,
                violating_ancestor: opaque_parent,
            })
        );

        let _nested = tree
            .create_iframe(opaque_parent, "https://ads.tracker.example/sub", origin_b(), None, &allow)
            .unwrap();
        assert_eq!(tree.frame_count(), 3);
        assert_eq!(tree.isolation_manager().active_instance_count(), 3);
        assert_eq!(tree.remove_frame(root), Err(FrameError::CannotRemoveRoot));
        assert_eq!(tree.remove_frame(opaque_parent).unwrap(), 2);
        assert_eq!(tree.frame_count(), 1);
        assert_eq!(tree.isolation_manager().active_instance_count(), 1);
        assert!(tree.isolation_manager().verify_isolation_invariant());
    }
}
