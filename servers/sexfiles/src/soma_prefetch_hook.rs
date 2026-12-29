// SPDX-License-Identifier: GPL-3.0-only
//! Bet O1 Live OS Wiring: 4 KiB zero-LLM Markov prefetch oracle and fail-closed
//! tri-state advisory hook for `sexfiles`.
//!
//! Derived from:
//! - `crates/soma-prefetch/src/lib.rs` (`Apache-2.0 OR MIT`): exact 4,096 B
//!   `PrefetchOracle4K` with 2-choice Markov buckets, hysteresis decay,
//!   deterministic little-endian persistence, and adaptive waste throttle.
//! - `servers/sexacpi/src/soma_hook.rs` (`GPL-3.0-only`): fail-closed tri-state
//!   `AdvisoryMode` / `AdvisorySwitch` (`Off = 0`, `Shadow = 1`, `On = 2`).
//!
//! Properties:
//! - Zero external dependencies, `#![forbid(unsafe_code)]`, zero heap, zero float.
//! - Exact 4,096-byte oracle footprint (compile-time asserted).
//! - Default-`Off` single-atomic-load fast path.
//! - Invalid mode bytes always fail closed to [`AdvisoryMode::Off`].
//! - Transitioning into [`AdvisoryMode::Off`] resets oracle and pending state.

#![forbid(unsafe_code)]

use core::fmt;
use core::sync::atomic::{AtomicU8, Ordering};

/// Filesystem block size (4 KiB), matching `held_window::BLOCK_BYTES`.
pub const BLOCK_BYTES: u64 = 4096;

/// Exact serialized and in-memory size of [`PrefetchOracle4K`].
pub const ORACLE_SIZE_BYTES: usize = 4096;

/// Magic header bytes (`"SP4K"`).
pub const ORACLE_MAGIC: [u8; 4] = *b"SP4K";

/// Binary format version.
pub const ORACLE_VERSION: u8 = 1;

/// Number of 16-byte Markov transition buckets (`16 + 255 * 16 = 4096`).
pub const NUM_BUCKETS: usize = 255;

/// Default confidence threshold required before emitting a prefetch.
pub const DEFAULT_MIN_CONF: u8 = 2;

/// Maximum confidence threshold before adaptive throttle backs off to `OFF`.
pub const MAX_MIN_CONF: u8 = 32;

/// Confidence saturation ceiling before halving both slots to preserve ratios.
const CONF_SAT_HALVE: u8 = 200;

/// Maximum allowed rolling wasted prefetch percentage before throttling.
pub const WASTE_LIMIT_PCT: u16 = 10;

/// Minimum rolling prefetches issued before evaluating the waste throttle.
const THROTTLE_WINDOW_MIN: u16 = 16;

/// Rolling issued count at which `(rolling_used, rolling_total)` are halved.
const THROTTLE_WINDOW_CAP: u16 = 256;

/// Base backoff cooldown (in `observe()` calls) before probing again.
const BASE_BACKOFF_COOLDOWN: u16 = 64;

/// Maximum backoff exponent (`64 << 5 = 2048` observations).
const MAX_BACKOFF_LEVEL: u8 = 6;

/// Bounded pending prediction ring capacity (shadow and active accounting).
pub const PENDING_CAP: usize = 8;

/// Maximum number of reads a pending prediction may sit unused before expiring
/// as a wasted prefetch.
pub const PENDING_TTL_STEPS: u8 = 4;

/// Global fail-closed runtime switch for `sexfiles` prefetch advisory (defaults to `Off`).
pub static PREFETCH_SWITCH: AdvisorySwitch = AdvisorySwitch::off();

// ── Tri-state fail-closed AdvisorySwitch ───────────────────────────────────

/// Runtime tri-state mode for [`AdvisorySwitch`].
///
/// Any unknown byte value fails closed to [`AdvisoryMode::Off`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvisoryMode {
    /// Disabled; stock `held_window` path executes with zero oracle work.
    Off = 0,
    /// Shadow evaluation; records counterfactual predictions & telemetry only.
    Shadow = 1,
    /// Active advisory; emits bounded prefetch hints when waste throttle allows.
    On = 2,
}

impl AdvisoryMode {
    /// Decode a raw byte, failing closed to [`AdvisoryMode::Off`] on any invalid value.
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Shadow,
            2 => Self::On,
            _ => Self::Off,
        }
    }

    #[inline(always)]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

/// Lock-free `AtomicU8` (`Acquire`/`Release`) runtime switch defaulting to `Off`.
#[repr(transparent)]
pub struct AdvisorySwitch(AtomicU8);

impl AdvisorySwitch {
    /// Construct a switch initialized to `mode`.
    #[inline]
    pub const fn new(mode: AdvisoryMode) -> Self {
        Self(AtomicU8::new(mode as u8))
    }

    /// Construct a switch initialized fail-closed to [`AdvisoryMode::Off`].
    #[inline]
    pub const fn off() -> Self {
        Self::new(AdvisoryMode::Off)
    }

    /// Load the current mode (`Acquire`), failing closed to [`AdvisoryMode::Off`]
    /// if memory holds any byte other than `0`, `1`, or `2`.
    #[inline(always)]
    pub fn mode(&self) -> AdvisoryMode {
        AdvisoryMode::from_u8(self.0.load(Ordering::Acquire))
    }

    /// Read the raw underlying byte (`Acquire`).
    #[inline(always)]
    pub fn raw(&self) -> u8 {
        self.0.load(Ordering::Acquire)
    }

    /// Store a validated [`AdvisoryMode`] (`Release`).
    #[inline]
    pub fn set_mode(&self, mode: AdvisoryMode) {
        self.0.store(mode as u8, Ordering::Release);
    }

    /// Store a raw byte (`Release`); invalid values read back as [`AdvisoryMode::Off`].
    #[inline]
    pub fn store_raw(&self, raw: u8) {
        self.0.store(raw, Ordering::Release);
    }

    /// Immediately revert the switch to [`AdvisoryMode::Off`] (`Release`).
    #[inline]
    pub fn kill(&self) {
        self.0.store(AdvisoryMode::Off as u8, Ordering::Release);
    }

    /// Attempt an atomic state transition `expected -> next` (`AcqRel`/`Acquire`).
    #[inline]
    pub fn transition(
        &self,
        expected: AdvisoryMode,
        next: AdvisoryMode,
    ) -> Result<AdvisoryMode, AdvisoryMode> {
        self.0
            .compare_exchange(
                expected as u8,
                next as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| next)
            .map_err(AdvisoryMode::from_u8)
    }

    #[inline(always)]
    pub fn is_off(&self) -> bool {
        self.mode() == AdvisoryMode::Off
    }

    #[inline(always)]
    pub fn is_shadow(&self) -> bool {
        self.mode() == AdvisoryMode::Shadow
    }

    #[inline(always)]
    pub fn is_on(&self) -> bool {
        self.mode() == AdvisoryMode::On
    }

    /// True when the advisory path should be evaluated (`Shadow` or `On`).
    #[inline(always)]
    pub fn should_evaluate(&self) -> bool {
        matches!(self.mode(), AdvisoryMode::Shadow | AdvisoryMode::On)
    }
}

impl Default for AdvisorySwitch {
    fn default() -> Self {
        Self::off()
    }
}

// ── Exact 4 KiB PrefetchOracle4K ───────────────────────────────────────────

/// 16-byte persisted header containing format tag and adaptive waste throttle state.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleHeader {
    pub magic: [u8; 4],
    pub version: u8,
    pub min_conf: u8,
    pub backoff_level: u8,
    pub active_probe: u8,
    pub rolling_used: u16,
    pub rolling_total: u16,
    pub cooldown: u16,
    pub epoch: u16,
}

impl OracleHeader {
    pub const fn new() -> Self {
        Self {
            magic: ORACLE_MAGIC,
            version: ORACLE_VERSION,
            min_conf: DEFAULT_MIN_CONF,
            backoff_level: 0,
            active_probe: 0,
            rolling_used: 0,
            rolling_total: 0,
            cooldown: 0,
            epoch: 0,
        }
    }
}

impl Default for OracleHeader {
    fn default() -> Self {
        Self::new()
    }
}

/// 16-byte 2-choice Markov transition bucket.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bucket {
    pub prev_key_tag: u32,
    pub next1: u32,
    pub next2: u32,
    pub conf1: u8,
    pub conf2: u8,
    pub hits: u8,
    pub misses: u8,
}

impl Bucket {
    pub const fn empty() -> Self {
        Self {
            prev_key_tag: 0,
            next1: 0,
            next2: 0,
            conf1: 0,
            conf2: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.conf1 == 0 && self.conf2 == 0
    }
}

/// Exactly 4,096-byte zero-LLM Markov prefetch oracle.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchOracle4K {
    pub header: OracleHeader,
    pub buckets: [Bucket; NUM_BUCKETS],
}

// Compile-time footprint guarantees (<= 4 KiB exact).
const _: () = assert!(core::mem::size_of::<OracleHeader>() == 16);
const _: () = assert!(core::mem::size_of::<Bucket>() == 16);
const _: () = assert!(core::mem::size_of::<PrefetchOracle4K>() == ORACLE_SIZE_BYTES);
const _: () = assert!(core::mem::size_of::<PrefetchOracle4K>() <= 4096);

/// Up to two predicted successor extents returned by [`PrefetchOracle4K::predict`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prediction {
    pub extents: [u32; 2],
    pub count: u8,
}

impl Prediction {
    pub const NONE: Self = Self {
        extents: [0, 0],
        count: 0,
    };

    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        &self.extents[..self.count as usize]
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Bounded advisory prefetch hint returned only in [`AdvisoryMode::On`] when
/// the adaptive waste throttle allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchHint {
    pub extents: [u32; 2],
    pub offsets: [u64; 2],
    pub count: u8,
    pub bytes: u64,
}

impl PrefetchHint {
    #[inline(always)]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets[..self.count as usize]
    }

    #[inline(always)]
    pub fn extents(&self) -> &[u32] {
        &self.extents[..self.count as usize]
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Error returned when decoding an invalid 4 KiB oracle image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleError {
    BadMagic([u8; 4]),
    UnsupportedVersion(u8),
    InvalidMinConf(u8),
    CorruptHeader,
}

/// Snapshot of oracle occupancy and adaptive waste-throttle telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleStats {
    pub occupied_buckets: u16,
    pub min_conf: u8,
    pub backoff_level: u8,
    pub backed_off: bool,
    pub active_probe: bool,
    pub rolling_used: u16,
    pub rolling_total: u16,
    pub waste_bps: u32,
    pub cooldown: u16,
    pub epoch: u16,
}

/// Exact counterfactual/live telemetry ready for `x17` `soma_ab.py` `[soma.prefetch]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchTelemetry {
    pub hits: u64,
    pub misses: u64,
    pub issued: u64,
    pub wasted_prefetches: u64,
    pub throttle_suppressed: u64,
    pub invalidations: u64,
    pub active_hints_returned: u64,
    pub min_conf: u8,
    pub backoff_level: u8,
    pub backed_off: bool,
}

impl PrefetchTelemetry {
    pub const fn zero() -> Self {
        Self {
            hits: 0,
            misses: 0,
            issued: 0,
            wasted_prefetches: 0,
            throttle_suppressed: 0,
            invalidations: 0,
            active_hints_returned: 0,
            min_conf: DEFAULT_MIN_CONF,
            backoff_level: 0,
            backed_off: false,
        }
    }

    #[inline(always)]
    pub const fn total_reads(&self) -> u64 {
        self.hits.saturating_add(self.misses)
    }

    /// Hit rate in basis points (`0..=10_000`), zero-float.
    #[inline(always)]
    pub const fn hit_bps(&self) -> u32 {
        let total = self.total_reads();
        if total == 0 {
            return 0;
        }
        ((self.hits as u128 * 10_000) / (total as u128)) as u32
    }

    /// Waste rate in basis points (`0..=10_000`), zero-float.
    #[inline(always)]
    pub const fn waste_bps(&self) -> u32 {
        if self.issued == 0 {
            return 0;
        }
        ((self.wasted_prefetches as u128 * 10_000) / (self.issued as u128)) as u32
    }
}

impl fmt::Display for PrefetchTelemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[soma.prefetch] hits={} misses={} issued={} wasted={} suppressed={} invalidations={} hints={} hit_bps={} waste_bps={} min_conf={} backoff_level={} backed_off={}",
            self.hits,
            self.misses,
            self.issued,
            self.wasted_prefetches,
            self.throttle_suppressed,
            self.invalidations,
            self.active_hints_returned,
            self.hit_bps(),
            self.waste_bps(),
            self.min_conf,
            self.backoff_level,
            u8::from(self.backed_off),
        )
    }
}

/// Folds a byte offset into a 4 KiB extent key (`u32`) preserving sequentiality
/// (`offset + 4096` -> `key + 1`) across any 16 TiB window.
#[inline(always)]
pub const fn extent_key(offset: u64) -> u32 {
    let blk = offset >> 12;
    (blk ^ (blk >> 32)) as u32
}

/// Reconstructs a byte offset from a 4 KiB extent key within `base_hi`'s 16 TiB window.
#[inline(always)]
const fn extent_to_offset(ext: u32, base_hi: u64) -> Option<u64> {
    match (ext as u64).checked_mul(BLOCK_BYTES) {
        Some(lo) => base_hi.checked_add(lo),
        None => None,
    }
}

#[inline(always)]
const fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[inline(always)]
const fn bucket_index_primary(prev_extent: u32) -> usize {
    ((splitmix32(prev_extent) as u64).wrapping_mul(NUM_BUCKETS as u64) >> 32) as usize
}

#[inline(always)]
const fn bucket_index_secondary(prev_extent: u32, primary: usize) -> usize {
    let raw = ((splitmix32(prev_extent ^ 0xA5A5_5A5A) as u64).wrapping_mul(NUM_BUCKETS as u64) >> 32)
        as usize;
    if raw == primary {
        (primary + 1) % NUM_BUCKETS
    } else {
        raw
    }
}

#[inline(always)]
fn predict_from_bucket(b: &Bucket, min_conf: u8, backoff_level: u8) -> Prediction {
    let mut out = Prediction::NONE;
    if b.conf1 >= min_conf {
        out.extents[0] = b.next1;
        out.count = 1;
        let sec_thr = min_conf.saturating_mul(2).max(4);
        if b.conf2 >= sec_thr && b.next2 != b.next1 && backoff_level == 0 {
            out.extents[1] = b.next2;
            out.count = 2;
        }
    }
    out
}

#[inline(always)]
fn update_matched_bucket(b: &mut Bucket, actual_extent: u32, thr: u8) {
    let predicted1 = b.conf1 >= thr;
    let predicted2 = b.conf2 >= thr.saturating_mul(2).max(4) && b.next2 != b.next1;

    if actual_extent == b.next1 && b.conf1 > 0 {
        b.conf1 = b.conf1.saturating_add(1);
        if predicted1 {
            b.hits = b.hits.saturating_add(1);
        }
    } else if actual_extent == b.next2 && b.conf2 > 0 {
        b.conf2 = b.conf2.saturating_add(1);
        if predicted2 {
            b.hits = b.hits.saturating_add(1);
        }
        if b.conf2 > b.conf1 {
            core::mem::swap(&mut b.next1, &mut b.next2);
            core::mem::swap(&mut b.conf1, &mut b.conf2);
        }
    } else {
        if predicted1 || predicted2 {
            b.misses = b.misses.saturating_add(1);
        }
        b.conf1 = b.conf1.saturating_sub(1);
        b.conf2 = b.conf2.saturating_sub(1);
        if b.conf2 == 0 {
            b.next2 = actual_extent;
            b.conf2 = 1;
        } else if b.conf1 == 0 {
            b.next1 = actual_extent;
            b.conf1 = 1;
        }
        if b.conf2 > b.conf1 {
            core::mem::swap(&mut b.next1, &mut b.next2);
            core::mem::swap(&mut b.conf1, &mut b.conf2);
        }
    }

    if b.conf1 >= CONF_SAT_HALVE || b.conf2 >= CONF_SAT_HALVE {
        b.conf1 = (b.conf1 >> 1).max(if b.conf1 > 0 { 1 } else { 0 });
        b.conf2 >>= 1;
    }
    if b.hits == u8::MAX || b.misses == u8::MAX {
        b.hits >>= 1;
        b.misses >>= 1;
    }
}

#[inline(always)]
const fn waste_exceeds_limit(used: u16, total: u16) -> bool {
    (used as u32) * 100 < (total as u32) * ((100 - WASTE_LIMIT_PCT) as u32)
}

#[inline(always)]
const fn waste_bps(used: u16, total: u16) -> u32 {
    if total == 0 {
        return 0;
    }
    let wasted = total.saturating_sub(used) as u32;
    (wasted * 10_000) / (total as u32)
}

#[inline(always)]
fn put_u16_le(buf: &mut [u8], offset: usize, val: u16) {
    let b = val.to_le_bytes();
    buf[offset] = b[0];
    buf[offset + 1] = b[1];
}

#[inline(always)]
fn get_u16_le(buf: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([buf[offset], buf[offset + 1]])
}

#[inline(always)]
fn put_u32_le(buf: &mut [u8], offset: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[offset] = b[0];
    buf[offset + 1] = b[1];
    buf[offset + 2] = b[2];
    buf[offset + 3] = b[3];
}

#[inline(always)]
fn get_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

impl PrefetchOracle4K {
    /// Creates an empty initialized 4 KiB oracle.
    pub const fn new() -> Self {
        Self {
            header: OracleHeader::new(),
            buckets: [Bucket::empty(); NUM_BUCKETS],
        }
    }

    /// Resets the adaptive throttle state while keeping learned transitions.
    pub fn reset_throttle(&mut self) {
        self.header.min_conf = DEFAULT_MIN_CONF;
        self.header.backoff_level = 0;
        self.header.active_probe = 0;
        self.header.rolling_used = 0;
        self.header.rolling_total = 0;
        self.header.cooldown = 0;
    }

    /// Returns `true` when the adaptive waste throttle has backed off.
    #[inline(always)]
    pub const fn is_backed_off(&self) -> bool {
        self.header.cooldown > 0
    }

    /// Returns `true` when emission is allowed by both cooldown and rolling waste limit.
    #[inline(always)]
    pub const fn throttle_allows(&self) -> bool {
        if self.header.cooldown > 0 {
            return false;
        }
        if self.header.rolling_total >= THROTTLE_WINDOW_MIN
            && waste_exceeds_limit(self.header.rolling_used, self.header.rolling_total)
        {
            return false;
        }
        true
    }

    /// Current dynamic confidence threshold.
    #[inline(always)]
    pub const fn min_conf(&self) -> u8 {
        self.header.min_conf
    }

    /// O(1) zero-allocation prediction of up to 2 next extents given `prev_extent`.
    #[inline]
    pub fn predict(&self, prev_extent: u32) -> Prediction {
        if !self.throttle_allows() {
            return Prediction::NONE;
        }
        let i1 = bucket_index_primary(prev_extent);
        let b1 = &self.buckets[i1];
        if !b1.is_empty() && b1.prev_key_tag == prev_extent {
            return predict_from_bucket(b1, self.header.min_conf, self.header.backoff_level);
        }
        let i2 = bucket_index_secondary(prev_extent, i1);
        let b2 = &self.buckets[i2];
        if !b2.is_empty() && b2.prev_key_tag == prev_extent {
            return predict_from_bucket(b2, self.header.min_conf, self.header.backoff_level);
        }
        Prediction::NONE
    }

    /// O(1) online update for an observed `(prev_extent -> actual_extent)` transition.
    #[inline]
    pub fn observe(&mut self, prev_extent: u32, actual_extent: u32) {
        if self.header.cooldown > 0 {
            self.header.cooldown -= 1;
            if self.header.cooldown == 0 {
                self.header.active_probe = 1;
                self.header.rolling_used = 0;
                self.header.rolling_total = 0;
            }
        }

        let i1 = bucket_index_primary(prev_extent);
        let i2 = bucket_index_secondary(prev_extent, i1);
        let thr = self.header.min_conf;

        if !self.buckets[i1].is_empty() && self.buckets[i1].prev_key_tag == prev_extent {
            update_matched_bucket(&mut self.buckets[i1], actual_extent, thr);
            return;
        }
        if !self.buckets[i2].is_empty() && self.buckets[i2].prev_key_tag == prev_extent {
            update_matched_bucket(&mut self.buckets[i2], actual_extent, thr);
            return;
        }

        let free_idx = if self.buckets[i1].is_empty() {
            Some(i1)
        } else if self.buckets[i2].is_empty() {
            Some(i2)
        } else {
            None
        };
        if let Some(idx) = free_idx {
            let b = &mut self.buckets[idx];
            b.prev_key_tag = prev_extent;
            b.next1 = actual_extent;
            b.next2 = 0;
            b.conf1 = 1;
            b.conf2 = 0;
            b.hits = 0;
            b.misses = 0;
            return;
        }

        let w1 = (self.buckets[i1].conf1 as u16) + (self.buckets[i1].conf2 as u16);
        let w2 = (self.buckets[i2].conf1 as u16) + (self.buckets[i2].conf2 as u16);
        let victim = if w1 <= w2 { i1 } else { i2 };
        let b = &mut self.buckets[victim];
        b.conf1 = b.conf1.saturating_sub(1);
        b.conf2 = b.conf2.saturating_sub(1);
        if b.is_empty() {
            b.prev_key_tag = prev_extent;
            b.next1 = actual_extent;
            b.next2 = 0;
            b.conf1 = 1;
            b.conf2 = 0;
            b.hits = 0;
            b.misses = 0;
        }
    }

    /// Feeds rolling `(used, issued)` prefetch outcomes into the adaptive waste throttle.
    #[inline]
    pub fn record_outcome(&mut self, used: u8, issued: u8) {
        if issued == 0 {
            return;
        }
        let clamped_used = used.min(issued);
        self.header.rolling_used = self.header.rolling_used.saturating_add(clamped_used as u16);
        self.header.rolling_total = self.header.rolling_total.saturating_add(issued as u16);

        if self.header.rolling_total >= THROTTLE_WINDOW_CAP {
            self.header.rolling_used >>= 1;
            self.header.rolling_total >>= 1;
        }

        if self.header.rolling_total < THROTTLE_WINDOW_MIN {
            return;
        }

        if waste_exceeds_limit(self.header.rolling_used, self.header.rolling_total) {
            let severe = (self.header.rolling_used as u32) * 2 < (self.header.rolling_total as u32);
            self.header.epoch = self.header.epoch.wrapping_add(1);

            if severe || self.header.min_conf >= MAX_MIN_CONF || self.header.active_probe != 0 {
                self.header.min_conf = self.header.min_conf.saturating_mul(2).min(MAX_MIN_CONF);
                self.header.backoff_level = self
                    .header
                    .backoff_level
                    .saturating_add(1)
                    .min(MAX_BACKOFF_LEVEL);
                let shift = (self.header.backoff_level.saturating_sub(1)) as u32;
                self.header.cooldown = BASE_BACKOFF_COOLDOWN.checked_shl(shift).unwrap_or(u16::MAX);
                self.header.active_probe = 0;
            } else {
                self.header.min_conf = self.header.min_conf.saturating_mul(2).min(MAX_MIN_CONF);
            }
            self.header.rolling_used = 0;
            self.header.rolling_total = 0;
        } else if self.header.active_probe != 0
            && self.header.rolling_total >= THROTTLE_WINDOW_MIN * 2
        {
            self.header.active_probe = 0;
            self.header.backoff_level = 0;
            self.header.min_conf = (self.header.min_conf / 2).max(DEFAULT_MIN_CONF);
            self.header.epoch = self.header.epoch.wrapping_add(1);
        }
    }

    /// Returns a summary snapshot of table occupancy and throttle health.
    pub fn stats(&self) -> OracleStats {
        let mut occupied = 0u16;
        for b in &self.buckets {
            if !b.is_empty() {
                occupied += 1;
            }
        }
        OracleStats {
            occupied_buckets: occupied,
            min_conf: self.header.min_conf,
            backoff_level: self.header.backoff_level,
            backed_off: self.is_backed_off(),
            active_probe: self.header.active_probe != 0,
            rolling_used: self.header.rolling_used,
            rolling_total: self.header.rolling_total,
            waste_bps: waste_bps(self.header.rolling_used, self.header.rolling_total),
            cooldown: self.header.cooldown,
            epoch: self.header.epoch,
        }
    }

    /// Deterministically serializes the oracle into an exact 4,096-byte little-endian image.
    pub fn to_bytes(&self) -> [u8; ORACLE_SIZE_BYTES] {
        let mut out = [0u8; ORACLE_SIZE_BYTES];
        out[0..4].copy_from_slice(&self.header.magic);
        out[4] = self.header.version;
        out[5] = self.header.min_conf;
        out[6] = self.header.backoff_level;
        out[7] = self.header.active_probe;
        put_u16_le(&mut out, 8, self.header.rolling_used);
        put_u16_le(&mut out, 10, self.header.rolling_total);
        put_u16_le(&mut out, 12, self.header.cooldown);
        put_u16_le(&mut out, 14, self.header.epoch);

        let mut off = 16;
        for b in &self.buckets {
            put_u32_le(&mut out, off, b.prev_key_tag);
            put_u32_le(&mut out, off + 4, b.next1);
            put_u32_le(&mut out, off + 8, b.next2);
            out[off + 12] = b.conf1;
            out[off + 13] = b.conf2;
            out[off + 14] = b.hits;
            out[off + 15] = b.misses;
            off += 16;
        }
        out
    }

    /// Deterministically decodes a 4,096-byte little-endian oracle image.
    pub fn from_bytes(bytes: &[u8; ORACLE_SIZE_BYTES]) -> Result<Self, OracleError> {
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != ORACLE_MAGIC {
            return Err(OracleError::BadMagic(magic));
        }
        let version = bytes[4];
        if version != ORACLE_VERSION {
            return Err(OracleError::UnsupportedVersion(version));
        }
        let min_conf = bytes[5];
        if min_conf == 0 || min_conf > MAX_MIN_CONF {
            return Err(OracleError::InvalidMinConf(min_conf));
        }
        let backoff_level = bytes[6];
        let active_probe = bytes[7];
        let rolling_used = get_u16_le(bytes, 8);
        let rolling_total = get_u16_le(bytes, 10);
        if backoff_level > MAX_BACKOFF_LEVEL || active_probe > 1 || rolling_used > rolling_total {
            return Err(OracleError::CorruptHeader);
        }

        let header = OracleHeader {
            magic,
            version,
            min_conf,
            backoff_level,
            active_probe,
            rolling_used,
            rolling_total,
            cooldown: get_u16_le(bytes, 12),
            epoch: get_u16_le(bytes, 14),
        };

        let mut buckets = [Bucket::empty(); NUM_BUCKETS];
        let mut off = 16;
        for b in &mut buckets {
            *b = Bucket {
                prev_key_tag: get_u32_le(bytes, off),
                next1: get_u32_le(bytes, off + 4),
                next2: get_u32_le(bytes, off + 8),
                conf1: bytes[off + 12],
                conf2: bytes[off + 13],
                hits: bytes[off + 14],
                misses: bytes[off + 15],
            };
            off += 16;
        }

        Ok(Self { header, buckets })
    }
}

impl Default for PrefetchOracle4K {
    fn default() -> Self {
        Self::new()
    }
}

// ── Bounded pending-prediction tracker + PrefetchHook ──────────────────────

#[derive(Clone, Copy, Debug)]
struct PendingRing {
    extents: [u32; PENDING_CAP],
    offsets: [u64; PENDING_CAP],
    age: [u8; PENDING_CAP],
    occupied: [bool; PENDING_CAP],
    cursor: usize,
}

impl PendingRing {
    const fn new() -> Self {
        Self {
            extents: [0; PENDING_CAP],
            offsets: [0; PENDING_CAP],
            age: [0; PENDING_CAP],
            occupied: [false; PENDING_CAP],
            cursor: 0,
        }
    }

    fn clear(&mut self) {
        self.extents = [0; PENDING_CAP];
        self.offsets = [0; PENDING_CAP];
        self.age = [0; PENDING_CAP];
        self.occupied = [false; PENDING_CAP];
        self.cursor = 0;
    }

    fn contains(&self, extent: u32) -> bool {
        let mut i = 0;
        while i < PENDING_CAP {
            if self.occupied[i] && self.extents[i] == extent {
                return true;
            }
            i += 1;
        }
        false
    }

    fn consume(&mut self, extent: u32) -> bool {
        let mut i = 0;
        while i < PENDING_CAP {
            if self.occupied[i] && self.extents[i] == extent {
                self.occupied[i] = false;
                self.age[i] = 0;
                return true;
            }
            i += 1;
        }
        false
    }

    fn tick_and_expire(&mut self) -> u8 {
        let mut expired = 0u8;
        let mut i = 0;
        while i < PENDING_CAP {
            if self.occupied[i] {
                self.age[i] = self.age[i].saturating_add(1);
                if self.age[i] > PENDING_TTL_STEPS {
                    self.occupied[i] = false;
                    self.age[i] = 0;
                    expired = expired.saturating_add(1);
                }
            }
            i += 1;
        }
        expired
    }

    /// Inserts a predicted extent/offset. Returns `(issued, evicted_unused)`.
    fn insert(&mut self, extent: u32, offset: u64) -> (u8, u8) {
        if self.contains(extent) {
            return (0, 0);
        }
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % PENDING_CAP;
        let evicted = u8::from(self.occupied[idx]);
        self.extents[idx] = extent;
        self.offsets[idx] = offset;
        self.age[idx] = 0;
        self.occupied[idx] = true;
        (1, evicted)
    }

    /// Invalidates any pending prediction overlapping `[write_off..write_off+write_bytes)`.
    /// Returns the number of cleared entries.
    fn invalidate_range(&mut self, write_off: u64, write_bytes: u64) -> u64 {
        if write_bytes == 0 {
            return 0;
        }
        let write_end = write_off.saturating_add(write_bytes);
        let mut cleared = 0u64;
        let mut i = 0;
        while i < PENDING_CAP {
            if self.occupied[i] {
                let p_start = self.offsets[i];
                let p_end = p_start.saturating_add(BLOCK_BYTES);
                if write_off < p_end && p_start < write_end {
                    self.occupied[i] = false;
                    self.age[i] = 0;
                    cleared += 1;
                }
            }
            i += 1;
        }
        cleared
    }
}

/// Stateful shadow/active hook pairing a 4,096-byte [`PrefetchOracle4K`] with
/// a bounded pending-prediction ring and exact `[soma.prefetch]` telemetry.
#[derive(Clone, Copy, Debug)]
pub struct PrefetchHook {
    oracle: PrefetchOracle4K,
    pending: PendingRing,
    last_extent: Option<u32>,
    last_mode: AdvisoryMode,
    telemetry: PrefetchTelemetry,
}

impl PrefetchHook {
    /// Constructs a clean, zeroed hook in `Off` state.
    pub const fn new() -> Self {
        Self {
            oracle: PrefetchOracle4K::new(),
            pending: PendingRing::new(),
            last_extent: None,
            last_mode: AdvisoryMode::Off,
            telemetry: PrefetchTelemetry::zero(),
        }
    }

    /// True if the hook previously ran in `Shadow`/`On` and must reset on `Off`.
    #[inline(always)]
    pub const fn needs_off_reset(&self) -> bool {
        !matches!(self.last_mode, AdvisoryMode::Off)
    }

    /// Full reset performed when transitioning into [`AdvisoryMode::Off`].
    pub fn reset(&mut self) {
        self.oracle = PrefetchOracle4K::new();
        self.pending.clear();
        self.last_extent = None;
        self.last_mode = AdvisoryMode::Off;
        self.telemetry = PrefetchTelemetry::zero();
    }

    /// Access the underlying exact 4,096-byte oracle.
    #[inline(always)]
    pub const fn oracle(&self) -> &PrefetchOracle4K {
        &self.oracle
    }

    /// Snapshot of exact telemetry counters and throttle state.
    #[inline(always)]
    pub const fn telemetry(&self) -> PrefetchTelemetry {
        let mut t = self.telemetry;
        t.min_conf = self.oracle.header.min_conf;
        t.backoff_level = self.oracle.header.backoff_level;
        t.backed_off = self.oracle.is_backed_off();
        t
    }

    /// Observes a read at `(offset, bytes)` under `mode`.
    ///
    /// - [`AdvisoryMode::Off`]: resets state if transitioning from `Shadow`/`On`,
    ///   then immediately returns `None`.
    /// - [`AdvisoryMode::Shadow`]: updates Markov model and counterfactual
    ///   `hits`/`misses`/`issued`/`wasted_prefetches`/`throttle_suppressed`; always returns `None`.
    /// - [`AdvisoryMode::On`]: same accounting, returning `Some(PrefetchHint)` only
    ///   when the adaptive waste throttle allows.
    pub fn on_read(&mut self, mode: AdvisoryMode, offset: u64, bytes: u64) -> Option<PrefetchHint> {
        if mode == AdvisoryMode::Off {
            if self.needs_off_reset() {
                self.reset();
            }
            return None;
        }
        self.last_mode = mode;
        if bytes == 0 {
            return None;
        }

        let extent = extent_key(offset);
        let base_hi = offset & 0xFFFF_F000_0000_0000u64;

        let hit = self.pending.consume(extent);
        let expired = self.pending.tick_and_expire();
        if expired > 0 {
            self.telemetry.wasted_prefetches = self
                .telemetry
                .wasted_prefetches
                .saturating_add(expired as u64);
            self.oracle.record_outcome(0, expired);
        }

        if hit {
            self.telemetry.hits = self.telemetry.hits.saturating_add(1);
            self.oracle.record_outcome(1, 1);
        } else {
            self.telemetry.misses = self.telemetry.misses.saturating_add(1);
        }

        if let Some(prev) = self.last_extent {
            if prev != extent {
                self.oracle.observe(prev, extent);
            }
        }
        self.last_extent = Some(extent);

        if !self.oracle.throttle_allows() {
            self.telemetry.throttle_suppressed =
                self.telemetry.throttle_suppressed.saturating_add(1);
            return None;
        }

        let pred = self.oracle.predict(extent);
        if pred.is_empty() {
            return None;
        }

        let mut hint = PrefetchHint {
            extents: [0; 2],
            offsets: [0; 2],
            count: 0,
            bytes: BLOCK_BYTES,
        };

        for &p_ext in pred.as_slice() {
            let Some(p_off) = extent_to_offset(p_ext, base_hi) else {
                continue;
            };
            let (ins, evicted) = self.pending.insert(p_ext, p_off);
            self.telemetry.issued = self.telemetry.issued.saturating_add(ins as u64);
            if evicted > 0 {
                self.telemetry.wasted_prefetches = self
                    .telemetry
                    .wasted_prefetches
                    .saturating_add(evicted as u64);
                self.oracle.record_outcome(0, evicted);
            }
            if ins > 0 && (hint.count as usize) < 2 {
                let idx = hint.count as usize;
                hint.extents[idx] = p_ext;
                hint.offsets[idx] = p_off;
                hint.count += 1;
            }
        }

        if mode == AdvisoryMode::On && hint.count > 0 {
            self.telemetry.active_hints_returned =
                self.telemetry.active_hints_returned.saturating_add(1);
            Some(hint)
        } else {
            None
        }
    }

    /// Invalidates all pending predictions on a full `HeldWindow::drop_all()`.
    pub fn on_drop_all(&mut self) {
        self.pending.clear();
        self.last_extent = None;
        self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
    }

    /// Invalidates pending predictions overlapping `[write_off..write_off+write_bytes)`.
    /// If `dropped_held` is true, also resets `last_extent` to prevent cross-epoch edges.
    pub fn on_write_invalidate(&mut self, write_off: u64, write_bytes: u64, dropped_held: bool) {
        let cleared = self.pending.invalidate_range(write_off, write_bytes);
        if dropped_held {
            self.last_extent = None;
        }
        if cleared > 0 || dropped_held {
            self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
        }
    }
}

impl Default for PrefetchHook {
    fn default() -> Self {
        Self::new()
    }
}

// ── Unit Tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const FS_BASE: u64 = 131_072 * 512; // 64 MiB

    struct XorShift64(u64);
    impl XorShift64 {
        const fn new(seed: u64) -> Self {
            Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_range(&mut self, upper: u32) -> u32 {
            (((self.next_u64() as u128) * (upper as u128)) >> 64) as u32
        }
    }

    fn run_boot_launch_sequence(
        hook: &mut PrefetchHook,
        mode: AdvisoryMode,
        runs: usize,
    ) -> usize {
        let mut rng = XorShift64::new(0xB007_1A0C_2026);
        let mut hints = 0usize;
        for _ in 0..runs {
            for e in 1u64..=96 {
                if let Some(h) = hook.on_read(mode, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES) {
                    assert!(h.count >= 1 && h.count <= 2);
                    assert_eq!(h.bytes, BLOCK_BYTES);
                    hints += 1;
                }
            }
            if rng.next_range(100) < 2 {
                for e in [900u64, 901u64] {
                    if hook
                        .on_read(mode, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES)
                        .is_some()
                    {
                        hints += 1;
                    }
                }
            }
            for e in 97u64..=128 {
                if let Some(h) = hook.on_read(mode, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES) {
                    assert!(h.count >= 1 && h.count <= 2);
                    assert_eq!(h.bytes, BLOCK_BYTES);
                    hints += 1;
                }
            }
        }
        hints
    }

    #[test]
    fn oracle_layout_is_exact_4096_bytes() {
        assert_eq!(core::mem::size_of::<OracleHeader>(), 16);
        assert_eq!(core::mem::size_of::<Bucket>(), 16);
        assert_eq!(core::mem::size_of::<PrefetchOracle4K>(), 4096);
        assert_eq!(ORACLE_SIZE_BYTES, 4096);
    }

    #[test]
    fn advisory_mode_defaults_off_and_fails_closed() {
        assert_eq!(PREFETCH_SWITCH.mode(), AdvisoryMode::Off);
        assert!(PREFETCH_SWITCH.is_off());
        assert!(!PREFETCH_SWITCH.should_evaluate());

        let sw = AdvisorySwitch::default();
        assert_eq!(sw.mode(), AdvisoryMode::Off);

        assert_eq!(AdvisoryMode::from_u8(0), AdvisoryMode::Off);
        assert_eq!(AdvisoryMode::from_u8(1), AdvisoryMode::Shadow);
        assert_eq!(AdvisoryMode::from_u8(2), AdvisoryMode::On);
        for raw in 3u8..=255 {
            assert_eq!(AdvisoryMode::from_u8(raw), AdvisoryMode::Off);
            sw.store_raw(raw);
            assert_eq!(sw.mode(), AdvisoryMode::Off, "raw={raw} must fail closed");
            assert!(sw.is_off());
        }

        sw.set_mode(AdvisoryMode::Off);
        assert_eq!(
            sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
            Ok(AdvisoryMode::Shadow)
        );
        assert!(sw.is_shadow());
        assert!(sw.should_evaluate());
        assert_eq!(
            sw.transition(AdvisoryMode::Off, AdvisoryMode::On),
            Err(AdvisoryMode::Shadow)
        );
        assert_eq!(
            sw.transition(AdvisoryMode::Shadow, AdvisoryMode::On),
            Ok(AdvisoryMode::On)
        );
        assert!(sw.is_on());
        sw.kill();
        assert_eq!(sw.mode(), AdvisoryMode::Off);
    }

    #[test]
    fn off_mode_emits_no_hints_and_leaves_state_untouched() {
        let mut hook = PrefetchHook::new();
        for e in 0u64..256 {
            assert_eq!(
                hook.on_read(AdvisoryMode::Off, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES),
                None
            );
        }
        let t = hook.telemetry();
        assert_eq!(t.hits, 0);
        assert_eq!(t.misses, 0);
        assert_eq!(t.issued, 0);
        assert_eq!(t.wasted_prefetches, 0);
        assert_eq!(t.throttle_suppressed, 0);
        assert_eq!(t.active_hints_returned, 0);
        assert_eq!(hook.oracle().stats().occupied_buckets, 0);
    }

    #[test]
    fn off_transition_resets_oracle_and_pending_state() {
        let mut hook = PrefetchHook::new();
        let hints = run_boot_launch_sequence(&mut hook, AdvisoryMode::On, 3);
        assert!(hints > 0);
        assert!(hook.telemetry().hits > 0);
        assert!(hook.oracle().stats().occupied_buckets > 0);
        assert!(hook.needs_off_reset());

        // Transitioning into Off must perform full reset and emit None.
        assert_eq!(hook.on_read(AdvisoryMode::Off, FS_BASE, BLOCK_BYTES), None);
        assert!(!hook.needs_off_reset());
        assert_eq!(hook.telemetry(), PrefetchTelemetry::zero());
        assert_eq!(hook.oracle().stats().occupied_buckets, 0);
        assert_eq!(hook.last_extent, None);

        // Re-enabling starts completely cold (no stale predictions from prior epoch).
        assert_eq!(
            hook.on_read(AdvisoryMode::On, FS_BASE + BLOCK_BYTES, BLOCK_BYTES),
            None
        );
        assert_eq!(hook.telemetry().hits, 0);
    }

    #[test]
    fn shadow_mode_tracks_exact_telemetry_without_emitting_hints() {
        let mut hook = PrefetchHook::new();
        // Warmup 3 runs, then eval 5 runs in Shadow mode.
        let hints = run_boot_launch_sequence(&mut hook, AdvisoryMode::Shadow, 8);
        assert_eq!(hints, 0, "Shadow mode must never emit active hints");

        let t = hook.telemetry();
        assert_eq!(t.active_hints_returned, 0);
        assert!(t.hits > 600, "expected strong shadow hits, got {}", t.hits);
        assert_eq!(t.total_reads(), t.hits + t.misses);
        assert!(
            t.waste_bps() < 500,
            "expected <5% waste on boot/launch sequence, got {} bps",
            t.waste_bps()
        );

        let line = std::format!("{t}");
        assert!(line.starts_with("[soma.prefetch] hits="));
        assert!(line.contains("waste_bps="));
        assert!(line.contains("suppressed="));
    }

    #[test]
    fn on_mode_emits_bounded_hints_with_high_hit_rate_and_low_waste() {
        let mut hook = PrefetchHook::new();
        let warmup_hints = run_boot_launch_sequence(&mut hook, AdvisoryMode::On, 3);
        assert!(warmup_hints > 0);
        let before = hook.telemetry();

        let eval_hints = run_boot_launch_sequence(&mut hook, AdvisoryMode::On, 5);
        let after = hook.telemetry();
        let eval_hits = after.hits - before.hits;
        let eval_misses = after.misses - before.misses;
        let eval_issued = after.issued - before.issued;
        let eval_wasted = after.wasted_prefetches - before.wasted_prefetches;

        let eval_reads = eval_hits + eval_misses;
        let eval_hit_bps = (eval_hits * 10_000) / eval_reads;
        let eval_waste_bps = (eval_wasted * 10_000) / eval_issued.max(1);

        assert!(eval_hints > 0);
        // With 128 sequential extents mapped into 255 2-choice buckets (SP4K v1),
        // ~47% bucket load yields ~89.8% hits and 0.0% waste at FS_BASE.
        assert!(
            eval_hit_bps >= 8900,
            "expected >=89% eval hit rate, got {} bps ({eval_hits}/{eval_reads})",
            eval_hit_bps
        );
        assert!(
            eval_waste_bps <= 200,
            "expected <=2% eval waste rate, got {} bps ({eval_wasted}/{eval_issued})",
            eval_waste_bps
        );
        assert!(!after.backed_off);
    }

    #[test]
    fn random_workload_triggers_adaptive_waste_backoff() {
        // Case A: Cold uniform-random negative control (matches crates/soma-prefetch).
        let mut cold_hook = PrefetchHook::new();
        let mut rng = XorShift64::new(0xDEAD_BEEF_CAFE_BABE);
        let mut cold_suppressed_hints = 0usize;
        for _ in 0..4096 {
            let e = rng.next_range(128) as u64 + 1;
            let hint = cold_hook.on_read(AdvisoryMode::On, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES);
            if cold_hook.oracle().is_backed_off() {
                assert_eq!(hint, None, "On mode must emit None while backed off");
                cold_suppressed_hints += 1;
            }
        }
        let tc = cold_hook.telemetry();
        assert!(
            tc.backoff_level >= 1 && tc.min_conf > DEFAULT_MIN_CONF,
            "expected cold random control to escalate backoff, got {:?}",
            tc
        );
        assert!(
            tc.throttle_suppressed > 0 && cold_suppressed_hints > 0,
            "expected suppressed steps during cold random backoff, got {:?}",
            tc
        );

        // Case B: Strongly warmed sequential sequence -> sudden uniform-random regime shift.
        let mut shift_hook = PrefetchHook::new();
        let _ = run_boot_launch_sequence(&mut shift_hook, AdvisoryMode::On, 6);
        let mut rng2 = XorShift64::new(0xDEAD_BEEF_CAFE_BABE);
        let mut shift_suppressed_hints = 0usize;
        for _ in 0..4096 {
            let e = rng2.next_range(128) as u64 + 1;
            let hint = shift_hook.on_read(AdvisoryMode::On, FS_BASE + e * BLOCK_BYTES, BLOCK_BYTES);
            if shift_hook.oracle().is_backed_off() {
                assert_eq!(hint, None, "On mode must emit None while backed off");
                shift_suppressed_hints += 1;
            }
        }
        let ts = shift_hook.telemetry();
        assert!(
            ts.backoff_level >= 1 && ts.min_conf > DEFAULT_MIN_CONF,
            "expected regime-shift random workload to escalate backoff, got {:?}",
            ts
        );
        assert!(
            ts.throttle_suppressed > 0 && shift_suppressed_hints > 0,
            "expected suppressed steps during regime-shift backoff, got {:?}",
            ts
        );
    }

    #[test]
    fn invalidation_clears_pending_predictions_without_stale_hits() {
        let mut hook = PrefetchHook::new();
        let _ = run_boot_launch_sequence(&mut hook, AdvisoryMode::On, 3);

        // Read extent 10 -> predicts extent 11.
        let hint = hook
            .on_read(AdvisoryMode::On, FS_BASE + 10 * BLOCK_BYTES, BLOCK_BYTES)
            .expect("warmed extent 10 must predict extent 11");
        assert_eq!(hint.offsets()[0], FS_BASE + 11 * BLOCK_BYTES);

        // Unrelated write well below FS_BASE must leave pending prediction intact.
        hook.on_write_invalidate(0, 4096, false);
        assert!(hook.pending.contains(extent_key(FS_BASE + 11 * BLOCK_BYTES)));

        // Overlapping write to extent 11 must clear it and record invalidation.
        let inv_before = hook.telemetry().invalidations;
        hook.on_write_invalidate(FS_BASE + 11 * BLOCK_BYTES, 512, false);
        assert!(!hook.pending.contains(extent_key(FS_BASE + 11 * BLOCK_BYTES)));
        assert_eq!(hook.telemetry().invalidations, inv_before + 1);

        // Next read of extent 11 must be a miss (not a stale hit).
        let hits_before = hook.telemetry().hits;
        let _ = hook.on_read(AdvisoryMode::On, FS_BASE + 11 * BLOCK_BYTES, BLOCK_BYTES);
        assert_eq!(hook.telemetry().hits, hits_before);

        // Full drop_all clears pending ring and last_extent.
        hook.on_drop_all();
        assert_eq!(hook.last_extent, None);
        assert!(!hook.pending.contains(extent_key(FS_BASE + 12 * BLOCK_BYTES)));
    }

    #[test]
    fn oracle_bytes_round_trip_and_rejects_corruption() {
        let mut oracle = PrefetchOracle4K::new();
        oracle.observe(10, 11);
        oracle.observe(10, 11);
        oracle.record_outcome(1, 1);

        let bytes = oracle.to_bytes();
        assert_eq!(bytes.len(), ORACLE_SIZE_BYTES);
        let decoded = PrefetchOracle4K::from_bytes(&bytes).expect("valid image must decode");
        assert_eq!(decoded, oracle);

        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        assert_eq!(
            PrefetchOracle4K::from_bytes(&bad_magic),
            Err(OracleError::BadMagic(*b"XP4K"))
        );

        let mut bad_ver = bytes;
        bad_ver[4] = 99;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&bad_ver),
            Err(OracleError::UnsupportedVersion(99))
        );

        let mut bad_conf = bytes;
        bad_conf[5] = 0;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&bad_conf),
            Err(OracleError::InvalidMinConf(0))
        );
        bad_conf[5] = MAX_MIN_CONF + 1;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&bad_conf),
            Err(OracleError::InvalidMinConf(MAX_MIN_CONF + 1))
        );

        let mut bad_hdr = bytes;
        bad_hdr[6] = MAX_BACKOFF_LEVEL + 1;
        assert_eq!(
            PrefetchOracle4K::from_bytes(&bad_hdr),
            Err(OracleError::CorruptHeader)
        );
    }

    #[test]
    fn extent_key_preserves_sequentiality_and_handles_high_offsets() {
        let k0 = extent_key(FS_BASE);
        let k1 = extent_key(FS_BASE + BLOCK_BYTES);
        assert_eq!(k1, k0 + 1);
        assert_eq!(extent_to_offset(k1, 0), Some(FS_BASE + BLOCK_BYTES));
        assert_eq!(extent_to_offset(u32::MAX, u64::MAX), None);

        // High offset above 16 TiB folds cleanly without panic.
        let high = (1u64 << 45) + FS_BASE;
        let base_hi = high & 0xFFFF_F000_0000_0000u64;
        let kh = extent_key(high);
        let _ = extent_to_offset(kh, base_hi);
    }
}
