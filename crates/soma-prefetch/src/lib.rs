//! Bet O1: 4 KiB Zero-LLM Boot & App-Launch Prefetch Oracle.
//!
//! Fixed-size (`4,096` bytes exact), `#![no_std]`, zero-heap, zero-unsafe
//! direct-mapped Markov transition table with hysteresis decay, deterministic
//! little-endian persistence, and an adaptive waste throttle.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

/// Exact serialized and in-memory size of [`PrefetchOracle4K`].
pub const ORACLE_SIZE_BYTES: usize = 4096;

/// Magic header bytes (`"SP4K"`).
pub const ORACLE_MAGIC: [u8; 4] = *b"SP4K";

/// Binary format version.
pub const ORACLE_VERSION: u8 = 1;

/// Number of direct-mapped 16-byte Markov buckets (`16 + 255 * 16 = 4096`).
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

/// Simulated cold-NVMe demand fault latency (microseconds).
pub const SIM_DEMAND_FAULT_US: u64 = 120;

/// Simulated cache hit latency after a successful prefetch (microseconds).
pub const SIM_PREFETCH_HIT_US: u64 = 15;

/// Bounded prefetch-only buffer size used during trace replay simulation.
pub const SIM_PREFETCH_BUFFER_CAP: usize = 8;

/// Maximum number of demand reads a prefetched extent may sit unused before
/// expiring as a wasted read (prevents stale guesses from scoring lucky hits).
pub const SIM_PREFETCH_TTL_STEPS: u8 = 4;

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

/// 16-byte direct-mapped Markov transition bucket.
///
/// Tracks the top two predicted successor extents (`next1`, `next2`) for a
/// given `prev_key_tag` along with saturating confidence and hit/miss counters.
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
        (self.conf1 | self.conf2) == 0
    }
}

/// Exactly 4,096-byte zero-LLM Markov prefetch oracle.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchOracle4K {
    pub header: OracleHeader,
    pub buckets: [Bucket; NUM_BUCKETS],
}

// Compile-time layout guarantees.
const _: () = assert!(core::mem::size_of::<OracleHeader>() == 16);
const _: () = assert!(core::mem::size_of::<Bucket>() == 16);
const _: () = assert!(core::mem::size_of::<PrefetchOracle4K>() == ORACLE_SIZE_BYTES);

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
        &self.extents[..(self.count as usize).min(2)]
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
    if b.conf1 < min_conf {
        return Prediction::NONE;
    }
    // Emit a secondary candidate only when strongly reinforced and distinct,
    // preventing speculative 50% waste on rare one-off branches.
    let sec_thr = min_conf.saturating_mul(2).max(4);
    if b.conf2 >= sec_thr && b.next2 != b.next1 && backoff_level == 0 {
        Prediction {
            extents: [b.next1, b.next2],
            count: 2,
        }
    } else {
        Prediction {
            extents: [b.next1, 0],
            count: 1,
        }
    }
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
        // Keep the hotter transition in slot 1.
        if b.conf2 > b.conf1 {
            core::mem::swap(&mut b.next1, &mut b.next2);
            core::mem::swap(&mut b.conf1, &mut b.conf2);
        }
    } else {
        if predicted1 || predicted2 {
            b.misses = b.misses.saturating_add(1);
        }
        // Hysteresis decay on mismatch allows stale transitions to evict.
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

    // Preserve relative ratios without overflowing u8.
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
    // Equivalent to (total - used) / total > WASTE_LIMIT_PCT / 100
    // i.e. used * 100 < total * (100 - WASTE_LIMIT_PCT).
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

    /// Returns `true` when the adaptive waste throttle has backed off to `OFF`.
    #[inline(always)]
    pub const fn is_backed_off(&self) -> bool {
        self.header.cooldown > 0
    }

    /// Current dynamic confidence threshold.
    #[inline(always)]
    pub const fn min_conf(&self) -> u8 {
        self.header.min_conf
    }

    /// O(1) zero-allocation prediction of up to 2 next extents given `prev_extent`.
    ///
    /// Uses 2-choice hashing over the fixed 255-bucket table so boot working sets
    /// near ~50% load factor avoid direct-mapped collision ping-pong.
    #[inline]
    pub fn predict(&self, prev_extent: u32) -> Prediction {
        if self.header.cooldown > 0 {
            return Prediction::NONE;
        }
        let i1 = bucket_index_primary(prev_extent);
        let b1 = &self.buckets[i1];
        if b1.prev_key_tag == prev_extent && !b1.is_empty() {
            return predict_from_bucket(b1, self.header.min_conf, self.header.backoff_level);
        }
        let i2 = bucket_index_secondary(prev_extent, i1);
        let b2 = &self.buckets[i2];
        if b2.prev_key_tag == prev_extent && !b2.is_empty() {
            return predict_from_bucket(b2, self.header.min_conf, self.header.backoff_level);
        }
        Prediction::NONE
    }

    /// O(1) online update for an observed `(prev_extent -> actual_extent)` transition.
    ///
    /// Uses 2-choice placement with saturating counters and hysteresis decay so
    /// transient noise does not thrash hot transitions while sustained regime
    /// changes evict cleanly.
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
        let thr = self.header.min_conf;

        // 1a. Hot path: existing exact match in primary bucket (avoids computing i2).
        if self.buckets[i1].prev_key_tag == prev_extent && !self.buckets[i1].is_empty() {
            update_matched_bucket(&mut self.buckets[i1], actual_extent, thr);
            return;
        }

        // 1b. Compute secondary index only on primary miss.
        let i2 = bucket_index_secondary(prev_extent, i1);
        if self.buckets[i2].prev_key_tag == prev_extent && !self.buckets[i2].is_empty() {
            update_matched_bucket(&mut self.buckets[i2], actual_extent, thr);
            return;
        }

        // 2. Free slot in primary or secondary bucket.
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

        // 3. Both buckets occupied by other keys: decay the weaker one via hysteresis.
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
    ///
    /// When rolling wasted reads exceed `10%`, raises `min_conf` (exponentially)
    /// and backs off to `OFF` with exponential cooldown if waste remains severe
    /// (`> 50%`) or `min_conf` reaches [`MAX_MIN_CONF`].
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
                self.header.backoff_level =
                    self.header.backoff_level.saturating_add(1).min(MAX_BACKOFF_LEVEL);
                let shift = (self.header.backoff_level.saturating_sub(1)) as u32;
                self.header.cooldown = BASE_BACKOFF_COOLDOWN.checked_shl(shift).unwrap_or(u16::MAX);
                self.header.active_probe = 0;
            } else {
                self.header.min_conf = self.header.min_conf.saturating_mul(2).min(MAX_MIN_CONF);
            }
            self.header.rolling_used = 0;
            self.header.rolling_total = 0;
        } else if self.header.active_probe != 0 && self.header.rolling_total >= THROTTLE_WINDOW_MIN * 2 {
            // Probe succeeded within waste budget; gradually restore responsiveness.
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

        for (b, slot) in self.buckets.iter().zip(out[16..].chunks_exact_mut(16)) {
            slot[0..4].copy_from_slice(&b.prev_key_tag.to_le_bytes());
            slot[4..8].copy_from_slice(&b.next1.to_le_bytes());
            slot[8..12].copy_from_slice(&b.next2.to_le_bytes());
            slot[12] = b.conf1;
            slot[13] = b.conf2;
            slot[14] = b.hits;
            slot[15] = b.misses;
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
        for (b, slot) in buckets.iter_mut().zip(bytes[16..].chunks_exact(16)) {
            *b = Bucket {
                prev_key_tag: u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]),
                next1: u32::from_le_bytes([slot[4], slot[5], slot[6], slot[7]]),
                next2: u32::from_le_bytes([slot[8], slot[9], slot[10], slot[11]]),
                conf1: slot[12],
                conf2: slot[13],
                hits: slot[14],
                misses: slot[15],
            };
        }

        Ok(Self { header, buckets })
    }
}

impl Default for PrefetchOracle4K {
    fn default() -> Self {
        Self::new()
    }
}

/// Metrics produced by a cold-NVMe trace replay evaluation.
///
/// NOTE: All numbers come from host-side synthetic or captured extent trace replay
/// (`SIM_DEMAND_FAULT_US` vs `SIM_PREFETCH_HIT_US`), NOT live NVMe hardware timings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayMetrics {
    pub demand_reads: u64,
    pub prefetch_issued: u64,
    pub prefetch_used: u64,
    pub prefetch_wasted: u64,
    pub baseline_us: u64,
    pub oracle_us: u64,
    pub backed_off_steps: u64,
    pub final_min_conf: u8,
    pub final_backoff_level: u8,
}

impl ReplayMetrics {
    pub fn hit_pct(&self) -> f64 {
        if self.demand_reads == 0 {
            return 0.0;
        }
        (self.prefetch_used as f64) * 100.0 / (self.demand_reads as f64)
    }

    pub fn waste_pct(&self) -> f64 {
        if self.prefetch_issued == 0 {
            return 0.0;
        }
        (self.prefetch_wasted as f64) * 100.0 / (self.prefetch_issued as f64)
    }

    pub fn speedup(&self) -> f64 {
        if self.oracle_us == 0 {
            return 0.0;
        }
        (self.baseline_us as f64) / (self.oracle_us as f64)
    }
}

/// Small bounded FIFO buffer holding only prefetched-but-unconsumed extents
/// with a strict step-age TTL so stale predictions expire as wasted reads.
///
/// Demand reads are never inserted here, so `OFF` strictly achieves 0% hits.
struct PrefetchBuffer {
    slots: [u32; SIM_PREFETCH_BUFFER_CAP],
    age: [u8; SIM_PREFETCH_BUFFER_CAP],
    occupied: [bool; SIM_PREFETCH_BUFFER_CAP],
    cursor: usize,
}

impl PrefetchBuffer {
    const fn new() -> Self {
        Self {
            slots: [0; SIM_PREFETCH_BUFFER_CAP],
            age: [0; SIM_PREFETCH_BUFFER_CAP],
            occupied: [false; SIM_PREFETCH_BUFFER_CAP],
            cursor: 0,
        }
    }

    fn contains(&self, extent: u32) -> bool {
        let mut i = 0;
        while i < SIM_PREFETCH_BUFFER_CAP {
            if self.occupied[i] && self.slots[i] == extent {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Ages all occupied prefetched slots by 1 demand read and expires any that
    /// exceed [`SIM_PREFETCH_TTL_STEPS`]. Returns the count of expired unused reads.
    fn tick_and_expire(&mut self) -> u8 {
        let mut expired = 0u8;
        let mut i = 0;
        while i < SIM_PREFETCH_BUFFER_CAP {
            if self.occupied[i] {
                self.age[i] = self.age[i].saturating_add(1);
                if self.age[i] > SIM_PREFETCH_TTL_STEPS {
                    self.occupied[i] = false;
                    self.age[i] = 0;
                    expired = expired.saturating_add(1);
                }
            }
            i += 1;
        }
        expired
    }

    fn consume(&mut self, extent: u32) -> bool {
        let mut i = 0;
        while i < SIM_PREFETCH_BUFFER_CAP {
            if self.occupied[i] && self.slots[i] == extent {
                self.occupied[i] = false;
                self.age[i] = 0;
                return true;
            }
            i += 1;
        }
        false
    }

    /// Inserts a speculative prefetch. Returns `(issued, wasted_eviction)`.
    fn insert(&mut self, extent: u32) -> (u8, u8) {
        if self.contains(extent) {
            return (0, 0);
        }
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % SIM_PREFETCH_BUFFER_CAP;
        let evicted_unused = if self.occupied[idx] { 1 } else { 0 };
        self.slots[idx] = extent;
        self.age[idx] = 0;
        self.occupied[idx] = true;
        (1, evicted_unused)
    }

    fn remaining_unused(&self) -> u64 {
        let mut count = 0u64;
        let mut i = 0;
        while i < SIM_PREFETCH_BUFFER_CAP {
            if self.occupied[i] {
                count += 1;
            }
            i += 1;
        }
        count
    }
}

/// Evaluates `oracle` on `trace` using a bounded prefetch-only buffer.
///
/// Updates `oracle` online during replay if `learn` is `true` (and always feeds
/// the adaptive waste throttle via [`PrefetchOracle4K::record_outcome`]).
pub fn replay_trace(oracle: &mut PrefetchOracle4K, trace: &[u32], learn: bool) -> ReplayMetrics {
    let mut buf = PrefetchBuffer::new();
    let mut demand_reads = 0u64;
    let mut prefetch_issued = 0u64;
    let mut prefetch_used = 0u64;
    let mut prefetch_wasted = 0u64;
    let mut oracle_us = 0u64;
    let mut backed_off_steps = 0u64;

    if trace.len() < 2 {
        return ReplayMetrics {
            demand_reads: trace.len() as u64,
            prefetch_issued: 0,
            prefetch_used: 0,
            prefetch_wasted: 0,
            baseline_us: (trace.len() as u64) * SIM_DEMAND_FAULT_US,
            oracle_us: (trace.len() as u64) * SIM_DEMAND_FAULT_US,
            backed_off_steps: 0,
            final_min_conf: oracle.min_conf(),
            final_backoff_level: oracle.header.backoff_level,
        };
    }

    // First demand read is always a cold fault.
    demand_reads += 1;
    oracle_us += SIM_DEMAND_FAULT_US;
    let mut prev = trace[0];

    // Seed initial prediction after first fault.
    let first_pred = oracle.predict(prev);
    if oracle.is_backed_off() {
        backed_off_steps += 1;
    }
    for &p in first_pred.as_slice() {
        let (ins, evicted) = buf.insert(p);
        prefetch_issued += ins as u64;
        prefetch_wasted += evicted as u64;
        if evicted > 0 {
            oracle.record_outcome(0, evicted);
        }
    }

    for &actual in &trace[1..] {
        demand_reads += 1;
        let hit = buf.consume(actual);
        let expired = buf.tick_and_expire();
        if expired > 0 {
            prefetch_wasted += expired as u64;
            oracle.record_outcome(0, expired);
        }
        if hit {
            prefetch_used += 1;
            oracle_us += SIM_PREFETCH_HIT_US;
            oracle.record_outcome(1, 1);
        } else {
            oracle_us += SIM_DEMAND_FAULT_US;
        }

        if learn {
            oracle.observe(prev, actual);
        } else if oracle.header.cooldown > 0 {
            oracle.header.cooldown -= 1;
            if oracle.header.cooldown == 0 {
                oracle.header.active_probe = 1;
                oracle.header.rolling_used = 0;
                oracle.header.rolling_total = 0;
            }
        }

        prev = actual;
        let pred = oracle.predict(prev);
        if oracle.is_backed_off() {
            backed_off_steps += 1;
        }
        for &p in pred.as_slice() {
            let (ins, evicted) = buf.insert(p);
            prefetch_issued += ins as u64;
            prefetch_wasted += evicted as u64;
            if evicted > 0 {
                oracle.record_outcome(0, evicted);
            }
        }
    }

    // Count prefetches left unused in the buffer at end of trace as wasted.
    let leftover = buf.remaining_unused();
    prefetch_wasted += leftover;
    if leftover > 0 {
        oracle.record_outcome(0, leftover.min(u8::MAX as u64) as u8);
    }

    ReplayMetrics {
        demand_reads,
        prefetch_issued,
        prefetch_used,
        prefetch_wasted,
        baseline_us: demand_reads * SIM_DEMAND_FAULT_US,
        oracle_us,
        backed_off_steps,
        final_min_conf: oracle.min_conf(),
        final_backoff_level: oracle.header.backoff_level,
    }
}

/// Deterministic xorshift64 PRNG for synthetic trace generation (`#![no_std]`).
#[derive(Clone, Copy, Debug)]
pub struct XorShift64(u64);

impl XorShift64 {
    pub const fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn next_range(&mut self, upper: u32) -> u32 {
        (((self.next_u64() as u128) * (upper as u128)) >> 64) as u32
    }
}

#[cfg(feature = "std")]
pub mod synthetic {
    use std::vec::Vec;

    use crate::XorShift64;

    /// Regime 1: Repeatable boot/app-launch extent trace with minor branch jitter.
    pub fn boot_launch_trace(runs: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(runs * 128);
        let mut rng = XorShift64::new(0xB007_1A0C_2026);
        for _ in 0..runs {
            // Core deterministic boot chain (extents 1..=96)
            for e in 1u32..=96 {
                out.push(e);
            }
            // Occasional optional service chunk (2% chance branch)
            if rng.next_range(100) < 2 {
                out.push(900);
                out.push(901);
            }
            // Deterministic app shell init (extents 97..=128)
            for e in 97u32..=128 {
                out.push(e);
            }
        }
        out
    }

    /// Regime 2: Interleaved multi-app launch trace (3 apps launched in interleaved chunks).
    pub fn interleaved_multi_app_trace(rounds: usize) -> Vec<u32> {
        let app_a: Vec<u32> = (1000..1040).collect();
        let app_b: Vec<u32> = (2000..2040).collect();
        let app_c: Vec<u32> = (3000..3040).collect();
        let mut out = Vec::with_capacity(rounds * 120);
        let chunk = 8usize;
        for _ in 0..rounds {
            for c in (0..40).step_by(chunk) {
                out.extend_from_slice(&app_a[c..c + chunk]);
                out.extend_from_slice(&app_b[c..c + chunk]);
                out.extend_from_slice(&app_c[c..c + chunk]);
            }
        }
        out
    }

    /// Regime 3: Uniform-random negative control (no predictable Markov structure).
    pub fn uniform_random_trace(len: usize, domain: u32) -> Vec<u32> {
        let mut rng = XorShift64::new(0xDEAD_BEEF_CAFE_BABE);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(rng.next_range(domain));
        }
        out
    }

    /// Parses an extent trace file (one decimal or `0x`-prefixed hex `u32` per line).
    /// Blank lines and `#` comments are skipped.
    pub fn parse_trace_text(text: &str) -> Result<Vec<u32>, std::string::String> {
        let mut out = Vec::new();
        for (idx, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let val = if let Some(hex) = line
                .strip_prefix("0x")
                .or_else(|| line.strip_prefix("0X"))
            {
                u32::from_str_radix(hex, 16)
            } else {
                line.parse::<u32>()
            }
            .map_err(|e| {
                std::format!("invalid extent ID at line {}: {:?} ({})", idx + 1, line, e)
            })?;
            out.push(val);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_buffer_ttl_wraparound_and_u32_max() {
        let mut buf = PrefetchBuffer::new();
        assert_eq!(buf.insert(u32::MAX), (1, 0));
        // Duplicate insert must be ignored (no double issue or eviction).
        assert_eq!(buf.insert(u32::MAX), (0, 0));
        assert!(buf.contains(u32::MAX));

        // Force age to u8::MAX to prove saturating_add prevents wraparound to 0.
        buf.age[0] = u8::MAX;
        assert_eq!(buf.tick_and_expire(), 1);
        assert!(!buf.occupied[0]);
        assert_eq!(buf.age[0], 0);
        assert!(!buf.consume(u32::MAX));
        assert_eq!(buf.remaining_unused(), 0);

        // Normal TTL step progression: survives through SIM_PREFETCH_TTL_STEPS, expires on +1.
        assert_eq!(buf.insert(0), (1, 0));
        for _ in 0..SIM_PREFETCH_TTL_STEPS {
            assert_eq!(buf.tick_and_expire(), 0);
            assert!(buf.contains(0));
        }
        assert_eq!(buf.tick_and_expire(), 1);
        assert!(!buf.contains(0));
    }

    #[test]
    fn bucket_index_secondary_is_distinct_and_in_bounds() {
        for k in [0u32, 1, 42, 0xA5A5_5A5A, u32::MAX - 1, u32::MAX] {
            let i1 = bucket_index_primary(k);
            let i2 = bucket_index_secondary(k, i1);
            assert!(i1 < NUM_BUCKETS);
            assert!(i2 < NUM_BUCKETS);
            assert_ne!(i1, i2);
        }
        // Explicitly hit the raw == primary collision fallback at NUM_BUCKETS - 1 -> wraps to 0.
        let last = NUM_BUCKETS - 1;
        let colliding_last = (0..100_000u32)
            .find(|&k| {
                let raw = ((splitmix32(k ^ 0xA5A5_5A5A) as u64).wrapping_mul(NUM_BUCKETS as u64)
                    >> 32) as usize;
                raw == last
            })
            .expect("find key with secondary raw == NUM_BUCKETS - 1");
        assert_eq!(bucket_index_secondary(colliding_last, last), 0);
    }

    #[test]
    fn predict_from_bucket_matches_saturating_mul_for_all_u8_min_conf() {
        let b = Bucket {
            prev_key_tag: 7,
            next1: 11,
            next2: 13,
            conf1: 200,
            conf2: 150,
            hits: 0,
            misses: 0,
        };
        for backoff_level in [0u8, 1u8] {
            for mc in 0..=u8::MAX {
                let got = predict_from_bucket(&b, mc, backoff_level);
                let expected_count = match (backoff_level, mc) {
                    (0, 0..=75) => 2,
                    (0, 76..=200) => 1,
                    (0, 201..=255) => 0,
                    (_, 0..=200) => 1,
                    (_, 201..=255) => 0,
                };
                assert_eq!(
                    got.count, expected_count,
                    "mismatch at backoff_level={backoff_level} min_conf={mc}"
                );
            }
        }
    }

    #[test]
    fn prediction_as_slice_clamps_out_of_range_count() {
        let p = Prediction {
            extents: [11, 22],
            count: 99,
        };
        assert_eq!(p.as_slice(), &[11, 22]);
    }
}
