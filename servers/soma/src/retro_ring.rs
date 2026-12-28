// SPDX-License-Identifier: GPL-3.0-only
//! Fixed-size `#![no_std]` retroactive loop-closure ring (`Memor` §4.4 / Fig. 6, `WB-M3b`).
//!
//! Stores the last [`RETRO_RING_CAP`] (`128`) latent state estimates with incremental drift
//! variance and anchor hashes in a contiguous ring buffer (`<= 12 KiB`, compile-time asserted).
//! [`RetroactiveLoopRing::close_loop`] performs a zero-allocation, precision-weighted
//! Rauch-Tung-Striebel (RTS) / cumulative-variance backward correction across `[anchor..=now]`
//! without global bundle adjustment.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use core::mem::size_of;

use crate::error::SomaDaemonError;

/// Fixed capacity of [`RetroactiveLoopRing`] (power of two for mask indexing).
pub const RETRO_RING_CAP: usize = 128;
/// Latent state dimension matching `Stratum0Jepa::D_Z` (`16`).
pub const RETRO_DIM: usize = 16;

const RING_MASK: usize = RETRO_RING_CAP - 1;
const _: () = assert!(RETRO_RING_CAP.is_power_of_two());
const _: () = assert!(RETRO_RING_CAP >= 2);

/// Single ring slot storing an estimated latent state and its incremental step variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetroEntry {
    pub epoch: u64,
    pub anchor_hash: u64,
    pub z_est: [f32; RETRO_DIM],
    pub variance: f32,
}

impl RetroEntry {
    const ZERO: Self = Self {
        epoch: 0,
        anchor_hash: 0,
        z_est: [0.0_f32; RETRO_DIM],
        variance: 0.0_f32,
    };
}

/// Summary returned by [`RetroactiveLoopRing::close_loop`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopClosureReport {
    /// Number of ring entries in `[anchor..=now]`.
    pub span_len: usize,
    /// Closure residual L2 norm `||observed_anchor_z - z_est[now]||_2` before correction.
    pub pre_closure_l2: f32,
    /// Closure residual L2 norm `||observed_anchor_z - z_est[now]||_2` after correction.
    pub post_closure_l2: f32,
    /// Maximum per-entry correction L2 norm `||z_after - z_before||_2` applied in the span.
    pub max_entry_correction_l2: f32,
    /// Number of entries updated (`span_len - 1` when `span_len >= 2`, else `1`).
    pub corrected_entries: usize,
    /// `true` iff the requested anchor epoch had been evicted off the oldest edge of the ring
    /// and fallback to the oldest retained window entry occurred.
    pub anchor_evicted: bool,
}

/// Zero-heap-on-hot-path retroactive RTS loop-closure ring (`<= 12 KiB`).
#[derive(Clone, Debug, PartialEq)]
pub struct RetroactiveLoopRing {
    entries: [RetroEntry; RETRO_RING_CAP],
    head: usize,
    len: usize,
}

const _: () = assert!(size_of::<RetroactiveLoopRing>() <= 12_288);

impl Default for RetroactiveLoopRing {
    fn default() -> Self {
        Self::new()
    }
}

impl RetroactiveLoopRing {
    /// Construct an empty ring buffer with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [RetroEntry::ZERO; RETRO_RING_CAP],
            head: 0,
            len: 0,
        }
    }

    /// Number of populated entries (`0..=RETRO_RING_CAP`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no entries are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fixed ring capacity ([`RETRO_RING_CAP`]).
    #[inline]
    pub const fn capacity(&self) -> usize {
        RETRO_RING_CAP
    }

    /// Reset the ring to empty without allocating.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Append a latent estimate into the rolling window, overwriting the oldest entry when full.
    ///
    /// Enforces strictly increasing `epoch` values relative to the latest retained entry so every
    /// active window slot has a unique epoch and [`Self::get`], [`Self::close_loop`], and eviction
    /// detection stay strictly consistent. Atomically rejects duplicate or non-monotonic epochs,
    /// `NaN`, `±Inf`, zero, or negative `variance`, and any non-finite coordinate in `z_est`
    /// without mutating the ring or allocating on the happy path.
    #[inline]
    pub fn push(
        &mut self,
        epoch: u64,
        z_est: [f32; RETRO_DIM],
        variance: f32,
        anchor_hash: u64,
    ) -> Result<(), SomaDaemonError> {
        if !(variance > 0.0 && variance.is_finite()) {
            return Err(SomaDaemonError::CraftConflict(format!(
                "retro ring variance must be finite and > 0, got {variance}"
            )));
        }
        if !all_finite(&z_est) {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "retro ring z_est contains non-finite coordinate",
            )));
        }
        if let Some(last) = self.latest() {
            if epoch <= last.epoch {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "retro ring epoch must be strictly increasing (got {epoch}, latest {})",
                    last.epoch
                )));
            }
        }
        let slot = self.head;
        self.entries[slot] = RetroEntry {
            epoch,
            anchor_hash,
            z_est,
            variance,
        };
        self.head = (slot + 1) & RING_MASK;
        if self.len < RETRO_RING_CAP {
            self.len += 1;
        }
        Ok(())
    }

    /// Return the newest stored entry, if non-empty.
    #[inline]
    pub fn latest(&self) -> Option<&RetroEntry> {
        if self.len == 0 {
            return None;
        }
        let newest = (self.head + RETRO_RING_CAP - 1) & RING_MASK;
        Some(&self.entries[newest])
    }

    /// Look up an entry by `epoch`, scanning newest-to-oldest.
    #[inline]
    pub fn get(&self, epoch: u64) -> Option<&RetroEntry> {
        for off in 0..self.len {
            let slot = (self.head + RETRO_RING_CAP - 1 - off) & RING_MASK;
            let entry = &self.entries[slot];
            if entry.epoch == epoch {
                return Some(entry);
            }
        }
        None
    }

    /// Return the earliest epoch in the active window matching `anchor_hash` (if non-zero).
    #[inline]
    pub fn find_anchor_epoch(&self, anchor_hash: u64) -> Option<u64> {
        if anchor_hash == 0 {
            return None;
        }
        let oldest = self.oldest_slot();
        for off in 0..self.len {
            let slot = (oldest + off) & RING_MASK;
            let entry = &self.entries[slot];
            if entry.anchor_hash == anchor_hash {
                return Some(entry.epoch);
            }
        }
        None
    }

    /// Iterate over active window entries from oldest to newest.
    #[inline]
    pub fn iter_window(&self) -> RetroWindowIter<'_> {
        RetroWindowIter {
            entries: &self.entries,
            oldest: self.oldest_slot(),
            front: 0,
            back: self.len,
        }
    }

    /// Perform a precision-weighted retroactive RTS correction across `[anchor..=now]`.
    ///
    /// Resolves `anchor_idx_or_epoch` by scanning newest-to-oldest (matching [`Self::get`];
    /// [`Self::push`] also enforces strictly increasing epochs so active epochs are unique). If
    /// `anchor_idx_or_epoch` is strictly older than the oldest retained slot (evicted by rolling
    /// overwrite), falls back to the oldest retained slot and sets
    /// [`LoopClosureReport::anchor_evicted`] to `true`. Unknown epochs inside or newer than the
    /// active window return [`SomaDaemonError::NotFound`] without mutating the ring.
    ///
    /// For a random-walk drift chain with step variances `q_k` and closure measurement variance `R`:
    /// - `P_0 = 0` (anchor pinned when `span_len >= 2`; `P_0 = q_0` when `span_len == 1`),
    /// - `P_k = sum_{j=1..=k} q_j`,
    /// - `alpha_k = P_k / (P_L + R)`,
    /// - `z_est[k] += alpha_k * (observed_anchor_z - z_est[now])`,
    /// - `q_k <- max(q_k * R / (P_L + R), f32::MIN_POSITIVE)` (exact posterior contraction).
    ///
    /// Performs zero heap allocation on the happy path and atomically validates every updated
    /// state coordinate and output norm BEFORE mutating any ring entry.
    pub fn close_loop(
        &mut self,
        anchor_idx_or_epoch: u64,
        observed_anchor_z: &[f32; RETRO_DIM],
        obs_variance: f32,
    ) -> Result<LoopClosureReport, SomaDaemonError> {
        if self.len == 0 {
            return Err(SomaDaemonError::NotFound(String::from(
                "retro ring is empty",
            )));
        }
        if !(obs_variance > 0.0 && obs_variance.is_finite()) {
            return Err(SomaDaemonError::CraftConflict(format!(
                "loop closure obs_variance must be finite and > 0, got {obs_variance}"
            )));
        }
        if !all_finite(observed_anchor_z) {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "loop closure observed_anchor_z contains non-finite coordinate",
            )));
        }

        let oldest = self.oldest_slot();
        let newest = (self.head + RETRO_RING_CAP - 1) & RING_MASK;

        // Scan newest-to-oldest to stay aligned with `Self::get` (`push` enforces strict monotonicity).
        let mut found_offset: Option<usize> = None;
        for off in (0..self.len).rev() {
            let slot = (oldest + off) & RING_MASK;
            if self.entries[slot].epoch == anchor_idx_or_epoch {
                found_offset = Some(off);
                break;
            }
        }
        let (anchor_offset, anchor_evicted) = match found_offset {
            Some(off) => (off, false),
            None => {
                let oldest_epoch = self.entries[oldest].epoch;
                let newest_epoch = self.entries[newest].epoch;
                if anchor_idx_or_epoch < oldest_epoch && anchor_idx_or_epoch < newest_epoch {
                    (0, true)
                } else {
                    return Err(SomaDaemonError::NotFound(format!(
                        "loop closure anchor epoch {anchor_idx_or_epoch} not found in active window [{oldest_epoch}..={newest_epoch}]"
                    )));
                }
            }
        };
        let anchor_slot = (oldest + anchor_offset) & RING_MASK;
        let span_len = self.len - anchor_offset;

        let z_now_before = self.entries[newest].z_est;
        let mut delta = [0.0_f32; RETRO_DIM];
        for d in 0..RETRO_DIM {
            let diff = observed_anchor_z[d] - z_now_before[d];
            if !diff.is_finite() {
                return Err(SomaDaemonError::CraftConflict(String::from(
                    "loop closure residual overflowed to non-finite value",
                )));
            }
            delta[d] = diff;
        }
        let pre_closure_l2 = l2_norm_f32(&delta);
        if !pre_closure_l2.is_finite() {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "loop closure residual norm overflowed to non-finite value",
            )));
        }

        // Stack-only cumulative drift variance (512 B, zero heap allocation).
        let mut cum_var = [0.0_f32; RETRO_RING_CAP];
        let start_k = if span_len >= 2 { 1 } else { 0 };
        let total_var = if span_len == 1 {
            let v0 = self.entries[newest].variance;
            cum_var[0] = v0;
            v0 + obs_variance
        } else {
            let mut acc = 0.0_f32;
            for k in 1..span_len {
                let slot = (anchor_slot + k) & RING_MASK;
                acc += self.entries[slot].variance;
                cum_var[k] = acc;
            }
            acc + obs_variance
        };
        if !(total_var > 0.0 && total_var.is_finite()) {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "loop closure cumulative variance overflowed or non-positive",
            )));
        }
        let inv_total = 1.0_f32 / total_var;
        let var_shrink = obs_variance * inv_total;
        if !inv_total.is_finite() || !var_shrink.is_finite() {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "loop closure inverse variance is non-finite",
            )));
        }

        // Pre-validate every updated `z_est` and posterior variance BEFORE mutating `self.entries`
        // so any overflow (e.g. `±1e38` state + huge residual) aborts atomically with zero writes.
        for k in start_k..span_len {
            let alpha = cum_var[k] * inv_total;
            let slot = (anchor_slot + k) & RING_MASK;
            let entry = &self.entries[slot];
            let mut ok = alpha.is_finite() && (entry.variance * var_shrink).is_finite();
            for d in 0..RETRO_DIM {
                let next_z = entry.z_est[d] + alpha * delta[d];
                ok &= next_z.is_finite();
            }
            if !ok {
                return Err(SomaDaemonError::CraftConflict(String::from(
                    "loop closure state update overflowed to non-finite value",
                )));
            }
        }

        // Pre-validate post-closure residuals and report norms before committing.
        let alpha_now = cum_var[span_len - 1] * inv_total;
        let mut post_diff = [0.0_f32; RETRO_DIM];
        let mut corr_diff = [0.0_f32; RETRO_DIM];
        for d in 0..RETRO_DIM {
            let z_after = z_now_before[d] + alpha_now * delta[d];
            let r = observed_anchor_z[d] - z_after;
            let c = z_after - z_now_before[d];
            if !r.is_finite() || !c.is_finite() {
                return Err(SomaDaemonError::CraftConflict(String::from(
                    "loop closure post-update residual overflowed to non-finite value",
                )));
            }
            post_diff[d] = r;
            corr_diff[d] = c;
        }
        let post_closure_l2 = l2_norm_f32(&post_diff);
        let max_entry_correction_l2 = l2_norm_f32(&corr_diff);
        if !post_closure_l2.is_finite() || !max_entry_correction_l2.is_finite() {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "loop closure post-update norm overflowed to non-finite value",
            )));
        }

        // Infallible commit: backward RTS gain telescopes to `alpha_k = P_k / (P_L + R)`.
        for k in start_k..span_len {
            let alpha = cum_var[k] * inv_total;
            let slot = (anchor_slot + k) & RING_MASK;
            let entry = &mut self.entries[slot];
            for d in 0..RETRO_DIM {
                entry.z_est[d] += alpha * delta[d];
            }
            let next_var = entry.variance * var_shrink;
            entry.variance = if next_var > f32::MIN_POSITIVE {
                next_var
            } else {
                f32::MIN_POSITIVE
            };
        }

        Ok(LoopClosureReport {
            span_len,
            pre_closure_l2,
            post_closure_l2,
            max_entry_correction_l2,
            corrected_entries: span_len - start_k,
            anchor_evicted,
        })
    }

    #[inline]
    const fn oldest_slot(&self) -> usize {
        (self.head + RETRO_RING_CAP - self.len) & RING_MASK
    }
}

/// Oldest-to-newest iterator over active entries in a [`RetroactiveLoopRing`].
pub struct RetroWindowIter<'a> {
    entries: &'a [RetroEntry; RETRO_RING_CAP],
    oldest: usize,
    front: usize,
    back: usize,
}

impl<'a> Iterator for RetroWindowIter<'a> {
    type Item = &'a RetroEntry;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let slot = (self.oldest + self.front) & RING_MASK;
        self.front += 1;
        Some(&self.entries[slot])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl<'a> DoubleEndedIterator for RetroWindowIter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        let slot = (self.oldest + self.back) & RING_MASK;
        Some(&self.entries[slot])
    }
}

impl<'a> ExactSizeIterator for RetroWindowIter<'a> {}

#[inline]
fn all_finite(xs: &[f32; RETRO_DIM]) -> bool {
    for &x in xs {
        if !x.is_finite() {
            return false;
        }
    }
    true
}

#[inline]
fn l2_norm_f32(xs: &[f32; RETRO_DIM]) -> f32 {
    let mut sq = 0.0_f32;
    for &x in xs {
        sq += x * x;
    }
    if sq.is_finite() && sq > f32::MIN_POSITIVE {
        return sqrt_f32(sq);
    }
    // Overflow- and underflow-safe scaled L2 norm fallback for zero, subnormal, or extreme vectors.
    let mut max_abs = 0.0_f32;
    for &x in xs {
        if !x.is_finite() {
            return f32::INFINITY;
        }
        let a = if x < 0.0 { -x } else { x };
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut scaled_sq = 0.0_f32;
    for &x in xs {
        let s = x / max_abs;
        scaled_sq += s * s;
    }
    max_abs * sqrt_f32(scaled_sq)
}

/// Pure-Rust `#![no_std]` IEEE-754 `f32` square root (handles subnormals, `NaN`, and `Inf`).
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    let (xs, scale) = if x < 1.175_494_4e-38_f32 {
        (x * 16_777_216.0, 1.0 / 4_096.0)
    } else {
        (x, 1.0)
    };
    let mut y = f32::from_bits((xs.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y = 0.5 * (y + xs / y);
    y * scale
}
