// SPDX-License-Identifier: GPL-3.0-only
//! Fixed-capacity tamper-evident hash-chained security audit ring (`#![no_std]`).
//!
//! Zero heap allocation: `AuditRing<const N: usize>` stores up to `N` recent
//! `AuditEntry` records in a circular buffer where every entry's SHA-256 digest
//! chains from the previous entry's hash (`prev_hash`). `verify_chain()` walks
//! the retained ring from its eviction anchor and detects any in-place
//! modification, deletion, or reordering.

/// Genesis chain digest used as `prev_hash` for sequence number 1.
pub const GENESIS_HASH: [u8; 32] = [0u8; 32];

/// Security-relevant action recorded in the Collar audit ring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AuditAction {
    FsAccess = 1,
    NetConnect = 2,
    LeaseGrant = 3,
    LeaseUse = 4,
    LeaseRevoke = 5,
    LeaseExpire = 6,
    ProfileRegister = 7,
    ProfilePrune = 8,
    PolicyViolation = 9,
}

impl AuditAction {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Enforcement decision recorded for an audited action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AuditDecision {
    Allow = 1,
    Deny = 2,
    Revoke = 3,
}

impl AuditDecision {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// One hash-chained security audit record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuditEntry {
    /// Strictly monotonic sequence number starting at 1.
    pub seq: u64,
    /// Monotonic or wall-clock timestamp in seconds.
    pub timestamp: u64,
    /// Application / protection-domain identifier.
    pub app_id: u32,
    /// Action category.
    pub action: AuditAction,
    /// Policy decision.
    pub decision: AuditDecision,
    /// SHA-256 digest of the action detail (path, domain:port, device, etc.).
    pub detail_hash: [u8; 32],
    /// SHA-256 `entry_hash` of sequence `seq - 1` (or `GENESIS_HASH` for `seq == 1`).
    pub prev_hash: [u8; 32],
    /// SHA-256 digest committing to all fields above.
    pub entry_hash: [u8; 32],
}

impl AuditEntry {
    const EMPTY: Self = Self {
        seq: 0,
        timestamp: 0,
        app_id: 0,
        action: AuditAction::FsAccess,
        decision: AuditDecision::Deny,
        detail_hash: [0u8; 32],
        prev_hash: [0u8; 32],
        entry_hash: [0u8; 32],
    };

    /// Recompute the SHA-256 digest over this entry's canonical binary layout.
    #[inline]
    pub fn compute_hash(&self) -> [u8; 32] {
        compute_audit_entry_hash_fast(
            &self.prev_hash,
            self.seq,
            self.timestamp,
            self.app_id,
            self.action.as_u8(),
            self.decision.as_u8(),
            &self.detail_hash,
        )
    }
}

/// Fast 2-block specialized SHA-256 over the fixed 107-byte canonical
/// `sexos.collar.audit.v1` layout (zero streaming/buffer overhead).
#[inline]
pub(crate) fn compute_audit_entry_hash_fast(
    prev_hash: &[u8; 32],
    seq: u64,
    timestamp: u64,
    app_id: u32,
    action_code: u8,
    decision_code: u8,
    detail_hash: &[u8; 32],
) -> [u8; 32] {
    // Total message length = 21 + 32 + 8 + 8 + 4 + 2 + 32 = 107 bytes = 856 bits.
    // Fits in exactly two 64-byte SHA-256 blocks.
    let seq_le = seq.to_le_bytes();
    let ts_le = timestamp.to_le_bytes();
    let app_le = app_id.to_le_bytes();

    let mut b0 = [0u8; 64];
    b0[0..21].copy_from_slice(b"sexos.collar.audit.v1");
    b0[21..53].copy_from_slice(prev_hash);
    b0[53..61].copy_from_slice(&seq_le);
    b0[61..64].copy_from_slice(&ts_le[0..3]);

    let mut b1 = [0u8; 64];
    b1[0..5].copy_from_slice(&ts_le[3..8]);
    b1[5..9].copy_from_slice(&app_le);
    b1[9] = action_code;
    b1[10] = decision_code;
    b1[11..43].copy_from_slice(detail_hash);
    b1[43] = 0x80;
    // b1[44..56] are already 0; bit length = 107 * 8 = 856 = 0x0358.
    b1[62] = 0x03;
    b1[63] = 0x58;

    let mut state = Sha256::INIT;
    Sha256::compress_state(&mut state, &b0);
    Sha256::compress_state(&mut state, &b1);

    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Fast single-block SHA-256 for short payloads (`len <= 55` bytes).
#[inline]
pub(crate) fn sha256_short_block(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() <= 55);
    let mut block = [0u8; 64];
    let len = data.len();
    block[..len].copy_from_slice(data);
    block[len] = 0x80;
    let bit_len = (len as u64) * 8;
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    let mut state = Sha256::INIT;
    Sha256::compress_state(&mut state, &block);
    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Integrity violation reported by [`AuditRing::verify_chain`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AuditVerifyError {
    /// Ring metadata (`len` vs `next_seq`/`anchor_seq`) is inconsistent.
    MetadataMismatch,
    /// An entry's sequence number does not match its expected position in the chain.
    SequenceMismatch {
        index: usize,
        expected: u64,
        found: u64,
    },
    /// An entry's `prev_hash` does not match the preceding entry's `entry_hash`.
    BrokenLink { seq: u64 },
    /// An entry's stored `entry_hash` does not match its recomputed SHA-256 digest.
    HashMismatch { seq: u64 },
    /// The ring's recorded `tail_hash` does not match the newest entry's `entry_hash`.
    TailMismatch,
}

/// Fixed-capacity `#![no_std]` tamper-evident hash-chained security audit ring.
#[derive(Clone, Debug)]
pub struct AuditRing<const N: usize> {
    slots: [AuditEntry; N],
    write_pos: usize,
    len: usize,
    next_seq: u64,
    anchor_seq: u64,
    anchor_prev_hash: [u8; 32],
    tail_hash: [u8; 32],
}

impl<const N: usize> AuditRing<N> {
    /// Construct an empty audit ring of capacity `N`.
    pub const fn new() -> Self {
        Self {
            slots: [AuditEntry::EMPTY; N],
            write_pos: 0,
            len: 0,
            next_seq: 1,
            anchor_seq: 1,
            anchor_prev_hash: GENESIS_HASH,
            tail_hash: GENESIS_HASH,
        }
    }

    pub const fn capacity(&self) -> usize {
        N
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total number of entries ever recorded (including evicted entries).
    pub const fn total_recorded(&self) -> u64 {
        self.next_seq - 1
    }

    /// Current head digest of the hash chain (`GENESIS_HASH` when empty).
    pub const fn tail_hash(&self) -> [u8; 32] {
        self.tail_hash
    }

    /// Sequence number of the oldest entry currently retained in the ring.
    pub const fn anchor_seq(&self) -> u64 {
        self.anchor_seq
    }

    /// Append a new entry, hashing `detail` with SHA-256 into `detail_hash`.
    pub fn record(
        &mut self,
        timestamp: u64,
        app_id: u32,
        action: AuditAction,
        decision: AuditDecision,
        detail: &[u8],
    ) -> AuditEntry {
        let detail_hash = sha256(detail);
        self.record_with_detail_hash(timestamp, app_id, action, decision, detail_hash)
    }

    /// Append a new entry with a precomputed `detail_hash`.
    pub fn record_with_detail_hash(
        &mut self,
        timestamp: u64,
        app_id: u32,
        action: AuditAction,
        decision: AuditDecision,
        detail_hash: [u8; 32],
    ) -> AuditEntry {
        let seq = self.next_seq;
        let prev_hash = self.tail_hash;
        let mut entry = AuditEntry {
            seq,
            timestamp,
            app_id,
            action,
            decision,
            detail_hash,
            prev_hash,
            entry_hash: [0u8; 32],
        };
        entry.entry_hash = entry.compute_hash();

        self.next_seq = self.next_seq.saturating_add(1);
        self.tail_hash = entry.entry_hash;

        if N == 0 {
            self.anchor_seq = self.next_seq;
            self.anchor_prev_hash = self.tail_hash;
            return entry;
        }

        if self.len == N {
            // Evicting the oldest entry at `write_pos`: advance the chain anchor
            // to commit to the evicted entry's hash and next sequence number.
            let evicted = self.slots[self.write_pos];
            self.anchor_prev_hash = evicted.entry_hash;
            self.anchor_seq = evicted.seq.saturating_add(1);
        } else {
            self.len += 1;
        }

        self.slots[self.write_pos] = entry;
        let next_pos = self.write_pos + 1;
        self.write_pos = if next_pos == N { 0 } else { next_pos };
        entry
    }

    #[inline]
    const fn oldest_slot(&self) -> usize {
        if self.write_pos >= self.len {
            self.write_pos - self.len
        } else {
            self.write_pos + N - self.len
        }
    }

    /// Return the entry at `logical_index` (`0` = oldest retained, `len - 1` = newest).
    #[inline]
    pub fn get(&self, logical_index: usize) -> Option<&AuditEntry> {
        let idx = self.slot_index(logical_index)?;
        Some(&self.slots[idx])
    }

    /// Return the most recently recorded entry, if any.
    #[inline]
    pub fn latest(&self) -> Option<&AuditEntry> {
        if self.len == 0 || N == 0 {
            None
        } else {
            let idx = if self.write_pos == 0 {
                N - 1
            } else {
                self.write_pos - 1
            };
            Some(&self.slots[idx])
        }
    }

    /// Iterate over retained entries from oldest to newest.
    pub fn iter(&self) -> AuditIter<'_, N> {
        AuditIter {
            ring: self,
            index: 0,
        }
    }

    /// Walk the entire retained ring from oldest to newest and verify:
    /// 1. Metadata consistency (`len`, `anchor_seq`, `next_seq`).
    /// 2. Strict sequence continuity (`anchor_seq .. next_seq`).
    /// 3. Cryptographic hash-chain linkage (`entry.prev_hash == expected_prev`).
    /// 4. Entry digest integrity (`entry.compute_hash() == entry.entry_hash`).
    /// 5. Tail digest consistency (`last.entry_hash == self.tail_hash`).
    pub fn verify_chain(&self) -> Result<(), AuditVerifyError> {
        if self.len > N {
            return Err(AuditVerifyError::MetadataMismatch);
        }
        let expected_len = self.next_seq.saturating_sub(self.anchor_seq);
        if expected_len != self.len as u64 {
            return Err(AuditVerifyError::MetadataMismatch);
        }
        if self.len == 0 {
            if self.tail_hash != self.anchor_prev_hash {
                return Err(AuditVerifyError::TailMismatch);
            }
            return Ok(());
        }

        let mut expected_seq = self.anchor_seq;
        let mut expected_prev = self.anchor_prev_hash;
        let mut slot = self.oldest_slot();

        for i in 0..self.len {
            let entry = &self.slots[slot];
            slot += 1;
            if slot == N {
                slot = 0;
            }
            if entry.seq != expected_seq {
                return Err(AuditVerifyError::SequenceMismatch {
                    index: i,
                    expected: expected_seq,
                    found: entry.seq,
                });
            }
            if entry.prev_hash != expected_prev {
                return Err(AuditVerifyError::BrokenLink { seq: entry.seq });
            }
            if entry.compute_hash() != entry.entry_hash {
                return Err(AuditVerifyError::HashMismatch { seq: entry.seq });
            }
            expected_prev = entry.entry_hash;
            expected_seq = expected_seq.saturating_add(1);
        }

        if expected_prev != self.tail_hash || expected_seq != self.next_seq {
            return Err(AuditVerifyError::TailMismatch);
        }
        Ok(())
    }

    #[inline]
    fn slot_index(&self, logical_index: usize) -> Option<usize> {
        if logical_index >= self.len || N == 0 {
            return None;
        }
        let oldest = self.oldest_slot();
        let sum = oldest + logical_index;
        Some(if sum >= N { sum - N } else { sum })
    }

    /// Return a mutable reference to the raw slot at `logical_index` without
    /// updating the hash chain. Strictly for tamper-detection proofs and tests.
    #[doc(hidden)]
    pub fn entry_mut_unchecked(&mut self, logical_index: usize) -> Option<&mut AuditEntry> {
        let idx = self.slot_index(logical_index)?;
        Some(&mut self.slots[idx])
    }

    /// Swap two raw ring slots without updating the hash chain. Strictly for
    /// tamper-detection proofs and tests.
    #[doc(hidden)]
    pub fn swap_entries_unchecked(&mut self, a: usize, b: usize) {
        if let (Some(ia), Some(ib)) = (self.slot_index(a), self.slot_index(b)) {
            self.slots.swap(ia, ib);
        }
    }

    /// Silently drop the newest slot without updating `next_seq` or `tail_hash`.
    /// Strictly for tamper-detection proofs and tests.
    #[doc(hidden)]
    pub fn drop_latest_unchecked(&mut self) {
        if self.len > 0 && N > 0 {
            self.len -= 1;
            self.write_pos = if self.write_pos == 0 {
                N - 1
            } else {
                self.write_pos - 1
            };
        }
    }
}

impl<const N: usize> Default for AuditRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Chronological iterator over retained entries in an [`AuditRing`].
pub struct AuditIter<'a, const N: usize> {
    ring: &'a AuditRing<N>,
    index: usize,
}

impl<'a, const N: usize> Iterator for AuditIter<'a, N> {
    type Item = &'a AuditEntry;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.ring.get(self.index)?;
        self.index += 1;
        Some(item)
    }
}

/// Pure `#![no_std]` FIPS 180-4 SHA-256 streaming hasher.
#[derive(Clone, Copy)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub const fn new() -> Self {
        Self {
            state: Self::INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = core::cmp::min(64 - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_state(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }

        let chunks = data.chunks_exact(64);
        let rem = chunks.remainder();
        for chunk in chunks {
            if let Ok(block) = <&[u8; 64]>::try_from(chunk) {
                Self::compress_state(&mut self.state, block);
            }
        }

        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    #[inline]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress_state(&mut self.state, &self.buf);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_state(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress_state(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 16];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        macro_rules! sha_round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let t1 = $h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add($k)
                    .wrapping_add($w);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                let t2 = s0.wrapping_add(maj);
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(t2);
            }};
        }

        macro_rules! expand {
            ($i:expr) => {{
                let w15 = w[($i + 1) & 15];
                let w2 = w[($i + 14) & 15];
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                let nw = w[$i & 15]
                    .wrapping_add(s0)
                    .wrapping_add(w[($i + 9) & 15])
                    .wrapping_add(s1);
                w[$i & 15] = nw;
                nw
            }};
        }

        sha_round!(a, b, c, d, e, f, g, h, Self::K[0], w[0]);
        sha_round!(h, a, b, c, d, e, f, g, Self::K[1], w[1]);
        sha_round!(g, h, a, b, c, d, e, f, Self::K[2], w[2]);
        sha_round!(f, g, h, a, b, c, d, e, Self::K[3], w[3]);
        sha_round!(e, f, g, h, a, b, c, d, Self::K[4], w[4]);
        sha_round!(d, e, f, g, h, a, b, c, Self::K[5], w[5]);
        sha_round!(c, d, e, f, g, h, a, b, Self::K[6], w[6]);
        sha_round!(b, c, d, e, f, g, h, a, Self::K[7], w[7]);
        sha_round!(a, b, c, d, e, f, g, h, Self::K[8], w[8]);
        sha_round!(h, a, b, c, d, e, f, g, Self::K[9], w[9]);
        sha_round!(g, h, a, b, c, d, e, f, Self::K[10], w[10]);
        sha_round!(f, g, h, a, b, c, d, e, Self::K[11], w[11]);
        sha_round!(e, f, g, h, a, b, c, d, Self::K[12], w[12]);
        sha_round!(d, e, f, g, h, a, b, c, Self::K[13], w[13]);
        sha_round!(c, d, e, f, g, h, a, b, Self::K[14], w[14]);
        sha_round!(b, c, d, e, f, g, h, a, Self::K[15], w[15]);

        let mut r = 16usize;
        while r < 64 {
            let w0 = expand!(r);
            sha_round!(a, b, c, d, e, f, g, h, Self::K[r], w0);
            let w1 = expand!(r + 1);
            sha_round!(h, a, b, c, d, e, f, g, Self::K[r + 1], w1);
            let w2 = expand!(r + 2);
            sha_round!(g, h, a, b, c, d, e, f, Self::K[r + 2], w2);
            let w3 = expand!(r + 3);
            sha_round!(f, g, h, a, b, c, d, e, Self::K[r + 3], w3);
            let w4 = expand!(r + 4);
            sha_round!(e, f, g, h, a, b, c, d, Self::K[r + 4], w4);
            let w5 = expand!(r + 5);
            sha_round!(d, e, f, g, h, a, b, c, Self::K[r + 5], w5);
            let w6 = expand!(r + 6);
            sha_round!(c, d, e, f, g, h, a, b, Self::K[r + 6], w6);
            let w7 = expand!(r + 7);
            sha_round!(b, c, d, e, f, g, h, a, Self::K[r + 7], w7);
            r += 8;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// One-shot SHA-256 digest helper.
#[inline]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    if data.len() <= 55 {
        return sha256_short_block(data);
    }
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_test_vectors() {
        // SHA-256("")
        assert_eq!(
            sha256(b""),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55,
            ]
        );
        // SHA-256("abc")
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn audit_ring_chains_entries_and_verifies_across_wraparound() {
        let mut ring = AuditRing::<4>::new();
        assert_eq!(ring.verify_chain(), Ok(()));
        assert!(ring.is_empty());

        let e1 = ring.record(100, 10, AuditAction::FsAccess, AuditDecision::Allow, b"/a");
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.prev_hash, GENESIS_HASH);

        let e2 = ring.record(101, 10, AuditAction::NetConnect, AuditDecision::Deny, b"x");
        assert_eq!(e2.seq, 2);
        assert_eq!(e2.prev_hash, e1.entry_hash);

        let _e3 = ring.record(102, 11, AuditAction::LeaseGrant, AuditDecision::Allow, b"cam");
        let _e4 = ring.record(103, 11, AuditAction::LeaseUse, AuditDecision::Allow, b"cam");
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.verify_chain(), Ok(()));

        // Wrap around twice (evicting seq 1 and seq 2)
        let _e5 = ring.record(104, 11, AuditAction::LeaseRevoke, AuditDecision::Revoke, b"cam");
        let e6 = ring.record(105, 12, AuditAction::PolicyViolation, AuditDecision::Deny, b"..");
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.total_recorded(), 6);
        assert_eq!(ring.anchor_seq(), 3);
        assert_eq!(ring.get(0).unwrap().seq, 3);
        assert_eq!(ring.latest().unwrap().seq, 6);
        assert_eq!(ring.tail_hash(), e6.entry_hash);
        assert_eq!(ring.verify_chain(), Ok(()));
    }

    #[test]
    fn audit_ring_detects_in_place_tampering_reordering_and_deletion() {
        let mut ring = AuditRing::<8>::new();
        for i in 0..5u64 {
            ring.record(
                200 + i,
                42,
                AuditAction::FsAccess,
                AuditDecision::Deny,
                b"/etc/shadow",
            );
        }
        assert_eq!(ring.verify_chain(), Ok(()));

        // 1. In-place field tampering (flipping Deny -> Allow on seq 3)
        let mut tampered_decision = ring.clone();
        tampered_decision.entry_mut_unchecked(2).unwrap().decision = AuditDecision::Allow;
        assert_eq!(
            tampered_decision.verify_chain(),
            Err(AuditVerifyError::HashMismatch { seq: 3 })
        );

        // 2. Recomputing entry_hash after tampering still breaks next entry's prev_hash link
        let mut rehashed = ring.clone();
        {
            let e = rehashed.entry_mut_unchecked(2).unwrap();
            e.decision = AuditDecision::Allow;
            e.entry_hash = e.compute_hash();
        }
        assert_eq!(
            rehashed.verify_chain(),
            Err(AuditVerifyError::BrokenLink { seq: 4 })
        );

        // 3. Reordering two entries is detected as a sequence mismatch
        let mut reordered = ring.clone();
        reordered.swap_entries_unchecked(1, 2);
        assert_eq!(
            reordered.verify_chain(),
            Err(AuditVerifyError::SequenceMismatch {
                index: 1,
                expected: 2,
                found: 3,
            })
        );

        // 4. Silent deletion of the latest entry is detected as metadata mismatch
        let mut deleted = ring.clone();
        deleted.drop_latest_unchecked();
        assert_eq!(
            deleted.verify_chain(),
            Err(AuditVerifyError::MetadataMismatch)
        );
    }

    #[test]
    fn audit_ring_detects_tampering_after_eviction_wraparound() {
        let mut ring = AuditRing::<3>::new();
        for i in 0..6u64 {
            ring.record(
                300 + i,
                7,
                AuditAction::LeaseUse,
                AuditDecision::Allow,
                b"mic",
            );
        }
        assert_eq!(ring.verify_chain(), Ok(()));

        // Corrupting the oldest retained entry's prev_hash breaks the eviction anchor link
        let mut broken_anchor = ring.clone();
        broken_anchor.entry_mut_unchecked(0).unwrap().prev_hash[0] ^= 0xff;
        assert_eq!(
            broken_anchor.verify_chain(),
            Err(AuditVerifyError::BrokenLink { seq: 4 })
        );
    }
}
