// SPDX-License-Identifier: GPL-3.0-only
//! KaPilot-style Bounded Model-Checking Proof Suite (10-Year Pillar 3: Vericoding).
//!
//! Zero-external-dependency, `#![forbid(unsafe_code)]` formal invariants runnable BOTH under:
//! - Standard Rust test runner (exhaustive/boundary proofs in CI today):
//!   `rustc -O --edition 2021 -D warnings --test tests/kani_vericoding_proofs.rs -o /tmp/mv14-a-test && /tmp/mv14-a-test`
//! - Kani bounded model checker (symbolic SMT proofs when `#[cfg(kani)]` is active):
//!   `kani tests/kani_vericoding_proofs.rs`
//!
//! Six core OS invariants verified:
//! 1. SPSC Ring Wraparound & Distance Invariant (`tail.wrapping_sub(head) <= CAP` across `u32::MAX`)
//! 2. Zero-Copy `CursorBuf` Invariant (`head <= len <= cap` + exact FIFO byte preservation)
//! 3. 3-Domain 2PC `WorldTx` Atomicity Invariant (no partial-fork leak, no silent commit after `Faulted`)
//! 4. Joint Energy Governor Overflow & Dead-Clock Invariant (`u128` energy never overflows; 0-MHz dead clock)
//! 5. Anti-Rollback Monotonic Epoch Invariant (`next = max(known, candidate)` monotonic; `< floor` rejected)
//! 6. Contiguous NVMe Chunk Coalescing Conservation Invariant (sum conservation + `start_i + len_i <= u64::MAX`)

#![forbid(unsafe_code)]
#![allow(unexpected_cfgs)]

// ============================================================================
// 1. SPSC Ring Wraparound & Distance Invariant
// ============================================================================

/// Bounded single-producer single-consumer ring buffer with wrapping `u32` cursors.
///
/// Capacity `CAP` must be a non-zero power of two so slot indexing uses a pure bitmask.
#[derive(Clone, Debug)]
struct SpscRing<const CAP: usize> {
    slots: [u8; CAP],
    head: u32,
    tail: u32,
}

impl<const CAP: usize> SpscRing<CAP> {
    const _ASSERT_POW2: () = assert!(CAP > 0 && (CAP & (CAP - 1)) == 0 && CAP <= (u32::MAX as usize));

    /// Creates an empty ring initialized at an arbitrary wrapping cursor `start`.
    fn with_initial_cursor(start: u32) -> Self {
        let () = Self::_ASSERT_POW2;
        Self {
            slots: [0; CAP],
            head: start,
            tail: start,
        }
    }

    /// Modular distance between `tail` and `head`.
    #[inline]
    fn distance(&self) -> u32 {
        self.tail.wrapping_sub(self.head)
    }

    #[inline]
    fn len(&self) -> usize {
        self.distance() as usize
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.distance() == 0
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.distance() == CAP as u32
    }

    /// Maps a wrapping `u32` cursor to its backing slot index.
    #[inline]
    fn slot_index(cursor: u32) -> usize {
        (cursor as usize) & (CAP - 1)
    }

    /// Checks the core SPSC invariant: distance never exceeds `CAP`.
    #[inline]
    fn invariant_holds(&self) -> bool {
        self.distance() <= CAP as u32
    }

    /// Pushes `val` into the ring, returning `Err(val)` when full without mutating state.
    fn push(&mut self, val: u8) -> Result<(), u8> {
        if self.is_full() {
            return Err(val);
        }
        let idx = Self::slot_index(self.tail);
        self.slots[idx] = val;
        self.tail = self.tail.wrapping_add(1);
        debug_assert!(self.invariant_holds());
        Ok(())
    }

    /// Pops the oldest element from the ring, returning `None` when empty.
    fn pop(&mut self) -> Option<u8> {
        if self.is_empty() {
            return None;
        }
        let idx = Self::slot_index(self.head);
        let val = self.slots[idx];
        self.head = self.head.wrapping_add(1);
        debug_assert!(self.invariant_holds());
        Some(val)
    }

    /// Verifies that the next write slot (`tail`) does not alias any currently occupied slot.
    fn next_write_slot_is_unaliased(&self) -> bool {
        if self.is_full() {
            return true;
        }
        let write_idx = Self::slot_index(self.tail);
        let mut i: u32 = 0;
        let dist = self.distance();
        while i < dist {
            let occupied_idx = Self::slot_index(self.head.wrapping_add(i));
            if occupied_idx == write_idx {
                return false;
            }
            i += 1;
        }
        true
    }
}

// ============================================================================
// 2. Zero-Copy `CursorBuf` Invariant
// ============================================================================

/// Fixed-capacity zero-copy byte buffer with explicit `head`/`len` cursors and safe compaction.
#[derive(Clone, Debug)]
struct CursorBuf<const CAP: usize> {
    buf: [u8; CAP],
    head: usize,
    len: usize,
}

impl<const CAP: usize> CursorBuf<CAP> {
    fn new() -> Self {
        Self {
            buf: [0; CAP],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    fn invariant_holds(&self) -> bool {
        self.head <= self.len && self.len <= CAP
    }

    #[inline]
    fn readable(&self) -> usize {
        self.len - self.head
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[self.head..self.len]
    }

    /// Shifts unread bytes `[head..len]` to `[0..readable]` in place without `unsafe`.
    fn compact(&mut self) {
        let count = self.readable();
        if self.head > 0 {
            if count > 0 {
                self.buf.copy_within(self.head..self.len, 0);
            }
            self.head = 0;
            self.len = count;
        }
        debug_assert!(self.invariant_holds());
    }

    /// Appends `src`, compacting if needed so total capacity `CAP` is fully usable.
    /// Returns `Err(())` without mutating observable contents if `readable() + src.len() > CAP`.
    fn push_bytes(&mut self, src: &[u8]) -> Result<(), ()> {
        let avail = CAP - self.readable();
        if src.len() > avail {
            return Err(());
        }
        if src.len() > CAP - self.len {
            self.compact();
        }
        let end = self.len + src.len();
        self.buf[self.len..end].copy_from_slice(src);
        self.len = end;
        debug_assert!(self.invariant_holds());
        Ok(())
    }

    /// Consumes `n` bytes from the front. Returns `Err(())` if `n > readable()`.
    fn consume(&mut self, n: usize) -> Result<(), ()> {
        if n > self.readable() {
            return Err(());
        }
        self.head += n;
        if self.head == self.len {
            // Reclaim immediately when buffer drains to empty.
            self.head = 0;
            self.len = 0;
        }
        debug_assert!(self.invariant_holds());
        Ok(())
    }
}

// ============================================================================
// 3. 3-Domain 2PC `WorldTx` Atomicity Invariant
// ============================================================================

const NUM_DOMAINS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TxPhase {
    Idle,
    Prepared,
    Committed,
    Aborted,
    Faulted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TxError {
    DomainPrepareFault { domain: usize },
    NotPrepared { phase: TxPhase },
    AlreadyFaulted,
    EpochOverflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DomainState {
    fork_active: bool,
    committed_epoch: u64,
    prepared_epoch: Option<u64>,
    faulted: bool,
}

impl DomainState {
    fn new(initial_epoch: u64) -> Self {
        Self {
            fork_active: false,
            committed_epoch: initial_epoch,
            prepared_epoch: None,
            faulted: false,
        }
    }
}

/// 3-domain Two-Phase Commit transaction coordinator.
#[derive(Clone, Debug)]
struct WorldTx {
    phase: TxPhase,
    domains: [DomainState; NUM_DOMAINS],
}

impl WorldTx {
    fn new(initial_epoch: u64) -> Self {
        Self {
            phase: TxPhase::Idle,
            domains: [DomainState::new(initial_epoch); NUM_DOMAINS],
        }
    }

    fn active_forks(&self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < NUM_DOMAINS {
            if self.domains[i].fork_active {
                count += 1;
            }
            i += 1;
        }
        count
    }

    fn all_domains_same_epoch(&self, expected: u64) -> bool {
        let mut i = 0;
        while i < NUM_DOMAINS {
            if self.domains[i].committed_epoch != expected {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Phase 1: Prepare all 3 domains. Bit `i` of `fault_mask` injects a prepare fault in domain `i`.
    /// On any domain fault, every already-forked domain is immediately rolled back so zero forks leak.
    fn prepare(&mut self, fault_mask: u8) -> Result<(), TxError> {
        if self.phase != TxPhase::Idle {
            return Err(TxError::NotPrepared { phase: self.phase });
        }
        let next_epoch = match self.domains[0].committed_epoch.checked_add(1) {
            Some(e) => e,
            None => return Err(TxError::EpochOverflow),
        };

        let mut i = 0;
        while i < NUM_DOMAINS {
            let faults = (fault_mask & (1u8 << i)) != 0;
            if faults {
                self.domains[i].faulted = true;
                // Roll back all previously forked domains to guarantee zero partial-fork leaks.
                let mut j = 0;
                while j < NUM_DOMAINS {
                    self.domains[j].fork_active = false;
                    self.domains[j].prepared_epoch = None;
                    j += 1;
                }
                self.phase = TxPhase::Faulted;
                return Err(TxError::DomainPrepareFault { domain: i });
            }
            self.domains[i].fork_active = true;
            self.domains[i].prepared_epoch = Some(next_epoch);
            i += 1;
        }

        self.phase = TxPhase::Prepared;
        Ok(())
    }

    /// Phase 2: Commit all 3 domains atomically. Strictly forbids committing after `Faulted`.
    fn commit(&mut self) -> Result<u64, TxError> {
        match self.phase {
            TxPhase::Faulted => return Err(TxError::AlreadyFaulted),
            TxPhase::Prepared => {}
            other => return Err(TxError::NotPrepared { phase: other }),
        }

        let target_epoch = self.domains[0].prepared_epoch.expect("prepared domain must hold epoch");
        let mut i = 0;
        while i < NUM_DOMAINS {
            debug_assert!(self.domains[i].fork_active);
            debug_assert_eq!(self.domains[i].prepared_epoch, Some(target_epoch));
            self.domains[i].committed_epoch = target_epoch;
            self.domains[i].prepared_epoch = None;
            self.domains[i].fork_active = false;
            i += 1;
        }
        self.phase = TxPhase::Committed;
        Ok(target_epoch)
    }

    /// Aborts a non-committed transaction, releasing any active forks.
    fn abort(&mut self) {
        if self.phase == TxPhase::Committed {
            return;
        }
        let mut i = 0;
        while i < NUM_DOMAINS {
            self.domains[i].fork_active = false;
            self.domains[i].prepared_epoch = None;
            i += 1;
        }
        if self.phase != TxPhase::Faulted {
            self.phase = TxPhase::Aborted;
        }
    }
}

// ============================================================================
// 4. Joint Energy Governor Overflow & Dead-Clock Invariant
// ============================================================================

const MAX_POWER_MW: u32 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DvfsPoint {
    freq_mhz: u32,
    power_mw: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Workload {
    /// Total work in cycles (`freq_mhz` MHz == `freq_mhz` cycles/us).
    ops: u64,
    /// Deadline in microseconds.
    deadline_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EnergyEval {
    met_deadline: bool,
    exec_us: Option<u128>,
    /// Energy in nanojoules (`power_mw` mW * `exec_us` us == `energy_nj` nJ).
    energy_nj: Option<u128>,
}

/// Evaluates a DVFS operating point against a workload using overflow-free `u128` arithmetic.
///
/// Dead-clock invariant: a 0-MHz point with `ops > 0` NEVER satisfies `met_deadline`,
/// even when `deadline_us == u64::MAX`.
fn evaluate_dvfs_point(point: DvfsPoint, workload: Workload) -> EnergyEval {
    if workload.ops == 0 {
        return EnergyEval {
            met_deadline: true,
            exec_us: Some(0),
            energy_nj: Some(0),
        };
    }

    // Dead clock: 0 MHz cannot make progress on non-zero work, regardless of deadline.
    if point.freq_mhz == 0 {
        return EnergyEval {
            met_deadline: false,
            exec_us: None,
            energy_nj: None,
        };
    }

    let ops = workload.ops as u128;
    let freq = point.freq_mhz as u128;
    let deadline = workload.deadline_us as u128;

    // Exact ceiling division: ceil(ops / freq_mhz) in microseconds.
    // Bounded by ops <= u64::MAX and freq >= 1, so ops + (freq - 1) < 2^65 << u128::MAX.
    let exec_us = ops.div_ceil(freq);

    // Exact cross-multiplication check: ops <= freq * deadline (max < 2^96 << u128::MAX).
    let capacity_ops = freq * deadline;
    let met_deadline = ops <= capacity_ops;
    debug_assert_eq!(met_deadline, exec_us <= deadline);

    // Energy in nanojoules: power_mw (<= 1_000_000) * exec_us (<= u64::MAX) < 2^84 << u128::MAX.
    let energy_nj = (point.power_mw as u128).checked_mul(exec_us);

    EnergyEval {
        met_deadline,
        exec_us: Some(exec_us),
        energy_nj,
    }
}

/// Selects the feasible DVFS point with minimum energy (breaking ties by lowest index).
fn select_min_energy_point(points: &[DvfsPoint], workload: Workload) -> Option<(usize, EnergyEval)> {
    let mut best: Option<(usize, EnergyEval)> = None;
    let mut i = 0;
    while i < points.len() {
        let eval = evaluate_dvfs_point(points[i], workload);
        if eval.met_deadline {
            if let Some(e_nj) = eval.energy_nj {
                let is_better = match best {
                    None => true,
                    Some((_, prev_eval)) => e_nj < prev_eval.energy_nj.unwrap_or(u128::MAX),
                };
                if is_better {
                    best = Some((i, eval));
                }
            }
        }
        i += 1;
    }
    best
}

// ============================================================================
// 5. Anti-Rollback Monotonic Epoch Invariant
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RollbackError {
    EpochBelowFloor { floor: u64, candidate: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AntiRollbackLatch {
    known_epoch: u64,
    anti_rollback_epoch: u64,
}

impl AntiRollbackLatch {
    fn new(known_epoch: u64, anti_rollback_epoch: u64) -> Self {
        Self {
            known_epoch: known_epoch.max(anti_rollback_epoch),
            anti_rollback_epoch,
        }
    }

    /// Evaluates `candidate_epoch` against the anti-rollback floor.
    /// Rejects any `candidate_epoch < anti_rollback_epoch` without mutating state;
    /// otherwise latches `next_epoch = max(known_epoch, candidate_epoch)`.
    fn admit_candidate(&mut self, candidate_epoch: u64) -> Result<u64, RollbackError> {
        if candidate_epoch < self.anti_rollback_epoch {
            return Err(RollbackError::EpochBelowFloor {
                floor: self.anti_rollback_epoch,
                candidate: candidate_epoch,
            });
        }
        let next_epoch = self.known_epoch.max(candidate_epoch);
        self.known_epoch = next_epoch;
        Ok(next_epoch)
    }

    /// Promotes the anti-rollback floor to the current `known_epoch` after verified boot health.
    fn commit_floor(&mut self) {
        self.anti_rollback_epoch = self.anti_rollback_epoch.max(self.known_epoch);
    }
}

// ============================================================================
// 6. Contiguous NVMe Chunk Coalescing Conservation Invariant
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NvmeChunk {
    start_lba: u64,
    blocks: u64,
}

impl NvmeChunk {
    #[inline]
    fn is_valid(self) -> bool {
        self.blocks > 0 && self.start_lba.checked_add(self.blocks).is_some()
    }

    #[inline]
    fn end_lba(self) -> Option<u64> {
        self.start_lba.checked_add(self.blocks)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalesceError {
    InvalidChunk { index: usize },
    OutputCapacityExceeded,
}

/// Coalesces strictly contiguous NVMe LBA chunks into maximal runs in-place into `out`.
///
/// Returns the number of coalesced runs written to `out`.
fn coalesce_nvme_chunks<const MAX_OUT: usize>(
    input: &[NvmeChunk],
    out: &mut [NvmeChunk; MAX_OUT],
) -> Result<usize, CoalesceError> {
    let mut out_len = 0usize;
    let mut i = 0usize;

    while i < input.len() {
        let chunk = input[i];
        if !chunk.is_valid() {
            return Err(CoalesceError::InvalidChunk { index: i });
        }

        if out_len > 0 {
            let prev = out[out_len - 1];
            if prev.end_lba() == Some(chunk.start_lba) {
                if let Some(merged_blocks) = prev.blocks.checked_add(chunk.blocks) {
                    if prev.start_lba.checked_add(merged_blocks).is_some() {
                        out[out_len - 1].blocks = merged_blocks;
                        i += 1;
                        continue;
                    }
                }
            }
        }

        if out_len >= MAX_OUT {
            return Err(CoalesceError::OutputCapacityExceeded);
        }
        out[out_len] = chunk;
        out_len += 1;
        i += 1;
    }

    Ok(out_len)
}

// ============================================================================
// Kani Symbolic Model-Checking Harnesses (`#[cfg(kani)]`)
// ============================================================================

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(12)]
    fn kani_spsc_ring_wraparound_and_distance() {
        const CAP: usize = 8;
        let start: u32 = kani::any();
        let mut ring = SpscRing::<CAP>::with_initial_cursor(start);
        let mut model = [0u8; CAP];
        let mut m_head = 0usize;
        let mut m_len = 0usize;

        let steps: usize = kani::any();
        kani::assume(steps <= 10);

        let mut step = 0;
        while step < steps {
            let do_push: bool = kani::any();
            assert!(ring.invariant_holds());
            assert!(ring.next_write_slot_is_unaliased());

            if do_push {
                let val: u8 = kani::any();
                let res = ring.push(val);
                if m_len == CAP {
                    assert_eq!(res, Err(val));
                } else {
                    assert_eq!(res, Ok(()));
                    model[(m_head + m_len) % CAP] = val;
                    m_len += 1;
                }
            } else {
                let popped = ring.pop();
                if m_len == 0 {
                    assert_eq!(popped, None);
                } else {
                    assert_eq!(popped, Some(model[m_head]));
                    m_head = (m_head + 1) % CAP;
                    m_len -= 1;
                }
            }

            assert!(ring.distance() <= CAP as u32);
            assert_eq!(ring.len(), m_len);
            step += 1;
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_cursor_buf_fifo_and_bounds() {
        const CAP: usize = 8;
        let mut cbuf = CursorBuf::<CAP>::new();
        let mut ref_buf = [0u8; CAP];
        let mut ref_len = 0usize;

        let steps: usize = kani::any();
        kani::assume(steps <= 6);

        let mut step = 0;
        while step < steps {
            let op: u8 = kani::any();
            match op % 3 {
                0 => {
                    let n: usize = kani::any();
                    kani::assume(n <= 4);
                    let mut src = [0u8; 4];
                    let mut i = 0;
                    while i < n {
                        src[i] = kani::any();
                        i += 1;
                    }
                    let res = cbuf.push_bytes(&src[..n]);
                    if ref_len + n <= CAP {
                        assert_eq!(res, Ok(()));
                        ref_buf[ref_len..ref_len + n].copy_from_slice(&src[..n]);
                        ref_len += n;
                    } else {
                        assert_eq!(res, Err(()));
                    }
                }
                1 => {
                    let n: usize = kani::any();
                    kani::assume(n <= CAP + 1);
                    let res = cbuf.consume(n);
                    if n <= ref_len {
                        assert_eq!(res, Ok(()));
                        ref_buf.copy_within(n..ref_len, 0);
                        ref_len -= n;
                    } else {
                        assert_eq!(res, Err(()));
                    }
                }
                _ => {
                    cbuf.compact();
                    assert_eq!(cbuf.head, 0);
                }
            }
            assert!(cbuf.invariant_holds());
            assert_eq!(cbuf.as_slice(), &ref_buf[..ref_len]);
            step += 1;
        }
    }

    #[kani::proof]
    fn kani_world_tx_3domain_2pc_atomicity() {
        let initial_epoch: u64 = kani::any();
        kani::assume(initial_epoch < u64::MAX);
        let fault_mask: u8 = kani::any();
        kani::assume(fault_mask < (1u8 << NUM_DOMAINS));
        let do_commit: bool = kani::any();

        let mut tx = WorldTx::new(initial_epoch);
        let prep = tx.prepare(fault_mask);

        if fault_mask == 0 {
            assert_eq!(prep, Ok(()));
            assert_eq!(tx.phase, TxPhase::Prepared);
            assert_eq!(tx.active_forks(), NUM_DOMAINS);

            if do_commit {
                assert_eq!(tx.commit(), Ok(initial_epoch + 1));
                assert_eq!(tx.phase, TxPhase::Committed);
                assert_eq!(tx.active_forks(), 0);
                assert!(tx.all_domains_same_epoch(initial_epoch + 1));
                // Double commit must fail without mutating epochs.
                assert_eq!(tx.commit(), Err(TxError::NotPrepared { phase: TxPhase::Committed }));
                assert!(tx.all_domains_same_epoch(initial_epoch + 1));
            } else {
                tx.abort();
                assert_eq!(tx.phase, TxPhase::Aborted);
                assert_eq!(tx.active_forks(), 0);
                assert!(tx.all_domains_same_epoch(initial_epoch));
            }
        } else {
            assert!(matches!(prep, Err(TxError::DomainPrepareFault { .. })));
            assert_eq!(tx.phase, TxPhase::Faulted);
            // No partial-fork leak across any of the 2^3 - 1 faulty combinations.
            assert_eq!(tx.active_forks(), 0);
            assert!(tx.all_domains_same_epoch(initial_epoch));
            // No silent commit after Faulted.
            assert_eq!(tx.commit(), Err(TxError::AlreadyFaulted));
            assert_eq!(tx.phase, TxPhase::Faulted);
            assert_eq!(tx.active_forks(), 0);
            assert!(tx.all_domains_same_epoch(initial_epoch));
        }
    }

    #[kani::proof]
    fn kani_energy_governor_overflow_and_dead_clock() {
        let power_mw: u32 = kani::any();
        kani::assume(power_mw <= MAX_POWER_MW);
        let freq_mhz: u32 = kani::any();
        let ops: u64 = kani::any();
        let deadline_us: u64 = kani::any();

        let point = DvfsPoint { freq_mhz, power_mw };
        let workload = Workload { ops, deadline_us };
        let eval = evaluate_dvfs_point(point, workload);

        if ops == 0 {
            assert!(eval.met_deadline);
            assert_eq!(eval.exec_us, Some(0));
            assert_eq!(eval.energy_nj, Some(0));
        } else if freq_mhz == 0 {
            // Dead-clock invariant: 0 MHz with ops > 0 NEVER meets deadline, even at u64::MAX.
            assert!(!eval.met_deadline);
            assert_eq!(eval.exec_us, None);
            assert_eq!(eval.energy_nj, None);
        } else {
            // Energy math in u128 NEVER overflows for power_mw <= 1_000_000 and any u64 ops/deadline.
            let exec_us = eval.exec_us.expect("non-zero freq must yield exec_us");
            let energy_nj = eval.energy_nj.expect("u128 energy math must never overflow");
            assert_eq!(energy_nj, (power_mw as u128) * exec_us);
            assert_eq!(eval.met_deadline, exec_us <= (deadline_us as u128));
        }
    }

    #[kani::proof]
    fn kani_anti_rollback_monotonic_epoch() {
        let init_known: u64 = kani::any();
        let init_floor: u64 = kani::any();
        let mut latch = AntiRollbackLatch::new(init_known, init_floor);
        assert!(latch.known_epoch >= latch.anti_rollback_epoch);

        let c1: u64 = kani::any();
        let c2: u64 = kani::any();

        let before1 = latch.known_epoch;
        let floor1 = latch.anti_rollback_epoch;
        match latch.admit_candidate(c1) {
            Ok(next) => {
                assert!(c1 >= floor1);
                assert_eq!(next, before1.max(c1));
                assert!(next >= before1);
                assert_eq!(latch.known_epoch, next);
            }
            Err(RollbackError::EpochBelowFloor { floor, candidate }) => {
                assert_eq!(floor, floor1);
                assert_eq!(candidate, c1);
                assert!(c1 < floor1);
                assert_eq!(latch.known_epoch, before1);
            }
        }

        latch.commit_floor();
        let before2 = latch.known_epoch;
        let floor2 = latch.anti_rollback_epoch;
        assert_eq!(floor2, before2);

        match latch.admit_candidate(c2) {
            Ok(next) => {
                assert!(c2 >= floor2);
                assert_eq!(next, before2.max(c2));
                assert!(next >= before2);
            }
            Err(RollbackError::EpochBelowFloor { .. }) => {
                assert!(c2 < floor2);
                assert_eq!(latch.known_epoch, before2);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_nvme_chunk_coalescing_conservation() {
        const N: usize = 4;
        let len: usize = kani::any();
        kani::assume(len <= N);

        let mut input = [NvmeChunk { start_lba: 0, blocks: 1 }; N];
        let mut input_sum: u128 = 0;
        let mut i = 0;
        while i < len {
            let start_lba: u64 = kani::any();
            let blocks: u64 = kani::any();
            kani::assume(blocks > 0);
            kani::assume(start_lba.checked_add(blocks).is_some());
            input[i] = NvmeChunk { start_lba, blocks };
            input_sum += blocks as u128;
            i += 1;
        }

        let mut out = [NvmeChunk { start_lba: 0, blocks: 0 }; N];
        let out_len = coalesce_nvme_chunks(&input[..len], &mut out)
            .expect("valid chunks must coalesce without error");

        assert!(out_len <= len);
        let mut out_sum: u128 = 0;
        let mut j = 0;
        while j < out_len {
            let run = out[j];
            assert!(run.blocks > 0);
            assert!(run.start_lba.checked_add(run.blocks).is_some());
            out_sum += run.blocks as u128;
            if j + 1 < out_len {
                // Maximality: consecutive runs must not be left unmerged when contiguous.
                let next = out[j + 1];
                if run.end_lba() == Some(next.start_lba) {
                    assert!(run.blocks.checked_add(next.blocks).is_none());
                }
            }
            j += 1;
        }
        assert_eq!(out_sum, input_sum);
    }
}

// ============================================================================
// Exhaustive & Boundary `#[test]` Proof Harnesses (CI-Runnable Today)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    // ------------------------------------------------------------------------
    // 1. SPSC Ring Wraparound & Distance Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_1_spsc_ring_wraparound_exhaustive_sequences() {
        const CAP: usize = 4;
        // Test every cursor starting position around u32::MAX wraparound + 0.
        let starts = [
            0u32,
            1,
            2,
            3,
            u32::MAX - 6,
            u32::MAX - 4,
            u32::MAX - 3,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ];

        // Exhaustively test all 2^10 = 1024 push/pop operation schedules across wraparound.
        for &start in &starts {
            for mask in 0u32..(1u32 << 10) {
                let mut ring = SpscRing::<CAP>::with_initial_cursor(start);
                let mut model = VecDeque::with_capacity(CAP);

                for step in 0..10u32 {
                    assert!(ring.invariant_holds());
                    assert!(ring.next_write_slot_is_unaliased());
                    assert_eq!(ring.len(), model.len());
                    assert_eq!(ring.is_empty(), model.is_empty());
                    assert_eq!(ring.is_full(), model.len() == CAP);

                    if ((mask >> step) & 1) == 1 {
                        let val = ((start.wrapping_add(step)) ^ (mask & 0xFF)) as u8;
                        let res = ring.push(val);
                        if model.len() == CAP {
                            assert_eq!(res, Err(val));
                        } else {
                            assert_eq!(res, Ok(()));
                            model.push_back(val);
                        }
                    } else {
                        assert_eq!(ring.pop(), model.pop_front());
                    }

                    assert!(ring.distance() <= CAP as u32);
                    assert_eq!(ring.len(), model.len());
                }

                // Drain remaining elements and verify exact FIFO order.
                while let Some(expected) = model.pop_front() {
                    assert_eq!(ring.pop(), Some(expected));
                    assert!(ring.invariant_holds());
                }
                assert!(ring.is_empty());
                assert_eq!(ring.pop(), None);
            }
        }
    }

    #[test]
    fn proof_1_spsc_ring_u32_max_boundary_crossing() {
        const CAP: usize = 16;
        let mut ring = SpscRing::<CAP>::with_initial_cursor(u32::MAX - 5);
        let mut model = VecDeque::new();

        // Fill across u32::MAX -> 0 wraparound.
        for i in 0u8..16 {
            assert!(ring.next_write_slot_is_unaliased());
            assert_eq!(ring.push(i), Ok(()));
            model.push_back(i);
            assert!(ring.distance() <= CAP as u32);
        }
        assert!(ring.is_full());
        assert_eq!(ring.push(0xFF), Err(0xFF));

        // Partial drain + refill crossing u32::MAX for head as well.
        for _ in 0..10 {
            assert_eq!(ring.pop(), model.pop_front());
            assert!(ring.invariant_holds());
        }
        for i in 100u8..110 {
            assert!(ring.next_write_slot_is_unaliased());
            assert_eq!(ring.push(i), Ok(()));
            model.push_back(i);
        }
        assert!(ring.is_full());
        while let Some(expected) = model.pop_front() {
            assert_eq!(ring.pop(), Some(expected));
        }
        assert!(ring.is_empty());
    }

    // ------------------------------------------------------------------------
    // 2. Zero-Copy `CursorBuf` Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_2_cursor_buf_exhaustive_push_consume_compact() {
        const CAP: usize = 8;

        // 7 distinct atomic operations; exhaustively test all 7^4 = 2401 4-step sequences.
        // Ops: 0=push(0), 1=push(1), 2=push(3), 3=push(5), 4=consume(1), 5=consume(3), 6=compact
        let ops_count = 7usize;
        let total = ops_count.pow(4);

        for seq in 0..total {
            let mut cbuf = CursorBuf::<CAP>::new();
            let mut model = VecDeque::<u8>::new();
            let mut next_byte = 1u8;
            let mut code = seq;

            for _ in 0..4 {
                let op = code % ops_count;
                code /= ops_count;

                match op {
                    0 | 1 | 2 | 3 => {
                        let n = match op {
                            0 => 0,
                            1 => 1,
                            2 => 3,
                            _ => 5,
                        };
                        let mut payload = [0u8; 5];
                        for slot in &mut payload[..n] {
                            *slot = next_byte;
                            next_byte = next_byte.wrapping_add(1);
                        }
                        let res = cbuf.push_bytes(&payload[..n]);
                        if model.len() + n <= CAP {
                            assert_eq!(res, Ok(()));
                            model.extend(&payload[..n]);
                        } else {
                            assert_eq!(res, Err(()));
                        }
                    }
                    4 | 5 => {
                        let n = if op == 4 { 1 } else { 3 };
                        let res = cbuf.consume(n);
                        if n <= model.len() {
                            assert_eq!(res, Ok(()));
                            for _ in 0..n {
                                model.pop_front();
                            }
                        } else {
                            assert_eq!(res, Err(()));
                        }
                    }
                    _ => {
                        cbuf.compact();
                        assert_eq!(cbuf.head, 0);
                    }
                }

                assert!(cbuf.invariant_holds());
                let expected: Vec<u8> = model.iter().copied().collect();
                assert_eq!(cbuf.as_slice(), expected.as_slice());
            }
        }
    }

    #[test]
    fn proof_2_cursor_buf_compaction_and_rejection_boundaries() {
        let mut cbuf = CursorBuf::<6>::new();
        assert_eq!(cbuf.push_bytes(&[10, 20, 30, 40]), Ok(()));
        assert_eq!(cbuf.consume(3), Ok(()));
        assert_eq!(cbuf.head, 3);
        assert_eq!(cbuf.len, 4);
        assert_eq!(cbuf.as_slice(), &[40]);

        // Requires automatic compaction to fit 5 more bytes (total 6 == CAP).
        assert_eq!(cbuf.push_bytes(&[50, 60, 70, 80, 90]), Ok(()));
        assert_eq!(cbuf.head, 0);
        assert_eq!(cbuf.len, 6);
        assert_eq!(cbuf.as_slice(), &[40, 50, 60, 70, 80, 90]);

        // Overflow rejected without mutating observable bytes or bounds.
        assert_eq!(cbuf.push_bytes(&[99]), Err(()));
        assert!(cbuf.invariant_holds());
        assert_eq!(cbuf.as_slice(), &[40, 50, 60, 70, 80, 90]);

        // Over-consume rejected without mutating cursor.
        assert_eq!(cbuf.consume(7), Err(()));
        assert!(cbuf.invariant_holds());
        assert_eq!(cbuf.as_slice(), &[40, 50, 60, 70, 80, 90]);

        // Exact drain resets head and len to 0.
        assert_eq!(cbuf.consume(6), Ok(()));
        assert_eq!((cbuf.head, cbuf.len), (0, 0));
        assert!(cbuf.as_slice().is_empty());
    }

    // ------------------------------------------------------------------------
    // 3. 3-Domain 2PC `WorldTx` Atomicity Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_3_world_tx_all_8_fault_masks_atomicity() {
        let boundary_epochs = [0u64, 1, 42, u64::MAX - 1];

        for &initial_epoch in &boundary_epochs {
            for fault_mask in 0u8..(1u8 << NUM_DOMAINS) {
                // Path A: Prepare -> attempt Commit.
                let mut tx_commit = WorldTx::new(initial_epoch);
                let prep = tx_commit.prepare(fault_mask);

                if fault_mask == 0 {
                    assert_eq!(prep, Ok(()));
                    assert_eq!(tx_commit.phase, TxPhase::Prepared);
                    assert_eq!(tx_commit.active_forks(), NUM_DOMAINS);

                    assert_eq!(tx_commit.commit(), Ok(initial_epoch + 1));
                    assert_eq!(tx_commit.phase, TxPhase::Committed);
                    assert_eq!(tx_commit.active_forks(), 0);
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch + 1));

                    // Double commit must fail and preserve committed epoch.
                    assert_eq!(
                        tx_commit.commit(),
                        Err(TxError::NotPrepared { phase: TxPhase::Committed })
                    );
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch + 1));

                    // Abort after commit is a no-op.
                    tx_commit.abort();
                    assert_eq!(tx_commit.phase, TxPhase::Committed);
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch + 1));
                } else {
                    let first_fault_domain = fault_mask.trailing_zeros() as usize;
                    assert_eq!(prep, Err(TxError::DomainPrepareFault { domain: first_fault_domain }));
                    assert_eq!(tx_commit.phase, TxPhase::Faulted);
                    // Zero partial-fork leak across every faulty combination.
                    assert_eq!(tx_commit.active_forks(), 0);
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch));

                    // No silent commit after Faulted.
                    assert_eq!(tx_commit.commit(), Err(TxError::AlreadyFaulted));
                    assert_eq!(tx_commit.phase, TxPhase::Faulted);
                    assert_eq!(tx_commit.active_forks(), 0);
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch));

                    // Abort after Faulted keeps Faulted and zero forks.
                    tx_commit.abort();
                    assert_eq!(tx_commit.phase, TxPhase::Faulted);
                    assert_eq!(tx_commit.active_forks(), 0);
                    assert!(tx_commit.all_domains_same_epoch(initial_epoch));
                }

                // Path B: Prepare -> Abort -> attempt Commit.
                let mut tx_abort = WorldTx::new(initial_epoch);
                let _ = tx_abort.prepare(fault_mask);
                tx_abort.abort();
                assert_eq!(tx_abort.active_forks(), 0);
                assert!(tx_abort.all_domains_same_epoch(initial_epoch));
                assert!(tx_abort.commit().is_err());
                assert!(tx_abort.all_domains_same_epoch(initial_epoch));
            }
        }

        // Epoch overflow guard at u64::MAX.
        let mut tx_max = WorldTx::new(u64::MAX);
        assert_eq!(tx_max.prepare(0), Err(TxError::EpochOverflow));
        assert_eq!(tx_max.active_forks(), 0);
    }

    // ------------------------------------------------------------------------
    // 4. Joint Energy Governor Overflow & Dead-Clock Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_4_energy_governor_overflow_and_dead_clock_matrix() {
        let powers = [0u32, 1, 500, 15_000, 250_000, MAX_POWER_MW];
        let freqs = [0u32, 1, 2, 100, 1_000, 5_000, u32::MAX];
        let ops_list = [0u64, 1, 2, 999, 1_000, 1_001, u64::MAX - 1, u64::MAX];
        let deadlines = [0u64, 1, 2, 1_000, u64::MAX - 1, u64::MAX];

        for &power_mw in &powers {
            for &freq_mhz in &freqs {
                for &ops in &ops_list {
                    for &deadline_us in &deadlines {
                        let eval = evaluate_dvfs_point(
                            DvfsPoint { freq_mhz, power_mw },
                            Workload { ops, deadline_us },
                        );

                        if ops == 0 {
                            assert!(eval.met_deadline);
                            assert_eq!(eval.exec_us, Some(0));
                            assert_eq!(eval.energy_nj, Some(0));
                        } else if freq_mhz == 0 {
                            // Dead-clock invariant: 0 MHz with ops > 0 NEVER meets deadline.
                            assert!(
                                !eval.met_deadline,
                                "0-MHz dead clock must never satisfy met_deadline (ops={ops}, deadline={deadline_us})"
                            );
                            assert_eq!(eval.exec_us, None);
                            assert_eq!(eval.energy_nj, None);
                        } else {
                            let exec_us = eval.exec_us.expect("exec_us must exist");
                            let energy_nj = eval.energy_nj.expect("u128 energy math must never overflow");
                            assert_eq!(energy_nj, (power_mw as u128) * exec_us);
                            assert_eq!(eval.met_deadline, exec_us <= deadline_us as u128);
                            // Exact ceiling relation: (exec_us - 1) * freq < ops <= exec_us * freq.
                            let freq = freq_mhz as u128;
                            assert!(ops as u128 <= exec_us * freq);
                            assert!((exec_us - 1) * freq < ops as u128);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn proof_4_energy_governor_never_selects_dead_clock() {
        let opp_table = [
            DvfsPoint { freq_mhz: 0, power_mw: 0 },
            DvfsPoint { freq_mhz: 1_000, power_mw: 4_000 },
            DvfsPoint { freq_mhz: 2_000, power_mw: 12_000 },
            DvfsPoint { freq_mhz: 4_000, power_mw: 30_000 },
        ];

        // Even at deadline_us == u64::MAX, 0-MHz 0-mW point must NOT be picked when ops > 0.
        let picked = select_min_energy_point(
            &opp_table,
            Workload {
                ops: 1,
                deadline_us: u64::MAX,
            },
        )
        .expect("feasible non-zero OPP exists");
        assert_eq!(picked.0, 1);
        assert_eq!(picked.1.energy_nj, Some(4_000));

        // Tight deadline forces higher-frequency point.
        let picked_fast = select_min_energy_point(
            &opp_table,
            Workload {
                ops: 3_500,
                deadline_us: 1,
            },
        )
        .expect("4000 MHz point meets 1 us deadline for 3500 ops");
        assert_eq!(picked_fast.0, 3);
        assert!(picked_fast.1.met_deadline);

        // Only a 0-MHz point available with ops > 0 yields None even at u64::MAX deadline.
        let dead_only = [DvfsPoint { freq_mhz: 0, power_mw: 0 }];
        assert_eq!(
            select_min_energy_point(
                &dead_only,
                Workload {
                    ops: 1,
                    deadline_us: u64::MAX,
                }
            ),
            None
        );
    }

    // ------------------------------------------------------------------------
    // 5. Anti-Rollback Monotonic Epoch Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_5_anti_rollback_monotonic_epoch_matrix() {
        let epochs = [0u64, 1, 2, 10, 100, u64::MAX - 2, u64::MAX - 1, u64::MAX];

        for &init_known in &epochs {
            for &init_floor in &epochs {
                for &candidate in &epochs {
                    let mut latch = AntiRollbackLatch::new(init_known, init_floor);
                    assert!(latch.known_epoch >= latch.anti_rollback_epoch);
                    let known_before = latch.known_epoch;
                    let floor = latch.anti_rollback_epoch;

                    match latch.admit_candidate(candidate) {
                        Ok(next) => {
                            assert!(candidate >= floor);
                            assert_eq!(next, known_before.max(candidate));
                            assert!(next >= known_before);
                            if candidate > known_before {
                                assert!(next > known_before);
                            }
                            assert_eq!(latch.known_epoch, next);
                        }
                        Err(RollbackError::EpochBelowFloor {
                            floor: err_floor,
                            candidate: err_cand,
                        }) => {
                            assert_eq!(err_floor, floor);
                            assert_eq!(err_cand, candidate);
                            assert!(candidate < floor);
                            assert_eq!(latch.known_epoch, known_before);
                        }
                    }
                }
            }
        }

        // Multi-step promotion + regression rejection check.
        let mut latch = AntiRollbackLatch::new(5, 5);
        assert_eq!(latch.admit_candidate(4), Err(RollbackError::EpochBelowFloor { floor: 5, candidate: 4 }));
        assert_eq!(latch.admit_candidate(5), Ok(5));
        assert_eq!(latch.admit_candidate(9), Ok(9));
        // Before floor commit, candidate 7 >= floor 5 is admitted, but known_epoch stays max(9, 7) == 9.
        assert_eq!(latch.admit_candidate(7), Ok(9));
        latch.commit_floor();
        assert_eq!(latch.anti_rollback_epoch, 9);
        // After floor commit, candidate 8 < 9 is strictly rejected.
        assert_eq!(latch.admit_candidate(8), Err(RollbackError::EpochBelowFloor { floor: 9, candidate: 8 }));
        assert_eq!(latch.admit_candidate(u64::MAX), Ok(u64::MAX));
        latch.commit_floor();
        assert_eq!(
            latch.admit_candidate(u64::MAX - 1),
            Err(RollbackError::EpochBelowFloor {
                floor: u64::MAX,
                candidate: u64::MAX - 1,
            })
        );
    }

    // ------------------------------------------------------------------------
    // 6. Contiguous NVMe Chunk Coalescing Conservation Invariant Tests
    // ------------------------------------------------------------------------

    #[test]
    fn proof_6_nvme_chunk_coalescing_exhaustive_patterns() {
        // Test all 4^3 = 64 gap transitions across 4 chunks × 2^4 = 16 block lengths = 1024 cases.
        // Gap modes: 0=contiguous (delta=0), 1=gap(+1), 2=gap(+5), 3=jump back to LBA 0.
        for gap_code in 0usize..64 {
            for len_mask in 0usize..16 {
                let mut input = [NvmeChunk { start_lba: 0, blocks: 1 }; 4];
                let mut cursor = 10u64;
                let mut g = gap_code;

                for i in 0..4 {
                    let blocks = if ((len_mask >> i) & 1) == 0 { 1u64 } else { 3u64 };
                    if i > 0 {
                        match g % 4 {
                            0 => {} // strictly contiguous
                            1 => cursor += 1,
                            2 => cursor += 5,
                            _ => cursor = 0, // non-monotonic reset
                        }
                        g /= 4;
                    }
                    input[i] = NvmeChunk { start_lba: cursor, blocks };
                    cursor += blocks;
                }

                let mut out = [NvmeChunk { start_lba: 0, blocks: 0 }; 4];
                let out_len = coalesce_nvme_chunks(&input, &mut out).expect("valid chunks must coalesce");

                // 1. Run count bound.
                assert!(out_len >= 1 && out_len <= input.len());

                // 2. Conservation + strict contiguity + no overflow + maximality.
                let in_sum: u128 = input.iter().map(|c| c.blocks as u128).sum();
                let out_sum: u128 = out[..out_len].iter().map(|c| c.blocks as u128).sum();
                assert_eq!(out_sum, in_sum);

                for j in 0..out_len {
                    let run = out[j];
                    assert!(run.blocks > 0);
                    assert!(run.start_lba.checked_add(run.blocks).is_some());
                    if j + 1 < out_len {
                        assert_ne!(run.end_lba(), Some(out[j + 1].start_lba));
                    }
                }

                // 3. Exact LBA sequence preservation.
                let expand = |slice: &[NvmeChunk]| -> Vec<u64> {
                    let mut v = Vec::new();
                    for c in slice {
                        for off in 0..c.blocks {
                            v.push(c.start_lba + off);
                        }
                    }
                    v
                };
                assert_eq!(expand(&out[..out_len]), expand(&input));
            }
        }
    }

    #[test]
    fn proof_6_nvme_chunk_coalescing_u64_max_boundaries() {
        // Contiguous chunks ending exactly at u64::MAX must coalesce cleanly without overflow.
        let input = [
            NvmeChunk { start_lba: u64::MAX - 10, blocks: 4 },
            NvmeChunk { start_lba: u64::MAX - 6, blocks: 6 },
        ];
        let mut out = [NvmeChunk { start_lba: 0, blocks: 0 }; 2];
        let out_len = coalesce_nvme_chunks(&input, &mut out).expect("must coalesce at u64::MAX");
        assert_eq!(out_len, 1);
        assert_eq!(out[0], NvmeChunk { start_lba: u64::MAX - 10, blocks: 10 });
        assert_eq!(out[0].end_lba(), Some(u64::MAX));

        // Empty input yields 0 runs.
        let empty: [NvmeChunk; 0] = [];
        assert_eq!(coalesce_nvme_chunks(&empty, &mut out), Ok(0));

        // Zero-length chunk is rejected.
        let zero_len = [NvmeChunk { start_lba: 0, blocks: 0 }];
        assert_eq!(
            coalesce_nvme_chunks(&zero_len, &mut out),
            Err(CoalesceError::InvalidChunk { index: 0 })
        );

        // Overflowing chunk (start_lba + blocks > u64::MAX) is rejected.
        let overflow = [NvmeChunk { start_lba: u64::MAX - 2, blocks: 3 }];
        assert_eq!(
            coalesce_nvme_chunks(&overflow, &mut out),
            Err(CoalesceError::InvalidChunk { index: 0 })
        );
    }
}
