// SPDX-License-Identifier: GPL-3.0-only
//! Fixed-capacity, zero-allocation multi-owner round-robin reply fences.
//!
//! Shared by BOOT protocol services (`sexnet`, `sexfiles`) that must:
//! - reserve an owner's reply slot *before* performing side effects,
//! - never evict an occupied owner fence when full,
//! - coalesce exact duplicates and reject stale sequences without re-execution,
//! - advance fair round-robin delivery on both `reply_accepted()` and `reply_deferred()`,
//! - reclaim slots only on exact-incarnation `retire(owner)`, and
//! - volatile-zero receipt words on clear/overwrite/retire (preventing DSE of secret words).

/// Volatile zero of a single receipt word to prevent dead-store elimination.
/// Pointer derives solely from an internal exclusive reference.
#[inline]
pub fn zero_word(word: &mut u64) {
    unsafe { core::ptr::write_volatile(word, 0) }
}

/// One retained per-owner request/reply receipt. Intentionally not `Copy` so
/// secret words are only copied through explicit scrubbing helpers.
pub struct Receipt<Owner, Req> {
    pub owner: Owner,
    pub request: Req,
    pub word: u64,
}

/// Result of checking a request against an owner's replay fence (read-only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    /// No free owner slot, or a different request is already pending for this owner.
    Full,
    /// Exact duplicate of the currently pending reply in `slot`.
    PendingDup(usize),
    /// Exact duplicate of the last cached reply in `slot`; call `replay_cached(slot)`.
    CachedDup(usize),
    /// Sequence is `<=` the cached sequence in `slot`; reply with `STALE`.
    Stale(usize),
    /// Reserved `slot` is ready for side effects followed by `respond(...)`.
    Fresh(usize),
}

fn clear_slot<Owner, Req>(slot: &mut Option<Receipt<Owner, Req>>) {
    if let Some(receipt) = slot.as_mut() {
        zero_word(&mut receipt.word);
    }
    *slot = None;
}

/// Finite `N`-owner replay fence and fair round-robin reply outbox.
pub struct ReplayOutbox<Owner, Req, const N: usize> {
    pending: [Option<Receipt<Owner, Req>>; N],
    cached: [Option<Receipt<Owner, Req>>; N],
    cursor: usize,
}

impl<Owner: Copy + PartialEq, Req: Copy + PartialEq, const N: usize> ReplayOutbox<Owner, Req, N> {
    pub const fn new() -> Self {
        Self {
            pending: [const { None }; N],
            cached: [const { None }; N],
            cursor: 0,
        }
    }

    #[inline]
    fn selected(&self) -> Option<usize> {
        (0..N)
            .map(|offset| (self.cursor + offset) % N)
            .find(|&i| self.pending[i].is_some())
    }

    /// Selected pending owner metadata without copying the receipt word.
    pub fn pending_owner(&self) -> Option<Owner> {
        self.selected()
            .and_then(|i| self.pending[i].as_ref())
            .map(|r| r.owner)
    }

    /// Next fair round-robin `(owner, word)` ready to send.
    pub fn pending_reply(&self) -> Option<(Owner, u64)> {
        self.selected()
            .and_then(|i| self.pending[i].as_ref())
            .map(|r| (r.owner, r.word))
    }

    /// Consume the selected pending reply (volatile-zeroing its word) and advance the cursor.
    pub fn reply_accepted(&mut self) {
        if let Some(i) = self.selected() {
            clear_slot(&mut self.pending[i]);
            self.cursor = (i + 1) % N;
        }
    }

    /// Keep the selected pending reply intact and advance the cursor so another owner gets a turn.
    pub fn reply_deferred(&mut self) {
        if let Some(i) = self.selected() {
            self.cursor = (i + 1) % N;
        }
    }

    /// Return the slot index currently occupied by `owner`, if any.
    pub fn slot_of(&self, owner: Owner) -> Option<usize> {
        self.cached
            .iter()
            .position(|c| c.as_ref().is_some_and(|r| r.owner == owner))
    }

    /// Return the owner cached at `slot`, if any.
    pub fn owner_at(&self, slot: usize) -> Option<Owner> {
        self.cached.get(slot)?.as_ref().map(|r| r.owner)
    }

    /// Check admission without mutating state. Callers with side-effectful duplicate
    /// hooks (e.g. `entropy::duplicate_clock`) can run them before `replay_cached(slot)`.
    pub fn admit(
        &self,
        owner: Owner,
        req: &Req,
        req_seq: u32,
        seq_of: impl Fn(&Req) -> u32,
    ) -> Admit {
        let Some(i) = self
            .slot_of(owner)
            .or_else(|| self.cached.iter().position(Option::is_none))
        else {
            return Admit::Full;
        };
        if let Some(p) = self.pending[i].as_ref() {
            return if p.request == *req {
                Admit::PendingDup(i)
            } else {
                Admit::Full
            };
        }
        if let Some(c) = self.cached[i].as_ref() {
            if c.request == *req {
                return Admit::CachedDup(i);
            }
            if req_seq <= seq_of(&c.request) {
                return Admit::Stale(i);
            }
        }
        Admit::Fresh(i)
    }

    /// Re-queue the cached receipt at `slot` into `pending[slot]`.
    pub fn replay_cached(&mut self, slot: usize) {
        if let Some(c) = self.cached[slot].as_ref() {
            let mut word = c.word;
            let owner = c.owner;
            let request = c.request;
            clear_slot(&mut self.pending[slot]);
            self.pending[slot] = Some(Receipt {
                owner,
                request,
                word,
            });
            zero_word(&mut word);
        }
    }

    /// Store a pending receipt at `slot`, updating `cached[slot]` when `req_seq` advances.
    pub fn respond(
        &mut self,
        slot: usize,
        owner: Owner,
        request: Req,
        req_seq: u32,
        mut word: u64,
        seq_of: impl Fn(&Req) -> u32,
    ) {
        clear_slot(&mut self.pending[slot]);
        self.pending[slot] = Some(Receipt {
            owner,
            request,
            word,
        });
        if self.cached[slot]
            .as_ref()
            .is_none_or(|old| req_seq > seq_of(&old.request))
        {
            clear_slot(&mut self.cached[slot]);
            self.cached[slot] = Some(Receipt {
                owner,
                request,
                word,
            });
        }
        zero_word(&mut word);
    }

    /// Remove only this exact `owner` from both `cached` and `pending`, volatile-zeroing words.
    pub fn retire(&mut self, owner: Owner) -> bool {
        let mut removed = false;
        for i in 0..N {
            if self.cached[i].as_ref().is_some_and(|r| r.owner == owner) {
                clear_slot(&mut self.cached[i]);
                clear_slot(&mut self.pending[i]);
                removed = true;
            } else if self.pending[i].as_ref().is_some_and(|r| r.owner == owner) {
                clear_slot(&mut self.pending[i]);
                removed = true;
            }
        }
        removed
    }

    /// Visit every occupied `pending` and `cached` receipt (used for rollback poison / read redaction).
    pub fn for_each_receipt_mut(&mut self, mut f: impl FnMut(&mut Receipt<Owner, Req>)) {
        for slot in &mut self.pending {
            if let Some(r) = slot.as_mut() {
                f(r);
            }
        }
        for slot in &mut self.cached {
            if let Some(r) = slot.as_mut() {
                f(r);
            }
        }
    }

    /// Inspect every occupied `pending` and `cached` receipt.
    pub fn all_receipts_match(&self, mut pred: impl FnMut(&Receipt<Owner, Req>) -> bool) -> bool {
        self.pending
            .iter()
            .chain(self.cached.iter())
            .all(|slot| slot.as_ref().is_none_or(&mut pred))
    }

    /// Number of currently occupied cached owner fences (test/diagnostic helper).
    pub fn cached_count(&self) -> usize {
        self.cached.iter().filter(|c| c.is_some()).count()
    }

    /// Highest cached sequence currently stored across all slots (test/diagnostic helper).
    pub fn max_cached_seq(&self, seq_of: impl Fn(&Req) -> u32) -> u32 {
        self.cached
            .iter()
            .flatten()
            .map(|r| seq_of(&r.request))
            .max()
            .unwrap_or(0)
    }
}

/// Per-subject single-receipt fence for fixed-roster services (`spindle_probe`, `spindle_history`)
/// where a fresh own-session `ABORT` may supersede an undelivered pending reply.
#[derive(Clone, Copy)]
pub struct SubjectFence<Req> {
    pub last: Option<Req>,
    pub receipt: u64,
    pub pending: Option<u64>,
    pub dead: bool,
}

impl<Req: Copy + PartialEq> SubjectFence<Req> {
    pub const fn new() -> Self {
        Self {
            last: None,
            receipt: 0,
            pending: None,
            dead: false,
        }
    }

    pub fn retire(&mut self) {
        self.dead = true;
        self.pending = None;
        self.last = None;
    }

    /// Check whether `req` can proceed when `pending` is occupied.
    /// Returns `false` if blocked (backpressured), or `true` (clearing `pending` if `allow_supersede`
    /// matched a strictly newer sequence).
    pub fn check_pending(
        &mut self,
        req_seq: u32,
        allow_supersede: bool,
        seq_of: impl Fn(Req) -> u32,
    ) -> bool {
        if self.pending.is_some() {
            if !allow_supersede || self.last.map_or(true, |old| req_seq <= seq_of(old)) {
                return false;
            }
            self.pending = None;
        }
        true
    }

    /// Record `result` as pending and update `last`/`receipt` when `req_seq` advances.
    pub fn record(&mut self, req: Req, req_seq: u32, result: u64, seq_of: impl Fn(Req) -> u32) {
        if self.last.map_or(true, |old| req_seq > seq_of(old)) {
            self.last = Some(req);
            self.receipt = result;
        }
        self.pending = Some(result);
    }
}

/// Fair round-robin poll over a fixed-roster slice of subjects, issuing at most `max_attempts`
/// sends per turn. A `0` return from `send` clears `pending`; non-zero retains it.
pub fn poll_subjects<S, const N: usize>(
    cursor: &mut usize,
    sessions: &mut [S; N],
    targets: &[u32; N],
    max_attempts: usize,
    mut pending_of: impl FnMut(&mut S) -> &mut Option<u64>,
    mut send: impl FnMut(u32, u64) -> u64,
) {
    let mut attempts = 0;
    for _ in 0..N {
        if attempts == max_attempts {
            break;
        }
        let index = *cursor;
        *cursor = (*cursor + 1) % N;
        let slot = pending_of(&mut sessions[index]);
        if let Some(value) = *slot {
            attempts += 1;
            if send(targets[index], value) == 0 {
                *slot = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Req {
        seq: u32,
        op: u8,
    }

    #[test]
    fn capacity_fairness_duplicates_stale_and_exact_retire() {
        let mut out: ReplayOutbox<u32, Req, 6> = ReplayOutbox::new();
        for owner in 1..=6 {
            let r = Req { seq: 1, op: 1 };
            let Admit::Fresh(slot) = out.admit(owner, &r, r.seq, |q| q.seq) else {
                panic!("expected Fresh");
            };
            out.respond(slot, owner, r, r.seq, u64::from(owner) * 10, |q| q.seq);
        }
        // Full: 7th owner never evicts.
        let r1 = Req { seq: 1, op: 1 };
        assert_eq!(out.admit(7, &r1, 1, |q| q.seq), Admit::Full);
        // Same-owner duplicate pending coalesces; different pending backpressures.
        assert_eq!(out.admit(1, &r1, 1, |q| q.seq), Admit::PendingDup(0));
        assert_eq!(out.admit(1, &Req { seq: 2, op: 1 }, 2, |q| q.seq), Admit::Full);

        // Round-robin deferred rotates through all 6 without dropping.
        for owner in 1..=6 {
            assert_eq!(out.pending_reply(), Some((owner, u64::from(owner) * 10)));
            out.reply_deferred();
        }
        // Round-robin accepted drains all 6 in order.
        for owner in 1..=6 {
            assert_eq!(out.pending_reply(), Some((owner, u64::from(owner) * 10)));
            out.reply_accepted();
        }
        assert_eq!(out.pending_reply(), None);

        // Cached duplicate replays without re-execution; stale sequence is fenced.
        assert_eq!(out.admit(1, &r1, 1, |q| q.seq), Admit::CachedDup(0));
        out.replay_cached(0);
        assert_eq!(out.pending_reply(), Some((1, 10)));
        out.reply_accepted();

        let r5 = Req { seq: 5, op: 1 };
        let Admit::Fresh(slot) = out.admit(1, &r5, 5, |q| q.seq) else {
            panic!("expected Fresh");
        };
        out.respond(slot, 1, r5, 5, 50, |q| q.seq);
        out.reply_accepted();
        assert_eq!(out.admit(1, &Req { seq: 4, op: 1 }, 4, |q| q.seq), Admit::Stale(0));

        // Still 6 occupied fences; exact retirement frees only that owner.
        assert_eq!(out.admit(7, &r1, 1, |q| q.seq), Admit::Full);
        assert!(!out.retire(99));
        assert!(out.retire(1));
        assert!(matches!(out.admit(7, &r1, 1, |q| q.seq), Admit::Fresh(0)));
    }

    #[test]
    fn subject_fence_supersede_and_bounded_poll() {
        let mut fences = [SubjectFence::<Req>::new(); 3];
        let targets = [10, 20, 30];
        let mut cursor = 0;

        for (i, f) in fences.iter_mut().enumerate() {
            let r = Req { seq: 1, op: 1 };
            assert!(f.check_pending(r.seq, false, |q| q.seq));
            f.record(r, r.seq, (i as u64) + 100, |q| q.seq);
        }
        // Non-abort or stale abort blocked while pending; fresh abort supersedes.
        assert!(!fences[0].check_pending(2, false, |q| q.seq));
        assert!(!fences[0].check_pending(1, true, |q| q.seq));
        assert!(fences[0].check_pending(2, true, |q| q.seq));
        assert_eq!(fences[0].pending, None);
        fences[0].record(Req { seq: 2, op: 9 }, 2, 999, |q| q.seq);

        let mut sent = [(0u32, 0u64); 2];
        let mut n = 0;
        poll_subjects(
            &mut cursor,
            &mut fences,
            &targets,
            2,
            |f| &mut f.pending,
            |t, w| {
                sent[n] = (t, w);
                n += 1;
                0
            },
        );
        assert_eq!(n, 2);
        assert_eq!(sent, [(10, 999), (20, 101)]);
        assert_eq!(fences[0].pending, None);
        assert_eq!(fences[1].pending, None);
        assert_eq!(fences[2].pending, Some(102));
    }
}
