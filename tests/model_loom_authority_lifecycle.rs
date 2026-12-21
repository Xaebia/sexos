// SPDX-License-Identifier: GPL-3.0-only
//! Loom control for the capability-generation interleaving found by
//! independent-model/verified-core/cap_lifecycle_model.py.
//!
//! The current kernel Generations::create does:
//!     owner.compare_exchange(FREE, pd)   // claim the object
//!     let generation = object_generation[object].load(Acquire);
//! Those are two atomic steps.  If end_incarnation(pd) destroys that object in
//! between, and another domain reuses the object at the incremented generation
//! before this load, the returned root capability carries a generation that is
//! now live for the other domain.
//!
//! Loom 0.7.3 does not enumerate this window on its own when the same thread
//! first loads the generation and then CASes an owner-generation word (a toy
//! probe reproduced that state-reduction gap).  This file therefore uses an
//! *instrumented copy* of the two-op claim/read split, with one explicit
//! loom::thread::yield_now() between the claim and the load.  It is a witness
//! that the interleaving is legal and is found by Loom once reachable; it is
//! not an assertion that the unmodified production code passes or fails.
//!
//! Run:
//!   RUSTFLAGS="--cfg loom" cargo test --release \
//!     --manifest-path fuzz/models/Cargo.toml \
//!     --test model_loom_authority_lifecycle
#![cfg(loom)]
use loom::sync::atomic::{AtomicU32, Ordering};
use loom::sync::Arc;
use loom::thread;
use std::sync::atomic::AtomicBool;
use std::sync::Arc as StdArc;

const FREE: u32 = u32::MAX;

/// One object: the two words of Generations, with a yield inserted only between
/// the owner CAS and the generation load of `claim_then_load`.
struct G {
    owner: AtomicU32,
    generation: AtomicU32,
}

impl G {
    fn new() -> Self {
        Self { owner: AtomicU32::new(FREE), generation: AtomicU32::new(1) }
    }

    /// create(pd) up to and including the generation snapshot, plus the injected
    /// scheduling point after the successful owner CAS (compare_exchange).
    fn claim_then_load(&self, pd: u32) -> (u32, u32) {
        loop {
            if self.owner.load(Ordering::Acquire) != FREE { continue; }
            if self.owner.compare_exchange(FREE, pd, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                thread::yield_now(); // the instrumented window (not in kernel source)
                return (0, self.generation.load(Ordering::Acquire));
            }
        }
    }

    /// create(pd) as one uninterrupted claim; used by the competing domain.
    fn claim_now(&self, pd: u32) -> (u32, u32) {
        loop {
            if self.owner.load(Ordering::Acquire) != FREE { continue; }
            if self.owner.compare_exchange(FREE, pd, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                return (0, self.generation.load(Ordering::Acquire));
            }
        }
    }

    /// Generations::destroy: re-check not FREE, bump, then free.
    fn destroy(&self) -> bool {
        if self.owner.load(Ordering::Acquire) == FREE { return false; }
        let g = self.generation.load(Ordering::Acquire);
        self.generation.store(if g == u32::MAX { 1 } else { g + 1 }, Ordering::Release);
        self.owner.store(FREE, Ordering::Release);
        true
    }

    fn live(&self, generation: u32) -> bool {
        self.owner.load(Ordering::Acquire) != FREE
            && self.generation.load(Ordering::Acquire) == generation
    }
}

#[test]
fn instrumented_claim_to_generation_window_revives_a_stale_root() {
    let saw_stale = StdArc::new(AtomicBool::new(false));
    let saw_stale_in = saw_stale.clone();
    let mut builder = loom::model::Builder::new();
    builder.max_branches = 100_000;
    builder.check(move || {
        let g = Arc::new(G::new());
        let g2 = g.clone();
        let creator = thread::spawn(move || g2.claim_then_load(1));
        while g.owner.load(Ordering::Acquire) == FREE { thread::yield_now(); }
        // end_incarnation(1) for this one object: bump generation and free it.
        assert!(g.destroy());
        // Another domain allocates the freed object at that new generation.
        let (_, other) = g.claim_now(2);
        let (_, late) = creator.join().unwrap();
        // The stale root's (object, generation) is live and now names pd 2's object.
        if late == other && g.live(late) {
            assert_eq!(g.owner.load(Ordering::Acquire), 2);
            saw_stale_in.store(true, Ordering::SeqCst);
        }
    });
    assert!(saw_stale.load(Ordering::SeqCst),
        "the instrumented window must produce a stale root that OBJECTS.live accepts");
}
