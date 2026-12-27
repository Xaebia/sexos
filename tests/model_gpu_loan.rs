// SPDX-License-Identifier: GPL-3.0-only
//! The consent table behind the GPU memory loan (crates/sex-iommu/src/offer.rs) against
//! a plain reference, over random histories of two programs and three lenders (the file
//! service, the GPU service and one more): offer, replace, withdraw, loans in steps,
//! and a program's run ending in the middle.
//!
//! Beyond equal answers, every history must keep what a program relies on: a lender is
//! only ever handed memory the program offered to that lender, in the offer that stands
//! now, with no more access than offered, and no byte of one offer twice.
use proptest::prelude::*;
use sex_iommu::offer::{Offer, Offers};
use sex_iommu::PAGE;

const R: u64 = 1;
const W: u64 = 2;
const ROWS: usize = 4;
const MOST: u64 = 64 * PAGE;
const CLIENTS: [u32; 2] = [41, 42];
const LENDERS: [u32; 3] = [0, 53, 60];

/// The same rules, written the slow way: a list of offers, newest last.
#[derive(Default)]
struct Reference { offers: Vec<Offer> }

impl Reference {
    fn put(&mut self, offer: Offer, allowed: u64) -> bool {
        self.offers.retain(|o| !(o.client == offer.client && o.lender == offer.lender));
        if offer.bytes == 0 { return true; }
        let whole = offer.va % PAGE == 0 && offer.bytes % PAGE == 0;
        if !whole || offer.bytes > MOST || offer.access == 0 || offer.access & !allowed != 0 || self.offers.len() == ROWS { return false; }
        self.offers.push(offer);
        true
    }
    fn lend(&mut self, client: u32, lender: u32, va: u64, bytes: u64, access: u64) -> bool {
        let Some(at) = self.offers.iter().position(|o| o.client == client && o.lender == lender) else { return false };
        let o = self.offers[at];
        if o.va != va || bytes == 0 || bytes > o.bytes || access & !o.access != 0 { return false; }
        if lender == 0 || bytes == o.bytes { self.offers.remove(at); } else { self.offers[at].va += bytes; self.offers[at].bytes -= bytes; }
        true
    }
    fn end(&mut self, client: u32) { self.offers.retain(|o| o.client != client); }
}

/// What the program last offered to one lender and what has been lent from it since.
#[derive(Clone, Copy, Default)]
struct Consent { va: u64, bytes: u64, access: u64, lent: u64 }

#[derive(Clone, Debug)]
enum Step {
    Offer { client: usize, lender: usize, page: u64, pages: u64, access: u64, skew: u64 },
    Lend { client: usize, lender: usize, page: u64, pages: u64, access: u64, front: bool },
    End { client: usize },
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        4 => (0..2usize, 0..3usize, 1..40u64, 0..70u64, 0..5u64, prop_oneof![9 => Just(0u64), 1 => Just(8u64)])
            .prop_map(|(client, lender, page, pages, access, skew)| Step::Offer { client, lender, page, pages, access, skew }),
        8 => (0..2usize, 0..3usize, 1..40u64, 0..20u64, 0..4u64, prop::bool::weighted(0.8))
            .prop_map(|(client, lender, page, pages, access, front)| Step::Lend { client, lender, page, pages, access, front }),
        1 => (0..2usize).prop_map(|client| Step::End { client }),
    ]
}

proptest! {
    #[test]
    fn a_lender_only_gets_what_stands_offered_to_it(steps in prop::collection::vec(step(), 0..120)) {
        let mut real: Offers<ROWS> = Offers::new();
        let mut reference = Reference::default();
        let mut consent = [[Consent::default(); 3]; 2];
        for s in steps {
            match s {
                Step::Offer { client, lender, page, pages, access, skew } => {
                    let offer = Offer { client: CLIENTS[client], va: page * PAGE + skew, bytes: pages * PAGE, lender: LENDERS[lender], access, by: 0 };
                    let ok = real.put(offer, MOST, R | W);
                    prop_assert_eq!(ok, reference.put(offer, R | W));
                    // Accepted or refused, the earlier consent to this lender is over.
                    consent[client][lender] = if ok && offer.bytes != 0 { Consent { va: offer.va, bytes: offer.bytes, access, lent: 0 } } else { Consent::default() };
                }
                Step::Lend { client, lender, page, pages, access, front } => {
                    let c = consent[client][lender];
                    let va = if front { c.va + c.lent } else { page * PAGE };
                    let bytes = pages * PAGE;
                    let at = real.find(CLIENTS[client], LENDERS[lender], va, bytes, access);
                    prop_assert_eq!(at.is_some(), reference.lend(CLIENTS[client], LENDERS[lender], va, bytes, access));
                    if let Some(at) = at {
                        // Inside the standing offer, from its untouched front, with no more access.
                        prop_assert_eq!(va, c.va + c.lent);
                        prop_assert!(bytes != 0 && c.lent + bytes <= c.bytes);
                        prop_assert_eq!(access & !c.access, 0);
                        real.take(at, bytes);
                        let whole = LENDERS[lender] == 0 || c.lent + bytes == c.bytes;
                        consent[client][lender] = if whole { Consent::default() } else { Consent { lent: c.lent + bytes, ..c } };
                    }
                }
                Step::End { client } => {
                    real.end(CLIENTS[client]);
                    reference.end(CLIENTS[client]);
                    consent[client] = [Consent::default(); 3];
                }
            }
            // After every step: what can still be taken is exactly the rest of each consent.
            for (ci, client) in CLIENTS.iter().enumerate() {
                for (li, lender) in LENDERS.iter().enumerate() {
                    let c = consent[ci][li];
                    let rest = c.bytes - c.lent;
                    prop_assert_eq!(real.find(*client, *lender, c.va + c.lent, PAGE, 0).is_some(), rest != 0);
                    if rest != 0 {
                        prop_assert!(real.find(*client, *lender, c.va + c.lent, rest, c.access).is_some());
                        prop_assert!(real.find(*client, *lender, c.va + c.lent, rest + PAGE, c.access).is_none());
                        prop_assert!(real.find(*client, *lender, c.va + c.lent + PAGE, PAGE, c.access).is_none());
                        // No other lender can take it.
                        for other in LENDERS { if other != *lender && consent[ci][LENDERS.iter().position(|l| *l == other).unwrap()].bytes == 0 {
                            prop_assert!(real.find(*client, other, c.va + c.lent, PAGE, 0).is_none());
                        } }
                    }
                }
            }
        }
    }
}

/// The orderings the GPU back end produces (16 MiB slabs taken in steps), by hand.
#[test]
fn withdraw_replace_and_exit_between_steps() {
    let mut t: Offers<ROWS> = Offers::new();
    let gpu = |va, bytes, access| Offer { client: 41, va, bytes, lender: 53, access, by: 0 };
    // Two steps of four pages from a twelve-page offer, then the program withdraws the rest.
    assert!(t.put(gpu(0x10_0000, 12 * PAGE, R | W), MOST, R | W));
    for n in 0..2 { let at = t.find(41, 53, 0x10_0000 + n * 4 * PAGE, 4 * PAGE, R | W).unwrap(); t.take(at, 4 * PAGE); }
    assert!(t.put(gpu(0, 0, 0), MOST, R | W));
    assert!(t.find(41, 53, 0x10_0000 + 8 * PAGE, PAGE, R).is_none());
    // A second offer replaces a half-taken one: the old rest is gone, the new one starts whole.
    assert!(t.put(gpu(0x10_0000, 8 * PAGE, R | W), MOST, R | W));
    let at = t.find(41, 53, 0x10_0000, 4 * PAGE, R | W).unwrap(); t.take(at, 4 * PAGE);
    assert!(t.put(gpu(0x40_0000, 2 * PAGE, R), MOST, R | W));
    assert!(t.find(41, 53, 0x10_0000 + 4 * PAGE, PAGE, R).is_none());
    assert!(t.find(41, 53, 0x40_0000, PAGE, R | W).is_none());
    assert!(t.find(41, 53, 0x40_0000, 2 * PAGE, R).is_some());
    // The run ends between two steps: nothing more can be taken, for any lender.
    assert!(t.put(Offer { client: 41, va: 0x90_0000, bytes: PAGE, lender: 0, access: W, by: 0 }, MOST, R | W));
    t.end(41);
    assert!(t.find(41, 53, 0x40_0000, PAGE, R).is_none());
    assert!(t.find(41, 0, 0x90_0000, PAGE, W).is_none());
    // A refused replacement still ends the old consent (the program asked for a change).
    assert!(t.put(gpu(0x10_0000, 4 * PAGE, R), MOST, R | W));
    assert!(!t.put(gpu(0x10_0000, 4 * PAGE, 4), MOST, R | W));
    assert!(t.find(41, 53, 0x10_0000, PAGE, R).is_none());
}
