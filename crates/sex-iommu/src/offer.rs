// SPDX-License-Identifier: GPL-3.0-only
//! What programs have offered of their own memory for device use, and to whom.
//!
//! A program consents before any service can point a device at its memory. An offer
//! names the one lender that may take it (0: the file service, for one direct read) and
//! what the lender's devices may do there. One offer stands per program and lender. The
//! file service's offer is used up by one loan; a named lender takes its offer from the
//! front, a step at a time, and the rest stays offered until taken, withdrawn or the
//! program's run ends.
use crate::PAGE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer { pub client: u32, pub va: u64, pub bytes: u64, pub lender: u32, pub access: u64 }

pub struct Offers<const N: usize> { rows: [Option<Offer>; N] }

impl<const N: usize> Offers<N> {
    pub const fn new() -> Self { Self { rows: [None; N] } }

    /// Replaces the program's earlier offer to that lender; 0 bytes only withdraws it.
    /// False for a range that is not whole pages, larger than `most`, with no access or
    /// access outside `allowed`, or when the table is full; the earlier offer is gone
    /// either way.
    pub fn put(&mut self, offer: Offer, most: u64, allowed: u64) -> bool {
        self.rows.iter_mut().filter(|r| r.is_some_and(|o| o.client == offer.client && o.lender == offer.lender)).for_each(|r| *r = None);
        if offer.bytes == 0 { return true; }
        if offer.va % PAGE != 0 || offer.bytes % PAGE != 0 || offer.bytes > most || offer.access == 0 || offer.access & !allowed != 0 { return false; }
        match self.rows.iter_mut().find(|r| r.is_none()) { Some(row) => { *row = Some(offer); true } None => false }
    }

    /// The offer a loan of `bytes` at `va` with `access` may be taken from: it must start
    /// where the offer starts, fit inside it and ask for no more access.
    pub fn find(&self, client: u32, lender: u32, va: u64, bytes: u64, access: u64) -> Option<usize> {
        self.rows.iter().position(|r| r.is_some_and(|o| o.client == client && o.lender == lender && o.va == va && bytes != 0 && bytes <= o.bytes && access & !o.access == 0))
    }

    /// A loan of `bytes` was made from offer `at`. The file service's offer (lender 0) is
    /// used up whole; a named lender's shrinks from the front.
    pub fn take(&mut self, at: usize, bytes: u64) {
        let Some(Some(o)) = self.rows.get_mut(at) else { return };
        if o.lender == 0 || bytes >= o.bytes { self.rows[at] = None; } else { o.va += bytes; o.bytes -= bytes; }
    }

    /// The program's run ended: nothing of it stays offered.
    pub fn end(&mut self, client: u32) {
        self.rows.iter_mut().filter(|r| r.is_some_and(|o| o.client == client)).for_each(|r| *r = None);
    }
}
