// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The catalog's Program rows seen through the program pool: which slot each holder
//! uses for a row. The catalog stays plain data (fixtures include it alone); the slot
//! arithmetic stays in `program_pool::slot`.
use super::app_catalog::{App, Incarnation};

/// The slot `holder` uses for `row`'s lifecycle grant. Program rows take theirs from the
/// program pool's map (each holder its own slot); every other row uses its catalog slot,
/// the same number in every holder.
pub const fn holder_slot(holder: super::program_pool::Holder, row: &Incarnation) -> usize {
    if let App::Program = row.app {
        if let Some(r) = super::program_pool::row_of(row.target) {
            if let Some(slot) = super::program_pool::slot(holder, super::program_pool::Grant::Lifecycle, r) { return slot; }
        }
    }
    row.lifecycle_slot
}
/// The pool row of a catalog Program row, by its target.
pub const fn pool_row(row: &Incarnation) -> Option<usize> {
    if let App::Program = row.app { super::program_pool::row_of(row.target) } else { None }
}
// Program rows are the pool's rows, and their Shell slots are the pool's (slot arithmetic
// lives only in program_pool::slot; the catalog literals are checked against it).
const _: () = {
    use super::program_pool as p;
    use super::app_catalog::{COUNT, INCARNATIONS};
    let mut i = 0; let mut n = 0;
    while i < COUNT {
        let row = &INCARNATIONS[i];
        if let App::Program = row.app {
            let r = match p::row_of(row.target) { Some(r) => r, None => panic!("program row outside the pool") };
            assert!(r == n);
            let base = match p::slot(p::Holder::Shell, p::Grant::Lifecycle, r) { Some(s) => s, None => 0 };
            assert!(row.lifecycle_slot == base);
            assert!(matches!(p::slot(p::Holder::Shell, p::Grant::Close, r), Some(s) if s == row.close_slot as usize));
            assert!(matches!(p::slot(p::Holder::Shell, p::Grant::Route, r), Some(s) if s == row.route_slot as usize));
            assert!(match row.activation_slot { Some(a) => matches!(p::slot(p::Holder::Shell, p::Grant::Activation, r), Some(s) if s == a), None => r == 0 });
            n += 1;
        }
        i += 1;
    }
    assert!(n == p::ROWS);
};

/// Each catalog row's lifecycle slot in one holder's table (program rows differ per holder).
pub const fn slots(holder: super::program_pool::Holder) -> [usize; super::app_catalog::COUNT] {
    let mut out = [0; super::app_catalog::COUNT]; let mut i = 0;
    while i < out.len() { out[i] = holder_slot(holder, &super::app_catalog::INCARNATIONS[i]); i += 1; }
    out
}
pub const DISPLAY_SLOTS: [usize; super::app_catalog::COUNT] = slots(super::program_pool::Holder::Display);
pub const BELL_SLOTS: [usize; super::app_catalog::COUNT] = slots(super::program_pool::Holder::Bell);
pub const PAGER_SLOTS: [usize; super::app_catalog::COUNT] = slots(super::program_pool::Holder::Pager);
pub const FILES_SLOTS: [usize; super::app_catalog::COUNT] = slots(super::program_pool::Holder::Files);
pub const NET_SLOTS: [usize; super::app_catalog::COUNT] = slots(super::program_pool::Holder::Net);
