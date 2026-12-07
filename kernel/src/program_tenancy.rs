// SPDX-License-Identifier: GPL-3.0-only
//! Every windowed program row holds one hardware key, as there are only sixteen. Each
//! row runs in a protection view of its own (`views`), so rows run side by side on any
//! core and a row can never reach another's memory.
//!
//! Views separate rows by span, not by page. Every page a shared row holds lies in a
//! 2 MiB span no one else maps into: its arena, its regions (BOOT places them on whole
//! spans), and the spans of its boot image and first stack, which BOOT lays out 16 MiB
//! apart per domain (checked here at BOOT). The user bit of a span's page-directory
//! entry is clear in the canonical tables and in every other view, and set in the
//! row's own view, so 512 pages open or close by one entry, and leaves never change for
//! a switch. A switch is one CR3 write with no flush.
use crate::app_resource_state::PrivatePage;
use sex_kernel_rules::program_lifecycle::tenancy as t;
use sex_pdx::app_catalog::{App, INCARNATIONS};
use spin::Mutex;

pub const SPAN: u64 = t::SPAN;
const SHARED: ([u8; 256], usize) = {
    let mut table = [0; 256];
    let (mut i, mut n) = (0, 0);
    while i < INCARNATIONS.len() {
        let row = &INCARNATIONS[i];
        if row.app as u8 == App::Program as u8
            && sex_pdx::organs::program_key(row.ordinal) == sex_pdx::organs::SHARED_PROGRAM_KEY
        {
            n += 1;
            table[row.target as usize] = n as u8;
        }
        i += 1;
    }
    (table, n)
};
pub const ROWS: usize = SHARED.1;
/// By target: the row's view, 1 + its place among the shared rows, or 0.
static VIEW_OF: [u8; 256] = SHARED.0;
static POOL: Mutex<t::TenancyPool<ROWS>> = Mutex::new(t::TenancyPool::new());

pub fn shared(target: u32) -> bool { view_of(target).is_some() }
pub fn view_of(target: u32) -> Option<usize> { t::view_index(&VIEW_OF, target) }
/// How a check sees a leaf.
pub fn read(_target: u32, leaf: u64) -> u64 { unsafe { core::ptr::read_volatile(leaf as *const u64) } }
/// What a restore writes.
pub fn restored(_target: u32, _leaf: u64, value: u64) -> u64 { value }
/// `f` on the row's pool entry; a span it opened reaches every core after the unlock.
fn with_pool(target: u32, f: impl FnOnce(&mut t::TenancyPool<ROWS>, usize) -> bool) {
    let Some(view) = view_of(target) else { return };
    if f(&mut POOL.lock(), view) { crate::views::flush_everywhere(); }
}
/// At BOOT: the row's arena, which no one else maps into.
pub fn arena(target: u32, base: u64, bytes: u64) {
    with_pool(target, |pool, view| { pool.register_arena(view, base, bytes); false });
}
/// A span of BOOT's pages for a row is the row's alone: every page in it carries the
/// shared key, and no other row's BOOT page lies in it.
fn leaf_table_shared_key(span: u64) -> bool {
    let Some(leaf) = crate::boot_memory::existing_leaf_address(span) else { return false };
    let table = leaf & !0xFFF;
    t::leaf_table_all_shared_key(
        (0..512u64).map(|i| unsafe { core::ptr::read_volatile((table + i * 8) as *const u64) }),
        sex_pdx::organs::SHARED_PROGRAM_KEY,
    )
}
/// At BOOT: the pages BOOT made for the row before its arena. Their spans join the row's
/// view at once if views exist (BOOT reserves successors after `claim_regions`).
pub fn boot_pages(target: u32, pages: &[PrivatePage]) {
    with_pool(target, |pool, view| {
        pool.boot_pages(
            view,
            pages.iter().map(|p| p.va),
            crate::views::ready(),
            leaf_table_shared_key,
            crate::views::close,
            crate::views::open,
        )
    });
}
/// At BOOT, before anything runs: views exist, and every span a shared row holds is
/// closed everywhere but in its own view.
pub fn claim_regions() {
    crate::views::init();
    let mut pool = POOL.lock();
    for (target, view) in INCARNATIONS.iter().filter_map(|r| view_of(r.target).map(|v| (r.target, v))) {
        let pd = crate::ipc::DOMAIN_REGISTRY.get(target).expect("PROGRAM_POOL_DOMAIN");
        let regions = (0..1024u32).filter_map(|slot| match pd.find_capability(slot).map(|c| c.data) {
            Some(crate::capability::CapabilityData::Region(r)) => Some((r.virtual_base, r.length)),
            _ => None,
        });
        let (boot, spans, pages) =
            pool.claim_regions(view, regions, leaf_table_shared_key, crate::views::close, crate::views::open);
        crate::serial_println!(
            "[boot.program.pool.regions] target={} pages={} spans={} view={} boot_spans={}",
            target, pages, spans, view, boot
        );
    }
    crate::views::resync();
    crate::views::flush_everywhere();
}
/// The row's pages, from the restore that just wrote them. A run starts here, so views
/// also take any table the canonical root gained outside `boot_memory::arena_leaf`.
pub fn adopt(target: u32, pages: &[PrivatePage]) {
    if !shared(target) { return; }
    crate::views::resync();
    with_pool(target, |pool, view| pool.adopt_vas(view, pages.iter().map(|p| p.va), crate::views::open));
}
/// A row was given one more page: its leaf is set, and its span joins its view.
pub fn grant(target: u32, page: PrivatePage) {
    with_pool(target, |pool, view| pool.note(view, page.va, crate::views::open));
    unsafe { core::ptr::write_volatile(page.leaf as *mut u64, page.expected) };
}
/// Before a retire clears the leaves. Spans stay the row's.
pub fn release(_target: u32) {}
/// Called before any task runs: its view.
pub fn before_dispatch(pd: u64) {
    crate::views::enter(u32::try_from(pd).ok().and_then(view_of).unwrap_or(0));
}
