// SPDX-License-Identifier: GPL-3.0-only
//! Protection views (plan decision D2): one translation, more than one root table.
//!
//! Every view maps every address to the same frame (still one address space); views
//! differ only in which 2 MiB spans user mode may reach. View 0 is the canonical tables
//! every mapping is made in. Each shared-key program row has a view of its own where its
//! spans are open; they are closed in the canonical tables and in every other view. A
//! view holds private copies of only the root and the tables above its spans
//! (`views_rules`); page tables are shared, so a leaf written once is seen by all views.
//!
//! Each view is tagged with a PCID, its index, so entering one is a CR3 write that keeps
//! the TLB. INVLPG and a CR3 reload reach only the current PCID, so every invalidation
//! marks this core's other views stale (`invalidate`), and a stale view is flushed, alone,
//! when this core next enters it. Without PCIDs every entry flushes, which stays correct.
use crate::views_rules::{self as rules, Tables, FRAME, PRESENT, USER};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::{AcqRel as AR, Acquire as A, Relaxed as R, Release as L, SeqCst as SC}};
use spin::Mutex;

pub const COUNT: usize = 1 + crate::program_tenancy::ROWS;
const _: () = assert!(COUNT <= 64);
const CORES: usize = 256;
const ACTIVE_WORDS: usize = CORES / 64;
const WRITABLE: u64 = 1 << 1;
const INVPCID_SINGLE_CONTEXT: u64 = 1;

/// `copies`: (canonical, private, level, an address the table covers).
struct View { copies: Vec<(u64, u64, u32, u64)>, spans: Vec<u64> }
static VIEWS: Mutex<[View; COUNT]> = Mutex::new([const { View { copies: Vec::new(), spans: Vec::new() } }; COUNT]);
/// Acquire `VIEWS` safely under `IF=0`: pump pending TLB shootdowns in the pre-acquire
/// spin loop so a holder waiting on a shootdown never deadlocks with a contending core.
/// Never call `smp::tlb::service()` while holding the guard.
fn lock_views() -> spin::MutexGuard<'static, [View; COUNT]> {
    loop {
        if let Some(held) = VIEWS.try_lock() { return held; }
        crate::smp::tlb::service();
        core::hint::spin_loop();
    }
}
static ROOT: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static PCID: AtomicBool = AtomicBool::new(false);
static INVPCID: AtomicBool = AtomicBool::new(false);
/// Per view: upgrade epoch (`open` only) and cache-line-isolated bitmask of active cores.
static VIEW_EPOCH: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
#[repr(align(64))]
struct ActiveMask([AtomicU64; ACTIVE_WORDS]);
static VIEW_ACTIVE_CORES: [ActiveMask; COUNT] = [const { ActiveMask([const { AtomicU64::new(0) }; ACTIVE_WORDS]) }; COUNT];
/// Per local APIC id, cache-line-isolated (`n`: `[switches, flushed]`).
#[repr(C, align(64))]
struct CoreState {
    active: AtomicU8,
    stale: AtomicU64,
    entered: AtomicU64,
    n: [AtomicU64; 2],
    epoch: [AtomicU64; COUNT],
}
static CORE: [CoreState; CORES] = [const { CoreState {
    active: AtomicU8::new(u8::MAX),
    stale: AtomicU64::new(!0),
    entered: AtomicU64::new(1),
    n: [const { AtomicU64::new(0) }; 2],
    epoch: [const { AtomicU64::new(0) }; COUNT],
} }; CORES];

struct Hw(u64);
impl Tables for Hw {
    fn read(&self, table: u64, index: usize) -> u64 { unsafe { core::ptr::read_volatile((self.0 + table + index as u64 * 8) as *const u64) } }
    fn write(&mut self, table: u64, index: usize, value: u64) { unsafe { core::ptr::write_volatile((self.0 + table + index as u64 * 8) as *mut u64, value) } }
    fn copy(&mut self, from: u64) -> Option<u64> {
        let frame = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0)?;
        crate::boot_memory::copy_frame(from, frame);
        Some(frame)
    }
}
fn hw() -> Hw { Hw(crate::HHDM_REQUEST.response().expect("VIEWS_NO_HHDM").offset) }
fn cr3() -> u64 { let v: u64; unsafe { core::arch::asm!("mov {}, cr3", out(reg) v, options(nomem, nostack, preserves_flags)); } v }
unsafe fn set_cr3(v: u64) { unsafe { core::arch::asm!("mov cr3, {}", in(reg) v, options(nostack, preserves_flags)); } }
fn tagged() -> bool {
    use x86_64::registers::control::{Cr4, Cr4Flags};
    PCID.load(R) && Cr4::read().contains(Cr4Flags::PCID)
}

/// The tables every mapping is made in: the canonical root once views exist.
pub fn root_table() -> u64 { match ROOT[0].load(A) { 0 => cr3() & FRAME, root => root } }
pub fn ready() -> bool { ROOT[0].load(A) != 0 }

/// BOOT, before anything runs. The kernel half of the root is filled first, so a kernel
/// mapping made later lands in tables every view shares.
pub fn init() {
    let (mut t, root) = (hw(), cr3() & FRAME);
    assert_eq!(cr3() & 0xFFF, 0, "VIEWS_ROOT_FLAGS");
    for i in 256..512 {
        if t.read(root, i) & PRESENT != 0 { continue; }
        let frame = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0).expect("VIEWS_KERNEL_TABLE");
        crate::boot_memory::zero_frame(frame);
        t.write(root, i, frame | PRESENT | WRITABLE);
    }
    for (v, slot) in ROOT.iter().enumerate().skip(1) {
        let copy = t.copy(root).expect("VIEWS_ROOT_COPY");
        slot.store(copy, L);
        lock_views()[v].copies.push((root, copy, 3, 0));
    }
    ROOT[0].store(root, L);
    let pcid = core::arch::x86_64::__cpuid(1).ecx & (1 << 17) != 0;
    let invpcid = pcid && core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 10) != 0;
    PCID.store(pcid, L);
    INVPCID.store(invpcid, L);
    crate::serial_println!("[boot.views] views={} pcid={} invpcid={} root={:#x}", COUNT, pcid as u8, invpcid as u8, root);
}

/// `va`'s span opens in `view`, which gets private tables down to it as needed. True
/// when the view held it closed: cores may cache that, so the caller runs
/// `flush_open` once it holds no lock another core may wait on.
#[must_use]
pub fn open(view: usize, va: u64) -> bool {
    assert!(view != 0 && view < COUNT, "VIEWS_INDEX");
    let span = va & !(rules::SPAN - 1);
    let mut views = lock_views();
    let entry = &mut views[view];
    let mut made = Vec::new();
    let closed = rules::open(&mut hw(), root_table(), ROOT[view].load(A), span, &mut |l, c, p| made.push((c, p, l, span))).expect("VIEWS_SPAN_UNMAPPED");
    entry.copies.extend(made);
    if let Err(i) = entry.spans.binary_search(&span) { entry.spans.insert(i, span); }
    closed
}

/// Every core drops what it caches, in every view (required synchronously on closes/unmaps).
pub fn flush_everywhere() { crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty()); }

/// Lazy epoch flush for permission upgrades (`open`, !USER -> USER) only: bumps `VIEW_EPOCH`
/// and shoots down remotely only if another core is currently active in `view`; idle cores
/// flush lazily on their next `enter(view)`. Never used for closes/unmaps.
fn core_id() -> usize { crate::apic::local_id() as usize % CORES }
pub fn flush_open(view: usize) {
    assert!(view != 0 && view < COUNT, "VIEWS_INDEX");
    let ep = VIEW_EPOCH[view].fetch_add(1, SC).wrapping_add(1);
    if crate::smp::tlb::HIGH_LAPIC.load(A) { flush_everywhere(); return; }
    let me = core_id();
    let mut target = [0u64; ACTIVE_WORDS];
    let mut any_remote = false;
    for w in 0..ACTIVE_WORDS {
        let bits = VIEW_ACTIVE_CORES[view].0[w].load(SC);
        let mask = if w == me / 64 { bits & !(1u64 << (me & 63)) } else { bits };
        target[w] = mask;
        any_remote |= mask != 0;
    }
    if any_remote { crate::smp::tlb::flush_view_on_mask(view as u16, target); }
    x86_64::instructions::interrupts::without_interrupts(|| {
        if CORE[me].active.load(R) as usize == view {
            if !any_remote { invalidate_pcid(view as u16); }
            CORE[me].epoch[view].store(ep, R);
        }
    });
}

/// The protection view currently active on this core (0 for canonical / before views).
pub fn active_view() -> u32 {
    let v = if ROOT[0].load(R) == 0 { COUNT } else { CORE[core_id()].active.load(R) as usize };
    if v < COUNT { v as u32 } else { 0 }
}

/// `va`'s span closes in the canonical tables and in every view but `owner`'s.
pub fn close(owner: usize, va: u64) {
    let (mut t, mut table) = (hw(), root_table());
    for level in [3, 2] { table = t.read(table, rules::index(va, level)) & FRAME; }
    let i = rules::index(va, 1);
    let before = t.read(table, i);
    if before & USER == 0 { return; }
    t.write(table, i, before & !USER);
    let views = lock_views();
    for (_, view) in views.iter().enumerate().filter(|(v, _)| *v != owner) {
        for &(_, p, _, _) in view.copies.iter().filter(|copy| copy.0 == table) { t.write(p, i, t.read(p, i) & !USER); }
    }
    drop(views);
    // Every core may hold the open entry, under any PCID.
    flush_everywhere();
}

/// The canonical `table` changed at `index` (`boot_memory::arena_leaf`): views copying
/// that table follow.
pub fn mirror(table: u64, index: usize) {
    if ROOT[0].load(A) == 0 { return; }
    let mut t = hw();
    let c = t.read(table, index);
    for view in lock_views().iter() {
        for &(_, p, _, _) in view.copies.iter().filter(|copy| copy.0 == table) {
            t.write(p, index, rules::merged(c, t.read(p, index)));
        }
    }
}

/// A mapping was made in the canonical tables over [va, va + bytes) (`memory::manager`):
/// private tables above it take any table it created.
pub fn mapped(va: u64, bytes: u64) {
    if ROOT[0].load(A) == 0 { return; }
    let (mut t, end) = (hw(), va.saturating_add(bytes));
    for view in lock_views().iter() {
        for &(c, p, level, base) in &view.copies {
            for i in rules::reaching(level, base, va, end) { t.write(p, i, rules::merged(t.read(c, i), t.read(p, i))); }
        }
    }
}

/// Every private table takes what the canonical ones gained since it was copied.
pub fn resync() {
    let mut t = hw();
    for view in lock_views().iter() {
        for &(c, p, _, _) in &view.copies {
            for i in 0..512 { t.write(p, i, rules::merged(t.read(c, i), t.read(p, i))); }
        }
    }
}

/// Before a task runs: its view, entered with a CR3 write that keeps the TLB unless an
/// invalidation or view-epoch upgrade since this core last ran the view says otherwise.
pub fn enter(view: usize) {
    let root = ROOT[view].load(A);
    if root == 0 { return; }
    x86_64::instructions::interrupts::without_interrupts(|| {
        let core = core_id();
        let st = &CORE[core];
        let cur = st.active.load(R) as usize;
        if cur != view {
            let bit = 1u64 << (core & 63);
            if cur < COUNT { VIEW_ACTIVE_CORES[cur].0[core / 64].fetch_and(!bit, L); }
            VIEW_ACTIVE_CORES[view].0[core / 64].fetch_or(bit, SC);
            st.active.store(view as u8, R);
        }
        let ep = VIEW_EPOCH[view].load(SC);
        let epoch_stale = st.epoch[view].load(R) != ep;
        // Fast path: once this core's active view matches `view` (or on initial boot entry
        // to view 0, where CR3 is already `ROOT[0]`) and its epoch is current, CR3 already
        // holds `rules::cr3(root, view, pcid, true)` — no other kernel path switches CR3
        // to a different root/PCID, and `invalidate` flushes the active PCID in place.
        if !epoch_stale && (cur == view || (cur >= COUNT && view == 0)) { return; }
        let pcid = PCID.load(R);
        if pcid && !tagged() {
            use x86_64::registers::control::{Cr4, Cr4Flags};
            assert_eq!(cr3(), ROOT[0].load(R), "VIEWS_PCID_ENABLE_ROOT");
            unsafe { Cr4::update(|f| f.insert(Cr4Flags::PCID)); }
            st.stale.store(!1, L);
        }
        let vbit = 1u64 << view;
        let stale = (st.stale.fetch_and(!vbit, AR) & vbit != 0) || epoch_stale;
        unsafe { set_cr3(rules::cr3(root, view, pcid, stale)); }
        st.epoch[view].store(ep, R);
        if st.entered.fetch_or(vbit, L) & vbit == 0 { crate::serial_println!("[views.first] view={} core={}", view, core); }
        let n = st.n[0].fetch_add(1, R).wrapping_add(1);
        let fl = st.n[1].fetch_add((stale || !pcid) as u64, R).wrapping_add((stale || !pcid) as u64);
        if n.is_power_of_two() { crate::serial_println!("[views.switch] switches={} flushed={} view={} core={} pcid={}", n, fl, view, core, pcid as u8); }
    });
}

/// Reset this core's view bookkeeping after ACPI S3 wake (trampoline loaded `ROOT[0]`
/// with `CR4.PCID = 0`), forcing the next `enter(view)` to reload `CR3` and re-enable PCID.
pub fn s3_reset_core() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let core = core_id();
        let st = &CORE[core];
        let old = st.active.swap(u8::MAX, R) as usize;
        if old < COUNT { VIEW_ACTIVE_CORES[old].0[core / 64].fetch_and(!(1u64 << (core & 63)), L); }
        st.stale.store(!0, L);
        st.entered.store(1, L);
        for slot in &st.epoch { slot.store(0, R); }
    });
}

/// INVPCID `kind` for `pcid` and `va`.
unsafe fn invpcid(kind: u64, pcid: u64, va: u64) {
    let d: [u64; 2] = [pcid, va];
    unsafe { core::arch::asm!("invpcid {0}, [{1}]", in(reg) kind, in(reg) d.as_ptr(), options(nostack, preserves_flags)); }
}

/// Drops non-global translations for `pcid` (`view`) on this core.
pub fn invalidate_pcid(pcid: u16) {
    if pcid == 0 || pcid as usize >= COUNT { invalidate(u64::MAX); return; }
    let tags = ROOT[0].load(R) != 0 && tagged();
    if !tags { unsafe { set_cr3(cr3() & !rules::NOFLUSH); } return; }
    if INVPCID.load(R) { unsafe { invpcid(INVPCID_SINGLE_CONTEXT, pcid as u64, 0); } return; }
    let view = pcid as usize;
    if (cr3() & 0xFFF) as usize == view { unsafe { set_cr3(cr3() & !rules::NOFLUSH); } }
    else { CORE[core_id()].stale.fetch_or(1u64 << view, AR); }
}

/// This core drops `va` (everything for `u64::MAX`) from every view. With INVPCID that is
/// done at once, in each view this core has run; without it, the current view drops it
/// now and the others are flushed whole when the core next enters them. `smp::tlb` runs
/// this on every core.
pub fn invalidate(va: u64) {
    let tags = ROOT[0].load(R) != 0 && tagged();
    let precise = tags && INVPCID.load(R);
    if va == u64::MAX {
        if precise { unsafe { invpcid(rules::INVPCID_ALL_NONGLOBAL, 0, 0); } return; }
        unsafe { set_cr3(cr3() & !rules::NOFLUSH); }
    } else {
        x86_64::instructions::tlb::flush(x86_64::VirtAddr::new(va));
    }
    if !tags { return; }
    let (current, st) = ((cr3() & 0xFFF) as usize, &CORE[core_id()]);
    if precise {
        let mut others = rules::invpcid_views(st.entered.load(A), current);
        while others != 0 {
            let v = others.trailing_zeros() as u64;
            others &= others - 1;
            unsafe { invpcid(rules::INVPCID_ADDRESS, v, va); }
        }
        return;
    }
    st.stale.fetch_or(rules::stale_after_invalidate(current), AR);
}

pub fn census() -> (u64, u64) {
    CORE.iter().fold((0u64, 0u64), |a, c| (a.0.wrapping_add(c.n[0].load(R)), a.1.wrapping_add(c.n[1].load(R))))
}
