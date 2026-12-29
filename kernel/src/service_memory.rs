// SPDX-License-Identifier: GPL-3.0-only
//! Memory that grows for BOOT services, as program rows already have. BOOT reserves an
//! arena for each service it names; the service then asks for pages (SYS_PROGRAM_MEMORY,
//! self-only) as it needs them, up to all the machine can lend. A service's caches and
//! maps can then fit the disk and the RAM it finds, not sizes fixed at build time.
//! Pages stay with the service for the boot: a restarted service adopts what it held.
use crate::{app_resource_state::PHYSICAL_MASK, app_resources, boot_memory, program_frames, smp};
use core::sync::atomic::{AtomicU64, Ordering::*};
use sex_pdx::program_memory as m;
use x86_64::VirtAddr;

const MAX: usize = 8;
#[derive(Clone, Copy)]
struct Arena { pd: u32, base: u64, pages: usize, grown: usize, key: u8, holes: usize }
static ARENAS: spin::Mutex<[Option<Arena>; MAX]> = spin::Mutex::new([None; MAX]);

fn arena(pd: u32) -> Option<Arena> {
    smp::tlb_spin_lock(&ARENAS).iter().flatten().find(|a| a.pd == pd).copied()
}
fn slot_at(va: u64) -> Option<&'static AtomicU64> {
    boot_memory::existing_leaf_address(va).map(|l| unsafe { &*(l as *const AtomicU64) })
}
fn add_holes(pd: u32, d: isize) {
    if let Some(a) = smp::tlb_spin_lock(&ARENAS).iter_mut().flatten().find(|a| a.pd == pd) {
        a.holes = a.holes.wrapping_add_signed(d);
    }
}

/// BOOT only: gives service `pd_id` an arena. No page or table exists until it grows.
pub fn reserve(pd_id: u32) {
    if pd_id == 0 { return; }
    let pd = crate::ipc::DOMAIN_REGISTRY.get(pd_id).expect("BOOT_SERVICE_ARENA_PD_MISSING");
    let (base, pages) = crate::boot_memory::reserve_arena(pd.pku_key);
    let mut arenas = smp::tlb_spin_lock(&ARENAS);
    assert!(arenas.iter().flatten().all(|a| a.pd != pd_id), "BOOT_SERVICE_ARENA_TWICE");
    let free = arenas.iter_mut().find(|a| a.is_none()).expect("BOOT_SERVICE_ARENA_FULL");
    *free = Some(Arena { pd: pd_id, base, pages, grown: 0, key: pd.pku_key, holes: 0 });
    crate::serial_println!("[boot.service.arena] pd={} base={:#x} pages={} key={}", pd_id, base, pages, pd.pku_key);
}

/// None when `pd_id` has no service arena; otherwise the reply SYS_PROGRAM_MEMORY gives.
pub fn grow(pd_id: u32, want: u64) -> Option<[u64; 3]> {
    let mut arenas = smp::tlb_spin_lock(&ARENAS);
    let arena = arenas.iter_mut().flatten().find(|a| a.pd == pd_id)?;
    Some(grow_in(arena, want).unwrap_or_else(|e| [e, 0, 0]))
}

fn grow_in(arena: &mut Arena, want: u64) -> Result<[u64; 3], u64> {
    if want > m::MAX_PAGES_PER_CALL { return Err(m::INVALID); }
    let want = want as usize;
    if want == 0 { return Ok([m::OK, arena.base, arena.grown as u64]); }
    if arena.grown + want > arena.pages { return Err(m::FULL); }
    let mut leaves = [0u64; m::MAX_PAGES_PER_CALL as usize];
    for (i, index) in (arena.grown..arena.grown + want).enumerate() {
        let leaf = crate::boot_memory::arena_leaf(arena.base + index as u64 * 4096, arena.key).ok_or(m::FULL)?;
        if unsafe { core::ptr::read_volatile(leaf as *const u64) } != 0 { return Err(m::DENIED); }
        leaves[i] = leaf;
    }
    // All or none: every frame is taken before any page is mapped.
    let mut frames = [0u64; m::MAX_PAGES_PER_CALL as usize];
    for i in 0..want {
        match crate::program_frames::take() {
            Some(f) => frames[i] = f,
            None => { for &f in &frames[..i] { crate::program_frames::give(f); } return Err(m::FULL); }
        }
    }
    for i in 0..want {
        // Present, writable, user, no-execute, the service's own key.
        let entry = frames[i] | 7 | ((arena.key as u64) << 59) | (1 << 63);
        unsafe { core::ptr::write_volatile(leaves[i] as *mut u64, entry); }
        // The leaf was clear, so no core holds a translation for it.
        x86_64::instructions::tlb::flush(VirtAddr::new(arena.base + (arena.grown + i) as u64 * 4096));
    }
    arena.grown += want;
    // A slab grows a page at a time: one line per 1024 pages keeps serial out of its way.
    if want > 1 || arena.grown % 1024 == 0 { crate::serial_println!("[service.memory] pd={} granted={} held={} free_pages={}", arena.pd, want, arena.grown, crate::program_frames::available()); }
    Ok([m::OK, arena.base, arena.grown as u64])
}

/// The frame behind page `va` of `pd`'s own arena, when it holds one (`app_resources::lend`).
pub fn frame(pd_id: u32, va: u64) -> Option<u64> {
    let a = arena(pd_id)?;
    if va & 0xFFF != 0 || va < a.base || va >= a.base + a.grown as u64 * 4096 { return None; }
    // SeqCst pairs with `drain_range`'s CAS and `app_resources::lend`'s `LENT.fetch_add`.
    let entry = slot_at(va)?.load(SeqCst);
    (entry & 1 != 0).then_some(entry & PHYSICAL_MASK)
}

/// Unmaps `[va, va + pages * 4096)` in bounded 1 KiB stack chunks outside `ARENAS`.
fn drain_range(pd_id: u32, va: u64, pages: u64, one: bool) -> (u64, u64) {
    const CHUNK: usize = 64; // 1 KiB on 16 KiB guarded kernel stacks (vs 8 KiB at 512)
    const DRAINING: u64 = 1 << 9; // OS-available bit 9: PRESENT=0, non-zero (blocks refill/lend)
    let (mut batch, mut n, mut total, mut status) = ([(0u64, 0u64); CHUNK], 0usize, 0u64, m::OK);
    let mut flush = |b: &[(u64, u64)]| {
        smp::tlb::flush_pages(b.len(), b.iter().map(|&(v, _)| v));
        add_holes(pd_id, b.len() as isize);
        for &(v, f) in b { slot_at(v).unwrap().store(0, Release); program_frames::give(f); }
        total += b.len() as u64;
    };
    for pva in (0..pages).map(|i| va + i * 4096) {
        let Some(slot) = slot_at(pva) else { status = if one { m::INVALID } else { status }; continue; };
        let old = slot.load(Acquire);
        let f = old & PHYSICAL_MASK;
        let lent = old & 1 != 0 && app_resources::lent(pd_id, f) != Some(false);
        // A page a program still sees keeps its frame: the service takes it back first.
        // The leaf is cleared before the check and `lend` counts before it reads the
        // leaf, so one of the two always sees the other. Here the transition is a SeqCst
        // CAS to DRAINING (PRESENT=0, non-zero) rather than 0, preserving that ordering
        // against `app_resources::lend` while also blocking concurrent refill (`fill`),
        // `lend`, or a second drain until the post-CAS `lent()` check and TLB shootdown
        // finish. If lent, `old` is restored; else `holes` updates before `DRAINING -> 0`.
        if old & 1 == 0 || lent || slot.compare_exchange(old, DRAINING, SeqCst, Acquire).is_err() {
            if one || lent { status = m::DENIED; }
            continue;
        }
        if app_resources::lent(pd_id, f) != Some(false) { slot.store(old, Release); status = m::DENIED; continue; }
        batch[n] = (pva, f);
        n += 1;
        if n == CHUNK { flush(&batch[..n]); n = 0; }
    }
    if n != 0 { flush(&batch[..n]); }
    (total, status)
}

/// Pages `[va, va + pages * 4096)` of `pd`'s arena below its mark: frames go back (`fill`
/// false, batched shootdown outside `ARENAS`), or holes get fresh zeroed frames (`fill` true).
pub fn hole_range(pd_id: u32, va: u64, pages: u64, fill: bool) -> u64 {
    // A copy: no core may wait on this lock while a shootdown waits on it.
    let Some(a) = arena(pd_id) else { return m::DENIED };
    if pages == 0 || va & 0xFFF != 0 || va < a.base || va.saturating_add(pages.saturating_mul(4096)) > a.base + a.grown as u64 * 4096 {
        return m::INVALID;
    }
    if !fill { return drain_range(pd_id, va, pages, pages == 1).1; }
    let (mut filled, mut status, flags) = (0usize, m::OK, 7 | ((a.key as u64) << 59) | (1 << 63));
    for pva in (0..pages).map(|i| va + i * 4096) {
        let Some(slot) = slot_at(pva) else { status = m::INVALID; break; };
        if slot.load(Acquire) == 0 {
            let Some(f) = program_frames::take() else { status = m::FULL; break; };
            if slot.compare_exchange(0, f | flags, AcqRel, Acquire).is_ok() {
                x86_64::instructions::tlb::flush(VirtAddr::new(pva));
                filled += 1;
                continue;
            }
            program_frames::give(f);
        }
        if pages == 1 { status = m::DENIED; }
    }
    if filled != 0 { add_holes(pd_id, -(filled as isize)); }
    status
}

/// A page of `pd`'s arena below its mark: its frame goes back (`fill` false), or a hole
/// gets a fresh zeroed frame (`fill` true). The pages stay the service's to refill.
pub fn hole(pd_id: u32, va: u64, fill: bool) -> u64 { hole_range(pd_id, va, 1, fill) }

/// Self-only DECOMMIT for Files (PD 11)'s service arena.
pub fn decommit(pd_id: u32, rdi: u64, va: u64, pages: u64) -> Option<[u64; 3]> {
    (pd_id == 11 && rdi == m::DECOMMIT << 56).then(|| [hole_range(pd_id, va, pages, false), 0, 0])
}

/// Pages `pd`'s arena holds now (grown, less the holes).
pub fn present(pd_id: u32) -> u64 {
    arena(pd_id).map_or(0, |a| (a.grown - a.holes) as u64)
}

/// Every non-lent page of `pd`'s arena goes back, with batched shootdowns outside `ARENAS`
/// (a restarted Denim's old store).
pub fn empty(pd_id: u32) -> u64 {
    arena(pd_id).map_or(0, |a| drain_range(pd_id, a.base, a.grown as u64, false).0)
}
