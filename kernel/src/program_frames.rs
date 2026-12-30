// SPDX-License-Identifier: GPL-3.0-only
//! Frames lent to program runs: a run's image and heap. They come from the memory every
//! program shares, zeroed, one page at a time as the run asks, and go back when the run
//! ends. Asking mints no authority: the row's arena, key and right to grow were fixed
//! at BOOT, and this only decides whether the machine has a page to spare.
//!
//! Programs never take the last of memory: `FLOOR` pages stay for the kernel and its
//! services, so a program that asks for too much is refused, and nothing else breaks.
use crate::memory::allocator::GLOBAL_ALLOCATOR as BUDDY;
use core::sync::atomic::{AtomicU64, Ordering};
use Ordering::Relaxed as R;

/// 16 MiB kept back from programs.
pub const FLOOR: u64 = 4096;
static LENT: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

/// A zeroed frame for a program run, or None when memory is down to the floor.
pub fn take() -> Option<u64> { lend(FLOOR).inspect(|&f| crate::boot_memory::zero_frame(f)) }
/// An unzeroed frame for a caller that immediately overwrites all 4096 bytes.
pub fn take_unzeroed() -> Option<u64> { lend(FLOOR) }
/// A zeroed frame past the floor, for a service that must not fault for want of one
/// (Display reading a pixel page its program never painted).
pub fn take_past_floor() -> Option<u64> { lend(0).inspect(|&f| crate::boot_memory::zero_frame(f)) }
/// Up to `out.len()` zeroed frames, respecting `FLOOR`, with one pressure check and buddy batch.
pub fn take_batch(out: &mut [u64]) -> usize {
    let n = take_unzeroed_batch(out);
    out[..n].iter().for_each(|&f| crate::boot_memory::zero_frame(f));
    n
}
/// Up to `out.len()` unzeroed frames, respecting `FLOOR`, with one pressure check and buddy batch.
pub fn take_unzeroed_batch(out: &mut [u64]) -> usize { lend_batch(FLOOR, out) }
fn lend(floor: u64) -> Option<u64> {
    let mut f = [0u64; 1];
    (lend_batch(floor, &mut f) == 1).then_some(f[0])
}
fn lend_batch(floor: u64, out: &mut [u64]) -> usize {
    let free = BUDDY.free_frames();
    update_pressure(free.saturating_sub(FLOOR));
    let cap = if floor == 0 { usize::MAX } else { free.saturating_sub(floor) as usize };
    let want = out.len().min(cap);
    let got = BUDDY.alloc_batch(&mut out[..want]);
    if got != 0 { PEAK.fetch_max(LENT.fetch_add(got as u64, R) + got as u64, R); }
    got
}
/// Returns a frame `take` gave. Its leaf must be clear and flushed on every core.
pub fn give(frame: u64) { give_batch(&[frame]); }
/// Returns a batch of frames `take` gave. Their leaves must be clear and flushed on every core.
pub fn give_batch(frames: &[u64]) {
    if frames.is_empty() { return; }
    assert!(frames.iter().all(|&f| f != 0 && f & 0xFFF == 0), "PROGRAM_FRAME_BAD_ADDR");
    LENT.fetch_sub(frames.len() as u64, R);
    BUDDY.free_batch(frames);
    pressure();
}
/// Pages programs could still take.
pub fn available() -> u64 { BUDDY.free_frames().saturating_sub(FLOOR) }
pub fn lent() -> u64 { LENT.load(R) }
pub fn peak() -> u64 { PEAK.load(R) }
/// Most pages programs could hold at once (free before any run took one).
pub fn base() -> u64 { BASE.load(R).max(available()) }

/// How short memory is, for programs and services to act on before an allocation
/// fails: drop caches, shrink buffers, refuse new work. Advisory, never a kill.
pub const NORMAL: u64 = sex_pdx::program_memory::PRESSURE_NORMAL;
pub const LOW: u64 = sex_pdx::program_memory::PRESSURE_LOW;
pub const CRITICAL: u64 = sex_pdx::program_memory::PRESSURE_CRITICAL;
/// Most pages programs could take at once: the free count before they took any.
static BASE: AtomicU64 = AtomicU64::new(0);
static LEVEL: AtomicU64 = AtomicU64::new(NORMAL);
/// Highest pressure level already notified to Denim; rearms silently as pressure drops
/// so Denim wakes once per escalation edge (`NORMAL -> LOW`, `LOW -> CRITICAL`, `NORMAL -> CRITICAL`)
/// without notification storms under sustained pressure.
static DENIM_NOTIFIED: AtomicU64 = AtomicU64::new(NORMAL);

fn level_of(free: u64, base: u64) -> u64 {
    if free < (base / 32).max(2048) { CRITICAL } else if free < (base / 8).max(8192) { LOW } else { NORMAL }
}
fn notify_denim(mut level: u64, free: u64) {
    use Ordering::{Acquire as A, SeqCst as S};
    loop {
        let prev = DENIM_NOTIFIED.load(A);
        if level == prev { return; }
        let d = if level > prev {
            let Some(d) = crate::ipc::DOMAIN_REGISTRY.get(sex_pdx::denim::DENIM_PD) else { return };
            Some(d)
        } else { None };
        if DENIM_NOTIFIED.compare_exchange(prev, level, S, A).is_err() { continue; }
        if let Some(d) = d {
            if !crate::ipc::notify(d, sex_pdx::program_memory::OP_PRESSURE, [level, free, 0]) {
                let _ = DENIM_NOTIFIED.compare_exchange(level, prev, Ordering::Release, R);
            }
            return;
        }
        let now = LEVEL.load(S);
        if now <= level { return; }
        level = now;
    }
}
fn update_pressure(free: u64) -> u64 {
    let base = BASE.fetch_max(free, R).max(free);
    let now = LEVEL.load(Ordering::Acquire);
    let level = level_of(free, base).max(now.min(level_of(free - free / 5, base)));
    if level != now && LEVEL.compare_exchange(now, level, Ordering::SeqCst, Ordering::Acquire).is_ok() {
        crate::serial_println!("[memory.pressure] level={} free_pages={} base_pages={}", level, free, base);
        if level == CRITICAL {
            if let Some(s) = crate::ipc::DOMAIN_REGISTRY.get(sex_pdx::uiir::SHELL_PD) {
                crate::ipc::notify(s, sex_pdx::program_memory::OP_PRESSURE, [level, free, 0]);
            }
        }
    }
    notify_denim(LEVEL.load(Ordering::Acquire), free);
    level
}
/// The current level. It rises as soon as free memory crosses a mark, and falls only
/// once free memory is a quarter above it, so a program at the edge doesn't flap.
pub fn pressure() -> u64 { update_pressure(available()) }
