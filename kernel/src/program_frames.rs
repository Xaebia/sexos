// SPDX-License-Identifier: GPL-3.0-only
//! Frames lent to program runs: a run's image and heap. They come from the memory every
//! program shares, zeroed, one page at a time as the run asks, and go back when the run
//! ends. Asking mints no authority: the row's arena, key and right to grow were fixed
//! at BOOT, and this only decides whether the machine has a page to spare.
//!
//! Programs never take the last of memory: `FLOOR` pages stay for the kernel and its
//! services, so a program that asks for too much is refused, and nothing else breaks.
use crate::memory::allocator::GLOBAL_ALLOCATOR;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed as R, Release}};
use x86_64::instructions::interrupts::without_interrupts as no_irq;

/// 16 MiB kept back from programs.
pub const FLOOR: u64 = 4096;
const LOW_WATER: u64 = FLOOR * 2;
const MAG_CORES: usize = 128;
const MAG_CAP: usize = 64;
const MAG_BATCH: usize = 32;
static LENT: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static CACHED: AtomicU64 = AtomicU64::new(0);

#[repr(align(64))]
struct Magazine { len: AtomicUsize, slots: [AtomicU64; MAG_CAP] }
impl Magazine {
    fn pop(&self) -> Option<u64> {
        let mut n = self.len.load(R).min(MAG_CAP);
        while n > 0 {
            n -= 1;
            let f = self.slots[n].swap(0, AcqRel);
            if f != 0 { self.len.store(n, R); CACHED.fetch_sub(1, R); return Some(f); }
        }
        self.len.store(0, R);
        None
    }
    fn push(&self, frame: u64) -> bool {
        let n = self.len.load(R);
        if n >= MAG_CAP { return false; }
        CACHED.fetch_add(1, R);
        let ok = self.slots[n].compare_exchange(0, frame, Release, R).is_ok();
        if ok { self.len.store(n + 1, R); } else { CACHED.fetch_sub(1, R); }
        ok
    }
    fn drain(&self, max: usize, own: bool) {
        let (mut n, mut freed) = (if own { self.len.load(R).min(MAG_CAP) } else { MAG_CAP }, 0);
        while n > 0 && freed < max {
            n -= 1;
            let f = self.slots[n].swap(0, AcqRel);
            if f != 0 { CACHED.fetch_sub(1, R); GLOBAL_ALLOCATOR.free(f, 0); freed += 1; }
        }
        if own { self.len.store(n, R); }
    }
}
static MAGAZINES: [Magazine; MAG_CORES] =
    [const { Magazine { len: AtomicUsize::new(0), slots: [const { AtomicU64::new(0) }; MAG_CAP] } }; MAG_CORES];
fn core_mag() -> Option<&'static Magazine> {
    if !crate::core_local::INITIALIZED.load(Acquire) { return None; }
    MAGAZINES.get(crate::core_local::CoreLocal::get().core_id as usize)
}

/// A zeroed frame for a program run, or None when memory is down to the floor.
pub fn take() -> Option<u64> { lend(FLOOR).inspect(|&f| crate::boot_memory::zero_frame(f)) }
/// An unzeroed frame for a caller that immediately overwrites all 4096 bytes.
pub fn take_unzeroed() -> Option<u64> { lend(FLOOR) }
/// A zeroed frame past the floor, for a service that must not fault for want of one
/// (Display reading a pixel page its program never painted).
pub fn take_past_floor() -> Option<u64> { lend(0).inspect(|&f| crate::boot_memory::zero_frame(f)) }
fn lend(floor: u64) -> Option<u64> {
    pressure();
    let mag = core_mag();
    let hot = mag.filter(|_| available() >= LOW_WATER);
    let frame = match hot.and_then(|m| no_irq(|| m.pop())) {
        Some(f) => f,
        None => {
            if hot.is_none() {
                if let Some(m) = mag { no_irq(|| m.drain(MAG_CAP, true)); }
                if GLOBAL_ALLOCATOR.free_frames() <= floor {
                    let n = crate::smp::ONLINE.load(Acquire).min(MAG_CORES as u32) as usize;
                    for m in &MAGAZINES[..n] { m.drain(MAG_CAP, false); }
                }
            }
            if GLOBAL_ALLOCATOR.free_frames() <= floor { return None; }
            let first = GLOBAL_ALLOCATOR.alloc(0)?;
            if let Some(m) = hot {
                for _ in 1..MAG_BATCH {
                    if available() < LOW_WATER || GLOBAL_ALLOCATOR.free_frames() <= FLOOR { break; }
                    let Some(f) = GLOBAL_ALLOCATOR.alloc(0) else { break };
                    if !no_irq(|| m.push(f)) { GLOBAL_ALLOCATOR.free(f, 0); break; }
                }
            }
            first
        }
    };
    PEAK.fetch_max(LENT.fetch_add(1, R) + 1, R);
    Some(frame)
}
/// Returns a frame `take` gave. Its leaf must be clear and flushed on every core.
pub fn give(frame: u64) {
    assert!(frame != 0 && frame & 0xFFF == 0, "PROGRAM_FRAME_BAD_ADDR");
    LENT.fetch_sub(1, R);
    let stored = core_mag().is_some_and(|m| no_irq(|| {
        let n = m.len.load(R).min(MAG_CAP);
        for s in &m.slots[..n] { assert!(s.load(R) != frame, "PROGRAM_FRAME_DOUBLE_FREE"); }
        if available() < LOW_WATER { m.drain(MAG_CAP, true); return false; }
        if n >= MAG_CAP { m.drain(MAG_BATCH, true); }
        m.push(frame)
    }));
    if !stored { GLOBAL_ALLOCATOR.free(frame, 0); }
    pressure();
}
/// Pages programs could still take.
pub fn available() -> u64 { (GLOBAL_ALLOCATOR.free_frames() + CACHED.load(R)).saturating_sub(FLOOR) }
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

fn level_of(free: u64, base: u64) -> u64 {
    if free < (base / 32).max(2048) { CRITICAL } else if free < (base / 8).max(8192) { LOW } else { NORMAL }
}
/// The current level. It rises as soon as free memory crosses a mark, and falls only
/// once free memory is a quarter above it, so a program at the edge doesn't flap.
pub fn pressure() -> u64 {
    let free = available();
    let base = BASE.fetch_max(free, R).max(free);
    let now = LEVEL.load(R);
    let level = level_of(free, base).max(now.min(level_of(free - free / 5, base)));
    if level != now && LEVEL.compare_exchange(now, level, R, R).is_ok() {
        crate::serial_println!("[memory.pressure] level={} free_pages={} base_pages={}", level, free, base);
        if level == CRITICAL {
            if let Some(s) = crate::ipc::DOMAIN_REGISTRY.get(sex_pdx::uiir::SHELL_PD) {
                crate::ipc::notify(s, sex_pdx::program_memory::OP_PRESSURE, [level, free, 0]);
            }
        }
    }
    level
}
