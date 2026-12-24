// SPDX-License-Identifier: GPL-3.0-only
//! Frames lent to program runs: a run's image and heap. They come from the memory every
//! program shares, zeroed, one page at a time as the run asks, and go back when the run
//! ends. Asking mints no authority: the row's arena, key and right to grow were fixed
//! at BOOT, and this only decides whether the machine has a page to spare.
//!
//! Programs never take the last of memory: `FLOOR` pages stay for the kernel and its
//! services, so a program that asks for too much is refused, and nothing else breaks.
use crate::memory::allocator::{PageMetadata, GLOBAL_ALLOCATOR as BUDDY, PAGE_SIZE};
use core::sync::atomic::{AtomicU64, AtomicUsize};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed as R, Release};
use x86_64::instructions::interrupts::without_interrupts as no_irq;

/// 16 MiB kept back from programs.
pub const FLOOR: u64 = 4096;
const LOW_WATER: u64 = FLOOR * 2;
const MAG_CORES: usize = 128;
const MAG_CAP: usize = 64;
const MAG_BATCH: usize = 32;
/// `PageMetadata::state` while cached in any core's magazine (0 = in-use, 1 = buddy FREE).
const CACHED_STATE: u8 = 2;
static LENT: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static CACHED: AtomicU64 = AtomicU64::new(0);

fn set_cached(phys: u64, on: bool) {
    let (base, idx) = (BUDDY.metadata_base.load(Acquire), phys / PAGE_SIZE);
    if base == 0 || idx >= BUDDY.total_pages.load(Acquire) { return; }
    let off = idx * core::mem::size_of::<PageMetadata>() as u64;
    let st = unsafe { &*((base + off) as *const PageMetadata) };
    let ok = if on { st.state.compare_exchange(0, CACHED_STATE, AcqRel, Acquire).is_ok() } else { st.state.swap(0, AcqRel) == CACHED_STATE };
    assert!(ok, "PROGRAM_FRAME_DOUBLE_FREE");
}

#[repr(align(64))]
struct Magazine { len: AtomicUsize, slots: [AtomicU64; MAG_CAP] }
impl Magazine {
    fn pop(&self) -> Option<u64> {
        let mut n = self.len.load(R).min(MAG_CAP);
        while n > 0 {
            n -= 1;
            let f = self.slots[n].swap(0, AcqRel);
            if f != 0 { self.len.store(n, R); CACHED.fetch_sub(1, R); set_cached(f, false); return Some(f); }
        }
        self.len.store(0, R);
        None
    }
    /// Caller has already called `set_cached(frame, true)` and clears it on `false`.
    fn push(&self, frame: u64) -> bool {
        let n = self.len.load(R);
        if n >= MAG_CAP { return false; }
        CACHED.fetch_add(1, R);
        let ok = self.slots[n].compare_exchange(0, frame, Release, R).is_ok();
        if ok { self.len.store(n + 1, R); } else { CACHED.fetch_sub(1, R); }
        ok
    }
    fn drain(&self, max: usize, own: bool) {
        let mut n = if own { self.len.load(R).min(MAG_CAP) } else { MAG_CAP };
        let mut freed = 0;
        while n > 0 && freed < max {
            n -= 1;
            let f = self.slots[n].swap(0, AcqRel);
            if f != 0 { CACHED.fetch_sub(1, R); set_cached(f, false); BUDDY.free(f, 0); freed += 1; }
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
fn low_mem() -> bool { available() < LOW_WATER || BUDDY.free_frames() < LOW_WATER }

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
    let hot = mag.filter(|_| !low_mem());
    let frame = if let Some(f) = hot.and_then(|m| no_irq(|| m.pop())) { f } else {
        if let Some(m) = mag.filter(|_| hot.is_none()) { no_irq(|| m.drain(MAG_CAP, true)); }
        if BUDDY.free_frames() <= floor {
            for m in &MAGAZINES[..(crate::smp::ONLINE.load(Acquire) as usize).min(MAG_CORES)] { m.drain(MAG_CAP, false); }
            if BUDDY.free_frames() <= floor { return None; }
        }
        let first = BUDDY.alloc(0)?;
        if let Some(m) = mag.filter(|_| !low_mem()) {
            for _ in 1..MAG_BATCH {
                let Some(f) = (!low_mem()).then(|| BUDDY.alloc(0)).flatten() else { break };
                set_cached(f, true);
                if !no_irq(|| m.push(f)) { set_cached(f, false); BUDDY.free(f, 0); break; }
            }
        }
        first
    };
    PEAK.fetch_max(LENT.fetch_add(1, R) + 1, R);
    Some(frame)
}
/// Returns a frame `take` gave. Its leaf must be clear and flushed on every core.
pub fn give(frame: u64) {
    assert!(frame != 0 && frame & 0xFFF == 0, "PROGRAM_FRAME_BAD_ADDR");
    LENT.fetch_sub(1, R);
    set_cached(frame, true);
    if !core_mag().is_some_and(|m| no_irq(|| {
        if low_mem() { m.drain(MAG_CAP, true); return false; }
        if m.len.load(R) >= MAG_CAP { m.drain(MAG_BATCH, true); }
        m.push(frame)
    })) { set_cached(frame, false); BUDDY.free(frame, 0); }
    pressure();
}
/// Pages programs could still take.
pub fn available() -> u64 { (BUDDY.free_frames() + CACHED.load(R)).saturating_sub(FLOOR) }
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
