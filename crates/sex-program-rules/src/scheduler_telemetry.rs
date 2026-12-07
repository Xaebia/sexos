// SPDX-License-Identifier: GPL-3.0-only
//! Pure scheduler classification, latency histogram, switch trace ring, active-domain
//! windowing, and self-wait sampling rules extracted from `kernel/src/scheduler.rs`.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

// Per-task sampling: each BOOT task (id < 64) logs its first SELF_WAIT_TASK_FIRST
// parks and expiries, then its powers of two, besides the global samples. A busy
// neighbour can no longer crowd one task's records out of the log.
const SELF_WAIT_TASK_FIRST: u32 = 32;

pub fn self_wait_sample(global: u64, per_task: &[AtomicU32; 64], task: u32) -> (bool, u32) {
    let own = match per_task.get(task as usize) {
        Some(slot) => slot.fetch_add(1, Ordering::Relaxed).saturating_add(1),
        None => 0,
    };
    (
        global <= 4 || global.is_power_of_two() || (own != 0 && (own <= SELF_WAIT_TASK_FIRST || own.is_power_of_two())),
        own,
    )
}

/// Per core, the last 16 switches: task, saved frame, and that frame's rip and cs<<32|rflags.
static SWITCHES: [[[AtomicU64; 4]; 16]; 128] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 16] }; 128];
static SWITCH_AT: [AtomicU32; 128] = [const { AtomicU32::new(0) }; 128];

pub fn record_switch(core: usize, task_id: u64, frame: u64, rip: u64, cs: u64, flags: u64) {
    let slot = SWITCH_AT[core].fetch_add(1, Ordering::Relaxed) as usize % 16;
    for (s, v) in SWITCHES[core][slot]
        .iter()
        .zip([task_id, frame, rip, cs << 32 | (flags & 0xFFFF_FFFF)])
    {
        s.store(v, Ordering::Relaxed);
    }
}

/// Calls `f(index, [task, frame, rip, cs_flags])` for the core's recent switches, oldest first.
pub fn for_each_recent_switch(core: usize, mut f: impl FnMut(usize, [u64; 4])) {
    let end = SWITCH_AT[core].load(Ordering::Relaxed) as usize;
    for i in end.saturating_sub(16)..end {
        f(i, SWITCHES[core][i % 16].each_ref().map(|a| a.load(Ordering::Relaxed)));
    }
}

/// Latency classes. Interactive tasks (input, display, the desktop) run ahead of
/// everything else queued on their core, so a key press or a frame never waits behind
/// disk work or a busy program. A streak limit keeps them from starving the rest.
pub const CLASS_INTERACTIVE: usize = 0;
pub const CLASS_NORMAL: usize = 1;
/// sexdisplay, silk-shell, sexinput, sexusb, silkbar. Sound (sexbell) stays normal:
/// its device ring covers a scheduling delay, and it needs a deadline class instead.
pub const INTERACTIVE_DOMAINS: [u64; 5] = [1, 3, 4, 5, 6];
/// Mechanism-only priority hint: one domain nominated by an interactive domain (e.g.
/// silk-shell's focused window) receives interactive class, bounded by URGENT_STREAK.
static PRIORITY_HINT_DOMAIN: AtomicU64 = AtomicU64::new(0);

pub fn set_priority_hint(pd: u64) {
    PRIORITY_HINT_DOMAIN.store(pd, Ordering::Relaxed);
}

pub fn class_of(pd: u64) -> usize {
    if INTERACTIVE_DOMAINS.contains(&pd)
        || (pd != 0 && pd == PRIORITY_HINT_DOMAIN.load(Ordering::Relaxed))
    {
        CLASS_INTERACTIVE
    } else {
        CLASS_NORMAL
    }
}

/// Wake-to-run latency per class: wakes, total and worst TSC cycles, and a histogram
/// by powers of two from 1024 cycles (bucket i holds waits below 1024 << i).
pub const BUCKETS: usize = 24;
static LATENCY: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
static HISTOGRAM: [[AtomicU64; BUCKETS]; 2] = [const { [const { AtomicU64::new(0) }; BUCKETS] }; 2];

pub fn note_latency_cycles(pd: u64, cycles: u64) {
    if cycles > 1 << 40 { return; }
    let class = class_of(pd);
    let [count, total, worst] = &LATENCY[class];
    let bucket = ((64 - (cycles >> 10).leading_zeros()) as usize).min(BUCKETS - 1);
    HISTOGRAM[class][bucket].fetch_add(1, Ordering::Relaxed);
    count.fetch_add(1, Ordering::Relaxed);
    total.fetch_add(cycles, Ordering::Relaxed);
    worst.fetch_max(cycles, Ordering::Relaxed);
}

/// Returns `(wakes, avg_cycles, max_cycles, histogram)` for `class` if any wakes occurred.
pub fn latency_snapshot(class: usize) -> Option<(u64, u64, u64, [u64; BUCKETS])> {
    let [count, total, worst] = &LATENCY[class];
    let n = count.load(Ordering::Relaxed);
    if n == 0 { return None; }
    let mut hist = [0u64; BUCKETS];
    for (i, b) in HISTOGRAM[class].iter().enumerate() { hist[i] = b.load(Ordering::Relaxed); }
    Some((n, total.load(Ordering::Relaxed) / n, worst.load(Ordering::Relaxed), hist))
}

/// How many domains actually run close together, which is how many hardware
/// keys they would want at once. Measurement only: decides nothing.
static ACTIVE_WINDOW_MASK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SECOND_MASK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WINDOW_START: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SECOND_START: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WINDOW_PEAK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SWITCHES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LOG_BUDGET: AtomicU32 = AtomicU32::new(600);
const ACTIVE_WINDOW_TICKS: u64 = 10;
const ACTIVE_SECOND_TICKS: u64 = 1000;

/// Records a dispatch of `pd` at tick `now`. Returns `Some((second_distinct, window_peak, switches, mask))`
/// once per second while the log budget lasts.
pub fn note_dispatch(pd: u64, now: u64) -> Option<(u32, u64, u64, u64)> {
    let bit = 1u64 << (pd & 63);
    ACTIVE_WINDOW_MASK.fetch_or(bit, Ordering::Relaxed);
    ACTIVE_SECOND_MASK.fetch_or(bit, Ordering::Relaxed);
    ACTIVE_SWITCHES.fetch_add(1, Ordering::Relaxed);
    if now.wrapping_sub(ACTIVE_WINDOW_START.load(Ordering::Relaxed)) >= ACTIVE_WINDOW_TICKS {
        ACTIVE_WINDOW_START.store(now, Ordering::Relaxed);
        let distinct = ACTIVE_WINDOW_MASK.swap(0, Ordering::Relaxed).count_ones() as u64;
        ACTIVE_WINDOW_PEAK.fetch_max(distinct, Ordering::Relaxed);
    }
    if now.wrapping_sub(ACTIVE_SECOND_START.load(Ordering::Relaxed)) >= ACTIVE_SECOND_TICKS {
        ACTIVE_SECOND_START.store(now, Ordering::Relaxed);
        if ACTIVE_LOG_BUDGET.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1)).is_ok() {
            let mask = ACTIVE_SECOND_MASK.swap(0, Ordering::Relaxed);
            return Some((
                mask.count_ones(),
                ACTIVE_WINDOW_PEAK.swap(0, Ordering::Relaxed),
                ACTIVE_SWITCHES.swap(0, Ordering::Relaxed),
                mask,
            ));
        }
    }
    None
}
