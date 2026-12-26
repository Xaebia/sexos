//! Where the kernel's own boot time goes, in TSC cycles, from the start of `init::init`
//! to the hand-over to services. One `[boot.kernel.cost]` line at the hand-over; the
//! boot time gate (`scripts/boot_time_gate.py`) compares it with host wall time, so a
//! cost that only shows under nested KVM (VM exits, waking halted cores) is named
//! instead of guessed.
use core::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy)]
pub enum Bucket { Spawn = 0, Zero = 1, Serial = 2, PciWalk = 3, Log = 4, Services = 5, Memory = 6, Grants = 7, Iommu = 8, Devices = 9, Capture = 10, Records = 11, Dgpu = 12, Devmgr = 13, Network = 14, Revive = 15 }
/// `log` is every logged line (formatting, the log ring, the screen) and lies inside the
/// others. The rest are consecutive stretches of `init` (`lap`); what they leave
/// of the window is the hand-over after the DMA domains.
const NAMES: [&str; 16] = ["spawn", "zero", "serial", "pci_walk", "log", "services", "memory", "grants", "iommu", "devices",
    "capture", "records", "dgpu", "devmgr", "network", "revive"];
static CYCLES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static UNITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static START: AtomicU64 = AtomicU64::new(0);
static LAP: AtomicU64 = AtomicU64::new(0);
/// Ends a stretch of `init`: the cycles since the stretch before it ended go to `bucket`.
pub fn lap(bucket: Bucket) { add(bucket, LAP.swap(now(), Ordering::Relaxed), 1); }
static OPEN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[inline] pub fn now() -> u64 { unsafe { core::arch::x86_64::_rdtsc() } }
pub fn begin() { START.store(now(), Ordering::Relaxed); LAP.store(now(), Ordering::Relaxed); OPEN.store(true, Ordering::Release); }
/// Adds the cycles since `since` and `units` (pages, bytes, calls) to a bucket while
/// the window is open; costs nothing after the hand-over.
#[inline] pub fn add(bucket: Bucket, since: u64, units: u64) {
    if !OPEN.load(Ordering::Relaxed) { return; }
    CYCLES[bucket as usize].fetch_add(now().saturating_sub(since), Ordering::Relaxed);
    UNITS[bucket as usize].fetch_add(units, Ordering::Relaxed);
}
pub fn report() {
    if !OPEN.swap(false, Ordering::AcqRel) { return; }
    let window = now().saturating_sub(START.load(Ordering::Relaxed));
    use core::fmt::Write;
    // Four parts a line: the log keeps only a line's first 256 bytes.
    for (n, names) in NAMES.chunks(4).enumerate() {
        let mut line = crate::console::Text::<320>::new();
        let _ = match n {
            0 => write!(line, "[boot.kernel.cost] window_cycles={} shootdowns={}", window, crate::smp::tlb::sent()),
            _ => write!(line, "[boot.kernel.cost.more]"),
        };
        for (i, name) in names.iter().enumerate().map(|(i, name)| (n * 4 + i, name)) {
            let _ = write!(line, " {}_cycles={} {}_units={}", name, CYCLES[i].load(Ordering::Relaxed), name, UNITS[i].load(Ordering::Relaxed));
        }
        crate::serial_println!("{}", core::str::from_utf8(line.as_bytes()).unwrap_or("[boot.kernel.cost] utf8"));
    }
}
