// SPDX-License-Identifier: GPL-3.0-only
//! `run gpufault`: faults the RTX on purpose, to show that the fault stays this
//! program's own. It gives its GPU queue commands at an address where nothing is
//! mapped. The GPU raises a page fault on this program's channel; the service must say
//! "lost" to this program, keep every other program running, and open the lane again
//! when this one has left. Receipts: `[gpufault] ...`; the service's side is
//! `phase=lane_fault`, `phase=lane_quarantined` and `phase=lane_reopened`.
#![no_std]
#![no_main]

use core::sync::atomic::{AtomicBool, Ordering};

const HEAP_BYTES: usize = 256 << 10;
static mut ARENA: [u8; HEAP_BYTES] = [0; HEAP_BYTES];
/// A spin lock (this program runs on one task; talc wants a RawMutex).
struct Lock(AtomicBool);
unsafe impl talc::lock_api::RawMutex for Lock {
    #[allow(clippy::declare_interior_mutable_const)]
    const INIT: Self = Lock(AtomicBool::new(false));
    type GuardMarker = talc::lock_api::GuardSend;
    fn lock(&self) { while !self.try_lock() { core::hint::spin_loop(); } }
    fn try_lock(&self) -> bool { self.0.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() }
    unsafe fn unlock(&self) { self.0.store(false, Ordering::Release); }
}
#[global_allocator]
// SAFETY: ARENA is only ever touched through this allocator.
static HEAP: talc::TalcLock<Lock, talc::source::Claim> =
    talc::TalcLock::new(unsafe { talc::source::Claim::array(&raw mut ARENA) });

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[gpufault.fatal] {}", info);
    sex_pdx::task_finish(1);
}

/// In the range programs may use, 4 GiB above the first address the client hands out.
const NOTHING_HERE: u64 = sex_satin_v3::VA_START + (4 << 30);

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut gpu = match sex_satin_v3::Gpu::open() {
        Ok(gpu) => gpu,
        Err(why) => {
            sex_pdx::serial_record!("[gpufault] stopped step=open reason={}", why);
            sex_pdx::task_finish(2);
        }
    };
    let started = sex_pdx::get_ticks();
    let first = gpu.exec(NOTHING_HERE, 16);
    let told_ms = sex_pdx::get_ticks().saturating_sub(started);
    // The queue stays lost: a second submit must be refused, not run or hang.
    let second = gpu.exec(NOTHING_HERE, 16);
    let good = first == Err("lost") && second == Err("lost");
    sex_pdx::serial_record!("[gpufault] complete first={:?} second={:?} told_ms={} pass={}", first, second, told_ms, good as u8);
    sex_pdx::task_finish(if good { 0 } else { 3 });
}
