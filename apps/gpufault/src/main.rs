// SPDX-License-Identifier: GPL-3.0-only
//! `run gpufault`: faults the RTX on purpose, to show that the fault stays this
//! program's own. Three sessions, 3 s apart, reach for an address where nothing is mapped
//! in three ways ([`Fault`]). Each time the service must say "lost" to this program, keep
//! every other program running, and open the lane again when the session is closed. Receipts: `[gpufault] ...`; the service's side is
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

#[derive(Clone, Copy, Debug)]
enum Fault {
    /// Commands at an address with nothing there. The service refuses them itself.
    Commands,
    /// Good commands whose copy engine writes there: the graphics engine faults.
    Write,
    /// Good commands that release a semaphore there: the command fetcher (PBDMA) faults,
    /// while another program's work may be on the graphics engine.
    Semaphore,
}

/// One session that ends lost. Ok: it was told so, and a second submit was refused too.
fn fault(kind: Fault) -> Result<u64, &'static str> {
    use sex_satin::push::{self, method, Push};
    /// Host methods of `clc56f.h`: SEM_ADDR_LO (4 words on), SEM_EXECUTE = RELEASE, 32 bit.
    const SEMAPHORE: [u32; 7] = [
        1 << 29 | 4 << 16 | 0x5c >> 2, NOTHING_HERE as u32, (NOTHING_HERE >> 32) as u32, 1, 0,
        1 << 29 | 1 << 16 | 0x6c >> 2, 1,
    ];
    let mut gpu = sex_satin_v3::Gpu::open()?;
    let mut words = [0u32; 32];
    let count = match kind {
        Fault::Commands => 0,
        Fault::Semaphore => {
            words[..SEMAPHORE.len()].copy_from_slice(&SEMAPHORE);
            SEMAPHORE.len()
        }
        Fault::Write => {
            let mut p = Push::new(&mut words);
            p.inc(push::SUBC_COMPUTE, method::SET_OBJECT, &[COMPUTE]).map_err(|_| "push")?;
            push::upload_inline(&mut p, NOTHING_HERE, &[1]).map_err(|_| "push")?;
            p.len()
        }
    };
    let (va, count) = if count == 0 {
        (NOTHING_HERE, 16)
    } else {
        let region = gpu.sysmem(1)?;
        let at = gpu.cpu(region.va, count as u64 * 4).ok_or("cpu")?;
        for (i, word) in words[..count].iter().enumerate() {
            // SAFETY: inside the zeroed page above.
            unsafe { at.add(i).write_volatile(*word) };
        }
        (region.va, count as u32)
    };
    let started = sex_pdx::get_ticks();
    let first = gpu.exec(va, count);
    let told_ms = sex_pdx::get_ticks().saturating_sub(started);
    // The queue stays lost: a second submit must be refused, not run or hang.
    let second = gpu.exec(va, count);
    gpu.close()?;
    if first == Err("lost") && second == Err("lost") { Ok(told_ms) } else { Err("not_told") }
}

/// `AMPERE_COMPUTE_B`.
const COMPUTE: u32 = 0xc7c0;
/// Between two faults, so that a log shows which of them stopped another program.
const PAUSE_MS: u64 = 3_000;

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut good = true;
    for (n, kind) in [Fault::Commands, Fault::Write, Fault::Semaphore].into_iter().enumerate() {
        if n > 0 {
            let since = sex_pdx::get_ticks();
            while sex_pdx::get_ticks().saturating_sub(since) < PAUSE_MS {
                sex_pdx::sys_yield();
            }
        }
        let result = fault(kind);
        good &= result.is_ok();
        sex_pdx::serial_record!("[gpufault] kind={:?} told_ms={:?}", kind, result);
    }
    sex_pdx::serial_record!("[gpufault] complete pass={}", good as u8);
    sex_pdx::task_finish(if good { 0 } else { 3 });
}
