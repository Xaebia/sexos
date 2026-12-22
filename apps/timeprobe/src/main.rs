// SPDX-License-Identifier: GPL-3.0-only
//! Lab fixture for the CR4.TSD time-oracle trap (moonshot #3 wave 4).
//!
//! Run as a program record: `run timeprobe` (a program record, not an app row).
//! On a normal image CR4.TSD is clear and these are hardware time/entropy.
//! On a `lab-tsc-trap` image the kernel emulates `RDTSC`/`RDTSCP` from its
//! FRX1 oracle; `RDRAND` is not trapped and is printed as the uncovered case.
#![no_std]
#![no_main]

use core::arch::asm;

#[inline(never)]
fn rdtsc() -> u64 {
    let (lo, hi): (u32, u32);
    unsafe {
        asm!("rdtsc", out("eax") lo, out("edx") hi, options(nostack, nomem));
    }
    ((hi as u64) << 32) | lo as u64
}

#[inline(never)]
fn rdtscp() -> (u64, u32) {
    let (lo, hi, aux): (u32, u32, u32);
    unsafe {
        asm!("rdtscp", out("eax") lo, out("edx") hi, out("ecx") aux, options(nostack, nomem));
    }
    ((((hi as u64) << 32) | lo as u64), aux)
}

#[inline(never)]
fn direct_rdrand() -> (u64, bool) {
    let mut value: u64 = 0;
    let ok = unsafe { core::arch::x86_64::_rdrand64_step(&mut value) } == 1;
    (value, ok)
}

fn digest(mut h: u64, x: u64) -> u64 {
    for b in x.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let t0 = rdtsc();
    let t1 = rdtsc();
    let (t2, aux) = rdtscp();
    let (entropy, entropy_ok) = direct_rdrand();
    let t3 = rdtsc();
    let state_digest = digest(digest(digest(0xcbf2_9ce4_8422_2325u64, t0), t1), t2);
    let state_digest = digest(state_digest, t3);
    sex_pdx::serial_record!("[timeprobe] call=0 op=rdtsc value={:#018x}", t0);
    sex_pdx::serial_record!("[timeprobe] call=1 op=rdtsc value={:#018x}", t1);
    sex_pdx::serial_record!(
        "[timeprobe] call=2 op=rdtscp value={:#018x} aux={:#010x}",
        t2,
        aux
    );
    sex_pdx::serial_record!("[timeprobe] call=3 op=rdtsc value={:#018x}", t3);
    sex_pdx::serial_record!(
        "[timeprobe] direct_entropy ok={} value={:#018x} trapped=0 (UNCOVERED)",
        entropy_ok as u8,
        entropy
    );
    sex_pdx::serial_record!("[timeprobe] digest={:#018x}", state_digest);
    sex_pdx::serial_record!("[timeprobe] complete");
    sex_pdx::task_finish(0)
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[timeprobe] fatal panic");
    sex_pdx::task_finish(2)
}
