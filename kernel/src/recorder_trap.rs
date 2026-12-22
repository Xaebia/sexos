// SPDX-License-Identifier: GPL-2.0-or-later
//! Laboratory-only ring-3 time trap for the flight-recorder probe.
//!
//! The ordinary kernel leaves `CR4.TSD=0`: user code reads the hardware TSC
//! directly (`_rdtsc` intrinsics), which a ring-3 recorder cannot observe.
//! With the `lab-tsc-trap` feature the first AP — core 1, the program/guest
//! core, after its IDT is loaded — sets bit 2.  Desktop and service cores keep
//! real time, so their timing loops are untouched.  A program record running
//! on core 1 and executing ring-3 RDTSC/RDTSCP takes #GP; the general-protection
//! handler calls [`emulate_user_tsc`], which decodes the faulting instruction,
//! writes the architectural result registers from a deterministic sequence
//! and advances RIP past it.  Every answer is appended to an FRX1 `Ring` as a
//! `ClockRead` record.
//!
//! This intercepts time only, on all user tasks of the lab image.  It does NOT
//! trap RDRAND/RDSEED, RDTSCP's AUX comes from a fixed zero, and no replay
//! cursor is wired yet: those remain explicit uncovered classes in the report.

use crate::serial_println;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use sex_flight_recorder::tsc_trap::{emulate, oracle_value, TscInstruction, TSC_ORACLE_BASE};
use sex_flight_recorder::{Kind, Ring, PAGE_RECORDS};
use spin::Mutex;
use x86_64::structures::idt::InterruptStackFrame;

/// Set only after this core has CR4.TSD on.  The #GP handler consults it.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Next oracle sequence number.  Atomic because ring-3 code can run on any core.
static NEXT: AtomicU64 = AtomicU64::new(0);
/// One 4 KiB FRX1 page: 64-byte header + 72 56-byte records.
static JOURNAL: Mutex<Ring<PAGE_RECORDS>> = Mutex::new(Ring::new());

/// Called once in the core-1 AP entry after its IDT and CoreLocal exist.
/// Other cores never set TSD.  Idempotent.
pub fn enable_this_core() {
    use x86_64::registers::control::{Cr4, Cr4Flags};
    let core = crate::core_local::CoreLocal::get().core_id;
    let mut cr4 = Cr4::read();
    cr4.insert(Cr4Flags::TIMESTAMP_DISABLE);
    unsafe {
        Cr4::write(cr4);
    }
    ENABLED.store(true, Ordering::Release);
    serial_println!(
        "[recorder.tsd] enabled=1 core={} cr4={:#x} oracle_base={:#x}",
        core,
        Cr4::read().bits(),
        TSC_ORACLE_BASE
    );
}

/// Handle a ring-3 #GP that was deliberately caused by CR4.TSD.
/// Returns true if the instruction was emulated and RIP already advanced;
/// every other #GP (or a disabled probe) returns false to the normal path.
///
/// # Safety
/// `stack_frame` must point at the real interrupt frame whose saved GPRs are
/// exactly the layout pushed by `general_protection_fault_stub`:
/// at `frame - 16*8` RAX, `frame - 14*8` RCX, `frame - 13*8` RDX (ascending
/// from RAX: rax, rbx, rcx, rdx, ... then error code, RIP).
pub unsafe fn emulate_user_tsc(stack_frame: &mut InterruptStackFrame, error_code: u64) -> bool {
    if !ENABLED.load(Ordering::Acquire) || error_code != 0 {
        return false;
    }
    let rip = stack_frame.instruction_pointer.as_u64();
    // The CPU fetched the instruction at RIP; read only the 3 bytes the decoder
    // can need.  This path runs only for the lab feature.
    let bytes = core::slice::from_raw_parts(rip as *const u8, 3);
    let Some((instruction, len)) = TscInstruction::decode(bytes) else {
        return false;
    };

    let sequence = NEXT.fetch_add(1, Ordering::AcqRel);
    let value = oracle_value(sequence);
    let effect = emulate(sequence, instruction);

    let base = stack_frame as *mut InterruptStackFrame as *mut u64;
    core::ptr::write_volatile(base.offset(-16), effect.rax); // saved RAX
    core::ptr::write_volatile(base.offset(-13), effect.rdx); // saved RDX
    if let Some(rcx) = effect.rcx {
        core::ptr::write_volatile(base.offset(-14), rcx); // saved RCX (RDTSCP only)
    }
    core::ptr::write_volatile(base, rip.wrapping_add(len as u64)); // saved RIP

    let ordinal = {
        let mut journal = JOURNAL.lock();
        journal.push(
            sequence,
            Kind::ClockRead,
            instruction.source(),
            value,
            rip,
            0,
        )
    };
    let name = match instruction {
        TscInstruction::Rdtsc => "rdtsc",
        TscInstruction::Rdtscp => "rdtscp",
    };
    serial_println!(
        "[recorder.tsc] ordinal={} instruction={} value={:#x} rip={:#x} journal_next={}",
        ordinal,
        name,
        value,
        rip,
        JOURNAL.lock().next_ordinal()
    );
    true
}
