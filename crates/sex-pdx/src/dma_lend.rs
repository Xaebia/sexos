// SPDX-License-Identifier: GPL-3.0-only
//! Lending memory to a driver's devices through the IOMMU (syscall 90).
//!
//! With an IOMMU each driver service's devices have their own DMA domain: by
//! default they reach only the service's BOOT DMA pool (at its physical
//! address) and firmware-reserved memory. A service lends more of the memory
//! it already holds, a capability region such as a shared block buffer, and
//! gets back a device address to program into its hardware. Returning the
//! loan unmaps it and flushes the IOMMU, after which the device faults instead
//! of reaching the memory. Without an IOMMU the kernel refuses every loan, so
//! drivers keep bounce-copying through their pool.
//!
//! Registers: rax = 90, rdi = op, rsi/rdx/r10/r8 = arguments.
//! Reply: rax = status, rsi/rdx/r10/r8 = values.

pub const SYS_DMA: u64 = 90;

/// rsi = 1 when this service's devices are behind an active IOMMU,
/// rdx = domain id, r10 = faults seen, r8 = pages on loan.
pub const OP_INFO: u64 = 0;
/// rsi = region slot, rdx = byte offset, r10 = bytes, r8 = DEVICE_READ|DEVICE_WRITE.
/// Reply rsi = device address of the first byte, rdx = pages.
pub const OP_LEND: u64 = 1;
/// rsi = device address a LEND returned. Reply rsi = pages returned.
pub const OP_RETURN: u64 = 2;
/// Files only. rsi = region slot shared with the driver (the block buffer), rdx = client
/// domain, r10 = client heap address, r8 = bytes, within what the client offered
/// (OP_OFFER, used up by this). Reply rsi = device address, rdx = pages.
pub const OP_LEND_CLIENT: u64 = 3;
/// rsi = region slot, rdx = device address an OP_LEND_CLIENT returned.
pub const OP_RETURN_CLIENT: u64 = 4;
/// Any program: rsi = page-aligned address of its own heap, rdx = bytes (0 withdraws),
/// r10 = the one service that may lend it, r8 = what that service's devices may do
/// (DEVICE_READ|DEVICE_WRITE). r10 = 0 and r8 = 0: the next direct read may have the drive
/// write there (Files lends it, once). One offer stands per program and lender; a new
/// one replaces it.
pub const OP_OFFER: u64 = 5;
/// A driver with a large window (`LARGE_PDS`) lends a program's offered heap pages to
/// its own devices: rsi = client domain, rdx = client heap address, r10 = bytes (at most
/// `SELF_STEP`), r8 = DEVICE_READ|DEVICE_WRITE, no more than the offer names. The range
/// must start where the client's offer to this caller starts; it is taken off the
/// offer's front, and the rest stays offered. The caller must watch the client's run
/// (`app_lifecycle::watch`). Reply rsi = device address, rdx = pages. OP_RETURN ends it.
/// When the client's run ends first, the device addresses reach a spare page (writes
/// land there, reads fault) until the caller returns the loan.
pub const OP_LEND_SELF: u64 = 6;
/// Active Intel VT-d domain only: the caller's domain id, faults drained so far, how
/// many of them were blocked reads of device address 0, and the overflow epoch of the
/// units translating its devices (+1; 0 = none). Op 6 is OP_LEND_SELF (#1169).
pub const OP_VTD_FAULT_COUNTS: u64 = 7;
/// The service that shows a program's pixels (Display) offers them to a large-window
/// driver's devices, to read only: rsi = the caller's slot of its read-only view of that
/// program's pixel region, rdx = page-aligned offset in it, r10 = bytes (0 withdraws),
/// r8 = the driver. One such offer stands per program and driver, beside the program's
/// own; a new one replaces it. Reply rsi = the address in the caller's view, rdx = the
/// program: the driver names both in OP_LEND_SELF (DEVICE_READ, steps of `SELF_STEP` from
/// the front, no watch needed). A step is refused unless every page of it has been
/// drawn to. The loans end with the program's run like any other.
pub const OP_OFFER_SHOWN: u64 = 8;
/// OP_VTD_FAULT_COUNTS argument: with no loans out, drain first and refuse while a unit
/// still reports a pending record.
pub const VTD_DRAIN_AND_CHECK: u64 = 1;

/// The device may read the memory (the service sends it data).
pub const DEVICE_READ: u64 = 1;
/// OP_LEND only, with DEVICE_READ and/or DEVICE_WRITE: the loan goes into the caller's
/// large window (`LARGE_PDS` only, else `DENIED`). For loans that stay out while the
/// service works, such as the GPU service's view of Display's frames; the ordinary
/// window then stays empty for `OP_VTD_FAULT_COUNTS`. Returned with OP_RETURN as usual.
pub const DEVICE_LARGE: u64 = 4;
/// The device may write the memory (the service receives data). Needs the
/// region's WRITE right.
pub const DEVICE_WRITE: u64 = 2;

pub const DENIED: u64 = u64::MAX;
/// No IOMMU translates this service's devices; keep using the BOOT pool.
pub const NO_IOMMU: u64 = u64::MAX - 1;
/// The service's device-address window or loan table is full.
pub const EXHAUSTED: u64 = u64::MAX - 2;
/// RETURN: the IOMMU did not confirm its flush. The device may still reach
/// the memory; treat it as still lent (the device address is never reused).
pub const UNCERTAIN: u64 = u64::MAX - 3;
/// A fresh VT-d record was pending after the drain; ask again.
pub const VTD_PENDING: u64 = u64::MAX - 4;
/// A loan is out, so no quiescent snapshot.
pub const VTD_ACTIVE_LOANS: u64 = u64::MAX - 5;

/// Most loans a service may hold at once.
pub const MAX_LOANS: usize = 64;
/// Device-address window per service, in bytes.
pub const WINDOW_BYTES: u64 = 128 * 1024 * 1024;
/// Services whose devices map program memory for long (a GPU): they get a second,
/// large window and loan table for OP_LEND_SELF, prepared at BOOT only when the service
/// has a device behind an IOMMU.
pub const LARGE_PDS: [u32; 1] = [crate::nvidia_gpu::GPU_PD];
pub const LARGE_WINDOW_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const LARGE_LOANS: usize = 1024;
/// Most one OP_LEND_SELF lends, so the program table is held for a bounded time.
pub const SELF_STEP: u64 = 16 * 1024 * 1024;
/// Most of one program's memory a large-window service may hold lent at once.
pub const CLIENT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info { pub active: bool, pub domain: u64, pub faults: u64, pub pages_lent: u64 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loan { pub device_address: u64, pub pages: u64 }

#[cfg(target_arch = "x86_64")]
fn call(op: u64, a: u64, b: u64, c: u64, d: u64) -> [u64; 5] {
    let (status, r1, r2, r3, r4): (u64, u64, u64, u64, u64);
    unsafe { core::arch::asm!("syscall",
        inlateout("rax") SYS_DMA => status, in("rdi") op,
        inlateout("rsi") a => r1, inlateout("rdx") b => r2,
        inlateout("r10") c => r3, inlateout("r8") d => r4,
        out("rcx") _, out("r11") _, options(nostack)); }
    [status, r1, r2, r3, r4]
}

#[cfg(not(target_arch = "x86_64"))]
fn call(_op: u64, _a: u64, _b: u64, _c: u64, _d: u64) -> [u64; 5] {
    [DENIED, 0, 0, 0, 0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtdFaultCounts {
    pub domain: u64,
    pub drained: u64,
    pub page_zero_reads: u64,
    /// Overflows on the units translating the caller's devices, a pending one included.
    pub unit_overflows: Option<u64>,
}

pub fn vtd_fault_counts() -> Result<VtdFaultCounts, u64> { vtd_counts(0) }

/// Check the loan state and sample a freshly drained VT-d domain in one call.
pub fn drained_vtd_fault_counts() -> Result<VtdFaultCounts, u64> { vtd_counts(VTD_DRAIN_AND_CHECK) }

fn vtd_counts(mode: u64) -> Result<VtdFaultCounts, u64> {
    let [status, domain, drained, page_zero_reads, epoch] = call(OP_VTD_FAULT_COUNTS, mode, 0, 0, 0);
    if status != 0 { return Err(status); }
    Ok(VtdFaultCounts { domain, drained, page_zero_reads, unit_overflows: epoch.checked_sub(1) })
}

pub fn info() -> Info {
    let r = call(OP_INFO, 0, 0, 0, 0);
    if r[0] != 0 { return Info { active: false, domain: 0, faults: 0, pages_lent: 0 }; }
    Info { active: r[1] == 1, domain: r[2], faults: r[3], pages_lent: r[4] }
}

/// Lend `bytes` at `offset` of the region held at `slot` to this service's devices.
pub fn lend(slot: u64, offset: u64, bytes: u64, access: u64) -> Result<Loan, u64> {
    let r = call(OP_LEND, slot, offset, bytes, access);
    if r[0] != 0 { return Err(r[0]); }
    Ok(Loan { device_address: r[1], pages: r[2] })
}

/// End a loan. The device must be done with it: later DMA there faults.
pub fn give_back(device_address: u64) -> Result<u64, u64> {
    let r = call(OP_RETURN, device_address, 0, 0, 0);
    if r[0] != 0 { return Err(r[0]); }
    Ok(r[1])
}

/// Files: lend a waiting client's heap pages to the driver behind region `slot`.
pub fn lend_client(slot: u64, client: u32, va: u64, bytes: u64) -> Result<Loan, u64> {
    let r = call(OP_LEND_CLIENT, slot, client as u64, va, bytes);
    if r[0] != 0 { return Err(r[0]); }
    Ok(Loan { device_address: r[1], pages: r[2] })
}

/// A program: let the next direct read fill `bytes` at `va` (its own heap).
pub fn offer(va: u64, bytes: u64) -> Result<(), u64> {
    let r = call(OP_OFFER, va, bytes, 0, 0);
    if r[0] != 0 { return Err(r[0]); }
    Ok(())
}

/// A program: let `lender`'s devices use `bytes` at `va` (its own heap) with `access`;
/// the lender takes it in steps from the front. 0 bytes withdraws what is left.
pub fn offer_to(lender: u32, va: u64, bytes: u64, access: u64) -> Result<(), u64> {
    let r = call(OP_OFFER, va, bytes, lender as u64, access);
    if r[0] != 0 { return Err(r[0]); }
    Ok(())
}

/// Display: let `lender`'s devices read `bytes` at `offset` of its view `slot` of a
/// program's pixels (0 bytes withdraws). Answers the program and the view address the
/// lender passes to `lend_self`.
pub fn offer_shown(slot: u64, offset: u64, bytes: u64, lender: u32) -> Result<(u32, u64), u64> {
    let r = call(OP_OFFER_SHOWN, slot, offset, bytes, lender as u64);
    if r[0] != 0 { return Err(r[0]); }
    Ok((r[2] as u32, r[1]))
}

/// A large-window driver: lend the front of `client`'s offer to its own devices.
pub fn lend_self(client: u32, va: u64, bytes: u64, access: u64) -> Result<Loan, u64> {
    let r = call(OP_LEND_SELF, client as u64, va, bytes, access);
    if r[0] != 0 { return Err(r[0]); }
    Ok(Loan { device_address: r[1], pages: r[2] })
}

/// Files: end a client loan once the driver answered for every read into it.
pub fn give_back_client(slot: u64, device_address: u64) -> Result<u64, u64> {
    let r = call(OP_RETURN_CLIENT, slot, device_address, 0, 0);
    if r[0] != 0 { return Err(r[0]); }
    Ok(r[1])
}
