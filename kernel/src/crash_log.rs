// SPDX-License-Identifier: GPL-3.0-only
//! Crash records the kernel keeps for this start (see `sex_pdx::crash_log`), and the one
//! memory area that outlives a restart: when the kernel stops, it writes the record and
//! the end of its log to a few pages BOOT keeps out of the allocator, and the next start
//! reads them back. RAM keeps its contents across a warm restart on PCs and in QEMU; a
//! power cut loses them, so the stop screen restarts the machine by itself. Files then
//! copies every record to the reserved ring on disk, which survives anything.
use core::sync::atomic::{AtomicU64, Ordering};
use sex_kernel_rules::crash_log_fmt::{
    self as fmt, CrashRing, CrashSyscallOps, EarlierStop, NotifyTracker, ProbeGate, ProbeTrigger,
    SyscallInput,
};
use sex_pdx::crash_log as wire;
use spin::Mutex;

/// Physical home of the kept stop: 48 MiB, low enough to be RAM on any PC, above where
/// firmware and the boot allocator's first pages live, and the same on every start.
pub use sex_kernel_rules::crash_log_fmt::{PSTORE_BYTES, PSTORE_PHYS, TAIL_BYTES};

static PSTORE_VIRT: AtomicU64 = AtomicU64::new(0);
static BOOT_ID: AtomicU64 = AtomicU64::new(0);
static RING: Mutex<CrashRing> = Mutex::new(CrashRing::new());
/// The last start's stop, if this start found one: its record and its log's end.
static EARLIER: Mutex<EarlierStop> = Mutex::new(EarlierStop::new());

pub fn boot_id() -> u64 {
    BOOT_ID.load(Ordering::Relaxed)
}

/// True when the kept-stop pages lie wholly in RAM the memory map calls usable.
pub fn pstore_usable(memmap: &limine::request::MemmapResponse) -> bool {
    memmap.entries().iter().any(|e| fmt::pstore_entry_usable(e.type_, e.base, e.length))
}

/// After memory is up: a fresh boot id, and whatever the last start kept.
pub fn init(hhdm: u64, pstore: bool) {
    let tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let mut r = 0u64;
    // RDRAND only where CPUID says it exists (leaf 1, ECX bit 30); otherwise the TSC alone.
    let rdrand = (unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 30) != 0
        && unsafe { core::arch::x86_64::_rdrand64_step(&mut r) } == 1)
        .then_some(r);
    BOOT_ID.store(fmt::mix_boot_id(tsc, rdrand), Ordering::Relaxed);
    if !pstore {
        crate::serial_println!("[crash.pstore] available=0");
        return;
    }
    let virt = hhdm + PSTORE_PHYS;
    PSTORE_VIRT.store(virt, Ordering::Release);
    let page = unsafe { core::slice::from_raw_parts_mut(virt as *mut u8, PSTORE_BYTES as usize) };
    // This start's stop, if it comes, replaces it; the record lives on in the ring and on disk.
    if let Some(f) = EARLIER.lock().load_from_pstore(page, &mut RING.lock()) {
        NOTIFY.record_added();
        crate::serial_println!(
            "[crash.pstore.found] boot={:#x} seq={} kind={} tail={}",
            f.boot, f.seq, f.kind, f.tail_ok as u8
        );
    } else {
        crate::serial_println!("[crash.pstore] available=1 found=0");
    }
}

/// Shown at the top of the boot log, then the start goes on.
pub fn show_earlier_on_boot_screen() -> bool {
    let e = EARLIER.lock();
    let Some((boot, seq, note)) = e.boot_note(wire::domain_name) else { return false };
    let (lines, n) = note.lines(e.tail());
    crate::console::pin_note(&lines[..n]);
    crate::serial_println!("[crash.boot.shown] boot={:#x} seq={}", boot, seq);
    crate::console::showing()
}

fn uptime_ms() -> u64 {
    crate::interrupts::TICKS.load(Ordering::Relaxed)
}

/// A service or program faulted and the kernel ended it.
pub fn fault(pd: u32, vector: u64, rip: u64, addr: u64, error: u64, what: &str) {
    let (seq, kind) = RING.lock().record_fault(
        boot_id(), uptime_ms(), pd, wire::domain_name(pd), vector, rip, addr, error, what,
    );
    NOTIFY.record_added();
    crate::serial_println!(
        "[crash.record] seq={} kind={} pd={} vector={} rip={:#x}",
        seq, kind, pd, vector, rip
    );
}

/// A service was started again, or given up on.
pub fn service(pd: u32, restarts: u32, gave_up: bool) {
    let (seq, kind) = RING.lock().record_service(
        boot_id(), uptime_ms(), pd, wire::domain_name(pd), restarts, gave_up,
    );
    NOTIFY.record_added();
    crate::serial_println!(
        "[crash.record] seq={} kind={} pd={} restarts={}",
        seq, kind, pd, restarts
    );
}

/// From the stop path, other cores halted: keep the stop where the next start finds it.
/// Takes no lock that a halted core could hold.
pub fn kernel_stop(message: &[u8], core: u32, pd: u32, tail: &[u8; TAIL_BYTES]) {
    unsafe { RING.force_unlock(); }
    let bytes = RING.lock().record_kernel_stop(boot_id(), uptime_ms(), core, pd, message);
    NOTIFY.record_added();
    let virt = PSTORE_VIRT.load(Ordering::Acquire);
    if virt == 0 {
        return;
    }
    let page = unsafe { core::slice::from_raw_parts_mut(virt as *mut u8, PSTORE_BYTES as usize) };
    fmt::pstore_write(page, &bytes, tail);
    crate::serial::write_stopped(b"[crash.pstore.kept]\n");
}

/// How long the stop screen stays before the machine restarts.
pub fn stop_restart_seconds() -> u32 {
    fmt::parse_stop_restart_seconds(option_env!("SEXOS_STOP_RESTART_SECONDS"))
}

/// From the timer: tell Files when the ring holds records it has not been told of.
static NOTIFY: NotifyTracker = NotifyTracker::new();
pub fn poll() {
    let Some(added) = NOTIFY.pending() else { return };
    let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(fmt::FILES_PD) else { return };
    if crate::ipc::notify(pd, wire::OP_NOTICE, [added as u64, 0, 0]) {
        NOTIFY.mark_notified(added);
    }
}

// ── SYS_CRASH_LOG ──────────────────────────────────────────────────────────────

/// A test build's pending "end this service at its next syscall".
static PROBE_KILL: ProbeGate = ProbeGate::new();

/// Test builds: the domain marked for ending is the caller; end it as a fault would.
#[inline(always)]
pub fn probe_pending(pd: u32) -> bool {
    if option_env!("SEXOS_CRASH_PROBE").is_none() {
        return false;
    }
    // Busy and hang probes wait until the service holds a message it took.
    match PROBE_KILL.poll(pd, crate::service_restart::holding(pd)) {
        ProbeTrigger::None => false,
        ProbeTrigger::Hang => {
            crate::serial_println!("[crash.probe.hang] pd={}", pd);
            crate::service_restart::freeze(pd);
            false
        }
        ProbeTrigger::Fault => true,
    }
}

/// A hot swap being gathered: (caller, target, image so far).
static HOTSWAP_STAGE: Mutex<(u32, u32, alloc::vec::Vec<u8>)> =
    Mutex::new((0, 0, alloc::vec::Vec::new()));

struct KernelOps;

impl CrashSyscallOps for KernelOps {
    fn boot_id(&self) -> u64 { boot_id() }
    fn with_ring<R>(&self, f: impl FnOnce(&mut CrashRing) -> R) -> R { f(&mut RING.lock()) }
    fn copy_to_user(&self, dst: u64, valid_len: usize, src: &[u8]) -> bool {
        if !crate::syscalls::validate_user_bytes(dst, valid_len, true) {
            return false;
        }
        if !src.is_empty() {
            crate::smap::user(|| unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, src.len())
            });
        }
        true
    }
    fn copy_from_user(&self, dst: &mut [u8], src: u64) -> bool {
        if !crate::syscalls::validate_user_bytes(src, dst.len(), false) {
            return false;
        }
        crate::smap::user(|| unsafe {
            core::ptr::copy_nonoverlapping(src as *const u8, dst.as_mut_ptr(), dst.len())
        });
        true
    }
    fn restarts_or_peer(&self, caller: u32, slot: u64) -> Result<(u64, u64), u64> {
        if slot == 0 {
            return Ok((crate::service_restart::restarts_of(caller) as u64, 0));
        }
        let holder = crate::ipc::DOMAIN_REGISTRY.get(caller).ok_or(wire::DENIED)?;
        let state = crate::service_restart::peer_state(holder, slot)?;
        Ok((state.epoch, state.life as u64))
    }
    fn read_log(&self, tail: bool, offset: usize, out: &mut [u8]) -> (usize, usize) {
        // The boot log's first part (head) or newest part (tail), for a PC with no serial port.
        if tail { crate::console::log_at(offset, out) } else { crate::console::log_head(offset, out) }
    }
    fn keep(&self, caller: u32, addr: u64, pages: u64) -> bool {
        crate::service_restart::keep(caller, addr, pages)
    }
    fn probe_trigger(&self, arg: u64) {
        if arg == 0 {
            crate::serial_println!("[crash.probe.kernel]");
            panic!("crash probe: the kernel was asked to stop");
        }
        let pd = arg & 0xff;
        crate::serial_println!(
            "[crash.probe.service] pd={} busy={} hang={}",
            pd, (arg & wire::PROBE_BUSY != 0) as u8, (arg & wire::PROBE_HANG != 0) as u8
        );
        PROBE_KILL.arm(arg as u32);
        // A service waiting for messages makes no syscall until something wakes it.
        if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(pd as u32) {
            crate::scheduler::unpark_thread(pd.main_task.load(Ordering::Acquire));
        }
    }
    fn hotswap(
        &self,
        is_part: bool,
        caller: u32,
        target: u32,
        offset: u64,
        buf: u64,
        len: usize,
    ) -> Result<Option<u64>, u64> {
        // The image is gathered here a part at a time (r8 = its offset; 0 starts over), so
        // the caller needs no buffer of its own; OP_HOTSWAP with no bytes swaps it in.
        let mut stage = HOTSWAP_STAGE.lock();
        let (sc, st, bytes) = &mut *stage;
        let slen = bytes.len();
        let commit = fmt::apply_hotswap_stage(
            is_part, caller, target, offset, len, sc, st, slen,
            |reset, at, len| {
                if reset {
                    *bytes = alloc::vec::Vec::new();
                }
                if len == 0 {
                    return Ok(());
                }
                if !crate::syscalls::validate_user_bytes(buf, len, false) {
                    return Err(wire::INVALID);
                }
                if bytes.try_reserve_exact(len).is_err() {
                    return Err(wire::FULL);
                }
                bytes.resize(at + len, 0);
                self.copy_from_user(&mut bytes[at..at + len], buf);
                Ok(())
            },
        )?;
        if !commit {
            return Ok(None);
        }
        let elf = core::mem::take(bytes);
        drop(stage);
        crate::service_restart::replace_image(target, &elf).map(Some)
    }
}

pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let caller = crate::core_local::CoreLocal::get().current_pd();
    let out = fmt::dispatch_syscall(
        SyscallInput {
            caller,
            op: regs.rdi,
            arg: regs.rsi,
            buf: regs.rdx,
            r8: regs.r8,
            r10: regs.r10,
            probe_enabled: option_env!("SEXOS_CRASH_PROBE").is_some(),
            is_spindle: sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller),
            denim_pd: sex_pdx::denim::DENIM_PD as u64,
        },
        &KernelOps,
    );
    regs.rsi = out.rsi;
    regs.rdx = out.rdx;
    out.ret
}
