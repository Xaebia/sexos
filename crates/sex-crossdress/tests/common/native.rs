// SPDX-License-Identifier: GPL-3.0-only
//! The native test vCPU (shared by tests/native.rs and tests/vulkan.rs): runs a cell's user code directly on the Linux test host, with no
//! hypervisor, so the Windows side can be tested where /dev/kvm is missing (this is the
//! host-test counterpart of CW2's in-SAS mode).
//!
//! The cell's user pages are mapped at their own guest addresses in the test process
//! (they are ordinary user addresses on Linux too) and copied in before each entry and
//! back after each exit, so the host side (`WinProcess`, `Host`) sees the same memory it
//! would under SYS_VM or KVM. Entry and exit both go through signal handlers: SIGUSR1
//! swaps the host's registers for the guest's, and the guest's `out 0xE0, eax` (#GP in
//! Linux ring 3, so SIGSEGV) swaps them back and reports the same I/O exit SYS_VM gives.
//! GS base is the TEB, as in the cell. Guest exceptions are not dispatched here: a real
//! fault is reported as an unexpected exit (the exception paths are gated on KVM).

use drag_vmm::vmm::Vcpu;
use sex_crossdress::cell::{Access, Cell, PAGE};
use sex_crossdress::process::TEB_VA;
use sex_pdx::vm::{exit, Exit, Regs, State};
use std::sync::Mutex;

/// One native test at a time: the guest state and the host's saved context are global,
/// and only one guest may own these addresses.
pub static NATIVE: Mutex<()> = Mutex::new(());

static mut HOST_GREGS: [i64; 23] = [0; 23];
static mut HOST_FP: [u8; 512] = [0; 512];
static mut GUEST: Regs = Regs { rax: 0, rbx: 0, rcx: 0, rdx: 0, rsi: 0, rdi: 0, rbp: 0, rsp: 0, r8: 0, r9: 0, r10: 0, r11: 0, r12: 0, r13: 0, r14: 0, r15: 0, rip: 0, rflags: 0 };
static mut GUEST_FP: [u8; 512] = [0; 512];
static mut FAULT: (i32, u64) = (0, 0);

/// libc's gregs order: R8..R15, RDI, RSI, RBP, RBX, RDX, RAX, RCX, RSP, RIP, EFL, ...
fn to_gregs(r: &Regs, g: &mut [i64; 23]) {
    let v = [r.r8, r.r9, r.r10, r.r11, r.r12, r.r13, r.r14, r.r15, r.rdi, r.rsi, r.rbp, r.rbx, r.rdx, r.rax, r.rcx, r.rsp, r.rip];
    for (i, x) in v.iter().enumerate() { g[i] = *x as i64; }
    g[libc::REG_EFL as usize] = ((r.rflags & 0x0CD5) | 0x202) as i64;
}
fn from_gregs(g: &[i64; 23]) -> Regs {
    let q = |i: libc::c_int| g[i as usize] as u64;
    Regs { r8: q(libc::REG_R8), r9: q(libc::REG_R9), r10: q(libc::REG_R10), r11: q(libc::REG_R11), r12: q(libc::REG_R12), r13: q(libc::REG_R13),
        r14: q(libc::REG_R14), r15: q(libc::REG_R15), rdi: q(libc::REG_RDI), rsi: q(libc::REG_RSI), rbp: q(libc::REG_RBP), rbx: q(libc::REG_RBX),
        rdx: q(libc::REG_RDX), rax: q(libc::REG_RAX), rcx: q(libc::REG_RCX), rsp: q(libc::REG_RSP), rip: q(libc::REG_RIP), rflags: q(libc::REG_EFL) }
}

unsafe fn gregs(uc: *mut libc::c_void) -> &'static mut [i64; 23] { &mut (*(uc as *mut libc::ucontext_t)).uc_mcontext.gregs }
unsafe fn fpregs(uc: *mut libc::c_void) -> *mut u8 { (*(uc as *mut libc::ucontext_t)).uc_mcontext.fpregs as *mut u8 }

/// SIGUSR1: enter the guest. The host's context is kept and the guest's loaded.
extern "C" fn enter(_: libc::c_int, _: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    unsafe {
        let g = gregs(uc);
        HOST_GREGS = *g;
        let fp = fpregs(uc);
        std::ptr::copy_nonoverlapping(fp, std::ptr::addr_of_mut!(HOST_FP) as *mut u8, 512);
        std::ptr::copy_nonoverlapping(std::ptr::addr_of!(GUEST_FP) as *const u8, fp, 512);
        let guest = GUEST;
        to_gregs(&guest, g);
        IN_GUEST.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// True from the entry into the guest until it leaves: only then is a timer tick a time slice.
static IN_GUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SIGALRM on the guest's thread (a per-thread timer): the end of a time slice, as a VM's
/// preemption timer gives. Outside the guest it is nothing.
extern "C" fn tick(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    if IN_GUEST.load(std::sync::atomic::Ordering::Relaxed) { leave(sig, info, uc); }
}

/// SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP from the guest: back to the host.
extern "C" fn leave(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    unsafe {
        IN_GUEST.store(false, std::sync::atomic::Ordering::Relaxed);
        let g = gregs(uc);
        GUEST = from_gregs(g);
        FAULT = (sig, (*info).si_addr() as u64);
        let fp = fpregs(uc);
        std::ptr::copy_nonoverlapping(fp, std::ptr::addr_of_mut!(GUEST_FP) as *mut u8, 512);
        std::ptr::copy_nonoverlapping(std::ptr::addr_of!(HOST_FP) as *const u8, fp, 512);
        *g = HOST_GREGS;
    }
}

fn install() {
    unsafe {
        // The exit handler runs on its own stack, never on the guest's.
        let size = 256 << 10;
        let stack = libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        assert_ne!(stack, libc::MAP_FAILED);
        let ss = libc::stack_t { ss_sp: stack, ss_flags: 0, ss_size: size };
        assert_eq!(libc::sigaltstack(&ss, std::ptr::null_mut()), 0);
        for (sig, f) in [(libc::SIGUSR1, enter as *const () as usize), (libc::SIGSEGV, leave as *const () as usize), (libc::SIGBUS, leave as *const () as usize),
            (libc::SIGILL, leave as *const () as usize), (libc::SIGFPE, leave as *const () as usize), (libc::SIGTRAP, leave as *const () as usize),
            (libc::SIGALRM, tick as *const () as usize)] {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = f;
            // No tick inside another handler: the contexts must swap whole.
            libc::sigaddset(&mut sa.sa_mask, libc::SIGALRM);
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
            assert_eq!(libc::sigaction(sig, &sa, std::ptr::null_mut()), 0);
        }
        let mut fp = [0u8; 512];
        fp[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        fp[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        fp[28..32].copy_from_slice(&0xFFFFu32.to_le_bytes()); // MXCSR mask
        GUEST_FP = fp;
    }
}

fn restore_default() {
    unsafe {
        for sig in [libc::SIGUSR1, libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGTRAP, libc::SIGALRM] { libc::signal(sig, libc::SIG_DFL); }
        let ss = libc::stack_t { ss_sp: std::ptr::null_mut(), ss_flags: libc::SS_DISABLE, ss_size: 0 };
        libc::sigaltstack(&ss, std::ptr::null_mut());
    }
}

fn prot(a: Access) -> i32 {
    libc::PROT_READ | if a.write { libc::PROT_WRITE } else { 0 } | if a.execute { libc::PROT_EXEC } else { 0 }
}

/// A vCPU that runs the cell's user code natively. Holds the address range it mapped.
pub struct Native { cell: *mut Cell, mapped: Vec<(u64, u64)>, lent: Vec<Loan>, state: State, pending: bool, pub exits: u64, timer: Option<libc::timer_t> }

/// Lent host memory as this vCPU shows it to the guest: `before` is None when the guest
/// address is a second mapping of the host's own pages.
struct Loan { va: u64, host: u64, bytes: usize, write: bool, before: Option<Vec<u8>> }

impl Native {
    /// Takes over the guest addresses for `cell` (None when Linux already uses one).
    pub fn new(cell: &mut Cell) -> Option<Native> {
        install();
        unsafe {
            // GS base = the TEB, as the cell's state sets it.
            if libc::syscall(libc::SYS_arch_prctl, 0x1001 /* ARCH_SET_GS */, TEB_VA) != 0 { return None; }
        }
        let mut n = Native { cell, mapped: Vec::new(), lent: Vec::new(), state: State::default(), pending: false, exits: 0, timer: None };
        if !n.map_new() { return None; }
        Some(n)
    }

    /// Time slices of `ms` milliseconds from now on (a timer that signals this thread
    /// only). Each one costs a whole copy of the cell's memory, so tests that need none
    /// leave it off.
    pub fn time_slices(&mut self, ms: u32) {
        unsafe {
            let mut ev: libc::sigevent = std::mem::zeroed();
            ev.sigev_notify = libc::SIGEV_THREAD_ID;
            ev.sigev_signo = libc::SIGALRM;
            ev.sigev_notify_thread_id = libc::syscall(libc::SYS_gettid) as i32;
            let mut t: libc::timer_t = std::mem::zeroed();
            if libc::timer_create(libc::CLOCK_MONOTONIC, &mut ev, &mut t) != 0 { return; }
            let step = libc::timespec { tv_sec: (ms / 1000) as _, tv_nsec: ((ms % 1000) * 1_000_000) as _ };
            let spec = libc::itimerspec { it_interval: step, it_value: step };
            libc::timer_settime(t, 0, &spec, std::ptr::null_mut());
            self.timer = Some(t);
        }
    }

    fn cell(&self) -> &mut Cell { unsafe { &mut *self.cell } }

    /// Maps the cell's user pages that are not mapped here yet.
    fn map_new(&mut self) -> bool {
        let maps: Vec<_> = self.cell().maps().iter().filter(|m| m.access.user).copied().collect();
        for m in maps {
            let bytes = m.pages * PAGE;
            // A run that NtProtectVirtualMemory split off lies inside one already mapped.
            if self.mapped.iter().any(|&(va, n)| va <= m.va && m.va + bytes <= va + n) { continue; }
            let p = unsafe { libc::mmap(m.va as *mut _, bytes as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0) };
            if p == libc::MAP_FAILED || p as u64 != m.va { eprintln!("[crossdress.native] cannot map {:#x}+{:#x}", m.va, bytes); return false; }
            self.mapped.push((m.va, bytes));
        }
        // Host memory lent into the cell (Cell::lend). Shared host mappings (a memfd, as
        // Mesa's software driver uses for device memory) are mapped a second time at the
        // guest address, which is what a VM gives. Private host memory cannot be: it gets
        // pages of its own, copied around each entry.
        let lent: Vec<_> = self.cell().lent().to_vec();
        self.lent.retain(|k| lent.iter().any(|l| l.va == k.va));
        for l in lent {
            let bytes = (l.pages * PAGE) as usize;
            if self.lent.iter().any(|k| k.va == l.va) { continue; }
            let p = unsafe { libc::mmap(l.va as *mut _, bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0) };
            if p == libc::MAP_FAILED || p as u64 != l.va { eprintln!("[crossdress.native] cannot map lent {:#x}+{:#x}", l.va, bytes); return false; }
            let alias = unsafe { libc::mremap(l.host as *mut _, 0, bytes, libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED, l.va as *mut libc::c_void) };
            let shared = alias != libc::MAP_FAILED;
            self.mapped.push((l.va, l.pages * PAGE));
            self.lent.push(Loan { va: l.va, host: l.host, bytes, write: l.write, before: if shared { None } else { Some(vec![0u8; bytes]) } });
        }
        true
    }

    /// Cell memory to the native pages (then each page gets its cell rights).
    fn copy_in(&mut self) {
        let ram = self.cell().ram.host_address();
        for m in self.cell().maps().iter().filter(|m| m.access.user) {
            let bytes = (m.pages * PAGE) as usize;
            unsafe {
                libc::mprotect(m.va as *mut _, bytes, libc::PROT_READ | libc::PROT_WRITE);
                std::ptr::copy_nonoverlapping((ram + m.gpa) as *const u8, m.va as *mut u8, bytes);
                libc::mprotect(m.va as *mut _, bytes, prot(m.access));
            }
        }
        // Private host memory: the guest gets a copy, and the copy is remembered so
        // that only what the guest changed goes back (a host thread may write meanwhile).
        for k in self.lent.iter_mut() {
            if let Some(before) = &mut k.before {
                unsafe {
                    std::ptr::copy_nonoverlapping(k.host as *const u8, before.as_mut_ptr(), k.bytes);
                    std::ptr::copy_nonoverlapping(before.as_ptr(), k.va as *mut u8, k.bytes);
                }
            }
        }
    }

    /// Native pages back to cell memory (only writable ones can have changed).
    fn copy_out(&mut self) {
        for k in self.lent.iter().filter(|k| k.write) {
            if let Some(before) = &k.before {
                let now = unsafe { std::slice::from_raw_parts(k.va as *const u8, k.bytes) };
                for i in (0..k.bytes).filter(|&i| now[i] != before[i]) { unsafe { *(k.host as *mut u8).add(i) = now[i]; } }
            }
        }
        let ram = self.cell().ram.host_address();
        for m in self.cell().maps().iter().filter(|m| m.access.user && m.access.write) {
            unsafe { std::ptr::copy_nonoverlapping(m.va as *const u8, (ram + m.gpa) as *mut u8, (m.pages * PAGE) as *const () as usize); }
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        if let Some(t) = self.timer.take() { unsafe { libc::timer_delete(t); } }
        for &(va, bytes) in &self.mapped { unsafe { libc::munmap(va as *mut _, bytes as *const () as usize); } }
        restore_default();
    }
}

impl Vcpu for Native {
    fn run(&mut self, e: &mut Exit, load_regs: bool) -> Result<(), u64> {
        let regs = if load_regs { e.regs } else if self.pending { self.state.regs } else { unsafe { GUEST } };
        self.pending = false;
        if !self.map_new() { return Err(2); }
        self.copy_in();
        unsafe {
            GUEST = regs;
            FAULT = (0, 0);
            // CPUID faults while the guest runs (where the machine can do that), as it
            // leaves a VT-x guest: the run loop answers it, and the guest sees the same
            // masked CPU as on SexOS.
            let faulting = libc::syscall(libc::SYS_arch_prctl, 0x1012 /* ARCH_SET_CPUID */, 0usize) == 0;
            libc::raise(libc::SIGUSR1);
            if faulting { libc::syscall(libc::SYS_arch_prctl, 0x1012, 1usize); }
        }
        self.copy_out();
        self.exits += 1;
        let (regs, (sig, addr)) = unsafe { (GUEST, FAULT) };
        *e = Exit { regs, ..Exit::default() };
        let mut op = [0u8; 2];
        let is_out = sig == libc::SIGSEGV && self.cell().read_user(regs.rip, &mut op).is_some() && op == [0xE7, 0xE0];
        if sig == libc::SIGALRM {
            e.reason = exit::PREEMPTED;
        } else if sig == libc::SIGSEGV && self.cell().read_user(regs.rip, &mut op).is_some() && op == [0x0F, 0xA2] {
            e.reason = exit::CPUID;
            e.instruction_len = 2;
        } else if is_out {
            e.reason = exit::IO;
            e.port = 0xE0;
            e.io_size = 4;
            e.io_flags = 0;
            e.instruction_len = 2;
        } else {
            eprintln!("[crossdress.native] guest fault sig={sig} addr={addr:#x} rip={:#x} rsp={:#x}", regs.rip, regs.rsp);
            // The words at the top of the stack: who called a bad address.
            let mut top = [0u8; 96];
            if self.cell().read_user(regs.rsp, &mut top).is_some() {
                let words: Vec<String> = top.chunks(8).map(|w| format!("{:#x}", u64::from_le_bytes(w.try_into().unwrap()))).collect();
                eprintln!("[crossdress.native] stack {}", words.join(" "));
            }
            eprintln!("[crossdress.native] rax={:#x} rcx={:#x} rdx={:#x} r8={:#x} r9={:#x}", regs.rax, regs.rcx, regs.rdx, regs.r8, regs.r9);
            e.reason = 0xFFFF;
        }
        Ok(())
    }
    fn get_state(&mut self, st: &mut State) -> Result<(), u64> { *st = self.state; st.regs = unsafe { GUEST }; Ok(()) }
    fn set_state(&mut self, st: &State) -> Result<(), u64> {
        // GS base = the running thread's TEB.
        if st.segments[5].base != self.state.segments[5].base && st.segments[5].base != 0 {
            unsafe { if libc::syscall(libc::SYS_arch_prctl, 0x1001 /* ARCH_SET_GS */, st.segments[5].base) != 0 { return Err(1); } }
        }
        self.state = *st;
        self.pending = true;
        Ok(())
    }
    fn fx_state(&mut self) -> Option<&mut [u8; 512]> { Some(unsafe { &mut *std::ptr::addr_of_mut!(GUEST_FP) }) }
    fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> { Err(1) }
}

