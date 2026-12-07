//! Drag D5: the AMD SVM mechanism behind syscall 110 (`sex_pdx::vm`), beside VT-x in
//! `vmx.rs`, which keeps the VMs, loans and syscall and calls here on AMD machines.
//!
//! Kernel growth inside the Drag allowance (Andreas, 2026-11-14; docs/handoff/
//! DRAG_VIRTUAL_MACHINES_DESIGN_2026_11_14.md, phase D5): EFER.SVME, the VMCB, nested
//! paging and VMRUN only run in ring 0. Every exit goes back to the program as the same
//! VMX-shaped record (`sex_pdx::vm::svm::translate`), so drag, Crossdress and dragtest
//! run unchanged on Ryzen.
//!
//! Safety shape, as on Intel: SVM is entered only inside `OP_VCPU_RUN`, on the calling
//! core, and EFER.SVME is cleared again before the call returns. GIF is cleared around
//! the whole switch; the guest runs with the host's interrupts and NMIs intercepted
//! (V_INTR_MASKING, so the guest's IF and CR8 never mask the host), and they are taken
//! by the host right after STGI. CLGI, STGI, VMRUN, VMLOAD, VMSAVE, SKINIT, INVD and
//! XSETBV never run in a guest. The VMCB is rewritten from the vCPU's `State` on every
//! run (all clean bits off), so a vCPU may run on any core. Every guest uses ASID 1; a
//! core flushes it when it runs a different vCPU than last time, the vCPU last ran on
//! another core, or a nested table lost a mapping (`vmx::EPT_GENERATION`).
use core::sync::atomic::{AtomicU64, Ordering};
use sex_kernel_rules::vm_decode::{self, SvmCaps};
use sex_pdx::vm::{self as abi, Reason};
use x86_64::registers::model_specific::Msr;

use crate::serial_println;

const CORES: usize = crate::scheduler::task_ownership::MAX_CORES as usize;

/// What this machine's SVM offers, probed once.
pub type Caps = SvmCaps;

/// Per core: the VMCB, the host's VMSAVE area and the host save area (VM_HSAVE_PA).
static REGIONS: [AtomicU64; CORES * 3] = [const { AtomicU64::new(0) }; CORES * 3];
/// Per core: the vCPU that ran last and the nested-table generation it flushed at.
static LAST: [AtomicU64; CORES] = [const { AtomicU64::new(0) }; CORES];
static SEEN: [AtomicU64; CORES] = [const { AtomicU64::new(0) }; CORES];
/// The I/O (12 KiB) and MSR (8 KiB) permission maps, every bit set: every port and
/// MSR access exits. Shared by every guest, read only by the CPU.
static MAPS: AtomicU64 = AtomicU64::new(0);

fn cpuid(leaf: u32) -> core::arch::x86_64::CpuidResult {
    core::arch::x86_64::__cpuid_count(leaf, 0)
}
fn rdmsr(n: u32) -> u64 {
    unsafe { Msr::new(n).read() }
}
fn hhdm(frame: u64) -> u64 {
    frame + crate::HHDM_REQUEST.response().expect("SVM_HHDM").offset
}

/// SVM is on this CPU (CPUID 8000_0001 ECX.SVM): the VMX path is not.
pub fn present() -> bool {
    vm_decode::svm_present(cpuid(0x8000_0000).eax, cpuid(0x8000_0001).ecx)
}

/// Firmware lock, nested paging and ASIDs; then the permission maps. Logs
/// `[drag] svm=...` the first time (`vmx::caps`).
pub fn probe() -> Result<Caps, Reason> {
    let leaf = cpuid(0x8000_000A);
    vm_decode::check_svm_probe(rdmsr(vm_decode::MSR_VM_CR), leaf.ebx, leaf.edx)
        .map_err(crate::vmx::probe_reason)?;
    let maps = match MAPS.load(Ordering::Acquire) {
        0 => {
            // Order 3: 32 KiB, the I/O map in the first 12 KiB, the MSR map at 16 KiB.
            let base = crate::memory::allocator::GLOBAL_ALLOCATOR
                .alloc(3)
                .ok_or(Reason::Controls)?;
            unsafe { core::ptr::write_bytes(hhdm(base) as *mut u8, 0xFF, 8 * 4096) };
            MAPS.store(base, Ordering::Release);
            base
        }
        m => m,
    };
    Ok(vm_decode::decode_svm_caps(leaf.edx, rdmsr(vm_decode::MSR_EFER), maps))
}

pub fn describe(c: &Caps) {
    let leaf = cpuid(0x8000_000A);
    serial_println!(
        "[drag] svm=available asids={} npt=1 nrips={} flush_by_asid={} nx={} decode_assists={}",
        leaf.ebx,
        c.nrips as u8,
        c.flush_by_asid as u8,
        c.nx as u8,
        (leaf.edx >> 7) & 1
    );
}

fn region(i: usize) -> Option<u64> {
    let held = REGIONS[i].load(Ordering::Acquire);
    if held != 0 {
        return Some(held);
    }
    let frame = crate::program_frames::take()?;
    REGIONS[i].store(frame, Ordering::Release);
    Some(frame)
}

/// One VMRUN and #VMEXIT on this core. `key` names the vCPU (for the TLB), `extra` is
/// its CR2, which `State` does not carry, and the core it last ran on plus one (0 = never
/// ran); `msrs` are its SYSCALL MSRs and KERNEL_GS_BASE, which VMLOAD/VMSAVE swap. Restores PKRU (guest
/// WRPKRU) and EFER; VMRUN and VMLOAD restore the rest of the host.
pub unsafe fn enter(
    c: &Caps,
    core: usize,
    key: u64,
    st: &mut abi::State,
    extra: &mut [u64; 3],
    msrs: &mut abi::SyscallMsrs,
    ncr3: u64,
    event: u32,
    error: u32,
    exit: &mut abi::Exit,
) -> Result<(u32, u32), (u64, u64)> {
    use x86_64::registers::control::Cr4;
    let (Some(vmcb), Some(host), Some(hsave)) =
        (region(core * 3), region(core * 3 + 1), region(core * 3 + 2))
    else {
        return Err((abi::EXHAUSTED, 0));
    };
    let v = &mut *(hhdm(vmcb) as *mut vm_decode::VmcbPage);
    core::ptr::write_bytes(v.0.as_mut_ptr(), 0, 4096);
    let generation = crate::vmx::EPT_GENERATION.load(Ordering::Acquire);
    // Flush when this core ran another vCPU since, a nested table lost a mapping, or the
    // vCPU ran elsewhere last: its INVLPGs there never reached this core's TLB.
    let moved = extra[2] != core as u64 + 1;
    extra[2] = core as u64 + 1;
    let flush = (SEEN[core].swap(generation, Ordering::AcqRel) != generation)
        | (LAST[core].swap(key, Ordering::AcqRel) != key)
        | moved;
    let msr_vals = [msrs.star, msrs.lstar, msrs.cstar, msrs.sfmask, msrs.kernel_gs_base];
    let guest_in = crate::vmx::to_core_state(st);
    vm_decode::write_vmcb(c, v, &guest_in, extra[0], msr_vals, ncr3, event, error, flush);
    let cr4 = Cr4::read_raw();
    let pkru = if cr4 & vm_decode::CR4_PKE != 0 {
        crate::pku::rdpkru()
    } else {
        0
    };
    let efer = rdmsr(vm_decode::MSR_EFER);
    Msr::new(vm_decode::MSR_EFER).write(efer | vm_decode::EFER_SVME);
    Msr::new(vm_decode::MSR_VM_HSAVE_PA).write(hsave);
    sexos_svm_enter(&mut st.regs, vmcb, host);
    Msr::new(vm_decode::MSR_EFER).write(efer);
    if cr4 & vm_decode::CR4_PKE != 0 {
        crate::pku::wrpkru(pkru);
    }
    let (guest_out, cr2, kgs, rec) = vm_decode::read_vmcb(c, v);
    crate::vmx::apply_core_state(st, guest_out, true);
    extra[0] = cr2;
    msrs.kernel_gs_base = kgs;
    crate::vmx::fill_exit(exit, rec, st.regs);
    Ok(rec.vectoring)
}

extern "C" {
    fn sexos_svm_enter(regs: *mut abi::Regs, vmcb: u64, host: u64);
}
// rdi = the guest's registers, rsi = the VMCB, rdx = the host's VMSAVE area (physical).
// Called with interrupts off. CLGI holds every interrupt and NMI across the switch;
// STI lets the guest be interrupted (V_INTR_MASKING: the host's IF decides), and after
// #VMEXIT (GIF still 0) CLI then STGI leaves them pending for the host. RAX, RSP, RIP and
// RFLAGS travel in the VMCB; the other general registers are swapped here.
core::arch::global_asm!(
    r#"
.global sexos_svm_enter
sexos_svm_enter:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdx
    push rsi
    push rdi
    clgi
    mov rax, rdx
    vmsave rax
    mov rax, rsi
    vmload rax
    mov rbx, [rdi + 8]
    mov rcx, [rdi + 16]
    mov rdx, [rdi + 24]
    mov rsi, [rdi + 32]
    mov rbp, [rdi + 48]
    mov r8, [rdi + 56]
    mov r9, [rdi + 64]
    mov r10, [rdi + 72]
    mov r11, [rdi + 80]
    mov r12, [rdi + 88]
    mov r13, [rdi + 96]
    mov r14, [rdi + 104]
    mov r15, [rdi + 112]
    mov rdi, [rdi + 40]
    sti
    vmrun rax
    push rdi
    mov rdi, [rsp + 8]
    mov [rdi + 8], rbx
    mov [rdi + 16], rcx
    mov [rdi + 24], rdx
    mov [rdi + 32], rsi
    mov [rdi + 48], rbp
    mov [rdi + 56], r8
    mov [rdi + 64], r9
    mov [rdi + 72], r10
    mov [rdi + 80], r11
    mov [rdi + 88], r12
    mov [rdi + 96], r13
    mov [rdi + 104], r14
    mov [rdi + 112], r15
    pop rax
    mov [rdi + 40], rax
    mov rax, [rsp + 8]
    vmsave rax
    mov rax, [rsp + 16]
    vmload rax
    cli
    stgi
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"#
);
