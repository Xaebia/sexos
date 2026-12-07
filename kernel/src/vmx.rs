//! Drag D1: the Intel VT-x mechanism behind syscall 110 (`sex_pdx::vm`). The VMs, loans
//! and the syscall live here for both vendors; on AMD (D5) entry and exit are `svm.rs`
//! and the guest-physical tables are nested page tables instead of EPT.
//!
//! Kernel growth, approved by Andreas on 2026-11-14 (docs/handoff/DRAG_VIRTUAL_MACHINES_
//! DESIGN_2026_11_14.md): VMX instructions, the VMCS, EPT and VM entry/exit only run in
//! ring 0. Everything a VMM decides (devices, I/O, CPUID, MSRs, HLT) goes back to the
//! program as an exit record.
//!
//! Safety shape: VMX is entered only inside `OP_VCPU_RUN`, on the calling core, with
//! interrupts off, and left (VMCLEAR, VMXOFF, CR4.VMXE cleared) before the call returns.
//! A machine whose programs never call SYS_VM never runs a VMX instruction, and no core
//! stays in VMX operation between calls, so INIT/SIPI and the stop screen behave as before.
//! The vCPU lives in memory as a `sex_pdx::vm::State`; every run writes the whole VMCS
//! from it, so a vCPU may run on any core. A guest reaches only frames of its program's
//! own heap (checked by `app_resources::heap_frames`), and the VM ends before the run's
//! frames go back (`revoke`, called by `app_resources::retire`).
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use sex_kernel_rules::vm_decode::{
    self, vmcs, FeatureControlAction, GuestCoreState, MapError, ProbeError, SegmentState,
    VmxCaps as Caps,
};
use sex_pdx::vm::{self as abi, hw, Reason};
use spin::Mutex;
use x86_64::registers::model_specific::Msr;

use crate::capability::CapabilityData;
use crate::serial_println;

const CORES: usize = crate::scheduler::task_ownership::MAX_CORES as usize;

/// `extra`: CR2 (kept in the VMCB on AMD; slot 1 unused) and the core the vCPU last ran
/// on plus one (`svm::enter`). `msrs`: the guest's SYSCALL MSRs and KERNEL_GS_BASE.
struct Vcpu {
    state: abi::State,
    event: u32,
    event_error: u32,
    running: bool,
    extra: [u64; 3],
    msrs: abi::SyscallMsrs,
}
struct Vm {
    id: u64,
    pd: u32,
    root: u64,
    tables: Vec<u64>,
    loans: Vec<(u64, u64)>,
    vcpus: Vec<Vcpu>,
}
struct Machines {
    next: u64,
    vms: Vec<Vm>,
}
static VMS: Mutex<Machines> = Mutex::new(Machines {
    next: 1,
    vms: Vec::new(),
});

/// The vendor mechanism this machine runs guests with.
#[derive(Clone, Copy)]
enum Backend {
    Vmx(Caps),
    Svm(crate::svm::Caps),
}
static CAPS: Mutex<Option<Result<Backend, Reason>>> = Mutex::new(None);

/// Per core: the VMXON region and the VMCS every run on that core uses (taken on first use).
static REGIONS: [AtomicU64; CORES * 2] = [const { AtomicU64::new(0) }; CORES * 2];
/// Bumped whenever an EPT loses a mapping or is freed. A core whose last INVEPT is older
/// flushes every EPT translation before its next entry, so no stale guest-physical
/// translation outlives a destroyed VM on any core.
pub(crate) static EPT_GENERATION: AtomicU64 = AtomicU64::new(1);
static SEEN: [AtomicU64; CORES] = [const { AtomicU64::new(0) }; CORES];

fn rdmsr(n: u32) -> u64 {
    unsafe { Msr::new(n).read() }
}

pub(crate) fn probe_reason(e: ProbeError) -> Reason {
    match e {
        ProbeError::NoVmx => Reason::NoVmx,
        ProbeError::FirmwareLocked => Reason::FirmwareLocked,
        ProbeError::Controls => Reason::Controls,
        ProbeError::Ept => Reason::Ept,
        ProbeError::Basic => Reason::Basic,
        ProbeError::SvmDisabled => Reason::SvmDisabled,
        ProbeError::NoNpt => Reason::NoNpt,
    }
}

pub(crate) fn to_core_state(st: &abi::State) -> GuestCoreState {
    GuestCoreState {
        rax: st.regs.rax,
        rsp: st.regs.rsp,
        rip: st.regs.rip,
        rflags: st.regs.rflags,
        cr0: st.cr0,
        guest_cr3: st.guest_cr3,
        cr4: st.cr4,
        efer: st.efer,
        segments: st.segments.map(|s| SegmentState {
            base: s.base,
            limit: s.limit,
            access: s.access,
            selector: s.selector,
        }),
        gdtr_base: st.gdtr_base,
        idtr_base: st.idtr_base,
        gdtr_limit: st.gdtr_limit,
        idtr_limit: st.idtr_limit,
        interruptibility: st.interruptibility,
        activity: st.activity,
    }
}

pub(crate) fn apply_core_state(st: &mut abi::State, g: GuestCoreState, set_rax: bool) {
    if set_rax {
        st.regs.rax = g.rax;
    }
    st.regs.rsp = g.rsp;
    st.regs.rip = g.rip;
    st.regs.rflags = g.rflags;
    st.cr0 = g.cr0;
    st.guest_cr3 = g.guest_cr3;
    st.cr4 = g.cr4;
    st.efer = g.efer;
    for (dst, src) in st.segments.iter_mut().zip(g.segments.iter()) {
        dst.selector = src.selector;
        dst.limit = src.limit;
        dst.access = src.access;
        dst.base = src.base;
    }
    st.gdtr_base = g.gdtr_base;
    st.idtr_base = g.idtr_base;
    st.gdtr_limit = g.gdtr_limit;
    st.idtr_limit = g.idtr_limit;
    st.interruptibility = g.interruptibility;
    st.activity = g.activity;
}

/// What this machine's VMX (or, on AMD, SVM) offers, probed once: CPUID, the firmware
/// lock, and every control the mechanism needs. Logs `[drag] vmx=...` or `[drag] svm=...`
/// the first time.
fn caps() -> Result<Backend, Reason> {
    let mut slot = CAPS.lock();
    if let Some(c) = *slot {
        return c;
    }
    let vmx = core::arch::x86_64::__cpuid(1).ecx & (1 << 5) != 0;
    if !vmx && crate::svm::present() {
        let probed = crate::svm::probe().map(Backend::Svm);
        match probed {
            Ok(Backend::Svm(c)) => crate::svm::describe(&c),
            Err(r) => {
                serial_println!("[drag] svm=unavailable reason={}", r.name());
            }
            Ok(_) => {}
        }
        *slot = Some(probed);
        return probed;
    }
    let probed = probe();
    match probed {
        Ok(c) => {
            serial_println!(
                "[drag] vmx=available revision={:#x} pin={:#x} proc={:#x} proc2={:#x} exit={:#x} entry={:#x} preemption_timer={}",
                c.revision, c.pin, c.proc, c.proc2, c.exit, c.entry, c.timer_shift.is_some() as u8
            );
        }
        Err(r) => {
            serial_println!("[drag] vmx=unavailable reason={}", r.name());
        }
    }
    let probed = probed.map(Backend::Vmx);
    *slot = Some(probed);
    probed
}

fn probe() -> Result<Caps, Reason> {
    let ecx = core::arch::x86_64::__cpuid(1).ecx;
    vm_decode::probe_vmx(ecx, rdmsr).map_err(probe_reason)
}

fn held(pd: &crate::capability::ProtectionDomain) -> bool {
    matches!(
        pd.find_capability(abi::SLOT as u32).map(|c| c.data),
        Some(CapabilityData::Machine(g)) if g.holder_pd == pd.id
    )
}

/// Syscall 110.
pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd_ref();
    let (op, a, b, c, d) = (regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8);
    let reply = if !held(pd) {
        [abi::DENIED, 0, 0]
    } else {
        call(pd, op, a, b, c, d)
    };
    regs.rsi = reply[1];
    regs.rdx = reply[2];
    reply[0]
}

fn find(m: &mut Machines, pd: u32, vm: u64) -> Result<&mut Vm, u64> {
    m.vms
        .iter_mut()
        .find(|v| v.id == vm && v.pd == pd)
        .ok_or(abi::DENIED)
}
fn vcpu(m: &mut Machines, pd: u32, vm: u64, n: u64) -> Result<&mut Vcpu, u64> {
    find(m, pd, vm)?
        .vcpus
        .get_mut(n as usize)
        .ok_or(abi::INVALID)
}

fn call(
    pd: &crate::capability::ProtectionDomain,
    op: u64,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
) -> [u64; 3] {
    if op == abi::OP_INFO {
        return match caps() {
            Ok(_) => [abi::OK, 1, 0],
            Err(r) => [abi::OK, 0, r as u64],
        };
    }
    let Ok(caps) = caps() else {
        return [abi::UNAVAILABLE, 0, 0];
    };
    let result = match op {
        abi::OP_CREATE => create(pd.id),
        abi::OP_LEND_MEMORY => lend(&caps, pd, a, b, c, d),
        abi::OP_VCPU_CREATE => {
            let mut m = VMS.lock();
            find(&mut m, pd.id, a).and_then(|vm| {
                if vm.vcpus.len() >= vm_decode::MAX_VCPUS {
                    return Err(abi::EXHAUSTED);
                }
                vm.vcpus.push(Vcpu {
                    state: abi::State::real_mode(0, 0),
                    event: 0,
                    event_error: 0,
                    running: false,
                    extra: [0; 3],
                    msrs: abi::SyscallMsrs::default(),
                });
                Ok(vm.vcpus.len() as u64 - 1)
            })
        }
        abi::OP_VCPU_RUN => return run(&caps, pd.id, a, b, c, d),
        abi::OP_VCPU_GET_REGS | abi::OP_VCPU_SET_REGS => {
            let size = core::mem::size_of::<abi::State>();
            let get = op == abi::OP_VCPU_GET_REGS;
            let user_ok = if get {
                crate::syscalls::user_bytes_writable(c, size)
            } else {
                crate::syscalls::user_bytes_readable(c, size)
            };
            let mut m = VMS.lock();
            vcpu(&mut m, pd.id, a, b).and_then(|v| {
                if !user_ok || d != 0 {
                    return Err(abi::INVALID);
                }
                if v.running {
                    return Err(abi::BUSY);
                }
                crate::smap::user(|| unsafe {
                    if get {
                        (c as *mut abi::State).write_unaligned(v.state);
                    } else {
                        v.state = (c as *const abi::State).read_unaligned();
                    }
                });
                Ok(0)
            })
        }
        abi::OP_VCPU_MSRS => {
            let size = core::mem::size_of::<abi::SyscallMsrs>();
            let user_ok = if d == 0 {
                crate::syscalls::user_bytes_writable(c, size)
            } else {
                crate::syscalls::user_bytes_readable(c, size)
            };
            let mut m = VMS.lock();
            vcpu(&mut m, pd.id, a, b).and_then(|v| {
                if !user_ok || d > 1 {
                    return Err(abi::INVALID);
                }
                if v.running {
                    return Err(abi::BUSY);
                }
                if d == 0 {
                    crate::smap::user(|| unsafe {
                        (c as *mut abi::SyscallMsrs).write_unaligned(v.msrs);
                    });
                    return Ok(0);
                }
                let new = crate::smap::user(|| unsafe {
                    (c as *const abi::SyscallMsrs).read_unaligned()
                });
                if !new.valid() {
                    return Err(abi::INVALID);
                }
                v.msrs = new;
                Ok(0)
            })
        }
        abi::OP_INJECT => {
            let parsed = vm_decode::validate_inject_event(c, d);
            let mut m = VMS.lock();
            vcpu(&mut m, pd.id, a, b).and_then(|v| {
                let (ev, err) = parsed.ok_or(abi::INVALID)?;
                if v.event != 0 {
                    return Err(abi::BUSY);
                }
                v.event = ev;
                v.event_error = err;
                Ok(0)
            })
        }
        abi::OP_DESTROY => {
            let mut m = VMS.lock();
            match m.vms.iter().position(|v| v.id == a && v.pd == pd.id) {
                None => Err(abi::DENIED),
                Some(i) if m.vms[i].vcpus.iter().any(|v| v.running) => Err(abi::BUSY),
                Some(i) => {
                    let vm = m.vms.swap_remove(i);
                    drop(m);
                    free(vm);
                    Ok(0)
                }
            }
        }
        _ => Err(abi::INVALID),
    };
    match result {
        Ok(v) => [abi::OK, v, 0],
        Err(s) => [s, 0, 0],
    }
}

fn hhdm(frame: u64) -> u64 {
    frame + crate::HHDM_REQUEST.response().expect("VMX_HHDM").offset
}
fn entry(table: u64, i: usize) -> *mut u64 {
    (hhdm(table) + i as u64 * 8) as *mut u64
}

fn create(pd: u32) -> Result<u64, u64> {
    let mut m = VMS.lock();
    if m.vms.iter().filter(|v| v.pd == pd).count() >= vm_decode::MAX_VMS {
        return Err(abi::EXHAUSTED);
    }
    let root = crate::program_frames::take().ok_or(abi::EXHAUSTED)?;
    let id = m.next;
    m.next += 1;
    m.vms.push(Vm {
        id,
        pd,
        root,
        tables: Vec::new(),
        loans: Vec::new(),
        vcpus: Vec::new(),
    });
    serial_println!("[drag.vm] pd={} vm={} op=create", pd, id);
    Ok(id)
}

/// Maps `pages` of the caller's own heap at `va` into the VM at `gpa`. Nothing else can
/// be lent: not kernel memory, BOOT pages, device windows or another run's frames.
fn lend(
    caps: &Backend,
    pd: &crate::capability::ProtectionDomain,
    vm: u64,
    va: u64,
    gpa: u64,
    d: u64,
) -> Result<u64, u64> {
    let (pages, access) = vm_decode::validate_lend_args(gpa, d).ok_or(abi::INVALID)?;
    let mut frames = Vec::new();
    frames
        .try_reserve(pages as usize)
        .map_err(|_| abi::EXHAUSTED)?;
    // The program table first, then the VMs (the order `denim_out`, `code` and `retire`
    // take them in), and both held until the loans are recorded.
    crate::app_resources::heap_frames(
        pd,
        va,
        pages as usize,
        access & abi::WRITE != 0,
        &mut frames,
        |frames| {
            let mut m = VMS.lock();
            let vm = find(&mut m, pd.id, vm)?;
            for (n, &frame) in frames.iter().enumerate() {
                if let Err(e) = map(caps, vm, gpa + n as u64 * 4096, frame, access) {
                    for undo in 0..n as u64 {
                        unmap(vm, gpa + undo * 4096);
                    }
                    return Err(e);
                }
            }
            Ok(pages)
        },
    )
    .map_err(|e| {
        if e == crate::app_resource_state::RECALL {
            // Some of these pages are with Denim: it brings the run's pages back; try again.
            crate::denim::recall(pd.id);
            abi::BUSY
        } else {
            e
        }
    })
}

fn map(caps: &Backend, vm: &mut Vm, gpa: u64, frame: u64, access: u64) -> Result<(), u64> {
    // EPT and nested page tables share the 4-level shape and the low present bits.
    let (table_entry, leaf) = match caps {
        Backend::Vmx(_) => (
            vm_decode::ept_table_entry(0),
            vm_decode::ept_leaf_entry(frame, access),
        ),
        Backend::Svm(c) => (
            vm_decode::npt_table_entry(0),
            vm_decode::npt_leaf_entry(frame, access, c.nx),
        ),
    };
    vm_decode::walk_guest_table_map(
        vm.root,
        gpa,
        table_entry,
        leaf,
        |t, i| unsafe { entry(t, i).read_volatile() },
        |t, i, v| unsafe { entry(t, i).write_volatile(v) },
        || {
            let t = crate::program_frames::take()?;
            vm.tables.push(t);
            Some(t)
        },
    )
    .map_err(|e| match e {
        MapError::Exhausted => abi::EXHAUSTED,
        MapError::AlreadyMapped => abi::INVALID, // already lent there
    })?;
    vm.loans.push((gpa, frame));
    Ok(())
}

fn unmap(vm: &mut Vm, gpa: u64) {
    if vm_decode::walk_guest_table_unmap(
        vm.root,
        gpa,
        |t, i| unsafe { entry(t, i).read_volatile() },
        |t, i, v| unsafe { entry(t, i).write_volatile(v) },
    ) {
        vm.loans.retain(|l| l.0 != gpa);
        EPT_GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

fn free(vm: Vm) {
    // Every core flushes EPT translations before its next entry, before a table is reused.
    EPT_GENERATION.fetch_add(1, Ordering::AcqRel);
    for &t in vm.tables.iter().chain(core::iter::once(&vm.root)) {
        crate::program_frames::give(t);
    }
    serial_println!(
        "[drag.vm] pd={} vm={} op=destroy pages={} tables={}",
        vm.pd,
        vm.id,
        vm.loans.len(),
        vm.tables.len() + 1
    );
}

/// A program run ended (`app_resources::retire`): its VMs go before its frames do.
/// No vCPU of it can be running: the run's tasks are all dead.
pub fn revoke(pd: u32) {
    crate::iommu::end_client(pd);
    let gone: Vec<Vm> = VMS.lock().vms.extract_if(.., |v| v.pd == pd).collect();
    if !gone.is_empty() {
        serial_println!("[drag.vm.revoked] pd={} vms={}", pd, gone.len());
    }
    for vm in gone {
        free(vm);
    }
}

/// The frame is lent to one of this domain's VMs (`app_resources::code` will not seal it).
pub fn lent(pd: u32, frame: u64) -> bool {
    let vm = VMS
        .lock()
        .vms
        .iter()
        .any(|v| v.pd == pd && v.loans.iter().any(|l| l.1 == frame));
    vm || crate::iommu::client_lent(pd, frame)
}

fn run(caps: &Backend, pd: u32, vm: u64, n: u64, out: u64, flags: u64) -> [u64; 3] {
    let size = core::mem::size_of::<abi::Exit>();
    if flags & !abi::RUN_LOAD_REGS != 0 || !crate::syscalls::user_bytes_writable(out, size) {
        return [abi::INVALID, 0, 0];
    }
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    if core >= CORES {
        return [abi::UNAVAILABLE, 0, 0];
    }
    let (mut state, mut extra, mut msrs, eptp, event, error) = {
        let mut m = VMS.lock();
        let Ok(v) = find(&mut m, pd, vm) else {
            return [abi::DENIED, 0, 0];
        };
        let eptp = match caps {
            Backend::Vmx(_) => vm_decode::ept_pointer(v.root),
            Backend::Svm(_) => v.root,
        };
        let Some(c) = v.vcpus.get_mut(n as usize) else {
            return [abi::INVALID, 0, 0];
        };
        if c.running {
            return [abi::BUSY, 0, 0];
        }
        if flags & abi::RUN_LOAD_REGS != 0 {
            c.state.regs =
                crate::smap::user(|| unsafe { (out as *const abi::Exit).read_unaligned() }).regs;
        }
        c.running = true;
        let event = (c.event, c.event_error);
        c.event = 0;
        (c.state, c.extra, c.msrs, eptp, event.0, event.1)
    };
    let mut exit = abi::Exit::default();
    let result = x86_64::instructions::interrupts::without_interrupts(|| unsafe {
        match caps {
            Backend::Vmx(c) => enter(c, core, &mut state, &mut msrs, eptp, event, error, &mut exit),
            Backend::Svm(c) => crate::svm::enter(
                c,
                core,
                vm << 3 | n,
                &mut state,
                &mut extra,
                &mut msrs,
                eptp,
                event,
                error,
                &mut exit,
            ),
        }
    });
    if let Ok(c) = vcpu(&mut VMS.lock(), pd, vm, n) {
        c.state = state;
        c.extra = extra;
        c.msrs = msrs;
        c.running = false;
        // An event the exit cut short is delivered again; one never entered stays queued.
        if let Some((ev, err)) = vm_decode::next_pending_event(result.ok(), event, error) {
            c.event = ev;
            c.event_error = err;
        }
    }
    match result {
        Ok(_) if crate::syscalls::user_bytes_writable(out, size) => {
            crate::smap::user(|| unsafe { (out as *mut abi::Exit).write_unaligned(exit) });
            [abi::OK, 0, 0]
        }
        Ok(_) => [abi::INVALID, 0, 0],
        Err((status, detail)) => [status, detail, 0],
    }
}

/// One VM entry and exit on this core: VMXON, VMCS from `st`, VMLAUNCH, back, VMXOFF.
/// Restores what VMX or the guest may change and the host relies on: CR4, GDTR/IDTR
/// limits, the SYSCALL MSRs and KERNEL_GS_BASE (the guest's, loaded just before entry;
/// its SWAPGS changes KERNEL_GS_BASE without an exit, so that one is read back), PKRU.
unsafe fn enter(
    c: &Caps,
    core: usize,
    st: &mut abi::State,
    msrs: &mut abi::SyscallMsrs,
    eptp: u64,
    event: u32,
    error: u32,
    exit: &mut abi::Exit,
) -> Result<(u32, u32), (u64, u64)> {
    use x86_64::instructions::tables::{lgdt, lidt, sgdt, sidt};
    use x86_64::registers::control::{Cr0, Cr4};
    let unavailable = (abi::UNAVAILABLE, 0);
    let (Some(vmxon), Some(vmcs_frame)) = (region(core * 2, c.revision), region(core * 2 + 1, c.revision))
    else {
        return Err((abi::EXHAUSTED, 0));
    };
    match vm_decode::feature_control_action(rdmsr(vm_decode::MSR_FEATURE_CONTROL)) {
        FeatureControlAction::EnableAndLock(v) => Msr::new(vm_decode::MSR_FEATURE_CONTROL).write(v),
        FeatureControlAction::LockedDisabled => return Err(unavailable),
        FeatureControlAction::Ready => {}
    }
    let (cr0, cr4) = (Cr0::read_raw(), Cr4::read_raw());
    if !vm_decode::vmx_host_cr_ok(c, cr0, cr4) {
        return Err(unavailable);
    }
    let pkru = if cr4 & vm_decode::CR4_PKE != 0 {
        crate::pku::rdpkru()
    } else {
        0
    };
    let kernel_gs = rdmsr(vm_decode::MSR_KERNEL_GS_BASE);
    let host_syscall = vm_decode::SYSCALL_MSRS.map(rdmsr);
    let (gdt, idt) = (sgdt(), sidt());
    Cr4::write_raw(cr4 | vm_decode::CR4_VMXE);
    let mut result = Err(unavailable);
    if vmx(Op::On, vmxon) {
        result = (|| {
            if !vmx(Op::Clear, vmcs_frame) || !vmx(Op::Load, vmcs_frame) {
                return Err(unavailable);
            }
            let generation = EPT_GENERATION.load(Ordering::Acquire);
            if SEEN[core].swap(generation, Ordering::AcqRel) != generation {
                invept_all();
            }
            let tss = gdt.base.as_u64() + (selector(2) & 0xFFF8) as u64;
            let tr_base = hw::descriptor_base(*(tss as *const u64), *((tss + 8) as *const u64));
            if !load(
                c,
                st,
                eptp,
                event,
                error,
                cr0,
                cr4 | vm_decode::CR4_VMXE,
                [gdt.base.as_u64(), idt.base.as_u64(), tr_base],
            ) {
                return Err((abi::ENTRY_FAILED, vmread(vmcs::INSTRUCTION_ERROR)));
            }
            // Interrupts are off; an NMI here is the host's and enters in ring 0 (no SWAPGS).
            for (n, v) in vm_decode::guest_syscall_msrs(
                msrs.star,
                msrs.lstar,
                msrs.cstar,
                msrs.sfmask,
                msrs.kernel_gs_base,
            ) {
                Msr::new(n).write(v);
            }
            let entered = sexos_vmx_enter(&mut st.regs);
            msrs.kernel_gs_base = rdmsr(vm_decode::MSR_KERNEL_GS_BASE);
            match entered {
                0 => Ok(save(c, st, exit)),
                1 => Err(unavailable),
                _ => Err((abi::ENTRY_FAILED, vmread(vmcs::INSTRUCTION_ERROR))),
            }
        })();
        vmx(Op::Clear, vmcs_frame);
        core::arch::asm!("vmxoff", options(nostack));
    }
    Cr4::write_raw(cr4);
    lgdt(&gdt);
    lidt(&idt);
    Msr::new(vm_decode::MSR_KERNEL_GS_BASE).write(kernel_gs);
    for (i, v) in host_syscall.into_iter().enumerate() {
        Msr::new(vm_decode::MSR_STAR + i as u32).write(v);
    }
    if cr4 & vm_decode::CR4_PKE != 0 {
        crate::pku::wrpkru(pkru);
    }
    // An NMI that exited belongs to the host (the stop screen uses them).
    if result.is_ok() && vm_decode::is_host_nmi_exit(exit.reason, exit.interruption_info) {
        core::arch::asm!("int 2");
    }
    result
}

/// Writes the whole VMCS: host state of this core, controls, and the guest from `st`.
unsafe fn load(
    c: &Caps,
    st: &abi::State,
    eptp: u64,
    event: u32,
    error: u32,
    cr0: u64,
    cr4: u64,
    bases: [u64; 3],
) -> bool {
    let global_root: u64;
    core::arch::asm!("mov {}, cr3", out(reg) global_root, options(nomem, nostack));
    let guest = to_core_state(st);
    let mut ok = true;
    vm_decode::emit_vmcs_writes(
        c,
        [cr0, global_root, cr4],
        bases,
        selector,
        rdmsr,
        &guest,
        eptp,
        event,
        error,
        |f, v| ok &= vmwrite(f, v),
    );
    ok
}

pub(crate) fn fill_exit(exit: &mut abi::Exit, rec: vm_decode::VmxExitRecord, regs: abi::Regs) {
    *exit = abi::Exit {
        reason: rec.reason,
        instruction_len: rec.instruction_len,
        qualification: rec.qualification,
        guest_physical: rec.guest_physical,
        guest_linear: rec.guest_linear,
        instruction_info: rec.instruction_info,
        interruption_info: rec.interruption_info,
        interruption_error: rec.interruption_error,
        port: rec.port,
        io_size: rec.io_size,
        io_flags: rec.io_flags,
        regs,
    };
}

/// Reads the guest back into `st` and the exit into `exit`. Returns the IDT-vectoring
/// event the exit interrupted, to deliver again.
unsafe fn save(c: &Caps, st: &mut abi::State, exit: &mut abi::Exit) -> (u32, u32) {
    let (guest, rec) = vm_decode::decode_vmcs_exit(c, st.cr0, st.cr4, |f| vmread(f));
    apply_core_state(st, guest, false);
    fill_exit(exit, rec, st.regs);
    rec.vectoring
}

/// This core's VMXON region (even) or VMCS (odd), taken on first use and kept.
fn region(i: usize, revision: u32) -> Option<u64> {
    let held = REGIONS[i].load(Ordering::Acquire);
    if held != 0 {
        return Some(held);
    }
    let frame = crate::program_frames::take()?;
    unsafe { (hhdm(frame) as *mut u32).write_volatile(revision) };
    REGIONS[i].store(frame, Ordering::Release);
    Some(frame)
}

enum Op {
    On,
    Clear,
    Load,
}
unsafe fn vmx(op: Op, frame: u64) -> bool {
    let p: *const u64 = &frame;
    let f: u8;
    match op {
        Op::On => core::arch::asm!("vmxon qword ptr [{p}]", "setna {f}", p = in(reg) p, f = out(reg_byte) f, options(nostack)),
        Op::Clear => core::arch::asm!("vmclear qword ptr [{p}]", "setna {f}", p = in(reg) p, f = out(reg_byte) f, options(nostack)),
        Op::Load => core::arch::asm!("vmptrld qword ptr [{p}]", "setna {f}", p = in(reg) p, f = out(reg_byte) f, options(nostack)),
    }
    f == 0
}
unsafe fn vmwrite(field: u32, value: u64) -> bool {
    let f: u8;
    core::arch::asm!("vmwrite {0}, {1}", "setna {2}", in(reg) field as u64, in(reg) value, out(reg_byte) f, options(nostack));
    f == 0
}
unsafe fn vmread(field: u32) -> u64 {
    let v: u64;
    core::arch::asm!("vmread {0}, {1}", out(reg) v, in(reg) field as u64, options(nostack));
    v
}
unsafe fn invept_all() {
    let descriptor = [0u64; 2];
    core::arch::asm!("invept {0}, xmmword ptr [{1}]", in(reg) 2u64, in(reg) &descriptor, options(nostack));
}
/// CS (0), SS (1) or TR (2) of this core.
fn selector(which: u8) -> u16 {
    let v: u16;
    unsafe {
        match which {
            0 => core::arch::asm!("mov {0:x}, cs", out(reg) v, options(nomem, nostack)),
            1 => core::arch::asm!("mov {0:x}, ss", out(reg) v, options(nomem, nostack)),
            _ => core::arch::asm!("str {0:x}", out(reg) v, options(nomem, nostack)),
        }
    }
    v
}

extern "C" {
    fn sexos_vmx_enter(regs: *mut abi::Regs) -> u64;
}
// Loads the guest's general registers from `regs` (rdi) and launches. The VM exit lands at
// sexos_vmx_exit with the stack as it was at VMLAUNCH (HOST_RSP), saves them back and
// returns 0. A launch that fails returns 1 (VMfailInvalid) or 2 (VMfailValid).
core::arch::global_asm!(
    r#"
.global sexos_vmx_enter
sexos_vmx_enter:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdi
    mov rax, 0x6C14
    vmwrite rax, rsp
    lea rcx, [rip + sexos_vmx_exit]
    mov rax, 0x6C16
    vmwrite rax, rcx
    mov rax, [rdi]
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
    vmlaunch
    pop rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    mov eax, 1
    jc sexos_vmx_failed
    mov eax, 2
sexos_vmx_failed:
    ret
sexos_vmx_exit:
    push rdi
    mov rdi, [rsp + 8]
    mov [rdi], rax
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
    pop rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    xor eax, eax
    ret
"#
);
