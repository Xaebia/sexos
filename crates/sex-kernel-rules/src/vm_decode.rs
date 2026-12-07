// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free VMX/SVM decode, control-field adjustment, EPT/NPT entry math,
//! VMCS/VMCB field serialization, and syscall argument validation for Drag VMs.
//!
//! Nothing here executes VMX/SVM instructions, reads MSRs, or touches kernel locks;
//! `kernel/src/vmx.rs` and `kernel/src/svm.rs` supply hardware register values and
//! execute the Ring-0 instructions while this module owns all bit-level rules.

pub const MAX_VMS: usize = 4; // per program run
pub const MAX_VCPUS: usize = 8; // per VM
/// Highest guest-physical address a loan may reach (512 GiB).
pub const GPA_LIMIT: u64 = 1 << 39;
/// VMX preemption timer slice in TSC cycles (a few ms at most), so a vCPU in a tight
/// loop returns to ring 3 and the scheduler even without a host interrupt.
pub const SLICE_TSC: u64 = 4_000_000;

pub const CR0_PE: u64 = 1;
pub const CR0_PG: u64 = 1 << 31;
pub const CR4_VMXE: u64 = 1 << 13;
pub const CR4_PKE: u64 = 1 << 22;
pub const EFER_LMA: u64 = 1 << 10;
pub const EFER_NXE: u64 = 1 << 11;
pub const EFER_SVME: u64 = 1 << 12;

// Architectural MSR indices used by VMX/SVM setup and guest switching.
pub const MSR_FEATURE_CONTROL: u32 = 0x3A;
pub const MSR_SYSENTER_CS: u32 = 0x174;
pub const MSR_SYSENTER_ESP: u32 = 0x175;
pub const MSR_SYSENTER_EIP: u32 = 0x176;
pub const MSR_VMX_BASIC: u32 = 0x480;
pub const MSR_VMX_PINBASED: u32 = 0x481;
pub const MSR_VMX_PROCBASED: u32 = 0x482;
pub const MSR_VMX_EXIT: u32 = 0x483;
pub const MSR_VMX_ENTRY: u32 = 0x484;
pub const MSR_VMX_MISC: u32 = 0x485;
pub const MSR_VMX_CR0_FIXED0: u32 = 0x486;
pub const MSR_VMX_CR0_FIXED1: u32 = 0x487;
pub const MSR_VMX_CR4_FIXED0: u32 = 0x488;
pub const MSR_VMX_CR4_FIXED1: u32 = 0x489;
pub const MSR_VMX_PROCBASED2: u32 = 0x48B;
pub const MSR_VMX_EPT_VPID_CAP: u32 = 0x48C;
pub const MSR_EFER: u32 = 0xC000_0080;
pub const MSR_STAR: u32 = 0xC000_0081;
pub const MSR_LSTAR: u32 = 0xC000_0082;
pub const MSR_CSTAR: u32 = 0xC000_0083;
pub const MSR_SFMASK: u32 = 0xC000_0084;
pub const MSR_FS_BASE: u32 = 0xC000_0100;
pub const MSR_GS_BASE: u32 = 0xC000_0101;
pub const MSR_KERNEL_GS_BASE: u32 = 0xC000_0102;
pub const MSR_VM_CR: u32 = 0xC001_0114;
pub const MSR_VM_HSAVE_PA: u32 = 0xC001_0117;

/// The four SYSCALL/SYSRET MSRs saved and restored around VMX entry.
pub const SYSCALL_MSRS: [u32; 4] = [MSR_STAR, MSR_LSTAR, MSR_CSTAR, MSR_SFMASK];

/// Pair each guest SYSCALL/SWAPGS MSR index with its value for pre-entry WRMSR.
pub const fn guest_syscall_msrs(
    star: u64,
    lstar: u64,
    cstar: u64,
    sfmask: u64,
    kernel_gs_base: u64,
) -> [(u32, u64); 5] {
    [
        (MSR_STAR, star),
        (MSR_LSTAR, lstar),
        (MSR_CSTAR, cstar),
        (MSR_SFMASK, sfmask),
        (MSR_KERNEL_GS_BASE, kernel_gs_base),
    ]
}

// ABI constants mirrored here so sex-kernel-rules stays dependency-free.
pub const ACCESS_READ: u64 = 1;
pub const ACCESS_WRITE: u64 = 2;
pub const ACCESS_EXEC: u64 = 4;
pub const EVENT_EXTERNAL: u32 = 0;
pub const EVENT_NMI: u32 = 2;
pub const EVENT_EXCEPTION: u32 = 3;
pub const EXIT_EXCEPTION_NMI: u32 = 0;
pub const EXIT_EXTERNAL_INTERRUPT: u32 = 1;
pub const EXIT_TRIPLE_FAULT: u32 = 2;
pub const EXIT_CPUID: u32 = 10;
pub const EXIT_HLT: u32 = 12;
pub const EXIT_INVD: u32 = 13;
pub const EXIT_RDPMC: u32 = 15;
pub const EXIT_VMCALL: u32 = 18;
pub const EXIT_VMX_INSTRUCTION: u32 = 20;
pub const EXIT_IO: u32 = 30;
pub const EXIT_RDMSR: u32 = 31;
pub const EXIT_WRMSR: u32 = 32;
pub const EXIT_INVALID_GUEST_STATE: u32 = 33;
pub const EXIT_MWAIT: u32 = 36;
pub const EXIT_MONITOR: u32 = 39;
pub const EXIT_EPT_VIOLATION: u32 = 48;
pub const EXIT_WBINVD: u32 = 54;
pub const EXIT_XSETBV: u32 = 55;
pub const EXIT_ENTRY_FAILURE: u32 = 1 << 31;
pub const EXIT_SVM_OTHER: u32 = 1 << 30;
pub const IO_IN: u8 = 1;
pub const IO_STRING: u8 = 2;
pub const IO_REP: u8 = 4;
pub const EPT_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

/// Intel VMCS field encodings (Intel SDM Appendix B).
pub mod vmcs {
    pub const PIN: u32 = 0x4000;
    pub const PROC: u32 = 0x4002;
    pub const PROC2: u32 = 0x401E;
    pub const EXIT_CTL: u32 = 0x400C;
    pub const ENTRY_CTL: u32 = 0x4012;
    pub const ENTRY_EVENT: u32 = 0x4016;
    pub const ENTRY_ERROR: u32 = 0x4018;
    pub const EPT_POINTER: u32 = 0x201A;
    pub const LINK: u32 = 0x2800;
    pub const GUEST_DEBUGCTL: u32 = 0x2802;
    pub const GUEST_EFER: u32 = 0x2806;
    pub const HOST_EFER: u32 = 0x2C02;
    pub const GUEST_PHYSICAL: u32 = 0x2400;
    pub const INSTRUCTION_ERROR: u32 = 0x4400;
    pub const REASON: u32 = 0x4402;
    pub const EXIT_EVENT: u32 = 0x4404;
    pub const EXIT_EVENT_ERROR: u32 = 0x4406;
    pub const IDT_VECTORING: u32 = 0x4408;
    pub const IDT_VECTORING_ERROR: u32 = 0x440A;
    pub const INSTRUCTION_LEN: u32 = 0x440C;
    pub const INSTRUCTION_INFO: u32 = 0x440E;
    pub const GDTR_LIMIT: u32 = 0x4810;
    pub const IDTR_LIMIT: u32 = 0x4812;
    pub const INTERRUPTIBILITY: u32 = 0x4824;
    pub const ACTIVITY: u32 = 0x4826;
    pub const TIMER: u32 = 0x482E;
    pub const HOST_SYSENTER_CS: u32 = 0x4C00;
    pub const CR0_MASK: u32 = 0x6000;
    pub const CR4_MASK: u32 = 0x6002;
    pub const CR0_SHADOW: u32 = 0x6004;
    pub const CR4_SHADOW: u32 = 0x6006;
    pub const QUALIFICATION: u32 = 0x6400;
    pub const GUEST_LINEAR: u32 = 0x640A;
    pub const GUEST_CR0: u32 = 0x6800;
    pub const GUEST_CR3: u32 = 0x6802;
    pub const GUEST_CR4: u32 = 0x6804;
    pub const GDTR_BASE: u32 = 0x6816;
    pub const IDTR_BASE: u32 = 0x6818;
    pub const GUEST_DR7: u32 = 0x681A;
    pub const GUEST_RSP: u32 = 0x681C;
    pub const GUEST_RIP: u32 = 0x681E;
    pub const GUEST_RFLAGS: u32 = 0x6820;
    pub const HOST_CR0: u32 = 0x6C00;
    pub const HOST_CR3: u32 = 0x6C02;
    pub const HOST_CR4: u32 = 0x6C04;
    pub const HOST_FS_BASE: u32 = 0x6C06;
    pub const HOST_GS_BASE: u32 = 0x6C08;
    pub const HOST_TR_BASE: u32 = 0x6C0A;
    pub const HOST_GDTR_BASE: u32 = 0x6C0C;
    pub const HOST_IDTR_BASE: u32 = 0x6C0E;
    pub const HOST_SYSENTER_ESP: u32 = 0x6C10;
    pub const HOST_SYSENTER_EIP: u32 = 0x6C12;
    // HOST_ES/DS/FS/GS (0xC00, 0xC06, 0xC08, 0xC0A) stay 0: their bases come from MSR fields.
    pub const HOST_CS: u32 = 0xC02;
    pub const HOST_SS: u32 = 0xC04;
    pub const HOST_TR: u32 = 0xC0C;

    /// Exception bitmap, #PF masks, CR3 targets, MSR load/store lists, entry length: none.
    pub const ZERO_CONTROLS: [u32; 8] = [
        0x4004, 0x4006, 0x4008, 0x400A, 0x400E, 0x4010, 0x4014, 0x401A,
    ];
    /// Pending debug exceptions, guest SYSENTER CS/ESP/EIP.
    pub const ZERO_GUEST_FIELDS: [u32; 4] = [0x6822, 0x482A, 0x6824, 0x6826];

    /// VMCS field of segment `i` (ES..TR): selector, limit, access rights, base.
    pub const fn segment_fields(i: u32) -> [u32; 4] {
        [0x800 + 2 * i, 0x4800 + 2 * i, 0x4814 + 2 * i, 0x6806 + 2 * i]
    }
}

/// AMD VMCB byte offsets (AMD64 APM Volume 2, Appendix B).
pub mod vmcb {
    pub const INTERCEPT_3: usize = 0x0C;
    pub const INTERCEPT_4: usize = 0x10;
    pub const IOPM: usize = 0x40;
    pub const MSRPM: usize = 0x48;
    pub const ASID: usize = 0x58;
    pub const TLB_CONTROL: usize = 0x5C;
    pub const V_INTR: usize = 0x60;
    pub const SHADOW: usize = 0x68;
    pub const EXIT_CODE: usize = 0x70;
    pub const EXIT_INFO1: usize = 0x78;
    pub const EXIT_INFO2: usize = 0x80;
    pub const EXIT_INT_INFO: usize = 0x88;
    pub const NP_ENABLE: usize = 0x90;
    pub const EVENT_INJ: usize = 0xA8;
    pub const N_CR3: usize = 0xB0;
    pub const NEXT_RIP: usize = 0xC8;
    /// ES, CS, SS, DS, FS, GS, LDTR, TR in `State` order; GDTR and IDTR between them.
    pub const SEGMENTS: [usize; 8] = [0x400, 0x410, 0x420, 0x430, 0x440, 0x450, 0x470, 0x490];
    pub const GDTR: usize = 0x460;
    pub const IDTR: usize = 0x480;
    pub const CPL: usize = 0x4CB;
    pub const GUEST_EFER: usize = 0x4D0;
    pub const CR4: usize = 0x548;
    pub const GUEST_CR3: usize = 0x550;
    pub const CR0: usize = 0x558;
    pub const DR7: usize = 0x560;
    pub const DR6: usize = 0x568;
    pub const RFLAGS: usize = 0x570;
    pub const RIP: usize = 0x578;
    pub const RSP: usize = 0x5D8;
    pub const RAX: usize = 0x5F8;
    pub const STAR: usize = 0x600;
    pub const LSTAR: usize = 0x608;
    pub const CSTAR: usize = 0x610;
    pub const SFMASK: usize = 0x618;
    pub const KERNEL_GS: usize = 0x620;
    pub const CR2: usize = 0x640;
    pub const PAT: usize = 0x668;

    pub const V_INTR_MASKING: u64 = 1 << 24;
    pub const DEFAULT_DR7: u64 = 0x400;
    pub const DEFAULT_DR6: u64 = 0xFFFF_0FF0;
    pub const DEFAULT_PAT: u64 = 0x0007_0406_0007_0406;
    pub const SVM_INVALID_EXIT: u64 = u64::MAX;

    pub const INTERCEPT_3_MASK: u32 = 1
        | (1 << 1)
        | (1 << 3)
        | (1 << 15)
        | (1 << 18)
        | (1 << 22)
        | (1 << 24)
        | (1 << 26)
        | (1 << 27)
        | (1 << 28)
        | (1u32 << 31);
    pub const INTERCEPT_4_MASK: u32 =
        0x3F | (1 << 6) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13);
}

/// Probe failure reason, matching `sex_pdx::vm::Reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeError {
    NoVmx,
    FirmwareLocked,
    Controls,
    Ept,
    Basic,
    SvmDisabled,
    NoNpt,
}

/// What this machine's VMX offers, decoded once from capability MSRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmxCaps {
    pub revision: u32,
    pub pin: u32,
    pub proc: u32,
    pub proc2: u32,
    pub exit: u32,
    pub entry: u32,
    pub entry_may: u32,
    pub cr0: (u64, u64),
    pub cr4: (u64, u64),
    pub timer_shift: Option<u8>,
}

/// What this machine's SVM offers, decoded once from CPUID/MSRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmCaps {
    pub nrips: bool,
    pub flush_by_asid: bool,
    pub nx: bool,
    pub iopm: u64,
    pub msrpm: u64,
}

/// Raw VMX capability MSR readings fed into `decode_vmx_caps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmxControlMsrs {
    pub basic: u64,
    pub pin: u64,
    pub proc: u64,
    pub proc2: Option<u64>,
    pub exit: u64,
    pub entry: u64,
    pub ept: u64,
    pub misc: u64,
    pub cr0: (u64, u64),
    pub cr4: (u64, u64),
}

// Required VMX control bits.
const VMX_PROC_REQUIRED: u32 = (1 << 7)
    | (1 << 10)
    | (1 << 11)
    | (1 << 19)
    | (1 << 20)
    | (1 << 23)
    | (1 << 24)
    | (1 << 29)
    | (1u32 << 31);
const VMX_PIN_REQUIRED: u32 = 1 | (1 << 3);
const VMX_PIN_OPTIONAL: u32 = 1 << 6;
const VMX_PROC2_REQUIRED: u32 = (1 << 1) | (1 << 6) | (1 << 7);
const VMX_EXIT_REQUIRED: u32 = (1 << 9) | (1 << 20) | (1 << 21);
const VMX_ENTRY_REQUIRED: u32 = 1 << 15;

/// A VMX control value from its capability MSR (low half: bits that must be 1,
/// high half: bits that may be 1): `required` must all be allowed, `optional`
/// bits are taken where allowed.
pub const fn adjust_controls(msr: u64, required: u32, optional: u32) -> Option<u32> {
    let must = msr as u32;
    let may = (msr >> 32) as u32;
    if required & !may != 0 {
        return None;
    }
    Some(must | required | (optional & may))
}

/// CR0/CR4 satisfy the VMX fixed bits.
pub const fn fixed_bits_ok(value: u64, fixed0: u64, fixed1: u64) -> bool {
    value & fixed0 == fixed0 && value & !fixed1 == 0
}

/// Check CPUID.1:ECX.VMX and `IA32_FEATURE_CONTROL` before touching VMX MSRs.
pub const fn check_vmx_cpuid_and_fc(cpuid1_ecx: u32, feature_control: u64) -> Result<(), ProbeError> {
    if cpuid1_ecx & (1 << 5) == 0 {
        return Err(ProbeError::NoVmx);
    }
    if feature_control & 1 != 0 && feature_control & 4 == 0 {
        return Err(ProbeError::FirmwareLocked);
    }
    Ok(())
}

/// Validate `IA32_VMX_BASIC` (write-back VMCS memory, <=4 KiB regions, full physical
/// addresses) and return the TRUE-control MSR offset (`0xC` or `0`).
pub const fn check_vmx_basic(basic: u64) -> Result<u32, ProbeError> {
    if (basic >> 50) & 15 != 6 || (basic >> 32) & 0x1FFF > 4096 || basic & (1 << 48) != 0 {
        return Err(ProbeError::Basic);
    }
    Ok(if basic & (1 << 55) != 0 { 0xC } else { 0 })
}

/// Whether `IA32_VMX_PROCBASED_CTLS` allows all required primary controls (including bit 31,
/// which gates whether reading `IA32_VMX_PROCBASED_CTLS2` is safe).
pub const fn vmx_proc_allows_secondary(proc_msr: u64) -> bool {
    adjust_controls(proc_msr, VMX_PROC_REQUIRED, 0).is_some()
}

/// Probe VMX capabilities using a caller-supplied MSR reader, guarding every MSR read
/// behind the architectural feature/control checks that prevent `#GP`.
pub fn probe_vmx(cpuid1_ecx: u32, mut rdmsr: impl FnMut(u32) -> u64) -> Result<VmxCaps, ProbeError> {
    if cpuid1_ecx & (1 << 5) == 0 {
        return Err(ProbeError::NoVmx);
    }
    check_vmx_cpuid_and_fc(cpuid1_ecx, rdmsr(MSR_FEATURE_CONTROL))?;
    let basic = rdmsr(MSR_VMX_BASIC);
    // Write-back VMCS memory, 4 KiB or smaller regions, full physical addresses; TRUE control MSRs.
    let t = check_vmx_basic(basic)?;
    let proc = rdmsr(MSR_VMX_PROCBASED + t);
    let proc2 = vmx_proc_allows_secondary(proc).then(|| rdmsr(MSR_VMX_PROCBASED2));
    decode_vmx_caps(VmxControlMsrs {
        basic,
        pin: rdmsr(MSR_VMX_PINBASED + t),
        proc,
        proc2,
        exit: rdmsr(MSR_VMX_EXIT + t),
        entry: rdmsr(MSR_VMX_ENTRY + t),
        ept: rdmsr(MSR_VMX_EPT_VPID_CAP),
        misc: rdmsr(MSR_VMX_MISC),
        cr0: (rdmsr(MSR_VMX_CR0_FIXED0), rdmsr(MSR_VMX_CR0_FIXED1)),
        cr4: (rdmsr(MSR_VMX_CR4_FIXED0), rdmsr(MSR_VMX_CR4_FIXED1)),
    })
}

/// Decode validated VMX capability MSRs into `VmxCaps`.
pub fn decode_vmx_caps(m: VmxControlMsrs) -> Result<VmxCaps, ProbeError> {
    let proc = adjust_controls(m.proc, VMX_PROC_REQUIRED, 0);
    // External interrupts and NMIs exit (they stay the host's); the preemption timer if there is one.
    let pin = adjust_controls(m.pin, VMX_PIN_REQUIRED, VMX_PIN_OPTIONAL);
    // EPT and unrestricted guest (real mode); WBINVD exits.
    let proc2 = proc
        .and_then(|_| m.proc2)
        .and_then(|msr| adjust_controls(msr, VMX_PROC2_REQUIRED, 0));
    // 64-bit host, save and load EFER on exit; load EFER on entry.
    let exit = adjust_controls(m.exit, VMX_EXIT_REQUIRED, 0);
    let entry = adjust_controls(m.entry, VMX_ENTRY_REQUIRED, 0);
    let (Some(pin), Some(proc), Some(proc2), Some(exit), Some(entry)) =
        (pin, proc, proc2, exit, entry)
    else {
        return Err(ProbeError::Controls);
    };
    // EPT: 4-level walk, write-back tables, INVEPT all-context.
    if m.ept & (1 << 6) == 0
        || m.ept & (1 << 14) == 0
        || m.ept & (1 << 20) == 0
        || m.ept & (1 << 26) == 0
    {
        return Err(ProbeError::Ept);
    }
    let timer_shift = (pin & (1 << 6) != 0).then(|| (m.misc & 31) as u8);
    Ok(VmxCaps {
        revision: m.basic as u32 & 0x7FFF_FFFF,
        pin,
        proc,
        proc2,
        exit,
        entry,
        entry_may: (m.entry >> 32) as u32,
        cr0: m.cr0,
        cr4: m.cr4,
        timer_shift,
    })
}

/// SVM is present on this CPU (CPUID 8000_0000 >= 8000_000A and 8000_0001 ECX.SVM).
pub const fn svm_present(max_ext_leaf: u32, ext1_ecx: u32) -> bool {
    max_ext_leaf >= 0x8000_000A && ext1_ecx & (1 << 2) != 0
}

/// Check AMD `VM_CR` lock, NPT support, and minimum ASID count before allocating maps.
pub const fn check_svm_probe(vm_cr: u64, leaf_ebx: u32, leaf_edx: u32) -> Result<(), ProbeError> {
    if vm_cr & (1 << 4) != 0 {
        return Err(ProbeError::SvmDisabled);
    }
    if leaf_edx & 1 == 0 {
        return Err(ProbeError::NoNpt);
    }
    if leaf_ebx < 2 {
        return Err(ProbeError::Controls);
    }
    Ok(())
}

/// Build `SvmCaps` from CPUID 8000_000A EDX, host EFER, and the 32 KiB permission-map base.
pub const fn decode_svm_caps(leaf_edx: u32, efer: u64, maps_base: u64) -> SvmCaps {
    SvmCaps {
        nrips: leaf_edx & (1 << 3) != 0,
        flush_by_asid: leaf_edx & (1 << 6) != 0,
        nx: efer & EFER_NXE != 0,
        iopm: maps_base,
        msrpm: maps_base + 4 * 4096,
    }
}

/// Action required on `IA32_FEATURE_CONTROL` before `VMXON`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureControlAction {
    Ready,
    EnableAndLock(u64),
    LockedDisabled,
}

pub const fn feature_control_action(fc: u64) -> FeatureControlAction {
    if fc & 1 == 0 {
        FeatureControlAction::EnableAndLock(fc | 1 | 4)
    } else if fc & 4 == 0 {
        FeatureControlAction::LockedDisabled
    } else {
        FeatureControlAction::Ready
    }
}

/// Verify host CR0 and CR4 (with VMXE set) meet the VMX fixed-bit requirements.
pub const fn vmx_host_cr_ok(c: &VmxCaps, cr0: u64, cr4: u64) -> bool {
    fixed_bits_ok(cr0, c.cr0.0, c.cr0.1) && fixed_bits_ok(cr4 | CR4_VMXE, c.cr4.0, c.cr4.1)
}

// ── EPT / NPT page-table entry math ──────────────────────────────────────────

/// An EPT entry pointing at the next table: read, write and execute below it.
pub const fn ept_table_entry(frame: u64) -> u64 {
    (frame & EPT_ADDR_MASK) | 7
}

/// A 4 KiB EPT leaf: access bits, write-back memory, ignore guest PAT.
pub const fn ept_leaf_entry(frame: u64, access: u64) -> u64 {
    (frame & EPT_ADDR_MASK) | (access & 7) | (6 << 3) | (1 << 6)
}

/// Index into the EPT/NPT table at `level` (3 = PML4 .. 0 = page table).
pub const fn ept_index(gpa: u64, level: u32) -> usize {
    ((gpa >> (12 + 9 * level)) & 511) as usize
}

/// EPT pointer: write-back, 4-level walk.
pub const fn ept_pointer(root: u64) -> u64 {
    (root & EPT_ADDR_MASK) | (3 << 3) | 6
}

/// Nested page table entry pointing at the next table: present, writable, user.
pub const fn npt_table_entry(frame: u64) -> u64 {
    (frame & EPT_ADDR_MASK) | 7
}

/// A 4 KiB nested leaf: write-back (PAT index 0), NX when host has EFER.NXE and !EXEC.
pub const fn npt_leaf_entry(frame: u64, access: u64, nx: bool) -> u64 {
    let w = if access & ACCESS_WRITE != 0 { 2 } else { 0 };
    let no_exec = if nx && access & ACCESS_EXEC == 0 {
        1 << 63
    } else {
        0
    };
    (frame & EPT_ADDR_MASK) | 1 | w | 4 | no_exec
}

/// Error returned by `walk_guest_table_map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    Exhausted,
    AlreadyMapped,
}

/// Walk a 4-level EPT or NPT hierarchy to install `leaf` at `gpa`, allocating intermediate
/// tables on demand via `alloc_table`.
pub fn walk_guest_table_map(
    root: u64,
    gpa: u64,
    table_flags: u64,
    leaf: u64,
    mut read_entry: impl FnMut(u64, usize) -> u64,
    mut write_entry: impl FnMut(u64, usize, u64),
    mut alloc_table: impl FnMut() -> Option<u64>,
) -> Result<(), MapError> {
    let mut table = root;
    for level in (1..4).rev() {
        let idx = ept_index(gpa, level);
        let v = read_entry(table, idx);
        table = if v & 7 != 0 {
            v & EPT_ADDR_MASK
        } else {
            let t = alloc_table().ok_or(MapError::Exhausted)?;
            write_entry(table, idx, (t & EPT_ADDR_MASK) | table_flags);
            t
        };
    }
    let idx = ept_index(gpa, 0);
    if read_entry(table, idx) != 0 {
        return Err(MapError::AlreadyMapped);
    }
    write_entry(table, idx, leaf);
    Ok(())
}

/// Walk a 4-level EPT or NPT hierarchy and clear the leaf entry at `gpa`.
/// Returns `true` if the leaf level was reached and cleared.
pub fn walk_guest_table_unmap(
    root: u64,
    gpa: u64,
    mut read_entry: impl FnMut(u64, usize) -> u64,
    mut write_entry: impl FnMut(u64, usize, u64),
) -> bool {
    let mut table = root;
    for level in (1..4).rev() {
        let v = read_entry(table, ept_index(gpa, level));
        if v & 7 == 0 {
            return false;
        }
        table = v & EPT_ADDR_MASK;
    }
    write_entry(table, ept_index(gpa, 0), 0);
    true
}

// ── Syscall argument, event injection, & exit helpers ────────────────────────

/// Validate `OP_LEND_MEMORY` arguments `(gpa, d = pages | access << 32)`.
pub fn validate_lend_args(gpa: u64, d: u64) -> Option<(u64, u64)> {
    let (pages, access) = (d & 0xFFFF_FFFF, d >> 32);
    if pages == 0
        || pages > 1 << 18
        || access & ACCESS_READ == 0
        || access & !7 != 0
        || gpa & 0xFFF != 0
        || gpa.checked_add(pages * 4096).map_or(true, |end| end > GPA_LIMIT)
    {
        return None;
    }
    Some((pages, access))
}

/// Validate `OP_INJECT` arguments `(c, d)` and return `(vmx_event_info, error_code)`.
pub const fn validate_inject_event(c: u64, d: u64) -> Option<(u32, u32)> {
    let vector = c & 0xFF;
    let kind = ((c >> 8) & 7) as u32;
    let kind_ok = match kind {
        EVENT_EXTERNAL => vector >= 32,
        EVENT_NMI => vector == 2,
        EVENT_EXCEPTION => vector < 32,
        _ => false,
    };
    if c >> 12 != 0 || !kind_ok || d >> 32 != 0 {
        return None;
    }
    Some((c as u32 | (1 << 31), d as u32))
}

/// Compute the pending event to re-queue on the vCPU after a run attempt.
/// An event the exit cut short is delivered again; one never entered stays queued.
pub const fn next_pending_event(
    exit_vectoring: Option<(u32, u32)>,
    prev_event: u32,
    prev_error: u32,
) -> Option<(u32, u32)> {
    match exit_vectoring {
        Some((vectoring, code)) if vectoring & (1 << 31) != 0 => {
            Some((vectoring & !(1 << 12), code))
        }
        None if prev_event != 0 => Some((prev_event, prev_error)),
        _ => None,
    }
}

/// True when a VMX exit was caused by an NMI that belongs to the host.
pub const fn is_host_nmi_exit(reason: u32, interruption_info: u32) -> bool {
    reason == EXIT_EXCEPTION_NMI && interruption_info & 0x8000_0700 == 0x8000_0200
}

/// Sanitize guest RFLAGS: keep architectural flags, force reserved bit 1.
pub const fn sanitize_guest_rflags(rflags: u64) -> u64 {
    (rflags & 0x003F_7FD5) | 2
}

/// Decode an Intel VMX I/O exit qualification into `(port, size_bytes, io_flags)`.
pub const fn decode_io_qualification(qualification: u64) -> (u16, u8, u8) {
    let flags = ((qualification >> 3) & 1) as u8
        | (((qualification >> 4) & 1) as u8) << 1
        | (((qualification >> 5) & 1) as u8) << 2;
    ((qualification >> 16) as u16, (qualification & 7) as u8 + 1, flags)
}

/// SVM VMCB `TLB_CONTROL` byte from flush decision and `flush_by_asid` capability.
pub const fn svm_tlb_control(flush: bool, flush_by_asid: bool) -> u8 {
    if !flush {
        0
    } else if flush_by_asid {
        3
    } else {
        1
    }
}

/// VMX segment access rights to AMD VMCB packed 12-bit attribute.
pub const fn svm_attrib_from_access(access: u32) -> u16 {
    if access & (1 << 16) != 0 {
        return 0;
    }
    ((access & 0xFF) | ((access >> 4) & 0xF00)) as u16
}

/// AMD VMCB packed 12-bit attribute back to VMX segment access rights.
pub const fn svm_access_from_attrib(attrib: u16) -> u32 {
    let a = attrib as u32;
    (a & 0xFF) | ((a & 0xF00) << 4) | if a & 0x80 == 0 { 1 << 16 } else { 0 }
}

/// CPL the VMCB must carry: 0 in real mode, 3 in virtual-8086 mode, else SS.DPL.
pub const fn svm_cpl(cr0: u64, rflags: u64, ss_attrib: u16) -> u8 {
    if cr0 & 1 == 0 {
        0
    } else if rflags & (1 << 17) != 0 {
        3
    } else {
        ((ss_attrib >> 5) & 3) as u8
    }
}

// ── VMCS & VMCB state snapshots & pure load/save serializers ─────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentState {
    pub base: u64,
    pub limit: u32,
    pub access: u32,
    pub selector: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestCoreState {
    pub rax: u64,
    pub rsp: u64,
    pub rip: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub guest_cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub segments: [SegmentState; 8],
    pub gdtr_base: u64,
    pub idtr_base: u64,
    pub gdtr_limit: u32,
    pub idtr_limit: u32,
    pub interruptibility: u32,
    pub activity: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmxExitRecord {
    pub reason: u32,
    pub instruction_len: u32,
    pub qualification: u64,
    pub guest_physical: u64,
    pub guest_linear: u64,
    pub instruction_info: u32,
    pub interruption_info: u32,
    pub interruption_error: u32,
    pub port: u16,
    pub io_size: u8,
    pub io_flags: u8,
    pub vectoring: (u32, u32),
}

/// Emit every `(vmcs_field, value)` write for VMCS load (host, controls, and guest).
/// `host_crs` is `[cr0, cr3, cr4]`; `bases` is `[gdtr_base, idtr_base, tr_base]`.
pub fn emit_vmcs_writes(
    c: &VmxCaps,
    host_crs: [u64; 3],
    bases: [u64; 3],
    mut selector: impl FnMut(u8) -> u16,
    mut rdmsr: impl FnMut(u32) -> u64,
    st: &GuestCoreState,
    eptp: u64,
    event: u32,
    error: u32,
    mut w: impl FnMut(u32, u64),
) {
    w(vmcs::HOST_CR0, host_crs[0]);
    w(vmcs::HOST_CR3, host_crs[1]);
    w(vmcs::HOST_CR4, host_crs[2]);
    w(vmcs::HOST_CS, selector(0) as u64 & 0xFFF8);
    w(vmcs::HOST_SS, selector(1) as u64 & 0xFFF8);
    w(vmcs::HOST_TR, selector(2) as u64 & 0xFFF8);
    w(vmcs::HOST_FS_BASE, rdmsr(MSR_FS_BASE));
    w(vmcs::HOST_GS_BASE, rdmsr(MSR_GS_BASE));
    w(vmcs::HOST_GDTR_BASE, bases[0]);
    w(vmcs::HOST_IDTR_BASE, bases[1]);
    w(vmcs::HOST_TR_BASE, bases[2]);
    w(vmcs::HOST_SYSENTER_CS, rdmsr(MSR_SYSENTER_CS));
    w(vmcs::HOST_SYSENTER_ESP, rdmsr(MSR_SYSENTER_ESP));
    w(vmcs::HOST_SYSENTER_EIP, rdmsr(MSR_SYSENTER_EIP));
    w(vmcs::HOST_EFER, rdmsr(MSR_EFER));

    let long = if st.efer & EFER_LMA != 0 && c.entry_may & (1 << 9) != 0 {
        1 << 9
    } else {
        0
    };
    w(vmcs::PIN, c.pin as u64);
    w(vmcs::PROC, c.proc as u64);
    w(vmcs::PROC2, c.proc2 as u64);
    w(vmcs::EXIT_CTL, c.exit as u64);
    w(vmcs::ENTRY_CTL, (c.entry | long) as u64);
    for f in vmcs::ZERO_CONTROLS {
        w(f, 0);
    }
    w(vmcs::EPT_POINTER, eptp);
    w(vmcs::LINK, !0);
    w(vmcs::ENTRY_EVENT, event as u64);
    w(vmcs::ENTRY_ERROR, error as u64);
    if let Some(shift) = c.timer_shift {
        w(vmcs::TIMER, SLICE_TSC >> shift);
    }
    // CR0/CR4 bits VMX forces stay hidden behind the read shadows.
    let forced = c.cr0.0 & !(CR0_PE | CR0_PG);
    w(vmcs::CR0_MASK, forced);
    w(vmcs::CR0_SHADOW, st.cr0);
    w(vmcs::GUEST_CR0, (st.cr0 | forced) & c.cr0.1);
    w(vmcs::CR4_MASK, c.cr4.0);
    w(vmcs::CR4_SHADOW, st.cr4);
    w(vmcs::GUEST_CR4, (st.cr4 | c.cr4.0) & c.cr4.1);
    w(vmcs::GUEST_CR3, st.guest_cr3);
    w(vmcs::GUEST_EFER, st.efer);
    w(vmcs::GUEST_DR7, 0x400);
    w(vmcs::GUEST_DEBUGCTL, 0);
    w(vmcs::GUEST_RSP, st.rsp);
    w(vmcs::GUEST_RIP, st.rip);
    w(vmcs::GUEST_RFLAGS, sanitize_guest_rflags(st.rflags));
    for (i, s) in st.segments.iter().enumerate() {
        let f = vmcs::segment_fields(i as u32);
        w(f[0], s.selector as u64);
        w(f[1], s.limit as u64);
        w(f[2], s.access as u64);
        w(f[3], s.base);
    }
    w(vmcs::GDTR_BASE, st.gdtr_base);
    w(vmcs::IDTR_BASE, st.idtr_base);
    w(vmcs::GDTR_LIMIT, st.gdtr_limit as u64);
    w(vmcs::IDTR_LIMIT, st.idtr_limit as u64);
    w(vmcs::INTERRUPTIBILITY, st.interruptibility as u64);
    w(vmcs::ACTIVITY, st.activity.min(1) as u64);
    for f in vmcs::ZERO_GUEST_FIELDS {
        w(f, 0);
    }
}

/// Read guest state and exit information back from the VMCS via `r(field)`.
pub fn decode_vmcs_exit(
    c: &VmxCaps,
    prev_cr0: u64,
    prev_cr4: u64,
    mut r: impl FnMut(u32) -> u64,
) -> (GuestCoreState, VmxExitRecord) {
    let forced = c.cr0.0 & !(CR0_PE | CR0_PG);
    let mut segments = [SegmentState::default(); 8];
    for (i, s) in segments.iter_mut().enumerate() {
        let f = vmcs::segment_fields(i as u32);
        s.selector = r(f[0]) as u16;
        s.limit = r(f[1]) as u32;
        s.access = r(f[2]) as u32;
        s.base = r(f[3]);
    }
    let guest = GuestCoreState {
        rax: 0,
        rsp: r(vmcs::GUEST_RSP),
        rip: r(vmcs::GUEST_RIP),
        rflags: r(vmcs::GUEST_RFLAGS),
        cr0: (r(vmcs::GUEST_CR0) & !forced) | (prev_cr0 & forced),
        cr4: (r(vmcs::GUEST_CR4) & !c.cr4.0) | (prev_cr4 & c.cr4.0),
        guest_cr3: r(vmcs::GUEST_CR3),
        efer: r(vmcs::GUEST_EFER),
        segments,
        gdtr_base: r(vmcs::GDTR_BASE),
        idtr_base: r(vmcs::IDTR_BASE),
        gdtr_limit: r(vmcs::GDTR_LIMIT) as u32,
        idtr_limit: r(vmcs::IDTR_LIMIT) as u32,
        interruptibility: r(vmcs::INTERRUPTIBILITY) as u32,
        activity: r(vmcs::ACTIVITY) as u32,
    };
    let reason = r(vmcs::REASON) as u32;
    let qualification = r(vmcs::QUALIFICATION);
    let (port, io_size, io_flags) = if reason & 0xFFFF == EXIT_IO {
        decode_io_qualification(qualification)
    } else {
        (0, 0, 0)
    };
    let vectoring = if reason & (1 << 31) != 0 {
        (0, 0)
    } else {
        (r(vmcs::IDT_VECTORING) as u32, r(vmcs::IDT_VECTORING_ERROR) as u32)
    };
    let exit = VmxExitRecord {
        reason: reason & 0x8000_FFFF,
        instruction_len: r(vmcs::INSTRUCTION_LEN) as u32,
        qualification,
        guest_physical: r(vmcs::GUEST_PHYSICAL),
        guest_linear: r(vmcs::GUEST_LINEAR),
        instruction_info: r(vmcs::INSTRUCTION_INFO) as u32,
        interruption_info: r(vmcs::EXIT_EVENT) as u32,
        interruption_error: r(vmcs::EXIT_EVENT_ERROR) as u32,
        port,
        io_size,
        io_flags,
        vectoring,
    };
    (guest, exit)
}

/// A 4 KiB-aligned AMD VMCB page, guaranteeing natural alignment for all typed field accesses.
#[repr(C, align(4096))]
pub struct VmcbPage(pub [u8; 4096]);

#[inline]
fn vmcb_w<T>(page: &mut VmcbPage, at: usize, v: T) {
    debug_assert!(at + core::mem::size_of::<T>() <= 4096);
    unsafe { (page.0.as_mut_ptr().add(at) as *mut T).write_volatile(v) }
}

#[inline]
fn vmcb_r<T: Copy>(page: &VmcbPage, at: usize) -> T {
    debug_assert!(at + core::mem::size_of::<T>() <= 4096);
    unsafe { (page.0.as_ptr().add(at) as *const T).read_volatile() }
}

/// Populate all VMCB control and guest-state fields before `VMRUN`.
/// `msrs` is `[star, lstar, cstar, sfmask, kernel_gs_base]`.
pub fn write_vmcb(
    c: &SvmCaps,
    v: &mut VmcbPage,
    st: &GuestCoreState,
    cr2: u64,
    msrs: [u64; 5],
    ncr3: u64,
    event: u32,
    error: u32,
    flush: bool,
) {
    vmcb_w(v, vmcb::INTERCEPT_3, vmcb::INTERCEPT_3_MASK);
    vmcb_w(v, vmcb::INTERCEPT_4, vmcb::INTERCEPT_4_MASK);
    vmcb_w(v, vmcb::IOPM, c.iopm);
    vmcb_w(v, vmcb::MSRPM, c.msrpm);
    vmcb_w(v, vmcb::ASID, 1u32);
    vmcb_w(v, vmcb::TLB_CONTROL, svm_tlb_control(flush, c.flush_by_asid));
    vmcb_w(v, vmcb::V_INTR, vmcb::V_INTR_MASKING);
    vmcb_w(v, vmcb::SHADOW, (st.interruptibility & 3 != 0) as u64);
    vmcb_w(v, vmcb::NP_ENABLE, 1u64);
    let event_inj = if event & (1 << 31) != 0 {
        event as u64 | (error as u64) << 32
    } else {
        0
    };
    vmcb_w(v, vmcb::EVENT_INJ, event_inj);
    vmcb_w(v, vmcb::N_CR3, ncr3);
    for (s, &at) in st.segments.iter().zip(vmcb::SEGMENTS.iter()) {
        vmcb_w(v, at, s.selector);
        vmcb_w(v, at + 2, svm_attrib_from_access(s.access));
        vmcb_w(v, at + 4, s.limit);
        vmcb_w(v, at + 8, s.base);
    }
    vmcb_w(v, vmcb::GDTR + 4, st.gdtr_limit);
    vmcb_w(v, vmcb::GDTR + 8, st.gdtr_base);
    vmcb_w(v, vmcb::IDTR + 4, st.idtr_limit);
    vmcb_w(v, vmcb::IDTR + 8, st.idtr_base);
    vmcb_w(
        v,
        vmcb::CPL,
        svm_cpl(st.cr0, st.rflags, svm_attrib_from_access(st.segments[2].access)),
    );
    vmcb_w(v, vmcb::GUEST_EFER, st.efer | EFER_SVME); // VMRUN requires it; the guest never sees it
    vmcb_w(v, vmcb::CR0, st.cr0);
    vmcb_w(v, vmcb::GUEST_CR3, st.guest_cr3);
    vmcb_w(v, vmcb::CR4, st.cr4);
    vmcb_w(v, vmcb::DR7, vmcb::DEFAULT_DR7);
    vmcb_w(v, vmcb::DR6, vmcb::DEFAULT_DR6);
    vmcb_w(v, vmcb::RFLAGS, sanitize_guest_rflags(st.rflags));
    vmcb_w(v, vmcb::RIP, st.rip);
    vmcb_w(v, vmcb::RSP, st.rsp);
    vmcb_w(v, vmcb::RAX, st.rax);
    vmcb_w(v, vmcb::STAR, msrs[0]);
    vmcb_w(v, vmcb::LSTAR, msrs[1]);
    vmcb_w(v, vmcb::CSTAR, msrs[2]);
    vmcb_w(v, vmcb::SFMASK, msrs[3]);
    vmcb_w(v, vmcb::KERNEL_GS, msrs[4]);
    vmcb_w(v, vmcb::CR2, cr2);
    vmcb_w(v, vmcb::PAT, vmcb::DEFAULT_PAT);
}

/// Read guest state, CR2, KERNEL_GS_BASE, and translated VMX-shaped exit record from the VMCB.
pub fn read_vmcb(c: &SvmCaps, v: &VmcbPage) -> (GuestCoreState, u64, u64, VmxExitRecord) {
    let mut segments = [SegmentState::default(); 8];
    for (s, &at) in segments.iter_mut().zip(vmcb::SEGMENTS.iter()) {
        s.selector = vmcb_r(v, at);
        s.access = svm_access_from_attrib(vmcb_r(v, at + 2));
        s.limit = vmcb_r(v, at + 4);
        s.base = vmcb_r(v, at + 8);
    }
    let guest = GuestCoreState {
        rax: vmcb_r(v, vmcb::RAX),
        rsp: vmcb_r(v, vmcb::RSP),
        rip: vmcb_r(v, vmcb::RIP),
        rflags: vmcb_r(v, vmcb::RFLAGS),
        cr0: vmcb_r(v, vmcb::CR0),
        guest_cr3: vmcb_r(v, vmcb::GUEST_CR3),
        cr4: vmcb_r(v, vmcb::CR4),
        efer: vmcb_r::<u64>(v, vmcb::GUEST_EFER) & !EFER_SVME,
        segments,
        gdtr_limit: vmcb_r(v, vmcb::GDTR + 4),
        gdtr_base: vmcb_r(v, vmcb::GDTR + 8),
        idtr_limit: vmcb_r(v, vmcb::IDTR + 4),
        idtr_base: vmcb_r(v, vmcb::IDTR + 8),
        interruptibility: (vmcb_r::<u64>(v, vmcb::SHADOW) & 1) as u32,
        activity: 0,
    };
    let cr2 = vmcb_r(v, vmcb::CR2);
    let kernel_gs_base = vmcb_r(v, vmcb::KERNEL_GS);
    let code: u64 = vmcb_r(v, vmcb::EXIT_CODE);
    let pending_raw: u64 = vmcb_r(v, vmcb::EXIT_INT_INFO);
    let pending = if pending_raw & (1 << 31) == 0 || code == vmcb::SVM_INVALID_EXIT {
        (0, 0)
    } else {
        (pending_raw as u32, (pending_raw >> 32) as u32)
    };
    let exit = translate_svm_exit(
        code,
        vmcb_r(v, vmcb::EXIT_INFO1),
        vmcb_r(v, vmcb::EXIT_INFO2),
        guest.rip,
        c.nrips.then(|| vmcb_r(v, vmcb::NEXT_RIP)),
        pending,
    );
    (guest, cr2, kernel_gs_base, exit)
}

fn svm_fixed_instruction_len(code: u64) -> u32 {
    match code {
        0x78 => 1,                                         // HLT
        0x72 | 0x7C | 0x76 | 0x89 | 0x6F => 2,             // CPUID, MSR, INVD, WBINVD, RDPMC
        0x81 | 0x8D | 0x8A | 0x8B | 0x8C | 0x80 | 0x82 | 0x83 | 0x84 | 0x85 | 0x86 | 0x7A => 3,
        _ => 0,
    }
}

/// Translate an AMD SVM `#VMEXIT` into the unified Intel VMX-shaped `VmxExitRecord`.
pub fn translate_svm_exit(
    code: u64,
    info1: u64,
    info2: u64,
    rip: u64,
    next_rip: Option<u64>,
    vectoring: (u32, u32),
) -> VmxExitRecord {
    let mut rec = VmxExitRecord {
        vectoring,
        ..VmxExitRecord::default()
    };
    let len = |next: u64| {
        let l = next.wrapping_sub(rip);
        if (1..=15).contains(&l) {
            l as u32
        } else {
            0
        }
    };
    rec.instruction_len = next_rip
        .map(len)
        .filter(|&l| l != 0)
        .unwrap_or_else(|| svm_fixed_instruction_len(code));
    rec.reason = match code {
        c if (0x40..0x60).contains(&c) => {
            let vector = (c - 0x40) as u32;
            let has_error = matches!(vector, 8 | 10..=14 | 17 | 21 | 29 | 30);
            rec.interruption_info = vector | (3 << 8) | ((has_error as u32) << 11) | (1 << 31);
            rec.interruption_error = if has_error { info1 as u32 } else { 0 };
            if vector == 14 {
                rec.qualification = info2;
            }
            rec.instruction_len = 0;
            EXIT_EXCEPTION_NMI
        }
        0x60..=0x63 => {
            rec.instruction_len = 0;
            EXIT_EXTERNAL_INTERRUPT
        }
        0x7F => {
            rec.instruction_len = 0;
            EXIT_TRIPLE_FAULT
        }
        0x72 => EXIT_CPUID,
        0x78 => EXIT_HLT,
        0x76 => EXIT_INVD,
        0x6F => EXIT_RDPMC,
        0x81 => EXIT_VMCALL,
        0x80 | 0x82..=0x86 | 0x7A => EXIT_VMX_INSTRUCTION,
        0x89 => EXIT_WBINVD,
        0x8A => EXIT_MONITOR,
        0x8B | 0x8C => EXIT_MWAIT,
        0x8D => EXIT_XSETBV,
        0x7C => {
            if info1 & 1 != 0 {
                EXIT_WRMSR
            } else {
                EXIT_RDMSR
            }
        }
        0x7B => {
            if let l @ 1.. = len(info2) {
                rec.instruction_len = l;
            }
            let size: u8 = if info1 & (1 << 4) != 0 {
                1
            } else if info1 & (1 << 5) != 0 {
                2
            } else {
                4
            };
            let input = info1 & 1 != 0;
            let (string, rep) = (info1 & (1 << 2) != 0, info1 & (1 << 3) != 0);
            rec.port = (info1 >> 16) as u16;
            rec.io_size = size;
            rec.io_flags =
                (input as u8 * IO_IN) | (string as u8 * IO_STRING) | (rep as u8 * IO_REP);
            rec.qualification = (size as u64 - 1)
                | ((input as u64) << 3)
                | ((string as u64) << 4)
                | ((rep as u64) << 5)
                | ((rec.port as u64) << 16);
            EXIT_IO
        }
        0x400 => {
            let (present, write, fetch) = (info1 & 1 != 0, info1 & 2 != 0, info1 & 16 != 0);
            let read = !write && !fetch;
            let allowed = if present {
                (1 << 3) | ((!write as u64) << 4) | ((!fetch as u64) << 5)
            } else {
                0
            };
            rec.qualification = (read as u64)
                | ((write as u64) << 1)
                | ((fetch as u64) << 2)
                | allowed
                | (((info1 >> 32) & 1) << 8);
            rec.guest_physical = info2;
            rec.instruction_len = 0;
            EXIT_EPT_VIOLATION
        }
        vmcb::SVM_INVALID_EXIT => {
            rec.instruction_len = 0;
            EXIT_ENTRY_FAILURE | EXIT_INVALID_GUEST_STATE
        }
        other => {
            rec.instruction_len = 0;
            EXIT_SVM_OTHER | (other as u32 & 0xFFFF)
        }
    };
    rec
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::collections::BTreeMap;

    fn sample_vmx_caps() -> VmxCaps {
        VmxCaps {
            revision: 0x1234,
            pin: 0x59,
            proc: VMX_PROC_REQUIRED,
            proc2: VMX_PROC2_REQUIRED,
            exit: VMX_EXIT_REQUIRED,
            entry: VMX_ENTRY_REQUIRED,
            entry_may: VMX_ENTRY_REQUIRED | (1 << 9),
            cr0: (0x8000_0021, 0xFFFF_FFFF),
            cr4: (0x2000, 0xFFFF_FFFF),
            timer_shift: Some(5),
        }
    }

    #[test]
    fn adjust_controls_respects_must_and_may_bits() {
        let msr = (0x0000_00FFu64 << 32) | 0x16;
        assert_eq!(adjust_controls(msr, 0x01, 0x100), Some(0x17));
        assert_eq!(adjust_controls(msr, 0x01, 0x80), Some(0x97));
        assert_eq!(adjust_controls(msr, 0x101, 0), None);
    }

    #[test]
    fn vmx_probe_checks_and_caps_decode() {
        assert_eq!(check_vmx_cpuid_and_fc(0, 5), Err(ProbeError::NoVmx));
        assert_eq!(
            check_vmx_cpuid_and_fc(1 << 5, 1),
            Err(ProbeError::FirmwareLocked)
        );
        assert_eq!(check_vmx_cpuid_and_fc(1 << 5, 5), Ok(()));

        // WB (6 << 50), 4096 bytes (0x1000 << 32), TRUE MSRs (1 << 55).
        let basic = 0x1000_0001u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55);
        assert_eq!(check_vmx_basic(basic), Ok(0xC));
        assert_eq!(check_vmx_basic(basic | (1 << 48)), Err(ProbeError::Basic));

        let msrs = VmxControlMsrs {
            basic,
            pin: ((VMX_PIN_REQUIRED | VMX_PIN_OPTIONAL) as u64) << 32 | 0x16,
            proc: (VMX_PROC_REQUIRED as u64) << 32,
            proc2: Some((VMX_PROC2_REQUIRED as u64) << 32),
            exit: (VMX_EXIT_REQUIRED as u64) << 32,
            entry: ((VMX_ENTRY_REQUIRED | (1 << 9)) as u64) << 32,
            ept: (1 << 6) | (1 << 14) | (1 << 20) | (1 << 26),
            misc: 7,
            cr0: (0x8000_0021, 0xFFFF_FFFF),
            cr4: (0x2000, 0xFFFF_FFFF),
        };
        let caps = decode_vmx_caps(msrs).expect("valid VMX caps");
        assert_eq!(caps.revision, 0x1000_0001);
        assert_eq!(caps.timer_shift, Some(7));
        assert_eq!(caps.entry_may, VMX_ENTRY_REQUIRED | (1 << 9));

        let mut bad_ept = msrs;
        bad_ept.ept &= !(1 << 20);
        assert_eq!(decode_vmx_caps(bad_ept), Err(ProbeError::Ept));
    }

    #[test]
    fn svm_probe_and_tlb_control_decode() {
        assert!(!svm_present(0x8000_0009, 1 << 2));
        assert!(svm_present(0x8000_000A, 1 << 2));
        assert_eq!(check_svm_probe(1 << 4, 4, 1), Err(ProbeError::SvmDisabled));
        assert_eq!(check_svm_probe(0, 4, 0), Err(ProbeError::NoNpt));
        assert_eq!(check_svm_probe(0, 1, 1), Err(ProbeError::Controls));
        assert_eq!(check_svm_probe(0, 2, 1), Ok(()));

        let caps = decode_svm_caps((1 << 3) | (1 << 6) | 1, EFER_NXE, 0x20_0000);
        assert!(caps.nrips && caps.flush_by_asid && caps.nx);
        assert_eq!(caps.iopm, 0x20_0000);
        assert_eq!(caps.msrpm, 0x20_4000);
        assert_eq!(svm_tlb_control(false, true), 0);
        assert_eq!(svm_tlb_control(true, true), 3);
        assert_eq!(svm_tlb_control(true, false), 1);
    }

    #[test]
    fn ept_and_npt_entry_bit_packing() {
        assert_eq!(ept_table_entry(0x1234_5FFF), 0x1234_5007);
        assert_eq!(
            ept_leaf_entry(0xABC_D000, ACCESS_READ | ACCESS_WRITE),
            0xABC_D000 | 3 | (6 << 3) | (1 << 6)
        );
        assert_eq!(ept_pointer(0x5000), 0x501E);
        let gpa = (3u64 << 39) | (5 << 30) | (7 << 21) | (9 << 12) | 0x345;
        assert_eq!([3, 2, 1, 0].map(|l| ept_index(gpa, l)), [3, 5, 7, 9]);

        assert_eq!(npt_table_entry(0x8888_0FFF), 0x8888_0007);
        assert_eq!(
            npt_leaf_entry(0x9000, ACCESS_READ | ACCESS_WRITE, true),
            0x9000 | 7 | (1 << 63)
        );
        assert_eq!(
            npt_leaf_entry(0x9000, ACCESS_READ | ACCESS_EXEC, true),
            0x9000 | 5
        );
        assert_eq!(npt_leaf_entry(0x9000, ACCESS_READ, false), 0x9000 | 5);
    }

    #[test]
    fn lend_and_inject_argument_validation() {
        assert_eq!(
            validate_lend_args(0x1000, 4 | (ACCESS_READ << 32)),
            Some((4, ACCESS_READ))
        );
        assert_eq!(validate_lend_args(0x1001, 1 | (ACCESS_READ << 32)), None);
        assert_eq!(validate_lend_args(0x1000, 0 | (ACCESS_READ << 32)), None);
        assert_eq!(validate_lend_args(0x1000, 1 | (ACCESS_WRITE << 32)), None);
        assert_eq!(
            validate_lend_args(GPA_LIMIT, 1 | (ACCESS_READ << 32)),
            None
        );

        assert_eq!(
            validate_inject_event(0x20 | ((EVENT_EXTERNAL as u64) << 8), 0),
            Some((0x8000_0020, 0))
        );
        assert_eq!(
            validate_inject_event(0x1F | ((EVENT_EXTERNAL as u64) << 8), 0),
            None
        );
        assert_eq!(
            validate_inject_event(2 | ((EVENT_NMI as u64) << 8), 0),
            Some((0x8000_0202, 0))
        );
        assert_eq!(
            validate_inject_event(14 | ((EVENT_EXCEPTION as u64) << 8) | (1 << 11), 2),
            Some((0x8000_0B0E, 2))
        );
        assert_eq!(
            validate_inject_event(14 | ((EVENT_EXCEPTION as u64) << 8), 1 << 32),
            None
        );
    }

    #[test]
    fn pending_event_requeue_and_nmi_detection() {
        // Interrupted vectoring clears bit 12 and re-queues.
        assert_eq!(
            next_pending_event(Some((0x8000_1B0E, 4)), 0, 0),
            Some((0x8000_0B0E, 4))
        );
        // Failed entry preserves previous queued event.
        assert_eq!(
            next_pending_event(None, 0x8000_0020, 0),
            Some((0x8000_0020, 0))
        );
        assert_eq!(next_pending_event(Some((0, 0)), 0x8000_0020, 0), None);
        assert!(is_host_nmi_exit(EXIT_EXCEPTION_NMI, 0x8000_0202));
        assert!(!is_host_nmi_exit(EXIT_EXCEPTION_NMI, 0x8000_030E));
        assert!(!is_host_nmi_exit(EXIT_IO, 0x8000_0202));
    }

    #[test]
    fn vmcs_write_and_exit_decode_roundtrip() {
        let caps = sample_vmx_caps();
        let mut guest = GuestCoreState {
            rsp: 0x7000,
            rip: 0x1000,
            rflags: 0x246,
            cr0: 0x10,
            guest_cr3: 0x20_0000,
            cr4: 0x40,
            efer: EFER_LMA | 0x100,
            gdtr_base: 0x8000,
            idtr_base: 0x9000,
            gdtr_limit: 0xFF,
            idtr_limit: 0x1FF,
            interruptibility: 1,
            activity: 5,
            ..GuestCoreState::default()
        };
        guest.segments[1] = SegmentState {
            base: 0,
            limit: 0xFFFF,
            access: 0xA09B,
            selector: 0x08,
        };

        let mut fields = BTreeMap::new();
        emit_vmcs_writes(
            &caps,
            [0x8005_0033, 0x10_0000, 0x2620],
            [0x3333, 0x4444, 0x5555],
            |w| match w {
                0 => 0x0B,
                1 => 0x13,
                _ => 0x2B,
            },
            |msr| match msr {
                MSR_FS_BASE => 0x1111,
                MSR_GS_BASE => 0x2222,
                MSR_SYSENTER_CS => 0x08,
                MSR_SYSENTER_ESP => 0x6666,
                MSR_SYSENTER_EIP => 0x7777,
                MSR_EFER => 0xD01,
                _ => 0,
            },
            &guest,
            ept_pointer(0x5000),
            0,
            0,
            |f, v| {
                fields.insert(f, v);
            },
        );

        assert_eq!(fields[&vmcs::HOST_CS], 0x08);
        assert_eq!(fields[&vmcs::ENTRY_CTL], (caps.entry | (1 << 9)) as u64);
        assert_eq!(fields[&vmcs::TIMER], SLICE_TSC >> 5);
        assert_eq!(fields[&vmcs::ACTIVITY], 1);
        assert_eq!(fields[&vmcs::CR0_MASK], 0x20);
        assert_eq!(fields[&vmcs::GUEST_CR0], 0x30);
        assert_eq!(fields[&vmcs::GUEST_CR4], 0x2040);

        // Simulate an I/O exit on port 0xE9 (out al, 1 byte) with IDT vectoring.
        fields.insert(vmcs::REASON, EXIT_IO as u64);
        fields.insert(vmcs::INSTRUCTION_LEN, 2);
        fields.insert(vmcs::QUALIFICATION, 0x00E9_0000);
        fields.insert(vmcs::IDT_VECTORING, 0x8000_0020);
        fields.insert(vmcs::IDT_VECTORING_ERROR, 0);

        let (out_guest, exit) = decode_vmcs_exit(&caps, guest.cr0, guest.cr4, |f| {
            fields.get(&f).copied().unwrap_or(0)
        });
        assert_eq!(out_guest.cr0, 0x10, "forced CR0.NE bit hidden back");
        assert_eq!(out_guest.cr4, 0x40, "forced CR4.VMXE bit hidden back");
        assert_eq!(out_guest.segments[1].access, 0xA09B);
        assert_eq!((exit.reason, exit.port, exit.io_size, exit.io_flags), (EXIT_IO, 0xE9, 1, 0));
        assert_eq!(exit.vectoring, (0x8000_0020, 0));
    }

    #[test]
    fn vmcb_write_and_read_roundtrip() {
        let caps = decode_svm_caps((1 << 3) | (1 << 6) | 1, EFER_NXE, 0x30_0000);
        let mut guest = GuestCoreState {
            rax: 0xAA,
            rsp: 0x7000,
            rip: 0x1234,
            rflags: 0x202,
            cr0: 0x8000_0011,
            guest_cr3: 0x40_0000,
            cr4: 0x20,
            efer: EFER_LMA | EFER_NXE,
            gdtr_base: 0x8000,
            idtr_base: 0x9000,
            gdtr_limit: 0x3F,
            idtr_limit: 0xFF,
            interruptibility: 2,
            activity: 0,
            ..GuestCoreState::default()
        };
        guest.segments[1] = SegmentState {
            base: 0,
            limit: 0xFFFF,
            access: 0xA09B,
            selector: 0x08,
        };
        guest.segments[2] = SegmentState {
            base: 0,
            limit: 0xFFFF,
            access: 0xF3,
            selector: 0x1B,
        };
        guest.segments[6] = SegmentState {
            base: 0,
            limit: 0,
            access: 0x1_0082,
            selector: 0,
        };
        let msrs = [0x11, 0x22, 0x33, 0x44, 0x55];

        let mut vmcb = VmcbPage([0u8; 4096]);
        write_vmcb(&caps, &mut vmcb, &guest, 0xDEAD, msrs, 0x90_0000, 0x8000_0B0E, 2, true);

        assert_eq!(vmcb_r::<u32>(&vmcb, vmcb::ASID), 1);
        assert_eq!(vmcb.0[vmcb::TLB_CONTROL], 3);
        assert_eq!(vmcb.0[vmcb::CPL], 3);
        assert_eq!(vmcb_r::<u64>(&vmcb, vmcb::GUEST_EFER), guest.efer | EFER_SVME);
        assert_eq!(
            vmcb_r::<u64>(&vmcb, vmcb::EVENT_INJ),
            0x8000_0B0E | (2u64 << 32)
        );
        assert_eq!(vmcb_r::<u64>(&vmcb, vmcb::PAT), vmcb::DEFAULT_PAT);

        // Simulate #VMEXIT (CPUID) with pending interrupt and NRIP.
        vmcb_w(&mut vmcb, vmcb::EXIT_CODE, 0x72u64);
        vmcb_w(&mut vmcb, vmcb::NEXT_RIP, 0x1236u64);
        vmcb_w(&mut vmcb, vmcb::EXIT_INT_INFO, 0x8000_0020u64);
        let (out_guest, cr2, kgs, exit_rec) = read_vmcb(&caps, &vmcb);
        assert_eq!(out_guest.efer, guest.efer, "EFER.SVME stripped on read");
        assert_eq!(out_guest.segments[1].access, 0xA09B);
        assert_eq!(out_guest.segments[6].access & (1 << 16), 1 << 16);
        assert_eq!(cr2, 0xDEAD);
        assert_eq!(kgs, 0x55);
        assert_eq!(exit_rec.reason, EXIT_CPUID);
        assert_eq!(exit_rec.instruction_len, 2);
        assert_eq!(exit_rec.vectoring, (0x8000_0020, 0));
    }

    #[test]
    fn feature_control_and_host_cr_validation() {
        assert_eq!(
            feature_control_action(0),
            FeatureControlAction::EnableAndLock(5)
        );
        assert_eq!(
            feature_control_action(1),
            FeatureControlAction::LockedDisabled
        );
        assert_eq!(feature_control_action(5), FeatureControlAction::Ready);
        let caps = sample_vmx_caps();
        assert!(vmx_host_cr_ok(&caps, 0x8000_0031, 0x0));
        assert!(!vmx_host_cr_ok(&caps, 0x8000_0011, 0x0));
    }

    #[test]
    fn probe_vmx_guards_msr_reads_and_uses_true_offset() {
        let mut read_count = 0usize;
        assert_eq!(
            probe_vmx(0, |_| {
                read_count += 1;
                0
            }),
            Err(ProbeError::NoVmx)
        );
        assert_eq!(read_count, 0, "must not read MSRs when CPUID.VMX is absent");

        let basic = 0x1000_0001u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55);
        let mut saw_proc2 = false;
        let res = probe_vmx(1 << 5, |msr| match msr {
            MSR_FEATURE_CONTROL => 5,
            MSR_VMX_BASIC => basic,
            0x48E => 0, // TRUE PROCBASED: missing secondary bit 31
            MSR_VMX_PROCBASED2 => {
                saw_proc2 = true;
                0
            }
            _ => 0,
        });
        assert_eq!(res, Err(ProbeError::Controls));
        assert!(!saw_proc2, "must not read PROCBASED2 when bit 31 is disallowed");
    }

    #[test]
    fn guest_table_walk_map_and_unmap() {
        let mem: core::cell::RefCell<BTreeMap<(u64, usize), u64>> =
            core::cell::RefCell::new(BTreeMap::new());
        let mut next_frame = 0x2000u64;
        let root = 0x1000u64;
        let gpa = (2u64 << 30) | (3 << 21) | (4 << 12);
        let leaf = ept_leaf_entry(0x50_0000, ACCESS_READ | ACCESS_WRITE);

        walk_guest_table_map(
            root,
            gpa,
            ept_table_entry(0),
            leaf,
            |t, i| mem.borrow().get(&(t, i)).copied().unwrap_or(0),
            |t, i, v| {
                mem.borrow_mut().insert((t, i), v);
            },
            || {
                let f = next_frame;
                next_frame += 0x1000;
                Some(f)
            },
        )
        .expect("initial map succeeds");

        assert_eq!(next_frame, 0x5000, "3 intermediate tables allocated");
        assert_eq!(
            walk_guest_table_map(
                root,
                gpa,
                ept_table_entry(0),
                leaf,
                |t, i| mem.borrow().get(&(t, i)).copied().unwrap_or(0),
                |t, i, v| {
                    mem.borrow_mut().insert((t, i), v);
                },
                || None,
            ),
            Err(MapError::AlreadyMapped)
        );
        assert!(walk_guest_table_unmap(
            root,
            gpa,
            |t, i| mem.borrow().get(&(t, i)).copied().unwrap_or(0),
            |t, i, v| {
                mem.borrow_mut().insert((t, i), v);
            },
        ));
        assert!(!walk_guest_table_unmap(
            root,
            1 << 39,
            |t, i| mem.borrow().get(&(t, i)).copied().unwrap_or(0),
            |t, i, v| {
                mem.borrow_mut().insert((t, i), v);
            },
        ));
    }

    #[test]
    fn svm_exit_translation_io_npf_and_exceptions() {
        // out 0xE9, al at rip 0x7C00 (2 bytes): SZ8, port 0xE9, next rip in EXITINFO2.
        let io = translate_svm_exit(0x7B, 0x00E9_0010, 0x7C02, 0x7C00, None, (0, 0));
        assert_eq!(
            (io.reason, io.port, io.io_size, io.io_flags, io.instruction_len),
            (EXIT_IO, 0xE9, 1, 0, 2)
        );
        assert_eq!(decode_io_qualification(io.qualification), (0xE9, 1, 0));

        // Nested page fault on write to present read-only page.
        let npf = translate_svm_exit(0x400, 1 | 2 | 4 | (1 << 32), 0xD000_0010, 0, None, (0, 0));
        assert_eq!((npf.reason, npf.guest_physical, npf.qualification), (EXIT_EPT_VIOLATION, 0xD000_0010, 2 | 8 | 32 | 256));

        // #PF exception (vector 14) with error code and CR2 in info2.
        let pf = translate_svm_exit(0x40 + 14, 2, 0xDEAD_B000, 0, None, (0, 0));
        assert_eq!(
            (pf.reason, pf.interruption_info, pf.interruption_error, pf.qualification),
            (EXIT_EXCEPTION_NMI, 14 | 0x300 | 0x800 | (1 << 31), 2, 0xDEAD_B000)
        );
    }
}
