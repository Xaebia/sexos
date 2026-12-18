// SPDX-License-Identifier: GPL-3.0-only
//! Runs the CW1 test program in a real VT-x/SVM cell on Linux KVM, through the same
//! `WinProcess` the SexOS program uses. KVM stands in for SexOS's SYS_VM: both give the
//! host one exit at a time with the guest's registers, and both run guest code natively.
//! Skipped (with a SKIP line) where /dev/kvm is missing or not usable, as in QEMU TCG
//! containers; CI makes /dev/kvm usable where the runner has it.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use drag_vmm::memory::Ram;
use drag_vmm::vmm::Vcpu;
use sex_tuxedo::process::{Host, WinProcess, Stop};
use sex_pdx::vm::{exit, Exit, Regs, Segment, State, IO_IN};
use std::os::fd::RawFd;

mod common;

const KVMIO: u64 = 0xAE;
const fn io(nr: u64) -> u64 { (KVMIO << 8) | nr }
const fn iow(nr: u64, size: u64) -> u64 { (1 << 30) | (size << 16) | (KVMIO << 8) | nr }
const fn ior(nr: u64, size: u64) -> u64 { (2 << 30) | (size << 16) | (KVMIO << 8) | nr }
const fn iowr(nr: u64, size: u64) -> u64 { (3 << 30) | (size << 16) | (KVMIO << 8) | nr }

const KVM_GET_API_VERSION: u64 = io(0x00);
const KVM_CREATE_VM: u64 = io(0x01);
const KVM_GET_VCPU_MMAP_SIZE: u64 = io(0x04);
const KVM_GET_SUPPORTED_CPUID: u64 = iowr(0x05, 8);
const KVM_CREATE_VCPU: u64 = io(0x41);
const KVM_SET_USER_MEMORY_REGION: u64 = iow(0x46, 32);
const KVM_SET_TSS_ADDR: u64 = io(0x47);
const KVM_RUN: u64 = io(0x80);
const KVM_GET_REGS: u64 = ior(0x81, 144);
const KVM_SET_REGS: u64 = iow(0x82, 144);
const KVM_GET_SREGS: u64 = ior(0x83, 312);
const KVM_SET_SREGS: u64 = iow(0x84, 312);
const KVM_SET_CPUID2: u64 = iow(0x90, 8);

const KVM_EXIT_IO: u32 = 2;
const KVM_EXIT_HLT: u32 = 5;
const KVM_EXIT_SHUTDOWN: u32 = 8;
const KVM_EXIT_FAIL_ENTRY: u32 = 9;
const KVM_EXIT_INTR: u32 = 10;

fn ioctl(fd: RawFd, req: u64, arg: u64) -> i64 {
    unsafe { libc::ioctl(fd, req as _, arg) as i64 }
}

/// kvm_regs order: rax rbx rcx rdx rsi rdi rsp rbp r8..r15 rip rflags.
fn regs_to_kvm(r: &Regs) -> [u64; 18] {
    [r.rax, r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rsp, r.rbp, r.r8, r.r9, r.r10, r.r11, r.r12, r.r13, r.r14, r.r15, r.rip, r.rflags]
}
fn regs_from_kvm(k: &[u64; 18]) -> Regs {
    Regs { rax: k[0], rbx: k[1], rcx: k[2], rdx: k[3], rsi: k[4], rdi: k[5], rsp: k[6], rbp: k[7], r8: k[8], r9: k[9], r10: k[10], r11: k[11],
        r12: k[12], r13: k[13], r14: k[14], r15: k[15], rip: k[16], rflags: k[17] }
}

/// Where each of State's segments (ES CS SS DS FS GS LDTR TR) sits in kvm_sregs.
const SEG_AT: [usize; 8] = [48, 0, 120, 24, 72, 96, 168, 144];

fn seg_to_kvm(s: &Segment, out: &mut [u8]) {
    let a = s.access;
    out[0..8].copy_from_slice(&s.base.to_le_bytes());
    out[8..12].copy_from_slice(&s.limit.to_le_bytes());
    out[12..14].copy_from_slice(&s.selector.to_le_bytes());
    let bits = [a & 0xF, (a >> 7) & 1, (a >> 5) & 3, (a >> 14) & 1, (a >> 4) & 1, (a >> 13) & 1, (a >> 15) & 1, (a >> 12) & 1, (a >> 16) & 1];
    for (i, b) in bits.iter().enumerate() { out[14 + i] = *b as u8; }
    out[23] = 0;
}
fn seg_from_kvm(k: &[u8]) -> Segment {
    let a = k[14] as u32 | (k[18] as u32) << 4 | (k[16] as u32) << 5 | (k[15] as u32) << 7 | (k[21] as u32) << 12
        | (k[19] as u32) << 13 | (k[17] as u32) << 14 | (k[20] as u32) << 15 | (k[22] as u32) << 16;
    Segment {
        base: u64::from_le_bytes(k[0..8].try_into().unwrap()),
        limit: u32::from_le_bytes(k[8..12].try_into().unwrap()),
        access: a,
        selector: u16::from_le_bytes(k[12..14].try_into().unwrap()),
        _pad: [0; 3],
    }
}

struct Kvm { vcpu: RawFd, run: *mut u8, ram: *const Ram }

impl Kvm {
    fn sregs(&self) -> [u8; 312] {
        let mut s = [0u8; 312];
        assert_eq!(ioctl(self.vcpu, KVM_GET_SREGS, s.as_mut_ptr() as u64), 0, "KVM_GET_SREGS");
        s
    }
    fn regs(&self) -> Regs {
        let mut k = [0u64; 18];
        assert_eq!(ioctl(self.vcpu, KVM_GET_REGS, k.as_mut_ptr() as u64), 0, "KVM_GET_REGS");
        regs_from_kvm(&k)
    }
    fn set_regs(&self, r: &Regs) -> Result<(), u64> {
        let k = regs_to_kvm(r);
        if ioctl(self.vcpu, KVM_SET_REGS, k.as_ptr() as u64) == 0 { Ok(()) } else { Err(1) }
    }
    fn u64_at(s: &[u8], at: usize) -> u64 { u64::from_le_bytes(s[at..at + 8].try_into().unwrap()) }
}

impl Vcpu for Kvm {
    fn run(&mut self, e: &mut Exit, load_regs: bool) -> Result<(), u64> {
        if load_regs { self.set_regs(&e.regs)?; }
        if ioctl(self.vcpu, KVM_RUN, 0) != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) { *e = Exit { reason: exit::EXTERNAL_INTERRUPT, regs: self.regs(), ..Exit::default() }; return Ok(()); }
            panic!("KVM_RUN: {err}");
        }
        let reason = unsafe { (self.run.add(8) as *const u32).read_unaligned() };
        *e = Exit { regs: self.regs(), ..Exit::default() };
        match reason {
            KVM_EXIT_IO => {
                let (dir, size, port, count) = unsafe { (*self.run.add(32), *self.run.add(33), (self.run.add(34) as *const u16).read_unaligned(), (self.run.add(36) as *const u32).read_unaligned()) };
                e.reason = exit::IO;
                e.port = port;
                e.io_size = size;
                e.io_flags = if dir == 0 { IO_IN } else { 0 } | if count > 1 { 2 } else { 0 };
                // SYS_VM reports RIP at the `out`; KVM may already be past it. Our only
                // `out` is the 2-byte `out 0xE0, eax`: find it.
                let st = self.state_now();
                let at = |rip: u64| { let mut b = [0u8; 2]; drag_vmm::x86::read_linear(unsafe { &*self.ram }, &st, rip, &mut b).map(|_| b) };
                if at(e.regs.rip) != Some([0xE7, 0xE0]) && at(e.regs.rip.wrapping_sub(2)) == Some([0xE7, 0xE0]) { e.regs.rip -= 2; }
                e.instruction_len = 2;
            }
            KVM_EXIT_HLT => e.reason = exit::HLT,
            KVM_EXIT_SHUTDOWN => e.reason = exit::TRIPLE_FAULT,
            KVM_EXIT_FAIL_ENTRY => e.reason = exit::ENTRY_FAILURE | 33,
            KVM_EXIT_INTR => e.reason = exit::EXTERNAL_INTERRUPT,
            r => e.reason = 1000 + r,
        }
        Ok(())
    }
    fn get_state(&mut self, st: &mut State) -> Result<(), u64> { *st = self.state_now(); st.regs = self.regs(); Ok(()) }
    fn set_state(&mut self, st: &State) -> Result<(), u64> {
        let mut s = self.sregs();
        for (i, at) in SEG_AT.iter().enumerate() { seg_to_kvm(&st.segments[i], &mut s[*at..*at + 24]); }
        s[192..200].copy_from_slice(&st.gdtr_base.to_le_bytes());
        s[200..202].copy_from_slice(&(st.gdtr_limit as u16).to_le_bytes());
        s[208..216].copy_from_slice(&st.idtr_base.to_le_bytes());
        s[216..218].copy_from_slice(&(st.idtr_limit as u16).to_le_bytes());
        for (at, v) in [(224, st.cr0), (240, st.guest_cr3), (248, st.cr4), (264, st.efer)] { s[at..at + 8].copy_from_slice(&v.to_le_bytes()); }
        if ioctl(self.vcpu, KVM_SET_SREGS, s.as_ptr() as u64) != 0 { panic!("KVM_SET_SREGS: {}", std::io::Error::last_os_error()); }
        self.set_regs(&st.regs)
    }
    fn inject(&mut self, _: u8, _: u32, _: Option<u32>) -> Result<(), u64> { Err(1) }
}

impl Kvm {
    fn state_now(&self) -> State {
        let s = self.sregs();
        let mut st = State::default();
        for (i, at) in SEG_AT.iter().enumerate() { st.segments[i] = seg_from_kvm(&s[*at..*at + 24]); }
        st.gdtr_base = Self::u64_at(&s, 192);
        st.idtr_base = Self::u64_at(&s, 208);
        st.gdtr_limit = u16::from_le_bytes([s[200], s[201]]) as u32;
        st.idtr_limit = u16::from_le_bytes([s[216], s[217]]) as u32;
        st.cr0 = Self::u64_at(&s, 224);
        st.guest_cr3 = Self::u64_at(&s, 240);
        st.cr4 = Self::u64_at(&s, 248);
        st.efer = Self::u64_at(&s, 264);
        st
    }
}

#[derive(Default)]
struct Console { text: Vec<u8> }
impl Host for Console {
    fn output(&mut self, _: u32, b: &[u8]) { self.text.extend_from_slice(b); }
    fn now_ms(&mut self) -> u64 { 1 }
    fn sleep(&mut self, _: u32) {}
}

fn open_kvm() -> Option<RawFd> {
    let fd = unsafe { libc::open(c"/dev/kvm".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
    if fd < 0 { return None; }
    if ioctl(fd, KVM_GET_API_VERSION, 0) != 12 { return None; }
    Some(fd)
}

/// A KVM VM whose memory is `ram` (guest-physical 0) and its one vCPU.
fn kvm_vcpu(kvm: RawFd, ram: &Ram) -> Kvm {
    let vm = ioctl(kvm, KVM_CREATE_VM, 0) as RawFd;
    assert!(vm >= 0, "KVM_CREATE_VM");
    let _ = ioctl(vm, KVM_SET_TSS_ADDR, 0xFFFB_D000);
    let region: [u64; 4] = [0, 0, ram.len(), ram.host_address()];
    assert_eq!(ioctl(vm, KVM_SET_USER_MEMORY_REGION, region.as_ptr() as u64), 0, "KVM_SET_USER_MEMORY_REGION");
    let vcpu = ioctl(vm, KVM_CREATE_VCPU, 0) as RawFd;
    assert!(vcpu >= 0, "KVM_CREATE_VCPU");
    // The guest's CPUID must offer NX (EFER.NXE) and the SSE state the program uses.
    let mut cpuid = vec![0u8; 8 + 256 * 40];
    cpuid[0..4].copy_from_slice(&256u32.to_le_bytes());
    assert_eq!(ioctl(kvm, KVM_GET_SUPPORTED_CPUID, cpuid.as_mut_ptr() as u64), 0, "KVM_GET_SUPPORTED_CPUID");
    assert_eq!(ioctl(vcpu, KVM_SET_CPUID2, cpuid.as_ptr() as u64), 0, "KVM_SET_CPUID2");
    let size = ioctl(kvm, KVM_GET_VCPU_MMAP_SIZE, 0) as usize;
    let run = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, vcpu, 0) };
    assert_ne!(run, libc::MAP_FAILED);
    Kvm { vcpu, run: run as *mut u8, ram }
}

#[test]
fn the_test_program_runs_in_a_kvm_cell() {
    let Some(kvm) = open_kvm() else {
        println!("[tuxedo.kvm] SKIP no usable /dev/kvm: the cell did not run on hardware here");
        return;
    };
    // TUXEDO_EXE runs another build of the test program (the gate's rebuild with the
    // runner's own LLVM) instead of the checked-in one.
    let exe = match std::env::var_os("TUXEDO_EXE") {
        Some(path) => { println!("[tuxedo.kvm] exe={}", path.to_string_lossy()); std::fs::read(path).expect("TUXEDO_EXE") }
        None => sex_tuxedo::TEST_EXE.to_vec(),
    };
    let mut proc = WinProcess::load(Ram::new(64 << 20).unwrap(), &exe).unwrap();
    let mut cpu = kvm_vcpu(kvm, &proc.cell.ram);
    cpu.set_state(&proc.initial_state()).unwrap();
    let mut console = Console::default();
    let stop = proc.run(&mut cpu, &mut console);
    let text = String::from_utf8_lossy(&console.text);
    for line in text.lines() { println!("[tuxedo.kvm.out] {line}"); }
    println!("[tuxedo.kvm] stop={stop:?} counters={:?} last_fault={:?}", proc.counters, proc.last_fault);
    assert_eq!(stop, Stop::Exited(0), "the program finished cleanly");
    assert!(text.contains(sex_tuxedo::TEST_PASS), "every check in the program passed");
    assert_eq!(proc.counters.handled, 5, "five hardware exceptions went through the vectored handler");
}

/// The input both runs use: a 997 Hz sine on the left and a 2 kHz one on the right at
/// 48 kHz (computed in f64, rounded to f32 once, so it is the same everywhere).
fn sine(frames: usize, offset: usize, hz: f64) -> Vec<f32> {
    (0..frames).map(|i| (0.5 * (2.0 * std::f64::consts::PI * hz * (offset + i) as f64 / 48_000.0).sin()) as f32).collect()
}

#[test]
fn a_windows_clap_plugin_processes_audio_in_a_kvm_cell() {
    use sex_tuxedo::clap::{ClapPlugin, ParamChange};
    let Some(kvm) = open_kvm() else {
        println!("[tuxedo.kvm.clap] SKIP no usable /dev/kvm: the plugin did not run on hardware here");
        return;
    };
    let file = match std::env::var_os("TUXEDO_CLAP") {
        Some(path) => { println!("[tuxedo.kvm.clap] plugin={}", path.to_string_lossy()); std::fs::read(path).expect("TUXEDO_CLAP") }
        None => sex_tuxedo::TEST_CLAP.to_vec(),
    };
    let mut plugin = ClapPlugin::load(Ram::new(64 << 20).unwrap(), &file).unwrap();
    let mut cpu = kvm_vcpu(kvm, &plugin.process.cell.ram);
    let mut console = Console::default();
    let r = plugin.open(&mut cpu, &mut console, "C:\\Program Files\\Common Files\\CLAP\\gain.clap");
    println!("[tuxedo.kvm.clap] open={r:?} counters={:?} last_fault={:?}", plugin.process.counters, plugin.process.last_fault);
    r.unwrap();
    let d = &plugin.descriptor;
    println!("[tuxedo.kvm.clap] id={} name={:?} vendor={} version={} features={:?} params={:?}", d.id, d.name, d.vendor, d.version, d.features, plugin.params);
    assert_eq!(d.id, "org.sexos.tuxedo.test-gain");
    assert_eq!(d.name, "Tuxedo Test Gain");
    assert_eq!(d.features, ["audio-effect", "utility", "stereo"]);
    assert_eq!(plugin.params.len(), 1);
    assert_eq!((plugin.params[0].id, plugin.params[0].name.as_str(), plugin.params[0].min, plugin.params[0].max, plugin.params[0].default), (0, "Gain", 0.0, 2.0, 1.0));
    assert!(plugin.requests.extensions >= 1, "the plugin asked the host for an extension (a callback out of the cell)");
    assert_eq!((plugin.requests.callback, plugin.main_thread_calls), (1, 1), "its request_callback was answered with on_main_thread");
    assert_eq!(plugin.param_value(&mut cpu, &mut console, 0).unwrap(), Some(1.0));

    plugin.activate(&mut cpu, &mut console, 48_000.0, 512).unwrap();
    // Three blocks: unity gain, then 0.5 from frame 100 and 1.5 from frame 300 of the
    // second block, then the last value through the third. The plugin's output must be
    // bit-for-bit what the same arithmetic gives here.
    let blocks: [(usize, Vec<ParamChange>); 3] = [
        (512, vec![]),
        (512, vec![ParamChange { time: 100, id: 0, value: 0.5 }, ParamChange { time: 300, id: 0, value: 1.5 }]),
        (256, vec![]),
    ];
    let (mut gain, mut at) = (1.0f32, 0usize);
    let mut reported = Vec::new();
    for (frames, changes) in &blocks {
        let (l, r) = (sine(*frames, at, 997.0), sine(*frames, at, 2000.0));
        let (mut ol, mut or) = (vec![9.0f32; *frames], vec![9.0f32; *frames]);
        let pushed = plugin.process(&mut cpu, &mut console, [&l, &r], [&mut ol, &mut or], changes).unwrap();
        for i in 0..*frames {
            for c in changes.iter().filter(|c| c.time as usize == i) { gain = c.value as f32; }
            assert_eq!((ol[i].to_bits(), or[i].to_bits()), ((l[i] * gain).to_bits(), (r[i] * gain).to_bits()), "frame {} of the block at {at}", i);
        }
        reported.extend(pushed);
        at += frames;
    }
    println!("[tuxedo.kvm.clap] processed={at} frames reported={reported:?} counters={:?}", plugin.process.counters);
    assert_eq!(reported, [ParamChange { time: 100, id: 0, value: 0.5 }, ParamChange { time: 300, id: 0, value: 1.5 }], "the plugin reported each change through out_events");
    assert_eq!(plugin.param_value(&mut cpu, &mut console, 0).unwrap(), Some(1.5));
    plugin.close(&mut cpu, &mut console).unwrap();
    assert!(plugin.process.counters.callbacks >= 6, "in_events.size/get and out_events.try_push reached the host");
    println!("[tuxedo.kvm.clap] ok: a Windows CLAP plugin processed {at} frames in a cell, bit-exact");
}

#[test]
fn wines_ntdll_runs_in_a_kvm_cell() {
    let Some(dll) = common::wine_dll("ntdll.dll") else { println!("[tuxedo.kvm.wine] SKIP no TUXEDO_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let Some(kvm) = open_kvm() else { println!("[tuxedo.kvm.wine] SKIP no usable /dev/kvm"); return; };
    let mut p = WinProcess::load_dll(Ram::new(128 << 20).unwrap(), &dll).unwrap();
    sex_tuxedo::nt::prepare_ntdll(&mut p).unwrap();
    println!("[tuxedo.kvm.wine] ntdll base={:#x} exports={} syscalls={}", p.base, p.exports.len(), p.syscall_names.len());
    let mut cpu = kvm_vcpu(kvm, &p.cell.ram);
    for line in common::exercise_ntdll(&mut cpu, &mut p) { println!("[tuxedo.kvm.wine] {line}"); }
    println!("[tuxedo.kvm.wine] ok: Wine's ntdll.dll ran in a KVM cell (Rtl, CRT, NT system calls, heap)");
}

#[test]
fn a_program_runs_on_wines_kernel32_in_a_kvm_cell() {
    let Some(mut p) = common::wine_program() else { println!("[tuxedo.kvm.wine] SKIP no TUXEDO_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let Some(kvm) = open_kvm() else { println!("[tuxedo.kvm.wine] SKIP no usable /dev/kvm"); return; };
    let mut cpu = kvm_vcpu(kvm, &p.cell.ram);
    let mut out = common::Keep::default();
    let stop = sex_tuxedo::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[tuxedo.kvm.wine.out] {line}"); }
    println!("[tuxedo.kvm.wine] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_tuxedo::WINE_PASS), "the program's checks passed on Wine's kernel32");
    assert_eq!(stop, sex_tuxedo::process::Stop::Exited(0));
    println!("[tuxedo.kvm.wine] ok: a Windows program ran on Wine's kernel32 and kernelbase in a KVM cell");
}

#[test]
fn a_crt_program_runs_on_wines_ucrtbase_in_a_kvm_cell() {
    let Some(mut p) = common::crt_program() else { println!("[tuxedo.kvm.crt] SKIP no TUXEDO_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let Some(kvm) = open_kvm() else { println!("[tuxedo.kvm.crt] SKIP no usable /dev/kvm"); return; };
    let mut cpu = kvm_vcpu(kvm, &p.cell.ram);
    let mut out = common::Keep::default();
    let stop = sex_tuxedo::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[tuxedo.kvm.crt.out] {line}"); }
    println!("[tuxedo.kvm.crt] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_tuxedo::CRT_PASS), "the program's checks passed on Wine's ucrtbase");
    assert_eq!(stop, sex_tuxedo::process::Stop::Exited(0));
    println!("[tuxedo.kvm.crt] ok: a C-runtime program ran on Wine's ucrtbase in a KVM cell");
}

#[test]
fn an_msvc_style_program_runs_through_api_sets_in_a_kvm_cell() {
    let Some(mut p) = common::msvc_program() else { println!("[tuxedo.kvm.msvc] SKIP no TUXEDO_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let Some(kvm) = open_kvm() else { println!("[tuxedo.kvm.msvc] SKIP no usable /dev/kvm"); return; };
    let mut cpu = kvm_vcpu(kvm, &p.cell.ram);
    let mut out = common::Keep::default();
    let stop = sex_tuxedo::wine::run(&mut p, &mut cpu, &mut out);
    let text = String::from_utf8_lossy(&out.text);
    for line in text.lines() { println!("[tuxedo.kvm.msvc.out] {line}"); }
    println!("[tuxedo.kvm.msvc] stop={stop:?} counters={:?}", p.counters);
    assert!(text.contains(sex_tuxedo::MSVC_PASS), "the program's checks passed through API sets and vcruntime140");
    assert_eq!(stop, sex_tuxedo::process::Stop::Exited(0));
    println!("[tuxedo.kvm.msvc] ok: an MSVC-style program ran through API sets and vcruntime140 in a KVM cell");
}

/// Starts a Wine process on KVM, loads `file` with Wine's LdrLoadDll and runs the CX1
/// audio checks on it.
fn wine_clap_on_kvm(tag: &str, file: &[u8]) {
    let Some(mut p) = common::wine_plugin_host(file) else { println!("[tuxedo.kvm.{tag}] SKIP no TUXEDO_WINE_DIR (scripts/fetch_wine_pe.sh)"); return; };
    let Some(kvm) = open_kvm() else { println!("[tuxedo.kvm.{tag}] SKIP no usable /dev/kvm"); return; };
    let mut cpu = kvm_vcpu(kvm, &p.cell.ram);
    let mut out = common::Keep::default();
    sex_tuxedo::wine::start(&mut p, &mut cpu, &mut out).expect("Wine's loader initialized the process");
    let (base, exports) = sex_tuxedo::wine::load_library(&mut p, &mut cpu, &mut out, common::CLAP_PATH).expect("LdrLoadDll loaded the plugin");
    println!("[tuxedo.kvm.{tag}] plugin base={base:#x}");
    // The guest RAM block stays put, but the Ram handle the vCPU reads guest code through
    // moves with the process into the plugin: point the vCPU at the new place.
    let mut plugin = sex_tuxedo::clap::ClapPlugin::in_wine(p, &exports).unwrap();
    cpu.ram = &plugin.process.cell.ram;
    for line in common::drive_gain_plugin(&mut plugin, &mut cpu, &mut out) { println!("[tuxedo.kvm.{tag}] {line}"); }
    println!("[tuxedo.kvm.{tag}] ok: a CLAP plugin loaded by Wine's loader processed audio bit-exact in a KVM cell");
}

#[test]
fn a_clap_plugin_runs_in_a_wine_process_in_a_kvm_cell() { wine_clap_on_kvm("wineclap", sex_tuxedo::TEST_CLAP); }

#[test]
fn an_msvc_crt_clap_plugin_runs_in_a_wine_process_in_a_kvm_cell() { wine_clap_on_kvm("msvcclap", sex_tuxedo::TEST_CLAP_MSVC); }

/// Builds a minimal static x86-64 ELF64 (`ET_EXEC`) with one RX text segment at
/// `0x40_1000` and one RW data page at `0x40_2000`.
fn build_static_linux_elf(code: &[u8], data: &[u8]) -> Vec<u8> {
    use sex_tuxedo::linux_elf::{
        ELFCLASS64, ELFDATA2LSB, ELF_MAGIC, EM_X86_64, ET_EXEC, PF_R, PF_W, PF_X, PT_LOAD,
    };
    const PAGE: u64 = 0x1000;
    const EHDR_SIZE: u64 = 64;
    const PHDR_SIZE: u64 = 56;
    const CODE_OFF: u64 = 0x1000;
    const DATA_OFF: u64 = 0x2000;
    const CODE_VA: u64 = 0x40_1000;
    const DATA_VA: u64 = 0x40_2000;

    let mut buf = vec![0u8; DATA_OFF as usize + data.len().max(1)];
    buf[0..4].copy_from_slice(&ELF_MAGIC);
    buf[4] = ELFCLASS64;
    buf[5] = ELFDATA2LSB;
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    buf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&CODE_VA.to_le_bytes());
    buf[32..40].copy_from_slice(&EHDR_SIZE.to_le_bytes());
    buf[52..54].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    buf[54..56].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());

    let p0 = EHDR_SIZE as usize;
    buf[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    buf[p0 + 4..p0 + 8].copy_from_slice(&(PF_R | PF_X).to_le_bytes());
    buf[p0 + 8..p0 + 16].copy_from_slice(&CODE_OFF.to_le_bytes());
    buf[p0 + 16..p0 + 24].copy_from_slice(&CODE_VA.to_le_bytes());
    buf[p0 + 24..p0 + 32].copy_from_slice(&CODE_VA.to_le_bytes());
    buf[p0 + 32..p0 + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    buf[p0 + 40..p0 + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    buf[p0 + 48..p0 + 56].copy_from_slice(&PAGE.to_le_bytes());

    let p1 = p0 + PHDR_SIZE as usize;
    buf[p1..p1 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    buf[p1 + 4..p1 + 8].copy_from_slice(&(PF_R | PF_W).to_le_bytes());
    buf[p1 + 8..p1 + 16].copy_from_slice(&DATA_OFF.to_le_bytes());
    buf[p1 + 16..p1 + 24].copy_from_slice(&DATA_VA.to_le_bytes());
    buf[p1 + 24..p1 + 32].copy_from_slice(&DATA_VA.to_le_bytes());
    buf[p1 + 32..p1 + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
    buf[p1 + 40..p1 + 48].copy_from_slice(&PAGE.to_le_bytes());
    buf[p1 + 48..p1 + 56].copy_from_slice(&PAGE.to_le_bytes());

    buf[CODE_OFF as usize..CODE_OFF as usize + code.len()].copy_from_slice(code);
    buf[DATA_OFF as usize..DATA_OFF as usize + data.len()].copy_from_slice(data);
    buf
}

#[test]
fn a_static_linux_elf64_runs_syscalls_in_a_kvm_cell() {
    use sex_tuxedo::linux_elf::{
        LinuxProcess, LinuxStop, MemoryLinuxHost, CLOCK_MONOTONIC, MAP_ANONYMOUS, MAP_PRIVATE,
        MMAP_BASE, PROT_READ, PROT_WRITE, SYS_CLOCK_GETTIME, SYS_EXIT_GROUP, SYS_MMAP, SYS_WRITE,
    };
    let Some(kvm) = open_kvm() else {
        println!("[tuxedo.kvm.elf] SKIP no usable /dev/kvm: the Linux ELF cell did not run on hardware here");
        return;
    };

    const MSG_VA: u32 = 0x0040_2000;
    const TS_VA: u32 = 0x0040_2100;
    const OUT_VA: u32 = 0x0040_2110;
    const MARKER: u8 = 0x5A;
    let msg = b"tuxedo: hello from Linux ELF64\n";

    let mut code = Vec::new();
    let mut patch_sites: Vec<(usize, u32)> = Vec::new();
    let emit_jcc = |code: &mut Vec<u8>, op2: u8, err_code: u32, sites: &mut Vec<(usize, u32)>| {
        code.extend_from_slice(&[0x0F, op2]);
        sites.push((code.len(), err_code));
        code.extend_from_slice(&0i32.to_le_bytes());
    };

    // 1. SYS_write(1, MSG_VA, msg.len())
    code.push(0xB8);
    code.extend_from_slice(&(SYS_WRITE as u32).to_le_bytes());
    code.push(0xBF);
    code.extend_from_slice(&1u32.to_le_bytes());
    code.push(0xBE);
    code.extend_from_slice(&MSG_VA.to_le_bytes());
    code.push(0xBA);
    code.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
    emit_jcc(&mut code, 0x85, 1, &mut patch_sites); // jne fail(1)

    // 2. SYS_clock_gettime(CLOCK_MONOTONIC, TS_VA)
    code.push(0xB8);
    code.extend_from_slice(&(SYS_CLOCK_GETTIME as u32).to_le_bytes());
    code.push(0xBF);
    code.extend_from_slice(&CLOCK_MONOTONIC.to_le_bytes());
    code.push(0xBE);
    code.extend_from_slice(&TS_VA.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    emit_jcc(&mut code, 0x85, 2, &mut patch_sites); // jne fail(2)
    code.extend_from_slice(&[0x48, 0x8B, 0x1E]); // mov rbx, [rsi]
    code.extend_from_slice(&[0x48, 0x0B, 0x5E, 0x08]); // or rbx, [rsi + 8]
    code.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
    emit_jcc(&mut code, 0x84, 3, &mut patch_sites); // jz fail(3)

    // 3. SYS_mmap(0, 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)
    code.push(0xB8);
    code.extend_from_slice(&(SYS_MMAP as u32).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.push(0xBE);
    code.extend_from_slice(&4096u32.to_le_bytes());
    code.push(0xBA);
    code.extend_from_slice(&(PROT_READ | PROT_WRITE).to_le_bytes());
    code.extend_from_slice(&[0x41, 0xBA]); // mov r10d, imm32
    code.extend_from_slice(&(MAP_PRIVATE | MAP_ANONYMOUS).to_le_bytes());
    code.extend_from_slice(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r8, -1
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    emit_jcc(&mut code, 0x88, 4, &mut patch_sites); // js fail(4)
    code.extend_from_slice(&[0xC6, 0x00, MARKER]); // mov byte ptr [rax], MARKER
    code.extend_from_slice(&[0x0F, 0xB6, 0x08]); // movzx ecx, byte ptr [rax]
    code.extend_from_slice(&[0x83, 0xF9, MARKER]); // cmp ecx, MARKER
    emit_jcc(&mut code, 0x85, 5, &mut patch_sites); // jne fail(5)
    code.push(0xBA);
    code.extend_from_slice(&OUT_VA.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0x02]); // mov [rdx], rax
    code.extend_from_slice(&[0x48, 0x89, 0x4A, 0x08]); // mov [rdx + 8], rcx

    // 4. SYS_exit_group(42)
    code.push(0xBF);
    code.extend_from_slice(&42u32.to_le_bytes());
    let do_exit = code.len();
    code.push(0xB8);
    code.extend_from_slice(&(SYS_EXIT_GROUP as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x0F, 0x0B]); // ud2

    // Failure stubs: mov edi, err_code; jmp do_exit
    for (site, err_code) in patch_sites {
        let target = code.len();
        let rel = (target as i32) - ((site + 4) as i32);
        code[site..site + 4].copy_from_slice(&rel.to_le_bytes());
        code.push(0xBF);
        code.extend_from_slice(&err_code.to_le_bytes());
        code.push(0xE9);
        let jmp_end = code.len() + 4;
        let back = (do_exit as i32) - (jmp_end as i32);
        code.extend_from_slice(&back.to_le_bytes());
    }

    let elf = build_static_linux_elf(&code, msg);
    let mut proc = LinuxProcess::load(Ram::new(16 << 20).unwrap(), &elf, &["tiny-elf"], &[]).unwrap();
    let mut cpu = kvm_vcpu(kvm, &proc.cell.ram);
    cpu.set_state(&proc.initial_state()).unwrap();
    let mut host = MemoryLinuxHost::new();
    host.clock_ns = 12_345_678_901;

    let stop = proc.run(&mut cpu, &mut host);
    println!("[tuxedo.kvm.elf] stop={stop:?} counters={:?}", proc.counters);
    assert_eq!(stop, LinuxStop::Exited(42), "guest exited with code 42");
    assert_eq!(host.stdout, msg, "SYS_write stdout matches message");
    assert_eq!(proc.counters.syscalls, 4, "all four syscalls trapped via #UD and dispatched");

    let mut ts = [0u8; 16];
    proc.cell.read_user(TS_VA as u64, &mut ts).unwrap();
    let tv_sec = i64::from_le_bytes(ts[0..8].try_into().unwrap());
    let tv_nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap());
    assert!(tv_sec > 0 || tv_nsec > 0, "clock_gettime wrote a non-zero timespec");
    assert_eq!((tv_sec, tv_nsec), (12, 345_678_901));

    let mapped_va = proc.cell.read_u64(OUT_VA as u64).unwrap();
    let readback = proc.cell.read_u64(OUT_VA as u64 + 8).unwrap();
    assert!(mapped_va >= MMAP_BASE, "mmap returned a valid user address");
    assert_eq!(readback, MARKER as u64, "marker byte written and read back from mapped page");
    println!("[tuxedo.kvm.elf] ok: static Linux ELF64 ran write/clock_gettime/mmap/exit_group in a KVM cell");
}
