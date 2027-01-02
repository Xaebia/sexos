// SPDX-License-Identifier: GPL-3.0-only
//! Crossdress with Vulkan: a 64-bit Windows program in a Drag cell whose Vulkan calls
//! reach Mesa NVK (megawave 6 lane P12, step G3).
//!
//! The Windows program's `vk*` functions (crates/sex-crossdress-vk/guest) make one
//! host call each through callback `process::VULKAN_CALLBACK`; this program hands it
//! to the bridge (`sex_crossdress_vk::Bridge`), which calls the driver linked in here.
//! Memory the driver maps for the program (vkMapMemory) is lent into the cell's VM.
//! A Windows window surface becomes a SexOS surface that presents into this
//! program's own window.
//!
//! `run crossdress-vk [program.exe] [--mib N]`: without a path, the built-in
//! `vk_triangle.exe` (crates/sex-crossdress-vk/guest/test). Serial lines for the x17
//! check: `[crossdress.vk.start]`, `[crossdress.vk.nvk]`, `[crossdress.vk.loaded]`,
//! `[crossdress.vk.out] <the program's own lines>`, `[crossdress.vk.stop] reason=..
//! code=.. vk_calls=.. refused=.. lent=.. frames=..`; on failure
//! `[crossdress.vk.refused]` or `[crossdress.vk.error]`. Where a run is:
//! `[crossdress.vk.stage]`, `[crossdress.vk.call]`/`[crossdress.vk.done]` for the first
//! 96 Vulkan calls and every thousandth, and `[crossdress.vk.alive]` every 5 s.
/// The six calls Mesa NVK's archive makes into the program (GPU service ring,
/// yield, windows), shared with every Mesa program on SexOS.
#[cfg(feature = "nvk")]
#[path = "../../../ports/mesa/service/nvk_platform.rs"]
mod nvk_platform;

mod bind_cache;
mod smp_sched;

use drag_vmm::memory::{self, Ram};
use drag_vmm::vmm::Vcpu;
use sex_crossdress::cell::Cell;
use sex_crossdress::process::{Host, Stop, WinProcess, VULKAN_CALLBACK, WINDOW_CALLBACK};
use sex_crossdress_vk::cell::CellMem;
use sex_crossdress_vk::{Bridge, Platform};
use sex_libc as _;
use sex_std::sex_app::{Event, Window};
use sex_std::sex_pdx::mesh_stats::{self, Core};
use sex_std::sex_pdx::vm::{self, Exit, State};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

const DEFAULT_CELL_MIB: usize = 64;
/// Wine's DLLs, DXVK and its heaps want more.
const WINE_CELL_MIB: usize = 256;
/// The cell of a game from a folder (`--game`).
const GAME_CELL_MIB: usize = 1024;
/// What apps/crossdress-vk/bundle_win.sh puts in the Wine folder.
const BUNDLE: [&str; 31] = ["ntdll.dll", "kernel32.dll", "kernelbase.dll", "ucrtbase.dll", "msvcrt.dll", "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
    "apisetschema.dll", "locale.nls", "l_intl.nls", "c_1252.nls", "c_437.nls", "c_20127.nls", "sortdefault.nls", "normnfc.nls", "normnfd.nls",
    "vulkan-1.dll", "user32.dll", "gdi32.dll", "advapi32.dll", "d3d11.dll", "dxgi.dll",
    "imm32.dll", "ole32.dll", "oleaut32.dll", "setupapi.dll", "shell32.dll", "version.dll", "winmm.dll", "ws2_32.dll"];
const LOAN_PAGES: u64 = 4096;
static TRIANGLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_triangle.exe"));

fn log(line: &str) { sex_std::record(line); }

#[repr(C, align(16))]
struct Fx([u8; 512]);

/// The cell's vCPU on SexOS (as in apps/crossdress): the kernel runs it, this
/// program keeps the floating-point state of both sides apart.
struct KernelVcpu { vm: u64, cpu: u64, host_fx: Fx, guest_fx: Fx, last: Exit }

impl KernelVcpu {
    fn new(vm: u64, cpu: u64) -> KernelVcpu {
        let mut guest = Fx([0; 512]);
        guest.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        guest.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        KernelVcpu { vm, cpu, host_fx: Fx([0; 512]), guest_fx: guest, last: Exit::default() }
    }
}

impl Vcpu for KernelVcpu {
    fn run(&mut self, exit: &mut Exit, load_regs: bool) -> Result<(), u64> {
        let flags = if load_regs { vm::RUN_LOAD_REGS } else { 0 };
        let status: u64;
        unsafe {
            core::arch::asm!(
                "fxsave64 [{host}]",
                "fxrstor64 [{guest}]",
                "syscall",
                "fxsave64 [{guest}]",
                "fxrstor64 [{host}]",
                host = in(reg) self.host_fx.0.as_mut_ptr(),
                guest = in(reg) self.guest_fx.0.as_mut_ptr(),
                inlateout("rax") vm::SYS_VM => status,
                in("rdi") vm::OP_VCPU_RUN,
                inlateout("rsi") self.vm => _,
                inlateout("rdx") self.cpu => _,
                inlateout("r10") exit as *mut Exit as u64 => _,
                inlateout("r8") flags => _,
                out("rcx") _, out("r11") _,
                options(nostack),
            );
        }
        // Kept for the line that explains an exit the run loop did not expect.
        self.last = *exit;
        if status == vm::OK { Ok(()) } else { Err(status) }
    }
    fn get_state(&mut self, st: &mut State) -> Result<(), u64> { vm::get_state(self.vm, self.cpu, st) }
    fn set_state(&mut self, st: &State) -> Result<(), u64> { vm::set_state(self.vm, self.cpu, st) }
    fn inject(&mut self, vector: u8, kind: u32, error: Option<u32>) -> Result<(), u64> { vm::inject(self.vm, self.cpu, vector, kind, error) }
    fn fx_state(&mut self) -> Option<&mut [u8; 512]> { Some(&mut self.guest_fx.0) }
}

/// Currently executing guest thread ID and pending TLS/UI pin request observed by
/// `WINDOW_CALLBACK` op 1 (message loop), so only that specific thread is pinned.
static ACTIVE_GUEST_TID: AtomicU32 = AtomicU32::new(0);
static PENDING_TLS_PIN_TID: AtomicU32 = AtomicU32::new(0);

/// Routes guest threads across one or more provisioned `KernelVcpu` handles using
/// `smp_sched::SmpScheduler`. In default single-vCPU mode (`vcpus.len() == 1`), every
/// call forwards directly to `vcpus[0]` with zero switching overhead.
struct SmpVcpuRouter {
    vcpus: Vec<KernelVcpu>,
    sched: smp_sched::SmpScheduler,
    active_idx: usize,
    active_tid: u32,
    main_teb: u64,
    switches: u64,
}

impl SmpVcpuRouter {
    fn new(vcpus: Vec<KernelVcpu>, sched: smp_sched::SmpScheduler, initial_idx: usize, main_tid: u32, main_teb: u64) -> Self {
        ACTIVE_GUEST_TID.store(main_tid, Relaxed);
        PENDING_TLS_PIN_TID.store(0, Relaxed);
        Self { vcpus, sched, active_idx: initial_idx, active_tid: main_tid, main_teb, switches: 0 }
    }

    fn last_exit(&self) -> &Exit {
        &self.vcpus[self.active_idx].last
    }
}

impl Vcpu for SmpVcpuRouter {
    fn run(&mut self, exit: &mut Exit, load_regs: bool) -> Result<(), u64> {
        if self.vcpus.len() == 1 {
            return self.vcpus[0].run(exit, load_regs);
        }
        let idx = self.active_idx;
        if !self.sched.try_acquire_run(idx) {
            return Err(vm::BUSY);
        }
        let _ = self.sched.set_thread_state(self.active_tid, smp_sched::ThreadExecState::Running);
        let res = self.vcpus[idx].run(exit, load_regs);
        let _ = self.sched.set_thread_state(self.active_tid, smp_sched::ThreadExecState::Ready);
        self.sched.release_run(idx);
        res
    }

    fn get_state(&mut self, st: &mut State) -> Result<(), u64> {
        self.vcpus[self.active_idx].get_state(st)
    }

    fn set_state(&mut self, st: &State) -> Result<(), u64> {
        if self.vcpus.len() > 1 {
            // Pin only the specific thread observed calling WINDOW_CALLBACK op 1 (never
            // unrelated PinKind::Free workers placed on vCPU 0).
            let pin_tid = PENDING_TLS_PIN_TID.swap(0, Relaxed);
            if pin_tid != 0 {
                if let Some(entry) = self.sched.thread_entry(pin_tid) {
                    if entry.pin == smp_sched::PinKind::Free {
                        let _ = self.sched.pin_thread(pin_tid, smp_sched::PinKind::TlsBound);
                    }
                }
            }
            // Mark outgoing thread parked and run any periodic rebalance BEFORE resolving
            // the incoming TEB's target vCPU so `active_idx` always matches post-rebalance affinity.
            let _ = self.sched.set_thread_state(self.active_tid, smp_sched::ThreadExecState::Parked);
            self.switches = self.switches.wrapping_add(1);
            if self.switches % 4096 == 0 {
                let _ = self.sched.rebalance();
            }
            // Segment 5 is GS; in Windows x64 / Crossdress cells, GS.base holds the thread's TEB.
            let teb = st.segments[5].base;
            let target = self.sched.resolve_teb_vcpu(teb, self.main_teb);
            let next_tid = self.sched.tid_for_teb(teb).unwrap_or(self.active_tid);
            if target != self.active_idx {
                // `threads::schedule` swaps FXSAVE into `fx_state()` right before `set_state`;
                // mirror that buffer onto the destination vCPU so FP/SSE state stays exact.
                let fx_copy = self.vcpus[self.active_idx].guest_fx.0;
                self.vcpus[target].guest_fx.0 = fx_copy;
                let prev_idx = self.active_idx;
                if let Some(token) = self.sched.park(prev_idx) {
                    if self.sched.wake_epoch(prev_idx) != token {
                        let _ = self.sched.wake(prev_idx);
                    }
                }
                if self.sched.vcpu_state(target) == smp_sched::VcpuRunState::Parked {
                    let _ = self.sched.wake(target);
                }
                self.active_idx = target;
            }
            self.active_tid = next_tid;
            ACTIVE_GUEST_TID.store(next_tid, Relaxed);
        }
        self.vcpus[self.active_idx].set_state(st)
    }

    fn inject(&mut self, vector: u8, kind: u32, error: Option<u32>) -> Result<(), u64> {
        self.vcpus[self.active_idx].inject(vector, kind, error)
    }

    fn fx_state(&mut self) -> Option<&mut [u8; 512]> {
        self.vcpus[self.active_idx].fx_state()
    }
}

/// Frames the driver presented into the window.
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Set when the window was closed: the Windows program stops at its next time slice.
static CLOSED: AtomicU64 = AtomicU64::new(0);
/// Where the run is, for the watch thread and the serial record: Vulkan calls begun
/// and finished, the command of the last one, and the cell's time slices.
static VK_BEGUN: AtomicU64 = AtomicU64::new(0);
static VK_DONE: AtomicU64 = AtomicU64::new(0);
static VK_LAST: AtomicU64 = AtomicU64::new(u64::MAX);
static SLICES: AtomicU64 = AtomicU64::new(0);
static STAGE: AtomicU64 = AtomicU64::new(0);
const STAGES: [&str; 7] = ["start", "load", "vm-create", "vm-lend", "vcpu", "running", "stopped"];
/// The first calls are logged one by one, later ones every thousandth.
const LOGGED_CALLS: u64 = 96;

fn command_name(index: u64) -> &'static str {
    match index {
        sex_crossdress_vk::QUERY_COMMAND => "query-command",
        sex_crossdress_vk::QUERY_VERSION => "query-version",
        i => sex_crossdress_vk::tables::COMMANDS.get(i as usize).map_or("?", |c| c.name),
    }
}
fn stage(i: u64) {
    STAGE.store(i, Relaxed);
    log(&format!("[crossdress.vk.stage] {}", STAGES[i as usize]));
}

/// Frame times: the time from one shown frame to the next, summed up once a second as
/// `[crossdress.vk.frames]` (the lane's 60 fps proof reads these lines).
struct FrameTimes { start: std::time::Instant, last_us: u64, window_us: u64, n: u64, sum_us: u64, max_us: u64, over_17ms: u64, over_33ms: u64 }
static FRAME_TIMES: std::sync::Mutex<Option<FrameTimes>> = std::sync::Mutex::new(None);

fn frame_shown() {
    let Ok(mut guard) = FRAME_TIMES.lock() else { return };
    let t = guard.get_or_insert_with(|| FrameTimes { start: std::time::Instant::now(), last_us: 0, window_us: 0, n: 0, sum_us: 0, max_us: 0, over_17ms: 0, over_33ms: 0 });
    let now = t.start.elapsed().as_micros() as u64;
    if t.last_us != 0 {
        let d = now - t.last_us;
        t.n += 1;
        t.sum_us += d;
        t.max_us = t.max_us.max(d);
        // One and two refreshes of a 60 Hz display, with a little slack.
        t.over_17ms += (d > 17_000) as u64;
        t.over_33ms += (d > 33_600) as u64;
    }
    t.last_us = now;
    if now - t.window_us >= 1_000_000 && t.n > 0 {
        let span = now - t.window_us;
        log(&format!("[crossdress.vk.frames] n={} fps={} avg_us={} max_us={} over_17ms={} over_33ms={}", t.n, t.n * 1_000_000 / span, t.sum_us / t.n, t.max_us, t.over_17ms, t.over_33ms));
        (t.window_us, t.n, t.sum_us, t.max_us, t.over_17ms, t.over_33ms) = (now, 0, 0, 0, 0, 0);
    }
}

/// Time in the two host parts of showing a frame since the last cost line: the copy
/// into the window's pixels and the window's show call.
static COPY_US: AtomicU64 = AtomicU64::new(0);
static SHOW_US: AtomicU64 = AtomicU64::new(0);

/// What a few presented frames hold, for a game whose window stays empty: frames 1,
/// 100, then every 2,000th. Of a 16 by 16 grid of pixels: how many differ from the
/// first, how many have no opacity, and five of them (corners and middle).
fn look(bgra: *const u32, w: usize, h: usize, stride: usize) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Relaxed) + 1;
    if n != 1 && n != 100 && n % 2000 != 0 { return; }
    let at = |x: usize, y: usize| unsafe { *((bgra as *const u8).add(y * stride) as *const u32).add(x) };
    let first = at(0, 0);
    let (mut differ, mut clear) = (0, 0);
    for gy in 0..16 { for gx in 0..16 {
        let p = at(gx * (w - 1) / 15, gy * (h - 1) / 15);
        differ += (p != first) as u32;
        clear += (p >> 24 == 0) as u32;
    } }
    log(&format!("[crossdress.vk.pixels] frame={n} size={w}x{h} stride={stride} differ={differ}/256 clear={clear}/256 corners={:#010x},{:#010x},{:#010x},{:#010x} middle={:#010x}",
        first, at(w - 1, 0), at(0, h - 1), at(w - 1, h - 1), at(w / 2, h / 2)));
}

/// A presented frame (B8G8R8A8 rows `stride` bytes apart) into this program's window.
unsafe extern "C" fn present(user: *mut c_void, bgra: *const u32, w: u32, h: u32, stride: u32) -> bool {
    let window = unsafe { &mut *(user as *mut Window) };
    let (ww, wh) = window.size();
    let (w, h) = ((w as usize).min(ww), (h as usize).min(wh));
    if bgra.is_null() || w == 0 || h == 0 || (stride as usize) < w * 4 { return false; }
    let began = std::time::Instant::now();
    if window.room() < w * h { return false; }
    look(bgra, w, h, stride as usize);
    let copy = |to: &mut [u32]| for y in 0..h {
        let row = unsafe { core::slice::from_raw_parts((bgra as *const u8).add(y * stride as usize) as *const u32, w) };
        to[y * w..(y + 1) * w].copy_from_slice(row);
    };
    let Ok(mut held) = HELD.lock() else { return false };
    // Display still reads the page this frame would go to. Waiting for it would stop the
    // whole game, so the frame is kept and shown as soon as Display is done, unless a
    // newer one replaces it first. A program that asked for FIFO gets every frame shown.
    // Cap held wait time to HELD_PATIENCE_MS so an unresponsive Display cannot spin forever.
    let hold = if !DISPLAY_WAITS.load(Relaxed) && unsafe { sexos_nvk_wsi_may_skip() } && !window.ready() {
        let now = std::time::Instant::now();
        let since = *held.since.get_or_insert(now);
        now.duration_since(since).as_millis() < HELD_PATIENCE_MS as u128
    } else {
        false
    };
    if hold {
        if held.waiting { REPLACED.fetch_add(1, Relaxed); }
        held.pixels.resize(w * h, 0);
        copy(&mut held.pixels);
        (held.size, held.waiting) = ((w, h), true);
        COPY_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    } else {
        if core::mem::take(&mut held.waiting) { REPLACED.fetch_add(1, Relaxed); }
        held.since = None;
        copy(window.frame(w, h));
        let copied = began.elapsed().as_micros() as u64;
        window.show_frame(w, h);
        SHOW_US.fetch_add(began.elapsed().as_micros() as u64 - copied, Relaxed);
        COPY_US.fetch_add(copied, Relaxed);
    }
    drop(held);
    FRAMES.fetch_add(1, Relaxed);
    frame_shown();
    take_window_events(window);
    CLOSED.load(Relaxed) == 0
}

/// Maximum time a frame stays held waiting on Display before releasing the 1-tick poll,
/// matching `pages::settle()`'s `PATIENCE_MS = 100` so an unresponsive Display never spins.
const HELD_PATIENCE_MS: u64 = 100;
/// The newest frame while Display still reads the page it would go to.
struct Held { pixels: Vec<u32>, size: (usize, usize), waiting: bool, since: Option<std::time::Instant> }
static HELD: std::sync::Mutex<Held> = std::sync::Mutex::new(Held { pixels: Vec::new(), size: (0, 0), waiting: false, since: None });
/// Frames a newer one replaced before Display could show them, since the last cost line.
static REPLACED: AtomicU64 = AtomicU64::new(0);

/// Shows the held frame once Display is done with its page. True while one still waits.
fn show_held(window: &mut Window) -> bool {
    let Ok(mut held) = HELD.lock() else { return false };
    if !held.waiting { return false; }
    if !window.ready() {
        let since = *held.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_millis() < HELD_PATIENCE_MS as u128 { return true; }
        held.waiting = false;
        held.since = None;
        return false;
    }
    let (w, h) = held.size;
    held.waiting = false;
    held.since = None;
    let page = window.frame(w, h);
    if page.len() < w * h { return false; }
    page.copy_from_slice(&held.pixels[..w * h]);
    window.show_frame(w, h);
    false
}

/// Input for the Windows program, as Windows messages (message, wParam, lParam), from
/// this program's window. The cell's USER32.dll fetches them through WINDOW_CALLBACK.
static INPUT: std::sync::Mutex<std::collections::VecDeque<(u32, u64, u64)>> = std::sync::Mutex::new(std::collections::VecDeque::new());
/// Set once the cell's USER32 asked for input: the program has a message loop, so
/// closing the window is first a WM_CLOSE it can answer.
static HAS_MESSAGE_LOOP: AtomicU64 = AtomicU64::new(0);
/// When the person closed the window (ms since start, 0: not yet).
static CLOSE_ASKED_MS: AtomicU64 = AtomicU64::new(0);
/// How long a program gets to end by itself after WM_CLOSE.
const CLOSE_GRACE_MS: u64 = 3000;

const WM_CLOSE: u32 = 0x10;
const WM_KEYDOWN: u32 = 0x100;
const WM_KEYUP: u32 = 0x101;
const WM_CHAR: u32 = 0x102;
const WM_MOUSEMOVE: u32 = 0x200;
const WM_MOUSEWHEEL: u32 = 0x20A;

/// The Windows virtual-key code for a SexOS key code. SexOS key codes are PC scan codes
/// for the main block; the keys beyond it are mapped both as the scan codes they share
/// with the numpad and as the Linux-style codes Input uses for right Control (0x61) and
/// its neighbours. That second half is a guess from that one known code, named here.
fn virtual_key(code: u8, keypad: bool) -> u64 {
    const ROWS: [(u8, &[u8]); 4] = [(0x02, b"1234567890"), (0x10, b"QWERTYUIOP"), (0x1E, b"ASDFGHJKL"), (0x2C, b"ZXCVBNM")];
    for (first, keys) in ROWS {
        if code >= first && ((code - first) as usize) < keys.len() { return keys[(code - first) as usize] as u64; }
    }
    if (0x3B..=0x44).contains(&code) { return 0x70 + (code - 0x3B) as u64; } // F1..F10
    if keypad {
        match code {
            0x47..=0x49 => return 0x67 + (code - 0x47) as u64, 0x4B..=0x4D => return 0x64 + (code - 0x4B) as u64,
            0x4F..=0x51 => return 0x61 + (code - 0x4F) as u64, 0x52 => return 0x60, 0x53 => return 0x6E, _ => {}
        }
    }
    match code {
        0x01 => 0x1B, 0x0C => 0xBD, 0x0D => 0xBB, 0x0E => 0x08, 0x0F => 0x09, 0x1A => 0xDB, 0x1B => 0xDD, 0x1C | 0x60 => 0x0D,
        0x1D | 0x61 => 0x11, 0x27 => 0xBA, 0x28 => 0xDE, 0x29 => 0xC0, 0x2A | 0x36 => 0x10, 0x2B => 0xDC, 0x33 => 0xBC, 0x34 => 0xBE,
        0x35 => 0xBF, 0x37 => 0x6A, 0x38 | 0x64 => 0x12, 0x39 => 0x20, 0x3A => 0x14, 0x45 => 0x90, 0x46 => 0x91, 0x4A => 0x6D, 0x4E => 0x6B,
        0x57 => 0x7A, 0x58 => 0x7B,
        0x47 | 0x66 => 0x24, 0x48 | 0x67 => 0x26, 0x49 | 0x68 => 0x21, 0x4B | 0x69 => 0x25, 0x4D | 0x6A => 0x27,
        0x4F | 0x6B => 0x23, 0x50 | 0x6C => 0x28, 0x51 | 0x6D => 0x22, 0x52 | 0x6E => 0x2D, 0x53 | 0x6F => 0x2E,
        _ => 0,
    }
}

/// Takes what happened at this program's window: input becomes Windows messages for
/// the cell; closing the window ends a program without a message loop at once and asks
/// one with a message loop to close (WM_CLOSE), ending it after a grace time.
fn take_window_events(window: &mut Window) {
    use sex_std::sex_pdx::app_pointer::Kind;
    let Ok(mut q) = INPUT.lock() else { return };
    let mut push = |m: u32, w: u64, l: u64| { if q.len() < 256 { q.push_back((m, w, l)); } };
    while let Some(e) = window.poll() {
        match e {
            Event::Close => {
                if HAS_MESSAGE_LOOP.load(Relaxed) == 0 { CLOSED.store(1, Relaxed); }
                else if CLOSE_ASKED_MS.load(Relaxed) == 0 { CLOSE_ASKED_MS.store(sex_std::sex_pdx::get_ticks().max(1), Relaxed); push(WM_CLOSE, 0, 0); }
            }
            Event::Key(k) | Event::KeyUp(k) => {
                let down = matches!(e, Event::Key(_));
                let vk = virtual_key(k.code, k.keypad);
                // lParam: repeat count 1, scan code, and for a release the two top bits.
                let l = 1 | (k.code as u64) << 16 | if down { 0 } else { 0xC000_0000 };
                if vk != 0 { push(if down { WM_KEYDOWN } else { WM_KEYUP }, vk, l); }
                if down { if let Some(c) = k.char() { push(WM_CHAR, c as u64, l); } }
            }
            Event::Pointer(p) => {
                // MK_LBUTTON 1, MK_RBUTTON 2, MK_SHIFT 4, MK_CONTROL 8, MK_MBUTTON 0x10.
                let held = (p.buttons & 1) as u64 | ((p.buttons >> 1) & 1) as u64 * 2 | ((p.buttons >> 2) & 1) as u64 * 0x10 | (p.mods & 1) as u64 * 4 | ((p.mods >> 1) & 1) as u64 * 8;
                let at = (p.x as u16 as u64) | (p.y as u16 as u64) << 16;
                match p.kind {
                    Kind::Move => push(WM_MOUSEMOVE, held, at),
                    // WM_LBUTTONDOWN 0x201, WM_MBUTTONDOWN 0x207, WM_RBUTTONDOWN 0x204; the release is one more.
                    Kind::Down { button } => push([0x201, 0x207, 0x204][(button as usize).min(2)], held, at),
                    Kind::Up { button } => push([0x202, 0x208, 0x205][(button as usize).min(2)], held, at),
                    Kind::Wheel { steps } => push(WM_MOUSEWHEEL, held | ((steps as i16 * 120) as u16 as u64) << 16, at),
                    Kind::Leave => {}
                }
            }
            Event::Resize { width, height } => {
                // sex_app::Window::poll already updated window.size(); Nvk::surface_extent
                // and HOST_DISPLAY read it directly. Also refresh the bound WSI target for
                // Mesa builds that sync surface size on query/acquire/present.
                static LAST_RESIZE: AtomicU64 = AtomicU64::new(0);
                let packed = ((width as u64) << 32) | (height as u64 & 0xFFFF_FFFF);
                if LAST_RESIZE.swap(packed, Relaxed) != packed {
                    log(&format!("[crossdress.vk.resize] size={width}x{height}"));
                    let id = LAST_SURFACE_ID.load(Relaxed) as u32;
                    if id != 0 && width > 0 && height > 0 {
                        let target = WsiTarget { width: width as u32, height: height as u32, present, user: window as *mut Window as *mut c_void };
                        let _ = unsafe { sexos_nvk_wsi_bind_surface(id, &target) };
                    }
                }
            }
            _ => {}
        }
    }
    drop(q);
    let asked = CLOSE_ASKED_MS.load(Relaxed);
    if asked != 0 && sex_std::sex_pdx::get_ticks().saturating_sub(asked) > CLOSE_GRACE_MS { CLOSED.store(1, Relaxed); }
}

#[repr(C)]
struct WsiTarget { width: u32, height: u32, present: unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, u32) -> bool, user: *mut c_void }

/// `VkSexosSurfaceCreateInfo` (ports/mesa/winsys/sexos_nvk_swapchain.h).
#[repr(C)]
struct SurfaceInfo { s_type: u32, next: *const c_void, flags: u32, surface_id: u32, display_channel: u64 }

#[cfg(feature = "nvk")]
unsafe extern "C" {
    fn vk_icdNegotiateLoaderICDInterfaceVersion(version: *mut u32) -> i32;
    fn vk_icdGetInstanceProcAddr(instance: u64, name: *const c_char) -> usize;
    fn sexos_nvk_wsi_bind_surface(surface_id: u32, target: *const WsiTarget) -> bool;
    fn sexos_nvk_wsi_defer_presents(on: bool);
    fn sexos_nvk_wsi_show_pending() -> bool;
    fn sexos_nvk_wsi_may_skip() -> bool;
    fn sexos_nvk_memory_trace_take(out: *mut MemoryTrace);
}
/// What keeping the game's freed memory for its next allocation costs.
#[repr(C)]
#[derive(Default)]
struct MemoryTrace { washes: u64, wash_bytes: u64, wash_ns: u64, reused: u64, cleared_bytes: u64, fresh: u64 }
#[cfg(not(feature = "nvk"))]
unsafe fn sexos_nvk_memory_trace_take(_: *mut MemoryTrace) {}
/// `--no-bind-cache`: every bind goes to the driver, to compare. (An environment variable
/// can't say it: `--env` reaches only the Windows program.)
static NO_BIND_CACHE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--present-wait`: a present waits for its frame, to compare with the early one.
static PRESENT_WAITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--display-wait`: a frame waits until Display has a page for it, to compare.
static DISPLAY_WAITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(not(feature = "nvk"))]
#[allow(non_snake_case)]
unsafe fn vk_icdGetInstanceProcAddr(_: u64, _: *const c_char) -> usize { 0 }
#[cfg(not(feature = "nvk"))]
unsafe fn sexos_nvk_wsi_bind_surface(_: u32, _: *const WsiTarget) -> bool { false }
#[cfg(not(feature = "nvk"))]
unsafe fn sexos_nvk_wsi_defer_presents(_: bool) {}
#[cfg(not(feature = "nvk"))]
unsafe fn sexos_nvk_wsi_show_pending() -> bool { false }
#[cfg(not(feature = "nvk"))]
unsafe fn sexos_nvk_wsi_may_skip() -> bool { false }

/// Last surface id bound to this program's window (for resize updates).
static LAST_SURFACE_ID: AtomicU64 = AtomicU64::new(0);

/// Mesa NVK, linked into this program, as the bridge's driver.
struct Nvk { window: *mut Window, surfaces: u32 }

impl Platform for Nvk {
    fn proc_addr(&mut self, instance: u64, name: &CStr) -> usize { unsafe { vk_icdGetInstanceProcAddr(instance, name.as_ptr()) } }
    fn surface_extension(&self) -> Option<&'static CStr> { Some(c"VK_SEXOS_surface") }
    fn surface_extent(&mut self) -> Option<(u32, u32)> {
        let window = unsafe { &mut *self.window };
        take_window_events(window);
        let (w, h) = window.size();
        (w > 0 && h > 0).then_some((w as u32, h as u32))
    }
    /// The Windows program's window is this program's window: one surface at a time
    /// gets its frames (the HWND is not looked at yet; Wine's window stack comes later).
    fn create_surface(&mut self, instance: u64, hinstance: u64, hwnd: u64) -> Result<u64, i32> {
        const ERROR_INITIALIZATION_FAILED: i32 = -3;
        const ERROR_EXTENSION_NOT_PRESENT: i32 = -7;
        let (w, h) = unsafe { (*self.window).size() };
        self.surfaces += 1;
        let id = self.surfaces;
        let target = WsiTarget { width: w as u32, height: h as u32, present, user: self.window as *mut c_void };
        if !unsafe { sexos_nvk_wsi_bind_surface(id, &target) } { return Err(ERROR_INITIALIZATION_FAILED); }
        LAST_SURFACE_ID.store(id as u64, Relaxed);
        // One host thread serves all the cell's threads, so a present that waits for the
        // GPU stops the whole game. Finished frames are shown from `callback` and `sleep`.
        // `--present-wait` turns that off, to compare the two.
        unsafe { sexos_nvk_wsi_defer_presents(!PRESENT_WAITS.load(Relaxed)); }
        let create = self.proc_addr(instance, c"vkCreateSexosSurfaceSEX");
        if create == 0 { return Err(ERROR_EXTENSION_NOT_PRESENT); }
        let create: unsafe extern "C" fn(u64, *const SurfaceInfo, *const c_void, *mut u64) -> i32 = unsafe { core::mem::transmute(create) };
        let info = SurfaceInfo { s_type: 1000999000, next: core::ptr::null(), flags: 0, surface_id: id, display_channel: 0 };
        let mut surface = 0u64;
        let r = unsafe { create(instance, &info, core::ptr::null(), &mut surface) };
        log(&format!("[crossdress.vk.surface] id={id} hinstance={hinstance:#x} hwnd={hwnd:#x} size={w}x{h} result={r}"));
        if r == 0 { Ok(surface) } else { Err(r) }
    }
}

struct Program { machine: u64, bridge: Bridge, bind_cache: bind_cache::BindCache, nvk: Nvk, line: Vec<u8>, given: u64, given_to: u64, cost: Cost, swap: (u64, u64, u64), waits: (u64, u64), fine: Option<(u64, std::time::Instant)>, lend_error: Option<u64>, t0: u64, sound: Option<sex_std::sex_app::sound::Sound>, sound_rate: u32, sound_dropped: u64 }

impl Program {
    fn flush_dirty_binds(&mut self, cell: &mut Cell) {
        let bridge = &mut self.bridge;
        let nvk = &mut self.nvk;
        self.bind_cache.flush_dirty_with(|op| {
            bridge.counters.batched += 1;
            let refused_before = bridge.counters.refused;
            let r = bridge.call(&mut CellMem(cell), nvk, op.cmd_index, op.slots_va);
            (r, bridge.counters.refused != refused_before)
        });
    }

    fn dispatch_vulkan(&mut self, cell: &mut Cell, index: u64, slots_va: u64, batch_va: u64, words: u64) -> u64 {
        if !self.bind_cache.is_enabled() {
            return self.bridge.call_batched(&mut CellMem(cell), &mut self.nvk, index, slots_va, batch_va, words);
        }
        let mut at = 0u64;
        while at + 2 <= words && words <= sex_crossdress_vk::BATCH_WORDS_MAX {
            let mut head = [0u8; 16];
            if cell.read_user(batch_va + at * 8, &mut head).is_none() {
                self.bridge.counters.refused += 1;
                break;
            }
            let first = u64::from_le_bytes(head[..8].try_into().unwrap());
            let len = u64::from_le_bytes(head[8..].try_into().unwrap());
            if len < 2 + (first >> 32) || at.checked_add(len).is_none_or(|end| end > words) {
                self.bridge.counters.refused += 1;
                break;
            }
            let entry_idx = first & 0xFFFF_FFFF;
            let entry_slots_va = batch_va + (at + 2) * 8;
            let entry_name = command_name(entry_idx);
            if !bind_cache::BindCache::is_stageable_cmd(entry_name) {
                self.flush_dirty_binds(cell);
            }
            let decision = self.bind_cache.inspect_call(entry_name, entry_slots_va, true, &mut |va, dst| {
                cell.read_user(va, dst).is_some()
            });
            match decision {
                bind_cache::Decision::HitReturnZero => {
                    self.bridge.counters.calls += 1;
                    self.bridge.counters.batched += 1;
                }
                bind_cache::Decision::Dispatch(Some(commit)) => {
                    if let Some(key) = bind_cache::BindCache::dirty_key_of(commit) {
                        let op = bind_cache::DirtyBindOp { key, cmd_index: entry_idx, slots_va: entry_slots_va, commit };
                        if !self.bind_cache.stage_dirty(op) {
                            self.flush_dirty_binds(cell);
                            let _ = self.bind_cache.stage_dirty(op);
                        }
                    } else {
                        self.flush_dirty_binds(cell);
                        self.bridge.counters.batched += 1;
                        let refused_before = self.bridge.counters.refused;
                        let r = self.bridge.call(&mut CellMem(cell), &mut self.nvk, entry_idx, entry_slots_va);
                        self.bind_cache.commit(Some(commit), r, self.bridge.counters.refused != refused_before);
                    }
                }
                bind_cache::Decision::Dispatch(None) => {
                    self.flush_dirty_binds(cell);
                    self.bridge.counters.batched += 1;
                    let _ = self.bridge.call(&mut CellMem(cell), &mut self.nvk, entry_idx, entry_slots_va);
                }
            }
            at += len;
        }
        self.flush_dirty_binds(cell);
        if index == sex_crossdress_vk::FLUSH {
            return 0;
        }
        let name = command_name(index);
        match self.bind_cache.inspect_call(name, slots_va, false, &mut |va, dst| {
            cell.read_user(va, dst).is_some()
        }) {
            bind_cache::Decision::HitReturnZero => {
                self.bridge.counters.calls += 1;
                0
            }
            bind_cache::Decision::Dispatch(pending) => {
                let refused_before = self.bridge.counters.refused;
                let r = self.bridge.call(&mut CellMem(cell), &mut self.nvk, index, slots_va);
                self.bind_cache.commit(pending, r, self.bridge.counters.refused != refused_before);
                r
            }
        }
    }

    fn finish_line(&mut self) {
        let line = core::mem::take(&mut self.line);
        log(&format!("[crossdress.vk.out] {}", String::from_utf8_lossy(&line)));
    }
    /// Gives the VM what the bridge lent the cell during the last call. New loans get
    /// rising guest-physical addresses; memory lent again keeps the one it had.
    fn give(&mut self, cell: &Cell) {
        let to = self.given_to;
        if !cell.lent().iter().any(|l| l.gpa >= to) { return; }
        let began = std::time::Instant::now();
        for l in cell.lent().iter().filter(|l| l.gpa >= to) {
            let access = if l.write { vm::READ | vm::WRITE } else { vm::READ };
            for (first, n) in memory::loans(l.pages, LOAN_PAGES) {
                if let Err(s) = lend_pages(self.machine, l.host + first * memory::PAGE, l.gpa + first * memory::PAGE, n, access) {
                    log(&format!("[crossdress.vk.error] lend host={:#x} gpa={:#x} pages={} status={s}", l.host, l.gpa, l.pages));
                    self.lend_error = Some(s);
                    return;
                }
            }
            self.given += 1;
            self.given_to = self.given_to.max(l.gpa + l.pages * memory::PAGE);
            self.cost.lends += 1;
            self.cost.lend_pages += l.pages;
        }
        self.cost.lend_us += began.elapsed().as_micros() as u64;
    }
}

/// Where the host's time goes, summed up once a second as `[crossdress.vk.cost]`: the
/// Vulkan calls made, the time inside them, the three commands that took most (count,
/// total and longest call in microseconds), and the memory lent to the cell.
#[derive(Default)]
struct Cost { window: Option<std::time::Instant>, calls: u64, us: u64, by: Vec<(u32, u64, u64)>, lends: u64, lend_pages: u64, lend_us: u64, frame: Option<std::time::Instant>, frame_calls: u64, frame_us: u64, frame_worst: (u64, u64), spikes: u64, on: [u32; 32], cores: Cores }

/// The local APIC id of the core this runs on: the x17's core n is 2n, from core 8 on
/// 2(n - 8) + 1, the second thread of core n - 8. CPUID, as TSC_AUX names the task.
fn apic() -> usize { (core::arch::x86_64::__cpuid_count(0xB, 0).edx & 31) as usize }

/// How busy every core of the machine is, and which domain it was seen running most often:
/// a neighbour on the other thread of the game's core, or on the RTX service's, takes a
/// good part of its speed.
#[derive(Default)]
struct Cores { began: Vec<Core>, seen: Vec<Vec<(u32, u32)>>, next: usize }

impl Cores {
    fn start() -> Cores {
        let began: Vec<Core> = (0..64).map_while(mesh_stats::core).collect();
        Cores { seen: vec![Vec::new(); began.len()], began, next: 0 }
    }
    /// Looks at one core, the next one each time.
    fn look(&mut self) {
        if self.began.is_empty() { return; }
        let i = self.next % self.began.len();
        self.next += 1;
        let Some(pd) = mesh_stats::core(i as u32).map(|c| c.running).filter(|&pd| pd != 0) else { return };
        match self.seen[i].iter_mut().find(|s| s.0 == pd) { Some(s) => s.1 += 1, None => self.seen[i].push((pd, 1)) }
    }
    /// `core:percent/domain` for every core busy at least 3 % of the time.
    fn busy(&self) -> Vec<String> {
        self.began.iter().enumerate().filter_map(|(i, a)| {
            let b = mesh_stats::core(i as u32)?;
            let whole = b.tsc.saturating_sub(a.tsc).max(1);
            let busy = 100 - (b.idle_cycles.saturating_sub(a.idle_cycles) * 100 / whole).min(100);
            let pd = self.seen[i].iter().max_by_key(|s| s.1).map_or(0, |s| s.0);
            (busy >= 3).then(|| format!("{i}:{busy}/{pd}"))
        }).collect()
    }
}

impl Cost {
    fn add(&mut self, index: u64, us: u64) {
        if self.by.is_empty() { self.by = vec![(0, 0, 0); sex_crossdress_vk::tables::COMMANDS.len()]; }
        self.calls += 1;
        self.us += us;
        if self.calls % 16 == 0 { self.on[apic()] += 1; }
        if self.calls % 256 == 0 { self.cores.look(); }
        if let Some(c) = self.by.get_mut(index as usize) { c.0 += 1; c.1 += us; c.2 = c.2.max(us); }
        // A frame much longer than a 60 Hz refresh says where its time went: inside
        // Vulkan calls (and the longest of them) or outside (the program, the cell).
        self.frame_calls += 1;
        self.frame_us += us;
        if us > self.frame_worst.1 { self.frame_worst = (index, us); }
        if command_name(index) == "vkQueuePresentKHR\0" {
            let now = std::time::Instant::now();
            let whole = self.frame.map_or(0, |f| now.duration_since(f).as_micros() as u64);
            if whole > 20_000 && self.spikes < 4 {
                self.spikes += 1;
                log(&format!("[crossdress.vk.spike] frame_us={whole} vk_us={} calls={} worst={}:{}", self.frame_us, self.frame_calls, command_name(self.frame_worst.0).trim_end_matches('\0'), self.frame_worst.1));
            }
            self.frame = Some(now);
            self.frame_calls = 0;
            self.frame_us = 0;
            self.frame_worst = (0, 0);
        }
        let window = *self.window.get_or_insert_with(|| { self.cores = Cores::start(); std::time::Instant::now() });
        if window.elapsed().as_millis() < 1000 { return; }
        let mut top: Vec<usize> = (0..self.by.len()).filter(|&i| self.by[i].0 != 0).collect();
        top.sort_by_key(|&i| core::cmp::Reverse(self.by[i].1));
        let top: Vec<String> = top.iter().take(3).map(|&i| format!("{}:{}/{}/{}", command_name(i as u64).trim_end_matches('\0'), self.by[i].0, self.by[i].1, self.by[i].2)).collect();
        log(&format!("[crossdress.vk.cost] calls={} vk_us={} top={} lends={} lend_pages={} lend_us={} copy_us={} show_us={} replaced={} may_skip={}", self.calls, self.us, top.join(","), self.lends, self.lend_pages, self.lend_us, COPY_US.swap(0, Relaxed), SHOW_US.swap(0, Relaxed), REPLACED.swap(0, Relaxed), unsafe { sexos_nvk_wsi_may_skip() } as u8));
        // On lines of their own: the log cuts a line at about 290 characters.
        let on = self.on.iter().enumerate().filter(|c| *c.1 != 0).map(|(id, n)| format!("{id}:{n}")).collect::<Vec<_>>().join("+");
        for part in self.cores.busy().chunks(16) { log(&format!("[crossdress.vk.cores] apic={on} cores={}", part.join("+"))); }
        let mut m = MemoryTrace::default();
        unsafe { sexos_nvk_memory_trace_take(&mut m); }
        log(&format!("[crossdress.vk.memory] washes={} wash_mib={} wash_us={} reused={} cleared_mib={} fresh={}", m.washes, m.wash_bytes >> 20, m.wash_ns / 1000, m.reused, m.cleared_bytes >> 20, m.fresh));
        *self = Cost { window: Some(std::time::Instant::now()), cores: Cores::start(), by: core::mem::take(&mut self.by), frame: self.frame, frame_calls: self.frame_calls, frame_us: self.frame_us, frame_worst: self.frame_worst, ..Cost::default() };
        self.by.iter_mut().for_each(|c| *c = (0, 0, 0));
    }
}

impl Host for Program {
    fn output(&mut self, _stream: u32, bytes: &[u8]) {
        for &b in bytes {
            match b {
                b'\n' => self.finish_line(),
                0x20..=0x7E if self.line.len() < 200 => self.line.push(b),
                _ => {}
            }
        }
    }
    fn now_ms(&mut self) -> u64 { sex_std::sex_pdx::get_ticks().saturating_sub(self.t0) }
    // The millisecond clock, made finer with the time since the first ask.
    fn now_100ns(&mut self) -> u64 {
        let ms = self.now_ms();
        let (base, since) = *self.fine.get_or_insert((ms, std::time::Instant::now()));
        let fine = base * 10_000 + since.elapsed().as_nanos() as u64 / 100;
        // Never apart from the millisecond clock by more than a few milliseconds.
        fine.clamp((ms * 10_000).saturating_sub(20_000), ms * 10_000 + 29_999)
    }
    // A message left in this program's inbox ends the kernel's wait at once, so the
    // window's messages are taken first: else every sleep returns early and the program
    // spins while the cell's threads wait.
    fn sleep(&mut self, ms: u32) {
        let window = unsafe { &mut *self.nvk.window };
        let frame_waits = unsafe { sexos_nvk_wsi_show_pending() } | show_held(window);
        take_window_events(window);
        // A frame the GPU still draws or Display has no page for is shown once it is done, not when the game wakes.
        let _ = sex_std::sex_pdx::sys_wait_self_ticks(if frame_waits { 1 } else { (ms as u64).clamp(1, 64) });
    }
    fn keep_going(&mut self) -> bool { SLICES.fetch_add(1, Relaxed); unsafe { sexos_nvk_wsi_show_pending(); show_held(&mut *self.nvk.window); } self.lend_error.is_none() && CLOSED.load(Relaxed) == 0 }
    // A Vulkan wait that is not over: the cell's other threads run, then it is asked again.
    fn callback_again(&mut self) -> Option<u32> { self.bridge.retry_ms.take() }
    fn callback_may_wait(&mut self, may: bool) { self.bridge.others_run = !may; }
    // The first long waits of the cell's threads, and one a second after those.
    fn long_wait(&mut self, w: sex_crossdress::threads::LongWait) {
        let now = sex_std::sex_pdx::get_ticks().saturating_sub(self.t0);
        self.waits.0 += 1;
        if self.waits.0 > 48 && now < self.waits.1 + 1000 { return; }
        self.waits.1 = now;
        log(&format!("[crossdress.vk.wait] n={} thread={:#x} kind={} object={} asked={} ms={} status={:#x} at_ms={}", self.waits.0, w.thread, ["delay", "alert", "objects"][w.kind.min(2) as usize], w.object, w.asked.map_or(-1, |a| a as i64), w.ms, w.status, now));
    }
    fn callback(&mut self, n: u32, args: [u64; 4], cell: &mut Cell) -> u64 {
        unsafe { sexos_nvk_wsi_show_pending(); }
        if n == WINDOW_CALLBACK {
            let window = unsafe { &mut *self.nvk.window };
            match args[0] {
                // Sound from the cell's WINMM: `args[2]` 16-bit stereo frames at `args[1]`,
                // `args[3]` frames a second. Returns how many the program's sound ring took.
                5 => {
                    const NO_RING: u32 = u32::MAX;
                    if self.sound.is_none() && self.sound_rate != NO_RING {
                        self.sound = sex_std::sex_app::sound::Sound::open();
                        log(&format!("[crossdress.vk.sound] ring={} rate={}", self.sound.is_some() as u8, args[3]));
                        if self.sound.is_none() { self.sound_rate = NO_RING; }
                    }
                    let Some(sound) = self.sound.as_mut() else {
                        // No ring: the frames are dropped at the pace they would play.
                        let now = sex_std::sex_pdx::get_ticks().saturating_sub(self.t0);
                        let due = (args[3] * now / 1000 + 2048).saturating_sub(self.sound_dropped);
                        let n = args[2].min(1024).min(due);
                        self.sound_dropped += n;
                        return n;
                    };
                    if self.sound_rate != args[3] as u32 { self.sound_rate = args[3] as u32; sound.set_rate(self.sound_rate); }
                    let n = (args[2] as usize).min(1024).min(sound.room());
                    let mut bytes = [0u8; 1024 * 4];
                    if n == 0 || cell.read_user(args[1], &mut bytes[..n * 4]).is_none() { return 0; }
                    let mut frames = [[0i16; 2]; 1024];
                    for (f, b) in frames[..n].iter_mut().zip(bytes.chunks_exact(4)) { *f = [i16::from_le_bytes([b[0], b[1]]), i16::from_le_bytes([b[2], b[3]])]; }
                    return sound.write(&frames[..n]) as u64;
                }
                // A window call the cell's user32 reports (the first ones only): name,
                // window, and four numbers (see `trace` in user32.c).
                6 => {
                    let mut name = [0u8; 32];
                    let len = (0..32).take_while(|&i| cell.read_user(args[1] + i as u64, &mut name[i..i + 1]).is_some() && name[i] != 0).count();
                    log(&format!("[crossdress.vk.win] {} hwnd={:#x} a={} b={} c={} d={:#x} at_ms={}", String::from_utf8_lossy(&name[..len]), args[2] >> 32, args[2] as u32 as i32,
                        (args[3] >> 48) as u16 as i16, (args[3] >> 32) as u16 as i16, args[3] as u32, sex_std::sex_pdx::get_ticks().saturating_sub(self.t0)));
                    return 0;
                }
                // The next input message.
                1 => {
                    HAS_MESSAGE_LOOP.store(1, Relaxed);
                    let cur_tid = ACTIVE_GUEST_TID.load(Relaxed);
                    if cur_tid != 0 { PENDING_TLS_PIN_TID.store(cur_tid, Relaxed); }
                    take_window_events(window);
                    let Some((message, wparam, lparam)) = INPUT.lock().ok().and_then(|mut q| q.pop_front()) else { return 0 };
                    let mut m = [0u8; 24];
                    m[0..4].copy_from_slice(&message.to_le_bytes());
                    m[8..16].copy_from_slice(&wparam.to_le_bytes());
                    m[16..24].copy_from_slice(&lparam.to_le_bytes());
                    return cell.write_user(args[1], &m).is_some() as u64;
                }
                // The display a full-screen program sees: this window's pixel area.
                3 => { let (w, h) = window.size(); return (w as u64) << 32 | ((h as u64) & 0xFFFF) << 16 | 60; }
                // A stub of the cell's own DLLs names itself, once per name: a call the
                // program made that nothing implements yet.
                4 => {
                    let mut name = [0u8; 96];
                    let len = (0..96).take_while(|&i| cell.read_user(args[1] + i as u64, &mut name[i..i + 1]).is_some() && name[i] != 0).count();
                    log(&format!("[crossdress.vk.stub] {}", String::from_utf8_lossy(&name[..len])));
                    return 0;
                }
                _ => return 0,
            }
        }
        if n != VULKAN_CALLBACK { return 0; }
        let n = VK_BEGUN.fetch_add(1, Relaxed);
        VK_LAST.store(args[0], Relaxed);
        let loud = n < LOGGED_CALLS || n % 1000 == 0;
        if loud { log(&format!("[crossdress.vk.call] n={n} {} slots={:#x}", command_name(args[0]), args[1])); }
        self.bridge.now_ms = sex_std::sex_pdx::get_ticks().saturating_sub(self.t0);
        let began = std::time::Instant::now();
        let r = self.dispatch_vulkan(cell, args[0], args[1], args[2], args[3]);
        self.give(cell);
        self.cost.add(args[0], began.elapsed().as_micros() as u64);
        // Why a program builds its swap chain anew: what the last acquire and present
        // answered, the size it asks for now, and the window's size.
        match command_name(args[0]) {
            "vkAcquireNextImageKHR\0" | "vkAcquireNextImage2KHR\0" if r != 0 && r != 2 => self.swap.0 = r,
            "vkQueuePresentKHR\0" if r != 0 => self.swap.1 = r,
            "vkCreateSwapchainKHR\0" => {
                self.swap.2 += 1;
                if self.swap.2 <= 12 {
                    // VkSwapchainCreateInfoKHR.imageExtent is at byte 44.
                    let mut slot = [0u8; 16];
                    let mut extent = [0u8; 8];
                    let read = cell.read_user(args[1], &mut slot).is_some() && cell.read_user(u64::from_le_bytes(slot[8..16].try_into().unwrap()) + 44, &mut extent).is_some();
                    let (w, h) = unsafe { (*self.nvk.window).size() };
                    log(&format!("[crossdress.vk.swapchain] n={} result={r:#x} asked={}x{} read={} window={w}x{h} last_acquire={:#x} last_present={:#x} at_ms={}",
                        self.swap.2, u32::from_le_bytes(extent[..4].try_into().unwrap()), u32::from_le_bytes(extent[4..].try_into().unwrap()), read as u8, self.swap.0, self.swap.1, self.bridge.now_ms));
                }
                self.swap.0 = 0;
                self.swap.1 = 0;
            }
            _ => {}
        }
        VK_DONE.fetch_add(1, Relaxed);
        if loud { log(&format!("[crossdress.vk.done] n={n} result={r:#x} lent={}", self.given)); }
        r
    }
}

fn lend_pages(machine: u64, host: u64, gpa: u64, pages: u64, access: u64) -> Result<(), u64> {
    let mut tries = 0;
    loop {
        match vm::lend(machine, host, gpa, pages as u32, access) {
            Ok(()) => return Ok(()),
            Err(vm::BUSY) if tries < 200 => { tries += 1; let _ = sex_std::sex_pdx::sys_wait_self_ticks(2); }
            Err(s) => return Err(s),
        }
    }
}

fn stop_line(stop: &Stop) -> (&'static str, u64) {
    match stop {
        Stop::Exited(code) => ("exited", *code as u64),
        Stop::Unhandled { code, .. } => ("unhandled_exception", *code as u64),
        Stop::Unimplemented { .. } => ("unimplemented_import", 0),
        Stop::CellFault { vector, .. } => ("cell_fault", *vector as u64),
        Stop::TripleFault { .. } => ("triple_fault", 0),
        Stop::Unexpected { reason, .. } => ("unexpected_exit", *reason as u64),
        Stop::Hypervisor(s) => ("hypervisor", *s),
        Stop::Host => ("host", 0),
        Stop::Deadlock => ("deadlock", 0),
        Stop::Returned(v) => ("returned", *v),
    }
}

/// Wine's Windows side for the cell, read from one folder: `ntdll.dll`, the DLLs for
/// `C:\windows\system32` (Wine's, DXVK's, the bridge's vulkan-1.dll and the cell's own
/// USER32, GDI32 and ADVAPI32), the NLS tables and `apisetschema.dll`.
struct WineFiles { ntdll: Vec<u8>, system32: Vec<(String, Vec<u8>)>, nls: Vec<(String, Vec<u8>)>, apiset: Option<Vec<u8>> }

fn read_wine(dir: &str) -> Result<WineFiles, String> {
    let mut w = WineFiles { ntdll: Vec::new(), system32: Vec::new(), nls: Vec::new(), apiset: None };
    // The folder's listing, or (where a folder cannot be listed) the names bundle_win.sh puts there.
    let names: Vec<String> = match std::fs::read_dir(dir) {
        Ok(entries) => entries.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect(),
        // No listing: the list bundle_win.sh wrote into the folder, else the names of
        // the first bundle.
        Err(_) => match std::fs::read_to_string(format!("{dir}/files.txt")) {
            Ok(list) => list.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect(),
            Err(_) => BUNDLE.iter().map(|n| n.to_string()).filter(|n| std::fs::metadata(format!("{dir}/{n}")).is_ok()).collect(),
        },
    };
    for file in names {
        let name = file.to_ascii_lowercase();
        if !(name.ends_with(".dll") || name.ends_with(".nls")) { continue; }
        let bytes = std::fs::read(format!("{dir}/{file}")).map_err(|e| format!("cannot read {name}: {e}"))?;
        match name.as_str() {
            "ntdll.dll" => w.ntdll = bytes,
            "apisetschema.dll" => w.apiset = Some(bytes),
            n if n.ends_with(".nls") => w.nls.push((name, bytes)),
            _ => w.system32.push((name, bytes)),
        }
    }
    if w.ntdll.is_empty() { return Err(format!("no ntdll.dll in {dir}")); }
    log(&format!("[crossdress.vk.wine] dir={dir} dlls={} nls={} apiset={}", w.system32.len() + 1, w.nls.len(), w.apiset.is_some() as u8));
    Ok(w)
}

/// A game's folder on this machine and where the Windows program sees it.
struct Game { host: String, windows: String, files: Vec<(String, Vec<u8>)> }
/// Most bytes of game files held in memory (the whole folder is read before the start).
const GAME_BYTES_MAX: u64 = 3 << 30;

/// Reads every file under `dir` (paths relative to it, with `\`).
fn read_game(dir: &str) -> Result<Game, String> {
    let host = dir.trim_end_matches('/').to_string();
    let name = host.rsplit('/').next().filter(|n| !n.is_empty()).unwrap_or("game").to_string();
    let mut game = Game { host: host.clone(), windows: format!("C:\\games\\{name}"), files: Vec::new() };
    let (mut pending, mut bytes) = (vec![String::new()], 0u64);
    while let Some(rel) = pending.pop() {
        let here = if rel.is_empty() { host.clone() } else { format!("{host}/{rel}") };
        for entry in std::fs::read_dir(&here).map_err(|e| format!("cannot list {here}: {e}"))? {
            let entry = entry.map_err(|e| format!("cannot list {here}: {e}"))?;
            let file = entry.file_name().to_string_lossy().into_owned();
            let rel_file = if rel.is_empty() { file.clone() } else { format!("{rel}/{file}") };
            let meta = entry.metadata().map_err(|e| format!("cannot look at {rel_file}: {e}"))?;
            if meta.is_dir() { pending.push(rel_file); continue; }
            bytes += meta.len();
            if bytes > GAME_BYTES_MAX { return Err(format!("the game folder holds more than {} MiB", GAME_BYTES_MAX >> 20)); }
            let data = std::fs::read(format!("{host}/{rel_file}")).map_err(|e| format!("cannot read {rel_file}: {e}"))?;
            game.files.push((rel_file.replace('/', "\\"), data));
        }
    }
    log(&format!("[crossdress.vk.game] folder={host} as={} files={} mib={}", game.windows, game.files.len(), bytes >> 20));
    Ok(game)
}

/// Writes back what the program created or changed in its folder, and removes what it deleted.
fn save_game(game: &Game, nt: &sex_crossdress::nt::NtState) {
    let prefix = format!("{}\\", sex_crossdress::nt::normalize(&game.windows));
    let host_path = |windows: &str| windows.strip_prefix(&prefix).map(|rel| format!("{}/{}", game.host, rel.replace('\\', "/")));
    let (mut saved, mut failed, mut deleted) = (0, 0, 0);
    for &f in &nt.changed {
        let Some(path) = host_path(&nt.files[f].0) else { continue };
        if let Some((dir, _)) = path.rsplit_once('/') { let _ = std::fs::create_dir_all(dir); }
        match std::fs::write(&path, &nt.files[f].1) { Ok(()) => saved += 1, Err(e) => { failed += 1; log(&format!("[crossdress.vk.error] cannot write {path}: {e}")); } }
    }
    for d in &nt.deleted {
        if let Some(path) = host_path(d) { if std::fs::remove_file(&path).is_ok() { deleted += 1; } }
    }
    log(&format!("[crossdress.vk.saved] files={saved} failed={failed} deleted={deleted}"));
}

/// `args`: the program's command line after its name; `env`: more environment variables.
fn run(exe: &[u8], exe_name: &str, wine: Option<&WineFiles>, game: Option<&Game>, args: &str, env: &[(&str, &str)], winver: Option<&str>, cell_mib: usize, smp_cfg: smp_sched::SmpConfig, window: *mut Window) -> Result<bool, String> {
    stage(1);
    let ram = Ram::new(cell_mib << 20).ok_or("no memory for the cell")?;
    let mut proc = match wine {
        None => WinProcess::load(ram, exe).map_err(|_| "not a 64-bit Windows program this cell can load")?,
        Some(w) => {
            let system32: Vec<(&str, &[u8])> = w.system32.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
            let nls: Vec<(&str, &[u8])> = w.nls.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
            let path = match game { Some(g) => format!("{}\\{exe_name}", g.windows), None => format!("C:\\games\\{exe_name}") };
            let setup = sex_crossdress::wine::WineSetup { ntdll: &w.ntdll, exe, exe_path: &path, system32: &system32, nls: &nls, apiset: w.apiset.as_deref(), args, env };
            sex_crossdress::wine::load(ram, &setup).map_err(|e| format!("Wine's loader setup failed: {e:?}"))?
        }
    };
    // The Windows version the program is told (Wine's names: win7, win81, win10; Wine's
    // own default is win10). It is Wine's setting `HKCU\\Software\\Wine`, `Version`.
    if let Some(v) = winver { proc.nt.registry.push(("hkcu\\software\\wine".into(), "version".into(), v.into())); }
    if let Some(g) = game {
        for (rel, data) in &g.files { proc.nt.add_file(&format!("{}\\{rel}", g.windows), data.clone()); }
    }
    log(&format!("[crossdress.vk.loaded] base={:#x} entry={:#x} imports={} cell_mib={cell_mib}", proc.base, proc.entry, proc.imports.len()));
    match vm::info() {
        Ok((true, _)) => {}
        Ok((false, reason)) => { log(&format!("[crossdress.vk.refused] status={} reason={reason}", vm::UNAVAILABLE)); return Err("this machine cannot run cells".into()); }
        Err(s) => return Err(format!("vm info status={s}")),
    }
    stage(2);
    let machine = vm::create().map_err(|s| format!("vm create status={s}"))?;
    let mut p = Program { machine, bridge: { let mut b = Bridge::new(); b.poll_waits = wine.is_some(); b }, bind_cache: if NO_BIND_CACHE.load(Relaxed) { bind_cache::BindCache::from_env_val(Some("0")) } else { bind_cache::BindCache::from_env() }, nvk: Nvk { window, surfaces: 0 }, line: Vec::new(), given: 0, given_to: 0, waits: (0, 0), fine: None, cost: Cost::default(), swap: (0, 0, 0), lend_error: None, sound: None, sound_rate: 0, sound_dropped: 0, t0: sex_std::sex_pdx::get_ticks() };
    let mut smp_summary: Option<smp_sched::SmpStats> = None;
    let result = (|| {
        stage(3);
        let pages = proc.cell.ram.len() / memory::PAGE;
        for (first, n) in memory::loans(pages, LOAN_PAGES) {
            lend_pages(machine, proc.cell.ram.host_address() + first * memory::PAGE, first * memory::PAGE, n, vm::READ | vm::WRITE | vm::EXEC).map_err(|s| format!("lend status={s}"))?;
        }
        stage(4);
        let sched = smp_sched::SmpScheduler::new(smp_cfg);
        let prov = sched.provision_vcpus(|| vm::vcpu_create(machine)).map_err(|s| format!("vcpu status={s}"))?;
        let main_pin = sched.config().main_pin();
        let initial_idx = sched.register_thread(sex_crossdress::process::THREAD_ID, sex_crossdress::process::TEB_VA, main_pin).unwrap_or(0);
        let cpu = prov.vcpu_ids[initial_idx];
        vm::set_state(machine, cpu, &proc.initial_state()).map_err(|s| format!("set_regs status={s}"))?;
        let vcpus: Vec<KernelVcpu> = prov.vcpu_ids.iter().map(|&id| KernelVcpu::new(machine, id)).collect();
        let mut router = SmpVcpuRouter::new(vcpus, sched, initial_idx, sex_crossdress::process::THREAD_ID, sex_crossdress::process::TEB_VA);
        if smp_cfg.enabled || prov.active > 1 {
            log(&format!("[crossdress.vk.smp] requested={} active={} fallback={} err={:?}",
                prov.requested, prov.active, prov.cooperative_fallback as u8, prov.last_error));
        }
        log(&format!("[crossdress.vk.run] vm={machine} cpu={cpu} vcpus={} pages={pages} wine={}", prov.active, wine.is_some() as u8));
        stage(5);
        // With Wine in the cell its own loader starts the program (and loads DXVK).
        let stop = if wine.is_some() { sex_crossdress::wine::run(&mut proc, &mut router, &mut p) } else { proc.run(&mut router, &mut p) };
        if let Stop::Unexpected { reason, rip } = &stop {
            let e = router.last_exit();
            log(&format!("[crossdress.vk.exit] reason={reason:#x} rip={rip:#x} len={} qualification={:#x} port={:#x} io_size={} io_flags={:#x} rax={:#x} rcx={:#x} rdx={:#x} rsp={:#x} info={:#x} interruption={:#x} linear={:#x}",
                e.instruction_len, e.qualification, e.port, e.io_size, e.io_flags, e.regs.rax, e.regs.rcx, e.regs.rdx, e.regs.rsp, e.instruction_info, e.interruption_info, e.guest_linear));
        }
        let _ = router.sched.unregister_thread(sex_crossdress::process::THREAD_ID);
        smp_summary = Some(router.sched.stats());
        Ok::<Stop, String>(stop)
    })();
    // The VM goes before the bridge: its loans of driver memory end with it.
    STAGE.store(6, Relaxed);
    let destroyed = vm::destroy(machine);
    let stop = result?;
    if !p.line.is_empty() { p.finish_line(); }
    let (why, code) = stop_line(&stop);
    let (c, v) = (proc.counters, p.bridge.counters);
    let bc = p.bind_cache.stats();
    log(&format!("[crossdress.vk.bindcache] enabled={} lookups={} hits={} misses={} elided_batched={} invalidations={} evictions={} dirty_flushes={} dirty_coalesced={} epoch={} pending={}",
        p.bind_cache.is_enabled() as u8, bc.lookups, bc.hits, bc.misses, bc.elided_batched, bc.invalidations, bc.evictions, bc.dirty_flushes, bc.dirty_coalesced, p.bind_cache.epoch(), p.bind_cache.pending_dirty_len()));
    p.bind_cache.invalidate_all();
    if let Some(s) = smp_summary {
        if s.enabled || s.active_vcpus > 1 {
            log(&format!("[crossdress.vk.smp.stop] requested={} active={} fallback={} slices={} parks={} wakes={} migrations={} loads={:?}",
                s.requested_vcpus, s.active_vcpus, s.cooperative_fallback as u8, s.total_slices, s.total_parks, s.total_wakes, s.migrations, s.per_vcpu_loads));
        }
    }
    log(&format!("[crossdress.vk.stop] reason={why} code={code:#x} exits={} calls={} syscalls={} threads={} switches={} vk_calls={} refused={} copied={} nulled={} lent={} frames={} ms={}",
        c.exits, c.calls, c.syscalls, proc.threads.len(), c.switches, v.calls, v.refused, v.copied, v.nulled, p.given, FRAMES.load(Relaxed), sex_std::sex_pdx::get_ticks().saturating_sub(p.t0)));
    if let Some(g) = game { save_game(g, &proc.nt); }
    if let Stop::Unimplemented { dll, name } = &stop { log(&format!("[crossdress.vk.unimplemented] {dll}!{name}")); }
    if let Stop::Unhandled { code, address } = &stop { log(&format!("[crossdress.vk.unhandled] code={code:#x} address={address:#x}")); }
    destroyed.map_err(|s| format!("vm destroy status={s}"))?;
    Ok(matches!(stop, Stop::Exited(0)))
}

fn abort_exit(code: i32) -> ! {
    let last = VK_LAST.load(Relaxed);
    let here = main as usize;
    let sp: usize;
    unsafe { core::arch::asm!("mov {}, rsp", out(reg) sp, options(nomem, nostack)) };
    let mut callers = String::new();
    let mut found = 0;
    for i in 0..1024 {
        // SAFETY: the words above the stack pointer of a thread deep in a Vulkan call.
        let w = unsafe { ((sp + i * 8) as *const usize).read_volatile() };
        if w.abs_diff(here) < 48 << 20 && w != here {
            callers.push_str(&format!(" {:+#x}", w as i64 - here as i64));
            found += 1;
            if found == 40 { break; }
        }
    }
    log(&format!("[crossdress.vk.abort] code={code} last={} callers(main{:+#x})={callers}",
        if last == u64::MAX { "none" } else { command_name(last) }, 0));
    std::process::exit(code)
}

fn main() {
    let mut path: Option<String> = None;
    let mut cell_mib = 0;
    let mut wine_dir: Option<String> = None;
    let mut game_dir: Option<String> = None;
    let (mut env_list, mut args): (Vec<String>, String) = (Vec::new(), String::new());
    let mut winver: Option<String> = None;
    let mut cli_smp = false;
    let mut cli_vcpus: Option<usize> = None;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--mib" => cell_mib = it.next().and_then(|v| v.parse().ok()).filter(|m| (16..=4096).contains(m)).unwrap_or(0),
            // The folder with Wine's DLLs: the program starts through Wine's loader.
            "--wine" => wine_dir = it.next(),
            // The game's folder: the program sees it as C:\games\<name> and its saves are written back.
            "--game" => game_dir = it.next(),
            // An environment variable for the Windows program: --env NAME=value.
            "--env" => if let Some(v) = it.next() { env_list.push(v); },
            "--winver" => winver = it.next(),
            "--present-wait" => PRESENT_WAITS.store(true, Relaxed),
            "--display-wait" => DISPLAY_WAITS.store(true, Relaxed),
            "--no-bind-cache" => NO_BIND_CACHE.store(true, Relaxed),
            "--smp" => cli_smp = true,
            "--vcpus" => cli_vcpus = it.next().and_then(|v| v.parse().ok()),
            // The first plain word is the program, the rest are its own arguments.
            _ if path.is_some() => { if !args.is_empty() { args.push(' '); } args.push_str(&a); }
            _ => path = Some(a),
        }
    }
    let smp_cfg = smp_sched::SmpConfig::from_env().with_cli(cli_smp, cli_vcpus);
    // A game gets more than a small Windows program (DevilutionX needs about 1 GiB).
    if cell_mib == 0 { cell_mib = if game_dir.is_some() { GAME_CELL_MIB } else if wine_dir.is_some() { WINE_CELL_MIB } else { DEFAULT_CELL_MIB }; }
    sex_std::name_window(b"Crossdress");
    log(&format!("[crossdress.vk.start] program={} wine={} nvk={} present_waits={} display_waits={}", path.as_deref().unwrap_or("built-in vk_triangle.exe"), wine_dir.as_deref().unwrap_or("no"), cfg!(feature = "nvk") as u8, PRESENT_WAITS.load(Relaxed) as u8, DISPLAY_WAITS.load(Relaxed) as u8));
    // C code under the bridge (Mesa) that calls abort(): say during which command, and
    // which return addresses are on the stack (as offsets from `main`, for a symbol table).
    sex_libc::set_exit(abort_exit);
    std::panic::set_hook(Box::new(|info| log(&format!("[crossdress.vk.error] panic {info}"))));
    // A watch thread: a run that hangs still says where it is.
    let _ = std::thread::Builder::new().name("crossdress-watch".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        let last = VK_LAST.load(Relaxed);
        log(&format!("[crossdress.vk.alive] stage={} slices={} vk_begun={} vk_done={} last={} frames={}",
            STAGES[STAGE.load(Relaxed) as usize], SLICES.load(Relaxed), VK_BEGUN.load(Relaxed), VK_DONE.load(Relaxed),
            if last == u64::MAX { "none" } else { command_name(last) }, FRAMES.load(Relaxed)));
    });
    if cfg!(not(feature = "nvk")) {
        log("[crossdress.vk.error] this build has no Vulkan driver (build with --features nvk)");
        println!("Crossdress: this build has no Vulkan driver linked in.");
        std::process::exit(2);
    }
    #[cfg(feature = "nvk")]
    {
        // What a Vulkan loader does first: agree the ICD interface version.
        let mut v: u32 = 5;
        let r = unsafe { vk_icdNegotiateLoaderICDInterfaceVersion(&mut v) };
        log(&format!("[crossdress.vk.nvk] icd interface v{v} result={r}"));
    }
    let file;
    let exe: &[u8] = match &path {
        Some(p) => match std::fs::read(p) {
            Ok(f) => { file = f; &file }
            Err(e) => { log(&format!("[crossdress.vk.error] cannot read {p}: {e}")); std::process::exit(2); }
        },
        None => TRIANGLE,
    };
    if exe.is_empty() {
        log("[crossdress.vk.error] no program given and none built in");
        std::process::exit(2);
    }
    let wine = match wine_dir.as_deref().map(read_wine) {
        None => None,
        Some(Ok(w)) => Some(w),
        Some(Err(e)) => { log(&format!("[crossdress.vk.error] {e}")); std::process::exit(2); }
    };
    let game = match game_dir.as_deref().map(read_game) {
        None => None,
        Some(Ok(g)) => Some(g),
        Some(Err(e)) => { log(&format!("[crossdress.vk.error] {e}")); std::process::exit(2); }
    };
    // The program's name as Windows sees it: its path inside the game folder, or its file name.
    let exe_name = match (&path, &game) {
        (Some(p), Some(g)) if p.starts_with(&format!("{}/", g.host)) => p[g.host.len() + 1..].replace('/', "\\"),
        (Some(p), _) => p.rsplit(['/', '\\']).next().unwrap_or("program.exe").to_string(),
        (None, _) => "vk_triangle.exe".to_string(),
    };
    let window: *mut Window = sex_std::window();
    let env: Vec<(&str, &str)> = env_list.iter().filter_map(|v| v.split_once('=')).collect();
    match run(exe, &exe_name, wine.as_ref(), game.as_ref(), &args, &env, winver.as_deref(), cell_mib, smp_cfg, window) {
        Ok(true) => std::process::exit(0),
        Ok(false) => std::process::exit(1),
        Err(e) => { log(&format!("[crossdress.vk.error] {e}")); std::process::exit(2); }
    }
}
