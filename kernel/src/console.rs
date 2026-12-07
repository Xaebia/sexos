// SPDX-License-Identifier: GPL-3.0-only
//! The machine's own screen. Until Display has the framebuffer, every line the kernel
//! logs is drawn there as it is written, so a PC with no serial port still shows how far
//! a start got. Everything logged also goes to a ring in memory, which the stop screen
//! shows when the kernel cannot go on: that screen takes the framebuffer back from
//! whoever holds it.
//!
//! Nothing here allocates or takes a lock it cannot do without: a stop may come from
//! inside the allocator or from a core that held a lock when it faulted.

use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

use sex_kernel_rules::console_screen::{Fb, HeadBuf, LogRing, Screen, per_key};
pub use sex_kernel_rules::console_screen::Text;

// ── The log ring ───────────────────────────────────────────────────────────────

const LOG_BYTES: usize = sex_pdx::crash_log::LOG_TAIL_BYTES;
static LOG: Mutex<LogRing<LOG_BYTES>> = Mutex::new(LogRing::new());

/// The first HEAD_BYTES logged, kept whole: the start is where a PC with no serial port
/// says what hardware it found (devices, disks, Wi-Fi), and the ring above has long
/// moved past it by the time anyone asks. Spindle's `hw` reads it.
const HEAD_BYTES: usize = 512 * 1024;
static HEAD: Mutex<HeadBuf<HEAD_BYTES>> = Mutex::new(HeadBuf::new());

/// Copies the boot log's head from `offset` into `out`: (bytes copied, head length so far).
pub fn log_head(offset: usize, out: &mut [u8]) -> (usize, usize) {
    match HEAD.try_lock() {
        Some(h) => h.read(offset, out),
        None => (0, 0),
    }
}

/// The log from absolute position `at` (bytes logged since boot): (bytes copied, bytes
/// logged so far). Only the newest `LOG_BYTES` are still held; older positions copy
/// nothing. A busy log copies nothing too: the caller asks again.
pub fn log_at(at: usize, out: &mut [u8]) -> (usize, usize) {
    match LOG.try_lock() {
        Some(l) => l.read_at(at, out),
        None => (0, 0),
    }
}

// ── The boot screen ────────────────────────────────────────────────────────────

const BAR_BG: u32 = sex_pdx::brand::CHARCOAL;

static SCREEN: Mutex<Screen> = Mutex::new(Screen::new());
/// True while the kernel draws its log on the framebuffer.
static SHOWING: AtomicBool = AtomicBool::new(false);
/// Set once, by the first core to stop the machine.
static STOPPING: AtomicBool = AtomicBool::new(false);

/// Takes the framebuffer Limine gave the kernel and starts drawing the log on it.
pub fn init(fb: &limine::framebuffer::Framebuffer) {
    if fb.bpp != 32 || fb.address().is_null() || fb.width == 0 || fb.height == 0 {
        return;
    }
    let f = Fb {
        addr: fb.address() as u64,
        width: fb.width as u32,
        height: fb.height as u32,
        pitch: fb.pitch as u32,
        shift: [fb.red_mask_shift, fb.green_mask_shift, fb.blue_mask_shift],
    };
    let ok = SCREEN.lock().init(
        f,
        BAR_BG,
        sex_pdx::brand::DESIGN_W,
        sex_pdx::brand::DESIGN_H,
        |mark_x, mark_y, mark_w, fb| {
            sex_pdx::brand::draw(
                mark_w,
                sex_pdx::brand::Tone::Rich,
                |_, _| BAR_BG,
                |x, y, c| fb.fill(mark_x + x, mark_y + y, 1, 1, c & 0x00ff_ffff),
            );
        },
    );
    if ok {
        SHOWING.store(true, Ordering::Release);
    }
}

/// Pins a note under the title bar, above the scrolling log: what stopped last time.
pub fn pin_note(lines: &[&[u8]]) {
    if !SHOWING.load(Ordering::Acquire) {
        return;
    }
    SCREEN.lock().pin_note(lines);
}

/// Display has the framebuffer from here on; the log keeps going to memory only.
pub fn release() {
    SHOWING.store(false, Ordering::Release);
}

pub fn showing() -> bool {
    SHOWING.load(Ordering::Acquire)
}

/// Core 0's timer: text written just before a quiet spell (or a hang) still reaches
/// the screen.
pub fn tick() {
    if !SHOWING.load(Ordering::Acquire) {
        return;
    }
    if let Some(mut s) = SCREEN.try_lock() {
        s.draw_due(rdtsc);
    }
}

fn keep(bytes: &[u8]) {
    if let Some(mut log) = LOG.try_lock() {
        log.push(bytes);
    }
    if let Some(mut head) = HEAD.try_lock() {
        head.push(bytes);
    }
}

/// Every logged byte comes through here, from `serial::_print` and serial records.
pub fn write(bytes: &[u8]) {
    if STOPPING.load(Ordering::Relaxed) {
        return;
    }
    if !per_key(bytes) {
        keep(bytes);
    }
    if SHOWING.load(Ordering::Acquire) {
        if let Some(mut s) = SCREEN.try_lock() {
            s.write_bytes(bytes, rdtsc);
        }
    }
}

// ── Stopping ───────────────────────────────────────────────────────────────────

pub fn stopping() -> bool {
    STOPPING.load(Ordering::Acquire)
}

/// The machine cannot go on. Halt every other core, write the reason to serial, keep a
/// record for the next start, draw the stop screen, and restart after a countdown or a
/// key. Never returns; a second stop while this one runs just halts.
pub fn stop(what: fmt::Arguments) -> ! {
    x86_64::instructions::interrupts::disable();
    if STOPPING.swap(true, Ordering::AcqRel) {
        loop {
            x86_64::instructions::hlt();
        }
    }
    // Other cores halt in their NMI handler, so nothing draws over this screen and no
    // lock this core needs is held by a core that is still running.
    crate::apic::stop_others();
    // The framebuffer is Display's page, under Display's key; the stop screen writes it
    // as the kernel. Every key is open from here on.
    unsafe { crate::pku::wrpkru(0) };
    let mut message: Text<1024> = Text::new();
    let _ = message.write_fmt(what);
    crate::serial::write_stopped(b"KERNEL PANIC: ");
    crate::serial::write_stopped(message.as_bytes());
    crate::serial::write_stopped(b"\n");
    let core = crate::core_local::CoreLocal::try_get().map(|c| c.core_id).unwrap_or(0);
    let pd = crate::core_local::CoreLocal::try_get().map(|c| c.current_pd()).unwrap_or(0);
    // A lock held by a halted core will never be let go.
    unsafe {
        LOG.force_unlock();
        SCREEN.force_unlock();
    }
    let tail: [u8; crate::crash_log::TAIL_BYTES] = LOG.lock().tail_padded();
    crate::crash_log::kernel_stop(message.as_bytes(), core, pd, &tail);
    let restart_in = crate::crash_log::stop_restart_seconds();
    draw_stop(message.as_bytes(), core, pd, restart_in);
    countdown(restart_in);
    crate::serial::write_stopped(b"[console.stop.restart]\n");
    restart();
}

fn draw_stop(message: &[u8], core: u32, pd: u32, restart_in: u32) {
    SHOWING.store(false, Ordering::Release);
    let mut where_: Text<128> = Text::new();
    let _ = write!(where_, "core {}, domain {} ({})", core, pd, sex_pdx::crash_log::domain_name(pd));
    let mut tail = [0u8; 8192];
    let n = LOG.lock().copy_tail(&mut tail);
    SCREEN.lock().draw_stop(message, where_.as_bytes(), &tail[..n], BAR_BG, restart_in);
}

fn footer(seconds: u32) {
    SCREEN.lock().draw_footer(seconds, BAR_BG);
}

/// Waits `seconds`, redrawing the footer each second; a key on a PS/2 port (or the
/// firmware's USB keyboard emulation of one) ends the wait.
fn countdown(seconds: u32) {
    use x86_64::instructions::port::Port;
    let mut status: Port<u8> = Port::new(0x64);
    let mut data: Port<u8> = Port::new(0x60);
    // Drop whatever key bytes were already waiting.
    for _ in 0..32 {
        if unsafe { status.read() } & 1 == 0 {
            break;
        }
        let _ = unsafe { data.read() };
    }
    for left in (0..seconds).rev() {
        for _ in 0..100 {
            wait_10ms();
            if unsafe { status.read() } & 1 != 0 {
                let byte = unsafe { data.read() };
                // A key press, not a release (bit 7) or a controller reply.
                if byte & 0x80 == 0 && byte != 0xfa && byte != 0 {
                    return;
                }
            }
        }
        footer(left);
    }
}

static TSC_PER_10MS: AtomicU64 = AtomicU64::new(0);
fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// 10 ms by the TSC at the rate CPUID reports, else by the PIT measured once against
/// the TSC; with neither, a guess of 2 GHz.
fn wait_10ms() {
    let mut per = TSC_PER_10MS.load(Ordering::Relaxed);
    if per == 0 {
        if let Some(hz) = crate::apic::cpu_clocks().tsc_hz {
            TSC_PER_10MS.store(hz / 100, Ordering::Relaxed);
            return wait_10ms();
        }
        let start = rdtsc();
        per = if pit_10ms() { (rdtsc() - start).max(1) } else { 20_000_000 };
        TSC_PER_10MS.store(per, Ordering::Relaxed);
        return;
    }
    let start = rdtsc();
    while rdtsc().wrapping_sub(start) < per {
        core::hint::spin_loop();
    }
}

fn pit_10ms() -> bool {
    use x86_64::instructions::port::Port;
    let mut cmd: Port<u8> = Port::new(0x43);
    let mut ch2: Port<u8> = Port::new(0x42);
    let mut gate: Port<u8> = Port::new(0x61);
    let count: u16 = 11932;
    unsafe {
        let g = gate.read();
        gate.write((g & !0x02) | 0x01);
        cmd.write(0xB0);
        ch2.write((count & 0xff) as u8);
        ch2.write((count >> 8) as u8);
        for _ in 0..50_000_000u64 {
            if gate.read() & 0x20 != 0 {
                return true;
            }
            core::hint::spin_loop();
        }
    }
    false
}

/// Holds the boot screen still so a person can read it.
pub fn pause_seconds(seconds: u32) {
    for _ in 0..seconds * 100 {
        wait_10ms();
    }
}

/// Restarts the machine: the keyboard controller's reset line, then the chipset's reset
/// register, then a triple fault.
pub fn restart() -> ! {
    use x86_64::instructions::port::Port;
    unsafe {
        let mut kbc: Port<u8> = Port::new(0x64);
        for _ in 0..1000 {
            if kbc.read() & 2 == 0 {
                break;
            }
        }
        kbc.write(0xFE);
        for _ in 0..20 {
            wait_10ms();
        }
        let mut cf9: Port<u8> = Port::new(0xCF9);
        cf9.write(0x02);
        cf9.write(0x06);
        for _ in 0..20 {
            wait_10ms();
        }
        // No IDT: the next exception cannot be delivered, and the CPU resets.
        let empty = x86_64::structures::DescriptorTablePointer {
            limit: 0,
            base: x86_64::VirtAddr::new(0),
        };
        x86_64::instructions::tables::lidt(&empty);
        core::arch::asm!("int3");
    }
    loop {
        x86_64::instructions::hlt();
    }
}
