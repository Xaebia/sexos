use x86_64::instructions::port::Port;
use core::sync::atomic::{AtomicBool, Ordering};

/// True if i8042 PS/2 controller probed successfully and keyboard was initialized.
static KEYBOARD_READY: AtomicBool = AtomicBool::new(false);

/// Probe i8042 controller at port 0x64 before attempting init.
/// Reads status port; 0xFF on absent hardware indicates no controller.
fn probe_i8042() -> bool {
    let mut status: Port<u8> = unsafe { Port::new(0x64) };
    let s = unsafe { status.read() };
    if s == 0xFF {
        return false;
    }
    true
}

/// Status bits of port 0x64.
const OUTPUT_FULL: u8 = 1 << 0;
const INPUT_FULL: u8 = 1 << 1;
const AUX_DATA: u8 = 1 << 5;
/// Spins while waiting on the controller: real embedded controllers (laptop keyboards)
/// take tens of microseconds per byte, where QEMU's answer is instant.
const SPINS: u32 = 200_000;

fn status() -> u8 { unsafe { Port::<u8>::new(0x64).read() } }

/// Waits until the controller can take a byte.
fn wait_write() -> bool {
    for _ in 0..SPINS { if status() & INPUT_FULL == 0 { return true; } core::hint::spin_loop(); }
    false
}
/// Waits for a byte from the controller.
fn wait_read() -> Option<u8> {
    for _ in 0..SPINS {
        if status() & OUTPUT_FULL != 0 { return Some(unsafe { Port::<u8>::new(0x60).read() }); }
        core::hint::spin_loop();
    }
    None
}
/// Drops whatever the firmware left in the output buffer: a byte left there keeps the
/// IRQ1 line high, so no later key makes an edge and the keyboard looks dead.
fn flush() -> u32 {
    let mut n = 0;
    while status() & OUTPUT_FULL != 0 && n < 64 { unsafe { Port::<u8>::new(0x60).read(); } n += 1; }
    n
}
fn command(byte: u8) -> bool {
    if !wait_write() { return false; }
    unsafe { Port::<u8>::new(0x64).write(byte); }
    true
}
fn data(byte: u8) -> bool {
    if !wait_write() { return false; }
    unsafe { Port::<u8>::new(0x60).write(byte); }
    true
}

/// IRQ1 is routed before this runs, and its handler drains port 0x60 while the keyboard
/// is not ready: with interrupts on, it would take the controller's answers (the
/// configuration byte, the ACK) and init would time out. Run with interrupts off.
pub fn init() {
    x86_64::instructions::interrupts::without_interrupts(init_locked)
}

fn init_locked() {
    if !probe_i8042() {
        crate::serial_println!("[kernel.ps2] present=0 reason=status_ff");
        return;
    }
    let flushed = flush();
    // Read the configuration byte, waiting for the answer.
    let config = if command(0x20) { wait_read() } else { None };
    let Some(mut config) = config.filter(|c| *c != 0xFF) else {
        crate::serial_println!("[kernel.ps2] present=0 reason=no_config flushed={}", flushed);
        return;
    };
    let before = config;
    // Enable IRQ1 (bit 0) and translation (bit 6); clear "keyboard disabled" (bit 4).
    config |= 0x41;
    config &= !0x10;
    let wrote = command(0x60) && data(config);
    let enabled = command(0xAE);
    // Enable scanning and take its ACK (0xFA) here rather than leaving it to IRQ1.
    let ack = if data(0xF4) { wait_read() } else { None };
    let late = flush();
    crate::serial_println!(
        "[kernel.ps2] present=1 config={:#04x}->{:#04x} wrote={} enabled={} ack={:#04x} flushed={} late={}",
        before, config, wrote as u8, enabled as u8, ack.unwrap_or(0), flushed, late);
    KEYBOARD_READY.store(true, Ordering::Release);
}

/// Re-initializes the i8042 PS/2 keyboard after S3 / s2idle resume if present at boot.
pub fn resume() {
    if !KEYBOARD_READY.load(Ordering::Acquire) { return; }
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _port = PORT.lock();
        if !probe_i8042() { return; }
        let flushed = flush();
        if let Some(mut cfg) = command(0x20).then(wait_read).flatten().filter(|c| *c != 0xFF) {
            cfg = (cfg | 0x41) & !0x10;
            let _ = command(0x60) && data(cfg);
        }
        let _ = command(0xAE);
        if data(0xF4) { let _ = wait_read(); }
        let late = flush();
        PENDING_SINCE.store(0, Ordering::Relaxed);
        crate::serial_println!("[kernel.ps2.resume] flushed={} late={}", flushed, late);
    });
}

/// A key byte the controller holds that no IRQ1 brought (the edge was lost, or IRQ1 is
/// not routed on this machine). The input ring's reader calls this when the ring is
/// empty, so a keyboard whose interrupt never arrives still types, at the reader's pace.
/// A byte is taken only once it has waited `STUCK_TICKS` with no IRQ1 taking it: where
/// IRQ1 works it always wins. The byte goes into the ring through `queue`, under the
/// same lock as IRQ1's read: IRQ1 lands on another core, and a byte this path handed
/// back directly could overtake the one IRQ1 had just read and not yet queued (a
/// release behind the next press of the same key: Shell drops that press as a repeat).
pub fn take_pending(queue: impl FnOnce(u8) -> bool) {
    if !KEYBOARD_READY.load(Ordering::Acquire) { return; }
    let port = PORT.lock();
    let s = status();
    if s == 0xFF || s & OUTPUT_FULL == 0 || s & AUX_DATA != 0 {
        PENDING_SINCE.store(0, Ordering::Relaxed);
        return;
    }
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed).max(1);
    let since = PENDING_SINCE.load(Ordering::Relaxed);
    if since == 0 { PENDING_SINCE.store(now, Ordering::Relaxed); return; }
    if now.saturating_sub(since) < STUCK_TICKS { return; }
    PENDING_SINCE.store(0, Ordering::Relaxed);
    let queued = queue(unsafe { Port::<u8>::new(0x60).read() });
    drop(port);
    let n = POLLED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() { crate::serial_println!("[kernel.ps2.polled] n={} queued={}", n, queued as u8); }
}
/// Port 0x60 and the input ring's tail, taken together (see `take_pending`).
static PORT: spin::Mutex<()> = spin::Mutex::new(());
static POLLED: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// When the poller first saw the byte now waiting (TICKS, 0 = none waiting).
static PENDING_SINCE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Milliseconds a byte waits for IRQ1 before the poller takes it.
const STUCK_TICKS: u64 = 30;

/// Returns true if the PS/2 keyboard was successfully probed and initialized.
pub fn is_keyboard_ready() -> bool {
    KEYBOARD_READY.load(Ordering::Acquire)
}

/// Reads a single byte from the PS/2 keyboard data port and hands it to `queue` before
/// the poller in `take_pending` may read the next. None if the keyboard was not
/// initialized, or if the controller holds no byte (the poller took this IRQ1's byte).
pub fn read_scancode<R>(queue: impl FnOnce(u8) -> R) -> Option<(u8, R)> {
    if !KEYBOARD_READY.load(Ordering::Acquire) {
        return None;
    }
    let _port = PORT.lock();
    if status() & OUTPUT_FULL == 0 {
        return None;
    }
    PENDING_SINCE.store(0, Ordering::Relaxed);
    let byte = unsafe { Port::<u8>::new(0x60).read() };
    Some((byte, queue(byte)))
}

/// Legacy raw read (for callers that don't check readiness — returns 0 if absent).
pub fn read_scancode_raw() -> u8 {
    let mut port: Port<u8> = Port::new(0x60);
    unsafe { port.read() }
}
