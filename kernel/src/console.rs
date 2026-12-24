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

use crate::console_font::GLYPHS;

#[derive(Clone, Copy)]
struct Fb {
    addr: u64,
    width: u32,
    height: u32,
    pitch: u32,
    shift: [u8; 3],
}

impl Fb {
    fn rgb(&self, c: u32) -> u32 {
        let (r, g, b) = ((c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff);
        (r << self.shift[0]) | (g << self.shift[1]) | (b << self.shift[2])
    }

    fn row(&self, y: u32) -> *mut u32 {
        (self.addr + y as u64 * self.pitch as u64) as *mut u32
    }

    fn fill(&self, x: u32, y: u32, w: u32, h: u32, c: u32) {
        let px = self.rgb(c);
        let (x0, x1, y1) = (
            x.min(self.width),
            (x + w).min(self.width),
            (y + h).min(self.height),
        );
        for yy in y.min(self.height)..y1 {
            // Whole rows at a time: the framebuffer is slow memory on real cards, and
            // emulated byte by byte under QEMU.
            unsafe {
                core::slice::from_raw_parts_mut(self.row(yy).add(x0 as usize), (x1 - x0) as usize)
                    .fill(px);
            }
        }
    }

    /// One cell: the glyph's ink in `fg`, the rest of its 6x9 box in `bg`.
    fn cell(&self, x: u32, y: u32, scale: u32, ch: u8, fg: u32, bg: u32) {
        let idx = if (0x20..0x7f).contains(&ch) {
            ch - 0x20
        } else {
            b'?' - 0x20
        };
        let glyph = GLYPHS[idx as usize];
        let (fgp, bgp) = (self.rgb(fg), self.rgb(bg));
        let w = (6 * scale).min(self.width.saturating_sub(x)) as usize;
        let mut line = [0u32; 6 * 8];
        for gy in 0..9u32 {
            let bits = if (1..8).contains(&gy) {
                glyph[gy as usize - 1]
            } else {
                0
            };
            for (i, px) in line[..w].iter_mut().enumerate() {
                let gx = i as u32 / scale;
                *px = if gx < 5 && bits & (0x10 >> gx) != 0 {
                    fgp
                } else {
                    bgp
                };
            }
            for sy in 0..scale {
                let yy = y + gy * scale + sy;
                if yy >= self.height {
                    return;
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(line.as_ptr(), self.row(yy).add(x as usize), w);
                }
            }
        }
    }
}

// ── The log ring ───────────────────────────────────────────────────────────────

const LOG_BYTES: usize = sex_pdx::crash_log::LOG_TAIL_BYTES;
struct Log {
    bytes: [u8; LOG_BYTES],
    written: usize,
}
static LOG: Mutex<Log> = Mutex::new(Log {
    bytes: [0; LOG_BYTES],
    written: 0,
});

/// The first HEAD_BYTES logged, kept whole: the start is where a PC with no serial port
/// says what hardware it found (devices, disks, Wi-Fi), and the ring above has long
/// moved past it by the time anyone asks. Spindle's `hw` reads it.
const HEAD_BYTES: usize = 512 * 1024;
struct Head {
    bytes: [u8; HEAD_BYTES],
    len: usize,
}
static HEAD: Mutex<Head> = Mutex::new(Head {
    bytes: [0; HEAD_BYTES],
    len: 0,
});

fn copy_ring(log: &Log, at: usize, out: &mut [u8]) -> usize {
    let n = out.len().min(log.written.saturating_sub(at));
    for (i, slot) in out[..n].iter_mut().enumerate() {
        *slot = log.bytes[(at + i) % LOG_BYTES];
    }
    n
}

/// Copies the boot log's head from `offset` into `out`: (bytes copied, head length so far).
pub fn log_head(offset: usize, out: &mut [u8]) -> (usize, usize) {
    let Some(head) = HEAD.try_lock() else {
        return (0, 0);
    };
    let from = offset.min(head.len);
    let n = out.len().min(head.len - from);
    out[..n].copy_from_slice(&head.bytes[from..from + n]);
    (n, head.len)
}

/// The log from absolute position `at` (bytes logged since boot): (bytes copied, bytes
/// logged so far). Only the newest `LOG_BYTES` are still held; older positions copy
/// nothing. A busy log copies nothing too: the caller asks again.
pub fn log_at(at: usize, out: &mut [u8]) -> (usize, usize) {
    let Some(log) = LOG.try_lock() else {
        return (0, 0);
    };
    if at < log.written.saturating_sub(LOG_BYTES) || at >= log.written {
        return (0, log.written);
    }
    (copy_ring(&log, at, out), log.written)
}

fn copy_tail(log: &Log, out: &mut [u8]) -> usize {
    let n = out.len().min(log.written).min(LOG_BYTES);
    copy_ring(log, log.written - n, &mut out[..n])
}

// ── The boot screen ────────────────────────────────────────────────────────────

const MAX_COLS: usize = 320;
const MAX_ROWS: usize = 160;
// SexOS colours (sex_pdx::brand): warm charcoal, the lips in rose-gold.
const BOOT_BG: u32 = 0x1a1718;
const BOOT_FG: u32 = 0xd8d0ce;
const BAR_BG: u32 = sex_pdx::brand::CHARCOAL;
const BAR_FG: u32 = 0xffffff;
const BAR_DIM: u32 = 0xe2a084;
/// Text rows the header (the lips and the title) takes.
const HEADER_ROWS: usize = 4;
const NOTE_BG: u32 = 0x5a3a10;
const STOP_BG: u32 = 0x4a0c14;
const STOP_FG: u32 = 0xffffff;
const STOP_DIM: u32 = 0xe8c0c4;

struct Screen {
    fb: Option<Fb>,
    scale: u32,
    cols: usize,
    rows: usize,
    /// First screen row of the scrolling log; rows above it stay put.
    top: usize,
    row: usize,
    col: usize,
    cells: [u8; MAX_COLS * MAX_ROWS],
    /// TSC before which the log is not drawn again (see `write`).
    next_draw: u64,
    /// Text not yet on the screen.
    dirty: bool,
}
static SCREEN: Mutex<Screen> = Mutex::new(Screen {
    fb: None,
    scale: 1,
    cols: 0,
    rows: 0,
    top: 1,
    row: 0,
    col: 0,
    cells: [b' '; MAX_COLS * MAX_ROWS],
    next_draw: 0,
    dirty: false,
});
/// True while the kernel draws its log on the framebuffer.
static SHOWING: AtomicBool = AtomicBool::new(false);
/// Set once, by the first core to stop the machine.
static STOPPING: AtomicBool = AtomicBool::new(false);

impl Screen {
    fn cell_w(&self) -> u32 {
        6 * self.scale
    }
    fn cell_h(&self) -> u32 {
        9 * self.scale
    }

    fn draw_row(&self, fb: &Fb, row: usize, fg: u32, bg: u32) {
        let y = 4 + row as u32 * self.cell_h();
        for col in 0..self.cols {
            fb.cell(
                4 + col as u32 * self.cell_w(),
                y,
                self.scale,
                self.cells[row * MAX_COLS + col],
                fg,
                bg,
            );
        }
    }

    fn write_row(&mut self, fb: &Fb, row: usize, col: usize, text: &[u8], fg: u32, bg: u32) {
        let cells = &mut self.cells[row * MAX_COLS..row * MAX_COLS + self.cols];
        cells.fill(b' ');
        let start = col.min(self.cols);
        let n = text.len().min(self.cols - start);
        cells[start..start + n].copy_from_slice(&text[..n]);
        self.draw_row(fb, row, fg, bg);
    }

    fn newline(&mut self) {
        self.col = 0;
        self.row += 1;
        if self.row < self.rows {
            return;
        }
        // Keep the newer half.
        let keep = (self.rows - self.top) / 2;
        let shift = self.rows - self.top - keep;
        self.cells.copy_within(
            (self.top + shift) * MAX_COLS..self.rows * MAX_COLS,
            self.top * MAX_COLS,
        );
        self.cells[(self.top + keep) * MAX_COLS..self.rows * MAX_COLS].fill(b' ');
        self.row = self.top + keep;
    }

    fn byte(&mut self, b: u8) {
        if b == b'\n' {
            return self.newline();
        }
        if b == b'\r' {
            self.col = 0;
            return;
        }
        if self.col >= self.cols {
            self.newline();
        }
        self.cells[self.row * MAX_COLS + self.col] = b;
        self.col += 1;
    }
}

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
    let mut s = SCREEN.lock();
    // Text size from the screen's height: about 45 rows on any screen, never smaller than 1x.
    s.scale = (f.height / 400).clamp(1, 8);
    s.cols = (((f.width - 8) / s.cell_w()) as usize).min(MAX_COLS);
    s.rows = (((f.height - 8) / s.cell_h()) as usize).min(MAX_ROWS);
    if s.cols < 20 || s.rows < HEADER_ROWS + 6 {
        return;
    }
    f.fill(0, 0, f.width, f.height, BOOT_BG);
    // The header: the SexOS lips, and beside them what this screen is.
    let header_h = HEADER_ROWS as u32 * s.cell_h();
    let mark_h = header_h - s.cell_h();
    let mark_w = mark_h * sex_pdx::brand::DESIGN_W / sex_pdx::brand::DESIGN_H;
    let (mark_x, mark_y) = (4 + s.cell_w(), 4 + (header_h - mark_h) / 2);
    let text_col = ((mark_x + mark_w) / s.cell_w()) as usize + 2;
    f.fill(0, 0, f.width, 4 + header_h, BAR_BG);
    s.write_row(&f, 1, text_col, b"SexOS is starting.", BAR_FG, BAR_BG);
    s.write_row(
        &f,
        2,
        text_col,
        b"Each line below is a step; if it stops, the last line says where.",
        BAR_DIM,
        BAR_BG,
    );
    sex_pdx::brand::draw(
        mark_w,
        sex_pdx::brand::Tone::Rich,
        |_, _| BAR_BG,
        |x, y, c| {
            f.fill(mark_x + x, mark_y + y, 1, 1, c & 0x00ff_ffff);
        },
    );
    s.top = HEADER_ROWS;
    s.row = HEADER_ROWS;
    s.col = 0;
    s.fb = Some(f);
    SHOWING.store(true, Ordering::Release);
}

/// Pins a note under the title bar, above the scrolling log: what stopped last time.
pub fn pin_note(lines: &[&[u8]]) {
    if !SHOWING.load(Ordering::Acquire) {
        return;
    }
    let mut s = SCREEN.lock();
    let Some(fb) = s.fb else { return };
    let start = s.top;
    let n = lines.len().min(s.rows.saturating_sub(start + 4));
    for (i, line) in lines[..n].iter().enumerate() {
        fb.fill(
            0,
            4 + (start + i) as u32 * s.cell_h(),
            fb.width,
            s.cell_h(),
            NOTE_BG,
        );
        s.write_row(&fb, start + i, 1, line, BAR_FG, NOTE_BG);
    }
    s.top = start + n;
    if s.row < s.top {
        s.row = s.top;
        s.col = 0;
    }
}

/// Display has the framebuffer from here on; the log keeps going to memory only.
pub fn release() {
    SHOWING.store(false, Ordering::Release);
}
pub fn showing() -> bool {
    SHOWING.load(Ordering::Acquire)
}

fn with_screen(f: impl FnOnce(&mut Screen, &Fb)) {
    if !SHOWING.load(Ordering::Acquire) {
        return;
    }
    if let Some(mut s) = SCREEN.try_lock() {
        if let Some(fb) = s.fb {
            f(&mut s, &fb);
        }
    }
}

/// Drawing every byte cost seconds on a large or uncached framebuffer. The screen is
/// drawn again only after nine times as long as the last drawing took, so the boot
/// spends at most a tenth of its time drawing its log.
fn draw_due(s: &mut Screen, fb: &Fb) {
    let now = rdtsc();
    if !s.dirty || now < s.next_draw {
        return;
    }
    for r in s.top..s.rows {
        s.draw_row(fb, r, BOOT_FG, BOOT_BG);
    }
    s.dirty = false;
    s.next_draw = now + rdtsc().saturating_sub(now) * 10;
}

/// Core 0's timer: text written just before a quiet spell (or a hang) still reaches
/// the screen.
pub fn tick() {
    with_screen(draw_due);
}

/// Lines written for every key typed or text frame drawn: they still go to the serial
/// port (gates read them), but not into the log ring or its head, where five of them a
/// keystroke pushed out what `hw` and crash reports are for (x17, 2026-11-24).
fn keep(bytes: &[u8]) {
    const SKIP: &[&[u8]] = &[
        b"[spindle.text.",
        b"[spindle.view.text]",
        b"[display.text.prepared]",
        b"[display.text.committed]",
        b"[display.typed.released]",
        b"[spindle.line.edit",
    ];
    if SKIP.iter().any(|p| bytes.starts_with(p)) {
        return;
    }
    if let Some(mut log) = LOG.try_lock() {
        for &b in bytes {
            let at = log.written % LOG_BYTES;
            log.bytes[at] = b;
            log.written += 1;
        }
    }
    if let Some(mut head) = HEAD.try_lock() {
        let at = head.len;
        let n = bytes.len().min(HEAD_BYTES - at);
        head.bytes[at..at + n].copy_from_slice(&bytes[..n]);
        head.len += n;
    }
}

/// Every logged byte comes through here, from `serial::_print` and serial records.
pub fn write(bytes: &[u8]) {
    if STOPPING.load(Ordering::Relaxed) {
        return;
    }
    keep(bytes);
    with_screen(|s, fb| {
        for &b in bytes {
            s.byte(b);
        }
        s.dirty = true;
        draw_due(s, fb);
    });
}

// ── Stopping ───────────────────────────────────────────────────────────────────

/// A fixed buffer that `write!` can fill; what does not fit is dropped.
pub struct Text<const N: usize> {
    pub bytes: [u8; N],
    pub len: usize,
}
impl<const N: usize> Text<N> {
    pub const fn new() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
        }
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
    pub fn format(args: fmt::Arguments) -> Self {
        let mut t = Self::new();
        let _ = t.write_fmt(args);
        t
    }
}
impl<const N: usize> Write for Text<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len().min(N - self.len);
        self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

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
    let message = Text::<1024>::format(what);
    crate::serial::write_stopped(b"KERNEL PANIC: ");
    crate::serial::write_stopped(message.as_bytes());
    crate::serial::write_stopped(b"\n");
    let (core, pd) =
        crate::core_local::CoreLocal::try_get().map_or((0, 0), |c| (c.core_id, c.current_pd()));
    // A lock held by a halted core will never be let go.
    unsafe {
        LOG.force_unlock();
        SCREEN.force_unlock();
    }
    crate::crash_log::kernel_stop(message.as_bytes(), core, pd, &LOG.lock().bytes_tail());
    let restart_in = crate::crash_log::stop_restart_seconds();
    draw_stop(message.as_bytes(), core, pd, restart_in);
    countdown(restart_in);
    crate::serial::write_stopped(b"[console.stop.restart]\n");
    restart();
}

impl Log {
    /// The last 4 KiB of the log, for the record kept across the restart.
    fn bytes_tail(&self) -> [u8; crate::crash_log::TAIL_BYTES] {
        let mut out = [0u8; crate::crash_log::TAIL_BYTES];
        let (n, len) = (copy_tail(self, &mut out), out.len());
        out.copy_within(0..n, len - n);
        out[..len - n].fill(0);
        out
    }
}

fn draw_stop(message: &[u8], core: u32, pd: u32, restart_in: u32) {
    let mut s = SCREEN.lock();
    let Some(fb) = s.fb else { return };
    SHOWING.store(false, Ordering::Release);
    fb.fill(0, 0, fb.width, fb.height, STOP_BG);
    let (cols, rows) = (s.cols, s.rows);
    let mut row = 0usize;
    let mut line = |s: &mut Screen, row: &mut usize, text: &[u8], fg: u32| {
        let mut rest = text;
        loop {
            if *row >= rows.saturating_sub(2) {
                return;
            }
            let take = rest.len().min(cols.saturating_sub(2));
            s.write_row(&fb, *row, 1, &rest[..take], fg, STOP_BG);
            *row += 1;
            rest = &rest[take..];
            if rest.is_empty() {
                return;
            }
        }
    };
    line(&mut s, &mut row, b"SexOS stopped", STOP_FG);
    row += 1;
    line(&mut s, &mut row, b"The kernel met a problem it cannot recover from. A record of it is kept and shown on the next start.", STOP_DIM);
    row += 1;
    for part in message.split(|&b| b == b'\n') {
        line(&mut s, &mut row, part, STOP_FG);
    }
    let where_ = Text::<128>::format(format_args!(
        "core {}, domain {} ({})",
        core,
        pd,
        sex_pdx::crash_log::domain_name(pd)
    ));
    line(&mut s, &mut row, where_.as_bytes(), STOP_DIM);
    row += 1;
    line(&mut s, &mut row, b"Last lines of the log:", STOP_DIM);
    let room = rows.saturating_sub(row + 2);
    let mut tail = [0u8; 8192];
    let n = copy_tail(&LOG.lock(), &mut tail);
    let tail = &tail[..n];
    let lines = tail.split(|&b| b == b'\n').count();
    for part in tail.split(|&b| b == b'\n').skip(lines.saturating_sub(room)) {
        line(
            &mut s,
            &mut row,
            &part[..part.len().min(cols.saturating_sub(2))],
            STOP_DIM,
        );
    }
    drop(s);
    footer(restart_in);
}

fn footer(seconds: u32) {
    let mut s = SCREEN.lock();
    let Some(fb) = s.fb else { return };
    let text = Text::<160>::format(format_args!(
        " Restarting in {} s. Press any key to restart now.",
        seconds
    ));
    let row = s.rows - 1;
    s.write_row(&fb, row, 0, text.as_bytes(), STOP_FG, BAR_BG);
}

/// Waits `seconds`, redrawing the footer each second; a key on a PS/2 port (or the
/// firmware's USB keyboard emulation of one) ends the wait.
fn countdown(seconds: u32) {
    use x86_64::instructions::port::Port;
    let (mut status, mut data) = (Port::<u8>::new(0x64), Port::<u8>::new(0x60));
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
            per = (hz / 100).max(1);
            TSC_PER_10MS.store(per, Ordering::Relaxed);
        } else {
            let start = rdtsc();
            let ok = pit_10ms();
            per = if ok {
                rdtsc().wrapping_sub(start).max(1)
            } else {
                20_000_000
            };
            TSC_PER_10MS.store(per, Ordering::Relaxed);
            if ok {
                return;
            }
        }
    }
    let start = rdtsc();
    while rdtsc().wrapping_sub(start) < per {
        core::hint::spin_loop();
    }
}

fn pit_10ms() -> bool {
    use x86_64::instructions::port::Port;
    let mut gate: Port<u8> = Port::new(0x61);
    unsafe {
        let g = gate.read();
        gate.write((g & !0x02) | 0x01);
        Port::new(0x43).write(0xB0u8);
        let mut ch2: Port<u8> = Port::new(0x42);
        ch2.write(11932u16 as u8);
        ch2.write((11932u16 >> 8) as u8);
        for _ in 0..50_000_000u64 {
            if gate.read() & 0x20 != 0 {
                return true;
            }
            core::hint::spin_loop();
        }
    }
    false
}

fn wait_ticks(n: u32) {
    for _ in 0..n {
        wait_10ms();
    }
}

/// Holds the boot screen still so a person can read it.
pub fn pause_seconds(seconds: u32) {
    wait_ticks(seconds * 100);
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
        wait_ticks(20);
        Port::new(0xCF9).write(0x02u8);
        Port::new(0xCF9).write(0x06u8);
        wait_ticks(20);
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
