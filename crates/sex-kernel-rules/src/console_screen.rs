// SPDX-License-Identifier: GPL-3.0-only
//! Pure framebuffer rasterizer, text cell screen, log ring, head buffer, and stop-screen
//! layout for the kernel console.
//!
//! Nothing here touches hardware ports, CPU instructions, or kernel locks; the kernel
//! (`kernel/src/console.rs`) wraps these types in its spinlocks and drives them from
//! Limine, the timer tick, serial logging, and panic stop.

use core::fmt::{self, Write};

use crate::console_font::GLYPHS;

#[derive(Clone, Copy)]
pub struct Fb {
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub shift: [u8; 3],
}

impl Fb {
    pub fn rgb(&self, c: u32) -> u32 {
        let (r, g, b) = ((c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff);
        (r << self.shift[0]) | (g << self.shift[1]) | (b << self.shift[2])
    }

    fn row(&self, y: u32) -> *mut u32 {
        (self.addr + y as u64 * self.pitch as u64) as *mut u32
    }

    pub fn fill(&self, x: u32, y: u32, w: u32, h: u32, c: u32) {
        let px = self.rgb(c);
        let (x0, x1, y1) = (x.min(self.width), (x + w).min(self.width), (y + h).min(self.height));
        for yy in y.min(self.height)..y1 {
            // Whole rows at a time: the framebuffer is slow memory on real cards, and
            // emulated byte by byte under QEMU.
            unsafe {
                core::slice::from_raw_parts_mut(self.row(yy).add(x0 as usize), (x1 - x0) as usize)
                    .fill(px)
            };
        }
    }

    /// One cell: the glyph's ink in `fg`, the rest of its 6x9 box in `bg`.
    pub fn cell(&self, x: u32, y: u32, scale: u32, ch: u8, fg: u32, bg: u32) {
        let glyph = if (0x20..0x7f).contains(&ch) {
            GLYPHS[(ch - 0x20) as usize]
        } else {
            GLYPHS[b'?' as usize - 0x20]
        };
        let (fgp, bgp) = (self.rgb(fg), self.rgb(bg));
        let w = (6 * scale).min(self.width.saturating_sub(x)) as usize;
        let mut line = [0u32; 6 * 8];
        for gy in 0..9u32 {
            let bits = if (1..8).contains(&gy) { glyph[gy as usize - 1] } else { 0 };
            for (i, px) in line[..w].iter_mut().enumerate() {
                let gx = i as u32 / scale;
                *px = if gx < 5 && bits & (0x10 >> gx) != 0 { fgp } else { bgp };
            }
            for sy in 0..scale {
                let yy = y + gy * scale + sy;
                if yy >= self.height {
                    return;
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(line.as_ptr(), self.row(yy).add(x as usize), w)
                };
            }
        }
    }
}

// ── Fixed-capacity formatting buffer ───────────────────────────────────────────

/// A fixed buffer that `write!` can fill; what does not fit is dropped.
pub struct Text<const N: usize> {
    pub bytes: [u8; N],
    pub len: usize,
}

impl<const N: usize> Text<N> {
    pub const fn new() -> Self {
        Self { bytes: [0; N], len: 0 }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl<const N: usize> Write for Text<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &b in s.as_bytes() {
            if self.len == N {
                break;
            }
            self.bytes[self.len] = b;
            self.len += 1;
        }
        Ok(())
    }
}

// ── The log ring and boot head ─────────────────────────────────────────────────

/// Circular log buffer holding the newest `N` bytes logged since boot.
pub struct LogRing<const N: usize> {
    bytes: [u8; N],
    written: usize,
}

impl<const N: usize> LogRing<N> {
    pub const fn new() -> Self {
        Self { bytes: [0; N], written: 0 }
    }

    pub fn push(&mut self, bytes: &[u8]) {
        for &b in bytes {
            let at = self.written % N;
            self.bytes[at] = b;
            self.written += 1;
        }
    }

    /// Reads from absolute position `at` (bytes logged since boot): (bytes copied, bytes
    /// logged so far). Only the newest `N` bytes are still held; older positions copy nothing.
    pub fn read_at(&self, at: usize, out: &mut [u8]) -> (usize, usize) {
        if at < self.written.saturating_sub(N) || at >= self.written {
            return (0, self.written);
        }
        let n = out.len().min(self.written - at);
        for (i, slot) in out[..n].iter_mut().enumerate() {
            *slot = self.bytes[(at + i) % N];
        }
        (n, self.written)
    }

    pub fn copy_tail(&self, out: &mut [u8]) -> usize {
        let n = out.len().min(self.written).min(N);
        for (i, slot) in out[..n].iter_mut().enumerate() {
            *slot = self.bytes[(self.written - n + i) % N];
        }
        n
    }

    /// The last `T` bytes of the log, right-aligned with leading NULs for the crash record.
    pub fn tail_padded<const T: usize>(&self) -> [u8; T] {
        let mut out = [0u8; T];
        let n = self.copy_tail(&mut out);
        if n < T {
            out.copy_within(0..n, T - n);
            out[..T - n].fill(0);
        }
        out
    }
}

/// The first `N` bytes logged, kept whole: the start is where a PC with no serial port
/// says what hardware it found (devices, disks, Wi-Fi), and the ring above has long
/// moved past it by the time anyone asks. Spindle's `hw` reads it.
pub struct HeadBuf<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> HeadBuf<N> {
    pub const fn new() -> Self {
        Self { bytes: [0; N], len: 0 }
    }

    pub fn push(&mut self, bytes: &[u8]) {
        let at = self.len;
        let n = bytes.len().min(N - at);
        self.bytes[at..at + n].copy_from_slice(&bytes[..n]);
        self.len += n;
    }

    /// Copies the boot log's head from `offset` into `out`: (bytes copied, head length so far).
    pub fn read(&self, offset: usize, out: &mut [u8]) -> (usize, usize) {
        let from = offset.min(self.len);
        let n = out.len().min(self.len - from);
        out[..n].copy_from_slice(&self.bytes[from..from + n]);
        (n, self.len)
    }
}

/// Lines written for every key typed or text frame drawn: they still go to the serial
/// port (gates read them), but not into the log ring or its head, where five of them a
/// keystroke pushed out what `hw` and crash reports are for (x17, 2026-11-24).
const PER_KEY: [&[u8]; 6] = [
    b"[spindle.text.",
    b"[spindle.view.text]",
    b"[display.text.prepared]",
    b"[display.text.committed]",
    b"[display.typed.released]",
    b"[spindle.line.edit",
];

pub fn per_key(bytes: &[u8]) -> bool {
    PER_KEY.iter().any(|p| bytes.starts_with(p))
}

// ── The boot and stop screen ───────────────────────────────────────────────────

pub const MAX_COLS: usize = 320;
pub const MAX_ROWS: usize = 160;
// SexOS colours (sex_pdx::brand): warm charcoal, the lips in rose-gold.
const BOOT_BG: u32 = 0x1a1718;
const BOOT_FG: u32 = 0xd8d0ce;
const BAR_FG: u32 = 0xffffff;
const BAR_DIM: u32 = 0xe2a084;
/// Text rows the header (the lips and the title) takes.
const HEADER_ROWS: usize = 4;
const NOTE_BG: u32 = 0x5a3a10;
const STOP_BG: u32 = 0x4a0c14;
const STOP_FG: u32 = 0xffffff;
const STOP_DIM: u32 = 0xe8c0c4;

/// Text size from the screen's height: about 45 rows on any screen, never smaller than 1x.
pub fn scale_for(height: u32) -> u32 {
    (height / 400).clamp(1, 8)
}

pub struct Screen {
    fb: Option<Fb>,
    scale: u32,
    cols: usize,
    rows: usize,
    /// First screen row of the scrolling log; rows above it stay put.
    top: usize,
    row: usize,
    col: usize,
    cells: [u8; MAX_COLS * MAX_ROWS],
    /// TSC before which the log is not drawn again (see `write_bytes`).
    next_draw: u64,
    /// Text not yet on the screen.
    dirty: bool,
}

impl Screen {
    pub const fn new() -> Self {
        Self {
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
        }
    }

    fn cell_w(&self) -> u32 {
        6 * self.scale
    }

    fn cell_h(&self) -> u32 {
        9 * self.scale
    }

    fn draw_row(&self, fb: &Fb, row: usize, fg: u32, bg: u32) {
        let y = 4 + row as u32 * self.cell_h();
        for col in 0..self.cols {
            fb.cell(4 + col as u32 * self.cell_w(), y, self.scale, self.cells[row * MAX_COLS + col], fg, bg);
        }
    }

    fn put_row_text(&mut self, row: usize, text: &[u8]) {
        for col in 0..self.cols {
            self.cells[row * MAX_COLS + col] = *text.get(col).unwrap_or(&b' ');
        }
    }

    fn newline(&mut self) {
        self.col = 0;
        self.row += 1;
        if self.row < self.rows {
            return;
        }
        // Keep the newer half.
        let keep = (self.rows - self.top) / 2;
        for r in self.top..self.rows {
            for c in 0..self.cols {
                let from = r + (self.rows - self.top - keep);
                self.cells[r * MAX_COLS + c] =
                    if from < self.rows { self.cells[from * MAX_COLS + c] } else { b' ' };
            }
        }
        self.row = self.top + keep;
    }

    /// Lines only change the text; `redraw` puts it on the screen.
    fn byte(&mut self, b: u8) {
        match b {
            b'\n' => self.newline(),
            b'\r' => self.col = 0,
            _ => {
                if self.col >= self.cols {
                    self.newline();
                }
                self.cells[self.row * MAX_COLS + self.col] = b;
                self.col += 1;
            }
        }
    }

    /// Row by row, background and text together, so the screen never shows blank.
    fn redraw(&self, fb: &Fb) {
        for r in self.top..self.rows {
            self.draw_row(fb, r, BOOT_FG, BOOT_BG);
        }
    }

    /// Initializes the boot screen header and scrolling log region on `f`.
    pub fn init<F>(&mut self, f: Fb, bar_bg: u32, design_w: u32, design_h: u32, draw_mark: F) -> bool
    where
        F: FnOnce(u32, u32, u32, &Fb),
    {
        self.scale = scale_for(f.height);
        self.cols = ((f.width.saturating_sub(8) / self.cell_w()) as usize).min(MAX_COLS);
        self.rows = ((f.height.saturating_sub(8) / self.cell_h()) as usize).min(MAX_ROWS);
        if self.cols < 20 || self.rows < HEADER_ROWS + 6 {
            return false;
        }
        f.fill(0, 0, f.width, f.height, BOOT_BG);
        // The header: the SexOS lips, and beside them what this screen is.
        let header_h = HEADER_ROWS as u32 * self.cell_h();
        let mark_h = header_h - self.cell_h();
        let mark_w = mark_h * design_w / design_h;
        let (mark_x, mark_y) = (4 + self.cell_w(), 4 + (header_h - mark_h) / 2);
        let text_col = ((mark_x + mark_w) / self.cell_w()) as usize + 2;
        f.fill(0, 0, f.width, 4 + header_h, bar_bg);
        for (row, text, fg) in [
            (0, &b""[..], BAR_FG),
            (1, &b"SexOS is starting."[..], BAR_FG),
            (2, &b"Each line below is a step; if it stops, the last line says where."[..], BAR_DIM),
            (3, &b""[..], BAR_FG),
        ] {
            let mut line = [b' '; MAX_COLS];
            let n = text.len().min(MAX_COLS.saturating_sub(text_col));
            line[text_col.min(MAX_COLS)..text_col.min(MAX_COLS) + n].copy_from_slice(&text[..n]);
            self.put_row_text(row, &line);
            self.draw_row(&f, row, fg, bar_bg);
        }
        draw_mark(mark_x, mark_y, mark_w, &f);
        self.top = HEADER_ROWS;
        self.row = HEADER_ROWS;
        self.col = 0;
        self.fb = Some(f);
        true
    }

    /// Pins a note under the title bar, above the scrolling log: what stopped last time.
    pub fn pin_note(&mut self, lines: &[&[u8]]) {
        let Some(fb) = self.fb else { return };
        let start = self.top;
        let n = lines.len().min(self.rows.saturating_sub(start + 4));
        for (i, line) in lines[..n].iter().enumerate() {
            let mut text = [b' '; MAX_COLS];
            text[0] = b' ';
            let len = line.len().min(MAX_COLS - 1);
            text[1..1 + len].copy_from_slice(&line[..len]);
            self.put_row_text(start + i, &text);
            let y = 4 + (start + i) as u32 * self.cell_h();
            fb.fill(0, y, fb.width, self.cell_h(), NOTE_BG);
            self.draw_row(&fb, start + i, BAR_FG, NOTE_BG);
        }
        self.top = start + n;
        if self.row < self.top {
            self.row = self.top;
            self.col = 0;
        }
    }

    /// Drawing every byte cost seconds on a large or uncached framebuffer. The screen is
    /// drawn again only after nine times as long as the last drawing took, so the boot
    /// spends at most a tenth of its time drawing its log.
    pub fn draw_due(&mut self, read_tsc: impl Fn() -> u64) {
        let Some(fb) = self.fb else { return };
        let now = read_tsc();
        if !self.dirty || now < self.next_draw {
            return;
        }
        self.redraw(&fb);
        self.dirty = false;
        self.next_draw = now + read_tsc().saturating_sub(now) * 10;
    }

    pub fn write_bytes(&mut self, bytes: &[u8], read_tsc: impl Fn() -> u64) {
        if self.fb.is_none() {
            return;
        }
        for &b in bytes {
            self.byte(b);
        }
        self.dirty = true;
        self.draw_due(read_tsc);
    }

    /// Renders the stop screen (reason, location, tail of log, and restart countdown footer).
    pub fn draw_stop(
        &mut self,
        message: &[u8],
        where_line: &[u8],
        tail: &[u8],
        bar_bg: u32,
        restart_in: u32,
    ) {
        let Some(fb) = self.fb else { return };
        fb.fill(0, 0, fb.width, fb.height, STOP_BG);
        let (cols, rows) = (self.cols, self.rows);
        let mut row = 0usize;
        let line = |s: &mut Screen, row: &mut usize, text: &[u8], fg: u32| {
            // Long lines wrap at the screen's width.
            let mut rest = text;
            loop {
                if *row >= rows.saturating_sub(2) {
                    return;
                }
                let take = rest.len().min(cols.saturating_sub(2));
                let mut cells = [b' '; MAX_COLS];
                cells[1..1 + take].copy_from_slice(&rest[..take]);
                s.put_row_text(*row, &cells);
                s.draw_row(&fb, *row, fg, STOP_BG);
                *row += 1;
                rest = &rest[take..];
                if rest.is_empty() {
                    return;
                }
            }
        };
        line(self, &mut row, b"SexOS stopped", STOP_FG);
        line(self, &mut row, b"", STOP_FG);
        line(
            self,
            &mut row,
            b"The kernel met a problem it cannot recover from. A record of it is kept and shown on the next start.",
            STOP_DIM,
        );
        line(self, &mut row, b"", STOP_FG);
        for part in message.split(|&b| b == b'\n') {
            line(self, &mut row, part, STOP_FG);
        }
        line(self, &mut row, where_line, STOP_DIM);
        line(self, &mut row, b"", STOP_FG);
        line(self, &mut row, b"Last lines of the log:", STOP_DIM);
        // As many of the newest lines as are left room for.
        let room = rows.saturating_sub(row + 2);
        let lines: usize = tail.split(|&b| b == b'\n').count();
        for part in tail.split(|&b| b == b'\n').skip(lines.saturating_sub(room)) {
            let take = part.len().min(cols.saturating_sub(2));
            line(self, &mut row, &part[..take], STOP_DIM);
        }
        self.draw_footer(restart_in, bar_bg);
    }

    pub fn draw_footer(&mut self, seconds: u32, bar_bg: u32) {
        let Some(fb) = self.fb else { return };
        let mut text: Text<160> = Text::new();
        let _ = write!(text, " Restarting in {} s. Press any key to restart now.", seconds);
        let row = self.rows - 1;
        let mut cells = [b' '; MAX_COLS];
        let n = text.len.min(MAX_COLS);
        cells[..n].copy_from_slice(&text.bytes[..n]);
        self.put_row_text(row, &cells);
        self.draw_row(&fb, row, STOP_FG, bar_bg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_truncates_at_capacity() {
        let mut t: Text<5> = Text::new();
        let _ = write!(t, "abcdefg");
        assert_eq!(t.as_bytes(), b"abcde");
    }

    #[test]
    fn log_ring_wraps_and_pads_tail() {
        let mut ring: LogRing<8> = LogRing::new();
        ring.push(b"abc");
        assert_eq!(ring.tail_padded::<5>(), *b"\0\0abc");
        ring.push(b"12345678");
        let mut out = [0u8; 8];
        let (n, total) = ring.read_at(3, &mut out);
        assert_eq!((n, total), (8, 11));
        assert_eq!(&out, b"12345678");
        // Reading before the retained window copies nothing.
        assert_eq!(ring.read_at(0, &mut out), (0, 11));
        assert_eq!(ring.tail_padded::<4>(), *b"5678");
    }

    #[test]
    fn head_buf_keeps_prefix_and_reads_slices() {
        let mut head: HeadBuf<6> = HeadBuf::new();
        head.push(b"boot");
        head.push(b"12345");
        let mut out = [0u8; 4];
        assert_eq!(head.read(2, &mut out), (4, 6));
        assert_eq!(&out, b"ot12");
    }

    #[test]
    fn per_key_filters_typing_lines_only() {
        assert!(per_key(b"[spindle.text.draw] x"));
        assert!(per_key(b"[display.typed.released] k"));
        assert!(!per_key(b"[kernel] boot ok"));
    }

    #[test]
    fn fb_rgb_and_scale_for_match_expected_layout() {
        let fb = Fb { addr: 0, width: 800, height: 600, pitch: 3200, shift: [16, 8, 0] };
        assert_eq!(fb.rgb(0x123456), 0x0012_3456);
        assert_eq!(scale_for(400), 1);
        assert_eq!(scale_for(1080), 2);
        assert_eq!(scale_for(4000), 8);
    }
}
