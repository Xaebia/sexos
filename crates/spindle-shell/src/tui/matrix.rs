// SPDX-License-Identifier: GPL-3.0-only
//! `matrix` (`cmatrix`): Digital rain terminal TUI for Spindle.
//! Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::tui::widgets::{
    lerp_rgb, push_fg, AMBER, CYAN, EMERALD, FROST, MINT, MUTE, ROSE,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};

const GLYPHS: &[char] = &[
    'ｱ', 'ｲ', 'ｳ', 'ｴ', 'ｵ', 'ｶ', 'ｷ', 'ｸ', 'ｹ', 'ｺ', 'ｻ', 'ｼ', 'ｽ', 'ｾ', 'ｿ',
    'ﾀ', 'ﾁ', 'ﾂ', 'ﾃ', 'ﾄ', 'ﾅ', 'ﾆ', 'ﾇ', 'ﾈ', 'ﾉ', 'ﾊ', 'ﾋ', 'ﾌ', 'ﾍ', 'ﾎ',
    '0', '1', '2', '3', '4', '5', '7', '8', '9', ':', '.', '*', '+', '=', '<', '>',
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Palette {
    Emerald,
    Cyan,
    Rose,
    Amber,
}

impl Palette {
    fn next(self) -> Self {
        match self {
            Palette::Emerald => Palette::Cyan,
            Palette::Cyan => Palette::Rose,
            Palette::Rose => Palette::Amber,
            Palette::Amber => Palette::Emerald,
        }
    }
    fn colors(self) -> (u32, u32, u32) {
        match self {
            Palette::Emerald => (FROST, MINT, EMERALD),
            Palette::Cyan => (FROST, CYAN, 0x0E7490),
            Palette::Rose => (FROST, ROSE, 0x881337),
            Palette::Amber => (FROST, AMBER, 0x78350F),
        }
    }
    fn label(self) -> &'static str {
        match self {
            Palette::Emerald => "emerald",
            Palette::Cyan => "cyan",
            Palette::Rose => "rose",
            Palette::Amber => "amber",
        }
    }
}

#[derive(Clone)]
struct Column {
    head: i32,
    len: i32,
    speed: i32,
    tick_acc: i32,
}

pub struct MatrixApp {
    rng: u64,
    cols_state: Vec<Column>,
    palette: Palette,
    paused: bool,
    step_ms: u64,
    last_tick_ms: u64,
}

impl MatrixApp {
    pub fn new(now_ms: u64) -> Self {
        Self {
            rng: now_ms.max(0x9E37_79B9_7F4A_7C15),
            cols_state: Vec::new(),
            palette: Palette::Emerald,
            paused: false,
            step_ms: 65,
            last_tick_ms: now_ms,
        }
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    fn ensure_cols(&mut self, cols: usize, rows: usize) {
        if self.cols_state.len() == cols {
            return;
        }
        let r = rows.max(8) as i32;
        self.cols_state = (0..cols)
            .map(|_| {
                let a = self.next_rand();
                let b = self.next_rand();
                Column {
                    head: -((a % (r as u64 * 2)) as i32),
                    len: 6 + (b % 14) as i32,
                    speed: 1 + ((a >> 8) % 2) as i32,
                    tick_acc: 0,
                }
            })
            .collect();
    }

    pub fn init(&mut self, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        self.last_tick_ms = now_ms;
        self.ensure_cols(cols, rows);
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(cols, rows));
        TuiOutput::frame(s)
    }

    pub fn tick(&mut self, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        if self.paused || now_ms.saturating_sub(self.last_tick_ms) < self.step_ms {
            return TuiOutput::none();
        }
        self.last_tick_ms = now_ms;
        self.ensure_cols(cols, rows);
        let max_r = rows.max(8) as i32;
        for i in 0..self.cols_state.len() {
            let mut reset = false;
            {
                let c = &mut self.cols_state[i];
                c.tick_acc += 1;
                if c.tick_acc >= c.speed {
                    c.tick_acc = 0;
                    c.head += 1;
                    if c.head - c.len > max_r {
                        reset = true;
                    }
                }
            }
            if reset {
                let r1 = self.next_rand();
                let r2 = self.next_rand();
                self.cols_state[i].head = -((r1 % 10) as i32);
                self.cols_state[i].len = 6 + (r2 % 14) as i32;
                self.cols_state[i].speed = 1 + ((r1 >> 8) % 2) as i32;
            }
        }
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn key(&mut self, key: TuiKey, cols: usize, rows: usize) -> TuiOutput {
        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Char('p') | TuiKey::Char(' ') => self.paused = !self.paused,
            TuiKey::Char('c') => self.palette = self.palette.next(),
            TuiKey::Char('+') | TuiKey::Char('=') => self.step_ms = self.step_ms.saturating_sub(15).max(20),
            TuiKey::Char('-') => self.step_ms = (self.step_ms + 15).min(200),
            _ => {}
        }
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn render(&mut self, cols: usize, rows: usize) -> String {
        let cols = cols.max(20);
        let rows = rows.max(8);
        self.ensure_cols(cols, rows);
        let (head_col, mid_col, tail_col) = self.palette.colors();

        let mut out = String::from("\x1b[H\x1b[2J");
        let body_rows = rows.saturating_sub(1);
        for y in 0..body_rows {
            let yi = y as i32;
            for x in 0..cols {
                let c = &self.cols_state[x];
                let dist = c.head - yi;
                if dist >= 0 && dist < c.len {
                    let seed = (x as u64).wrapping_mul(2654435761)
                        ^ (y as u64).wrapping_mul(2246822519)
                        ^ (c.head as u64).wrapping_mul(3266489917);
                    let ch = GLYPHS[(seed as usize) % GLYPHS.len()];
                    if dist == 0 {
                        push_fg(&mut out, head_col);
                        out.push_str("\x1b[1m");
                        out.push(ch);
                        out.push_str("\x1b[0m");
                    } else {
                        let pct = (dist as usize * 100) / (c.len.max(1) as usize);
                        push_fg(&mut out, lerp_rgb(mid_col, tail_col, pct));
                        out.push(ch);
                    }
                } else {
                    out.push(' ');
                }
            }
            out.push('\n');
        }
        push_fg(&mut out, MUTE);
        let status = format!(
            "matrix · theme:{} · speed:{}ms · [c]olor [p]ause [+/-]speed [q]uit",
            self.palette.label(),
            self.step_ms
        );
        out.push_str(&status.chars().take(cols).collect::<String>());
        out.push_str("\x1b[0m");
        out
    }
}
