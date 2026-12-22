// SPDX-License-Identifier: GPL-3.0-only
//! `hex` (`hexyl` / `xxd`): Interactive Hex & Binary/ELF Inspector TUI.
//! Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::host::Host;
use crate::path;
use crate::tui::widgets::{
    box_bot, box_row, box_top, push_fg, AMBER, BORDER, CYAN, EMERALD, FROST, MUTE, ROSE,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};

pub struct HexViewApp {
    file_path: String,
    bytes: Vec<u8>,
    offset_row: usize,
}

impl HexViewApp {
    pub fn new(host: &dyn Host, target: Option<&str>) -> Result<Self, String> {
        let Some(raw) = target else {
            return Err(String::from("usage: hex <file>"));
        };
        let abs = path::resolve(&host.cwd(), &host.home(), raw);
        let bytes = host.read_file(&abs)?;
        Ok(Self {
            file_path: abs,
            bytes,
            offset_row: 0,
        })
    }

    pub fn init(&mut self, cols: usize, rows: usize) -> TuiOutput {
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(cols, rows));
        TuiOutput::frame(s)
    }

    pub fn key(&mut self, key: TuiKey, cols: usize, rows: usize) -> TuiOutput {
        let total_rows = (self.bytes.len() + 15) / 16;
        let body_rows = rows.saturating_sub(4).max(1);
        let max_row = total_rows.saturating_sub(body_rows);
        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Up | TuiKey::Char('k') => self.offset_row = self.offset_row.saturating_sub(1),
            TuiKey::Down | TuiKey::Char('j') => self.offset_row = (self.offset_row + 1).min(max_row),
            TuiKey::PageUp => self.offset_row = self.offset_row.saturating_sub(body_rows),
            TuiKey::PageDown => self.offset_row = (self.offset_row + body_rows).min(max_row),
            TuiKey::Home | TuiKey::Char('g') => self.offset_row = 0,
            TuiKey::End | TuiKey::Char('G') => self.offset_row = max_row,
            _ => {}
        }
        let _ = cols;
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn render(&self, cols: usize, rows: usize) -> String {
        let cols = cols.max(64);
        let rows = rows.max(10);
        let mut out = String::from("\x1b[H\x1b[2J");
        let badge = format!("{} bytes | offset 0x{:06x}", self.bytes.len(), self.offset_row * 16);
        out.push_str(&box_top(&format!("hex · {}", self.file_path), &badge, cols, BORDER, AMBER, CYAN));
        out.push('\n');

        let body_rows = rows.saturating_sub(4);
        for r in 0..body_rows {
            let base = (self.offset_row + r) * 16;
            let mut line = String::new();
            if base < self.bytes.len() {
                push_fg(&mut line, MUTE);
                let _ = write!(line, "{:08x}  ", base);
                for i in 0..16 {
                    if i == 8 {
                        line.push(' ');
                    }
                    if let Some(&b) = self.bytes.get(base + i) {
                        let color = if b == 0 {
                            MUTE
                        } else if b.is_ascii_graphic() || b == b' ' {
                            CYAN
                        } else if b.is_ascii_whitespace() {
                            EMERALD
                        } else {
                            ROSE
                        };
                        push_fg(&mut line, color);
                        let _ = write!(line, "{:02x} ", b);
                    } else {
                        line.push_str("   ");
                    }
                }
                push_fg(&mut line, BORDER);
                line.push_str(" │ ");
                for i in 0..16 {
                    if let Some(&b) = self.bytes.get(base + i) {
                        if b.is_ascii_graphic() || b == b' ' {
                            push_fg(&mut line, FROST);
                            line.push(b as char);
                        } else {
                            push_fg(&mut line, MUTE);
                            line.push('·');
                        }
                    }
                }
                line.push_str("\x1b[0m");
            }
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        out.push_str(&box_bot("j/k: scroll | PgUp/PgDn: page | g/G: start/end | q: quit", cols, BORDER, MUTE));
        out
    }
}
