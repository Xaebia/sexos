// SPDX-License-Identifier: GPL-3.0-only
//! `captop` (`pku-top`): Live SexOS Protection Domain, PKU key/PKRU, sex-pdx IPC ring,
//! and capability grant inspector. Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::host::Host;
use crate::tui::widgets::{
    box_bot, box_row, box_top, push_bg, push_fg, spinner, AMBER, BORDER, CYAN, EMERALD, FROST,
    LAVENDER, MUTE, ROSE, SEL_BG,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};
use crate::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapTab {
    Domains,
    Capabilities,
    IpcRings,
}

impl CapTab {
    fn next(self) -> Self {
        match self {
            CapTab::Domains => CapTab::Capabilities,
            CapTab::Capabilities => CapTab::IpcRings,
            CapTab::IpcRings => CapTab::Domains,
        }
    }
    fn label(self) -> &'static str {
        match self {
            CapTab::Domains => "Domains & PKU",
            CapTab::Capabilities => "Capabilities",
            CapTab::IpcRings => "sex-pdx Rings",
        }
    }
}

#[derive(Clone)]
struct DomainRow {
    id: u64,
    name: String,
    pku_key: u8,
    pkru: &'static str,
    caps: &'static str,
    ring_used: u16,
    state: String,
}

pub struct CaptopApp {
    tab: CapTab,
    selected: usize,
    scroll: usize,
    filter: String,
    filtering: bool,
    frame: usize,
    last_tick_ms: u64,
}

impl CaptopApp {
    pub fn new(now_ms: u64) -> Self {
        Self {
            tab: CapTab::Domains,
            selected: 0,
            scroll: 0,
            filter: String::new(),
            filtering: false,
            frame: 0,
            last_tick_ms: now_ms,
        }
    }

    pub fn init(&mut self, host: &dyn Host, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        self.last_tick_ms = now_ms;
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(host, cols, rows, now_ms));
        TuiOutput::frame(s)
    }

    pub fn tick(&mut self, host: &dyn Host, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        if now_ms.saturating_sub(self.last_tick_ms) < 250 {
            return TuiOutput::none();
        }
        self.last_tick_ms = now_ms;
        self.frame = self.frame.wrapping_add(1);
        TuiOutput::frame(self.render(host, cols, rows, now_ms))
    }

    pub fn key(&mut self, key: TuiKey, host: &dyn Host, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        if self.filtering {
            match key {
                TuiKey::Escape | TuiKey::Enter => self.filtering = false,
                TuiKey::Backspace => {
                    self.filter.pop();
                    self.selected = 0;
                }
                TuiKey::Char(c) if !c.is_control() => {
                    self.filter.push(c);
                    self.selected = 0;
                }
                TuiKey::CtrlC => return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done),
                _ => {}
            }
            return TuiOutput::frame(self.render(host, cols, rows, now_ms));
        }

        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Tab => {
                self.tab = self.tab.next();
                self.selected = 0;
                self.scroll = 0;
            }
            TuiKey::Char('/') => self.filtering = true,
            TuiKey::Up | TuiKey::Char('k') => {
                self.selected = self.selected.saturating_sub(1);
            }
            TuiKey::Down | TuiKey::Char('j') => {
                self.selected = self.selected.saturating_add(1);
            }
            TuiKey::Char('c') => {
                self.filter.clear();
                self.selected = 0;
            }
            _ => {}
        }
        TuiOutput::frame(self.render(host, cols, rows, now_ms))
    }

    fn collect_domains(&self, host: &dyn Host) -> Vec<DomainRow> {
        let mut rows = vec![
            DomainRow { id: 0, name: "kernel/BOOT_DAG".into(), pku_key: 0, pkru: "0x00000000", caps: "ROOT_SEAL, PAGE_TABLE", ring_used: 4, state: "sealed".into() },
            DomainRow { id: 1, name: "sext (pager)".into(), pku_key: 1, pkru: "0x55555550", caps: "SLOT_SEXT, PagerMapping", ring_used: 12, state: "ready".into() },
            DomainRow { id: 2, name: "sexfiles".into(), pku_key: 2, pkru: "0x55555540", caps: "SLOT_FILES, NVMe, Mount", ring_used: 18, state: "ready".into() },
            DomainRow { id: 3, name: "silk-shell".into(), pku_key: 3, pkru: "0x55555500", caps: "RecordPool, +launch, UiIR", ring_used: 9, state: "ready".into() },
            DomainRow { id: 4, name: "sexdisplay".into(), pku_key: 4, pkru: "0x55555400", caps: "SLOT_DISPLAY, Scanout", ring_used: 6, state: "ready".into() },
            DomainRow { id: 5, name: "whorl (console)".into(), pku_key: 5, pkru: "0x55555000", caps: "CONSOLE_WAKE, +pkg, +tether", ring_used: 3, state: "ready".into() },
        ];
        for (i, p) in host.processes().into_iter().enumerate() {
            let key = ((6 + i) % 15) as u8;
            rows.push(DomainRow {
                id: p.pid,
                name: p.name,
                pku_key: key,
                pkru: "0x555555FC",
                caps: "+launch, RUN_STDIO",
                ring_used: ((p.pid as u16) * 3) % 64,
                state: p.state,
            });
        }
        if !self.filter.is_empty() {
            let f = self.filter.to_lowercase();
            rows.retain(|r| r.name.to_lowercase().contains(&f) || r.caps.to_lowercase().contains(&f));
        }
        rows
    }

    pub fn render(&mut self, host: &dyn Host, cols: usize, rows: usize, _now_ms: u64) -> String {
        let cols = cols.max(40);
        let rows = rows.max(12);
        let mut out = String::from("\x1b[H\x1b[2J");
        let domains = self.collect_domains(host);
        if !domains.is_empty() && self.selected >= domains.len() {
            self.selected = domains.len() - 1;
        }

        let badge = format!("{} {} | Tab: view | /: filter | q: quit", spinner(self.frame), self.tab.label());
        out.push_str(&box_top("captop · SexOS SASOS & PKU Inspector", &badge, cols, BORDER, ROSE, CYAN));
        out.push('\n');

        let sys_line = match host.sys_info() {
            Value::Record(r) => {
                let os = r.get("os").map(|v| v.to_text()).unwrap_or_else(|| "SexOS".into());
                let arch = r.get("arch").map(|v| v.to_text()).unwrap_or_else(|| "x86_64".into());
                format!("Mode: GLOBAL_VAS (single translation) | OS: {} ({}) | Domains: {}", os, arch, domains.len())
            }
            _ => format!("Mode: GLOBAL_VAS (single translation) | Domains: {}", domains.len()),
        };
        let mut hdr = String::new();
        push_fg(&mut hdr, FROST);
        hdr.push_str(&sys_line);
        hdr.push_str("\x1b[0m");
        out.push_str(&box_row(&hdr, cols, BORDER));
        out.push('\n');

        let mut col_hdr = String::new();
        push_fg(&mut col_hdr, AMBER);
        match self.tab {
            CapTab::Domains => {
                let _ = write!(col_hdr, "{:<6} {:<22} {:<5} {:<12} {:<28} {}", "PD", "DOMAIN", "PKU", "PKRU", "CAPABILITIES", "STATE");
            }
            CapTab::Capabilities => {
                let _ = write!(col_hdr, "{:<6} {:<22} {:<30} {}", "PD", "DOMAIN", "GRANTED CAPS", "REVOCATION");
            }
            CapTab::IpcRings => {
                let _ = write!(col_hdr, "{:<6} {:<22} {:<16} {:<16} {}", "PD", "DOMAIN", "INBOUND (256)", "REPLY CREDITS", "STATE");
            }
        }
        col_hdr.push_str("\x1b[0m");
        out.push_str(&box_row(&col_hdr, cols, BORDER));
        out.push('\n');

        let body_rows = rows.saturating_sub(6);
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + body_rows {
            self.scroll = self.selected + 1 - body_rows;
        }

        for idx in 0..body_rows {
            let di = self.scroll + idx;
            let mut line = String::new();
            if let Some(d) = domains.get(di) {
                let sel = di == self.selected;
                if sel {
                    push_bg(&mut line, SEL_BG);
                    push_fg(&mut line, FROST);
                } else {
                    push_fg(&mut line, MUTE);
                }
                match self.tab {
                    CapTab::Domains => {
                        let _ = write!(line, "{:<6} ", d.id);
                        if !sel { push_fg(&mut line, CYAN); }
                        let _ = write!(line, "{:<22} ", truncate_str(&d.name, 22));
                        if !sel { push_fg(&mut line, LAVENDER); }
                        let _ = write!(line, "k{:<4} ", d.pku_key);
                        if !sel { push_fg(&mut line, MUTE); }
                        let _ = write!(line, "{:<12} ", d.pkru);
                        if !sel { push_fg(&mut line, EMERALD); }
                        let _ = write!(line, "{:<28} ", truncate_str(d.caps, 28));
                        let _ = write!(line, "{}", d.state);
                    }
                    CapTab::Capabilities => {
                        let _ = write!(line, "{:<6} {:<22} {:<30} gen=1 (BOOT_DAG)", d.id, truncate_str(&d.name, 22), truncate_str(d.caps, 30));
                    }
                    CapTab::IpcRings => {
                        let _ = write!(line, "{:<6} {:<22} {:>3}/256 slots     {:>2}/32 credits   {}", d.id, truncate_str(&d.name, 22), d.ring_used, (d.ring_used / 4).min(32), d.state);
                    }
                }
                line.push_str("\x1b[0m");
            }
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        let footer = if self.filtering {
            format!("Filter: {}_", self.filter)
        } else if !self.filter.is_empty() {
            format!("Filter: '{}' (c to clear)", self.filter)
        } else {
            String::from("j/k: select | Tab: switch Domains/Caps/IPC | /: filter | q: exit")
        };
        out.push_str(&box_bot(&footer, cols, BORDER, MUTE));
        out
    }
}

fn truncate_str(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
