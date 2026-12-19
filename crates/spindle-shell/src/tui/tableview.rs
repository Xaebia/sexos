// SPDX-License-Identifier: GPL-3.0-only
//! `tableview` (`lnav`): Interactive Structured Table & Log Explorer TUI.
//! Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use crate::formats;
use crate::host::Host;
use crate::path;
use crate::tui::widgets::{
    box_bot, box_row, box_top, push_bg, push_fg, AMBER, BORDER, CYAN, EMERALD, FROST, MUTE,
    ROSE, SEL_BG,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};
use crate::value::Value;

pub struct TableViewApp {
    title: String,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
    selected: usize,
    scroll: usize,
    filter: String,
    filtering: bool,
}

impl TableViewApp {
    pub fn new(host: &dyn Host, target: Option<&str>) -> Result<Self, String> {
        let Some(raw) = target else {
            return Err(String::from("usage: tableview <csv|tsv|json|log-file>"));
        };
        let abs = path::resolve(&host.cwd(), &host.home(), raw);
        let bytes = host.read_file(&abs)?;
        let text = core::str::from_utf8(&bytes).map_err(|_| String::from("file is not UTF-8 text"))?;

        let (columns, rows) = if abs.ends_with(".csv") {
            parse_structured(formats::from_csv(text, ',', true)?)
        } else if abs.ends_with(".tsv") {
            parse_structured(formats::from_csv(text, '\t', true)?)
        } else if abs.ends_with(".json") {
            parse_structured(formats::from_json(text)?)
        } else {
            let cols = alloc::vec![String::from("line"), String::from("text")];
            let r = text
                .lines()
                .enumerate()
                .map(|(i, l)| alloc::vec![format!("{}", i + 1), l.to_string()])
                .collect();
            (cols, r)
        };

        Ok(Self {
            title: abs,
            columns,
            rows,
            selected: 0,
            scroll: 0,
            filter: String::new(),
            filtering: false,
        })
    }

    pub fn init(&mut self, cols: usize, rows: usize) -> TuiOutput {
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(cols, rows));
        TuiOutput::frame(s)
    }

    pub fn key(&mut self, key: TuiKey, cols: usize, rows: usize) -> TuiOutput {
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
            return TuiOutput::frame(self.render(cols, rows));
        }

        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Up | TuiKey::Char('k') => self.selected = self.selected.saturating_sub(1),
            TuiKey::Down | TuiKey::Char('j') => self.selected = self.selected.saturating_add(1),
            TuiKey::Char('/') => self.filtering = true,
            TuiKey::Char('c') => {
                self.filter.clear();
                self.selected = 0;
            }
            _ => {}
        }
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn render(&mut self, cols: usize, rows: usize) -> String {
        let cols = cols.max(48);
        let rows = rows.max(12);
        let mut out = String::from("\x1b[H\x1b[2J");

        let filtered: Vec<&Vec<String>> = if self.filter.is_empty() {
            self.rows.iter().collect()
        } else {
            let f = self.filter.to_lowercase();
            self.rows.iter().filter(|r| r.iter().any(|c| c.to_lowercase().contains(&f))).collect()
        };
        if !filtered.is_empty() && self.selected >= filtered.len() {
            self.selected = filtered.len() - 1;
        } else if filtered.is_empty() {
            self.selected = 0;
        }

        let badge = format!("{} rows · {} cols", filtered.len(), self.columns.len());
        out.push_str(&box_top(&format!("tableview · {}", self.title), &badge, cols, BORDER, EMERALD, CYAN));
        out.push('\n');

        let col_w = ((cols.saturating_sub(6)) / self.columns.len().max(1)).clamp(8, 28);
        let mut hdr = String::new();
        push_fg(&mut hdr, AMBER);
        for c in &self.columns {
            let _ = write!(hdr, "{:<w$} ", trunc(c, col_w), w = col_w);
        }
        hdr.push_str("\x1b[0m");
        out.push_str(&box_row(&hdr, cols, BORDER));
        out.push('\n');

        let body_rows = rows.saturating_sub(5);
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + body_rows {
            self.scroll = self.selected + 1 - body_rows;
        }

        for r in 0..body_rows {
            let idx = self.scroll + r;
            let mut line = String::new();
            if let Some(row) = filtered.get(idx) {
                if idx == self.selected {
                    push_bg(&mut line, SEL_BG);
                    push_fg(&mut line, FROST);
                } else {
                    push_fg(&mut line, MUTE);
                }
                for cell in row.iter() {
                    let _ = write!(line, "{:<w$} ", trunc(cell, col_w), w = col_w);
                }
                line.push_str("\x1b[0m");
            }
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        let footer = if self.filtering {
            format!("Filter: {}_", self.filter)
        } else {
            String::from("j/k: row | /: filter | c: clear | q: quit")
        };
        out.push_str(&box_bot(&footer, cols, BORDER, ROSE));
        out
    }
}

fn parse_structured(val: Value) -> (Vec<String>, Vec<Vec<String>>) {
    match val {
        Value::List(items) => {
            let cols = Value::List(items.clone()).columns();
            if cols.is_empty() {
                let r = items.into_iter().map(|v| alloc::vec![v.to_text()]).collect();
                (alloc::vec![String::from("value")], r)
            } else {
                let r = items
                    .into_iter()
                    .map(|v| match v {
                        Value::Record(rec) => cols
                            .iter()
                            .map(|c| rec.get(c).map(|x| x.to_text()).unwrap_or_default())
                            .collect(),
                        other => alloc::vec![other.to_text()],
                    })
                    .collect();
                (cols, r)
            }
        }
        Value::Record(rec) => {
            let cols = alloc::vec![String::from("key"), String::from("value")];
            let r = rec.iter().map(|(k, v)| alloc::vec![k.clone(), v.to_text()]).collect();
            (cols, r)
        }
        other => (alloc::vec![String::from("value")], alloc::vec![alloc::vec![other.to_text()]]),
    }
}

fn trunc(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut o: String = s.chars().take(max.saturating_sub(1)).collect();
        o.push('…');
        o
    }
}
