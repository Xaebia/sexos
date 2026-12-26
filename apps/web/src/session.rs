// SPDX-License-Identifier: GPL-3.0-only
//! Crash-safe atomic session restore (`Kaleidoscope/session.json` + `.previous`
//! recovery + legacy `session.tsv` migration).
//!
//! Persists open tab URLs, navigation stacks (`history` + `forward`), scroll offsets,
//! pinned state, tab groups, and isolated per-tab container/origin metadata.
//! Private/incognito tabs and the side panel are strictly excluded.

use super::{profile::Jarbox, tabs::Tab, Browser};
use alloc::vec::Vec;
use sex_app::files;
use sex_web::session::{canonical_origin, Kept, Session, MAX_STACK};
use super::state_file;

/// Most a session file may be.
const MAX: usize = 256 << 10;
const SESSION_JSON: &str = "Kaleidoscope/session.json";
const SESSION_JSON_PREV: &str = "Kaleidoscope/session.json.previous";
const SESSION_TSV: &str = "Kaleidoscope/session.tsv";

impl Browser {
    /// The window as it stands, without private tabs or the side panel.
    fn session(&self) -> Session {
        let mut s = Session { groups: self.groups.clone(), ..Default::default() };
        for i in 0..self.strip_len() {
            let (jarbox, url, title, scroll, history, forward) = if i == self.active {
                (self.jarbox, &self.url, &self.page.title, self.scroll, &self.history, &self.forward)
            } else {
                (self.tabs[i].jarbox, &self.tabs[i].url, &self.tabs[i].title, self.tabs[i].scroll, &self.tabs[i].history, &self.tabs[i].forward)
            };
            if jarbox == Jarbox::Private || url.is_empty() || url == "about:blank" { continue; }
            if i == self.active { s.shown = s.tabs.len(); }
            let container = if let Jarbox::Container(n) = jarbox { n } else { 0 };
            s.tabs.push(Kept {
                group: self.tabs[i].group,
                container,
                url: url.clone(),
                title: title.clone(),
                scroll,
                pinned: self.tabs[i].pinned,
                origin: canonical_origin(url),
                history: history.iter().rev().take(MAX_STACK).rev().cloned().collect(),
                forward: forward.iter().rev().take(MAX_STACK).rev().cloned().collect(),
            });
        }
        s
    }

    /// Atomically persists the window's non-private tabs to `Kaleidoscope/session.json`.
    pub(super) fn save_session(&mut self) {
        if !self.keep_session || self.in_frame.is_some() { return; }
        let json_text = self.session().to_json();
        if json_text == self.session_saved { return; }
        let _ = files::mkdir(&mut self.window, b"Kaleidoscope");
        if state_file::replace(&mut self.window, SESSION_JSON, json_text.as_bytes()) {
            sex_pdx::serial_record!(
                "[web.session.saved] tabs={} bytes={}",
                self.session().tabs.len(),
                json_text.len()
            );
            self.session_saved = json_text;
        }
    }

    /// Restores kept tabs with stack, scroll offset, pinned state, and isolated per-tab
    /// origins. Recovers from `.previous` if primary JSON is corrupted; returns `false`
    /// cleanly on upgraded machines with no prior session file.
    pub(super) fn restore_session(&mut self) -> bool {
        let primary = state_file::read(&mut self.window, SESSION_JSON, MAX as u64);
        let backup = state_file::read(&mut self.window, SESSION_JSON_PREV, MAX as u64);
        let legacy = if primary.is_none() && backup.is_none() {
            state_file::read(&mut self.window, SESSION_TSV, MAX as u64)
        } else {
            None
        };
        let s = Session::recover(primary.as_deref(), backup.as_deref(), legacy.as_deref());
        if s.tabs.is_empty() { return false; }

        self.tabs.clear();
        let boxes: Vec<Jarbox> = s.tabs.iter().map(|k| {
            if k.container == 0 { Jarbox::Own } else { Jarbox::Container(k.container) }
        }).collect();
        let plan = s.restore_plan();
        for ((k, &jarbox), &eager) in s.tabs.iter().zip(boxes.iter()).zip(plan.iter()) {
            let mut t = Tab::blank(self);
            (t.jar, t.storage) = self.profile.store(&mut self.window, jarbox, super::wall());
            t.jarbox = jarbox;
            t.group = k.group;
            t.pinned = k.pinned;
            t.url = k.url.clone();
            t.title = k.title.clone();
            t.history = k.history.clone();
            t.forward = k.forward.clone();
            t.scroll = k.scroll;
            // Every tab waits for its first showing; the shown one is opened or shown below.
            t.restore = Some(k.url.clone());
            t.restore_scroll = (k.scroll > 0).then_some(k.scroll);
            self.tab_isolation.note_tab_origin(t.id, &k.origin, 8 * 1024 * 1024, eager);
            self.tabs.push(t);
        }
        self.groups = s.groups.clone();
        self.active = 0;
        let first = &s.tabs[0];
        self.jarbox = boxes[0];
        (self.jar, self.storage) = self.profile.store(&mut self.window, boxes[0], super::wall());
        self.tabs[0].restore = None;
        let first_scroll = self.tabs[0].restore_scroll.take();
        self.history = first.history.clone();
        self.forward = first.forward.clone();
        web_record!(
            "[web.session.restored] tabs={} groups={} shown={} pinned={}",
            s.tabs.len(),
            s.groups.len(),
            s.shown,
            s.tabs.iter().filter(|t| t.pinned).count()
        );
        if s.shown == 0 {
            self.open(&first.url, false);
            if let Some(y) = first_scroll {
                self.scroll = y.clamp(0, self.max_scroll());
                self.draw();
            }
        } else {
            // The first tab waits too: its page loads when shown.
            self.tabs[0].restore = Some(first.url.clone());
            self.tabs[0].restore_scroll = first_scroll;
            self.url = first.url.clone();
            self.page.title = first.title.clone();
            self.show_tab(s.shown);
        }
        self.session_saved = self.session().to_json();
        true
    }
}
