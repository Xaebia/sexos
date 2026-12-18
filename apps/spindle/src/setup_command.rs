// SPDX-License-Identifier: GPL-3.0-only
//! `setup`: remote/local first-boot setup assistant control (`setup.done` / `setup.later`).
//!
//! `setup later` sets `setup.later = 1` in Files (`sex_pdx::config`), deferring first-boot
//! OOBE without resetting any existing settings. `setup status` queries `setup.done` and
//! `setup.later`. When Tether is configured, `auto_defer_tether()` silently sets
//! `setup.later = 1` so headless/remote-tethered machines never block on OOBE.
#[cfg(not(test))]
use sex_pdx::config::{self as cfg, schema::id};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Later,
    Status,
    Usage,
}

pub fn parse_action(args: &[u8]) -> Action {
    let mut words = args.split(|b| b.is_ascii_whitespace()).filter(|w| !w.is_empty());
    match (words.next(), words.next()) {
        (Some(b"later"), None) => Action::Later,
        (None, _) | (Some(b"status"), None) => Action::Status,
        _ => Action::Usage,
    }
}

pub const USAGE: &[u8] = b"Use: setup [later | status]";

#[cfg(not(test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waiting {
    Nothing,
    Later,
    SilentLater,
    StatusDone,
    StatusLater { done: i32 },
}

#[cfg(not(test))]
pub struct Setup {
    waiting: Waiting,
    tether_deferred_sent: bool,
}

#[cfg(not(test))]
pub static mut SETUP: Setup = Setup {
    waiting: Waiting::Nothing,
    tether_deferred_sent: false,
};

#[cfg(not(test))]
fn ask(verb: u8, key: u16, value: i32) -> bool {
    let arg0 = cfg::request(verb, key);
    let arg1 = value as u32 as u64;
    sex_pdx::pdx_call_checked(sex_pdx::SLOT_STORAGE, cfg::OP, arg0, arg1, 0).is_ok()
}

#[cfg(not(test))]
impl Setup {
    pub fn start(&mut self, args: &[u8], sb: &mut crate::Scrollback) {
        match parse_action(args) {
            Action::Usage => sb.push(USAGE),
            Action::Later => {
                if ask(cfg::SET, id::SETUP_LATER, 1) {
                    self.waiting = Waiting::Later;
                    self.tether_deferred_sent = true;
                } else {
                    sb.push(b"setup: Files service is unreachable.");
                }
            }
            Action::Status => {
                if ask(cfg::GET, id::SETUP_DONE, 0) {
                    self.waiting = Waiting::StatusDone;
                } else {
                    sb.push(b"setup: Files service is unreachable.");
                }
            }
        }
    }

    /// Auto-defers first-boot OOBE (`setup.later = 1`) once when Tether is configured.
    pub fn auto_defer_tether(&mut self) {
        if self.tether_deferred_sent || self.waiting != Waiting::Nothing {
            return;
        }
        if ask(cfg::SET, id::SETUP_LATER, 1) {
            self.waiting = Waiting::SilentLater;
            self.tether_deferred_sent = true;
        }
    }

    /// Consumes a tagged `sex_pdx::config` reply from Files (`caller_pd == 11`).
    pub fn receive(&mut self, word: u64, sb: &mut crate::Scrollback) -> bool {
        if self.waiting == Waiting::Nothing {
            return false;
        }
        let Some(r) = cfg::Reply::decode(word) else {
            return false;
        };
        let waiting = core::mem::replace(&mut self.waiting, Waiting::Nothing);
        match waiting {
            Waiting::Nothing => false,
            Waiting::SilentLater => {
                sex_pdx::serial_record!(
                    "[spindle.setup.tether_defer] key={} value={} status={}",
                    r.key,
                    r.value,
                    r.status
                );
                true
            }
            Waiting::Later => {
                sex_pdx::serial_record!(
                    "[spindle.setup.later] key={} value={} status={}",
                    r.key,
                    r.value,
                    r.status
                );
                if r.status == cfg::OK {
                    sb.push(b"Setup deferred (setup.later = 1).");
                } else if r.status == cfg::NOT_SAVED {
                    sb.push(b"Setup deferred in memory (setup.later = 1; disk save failed).");
                } else {
                    sb.push(b"setup later: refused by Files.");
                }
                true
            }
            Waiting::StatusDone => {
                let done = if r.status == cfg::OK { r.value } else { -1 };
                if ask(cfg::GET, id::SETUP_LATER, 0) {
                    self.waiting = Waiting::StatusLater { done };
                } else {
                    sb.push(b"setup: failed to query setup.later.");
                }
                true
            }
            Waiting::StatusLater { done } => {
                let later = if r.status == cfg::OK { r.value } else { -1 };
                let mut line = [0u8; 64];
                let mut at = 0;
                for &b in b"setup: done=" {
                    line[at] = b;
                    at += 1;
                }
                line[at] = if done == 0 { b'0' } else if done > 0 { b'1' } else { b'?' };
                at += 1;
                for &b in b" later=" {
                    line[at] = b;
                    at += 1;
                }
                line[at] = if later == 0 { b'0' } else if later > 0 { b'1' } else { b'?' };
                at += 1;
                sb.push(&line[..at]);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_setup_later_status_and_usage() {
        assert_eq!(parse_action(b"later"), Action::Later);
        assert_eq!(parse_action(b"  later  "), Action::Later);
        assert_eq!(parse_action(b""), Action::Status);
        assert_eq!(parse_action(b"status"), Action::Status);
        assert_eq!(parse_action(b"later extra"), Action::Usage);
        assert_eq!(parse_action(b"reset"), Action::Usage);
    }
}
