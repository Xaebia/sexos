// SPDX-License-Identifier: GPL-3.0-only
//! The installer link's state, one line in `/system/tether.link` (`sex_pdx::fs::TETHER_LINK`).
//!
//! The installer link is Whorl's text tether to `tether_host.py` (port 7177): test images
//! and `update` arrive over it. Only one Whorl window may hold it at a time, because the
//! Mac takes the newest connection and drops the older one. The window holding it writes
//! this line when the state changes and every [`HEARTBEAT_MS`] while it is running:
//!
//! ```text
//! SEXOS-TETHER-LINK 1 owner=12 at=81234 state=up to=192.168.1.236 port=7177 tries=0
//! ```
//!
//! `owner` is the Whorl window's program (its target), `at` the boot clock (ms) of the
//! write. A Whorl window that opens later reads it: a fresh line from another window that
//! is up, connecting or retrying means that window holds the link, so it waits; a line
//! older than [`STALE_MS`] means the holder is gone (its window closed), so the new window
//! picks the saved tether back up. `state=off` means the person typed `tether off`, and
//! nothing starts it again until they ask. The Tether app shows the same line.
//!
//! The line is padded with spaces to [`RECORD_BYTES`], so a rewrite never needs the file
//! cut first.

/// The record's fixed length (spaces pad it; the last byte is `\n`).
pub const RECORD_BYTES: usize = 160;
/// The holder rewrites the line at least this often while the link runs.
pub const HEARTBEAT_MS: u64 = 10_000;
/// A line not rewritten for this long: its window is gone.
pub const STALE_MS: u64 = 30_000;

const MAGIC: &[u8] = b"SEXOS-TETHER-LINK 1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Connected: commands from the Mac run.
    Up,
    /// The first attempt (or a new address) is under way.
    Connecting,
    /// The Mac did not answer: trying again by itself.
    Retrying,
    /// Asking the network where the Mac went (UDP 7176).
    Searching,
    /// Ended by itself (an error it does not retry): another window may take it over.
    Ended,
    /// The person typed `tether off`: stays off until they ask again.
    Off,
}

impl State {
    pub const fn word(self) -> &'static str {
        match self {
            State::Up => "up",
            State::Connecting => "connecting",
            State::Retrying => "retrying",
            State::Searching => "searching",
            State::Ended => "ended",
            State::Off => "off",
        }
    }
    fn from_word(w: &[u8]) -> Option<Self> {
        Some(match w {
            b"up" => State::Up,
            b"connecting" => State::Connecting,
            b"retrying" => State::Retrying,
            b"searching" => State::Searching,
            b"ended" => State::Ended,
            b"off" => State::Off,
            _ => return None,
        })
    }
    /// A window in this state holds the link (others leave it alone).
    pub const fn holds(self) -> bool { matches!(self, State::Up | State::Connecting | State::Retrying | State::Searching) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Link<'a> {
    pub owner: u32,
    pub at: u64,
    pub state: State,
    /// Empty while searching for a Mac with no address yet.
    pub host: &'a [u8],
    pub port: u16,
    /// Connect attempts so far in this run (0 once up).
    pub tries: u16,
}

impl Link<'_> {
    /// Written less than [`STALE_MS`] ago on this boot's clock. A line from an earlier
    /// boot (written later on its clock than now) is not fresh.
    pub fn fresh(&self, now: u64) -> bool { self.at <= now && now - self.at < STALE_MS }
    /// Another window holds the link now: `me` must not start one of its own.
    pub fn held_by_other(&self, me: u32, now: u64) -> bool { self.owner != me && self.state.holds() && self.fresh(now) }
    /// `tether off` was typed on this boot: a new window does not start the saved tether.
    pub fn turned_off(&self, now: u64) -> bool { self.state == State::Off && self.at <= now }
}

/// How the Tether app colours the installer link's line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone { Good, Busy, Bad, Off }

/// The installer link in a few words for the Tether app (`None`: no record yet).
pub fn describe(link: Option<&Link>, now: u64) -> (Tone, alloc::string::String) {
    use alloc::format;
    let Some(l) = link else {
        return (Tone::Bad, "Installer link: not started (type tether in Whorl)".into());
    };
    let to = if l.host.is_empty() { alloc::string::String::from("the Mac") } else {
        format!("{}:{}", core::str::from_utf8(l.host).unwrap_or("?"), l.port)
    };
    if l.state.holds() && !l.fresh(now) {
        return (Tone::Bad, "Installer link: down, its Whorl window closed; the next Whorl window picks it up".into());
    }
    match l.state {
        State::Up => (Tone::Good, format!("Installer link: up to {}", to)),
        State::Connecting => (Tone::Busy, format!("Installer link: connecting to {}", to)),
        State::Retrying => (Tone::Busy, format!("Installer link: {} not answering, retrying (try {})", to, l.tries)),
        State::Searching => (Tone::Busy, "Installer link: searching this network for the Mac".into()),
        State::Ended => (Tone::Bad, format!("Installer link: ended ({}); type tether in Whorl", to)),
        State::Off => (Tone::Off, "Installer link: off (tether off); type tether in Whorl to start it".into()),
    }
}

struct Out<'a> { buf: &'a mut [u8], len: usize }
impl Out<'_> {
    fn put(&mut self, b: &[u8]) {
        let n = b.len().min(self.buf.len().saturating_sub(self.len + 1));
        self.buf[self.len..self.len + n].copy_from_slice(&b[..n]);
        self.len += n;
    }
    fn num(&mut self, mut v: u64) {
        let mut d = [0u8; 20];
        let mut i = d.len();
        loop { i -= 1; d[i] = b'0' + (v % 10) as u8; v /= 10; if v == 0 { break; } }
        self.put(&d[i..]);
    }
}

/// The record for `link`, padded to [`RECORD_BYTES`]. A host with spaces or one too long
/// to fit is written as `-` (no address).
pub fn format(link: &Link, out: &mut [u8; RECORD_BYTES]) {
    let mut o = Out { buf: out, len: 0 };
    o.put(MAGIC);
    o.put(b" owner="); o.num(link.owner as u64);
    o.put(b" at="); o.num(link.at);
    o.put(b" state="); o.put(link.state.word().as_bytes());
    o.put(b" to=");
    let host_ok = !link.host.is_empty() && link.host.len() <= 64 && link.host.iter().all(|b| b.is_ascii_graphic());
    o.put(if host_ok { link.host } else { b"-" });
    o.put(b" port="); o.num(link.port as u64);
    o.put(b" tries="); o.num(link.tries as u64);
    let len = o.len;
    out[len..RECORD_BYTES - 1].fill(b' ');
    out[RECORD_BYTES - 1] = b'\n';
}

/// Reads a record; `None` for anything else (an empty or foreign file).
pub fn parse(data: &[u8]) -> Option<Link<'_>> {
    let line = data.split(|b| *b == b'\n').next()?;
    let rest = line.strip_prefix(MAGIC)?;
    let (mut owner, mut at, mut state, mut host, mut port, mut tries) = (None, None, None, &b""[..], 0u16, 0u16);
    for word in rest.split(|b| *b == b' ').filter(|w| !w.is_empty()) {
        let eq = word.iter().position(|b| *b == b'=')?;
        let (key, value) = (&word[..eq], &word[eq + 1..]);
        match key {
            b"owner" => owner = Some(number(value)? as u32),
            b"at" => at = Some(number(value)?),
            b"state" => state = Some(State::from_word(value)?),
            b"to" => host = if value == b"-" { b"" } else { value },
            b"port" => port = number(value)?.min(u16::MAX as u64) as u16,
            b"tries" => tries = number(value)?.min(u16::MAX as u64) as u16,
            _ => {}
        }
    }
    Some(Link { owner: owner?, at: at?, state: state?, host, port, tries })
}

fn number(v: &[u8]) -> Option<u64> {
    if v.is_empty() || v.len() > 19 || !v.iter().all(u8::is_ascii_digit) { return None; }
    Some(v.iter().fold(0u64, |n, b| n * 10 + (*b - b'0') as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(state: State, at: u64) -> Link<'static> {
        Link { owner: 12, at, state, host: b"192.168.1.236", port: 7177, tries: 3 }
    }

    #[test]
    fn record_round_trips_and_is_fixed_length() {
        let mut buf = [0u8; RECORD_BYTES];
        format(&link(State::Retrying, 81_234), &mut buf);
        assert_eq!(buf[RECORD_BYTES - 1], b'\n');
        assert!(buf.starts_with(b"SEXOS-TETHER-LINK 1 owner=12 at=81234 state=retrying to=192.168.1.236 port=7177 tries=3 "));
        assert_eq!(parse(&buf), Some(link(State::Retrying, 81_234)));
    }

    #[test]
    fn searching_with_no_address_writes_a_dash() {
        let mut buf = [0u8; RECORD_BYTES];
        format(&Link { owner: 25, at: 9, state: State::Searching, host: b"", port: 7177, tries: 0 }, &mut buf);
        let back = parse(&buf).unwrap();
        assert_eq!(back.host, b"");
        assert_eq!(back.state, State::Searching);
    }

    #[test]
    fn who_holds_the_link() {
        let up = link(State::Up, 100_000);
        assert!(up.held_by_other(25, 105_000), "a fresh line from window 12 holds it");
        assert!(!up.held_by_other(12, 105_000), "a window never waits for itself");
        assert!(!up.held_by_other(25, 100_000 + STALE_MS), "the holder's window closed: take it over");
        assert!(!up.held_by_other(25, 50_000), "a line from an earlier boot holds nothing");
        assert!(!link(State::Ended, 100_000).held_by_other(25, 101_000));
        assert!(link(State::Off, 100_000).turned_off(400_000), "off stays off on this boot");
        assert!(!link(State::Off, 100_000).turned_off(50_000), "but not after a restart");
    }

    #[test]
    fn the_tether_app_words() {
        let up = link(State::Up, 1_000);
        assert_eq!(describe(Some(&up), 2_000), (Tone::Good, "Installer link: up to 192.168.1.236:7177".into()));
        assert_eq!(describe(Some(&up), 1_000 + STALE_MS).0, Tone::Bad);
        assert_eq!(describe(Some(&link(State::Retrying, 1_000)), 2_000).0, Tone::Busy);
        assert_eq!(describe(Some(&link(State::Off, 1_000)), 900_000).0, Tone::Off);
        assert_eq!(describe(None, 5).0, Tone::Bad);
    }

    #[test]
    fn foreign_or_damaged_text_is_not_a_record() {
        assert_eq!(parse(b""), None);
        assert_eq!(parse(b"192.168.1.236:7177\n"), None);
        assert_eq!(parse(b"SEXOS-TETHER-LINK 1 owner=x at=1 state=up"), None);
        assert_eq!(parse(b"SEXOS-TETHER-LINK 1 owner=1 at=1 state=sideways"), None);
    }
}
