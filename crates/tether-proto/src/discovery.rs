// SPDX-License-Identifier: GPL-3.0-only
//! Finding the Mac on the LAN when its address changed (DHCP gave it a new one).
//!
//! The host programs (`scripts/tether_host.py serve`, `tether-bridge serve`) bind UDP
//! [`DISCOVERY_PORT`] and
//! - broadcast a `HERE` line every few seconds, and
//! - answer each `FIND` line with a `HERE` line sent straight back to the asker.
//!
//! SexOS (Spindle's `tether`, the Tether app) asks only when its saved address stopped
//! answering: it binds the same port, broadcasts `FIND`, and takes the first `HERE` for
//! its service that [`accept`]s. It then connects there and saves the new address.
//!
//! Lines are plain ASCII, one per datagram, words separated by single spaces:
//!
//! ```text
//! SEXOS-TETHER-FIND 1 svc=spindle
//! SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=3f9c0a1b2c3d4e5f name=xmacbookm5
//! ```
//!
//! `id` is the host's own random name for itself (kept in `~/.sexos-tether-id` on the
//! Mac), so a second computer running the host script on the same network is never
//! taken for the saved one. Nothing here is secret: whoever can send broadcasts on the
//! LAN can also answer for the old address, so this adds no new way in (the Tether app
//! still pairs with its PIN; Spindle's tether stays a trusted-LAN tool).

/// UDP port the beacons and questions use (7177 is Spindle's tether, 7178/7179 Tether v2).
pub const DISCOVERY_PORT: u16 = 7176;
pub const FIND: &[u8] = b"SEXOS-TETHER-FIND";
pub const HERE: &[u8] = b"SEXOS-TETHER-HERE";
pub const VERSION: &[u8] = b"1";
/// Spindle's line tether (`tether HOST`, `tether_host.py serve`).
pub const SVC_SPINDLE: &[u8] = b"spindle";
/// The Tether app's v2 link (`tether-bridge serve`).
pub const SVC_APP: &[u8] = b"app";
pub const ID_MAX: usize = 32;
pub const NAME_MAX: usize = 63;
/// The longest line either side sends.
pub const LINE_MAX: usize = 160;

/// A host's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Here<'a> {
    pub svc: &'a [u8],
    pub port: u16,
    pub id: &'a [u8],
    pub name: &'a [u8],
}

fn word_ok(w: &[u8], max: usize) -> bool {
    !w.is_empty() && w.len() <= max && w.iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// An id is 1-32 of `[0-9a-z-]`.
pub fn id_ok(id: &[u8]) -> bool {
    !id.is_empty() && id.len() <= ID_MAX && id.iter().all(|b| b.is_ascii_digit() || b.is_ascii_lowercase() || *b == b'-')
}

fn trim_end(mut d: &[u8]) -> &[u8] {
    while let [rest @ .., b'\n' | b'\r' | b' ' | 0] = d { d = rest; }
    d
}

fn fields<'a>(d: &'a [u8], magic: &[u8]) -> Option<impl Iterator<Item = (&'a [u8], &'a [u8])> + Clone> {
    let d = trim_end(d);
    let mut words = d.split(|b| *b == b' ');
    if words.next()? != magic || words.next()? != VERSION { return None; }
    Some(words.filter_map(|w| {
        let eq = w.iter().position(|b| *b == b'=')?;
        Some((&w[..eq], &w[eq + 1..]))
    }))
}

fn port_of(digits: &[u8]) -> Option<u16> {
    if digits.is_empty() || digits.len() > 5 || !digits.iter().all(u8::is_ascii_digit) { return None; }
    let v = digits.iter().fold(0u32, |v, b| v * 10 + (*b - b'0') as u32);
    (1..=65535).contains(&v).then_some(v as u16)
}

/// A `HERE` line, or `None` for anything else (a `FIND`, our own echo, noise).
pub fn parse_here(d: &[u8]) -> Option<Here<'_>> {
    let (mut svc, mut port, mut id, mut name) = (None, None, None, &b""[..]);
    for (k, v) in fields(d, HERE)? {
        match k {
            b"svc" if word_ok(v, 16) => svc = Some(v),
            b"port" => port = port_of(v),
            b"id" if id_ok(v) => id = Some(v),
            b"name" if word_ok(v, NAME_MAX) => name = v,
            _ => {}
        }
    }
    Some(Here { svc: svc?, port: port?, id: id?, name })
}

/// A `FIND` line's service, if `d` is one.
pub fn parse_find(d: &[u8]) -> Option<&[u8]> {
    fields(d, FIND)?.find(|(k, _)| *k == b"svc").map(|(_, v)| v).filter(|v| word_ok(v, 16))
}

struct Out<'a> { buf: &'a mut [u8], at: usize }
impl Out<'_> {
    fn put(&mut self, b: &[u8]) {
        let n = b.len().min(self.buf.len().saturating_sub(self.at));
        self.buf[self.at..self.at + n].copy_from_slice(&b[..n]);
        self.at += n;
    }
    fn num(&mut self, v: u16) {
        let mut d = [0u8; 5];
        let mut n = 0;
        let mut v = v as u32;
        loop { d[n] = b'0' + (v % 10) as u8; n += 1; v /= 10; if v == 0 { break; } }
        d[..n].reverse();
        self.put(&d[..n]);
    }
}

/// Writes `FIND` for `svc` into `out`; the length.
pub fn write_find(svc: &[u8], out: &mut [u8]) -> usize {
    let mut o = Out { buf: out, at: 0 };
    o.put(FIND); o.put(b" "); o.put(VERSION); o.put(b" svc="); o.put(svc); o.put(b"\n");
    o.at
}

/// Writes `HERE` into `out`; the length. `name` may be empty (left out).
pub fn write_here(svc: &[u8], port: u16, id: &[u8], name: &[u8], out: &mut [u8]) -> usize {
    let mut o = Out { buf: out, at: 0 };
    o.put(HERE); o.put(b" "); o.put(VERSION); o.put(b" svc="); o.put(svc);
    o.put(b" port="); o.num(port); o.put(b" id="); o.put(id);
    if word_ok(name, NAME_MAX) { o.put(b" name="); o.put(name); }
    o.put(b"\n");
    o.at
}

/// `a.b.c.d`?
pub fn is_ipv4(host: &[u8]) -> bool {
    let mut n = 0;
    for part in host.split(|b| *b == b'.') {
        if part.is_empty() || part.len() > 3 || !part.iter().all(u8::is_ascii_digit) { return false; }
        if part.iter().fold(0u32, |v, b| v * 10 + (*b - b'0') as u32) > 255 { return false; }
        n += 1;
    }
    n == 4
}

/// True if `host` (what was typed or saved) names the computer called `name`: case
/// does not count, nor a `.local` or `.lan` ending or a final dot.
pub fn name_matches(name: &[u8], host: &[u8]) -> bool {
    fn stem(mut s: &[u8]) -> &[u8] {
        if let [rest @ .., b'.'] = s { s = rest; }
        for end in [&b".local"[..], b".lan", b".home"] {
            if s.len() > end.len() && s[s.len() - end.len()..].eq_ignore_ascii_case(end) { return &s[..s.len() - end.len()]; }
        }
        s
    }
    let (a, b) = (stem(name), stem(host));
    !a.is_empty() && a.eq_ignore_ascii_case(b)
}

/// Whether to take `here` for `svc`:
/// - a saved id must match exactly;
/// - with no id saved, a saved *name* must match the host's name;
/// - with neither (an old saved address and no id yet), any host of the service is taken:
///   the first time, the one Mac on the network.
pub fn accept(here: &Here<'_>, svc: &[u8], saved_id: &[u8], saved_host: &[u8]) -> bool {
    if here.svc != svc { return false; }
    if !saved_id.is_empty() { return here.id == saved_id; }
    let is_name = !saved_host.is_empty() && !is_ipv4(saved_host) && !saved_host.contains(&b':');
    if is_name { return name_matches(here.name, saved_host); }
    true
}

/// Writes `a.b.c.d` into `out`; the length.
pub fn write_ipv4(a: [u8; 4], out: &mut [u8]) -> usize {
    let mut o = Out { buf: out, at: 0 };
    for (k, b) in a.iter().enumerate() {
        if k > 0 { o.put(b"."); }
        o.num(*b as u16);
    }
    o.at
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn here_round_trips_and_find_is_not_here() {
        let mut buf = [0u8; LINE_MAX];
        let n = write_here(SVC_SPINDLE, 7177, b"3f9c0a1b2c3d4e5f", b"xmacbookm5", &mut buf);
        assert_eq!(&buf[..n], b"SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=3f9c0a1b2c3d4e5f name=xmacbookm5\n");
        let h = parse_here(&buf[..n]).unwrap();
        assert_eq!(h, Here { svc: b"spindle", port: 7177, id: b"3f9c0a1b2c3d4e5f", name: b"xmacbookm5" });
        let n = write_find(SVC_APP, &mut buf);
        assert_eq!(&buf[..n], b"SEXOS-TETHER-FIND 1 svc=app\n");
        assert_eq!(parse_here(&buf[..n]), None);
        assert_eq!(parse_find(&buf[..n]), Some(&b"app"[..]));
        assert_eq!(parse_find(b"SEXOS-TETHER-HERE 1 svc=app port=1 id=a"), None);
    }

    #[test]
    fn bad_lines_are_ignored() {
        for bad in [
            &b""[..], b"SEXOS-TETHER-HERE", b"SEXOS-TETHER-HERE 2 svc=spindle port=7177 id=ab",
            b"SEXOS-TETHER-HERE 1 svc=spindle port=0 id=ab", b"SEXOS-TETHER-HERE 1 svc=spindle port=70000 id=ab",
            b"SEXOS-TETHER-HERE 1 svc=spindle port=7177", b"SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=AB",
            b"SEXOS-TETHER-HERE 1 port=7177 id=ab", b"\xff\xfe",
        ] {
            assert_eq!(parse_here(bad), None, "{bad:?}");
        }
        // A bad name is left out, not fatal; CR/LF/NUL ends are trimmed.
        let h = parse_here(b"SEXOS-TETHER-HERE 1 svc=app port=7178 id=ab name=a/b\r\n\0").unwrap();
        assert_eq!((h.port, h.name), (7178, &b""[..]));
    }

    #[test]
    fn accept_rules() {
        let h = Here { svc: b"spindle", port: 7177, id: b"abc", name: b"XMacBookM5" };
        assert!(accept(&h, b"spindle", b"", b"192.168.1.177"));
        assert!(!accept(&h, b"app", b"", b"192.168.1.177"));
        assert!(accept(&h, b"spindle", b"abc", b"192.168.1.177"));
        assert!(!accept(&h, b"spindle", b"abd", b"192.168.1.177"));
        assert!(accept(&h, b"spindle", b"", b"xmacbookm5.local"));
        assert!(accept(&h, b"spindle", b"", b"xmacbookm5.lan."));
        assert!(!accept(&h, b"spindle", b"", b"zima.local"));
        assert!(accept(&h, b"spindle", b"", b"fd00::1"));
        assert!(accept(&h, b"spindle", b"", b""));
    }

    #[test]
    fn ipv4_text() {
        let mut b = [0u8; 16];
        let n = write_ipv4([192, 168, 1, 236], &mut b);
        assert_eq!(&b[..n], b"192.168.1.236");
        assert!(is_ipv4(b"192.168.1.236"));
        assert!(!is_ipv4(b"192.168.1"));
        assert!(!is_ipv4(b"192.168.1.256"));
        assert!(!is_ipv4(b"mac.local"));
    }
}
