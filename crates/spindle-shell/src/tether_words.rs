// SPDX-License-Identifier: GPL-3.0-only
//! The words of Whorl's `tether` command, as a person types them: addresses
//! (`HOST`, `HOST:PORT`, `HOST PORT`, IPv6 in brackets), the start and stop words, and a
//! refusal with a hint for a word that cannot be an address. Pure, so host tests hold
//! it to what a person means (2026-12-19: `tether end`, `tether leave` and `tether quit`
//! each tried to dial a computer of that name, and `tether 192.168.1.236 7177` only
//! printed the usage text).

/// The installer link's port (`scripts/tether_host.py`).
pub const DEFAULT_PORT: u16 = 7177;

/// `a.b.c.d` -> its four bytes.
pub fn numeric(host: &[u8]) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut parts = host.split(|b| *b == b'.');
    for slot in out.iter_mut() {
        let part = parts.next()?;
        if part.is_empty() || part.len() > 3 || !part.iter().all(u8::is_ascii_digit) { return None; }
        let value = part.iter().fold(0u32, |v, b| v * 10 + (*b - b'0') as u32);
        if value > 255 { return None; }
        *slot = value as u8;
    }
    if parts.next().is_some() { return None; }
    Some(out)
}

/// An IPv6 address in text (`fd00::1`, full or with one `::`).
pub fn numeric6(host: &[u8]) -> Option<[u8; 16]> {
    let groups = |part: &[u8], out: &mut [u16; 8]| -> Option<usize> {
        if part.is_empty() { return Some(0); }
        let mut n = 0;
        for g in part.split(|b| *b == b':') {
            if n == 8 || g.is_empty() || g.len() > 4 { return None; }
            let mut v = 0u16;
            for b in g { v = v << 4 | (*b as char).to_digit(16)? as u16; }
            out[n] = v; n += 1;
        }
        Some(n)
    };
    let (mut head, mut tail) = ([0u16; 8], [0u16; 8]);
    let words = match host.windows(2).position(|w| w == b"::") {
        Some(i) => {
            let (h, t) = (groups(&host[..i], &mut head)?, groups(&host[i + 2..], &mut tail)?);
            if h + t > 7 { return None; }
            let mut all = [0u16; 8];
            all[..h].copy_from_slice(&head[..h]);
            all[8 - t..].copy_from_slice(&tail[..t]);
            all
        }
        None => { if groups(host, &mut head)? != 8 { return None; } head }
    };
    let mut out = [0u8; 16];
    for (k, w) in words.iter().enumerate() { out[2 * k..2 * k + 2].copy_from_slice(&w.to_be_bytes()); }
    Some(out)
}

/// `HOST[:PORT]` -> (host, port). IPv6: `[ADDRESS]:PORT`, or a bare address (port 7177).
pub fn parse_target(arg: &[u8]) -> Option<(&[u8], u16)> {
    if let Some(rest) = arg.strip_prefix(b"[") {
        let close = rest.iter().position(|b| *b == b']')?;
        let port = match &rest[close + 1..] { b"" => DEFAULT_PORT, [b':', digits @ ..] => parse_port(digits)?, _ => return None };
        let host = &rest[..close];
        numeric6(host)?;
        return Some((host, port));
    }
    if arg.iter().filter(|b| **b == b':').count() > 1 { numeric6(arg)?; return Some((arg, DEFAULT_PORT)); }
    let (host, port) = match arg.iter().rposition(|b| *b == b':') {
        Some(i) => {
            let digits = &arg[i + 1..];
            if digits.is_empty() || digits.len() > 5 || !digits.iter().all(u8::is_ascii_digit) { return None; }
            let p = digits.iter().fold(0u32, |v, b| v * 10 + (*b - b'0') as u32);
            if !(1..=65535).contains(&p) { return None; }
            (&arg[..i], p as u16)
        }
        None => (arg, DEFAULT_PORT),
    };
    if host.is_empty() || host.len() > 127 || host.iter().any(|b| *b <= b' ') { return None; }
    Some((host, port))
}

pub fn parse_port(digits: &[u8]) -> Option<u16> {
    if digits.is_empty() || digits.len() > 5 || !digits.iter().all(u8::is_ascii_digit) { return None; }
    let p = digits.iter().fold(0u32, |v, b| v * 10 + (*b - b'0') as u32);
    if (1..=65535).contains(&p) { Some(p as u16) } else { None }
}


pub const SAID_MAX: usize = 136;

/// What a typed `tether ...` line asks for, once the everyday ways of saying it are
/// read the way a person means them (2026-12-19: `tether end`, `tether leave` and
/// `tether quit` each tried to connect to a computer of that name).
#[derive(Debug, PartialEq, Eq)]
pub enum Said {
    /// Run these bytes (written into the caller's buffer) as the command's arguments.
    Line(usize),
    Status,
    Help,
    Off,
    /// Bare `tether` with nothing running: the saved Mac, or a search.
    Saved,
    Bad(&'static str),
}

const OFF_WORDS: &[&[u8]] = &[b"off", b"stop", b"end", b"leave", b"quit", b"exit", b"disconnect", b"close", b"down", b"cancel"];
const START_WORDS: &[&[u8]] = &[b"connect", b"to", b"start", b"on", b"go", b"open", b"up", b"dial", b"reconnect", b"again"];
const SUBCOMMANDS: &[&[u8]] = &[b"find", b"listen", b"sweep", b"id", b"test-moved", b"input"];

/// Reads `args` (trimmed). `active`: a tether runs now. Accepts `HOST`, `HOST:PORT`,
/// `HOST PORT`, `connect HOST` (and its synonyms), and the stop words as `off`; a single
/// word that cannot be an address is refused with a hint instead of being dialled.
pub fn understand(args: &[u8], active: bool, out: &mut [u8; SAID_MAX]) -> Said {
    let idle_default = if active { Said::Status } else { Said::Saved };
    let lower = |w: &[u8]| -> [u8; 16] { let mut buf = [0u8; 16]; if w.len() <= 16 { for (d, c) in buf.iter_mut().zip(w) { *d = c.to_ascii_lowercase(); } } buf };
    let is = |w: &[u8], list: &[&[u8]]| -> bool { w.len() <= 16 && list.contains(&&lower(w)[..w.len()]) };
    let (mut first, mut rest) = word_at(args);
    if first.is_empty() { return idle_default; }
    if rest.is_empty() {
        if is(first, &[b"status", b"state", b"info"]) { return Said::Status; }
        if is(first, &[b"help", b"?", b"-h", b"--help", b"usage"]) { return Said::Help; }
        if is(first, OFF_WORDS) { return Said::Off; }
    }
    let mut body = trim(args);
    if is(first, START_WORDS) {
        if rest.is_empty() { return idle_default; }
        body = rest;
        (first, rest) = word_at(rest);
    }
    if is(first, SUBCOMMANDS) { return copy(body, out); }
    let (second, extra) = word_at(rest);
    if !extra.is_empty() { return Said::Bad("too many words; give one address, like 192.168.1.236 or 192.168.1.236:7177."); }
    if !second.is_empty() {
        // `HOST PORT`: the port after a space.
        let colons = first.iter().filter(|b| **b == b':').count();
        if parse_port(second).is_none() || first.contains(&b']') || colons == 1 {
            return Said::Bad("the second word should be a port number, like 7177.");
        }
        let v6 = colons > 1;
        let need = first.len() + second.len() + 1 + if v6 { 2 } else { 0 };
        if need > SAID_MAX { return Said::Bad("that address is too long."); }
        let mut k = 0;
        for part in [if v6 { &b"["[..] } else { b"" }, first, if v6 { b"]" } else { b"" }, b":", second] {
            out[k..k + part.len()].copy_from_slice(part);
            k += part.len();
        }
        return if parse_target(&out[..k]).is_some() && plausible(first) { Said::Line(k) } else { Said::Bad("that is not an address.") };
    }
    if !plausible(first) {
        return Said::Bad("that is not the Mac's address (an IP like 192.168.1.236, or a name with a dot).");
    }
    copy(first, out)
}

/// An address a person could mean: IPv4/IPv6 numbers, `localhost`, or a name with a dot
/// (`mac.local`). A bare word (`end`, `leave`) is not dialled.
/// The first word of `s` and what follows it (both trimmed).
fn word_at(s: &[u8]) -> (&[u8], &[u8]) {
    let s = trim(s);
    let end = s.iter().position(|b| b.is_ascii_whitespace()).unwrap_or(s.len());
    (&s[..end], trim(&s[end..]))
}

fn plausible(target: &[u8]) -> bool {
    let host = match parse_target(target) { Some((h, _)) => h, None => target };
    numeric(host).is_some() || numeric6(host).is_some() || host.eq_ignore_ascii_case(b"localhost")
        || (host.contains(&b'.') && host.iter().any(u8::is_ascii_alphabetic) && !host.starts_with(b".") && !host.ends_with(b"."))
}

fn copy(bytes: &[u8], out: &mut [u8; SAID_MAX]) -> Said {
    if bytes.len() > SAID_MAX { return Said::Bad("that is too long."); }
    out[..bytes.len()].copy_from_slice(bytes);
    Said::Line(bytes.len())
}


pub fn trim(mut s: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = s { s = rest; }
    while let [rest @ .., b' ' | b'\t'] = s { s = rest; }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(line: &str, active: bool) -> Result<String, Said> {
        let mut out = [0u8; SAID_MAX];
        match understand(line.as_bytes(), active, &mut out) {
            Said::Line(n) => Ok(String::from_utf8(out[..n].to_vec()).unwrap()),
            other => Err(other),
        }
    }

    #[test]
    fn an_address_alone_dials_port_7177() {
        assert_eq!(said("192.168.1.236", false).unwrap(), "192.168.1.236");
        assert_eq!(parse_target(b"192.168.1.236"), Some((&b"192.168.1.236"[..], 7177)));
        assert_eq!(said("  192.168.1.236:7278 ", false).unwrap(), "192.168.1.236:7278");
        assert_eq!(said("mac.local", false).unwrap(), "mac.local");
        assert_eq!(said("localhost", false).unwrap(), "localhost");
    }

    #[test]
    fn the_ways_people_type_it() {
        assert_eq!(said("192.168.1.236 7177", false).unwrap(), "192.168.1.236:7177");
        assert_eq!(said("connect 192.168.1.236", false).unwrap(), "192.168.1.236");
        assert_eq!(said("to 192.168.1.236 7278", false).unwrap(), "192.168.1.236:7278");
        assert_eq!(said("fd00::1 7177", false).unwrap(), "[fd00::1]:7177");
        assert_eq!(said("find", false).unwrap(), "find");
        assert_eq!(said("sweep 192.168.1.236 2 bulk", false).unwrap(), "sweep 192.168.1.236 2 bulk");
        assert_eq!(said("listen 7177", false).unwrap(), "listen 7177");
        assert_eq!(said("input off", true).unwrap(), "input off");
    }

    #[test]
    fn bare_and_start_words_mean_the_saved_mac() {
        assert_eq!(said("", false), Err(Said::Saved));
        assert_eq!(said("connect", false), Err(Said::Saved));
        assert_eq!(said("reconnect", false), Err(Said::Saved));
        assert_eq!(said("", true), Err(Said::Status));
        assert_eq!(said("status", false), Err(Said::Status));
        assert_eq!(said("help", true), Err(Said::Help));
    }

    #[test]
    fn stop_words_stop_it_and_are_never_dialled() {
        for w in ["off", "stop", "end", "leave", "quit", "Exit", "disconnect", "close"] {
            assert_eq!(said(w, true), Err(Said::Off), "{w}");
        }
    }

    #[test]
    fn a_word_that_cannot_be_an_address_gets_a_hint() {
        assert!(matches!(said("mac", false), Err(Said::Bad(_))));
        assert!(matches!(said("192.168.1", false), Err(Said::Bad(_))));
        assert!(matches!(said("192.168.1.236 port", false), Err(Said::Bad(_))));
        assert!(matches!(said("192.168.1.236:7177 7178", false), Err(Said::Bad(_))));
        assert!(matches!(said("a b c", false), Err(Said::Bad(_))));
    }
}
