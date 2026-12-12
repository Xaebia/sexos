// SPDX-License-Identifier: GPL-3.0-only
//! Target URI and CLI argument parser for Lurk remote desktop sessions.
//!
//! Primary native fast path:
//! - `sxrd://HOST[:PORT]` (default port `7178`, raw `SXRD`/`SXIN`)
//! - `x9://HOST[:PORT]` (default port `7178`, `SXP9`-multiplexed `SXRD`/`SXIN`)
//! - `HOST[:PORT]` (bare target: `SXRD`/`X9` primary, default port `7178`;
//!   only activates legacy RFB if the peer explicitly greets with `RFB `)
//!
//! Explicit legacy VNC/RFB fallback:
//! - `--rfb HOST[:PORT] [PASSWORD]`
//! - `rfb://HOST[:PORT] [PASSWORD]`
//! - `vnc://HOST[:PORT] [PASSWORD]`

use crate::sxrd::{SxrdFraming, DEFAULT_PORT as SXRD_DEFAULT_PORT};

/// Default TCP port for legacy VNC/RFB servers.
pub const RFB_DEFAULT_PORT: u16 = 5900;

/// Selected remote desktop transport protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    /// Strict native SexOS `SXRD` + `SXIN` fast path (no legacy RFB/DES).
    Sxrd(SxrdFraming),
    /// Native `SXRD`/`X9` primary fast path for bare `HOST[:PORT]` targets;
    /// falls back to legacy RFB only if the peer greets with `b"RFB "`.
    SxrdPrimary,
    /// Explicit legacy VNC/RFB 3.8 fallback (`--rfb`, `rfb://`, `vnc://`).
    Rfb,
}

/// Parsed connection target returned by [`parse_args`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target<'a> {
    pub transport: Transport,
    pub host: &'a [u8],
    pub port: u16,
    pub password: Option<&'a [u8]>,
}

/// Parses whitespace-separated Lurk CLI arguments (`args`) into a [`Target`].
pub fn parse_args<'a>(args: &'a [u8]) -> Option<Target<'a>> {
    let mut words = args.split(|b| *b == b' ' || *b == b'\t').filter(|w| !w.is_empty());
    let first = words.next()?;

    let (flag_mode, raw_target) = match first {
        b"--rfb" => (Some(Transport::Rfb), words.next()?),
        b"--sxrd" => (Some(Transport::Sxrd(SxrdFraming::Raw)), words.next()?),
        b"--x9" => (Some(Transport::Sxrd(SxrdFraming::Sxp9)), words.next()?),
        _ if first.starts_with(b"-") => return None,
        _ => (None, first),
    };

    let password = words.next();
    if words.next().is_some() {
        return None;
    }

    let (scheme_mode, authority_with_path) = if let Some(rest) = strip_scheme(raw_target, b"sxrd://") {
        (Some(Transport::Sxrd(SxrdFraming::Raw)), rest)
    } else if let Some(rest) = strip_scheme(raw_target, b"x9://") {
        (Some(Transport::Sxrd(SxrdFraming::Sxp9)), rest)
    } else if let Some(rest) = strip_scheme(raw_target, b"rfb://") {
        (Some(Transport::Rfb), rest)
    } else if let Some(rest) = strip_scheme(raw_target, b"vnc://") {
        (Some(Transport::Rfb), rest)
    } else if raw_target.windows(3).any(|w| w == b"://") {
        // Unknown scheme.
        return None;
    } else {
        (None, raw_target)
    };

    // Reject conflicting flag + scheme (e.g. `--rfb sxrd://...`).
    let explicit_mode = match (flag_mode, scheme_mode) {
        (Some(a), Some(b)) if a != b => return None,
        (Some(a), _) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    // Native SXRD/X9 uses capability/Tether auth rather than weak DES passwords.
    if matches!(explicit_mode, Some(Transport::Sxrd(_))) && password.is_some() {
        return None;
    }

    // Strip optional trailing `/path` from URI targets.
    let authority = match authority_with_path.iter().position(|b| *b == b'/') {
        Some(idx) => &authority_with_path[..idx],
        None => authority_with_path,
    };

    let (host, raw_port) = split_host_port(authority)?;
    if host.is_empty() {
        return None;
    }

    let transport = match explicit_mode {
        Some(t) => t,
        None if password.is_some() => Transport::Rfb,
        None if raw_port.is_some_and(|p| p < 100) => Transport::Rfb,
        None => Transport::SxrdPrimary,
    };

    let port = match (transport, raw_port) {
        (Transport::Rfb, Some(n)) if n < 100 => RFB_DEFAULT_PORT.checked_add(n)?,
        (Transport::Rfb, Some(n)) => n,
        (Transport::Rfb, None) => RFB_DEFAULT_PORT,
        (Transport::Sxrd(_) | Transport::SxrdPrimary, Some(0)) => return None,
        (Transport::Sxrd(_) | Transport::SxrdPrimary, Some(n)) => n,
        (Transport::Sxrd(_) | Transport::SxrdPrimary, None) => SXRD_DEFAULT_PORT,
    };

    Some(Target {
        transport,
        host,
        port,
        password,
    })
}

fn strip_scheme<'a>(input: &'a [u8], prefix: &[u8]) -> Option<&'a [u8]> {
    if input.len() < prefix.len() {
        return None;
    }
    if input[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&input[prefix.len()..])
    } else {
        None
    }
}

fn split_host_port(authority: &[u8]) -> Option<(&[u8], Option<u16>)> {
    if let Some(rest) = authority.strip_prefix(b"[") {
        let end = rest.iter().position(|b| *b == b']')?;
        let host = &rest[..end];
        let port = match rest.get(end + 1..)? {
            b"" => None,
            tail => Some(parse_u16(tail.strip_prefix(b":")?)?),
        };
        return Some((host, port));
    }

    match authority.iter().rposition(|b| *b == b':') {
        Some(i) if authority.iter().filter(|b| **b == b':').count() == 1 => {
            let port = parse_u16(&authority[i + 1..])?;
            Some((&authority[..i], Some(port)))
        }
        _ => Some((authority, None)),
    }
}

fn parse_u16(bytes: &[u8]) -> Option<u16> {
    if bytes.is_empty() {
        return None;
    }
    core::str::from_utf8(bytes).ok()?.parse::<u16>().ok()
}
