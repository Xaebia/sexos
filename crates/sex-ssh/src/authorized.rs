// SPDX-License-Identifier: GPL-3.0-only
//! `authorized_keys` for SexOS's SSH server (sexgate).
//!
//! The format is OpenSSH's (`[options] type base64 [comment]`), so the same file works
//! on Linux, with one SexOS option on top: `caps="cap://... cap://..."` lists the only
//! capabilities a session logged in with that key receives. A key without `caps`
//! gets none: it can log in, but its session can reach nothing. There is no root and
//! no ambient user rights to fall back on.
//!
//! Understood options: `caps`, `command` (forced command), `no-pty`, `restrict`
//! (no PTY, no forwarding; SexOS never forwards anyway). Any other option makes the
//! line unusable, as OpenSSH does, rather than being silently ignored.
use crate::keys::unbase64;
use crate::wire::Reader;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorizedKey {
    /// The SSH public key blob (`string "ssh-ed25519" || string key`).
    pub blob: Vec<u8>,
    pub comment: String,
    /// `cap://` tokens the session is seeded with, in file order.
    pub caps: Vec<String>,
    /// A forced command: every exec, shell or subsystem request runs this instead.
    pub command: Option<String>,
    pub no_pty: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineError { pub line: usize, pub reason: &'static str }

/// Parses a whole file. Lines that cannot be used are returned as errors (1-based line
/// numbers) so the daemon can log them; the rest still work.
pub fn parse(text: &str) -> (Vec<AuthorizedKey>, Vec<LineError>) {
    let (mut keys, mut errors) = (Vec::new(), Vec::new());
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        match parse_line(line) { Ok(k) => keys.push(k), Err(reason) => errors.push(LineError { line: i + 1, reason }) }
    }
    (keys, errors)
}

fn parse_line(line: &str) -> Result<AuthorizedKey, &'static str> {
    let (options, rest) = if line.starts_with("ssh-") { ("", line) } else { split_options(line)? };
    let mut parts = rest.split_whitespace();
    let kind = parts.next().ok_or("no key")?;
    let b64 = parts.next().ok_or("no key")?;
    if kind != "ssh-ed25519" { return Err("only ssh-ed25519 keys are accepted"); }
    let blob = unbase64(b64).ok_or("key is not base64")?;
    let mut r = Reader::new(&blob);
    if r.string().ok() != Some(&b"ssh-ed25519"[..]) || r.string().map(|k| k.len()).ok() != Some(32) || !r.rest().is_empty() { return Err("key blob is not ssh-ed25519"); }
    let mut comment = String::new();
    for part in parts {
        if !comment.is_empty() { comment.push(' '); }
        comment.push_str(part);
    }
    let mut key = AuthorizedKey { blob, comment, caps: Vec::new(), command: None, no_pty: false };
    if !options.is_empty() {
        parse_options(options, &mut key)?;
    }
    Ok(key)
}

/// Splits `opts key...` where options may hold quoted spaces.
fn split_options(line: &str) -> Result<(&str, &str), &'static str> {
    let bytes = line.as_bytes();
    let mut quoted = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => quoted = !quoted,
            b' ' | b'\t' if !quoted => return Ok((&line[..i], line[i..].trim_start())),
            _ => {}
        }
    }
    Err("no key after the options")
}

fn parse_options(options: &str, key: &mut AuthorizedKey) -> Result<(), &'static str> {
    let bytes = options.as_bytes();
    let mut quoted = false;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => quoted = !quoted,
            b',' if !quoted => {
                if start < i {
                    if let Err(e) = apply_option(&options[start..i], key) {
                        // Preserve exact error precedence: an unterminated quote anywhere in
                        // options takes precedence over an earlier option error.
                        let mut q = quoted;
                        for &rem in &bytes[i + 1..] {
                            if rem == b'"' { q = !q; }
                        }
                        return Err(if q { "unterminated quote" } else { e });
                    }
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if quoted { return Err("unterminated quote"); }
    if start < options.len() {
        apply_option(&options[start..], key)?;
    }
    Ok(())
}

fn apply_option(opt: &str, key: &mut AuthorizedKey) -> Result<(), &'static str> {
    match opt.split_once('=') {
        Some((name, raw_val)) => {
            let inner = raw_val
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .ok_or("option value must be quoted")?;
            if name.eq_ignore_ascii_case("caps") {
                if inner.as_bytes().contains(&b'\\') && inner.contains("\\\"") {
                    let unescaped = inner.replace("\\\"", "\"");
                    push_caps(&unescaped, &mut key.caps)?;
                } else {
                    push_caps(inner, &mut key.caps)?;
                }
                Ok(())
            } else if name.eq_ignore_ascii_case("command") {
                key.command = Some(
                    if inner.as_bytes().contains(&b'\\') && inner.contains("\\\"") {
                        inner.replace("\\\"", "\"")
                    } else {
                        inner.to_string()
                    },
                );
                Ok(())
            } else {
                Err("unknown option")
            }
        }
        None => {
            if opt.eq_ignore_ascii_case("no-pty") || opt.eq_ignore_ascii_case("restrict") {
                key.no_pty = true;
                Ok(())
            } else if opt.eq_ignore_ascii_case("no-port-forwarding")
                || opt.eq_ignore_ascii_case("no-agent-forwarding")
                || opt.eq_ignore_ascii_case("no-x11-forwarding")
                || opt.eq_ignore_ascii_case("no-user-rc")
            {
                // Forwarding is never offered, so saying no to it changes nothing.
                Ok(())
            } else {
                Err("unknown option")
            }
        }
    }
}

fn push_caps(v: &str, out: &mut Vec<String>) -> Result<(), &'static str> {
    for c in v.split(|ch: char| ch == ' ' || ch == ',').filter(|c| !c.is_empty()) {
        if !c.starts_with("cap://") || c.len() == "cap://".len() {
            return Err("caps holds something that is not a cap:// token");
        }
        out.push(c.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::Ed25519;

    #[test]
    fn reads_caps_and_openssh_options() {
        let k = Ed25519::from_seed([7; 32]);
        let line = k.authorized_line();
        let text = alloc::format!(
            "# fleet\n{line} plain\ncaps=\"cap://sexfiles/zima/backups?ops=rw cap://sexctl/pods/edge-proxy?ops=restart\",no-agent-forwarding {line} admin@deluxe\n\
             command=\"x9 serve\",restrict {line}\nfrom=\"10.0.0.1\" {line}\nssh-rsa AAAA old\ncaps=\"/etc\" {line}\n"
        );
        let (keys, errors) = parse(&text);
        assert_eq!(keys.len(), 3);
        assert!(keys[0].caps.is_empty() && keys[0].comment == "plain");
        assert_eq!(keys[1].caps, ["cap://sexfiles/zima/backups?ops=rw", "cap://sexctl/pods/edge-proxy?ops=restart"]);
        assert_eq!(keys[1].comment, "admin@deluxe");
        assert_eq!(keys[2].command.as_deref(), Some("x9 serve"));
        assert!(keys[2].no_pty);
        assert_eq!(keys[0].blob, k.public_blob());
        assert_eq!(errors.iter().map(|e| (e.line, e.reason)).collect::<Vec<_>>(), [
            (5, "unknown option"), (6, "only ssh-ed25519 keys are accepted"), (7, "caps holds something that is not a cap:// token"),
        ]);
    }
}
