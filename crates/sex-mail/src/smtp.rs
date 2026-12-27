// SPDX-License-Identifier: GPL-3.0-only
//! SMTP submission client (RFC 5321, RFC 6409) with ESMTP AUTH (RFC 4954) and
//! dot-stuffing. TLS (implicit on 465 or STARTTLS on 587) is the flow's business.
use crate::{Auth, Conn, Error, Lines, Result};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Bound multi-line SMTP replies so a hostile server cannot OOM the client.
pub const MAX_REPLY_LINES: usize = 512;
pub const MAX_REPLY_BYTES: usize = 1 << 20;

pub struct Reply { pub code: u16, pub lines: Vec<String> }

pub struct Client<C: Conn> { io: Lines<C>, pub extensions: Vec<String> }

fn has_ctl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn validate_client_name(client_name: &str) -> Result<()> {
    if client_name.is_empty()
        || has_ctl(client_name)
        || client_name.bytes().any(|b| b.is_ascii_whitespace())
    {
        return Err(Error::Protocol("invalid SMTP EHLO client name".into()));
    }
    Ok(())
}

/// Extract and strictly validate a bare SMTP envelope address (`MAIL FROM` / `RCPT TO`).
/// Rejects CRLF, NUL, control characters, ESMTP parameter injection (`> ...`), and
/// multiple angle-bracketed addresses.
fn smtp_path(raw: &str) -> Result<&str> {
    if has_ctl(raw) {
        return Err(Error::Protocol("control character in SMTP address".into()));
    }
    let trimmed = raw.trim();
    let addr = if trimmed.contains('<') || trimmed.contains('>') {
        let mut in_quotes = false;
        let mut escaped = false;
        let mut lt: Option<usize> = None;
        let mut gt: Option<usize> = None;
        for (i, b) in trimmed.bytes().enumerate() {
            if escaped {
                escaped = false;
                continue;
            }
            match b {
                b'\\' if in_quotes => escaped = true,
                b'"' => in_quotes = !in_quotes,
                b'<' if !in_quotes => {
                    if lt.is_some() || gt.is_some() {
                        return Err(Error::Protocol("invalid SMTP address".into()));
                    }
                    lt = Some(i);
                }
                b'>' if !in_quotes => {
                    if lt.is_none() || gt.is_some() {
                        return Err(Error::Protocol("invalid SMTP address".into()));
                    }
                    gt = Some(i);
                }
                _ => {}
            }
        }
        if in_quotes || escaped {
            return Err(Error::Protocol("invalid SMTP address".into()));
        }
        match (lt, gt) {
            (Some(s), Some(e)) if s < e && e + 1 == trimmed.len() => trimmed[s + 1..e].trim(),
            _ => return Err(Error::Protocol("invalid SMTP address".into())),
        }
    } else {
        trimmed
    };
    let Some((local, domain)) = addr.split_once('@') else {
        return Err(Error::Protocol("invalid SMTP address".into()));
    };
    if local.is_empty()
        || domain.is_empty()
        || domain.contains('@')
        || domain.starts_with('.')
        || domain.ends_with('.')
        || domain.contains("..")
        || addr.chars().any(|c| {
            c.is_whitespace()
                || c.is_control()
                || matches!(c, '<' | '>' | ',' | ';' | '"' | '\\' | '(' | ')' | ':')
        })
    {
        return Err(Error::Protocol("invalid SMTP address".into()));
    }
    Ok(addr)
}

impl<C: Conn> Client<C> {
    /// Read the 220 greeting and say EHLO.
    pub fn connect(conn: C, client_name: &str) -> Result<Self> {
        validate_client_name(client_name)?;
        let mut c = Self { io: Lines::new(conn), extensions: Vec::new() };
        c.expect(220)?;
        let r = c.command(&format!("EHLO {client_name}"), 250)?;
        c.extensions = r.lines.iter().skip(1).map(|l| l.to_ascii_uppercase()).collect();
        Ok(c)
    }

    /// Connect over plaintext TCP (port 587) and upgrade to TLS via STARTTLS (RFC 3207).
    pub fn connect_starttls(conn: C, client_name: &str) -> Result<Self> {
        let mut c = Self::connect(conn, client_name)?;
        if !c.has_extension("STARTTLS") {
            return Err(Error::Refused("SMTP server does not advertise STARTTLS".into()));
        }
        c.command("STARTTLS", 220)?;
        c.io.ensure_clean_starttls()?;
        c.io.conn.start_tls()?;
        let r = c.command(&format!("EHLO {client_name}"), 250)?;
        c.extensions = r.lines.iter().skip(1).map(|l| l.to_ascii_uppercase()).collect();
        Ok(c)
    }

    pub fn has_extension(&self, ext: &str) -> bool {
        self.extensions.iter().any(|e| {
            let head = e.split_whitespace().next().unwrap_or("");
            head.eq_ignore_ascii_case(ext)
        })
    }

    pub fn into_conn(self) -> C { self.io.conn }

    pub fn reply(&mut self) -> Result<Reply> {
        let mut lines = Vec::new();
        let mut total_bytes = 0usize;
        loop {
            let l = self.io.line()?;
            total_bytes = total_bytes.saturating_add(l.len());
            if lines.len() >= MAX_REPLY_LINES || total_bytes > MAX_REPLY_BYTES {
                return Err(Error::Protocol("SMTP reply too large".into()));
            }
            if l.len() < 3 { return Err(Error::Protocol("short SMTP reply".into())); }
            let code: u16 = core::str::from_utf8(&l[..3]).ok().and_then(|c| c.parse().ok()).ok_or_else(|| Error::Protocol("bad SMTP code".into()))?;
            lines.push(String::from_utf8_lossy(l.get(4..).unwrap_or(&[])).into_owned());
            if l.get(3) != Some(&b'-') { return Ok(Reply { code, lines }); }
        }
    }

    fn expect(&mut self, code: u16) -> Result<Reply> {
        let r = self.reply()?;
        if r.code != code { return Err(Error::Refused(format!("{} {}", r.code, r.lines.join(" ")))); }
        Ok(r)
    }

    pub fn command(&mut self, cmd: &str, code: u16) -> Result<Reply> {
        if cmd.is_empty() || has_ctl(cmd) {
            return Err(Error::Protocol("invalid SMTP command".into()));
        }
        self.io.send(format!("{cmd}\r\n").as_bytes())?;
        self.expect(code)
    }

    /// ESMTP AUTH (`PLAIN` or `XOAUTH2`), supporting initial-response and `334` challenge/response
    /// (including Gmail/Outlook XOAUTH2 `334 <base64 error>` acknowledgement).
    pub fn authenticate(&mut self, auth: &Auth) -> Result<()> {
        let (mech, ir) = auth.sasl()?;
        if has_ctl(mech) || has_ctl(&ir) {
            return Err(Error::Protocol("invalid SMTP AUTH payload".into()));
        }
        let line = format!("AUTH {mech} {ir}\r\n");
        if auth.is_secret() { self.io.conn.write_secret(line.as_bytes())?; } else { self.io.send(line.as_bytes())?; }
        let r = self.reply()?;
        match r.code {
            235 => Ok(()),
            334 => {
                let err_detail = r
                    .lines
                    .first()
                    .and_then(|b64| crate::b64::decode(b64.trim().as_bytes()))
                    .and_then(|raw| String::from_utf8(raw).ok());
                self.io.send(b"\r\n")?;
                let fin = self.reply()?;
                if fin.code == 235 {
                    return Ok(());
                }
                let msg = match err_detail {
                    Some(e) => format!("{} {} ({e})", fin.code, fin.lines.join(" ")),
                    None => format!("{} {}", fin.code, fin.lines.join(" ")),
                };
                Err(Error::Refused(msg))
            }
            _ => Err(Error::Refused(format!("{} {}", r.code, r.lines.join(" ")))),
        }
    }

    /// Send one message. Recipients come from the caller (To, Cc and Bcc), not the headers.
    pub fn send(&mut self, from: &str, to: &[&str], message: &[u8]) -> Result<()> {
        if to.is_empty() {
            return Err(Error::Protocol("SMTP send requires at least one recipient".into()));
        }
        if message.contains(&0) {
            return Err(Error::Protocol("SMTP message contains NUL byte".into()));
        }
        let from_addr = smtp_path(from)?;
        let mut rcpts = Vec::with_capacity(to.len());
        for r in to {
            rcpts.push(smtp_path(r)?);
        }
        self.command(&format!("MAIL FROM:<{from_addr}>"), 250)?;
        for r in rcpts {
            self.command(&format!("RCPT TO:<{r}>"), 250)?;
        }
        self.command("DATA", 354)?;
        self.io.send(&dot_stuff(message))?;
        self.io.send(b".\r\n")?;
        self.expect(250).map(|_| ())
    }

    pub fn quit(&mut self) -> Result<()> { self.command("QUIT", 221).map(|_| ()) }
}

/// Normalise line ends to CRLF, double leading dots, and end with CRLF.
pub fn dot_stuff(m: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(m.len() + 16);
    let mut at_line_start = true;
    let mut i = 0;
    while i < m.len() {
        let b = m[i];
        if at_line_start && b == b'.' { out.push(b'.'); }
        match b {
            b'\r' if m.get(i + 1) == Some(&b'\n') => { out.extend_from_slice(b"\r\n"); i += 1; at_line_start = true; }
            b'\n' | b'\r' => { out.extend_from_slice(b"\r\n"); at_line_start = true; }
            _ => { out.push(b); at_line_start = false; }
        }
        i += 1;
    }
    if !out.ends_with(b"\r\n") { out.extend_from_slice(b"\r\n"); }
    out
}

/// The reverse, for servers (and the fixture).
pub fn dot_unstuff(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for line in data.split_inclusive(|&b| b == b'\n') {
        out.extend_from_slice(line.strip_prefix(b".").filter(|_| line.starts_with(b"..")).unwrap_or(line));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn stuffing_round_trips() {
        let m = b"a\n.b\r\n..c\rd";
        let s = super::dot_stuff(m);
        assert_eq!(s, b"a\r\n..b\r\n...c\r\nd\r\n");
        assert_eq!(super::dot_unstuff(&s), b"a\r\n.b\r\n..c\r\nd\r\n");
    }
}
