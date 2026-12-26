// SPDX-License-Identifier: GPL-3.0-only
//! IMAP4rev1 client (RFC 3501) with IDLE (RFC 2177), SASL-IR (RFC 4959) and UIDPLUS-free
//! UID operations: enough for Valentine's folders, threads, flags and push.
use crate::{Auth, Conn, Error, Lines, Result};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Bound both copied response text and all announced literals before reading
/// them. A single FETCH body can be large, but a server cannot grow this parser
/// without limit through continuations or multiple literals.
pub const MAX_RESPONSE_TEXT: usize = 2 << 20;
pub const MAX_RESPONSE_TOTAL: usize = 64 << 20;
/// Untagged responses kept for one command. Each response is bounded above,
/// but a server could otherwise stream them without end before its tagged reply.
pub const MAX_COMMAND_TOTAL: usize = 128 << 20;
/// Maximum parenthesized list nesting depth in an IMAP server response.
const MAX_PARSE_DEPTH: usize = 64;
/// Maximum unmatched/unexpected responses before aborting a command loop.
const MAX_IGNORED_RESPONSES: usize = 1024;
/// Maximum SASL `+` continuation rounds during `AUTHENTICATE`.
const MAX_AUTH_CONTINUATIONS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token { Atom(String), Str(Vec<u8>), List(Vec<Token>), Nil }

impl Token {
    pub fn text(&self) -> Option<String> {
        match self { Token::Atom(a) => Some(a.clone()), Token::Str(s) => Some(String::from_utf8_lossy(s).into_owned()), _ => None }
    }
    pub fn num(&self) -> Option<u32> { match self { Token::Atom(a) => a.parse().ok(), _ => None } }
}

/// One server response line, literals included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response { pub tag: String, pub tokens: Vec<Token> }

impl Response {
    fn word(&self, i: usize) -> Option<String> { self.tokens.get(i).and_then(Token::text).map(|s| s.to_ascii_uppercase()) }
    /// Text after the status word, for error messages.
    fn rest(&self) -> String {
        self.tokens.iter().skip(1).filter_map(Token::text).collect::<Vec<_>>().join(" ")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mailbox { pub name: String, pub flags: Vec<String>, pub delimiter: Option<String> }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Selected { pub exists: u32, pub uid_validity: u32, pub uid_next: u32 }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Fetched { pub uid: u32, pub flags: Vec<String>, pub size: u32, pub body: Vec<u8> }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event { Exists(u32), Expunge(u32), Flags(u32) }

pub struct Client<C: Conn> { io: Lines<C>, tag: u32, pub capabilities: Vec<String>, pub authenticated: bool }

fn has_ctl(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

/// Quote a string as an IMAP quoted string (RFC 3501 `QUOTED-CHAR`), stripping
/// any forbidden control characters (`CR`, `LF`, `NUL`, `< 0x20`, `0x7f`).
pub fn quote(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        if c.is_control() {
            continue;
        }
        if c == '"' || c == '\\' {
            o.push('\\');
        }
        o.push(c);
    }
    o.push('"');
    o
}

fn quote_mailbox(mailbox: &str) -> Result<String> {
    if mailbox.is_empty() || has_ctl(mailbox) {
        return Err(Error::Protocol("invalid IMAP mailbox name".into()));
    }
    Ok(quote(mailbox))
}

fn validate_sequence_set(set: &str) -> Result<()> {
    if set.is_empty() {
        return Err(Error::Protocol("empty IMAP sequence set".into()));
    }
    let valid_num = |part: &str| {
        part == "*"
            || (!part.is_empty()
                && !part.starts_with('0')
                && part.bytes().all(|b| b.is_ascii_digit()))
    };
    for item in set.split(',') {
        if item.is_empty() {
            return Err(Error::Protocol("invalid IMAP sequence set".into()));
        }
        match item.split_once(':') {
            Some((a, b)) => {
                if b.contains(':') || !valid_num(a) || !valid_num(b) {
                    return Err(Error::Protocol("invalid IMAP sequence set".into()));
                }
            }
            None => {
                if !valid_num(item) {
                    return Err(Error::Protocol("invalid IMAP sequence set".into()));
                }
            }
        }
    }
    Ok(())
}

fn validate_flag(flag: &str) -> Result<()> {
    if flag.is_empty() {
        return Err(Error::Protocol("empty IMAP flag".into()));
    }
    let rest = flag.strip_prefix('\\').unwrap_or(flag);
    if rest.is_empty()
        || rest.bytes().any(|b| {
            !(0x21..=0x7e).contains(&b)
                || matches!(b, b'(' | b')' | b'{' | b'}' | b'"' | b'%' | b'*' | b'\\')
        })
    {
        return Err(Error::Protocol("invalid IMAP flag".into()));
    }
    Ok(())
}

fn validate_flags(flags: &[&str]) -> Result<String> {
    for f in flags {
        validate_flag(f)?;
    }
    Ok(flags.join(" "))
}

fn validate_tag(tag: &str) -> Result<()> {
    if tag.is_empty()
        || tag.bytes().any(|b| {
            !(0x21..=0x7e).contains(&b)
                || matches!(b, b'+' | b'*' | b'(' | b')' | b'{' | b'"' | b'%' | b'\\')
        })
    {
        return Err(Error::Protocol("invalid IMAP tag".into()));
    }
    Ok(())
}

impl<C: Conn> Client<C> {
    /// Read the greeting.
    pub fn connect(conn: C) -> Result<Self> {
        let mut c = Self { io: Lines::new(conn), tag: 0, capabilities: Vec::new(), authenticated: false };
        let g = c.read_response()?;
        if g.word(0).as_deref() == Some("OK") {
            if let Some(Token::Atom(code)) = g.tokens.get(1) {
                if code.eq_ignore_ascii_case("[CAPABILITY") {
                    let mut parsed = Vec::new();
                    for tok in &g.tokens[2..] {
                        let Some(raw) = tok.text() else { break };
                        let ended = raw.ends_with(']');
                        let cap = raw.trim_end_matches(']').to_ascii_uppercase();
                        if !cap.is_empty() {
                            parsed.push(cap);
                        }
                        if ended {
                            break;
                        }
                    }
                    c.capabilities = parsed;
                }
            }
        } else if g.word(0).as_deref() == Some("PREAUTH") {
            c.authenticated = true;
        } else {
            return Err(Error::Refused(g.rest()));
        }
        Ok(c)
    }

    /// Connect over plaintext TCP (port 143) and upgrade to TLS via STARTTLS (RFC 2595).
    pub fn connect_starttls(conn: C) -> Result<Self> {
        let mut c = Self::connect(conn)?;
        if c.capabilities.is_empty() {
            let _ = c.capability()?;
        }
        if !c.has("STARTTLS") {
            return Err(Error::Refused("IMAP server does not advertise STARTTLS".into()));
        }
        c.command("STARTTLS")?;
        c.io.ensure_clean_starttls()?;
        c.io.conn.start_tls()?;
        c.capabilities.clear();
        let _ = c.capability()?;
        Ok(c)
    }

    pub fn into_conn(self) -> C { self.io.conn }

    /// Parse one response (line plus literals) into tokens.
    pub fn read_response(&mut self) -> Result<Response> { self.read_sized().map(|(r, _)| r) }

    /// One response and the wire bytes it took (lines plus literals), refused
    /// before reading past [`MAX_RESPONSE_TEXT`] / [`MAX_RESPONSE_TOTAL`].
    fn read_sized(&mut self) -> Result<(Response, usize)> {
        let first = self.io.line()?;
        self.finish_response_from_first_line(first)
    }

    fn next_tag(&mut self) -> String { self.tag += 1; format!("v{}", self.tag) }

    /// Send a command; collect untagged responses until its tagged reply.
    pub fn command(&mut self, cmd: &str) -> Result<Vec<Response>> {
        if cmd.is_empty() || has_ctl(cmd) {
            return Err(Error::Protocol("invalid IMAP command".into()));
        }
        let tag = self.next_tag();
        self.io.send(format!("{tag} {cmd}\r\n").as_bytes())?;
        self.finish(&tag)
    }

    fn finish(&mut self, tag: &str) -> Result<Vec<Response>> {
        validate_tag(tag)?;
        let mut untagged = Vec::new();
        let mut kept = 0usize;
        let mut ignored = 0usize;
        loop {
            let (r, size) = self.read_sized()?;
            if r.tag == tag {
                return match r.word(0).as_deref() { Some("OK") => Ok(untagged), _ => Err(Error::Refused(r.rest())) };
            }
            if r.tag == "*" {
                if r.word(0).as_deref() == Some("CAPABILITY") { self.capabilities = caps(&r); }
                kept = kept.saturating_add(size.max(64));
                if kept > MAX_COMMAND_TOTAL { return Err(Error::Protocol("IMAP command response too large".into())); }
                untagged.push(r);
            } else {
                ignored += 1;
                if ignored > MAX_IGNORED_RESPONSES {
                    return Err(Error::Protocol("too many unexpected IMAP responses".into()));
                }
            }
        }
    }

    pub fn capability(&mut self) -> Result<&[String]> {
        self.command("CAPABILITY")?;
        Ok(&self.capabilities)
    }

    /// SASL authentication (`PLAIN` or `XOAUTH2`), supporting both `SASL-IR` (RFC 4959)
    /// and two-step `+` challenge/response (including Gmail/Outlook XOAUTH2 error challenges).
    pub fn authenticate(&mut self, auth: &Auth) -> Result<()> {
        let (mech, ir) = auth.sasl()?;
        if has_ctl(mech) || has_ctl(&ir) {
            return Err(Error::Protocol("invalid IMAP AUTHENTICATE payload".into()));
        }
        let tag = self.next_tag();
        let use_ir = auth.is_secret() || self.capabilities.is_empty() || self.has("SASL-IR");
        let mut sent_ir = false;
        if use_ir {
            let line = format!("{tag} AUTHENTICATE {mech} {ir}\r\n");
            if auth.is_secret() { self.io.conn.write_secret(line.as_bytes())?; } else { self.io.send(line.as_bytes())?; }
            sent_ir = true;
        } else {
            self.io.send(format!("{tag} AUTHENTICATE {mech}\r\n").as_bytes())?;
        }
        let mut challenge_err: Option<String> = None;
        let mut continuations = 0usize;
        let mut untagged = 0usize;
        loop {
            let (r, _) = self.read_sized()?;
            if r.tag == tag {
                return match r.word(0).as_deref() {
                    Some("OK") => {
                        self.authenticated = true;
                        Ok(())
                    }
                    _ => {
                        let msg = match challenge_err {
                            Some(e) => format!("{} ({e})", r.rest()),
                            None => r.rest(),
                        };
                        Err(Error::Refused(msg))
                    }
                };
            }
            if r.tag == "+" {
                continuations += 1;
                if continuations > MAX_AUTH_CONTINUATIONS {
                    return Err(Error::Protocol("too many IMAP AUTHENTICATE continuations".into()));
                }
                if !sent_ir {
                    let line = format!("{ir}\r\n");
                    if auth.is_secret() { self.io.conn.write_secret(line.as_bytes())?; } else { self.io.send(line.as_bytes())?; }
                    sent_ir = true;
                } else {
                    // Gmail/Outlook XOAUTH2 sends `+ <base64 JSON error>` and awaits `\r\n` before NO.
                    if let Some(b64) = r.tokens.first().and_then(Token::text) {
                        if let Some(raw) = crate::b64::decode(b64.as_bytes()) {
                            if let Ok(s) = String::from_utf8(raw) {
                                challenge_err = Some(s);
                            }
                        }
                    }
                    self.io.send(b"\r\n")?;
                }
            } else {
                untagged += 1;
                if untagged > MAX_IGNORED_RESPONSES {
                    return Err(Error::Protocol("too many responses during IMAP AUTHENTICATE".into()));
                }
                if r.tag == "*" && r.word(0).as_deref() == Some("CAPABILITY") {
                    self.capabilities = caps(&r);
                }
            }
        }
    }

    pub fn has(&self, capability: &str) -> bool { self.capabilities.iter().any(|c| c.eq_ignore_ascii_case(capability)) }

    /// Flags of the messages in `set`, without their bodies: (uid, flags).
    pub fn uid_fetch_flags(&mut self, set: &str) -> Result<Vec<(u32, Vec<String>)>> {
        validate_sequence_set(set)?;
        let rs = self.command(&format!("UID FETCH {set} (UID FLAGS)"))?;
        Ok(rs.iter().filter(|r| r.word(1).as_deref() == Some("FETCH")).filter_map(|r| {
            let Token::List(items) = r.tokens.get(2)? else { return None };
            let (mut uid, mut flags) = (0, Vec::new());
            for pair in items.chunks(2) {
                match (pair[0].text().unwrap_or_default().to_ascii_uppercase().as_str(), pair.get(1)) {
                    ("UID", Some(t)) => uid = t.num().unwrap_or(0),
                    ("FLAGS", Some(Token::List(l))) => flags = l.iter().filter_map(Token::text).collect(),
                    _ => {}
                }
            }
            (uid != 0).then_some((uid, flags))
        }).collect())
    }

    /// Moves messages to another mailbox: MOVE (RFC 6851) where the server has it,
    /// else COPY, mark deleted and expunge.
    pub fn uid_move(&mut self, set: &str, to: &str) -> Result<()> {
        validate_sequence_set(set)?;
        let qto = quote_mailbox(to)?;
        if self.has("MOVE") { return self.command(&format!("UID MOVE {set} {qto}")).map(|_| ()); }
        self.command(&format!("UID COPY {set} {qto}"))?;
        self.uid_store(set, "+FLAGS", &["\\Deleted"])?;
        self.uid_expunge(set)
    }

    /// Removes the messages in `set` marked deleted (UIDPLUS), or all marked ones.
    pub fn uid_expunge(&mut self, set: &str) -> Result<()> {
        validate_sequence_set(set)?;
        if self.has("UIDPLUS") { self.command(&format!("UID EXPUNGE {set}")).map(|_| ()) } else { self.command("EXPUNGE").map(|_| ()) }
    }

    pub fn create(&mut self, mailbox: &str) -> Result<()> {
        let q = quote_mailbox(mailbox)?;
        self.command(&format!("CREATE {q}")).map(|_| ())
    }

    pub fn noop(&mut self) -> Result<()> { self.command("NOOP").map(|_| ()) }

    pub fn list(&mut self) -> Result<Vec<Mailbox>> {
        let rs = self.command("LIST \"\" \"*\"")?;
        Ok(rs.iter().filter(|r| r.word(0).as_deref() == Some("LIST")).filter_map(|r| {
            let flags = match r.tokens.get(1)? { Token::List(l) => l.iter().filter_map(Token::text).collect(), _ => Vec::new() };
            let delimiter = r.tokens.get(2).and_then(Token::text);
            Some(Mailbox { name: r.tokens.get(3)?.text()?, flags, delimiter })
        }).collect())
    }

    pub fn select(&mut self, mailbox: &str) -> Result<Selected> {
        let q = quote_mailbox(mailbox)?;
        let rs = self.command(&format!("SELECT {q}"))?;
        let mut s = Selected::default();
        for r in &rs {
            if r.word(1).as_deref() == Some("EXISTS") { s.exists = r.tokens[0].num().unwrap_or(0); }
            if r.word(0).as_deref() == Some("OK") {
                if let Some(Token::Atom(code)) = r.tokens.get(1) {
                    let n = r.tokens.get(2).and_then(|t| t.text()).and_then(|t| t.trim_end_matches(']').parse().ok()).unwrap_or(0);
                    match code.to_ascii_uppercase().as_str() { "[UIDVALIDITY" => s.uid_validity = n, "[UIDNEXT" => s.uid_next = n, _ => {} }
                }
            }
        }
        Ok(s)
    }

    pub fn uid_search(&mut self, criteria: &str) -> Result<Vec<u32>> {
        if criteria.trim().is_empty() || has_ctl(criteria) {
            return Err(Error::Protocol("invalid IMAP SEARCH criteria".into()));
        }
        let rs = self.command(&format!("UID SEARCH {criteria}"))?;
        Ok(rs.iter().filter(|r| r.word(0).as_deref() == Some("SEARCH")).flat_map(|r| r.tokens[1..].iter().filter_map(Token::num)).collect())
    }

    /// Fetch whole messages without setting \Seen.
    pub fn uid_fetch(&mut self, set: &str) -> Result<Vec<Fetched>> {
        validate_sequence_set(set)?;
        let rs = self.command(&format!("UID FETCH {set} (UID FLAGS RFC822.SIZE BODY.PEEK[])"))?;
        Ok(rs.iter().filter(|r| r.word(1).as_deref() == Some("FETCH")).filter_map(|r| {
            let Token::List(items) = r.tokens.get(2)? else { return None };
            let mut f = Fetched::default();
            let mut i = 0;
            while i + 1 < items.len() {
                let key = items[i].text().unwrap_or_default().to_ascii_uppercase();
                match key.as_str() {
                    "UID" => f.uid = items[i + 1].num().unwrap_or(0),
                    "RFC822.SIZE" => f.size = items[i + 1].num().unwrap_or(0),
                    "FLAGS" => if let Token::List(l) = &items[i + 1] { f.flags = l.iter().filter_map(Token::text).collect(); },
                    "BODY[]" => if let Token::Str(b) = &items[i + 1] { f.body = b.clone(); },
                    _ => {}
                }
                i += 2;
            }
            Some(f)
        }).collect())
    }

    /// `op` is `+FLAGS`, `-FLAGS` or `FLAGS`.
    pub fn uid_store(&mut self, set: &str, op: &str, flags: &[&str]) -> Result<()> {
        validate_sequence_set(set)?;
        let op_norm = if op.eq_ignore_ascii_case("+FLAGS") {
            "+FLAGS"
        } else if op.eq_ignore_ascii_case("-FLAGS") {
            "-FLAGS"
        } else if op.eq_ignore_ascii_case("FLAGS") {
            "FLAGS"
        } else {
            return Err(Error::Protocol("invalid IMAP STORE operation".into()));
        };
        let fl = validate_flags(flags)?;
        self.command(&format!("UID STORE {set} {op_norm}.SILENT ({fl})")).map(|_| ())
    }

    /// Store a message (a sent copy, a draft).
    pub fn append(&mut self, mailbox: &str, flags: &[&str], message: &[u8]) -> Result<()> {
        let q = quote_mailbox(mailbox)?;
        let fl = validate_flags(flags)?;
        if message.contains(&0) {
            return Err(Error::Protocol("IMAP APPEND message contains NUL byte".into()));
        }
        let tag = self.next_tag();
        self.io.send(format!("{tag} APPEND {q} ({fl}) {{{}}}\r\n", message.len()).as_bytes())?;
        let cont = self.read_response()?;
        if cont.tag != "+" { return Err(Error::Refused(cont.rest())); }
        self.io.send(message)?;
        self.io.send(b"\r\n")?;
        self.finish(&tag).map(|_| ())
    }

    pub fn idle_start(&mut self) -> Result<String> {
        let tag = self.next_tag();
        self.io.send(format!("{tag} IDLE\r\n").as_bytes())?;
        let r = self.read_response()?;
        if r.tag != "+" { return Err(Error::Refused(r.rest())); }
        Ok(tag)
    }

    /// Block until the server reports a change while idling.
    pub fn idle_wait(&mut self) -> Result<Event> {
        loop {
            let r = self.read_response()?;
            if r.tag != "*" { continue; }
            let n = r.tokens.first().and_then(Token::num).unwrap_or(0);
            match r.word(1).as_deref() {
                Some("EXISTS") => return Ok(Event::Exists(n)),
                Some("EXPUNGE") => return Ok(Event::Expunge(n)),
                Some("FETCH") => return Ok(Event::Flags(n)),
                _ => {}
            }
        }
    }

    /// Non-blocking check for server push events while idling (`Ok(None)` when nothing arrived).
    pub fn idle_poll(&mut self) -> Result<Option<Event>> {
        loop {
            let Some(line) = self.io.try_line()? else { return Ok(None); };
            // An IDLE push line can carry a literal in rare cases; handle synchronously once line arrives.
            let (r, _) = self.finish_response_from_first_line(line)?;
            if r.tag != "*" { continue; }
            let n = r.tokens.first().and_then(Token::num).unwrap_or(0);
            match r.word(1).as_deref() {
                Some("EXISTS") => return Ok(Some(Event::Exists(n))),
                Some("EXPUNGE") => return Ok(Some(Event::Expunge(n))),
                Some("FETCH") => return Ok(Some(Event::Flags(n))),
                _ => {}
            }
        }
    }

    pub fn idle_done(&mut self, tag: &str) -> Result<()> {
        validate_tag(tag)?;
        self.io.send(b"DONE\r\n")?;
        self.finish(tag).map(|_| ())
    }

    fn finish_response_from_first_line(&mut self, first: Vec<u8>) -> Result<(Response, usize)> {
        let mut data = Vec::new();
        let mut literals: Vec<Vec<u8>> = Vec::new();
        let mut total = 0usize;
        let mut line = first;
        loop {
            let lit = literal_len(&line);
            let text_len = data.len().checked_add(line.len()).and_then(|n| n.checked_add(usize::from(lit.is_some())))
                .ok_or_else(|| Error::Protocol("IMAP response too large".into()))?;
            total = total.checked_add(line.len()).and_then(|n| n.checked_add(lit.unwrap_or(0)))
                .ok_or_else(|| Error::Protocol("IMAP response too large".into()))?;
            if text_len > MAX_RESPONSE_TEXT || total > MAX_RESPONSE_TOTAL {
                return Err(Error::Protocol("IMAP response too large".into()));
            }
            data.extend_from_slice(&line);
            match lit {
                Some(n) => {
                    literals.push(self.io.bytes(n)?);
                    data.extend_from_slice(b"\x00");
                    line = self.io.line()?;
                }
                None => break,
            }
        }
        let mut lits = literals.into_iter();
        let (tag, rest) = match data.iter().position(|&b| b == b' ') { Some(i) => (&data[..i], &data[i + 1..]), None => (&data[..], &[][..]) };
        let mut p = Parser { s: rest, i: 0 };
        let tokens = p.list_until(None, &mut lits, 0)?;
        Ok((Response { tag: String::from_utf8_lossy(tag).into_owned(), tokens }, total))
    }

    pub fn logout(&mut self) -> Result<()> { self.command("LOGOUT").map(|_| ()) }
}

fn caps(r: &Response) -> Vec<String> { r.tokens[1..].iter().filter_map(Token::text).map(|s| s.to_ascii_uppercase()).collect() }

/// `... {123}` at the end of a line announces a literal.
pub fn literal_len(line: &[u8]) -> Option<usize> {
    if !line.ends_with(b"}") { return None; }
    let open = line.iter().rposition(|&b| b == b'{')?;
    core::str::from_utf8(&line[open + 1..line.len() - 1]).ok()?.trim_end_matches('+').parse().ok()
}

struct Parser<'a> { s: &'a [u8], i: usize }

impl Parser<'_> {
    fn list_until(&mut self, close: Option<u8>, lits: &mut impl Iterator<Item = Vec<u8>>, depth: usize) -> Result<Vec<Token>> {
        if depth > MAX_PARSE_DEPTH {
            return Err(Error::Protocol("IMAP response nesting too deep".into()));
        }
        let mut out = Vec::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if Some(c) == close { self.i += 1; return Ok(out); }
            match c {
                b' ' => self.i += 1,
                b'(' => { self.i += 1; out.push(Token::List(self.list_until(Some(b')'), lits, depth + 1)?)); }
                b'"' => {
                    self.i += 1;
                    let mut v = Vec::new();
                    while self.i < self.s.len() && self.s[self.i] != b'"' {
                        if self.s[self.i] == b'\\' && self.i + 1 < self.s.len() { self.i += 1; }
                        v.push(self.s[self.i]); self.i += 1;
                    }
                    if self.i < self.s.len() { self.i += 1; }
                    out.push(Token::Str(v));
                }
                b'{' => {
                    while self.i < self.s.len() && self.s[self.i] != 0 { self.i += 1; }
                    if self.i < self.s.len() { self.i += 1; }
                    out.push(Token::Str(lits.next().unwrap_or_default()));
                }
                _ => {
                    let start = self.i;
                    let mut bracket_depth = 0;
                    while self.i < self.s.len() {
                        let b = self.s[self.i];
                        // `BODY[HEADER.FIELDS (A B)]` is one atom; a response code `[UIDNEXT 4]` is not.
                        if b == b'[' && self.i > start { bracket_depth += 1; } else if b == b']' && bracket_depth > 0 { bracket_depth -= 1; }
                        if bracket_depth == 0 && (b == b' ' || Some(b) == close) { break; }
                        self.i += 1;
                    }
                    let a = String::from_utf8_lossy(&self.s[start..self.i]).into_owned();
                    out.push(if a.eq_ignore_ascii_case("NIL") { Token::Nil } else { Token::Atom(a) });
                }
            }
        }
        Ok(out)
    }
}
