// SPDX-License-Identifier: GPL-3.0-only
//! Writing mail: a whole message with Cc, attachments and a rich-text part, and the
//! reply, reply-all and forward drafts Valentine opens.
//!
//! Rich text is written the light way Mail.app's plain composer allows and the HTML
//! part shows it: `**bold**`, `*italic*`, `_underline_`, `> quotes`, `- lists`,
//! `1. lists` and links (`https://…`). The plain part carries the same text as typed,
//! so every reader gets something readable.
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::message::{address, encode_word, sanitize_header, sanitize_msg_id, Message};
use crate::{b64, date};

/// A file to send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File { pub name: String, pub content_type: String, pub data: Vec<u8> }

/// A message being written.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mail {
    pub from: String,
    pub to: Vec<String>,
    pub cc: Vec<String>,
    /// Sent to, never shown in the headers.
    pub bcc: Vec<String>,
    pub subject: String,
    pub body: String,
    /// Send an HTML part made from the body's light markup.
    pub rich: bool,
    pub in_reply_to: Option<String>,
    pub references: Vec<String>,
    pub attachments: Vec<File>,
}

/// Splits `a@b, Name <c@d>; e@f` into addresses as typed.
pub fn recipients(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut angle = false;
    for c in text.chars() {
        match c {
            '"' => { quoted = !quoted; cur.push(c); }
            '<' => { angle = true; cur.push(c); }
            '>' => { angle = false; cur.push(c); }
            ',' | ';' | '\n' if !quoted && !angle => { let t = cur.trim(); if !t.is_empty() { out.push(t.to_string()); } cur.clear(); }
            c => cur.push(c),
        }
    }
    let t = cur.trim();
    if !t.is_empty() { out.push(t.to_string()); }
    out
}

/// Whether `a` looks like an address one can send to: one `@`, something before it,
/// a dot after it, nothing that would break a header or SMTP command line.
pub fn valid_address(a: &str) -> bool {
    if a.chars().any(|c| c.is_control() && c != '\t') {
        return false;
    }
    let trimmed = a.trim();
    let bare = if trimmed.contains('<') || trimmed.contains('>') {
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
                        return false;
                    }
                    lt = Some(i);
                }
                b'>' if !in_quotes => {
                    if lt.is_none() || gt.is_some() {
                        return false;
                    }
                    gt = Some(i);
                }
                _ => {}
            }
        }
        if in_quotes || escaped {
            return false;
        }
        match (lt, gt) {
            (Some(s), Some(e)) if s < e && e + 1 == trimmed.len() => trimmed[s + 1..e].trim(),
            _ => return false,
        }
    } else {
        trimmed
    };
    let Some((local, domain)) = bare.split_once('@') else { return false };
    !local.is_empty()
        && !domain.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains("..")
        && !domain.contains('@')
        && local.chars().all(|c| {
            !c.is_whitespace()
                && !c.is_control()
                && !matches!(c, '<' | '>' | ',' | ';' | '"' | '\\' | '(' | ')' | ':')
        })
        && domain.chars().all(|c| {
            !c.is_whitespace()
                && !c.is_control()
                && !matches!(c, '<' | '>' | ',' | ';' | '"' | '\\' | '(' | ')' | ':' | '[' | ']')
        })
}

impl Mail {
    /// Every address the message goes to (To, Cc, Bcc), bare.
    pub fn envelope(&self) -> Vec<String> {
        let mut v: Vec<String> = self.to.iter().chain(&self.cc).chain(&self.bcc).map(|a| address(a).to_string()).collect();
        v.dedup();
        v
    }
    /// What is missing before it can be sent, in the words the composer shows.
    pub fn problems(&self) -> Vec<&'static str> {
        let mut p = Vec::new();
        if self.to.is_empty() && self.cc.is_empty() && self.bcc.is_empty() { p.push("Add someone to send it to"); }
        if self.to.iter().chain(&self.cc).chain(&self.bcc).any(|a| !valid_address(a)) { p.push("One of the addresses can't be used"); }
        if self.from.is_empty() {
            p.push("Choose the account to send from");
        } else if !valid_address(&self.from) {
            p.push("The sender address can't be used");
        }
        p
    }

    /// The message as sent. `id` becomes the Message-ID (`id@domain`), `now` the Date.
    pub fn build(&self, id: &str, now: i64, offset_min: i32) -> Vec<u8> {
        let raw_domain = address(&self.from).rsplit('@').next().unwrap_or("sexos.local");
        let domain = sanitize_msg_id(raw_domain);
        let domain = if domain.is_empty() { "sexos.local" } else { domain.as_str() };
        let clean_id = sanitize_msg_id(id);
        let mut s = String::new();
        s.push_str(&format!("From: {}\r\n", header_addr(&self.from)));
        if !self.to.is_empty() { s.push_str(&format!("To: {}\r\n", header_list(&self.to))); }
        if !self.cc.is_empty() { s.push_str(&format!("Cc: {}\r\n", header_list(&self.cc))); }
        s.push_str(&format!("Subject: {}\r\nDate: {}\r\nMessage-ID: <{clean_id}@{domain}>\r\n", encode_word(&self.subject), date::format(now, offset_min)));
        if let Some(r) = &self.in_reply_to {
            let r = sanitize_msg_id(r);
            if !r.is_empty() {
                s.push_str(&format!("In-Reply-To: <{r}>\r\n"));
            }
        }
        if !self.references.is_empty() {
            let refs: Vec<String> = self
                .references
                .iter()
                .map(|r| sanitize_msg_id(r))
                .filter(|r| !r.is_empty())
                .map(|r| format!("<{r}>"))
                .collect();
            if !refs.is_empty() {
                s.push_str(&format!("References: {}\r\n", refs.join(" ")));
            }
        }
        s.push_str("MIME-Version: 1.0\r\nUser-Agent: Valentine (SexOS)\r\n");
        let text = crlf(&self.body);
        let body_part = if self.rich {
            let b = boundary(id, "alt");
            format!("Content-Type: multipart/alternative; boundary=\"{b}\"\r\n\r\n--{b}\r\n{}\r\n--{b}\r\n{}\r\n--{b}--\r\n",
                text_part("text/plain", &text), text_part("text/html", &crlf(&to_html(&self.body))))
        } else { text_part("text/plain", &text) };
        if self.attachments.is_empty() {
            s.push_str(&body_part);
        } else {
            let b = boundary(id, "mix");
            s.push_str(&format!("Content-Type: multipart/mixed; boundary=\"{b}\"\r\n\r\n--{b}\r\n{body_part}\r\n"));
            for f in &self.attachments {
                let name = encode_word(&f.name).replace(['"', '\\'], "'");
                let ct = sanitize_content_type(&f.content_type);
                s.push_str(&format!("--{b}\r\nContent-Type: {ct}; name=\"{name}\"\r\nContent-Disposition: attachment; filename=\"{name}\"\r\nContent-Transfer-Encoding: base64\r\n\r\n"));
                let enc = b64::encode(&f.data);
                for chunk in enc.as_bytes().chunks(76) { s.push_str(core::str::from_utf8(chunk).unwrap_or("")); s.push_str("\r\n"); }
            }
            s.push_str(&format!("--{b}--\r\n"));
        }
        s.into_bytes()
    }
}

fn header_addr(a: &str) -> String {
    let clean = sanitize_header(a);
    match clean.rfind('<') {
        Some(i) if i > 0 => format!("{} {}", display(clean[..i].trim().trim_matches('"')), &clean[i..]),
        _ => clean,
    }
}

fn header_list(v: &[String]) -> String {
    v.iter().map(|a| header_addr(a)).collect::<Vec<_>>().join(", ")
}

fn sanitize_content_type(ct: &str) -> String {
    let base = ct.split(';').next().unwrap_or("").trim();
    let clean: String = base
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '.' | '+' | '_'))
        .collect();
    if clean.contains('/') && !clean.starts_with('/') && !clean.ends_with('/') {
        clean
    } else {
        "application/octet-stream".into()
    }
}

/// A display name as a header needs it: encoded when not ASCII, quoted when it holds
/// a character with a meaning in addresses.
fn display(name: &str) -> String {
    let clean = sanitize_header(name);
    if !clean.is_ascii() { return encode_word(&clean); }
    if clean.contains([',', ';', ':', '<', '>', '@', '"', '(', ')', '\\', '.']) { format!("\"{}\"", clean.replace('\\', "\\\\").replace('"', "\\\"")) } else { clean }
}
fn boundary(id: &str, kind: &str) -> String { format!("=_valentine_{kind}_{}", id.chars().filter(char::is_ascii_alphanumeric).collect::<String>()) }
fn crlf(t: &str) -> String {
    let mut s = String::with_capacity(t.len() + 16);
    for line in t.split('\n') { s.push_str(line.trim_end_matches('\r')); s.push_str("\r\n"); }
    s
}
/// A text part. Long or non-ASCII text goes quoted-printable, so no line passes the
/// 998-byte limit and 7-bit hops keep it intact.
fn text_part(kind: &str, text: &str) -> String {
    if text.is_ascii() && text.lines().all(|l| l.len() <= 76) {
        return format!("Content-Type: {kind}; charset=utf-8\r\nContent-Transfer-Encoding: 7bit\r\n\r\n{text}");
    }
    format!("Content-Type: {kind}; charset=utf-8\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n{}", qp_encode(text))
}

/// Quoted-printable (RFC 2045), lines kept as lines.
pub fn qp_encode(text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::new();
    for (i, line) in text.split("\r\n").enumerate() {
        if i > 0 { out.push_str("\r\n"); }
        let mut col = 0;
        let bytes = line.as_bytes();
        for (j, &b) in bytes.iter().enumerate() {
            let last = j + 1 == bytes.len();
            let plain = (b == b' ' || b == b'\t') && !last || (33..=126).contains(&b) && b != b'=';
            let piece_len = if plain { 1 } else { 3 };
            if col + piece_len > 75 { out.push_str("=\r\n"); col = 0; }
            if plain { out.push(b as char); } else { out.push('='); out.push(HEX[(b >> 4) as usize] as char); out.push(HEX[(b & 15) as usize] as char); }
            col += piece_len;
        }
    }
    out
}

fn html_escape(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;") }

/// Inline marks: `**bold**`, `*italic*`, `_underline_`, and bare links.
fn inline(s: &str) -> String {
    let e = html_escape(s);
    let mut out = String::new();
    let mut rest = e.as_str();
    let marks: [(&str, &str, &str); 3] = [("**", "<b>", "</b>"), ("*", "<i>", "</i>"), ("_", "<u>", "</u>")];
    'outer: while !rest.is_empty() {
        for (m, open, close) in marks {
            if let Some(after) = rest.strip_prefix(m) {
                if let Some(end) = after.find(m) {
                    if end > 0 && !after.starts_with(' ') {
                        out.push_str(open); out.push_str(&inline_links(&after[..end])); out.push_str(close);
                        rest = &after[end + m.len()..];
                        continue 'outer;
                    }
                }
            }
        }
        let n = rest.find(['*', '_']).map_or(rest.len(), |i| if i == 0 { 1 } else { i });
        out.push_str(&inline_links(&rest[..n]));
        rest = &rest[n..];
    }
    out
}
fn inline_links(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("https://").or_else(|| rest.find("http://")) {
        out.push_str(&rest[..i]);
        let end = rest[i..].find(|c: char| c.is_whitespace()).map_or(rest.len(), |e| i + e);
        let url = rest[i..end].trim_end_matches(['.', ',', ')', ';']);
        out.push_str(&format!("<a href=\"{url}\">{url}</a>"));
        rest = &rest[i + url.len()..];
    }
    out.push_str(rest);
    out
}

/// The HTML part for a body written with light markup.
pub fn to_html(body: &str) -> String {
    let mut out = String::from("<!DOCTYPE html><html><body style=\"font-family:-apple-system,'Geist',sans-serif;font-size:14px;line-height:1.45\">\n");
    let mut list: Option<&str> = None;
    let mut quote = false;
    for raw in body.split('\n') {
        let line = raw.trim_end_matches('\r');
        let is_quote = line.starts_with('>');
        if is_quote != quote {
            if let Some(l) = list.take() { out.push_str(&format!("</{l}>\n")); }
            out.push_str(if is_quote { "<blockquote style=\"margin:0 0 0 .6em;padding-left:.8em;border-left:2px solid #c9c4bd;color:#555\">\n" } else { "</blockquote>\n" });
            quote = is_quote;
        }
        let text = if is_quote { line.trim_start_matches('>').trim_start() } else { line };
        let bullet = text.strip_prefix("- ").or_else(|| text.strip_prefix("• "));
        let numbered = text.split_once(". ").filter(|(n, _)| !n.is_empty() && n.len() <= 3 && n.bytes().all(|b| b.is_ascii_digit())).map(|(_, t)| t);
        let want = if bullet.is_some() { Some("ul") } else if numbered.is_some() { Some("ol") } else { None };
        if want != list {
            if let Some(l) = list { out.push_str(&format!("</{l}>\n")); }
            if let Some(l) = want { out.push_str(&format!("<{l}>\n")); }
            list = want;
        }
        match bullet.or(numbered) {
            Some(item) => out.push_str(&format!("<li>{}</li>\n", inline(item))),
            None if text.is_empty() => out.push_str("<br>\n"),
            None => out.push_str(&format!("<div>{}</div>\n", inline(text))),
        }
    }
    if let Some(l) = list { out.push_str(&format!("</{l}>\n")); }
    if quote { out.push_str("</blockquote>\n"); }
    out.push_str("</body></html>");
    out
}

/// How a draft answers a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer { Reply, ReplyAll, Forward }

fn prefixed(subject: &str, p: &str) -> String {
    let base = subject.trim();
    let l = base.to_ascii_lowercase();
    if l.starts_with(&p.to_ascii_lowercase()) { base.into() } else { format!("{p} {base}") }
}

/// The draft for answering `m` as `me` (the account's address). Reply goes to
/// Reply-To or From; Reply All adds every To and Cc but `me`; Forward starts empty
/// and keeps the attachments. All untrusted incoming headers are validated/sanitized.
pub fn answer(m: &Message, kind: Answer, me_from: &str, signature: &str, offset_min: i32) -> Mail {
    let me = address(me_from).to_ascii_lowercase();
    let h = &m.headers;
    let when = h.get("date").and_then(date::parse).map(|t| date::format(t, offset_min)).unwrap_or_default();
    let text = m.text.clone().or_else(|| m.html.as_deref().map(crate::store::strip_html)).unwrap_or_default();
    let mut mail = Mail { from: sanitize_header(me_from), rich: false, ..Mail::default() };
    let sig = if signature.is_empty() { String::new() } else { format!("\n-- \n{signature}") };
    let valid_rcpts = |raw: &str| -> Vec<String> {
        if raw.chars().any(|c| c.is_control() && c != '\t') {
            return Vec::new();
        }
        let mut seen: Vec<String> = Vec::new();
        let mut out = Vec::new();
        for r in recipients(raw) {
            if !valid_address(&r) {
                continue;
            }
            let key = address(&r).to_ascii_lowercase();
            if !seen.contains(&key) {
                seen.push(key);
                out.push(sanitize_header(&r));
            }
        }
        out
    };
    let clean_subject = sanitize_header(&m.subject());
    match kind {
        Answer::Reply | Answer::ReplyAll => {
            let reply_to = h
                .text("reply-to")
                .map(|r| valid_rcpts(&r))
                .unwrap_or_default();
            mail.to = if !reply_to.is_empty() {
                reply_to
            } else {
                valid_rcpts(&m.from())
            };
            if kind == Answer::ReplyAll {
                let not_me = |a: &String| address(a).to_ascii_lowercase() != me;
                let mut seen: Vec<String> = mail.to.iter().map(|a| address(a).to_ascii_lowercase()).collect();
                for cand in valid_rcpts(&h.text("to").unwrap_or_default())
                    .into_iter()
                    .chain(valid_rcpts(&h.text("cc").unwrap_or_default()))
                {
                    let key = address(&cand).to_ascii_lowercase();
                    if key != me && !seen.contains(&key) {
                        seen.push(key);
                        mail.cc.push(cand);
                    }
                }
                mail.to.retain(not_me);
                if mail.to.is_empty() && !mail.cc.is_empty() { mail.to.push(mail.cc.remove(0)); }
            }
            mail.subject = prefixed(&clean_subject, "Re:");
            mail.in_reply_to = m.message_id().map(|id| sanitize_msg_id(&id)).filter(|id| !id.is_empty());
            mail.references = m.references().into_iter().map(|id| sanitize_msg_id(&id)).filter(|id| !id.is_empty()).collect();
            if let Some(id) = mail.in_reply_to.clone() { if !mail.references.contains(&id) { mail.references.push(id); } }
            let quoted: Vec<String> = text.trim_end().lines().map(|l| if l.starts_with('>') { format!(">{l}") } else { format!("> {l}") }).collect();
            mail.body = format!("{sig}\n\nOn {when}, {} wrote:\n{}\n", crate::store::display_name(&m.from()), quoted.join("\n"));
        }
        Answer::Forward => {
            mail.subject = prefixed(&clean_subject, "Fwd:");
            mail.body = format!("{sig}\n\n---------- Forwarded message ----------\nFrom: {}\nDate: {when}\nSubject: {}\nTo: {}\n\n{}\n",
                m.from(), clean_subject, h.text("to").unwrap_or_default(), text.trim_end());
            mail.attachments = m.attachments.iter().map(|a| File {
                name: sanitize_header(&a.filename),
                content_type: sanitize_content_type(&a.content_type),
                data: a.data.clone(),
            }).collect();
        }
    }
    mail
}

/// A Message-ID's left part from a counter and the time: unique per send.
pub fn new_id(now: i64, counter: u64, salt: u64) -> String {
    let mut x = (now as u64) ^ counter.rotate_left(32) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33; x = x.wrapping_mul(0xff51_afd7_ed55_8ccd); x ^= x >> 33;
    format!("{now:x}.{x:016x}.valentine")
}

/// A guess at a file's type from its name.
pub fn content_type_of(name: &str) -> &'static str {
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "pdf" => "application/pdf", "png" => "image/png", "jpg" | "jpeg" => "image/jpeg", "gif" => "image/gif", "webp" => "image/webp",
        "txt" | "md" => "text/plain", "html" | "htm" => "text/html", "zip" => "application/zip", "ics" => "text/calendar",
        "mp3" => "audio/mpeg", "mp4" => "video/mp4", "odt" => "application/vnd.oasis.opendocument.text", "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::parse;

    #[test]
    fn rich_mail_with_attachment_round_trips() {
        let mail = Mail {
            from: "Me <me@example.org>".into(), to: recipients("Renée <r@x.org>, \"Doe, J\" <j@x.org>"), cc: alloc::vec!["c@x.org".into()], bcc: alloc::vec!["hidden@x.org".into()],
            subject: "Plans für Freitag".into(), body: "Hi **you**,\n- one\n- two\n> said before\nSee https://sexos.org.\nÜmlaut and a very long line that goes past seventy-six characters for sure, really it does".into(),
            rich: true, attachments: alloc::vec![File { name: "menu.pdf".into(), content_type: content_type_of("menu.pdf").into(), data: b"%PDF-1.4 data".to_vec() }], ..Mail::default()
        };
        assert_eq!(mail.to.len(), 2);
        assert!(mail.problems().is_empty());
        assert_eq!(mail.envelope(), ["r@x.org", "j@x.org", "c@x.org", "hidden@x.org"]);
        let raw = mail.build("abc", 1_794_621_600, 60);
        let text = String::from_utf8_lossy(&raw);
        assert!(!text.contains("hidden@x.org"), "Bcc stays out of the headers");
        assert!(text.contains("Date: Sat, 14 Nov 2026 03:00:00 +0100"));
        assert!(raw.split(|b| *b == b'\n').all(|l| l.len() <= 78));
        let m = parse(&raw);
        assert_eq!(m.subject(), "Plans für Freitag");
        assert!(m.text.as_deref().unwrap().contains("Ümlaut and a very long line"));
        let html = m.html.clone().unwrap();
        assert!(html.contains("<b>you</b>") && html.contains("<ul>") && html.contains("<blockquote") && html.contains("<a href=\"https://sexos.org\">"));
        assert_eq!(m.attachments.len(), 1);
        assert_eq!(m.attachments[0].data, b"%PDF-1.4 data");
        assert_eq!(m.message_id().as_deref(), Some("abc@example.org"));
    }

    #[test]
    fn answers() {
        let raw = b"From: Alice <alice@x.org>\r\nTo: me@example.org, bob@x.org\r\nCc: Carol <carol@x.org>\r\nSubject: Re: dinner\r\nDate: Sat, 14 Nov 2026 02:00:00 +0000\r\nMessage-ID: <m2@x.org>\r\nReferences: <m1@x.org>\r\n\r\nSeven?\r\n> earlier\r\n";
        let m = parse(raw);
        let r = answer(&m, Answer::Reply, "Me <me@example.org>", "", 0);
        assert_eq!((r.to.clone(), r.subject.as_str()), (alloc::vec![String::from("Alice <alice@x.org>")], "Re: dinner"));
        assert_eq!(r.references, ["m1@x.org", "m2@x.org"]);
        assert_eq!(r.in_reply_to.as_deref(), Some("m2@x.org"));
        assert!(r.body.contains("On Sat, 14 Nov 2026 02:00:00 +0000, Alice wrote:\n> Seven?\n>> earlier"));
        let all = answer(&m, Answer::ReplyAll, "me@example.org", "Me", 0);
        assert_eq!(all.cc, ["bob@x.org", "Carol <carol@x.org>"]);
        assert!(all.body.starts_with("\n-- \nMe"));
        let f = answer(&m, Answer::Forward, "me@example.org", "", 0);
        assert_eq!(f.subject, "Fwd: Re: dinner");
        assert!(f.to.is_empty());
        assert!(!valid_address("no at sign") && valid_address("A <a@b.c>") && !valid_address("a@b"));
    }
}
