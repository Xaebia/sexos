// SPDX-License-Identifier: GPL-3.0-only
//! Valentine's offline store: accounts, folders and a summary of every message kept
//! on the computer, so the inbox opens, reads and searches with no network. Whole
//! messages are kept by the program as files of their own (`body_path`); this crate
//! does no I/O.
//!
//! The text form is one record per line, fields separated by tabs, with `\t`, `\n`
//! and `\\` escaped. Lines start with a record word: `account`, `folder`, `mail`.
//! Unknown words are skipped, so newer files open in older Valentines.
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::message::{self, Message};

const ONES: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;

/// Borrow-free SWAR byte-equality mask: bit 7 of each matching lane is set, zero false positives.
#[inline(always)]
fn eq_mask_u64(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LOW7).wrapping_add(LOW7)) | x | LOW7)
}

#[inline]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let splat = (needle as u64) * ONES;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = eq_mask_u64(w, splat);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_escape(bytes: &[u8]) -> Option<usize> {
    const TAB: u64 = (b'\t' as u64) * ONES;
    const LF: u64 = (b'\n' as u64) * ONES;
    const CR: u64 = (b'\r' as u64) * ONES;
    const BS: u64 = (b'\\' as u64) * ONES;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = eq_mask_u64(w, TAB) | eq_mask_u64(w, LF) | eq_mask_u64(w, CR) | eq_mask_u64(w, BS);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if matches!(bytes[i], b'\t' | b'\n' | b'\r' | b'\\') {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn push_u64(mut v: u64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_i64(v: i64, out: &mut String) {
    if v < 0 {
        out.push('-');
        push_u64(v.unsigned_abs(), out);
    } else {
        push_u64(v as u64, out);
    }
}

#[inline(always)]
fn eq_ascii_ci(a: &[u8], lower: &[u8]) -> bool {
    a.len() == lower.len()
        && a.iter()
            .zip(lower)
            .all(|(&x, &y)| x == y || (y.is_ascii_lowercase() && x == y - 32))
}

#[inline(always)]
fn starts_with_ascii_ci(hay: &[u8], lower_prefix: &[u8]) -> bool {
    hay.len() >= lower_prefix.len() && eq_ascii_ci(&hay[..lower_prefix.len()], lower_prefix)
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    b <= b' ' && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn trim_tag(raw: &str) -> &[u8] {
    let bytes = raw.as_bytes();
    let mut lo = 0;
    let mut hi = bytes.len();
    while lo < hi && is_ascii_ws(bytes[lo]) {
        lo += 1;
    }
    while hi > lo && is_ascii_ws(bytes[hi - 1]) {
        hi -= 1;
    }
    let slice = &bytes[lo..hi];
    if slice.first().is_some_and(|&b| b >= 0x80) || slice.last().is_some_and(|&b| b >= 0x80) {
        raw.trim().as_bytes()
    } else {
        slice
    }
}

#[inline]
fn is_block_tag(tag: &[u8]) -> bool {
    const BLOCKS: [&[u8]; 10] = [
        b"br", b"p", b"/p", b"div", b"/div", b"tr", b"li", b"h1", b"h2", b"h3",
    ];
    for &t in &BLOCKS {
        if tag.len() >= t.len()
            && eq_ascii_ci(&tag[..t.len()], t)
            && (tag.len() == t.len() || tag[t.len()] == b' ' || tag[t.len()] == b'/')
        {
            return true;
        }
    }
    false
}

/// Decodes the 6 HTML entities matching the original chained `.replace()` calls identically.
fn decode_html_entities(src: &str) -> String {
    let bytes = src.as_bytes();
    let Some(first) = find_byte(bytes, b'&') else {
        return src.to_string();
    };
    let mut out = String::with_capacity(src.len());
    let mut start = 0;
    let mut i = first;
    loop {
        out.push_str(&src[start..i]);
        let tail = &bytes[i + 1..];
        if tail.starts_with(b"nbsp;") {
            out.push(' ');
            start = i + 6;
        } else if tail.starts_with(b"amp;") {
            let after = &tail[4..];
            if after.starts_with(b"lt;")
                || after.starts_with(b"gt;")
                || after.starts_with(b"quot;")
                || after.starts_with(b"#39;")
            {
                return src
                    .replace("&nbsp;", " ")
                    .replace("&amp;", "&")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&quot;", "\"")
                    .replace("&#39;", "'");
            }
            out.push('&');
            start = i + 5;
        } else if tail.starts_with(b"lt;") {
            out.push('<');
            start = i + 4;
        } else if tail.starts_with(b"gt;") {
            out.push('>');
            start = i + 4;
        } else if tail.starts_with(b"quot;") {
            out.push('"');
            start = i + 6;
        } else if tail.starts_with(b"#39;") {
            out.push('\'');
            start = i + 5;
        } else {
            out.push('&');
            start = i + 1;
        }
        match find_byte(&bytes[start..], b'&') {
            Some(off) => i = start + off,
            None => {
                out.push_str(&src[start..]);
                return out;
            }
        }
    }
}

/// The flags Valentine shows and changes.
pub mod flag {
    pub const SEEN: u8 = 1;
    pub const FLAGGED: u8 = 2;
    pub const ANSWERED: u8 = 4;
    pub const DRAFT: u8 = 8;
    pub const DELETED: u8 = 16;
    pub const FORWARDED: u8 = 32;
}

pub fn flags_from_imap(list: &[String]) -> u8 {
    let mut f = 0;
    for x in list {
        f |= match x.to_ascii_lowercase().as_str() {
            "\\seen" => flag::SEEN, "\\flagged" => flag::FLAGGED, "\\answered" => flag::ANSWERED,
            "\\draft" => flag::DRAFT, "\\deleted" => flag::DELETED, "$forwarded" => flag::FORWARDED, _ => 0,
        };
    }
    f
}
pub fn imap_flag(f: u8) -> &'static str {
    match f { flag::SEEN => "\\Seen", flag::FLAGGED => "\\Flagged", flag::ANSWERED => "\\Answered", flag::DRAFT => "\\Draft", flag::DELETED => "\\Deleted", _ => "$Forwarded" }
}

/// What a folder is for, from its IMAP special-use flag (RFC 6154) or its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role { Inbox, Drafts, Sent, Archive, Junk, Trash, Other }
impl Role {
    pub fn of(name: &str, flags: &[String]) -> Role {
        if name.eq_ignore_ascii_case("INBOX") { return Role::Inbox; }
        for f in flags {
            match f.to_ascii_lowercase().as_str() {
                "\\sent" => return Role::Sent, "\\drafts" => return Role::Drafts, "\\trash" => return Role::Trash,
                "\\junk" => return Role::Junk, "\\archive" | "\\all" => return Role::Archive, _ => {}
            }
        }
        let leaf = name.rsplit(['/', '.']).next().unwrap_or(name).to_ascii_lowercase();
        match leaf.as_str() {
            "sent" | "sent items" | "sent mail" | "sent messages" => Role::Sent,
            "drafts" => Role::Drafts,
            "trash" | "deleted items" | "deleted messages" | "bin" => Role::Trash,
            "junk" | "spam" | "junk e-mail" => Role::Junk,
            "archive" | "archives" | "all mail" => Role::Archive,
            _ => Role::Other,
        }
    }
    pub fn word(self) -> &'static str {
        match self { Role::Inbox => "inbox", Role::Drafts => "drafts", Role::Sent => "sent", Role::Archive => "archive", Role::Junk => "junk", Role::Trash => "trash", Role::Other => "other" }
    }
    fn from_word(w: &str) -> Role {
        match w {
            "inbox" => Role::Inbox,
            "drafts" => Role::Drafts,
            "sent" => Role::Sent,
            "archive" => Role::Archive,
            "junk" => Role::Junk,
            "trash" => Role::Trash,
            _ => Role::Other,
        }
    }
    /// The name Valentine shows for the folder.
    pub fn label(self) -> Option<&'static str> {
        match self { Role::Inbox => Some("Inbox"), Role::Drafts => Some("Drafts"), Role::Sent => Some("Sent"), Role::Archive => Some("Archive"), Role::Junk => Some("Junk"), Role::Trash => Some("Trash"), Role::Other => None }
    }
}

/// How the account signs in. The secret itself is always a keychain entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignIn { Password, OAuth }

/// One mail account. `entry` names the Leeloo keychain entry holding its password or
/// token; the value never reaches Valentine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Account {
    pub id: String,
    pub name: String,
    pub email: String,
    pub user: String,
    pub imap_host: String,
    pub imap_port: u16,
    pub smtp_host: String,
    pub smtp_port: u16,
    pub sign_in: SignIn,
    pub entry: String,
    /// Shown under the person's messages.
    pub signature: String,
}

impl Account {
    /// `Name <email>` for From.
    pub fn from_header(&self) -> String {
        let email = message::sanitize_header(&self.email);
        if self.name.is_empty() { email } else { format!("{} <{email}>", message::encode_word(&self.name)) }
    }
    /// The hosts the keychain entry must allow.
    pub fn hosts(&self) -> String {
        if self.imap_host == self.smtp_host { self.imap_host.clone() } else { format!("{},{}", self.imap_host, self.smtp_host) }
    }
}

/// Well-known providers: (domain suffixes, IMAP host, SMTP host, sign-in, where to get
/// an app password). Ports are 993 and 465 (TLS from the first byte).
pub struct Provider { pub domains: &'static [&'static str], pub imap: &'static str, pub smtp: &'static str, pub sign_in: SignIn, pub help: &'static str }
pub const PROVIDERS: &[Provider] = &[
    Provider { domains: &["gmail.com", "googlemail.com"], imap: "imap.gmail.com", smtp: "smtp.gmail.com", sign_in: SignIn::Password, help: "Use an app password from myaccount.google.com/apppasswords" },
    Provider { domains: &["fastmail.com", "fastmail.fm", "messagingengine.com"], imap: "imap.fastmail.com", smtp: "smtp.fastmail.com", sign_in: SignIn::Password, help: "Use an app password from Fastmail's Settings > Privacy & Security" },
    Provider { domains: &["outlook.com", "hotmail.com", "live.com", "msn.com"], imap: "outlook.office365.com", smtp: "smtp-mail.outlook.com", sign_in: SignIn::OAuth, help: "Microsoft accounts sign in with OAuth (coming soon)" },
    Provider { domains: &["icloud.com", "me.com", "mac.com"], imap: "imap.mail.me.com", smtp: "smtp.mail.me.com", sign_in: SignIn::Password, help: "Use an app-specific password from account.apple.com" },
    Provider { domains: &["yahoo.com", "ymail.com"], imap: "imap.mail.yahoo.com", smtp: "smtp.mail.yahoo.com", sign_in: SignIn::Password, help: "Use an app password from Yahoo's Account Security page" },
    Provider { domains: &["proton.me", "protonmail.com"], imap: "127.0.0.1", smtp: "127.0.0.1", sign_in: SignIn::Password, help: "Proton needs its Bridge, which SexOS can't run yet" },
    Provider { domains: &["posteo.de", "posteo.net"], imap: "posteo.de", smtp: "posteo.de", sign_in: SignIn::Password, help: "Your Posteo password" },
    Provider { domains: &["mailbox.org"], imap: "imap.mailbox.org", smtp: "smtp.mailbox.org", sign_in: SignIn::Password, help: "Your mailbox.org password" },
    Provider { domains: &["gmx.net", "gmx.de", "gmx.com"], imap: "imap.gmx.net", smtp: "mail.gmx.net", sign_in: SignIn::Password, help: "Turn on IMAP in GMX's settings first" },
];

pub fn provider_for(email: &str) -> Option<&'static Provider> {
    let domain = email.rsplit('@').next()?.to_ascii_lowercase();
    PROVIDERS.iter().find(|p| p.domains.iter().any(|d| domain == *d))
}

/// An account for `email` with its provider's servers filled in where known, else
/// `imap.DOMAIN` and `smtp.DOMAIN` for the person to check.
pub fn guess_account(name: &str, email: &str) -> Account {
    let domain = email.rsplit('@').next().unwrap_or("").to_ascii_lowercase();
    let (imap, smtp, sign_in) = match provider_for(email) {
        Some(p) => (p.imap.to_string(), p.smtp.to_string(), p.sign_in),
        None if !domain.is_empty() => (format!("imap.{domain}"), format!("smtp.{domain}"), SignIn::Password),
        None => (String::new(), String::new(), SignIn::Password),
    };
    Account {
        id: entry_name(email), name: name.into(), email: email.into(), user: email.into(), imap_host: imap, imap_port: 993, smtp_host: smtp, smtp_port: 465,
        sign_in, entry: entry_name(email), signature: String::new(),
    }
}

/// The keychain entry name for an address: `mail.` and the address with `@` as `.at.`,
/// cut to the keychain's 64-byte names (`mail.me.at.example.org`).
pub fn entry_name(email: &str) -> String {
    let mut s = String::from("mail.");
    for c in email.chars() {
        match c { '@' => s.push_str(".at."), c if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' => s.push(c.to_ascii_lowercase()), _ => s.push('_') }
    }
    s.truncate(64);
    s
}

/// One message as the lists show it, without its body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Summary {
    pub uid: u32,
    pub flags: u8,
    /// Unix seconds from the Date header (0 when it had none).
    pub date: i64,
    pub from: String,
    pub to: String,
    pub cc: String,
    pub subject: String,
    pub message_id: String,
    pub in_reply_to: String,
    /// Space-separated.
    pub references: String,
    pub size: u32,
    /// The start of the text, on one line, for the list and the search.
    pub snippet: String,
    pub attachments: u16,
    /// The body is in the store (`body_path`).
    pub cached: bool,
}

pub const SNIPPET_CHARS: usize = 600;

/// One line of up to `n` characters from a message's text, quoted lines and
/// signature skipped.
pub fn snippet(m: &Message, n: usize) -> String {
    let html_owned;
    let text = match m.text.as_deref() {
        Some(t) => t,
        None => match m.html.as_deref() {
            Some(h) => { html_owned = strip_html(h); html_owned.as_str() }
            None => "",
        },
    };
    let mut out = String::new();
    let mut chars = 0usize;
    for line in text.lines() {
        let l = line.trim();
        if l == "--" || l == "-- " { break; }
        if l.is_empty() || l.starts_with('>') { continue; }
        if !out.is_empty() { out.push(' '); chars += 1; }
        out.push_str(l);
        chars += l.chars().count();
        if chars >= n { break; }
    }
    if chars <= n { out } else { out.chars().take(n).collect() }
}

/// The visible text of HTML, roughly: tags dropped, common entities decoded, script
/// and style skipped.
pub fn strip_html(h: &str) -> String {
    let bytes = h.as_bytes();
    let mut out = String::with_capacity(h.len());
    let mut pos = 0usize;
    let mut skip_until: Option<&'static [u8]> = None;
    let mut has_amp = false;
    while let Some(rel) = find_byte(&bytes[pos..], b'<') {
        let lt = pos + rel;
        if skip_until.is_none() && lt > pos {
            let chunk = &h[pos..lt];
            if !has_amp && find_byte(chunk.as_bytes(), b'&').is_some() {
                has_amp = true;
            }
            out.push_str(chunk);
        }
        let Some(gt_rel) = find_byte(&bytes[lt..], b'>') else {
            pos = bytes.len();
            break;
        };
        let gt = lt + gt_rel;
        let tag = trim_tag(&h[lt + 1..gt]);
        pos = gt + 1;
        if let Some(end) = skip_until {
            if starts_with_ascii_ci(tag, end) {
                skip_until = None;
            }
            continue;
        }
        if starts_with_ascii_ci(tag, b"script") {
            skip_until = Some(b"/script");
        } else if starts_with_ascii_ci(tag, b"style") {
            skip_until = Some(b"/style");
        }
        if is_block_tag(tag) {
            out.push('\n');
        }
    }
    if skip_until.is_none() && pos < bytes.len() {
        let chunk = &h[pos..];
        if !has_amp && find_byte(chunk.as_bytes(), b'&').is_some() {
            has_amp = true;
        }
        out.push_str(chunk);
    }
    if has_amp { decode_html_entities(&out) } else { out }
}

impl Summary {
    pub fn of(uid: u32, flags: u8, raw: &[u8]) -> Summary {
        let m = message::parse(raw);
        let h = &m.headers;
        Summary {
            uid, flags, date: h.get("date").and_then(crate::date::parse).unwrap_or(0),
            from: m.from(), to: h.text("to").unwrap_or_default(), cc: h.text("cc").unwrap_or_default(), subject: m.subject(),
            message_id: m.message_id().unwrap_or_default(), in_reply_to: m.in_reply_to().unwrap_or_default(), references: m.references().join(" "),
            size: raw.len() as u32, snippet: snippet(&m, SNIPPET_CHARS), attachments: m.attachments.len().min(u16::MAX as usize) as u16, cached: true,
        }
    }
    pub fn seen(&self) -> bool { self.flags & flag::SEEN != 0 }
    pub fn flagged(&self) -> bool { self.flags & flag::FLAGGED != 0 }
    /// The sender's name, or the address when there is none.
    pub fn from_name(&self) -> String { display_name(&self.from) }
}

/// `Renée <r@x>` → `Renée`; `r@x` → `r@x`.
pub fn display_name(v: &str) -> String {
    match v.find('<') {
        Some(i) if !v[..i].trim().is_empty() => v[..i].trim().trim_matches('"').to_string(),
        _ => message::address(v).to_string(),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Folder {
    pub account: String,
    pub name: String,
    pub role: Option<Role>,
    pub uid_validity: u32,
    pub uid_next: u32,
    /// Newest last (by UID).
    pub mail: Vec<Summary>,
}

impl Folder {
    pub fn role(&self) -> Role { self.role.unwrap_or(Role::Other) }
    pub fn unread(&self) -> usize { self.mail.iter().filter(|m| !m.seen() && m.flags & flag::DELETED == 0).count() }
    pub fn get(&self, uid: u32) -> Option<&Summary> { self.mail.binary_search_by_key(&uid, |m| m.uid).ok().map(|i| &self.mail[i]) }
    pub fn get_mut(&mut self, uid: u32) -> Option<&mut Summary> { self.mail.binary_search_by_key(&uid, |m| m.uid).ok().map(move |i| &mut self.mail[i]) }
    /// Adds or replaces, keeping UID order.
    pub fn put(&mut self, s: Summary) {
        match self.mail.binary_search_by_key(&s.uid, |m| m.uid) { Ok(i) => self.mail[i] = s, Err(i) => self.mail.insert(i, s) }
    }
    pub fn remove(&mut self, uid: u32) -> Option<Summary> { self.mail.binary_search_by_key(&uid, |m| m.uid).ok().map(|i| self.mail.remove(i)) }
    /// What the folder is called in the sidebar.
    pub fn label(&self) -> String {
        self.role().label().map(String::from).unwrap_or_else(|| self.name.rsplit(['/', '.']).next().unwrap_or(&self.name).to_string())
    }
}

/// Everything Valentine keeps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mailstore {
    pub accounts: Vec<Account>,
    pub folders: Vec<Folder>,
}

/// Where a message's whole text is kept, under the store's folder: one folder per
/// account and mailbox (named by a hash, since mailbox names may hold anything).
pub fn body_path(account: &str, folder: &str, uid_validity: u32, uid: u32) -> String {
    format!("mail/{}/{:08x}-{uid_validity}/{uid}.eml", safe(account), fnv(folder.as_bytes()))
}
pub fn folder_dir(account: &str, folder: &str, uid_validity: u32) -> String {
    format!("mail/{}/{:08x}-{uid_validity}", safe(account), fnv(folder.as_bytes()))
}
fn safe(s: &str) -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect() }
fn fnv(b: &[u8]) -> u32 { b.iter().fold(0x811c_9dc5u32, |h, c| (h ^ *c as u32).wrapping_mul(0x0100_0193)) }

#[inline]
fn esc(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let Some(mut i) = find_escape(bytes) else {
        out.push_str(s);
        return;
    };
    let mut start = 0;
    loop {
        out.push_str(&s[start..i]);
        match bytes[i] {
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\\' => out.push_str("\\\\"),
            _ => {}
        }
        start = i + 1;
        match find_escape(&bytes[start..]) {
            Some(off) => i = start + off,
            None => {
                out.push_str(&s[start..]);
                return;
            }
        }
    }
}

#[inline]
fn unesc_into(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let Some(mut i) = find_byte(bytes, b'\\') else {
        out.push_str(s);
        return;
    };
    let mut start = 0;
    loop {
        out.push_str(&s[start..i]);
        let next = i + 1;
        if next >= bytes.len() {
            return;
        }
        match bytes[next] {
            b't' => { out.push('\t'); start = next + 1; }
            b'n' => { out.push('\n'); start = next + 1; }
            b if b < 128 => { out.push(b as char); start = next + 1; }
            _ => {
                let Some(c) = s[next..].chars().next() else { return };
                out.push(c);
                start = next + c.len_utf8();
            }
        }
        match find_byte(&bytes[start..], b'\\') {
            Some(off) => i = start + off,
            None => {
                out.push_str(&s[start..]);
                return;
            }
        }
    }
}

#[inline]
fn unesc_owned(s: &str) -> String {
    if find_byte(s.as_bytes(), b'\\').is_none() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    unesc_into(s, &mut out);
    out
}

#[inline]
fn unesc_borrow<'a>(s: &'a str, scratch: &'a mut String) -> &'a str {
    if find_byte(s.as_bytes(), b'\\').is_none() {
        return s;
    }
    scratch.clear();
    scratch.reserve(s.len());
    unesc_into(s, scratch);
    scratch.as_str()
}

#[inline(always)]
fn tab_esc(out: &mut String, s: &str) {
    out.push('\t');
    esc(s, out);
}

#[inline(always)]
fn tab_u64(out: &mut String, v: u64) {
    out.push('\t');
    push_u64(v, out);
}

#[inline(always)]
fn tab_i64(out: &mut String, v: i64) {
    out.push('\t');
    push_i64(v, out);
}

impl Mailstore {
    pub fn account(&self, id: &str) -> Option<&Account> { self.accounts.iter().find(|a| a.id == id) }
    pub fn folder(&self, account: &str, name: &str) -> Option<&Folder> { self.folders.iter().find(|f| f.account == account && f.name == name) }
    pub fn folder_mut(&mut self, account: &str, name: &str) -> Option<&mut Folder> { self.folders.iter_mut().find(|f| f.account == account && f.name == name) }
    /// The account's folder with `role` (its first, if several claim it).
    pub fn folder_with(&self, account: &str, role: Role) -> Option<&Folder> { self.folders.iter().find(|f| f.account == account && f.role() == role) }
    /// The folder, made empty if it was not there.
    pub fn folder_entry(&mut self, account: &str, name: &str) -> &mut Folder {
        if let Some(i) = self.folders.iter().position(|f| f.account == account && f.name == name) { return &mut self.folders[i]; }
        self.folders.push(Folder { account: account.into(), name: name.into(), ..Folder::default() });
        self.folders.last_mut().unwrap()
    }
    /// An account's folders in sidebar order: Inbox, Drafts, Sent, Archive, Junk,
    /// Trash, then the rest by name.
    pub fn sidebar(&self, account: &str) -> Vec<&Folder> {
        let mut v: Vec<&Folder> = self.folders.iter().filter(|f| f.account == account).collect();
        v.sort_by(|a, b| a.role().cmp(&b.role()).then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase())));
        v
    }
    pub fn put_account(&mut self, a: Account) {
        match self.accounts.iter().position(|x| x.id == a.id) { Some(i) => self.accounts[i] = a, None => self.accounts.push(a) }
    }
    /// Forgets an account and everything kept for it.
    pub fn remove_account(&mut self, id: &str) {
        self.accounts.retain(|a| a.id != id);
        self.folders.retain(|f| f.account != id);
    }

    pub fn to_text(&self) -> String {
        let mut est = 24usize;
        for a in &self.accounts {
            est += 32 + a.id.len() + a.name.len() + a.email.len() + a.user.len()
                + a.imap_host.len() + a.smtp_host.len() + a.entry.len() + a.signature.len();
        }
        for f in &self.folders {
            est += 32 + f.account.len() + f.name.len();
            for m in &f.mail {
                est += 48 + m.from.len() + m.to.len() + m.cc.len() + m.subject.len()
                    + m.message_id.len() + m.in_reply_to.len() + m.references.len() + m.snippet.len();
            }
        }
        let mut out = String::with_capacity(est);
        out.push_str("# Valentine mail store 1\n");
        for a in &self.accounts {
            out.push_str("account");
            tab_esc(&mut out, &a.id);
            tab_esc(&mut out, &a.name);
            tab_esc(&mut out, &a.email);
            tab_esc(&mut out, &a.user);
            tab_esc(&mut out, &a.imap_host);
            tab_u64(&mut out, a.imap_port as u64);
            tab_esc(&mut out, &a.smtp_host);
            tab_u64(&mut out, a.smtp_port as u64);
            out.push_str(if a.sign_in == SignIn::OAuth { "\toauth" } else { "\tpassword" });
            tab_esc(&mut out, &a.entry);
            tab_esc(&mut out, &a.signature);
            out.push('\n');
        }
        for f in &self.folders {
            out.push_str("folder");
            tab_esc(&mut out, &f.account);
            tab_esc(&mut out, &f.name);
            out.push('\t');
            out.push_str(f.role.map_or("", Role::word));
            tab_u64(&mut out, f.uid_validity as u64);
            tab_u64(&mut out, f.uid_next as u64);
            out.push('\n');
            for m in &f.mail {
                out.push_str("mail");
                tab_u64(&mut out, m.uid as u64);
                tab_u64(&mut out, m.flags as u64);
                tab_i64(&mut out, m.date);
                tab_esc(&mut out, &m.from);
                tab_esc(&mut out, &m.to);
                tab_esc(&mut out, &m.cc);
                tab_esc(&mut out, &m.subject);
                tab_esc(&mut out, &m.message_id);
                tab_esc(&mut out, &m.in_reply_to);
                tab_esc(&mut out, &m.references);
                tab_u64(&mut out, m.size as u64);
                tab_esc(&mut out, &m.snippet);
                tab_u64(&mut out, m.attachments as u64);
                out.push_str(if m.cached { "\t1\n" } else { "\t0\n" });
            }
        }
        out
    }

    pub fn parse(text: &str) -> Mailstore {
        let mut s = Mailstore::default();
        let mut scratch = String::new();
        for l in text.lines() {
            let mut raw = [""; 15];
            let mut nf = 0usize;
            for part in l.split('\t') {
                if nf < 15 {
                    raw[nf] = part;
                }
                nf += 1;
            }
            if nf == 0 {
                continue;
            }
            let tag = unesc_borrow(raw[0], &mut scratch);
            match tag {
                "mail" if nf >= 15 => {
                    if let Some(folder) = s.folders.last_mut() {
                        let uid = unesc_borrow(raw[1], &mut scratch).parse().unwrap_or(0);
                        let flags = unesc_borrow(raw[2], &mut scratch).parse().unwrap_or(0);
                        let date = unesc_borrow(raw[3], &mut scratch).parse().unwrap_or(0);
                        let from = unesc_owned(raw[4]);
                        let to = unesc_owned(raw[5]);
                        let cc = unesc_owned(raw[6]);
                        let subject = unesc_owned(raw[7]);
                        let message_id = unesc_owned(raw[8]);
                        let in_reply_to = unesc_owned(raw[9]);
                        let references = unesc_owned(raw[10]);
                        let size = unesc_borrow(raw[11], &mut scratch).parse().unwrap_or(0);
                        let snippet = unesc_owned(raw[12]);
                        let attachments = unesc_borrow(raw[13], &mut scratch).parse().unwrap_or(0);
                        let cached = unesc_borrow(raw[14], &mut scratch) == "1";
                        let summary = Summary {
                            uid, flags, date, from, to, cc, subject, message_id,
                            in_reply_to, references, size, snippet, attachments, cached,
                        };
                        if folder.mail.last().is_none_or(|m| m.uid < uid) {
                            folder.mail.push(summary);
                        } else {
                            folder.put(summary);
                        }
                    }
                }
                "folder" if nf >= 6 => {
                    let account = unesc_owned(raw[1]);
                    let name = unesc_owned(raw[2]);
                    let role = {
                        let w = unesc_borrow(raw[3], &mut scratch);
                        if w.is_empty() { None } else { Some(Role::from_word(w)) }
                    };
                    let uid_validity = unesc_borrow(raw[4], &mut scratch).parse().unwrap_or(0);
                    let uid_next = unesc_borrow(raw[5], &mut scratch).parse().unwrap_or(0);
                    s.folders.push(Folder {
                        account, name, role, uid_validity, uid_next, mail: Vec::new(),
                    });
                }
                "account" if nf >= 11 => {
                    let id = unesc_owned(raw[1]);
                    let name = unesc_owned(raw[2]);
                    let email = unesc_owned(raw[3]);
                    let user = unesc_owned(raw[4]);
                    let imap_host = unesc_owned(raw[5]);
                    let imap_port = unesc_borrow(raw[6], &mut scratch).parse().unwrap_or(993);
                    let smtp_host = unesc_owned(raw[7]);
                    let smtp_port = unesc_borrow(raw[8], &mut scratch).parse().unwrap_or(465);
                    let sign_in = if unesc_borrow(raw[9], &mut scratch) == "oauth" {
                        SignIn::OAuth
                    } else {
                        SignIn::Password
                    };
                    let entry = unesc_owned(raw[10]);
                    let signature = if nf >= 12 { unesc_owned(raw[11]) } else { String::new() };
                    s.accounts.push(Account {
                        id, name, email, user, imap_host, imap_port, smtp_host, smtp_port,
                        sign_in, entry, signature,
                    });
                }
                _ => {}
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn store_round_trips_and_guesses() {
        let mut s = Mailstore::default();
        let mut a = guess_account("Renée", "renee@gmail.com");
        a.signature = "R.\n\tsent from SexOS".into();
        assert_eq!((a.imap_host.as_str(), a.smtp_host.as_str(), a.entry.as_str()), ("imap.gmail.com", "smtp.gmail.com", "mail.renee.at.gmail.com"));
        assert_eq!(a.from_header(), "=?UTF-8?B?UmVuw6ll?= <renee@gmail.com>");
        assert_eq!(guess_account("", "x@example.org").imap_host, "imap.example.org");
        s.put_account(a.clone());
        let f = s.folder_entry(&a.id, "INBOX");
        f.role = Some(Role::Inbox);
        f.uid_validity = 7;
        f.put(Summary::of(3, flag::SEEN, b"From: A <a@x>\r\nSubject: tab\there\r\nDate: Sat, 14 Nov 2026 02:00:00 +0000\r\n\r\nHello\\world\r\n> quoted\r\nmore\r\n-- \r\nsig\r\n"));
        f.put(Summary { uid: 1, subject: "first".into(), ..Summary::default() });
        assert_eq!(f.mail.iter().map(|m| m.uid).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(f.get(3).unwrap().snippet, "Hello\\world more");
        assert_eq!(f.unread(), 1);
        s.folder_entry(&a.id, "[Gmail]/Sent Mail").role = Some(Role::of("[Gmail]/Sent Mail", &["\\Sent".into()]));
        let text = s.to_text();
        let back = Mailstore::parse(&text);
        assert_eq!(back, s);
        assert_eq!(back.sidebar(&a.id).iter().map(|f| f.label()).collect::<Vec<_>>(), ["Inbox", "Sent"]);
        assert_eq!(Role::of("INBOX.Spam", &[]), Role::Junk);
        assert!(body_path(&a.id, "INBOX", 7, 3).ends_with("-7/3.eml"));
        assert_eq!(strip_html("<p>Hi&nbsp;<b>you</b></p><style>x{}</style><script>bad()</script>ok"), "\nHi you\nok");
    }

    #[test]
    fn fast_paths_match_edge_cases() {
        // Escaped record tag, UTF-8 after backslash, trailing backslash, negative timestamp,
        // out-of-order and duplicate UIDs.
        let raw = "\
# comment\n\
\\mail\t9\t1\t-42\tA\\é\tB\t\tSub\\tLine\\nEnd\tM9\t\t\t7\tS\\\t0\t1\n";
        let mut s = Mailstore::default();
        s.folders.push(Folder { account: "a".into(), name: "INBOX".into(), ..Folder::default() });
        let with_folder = format!("folder\ta\tINBOX\tinbox\t1\t10\n{raw}mail\t3\t2\t5\tf\tt\t\ts\tm\t\t\t1\ts\t0\t0\nmail\t9\t4\t99\tf2\tt2\t\ts2\tm2\t\t\t2\ts2\t1\t1\n");
        let parsed = Mailstore::parse(&with_folder);
        assert_eq!(parsed.folders[0].mail.len(), 2);
        assert_eq!(parsed.folders[0].mail[0].uid, 3);
        assert_eq!(parsed.folders[0].mail[1].uid, 9);
        assert_eq!(parsed.folders[0].mail[1].date, 99);
        assert_eq!(parsed.folders[0].mail[1].flags, 4);
        assert_eq!(Mailstore::parse(&parsed.to_text()), parsed);

        // Chained &amp; entities + uppercase SCRIPT/STYLE + split tag + trailing unclosed tag.
        assert_eq!(strip_html("&amp;lt;x&amp;gt; &amp;nbsp; &amp;quot; &amp;#39;"), "<x> &nbsp; \" '");
        assert_eq!(strip_html("<DIV class=\"a\">one<BR/>two</DIV><SCRIPT>ignore</SCRIPT>three<unclosed"), "\none\ntwo\nthree");
        assert_eq!(strip_html("plain no tags"), "plain no tags");
    }
}
