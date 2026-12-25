// SPDX-License-Identifier: GPL-3.0-only
//! WebDAV (RFC 4918), CalDAV (RFC 4791) and CardDAV (RFC 6352) for SexOS programs,
//! without any I/O, so all of it is tested on the host.
//!
//! - [`xml`]: a small namespace-aware XML reader.
//! - [`dav`]: PROPFIND and REPORT bodies (calendar-query, addressbook-query,
//!   sync-collection) and the multistatus replies they get.
//! - [`sync`]: two-way sync of one collection: ctag and sync-token to see whether
//!   anything changed, etags to see what, PUT with If-Match / If-None-Match, DELETE,
//!   and the conflict rule: the server wins and the local copy is kept as a note.
//!
//! A program moves the bytes through a [`DavTransport`]. Paths are relative to the
//! account's origin and no credentials pass through this crate: the transport adds
//! them. Today the transport is direct HTTP with a credentials file in the program's
//! own folder ([`FileAccount`]); the Multipass account service will take its place.
#![no_std]

extern crate alloc;

pub mod dav;
pub mod sync;
pub mod xml;

use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The transport could not reach the server (its own error kept as a number).
    Transport(u32),
    /// The server answered with this status where success was needed.
    Status(u16),
    /// A reply that is not XML we can read.
    Xml(xml::Error),
    /// An address that is not `http(s)://host[:port]/path`.
    Address,
}

impl From<xml::Error> for Error { fn from(e: xml::Error) -> Error { Error::Xml(e) } }

/// What the server answered: the status, the ETag header when it sent one, the body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DavResponse { pub status: u16, pub etag: Option<String>, pub body: Vec<u8> }

/// The way requests reach the server. `path` is relative to the account's origin
/// (`/dav/calendars/me/home/`); the only headers given are the ones a program may set
/// (Depth, If-Match, If-None-Match, Prefer, Accept); credentials are the transport's.
pub trait DavTransport {
    fn request(&mut self, method: &str, path: &str, content_type: &str, headers: &[(&str, &str)], body: &[u8]) -> Result<DavResponse, Error>;
}

/// A DAV account as a direct-HTTP transport needs it.
// TODO(Multipass): accounts move to the Multipass account service (sex_pdx::accounts,
// OP 0x2B0: the program asks for a grant and sends "method\npath\ncontent-type\n
// headers\n\nbody" through it; Multipass adds the credentials). A MultipassTransport
// implementing DavTransport replaces DirectHttp + FileAccount then.
pub trait DavAccount {
    /// `http://host:port/dav/` or `https://...`: where discovery starts.
    fn base_url(&self) -> &str;
    /// The Authorization header's value, if the account has credentials.
    fn auth_header(&self) -> Option<String>;
    /// Optional Leeloo Keychain entry name when credentials live in Keychain
    /// rather than `password=` (`Basic {{secret <entry> base64}}`).
    fn keychain_entry(&self) -> Option<&str> { None }
}

/// An account written in the program's own folder:
///
/// ```text
/// url=http://10.0.2.2:8080/dav/calendars/me/
/// user=me
/// password=secret
/// email=me@example.org
/// ```
/// Or with Leeloo Keychain: `entry=calendar.dav.me` (value `user:password` in Keychain).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileAccount { pub url: String, pub user: String, pub password: String, pub email: String, pub entry: String }

impl FileAccount {
    pub fn parse(text: &str) -> Option<FileAccount> {
        let mut a = FileAccount::default();
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let v = String::from(v.trim());
            match k.trim() { "url" => a.url = v, "user" => a.user = v, "password" => a.password = v, "email" => a.email = v, "entry" => a.entry = v, _ => {} }
        }
        if a.url.bytes().any(|b| b <= 0x20 || b == 0x7f) || split_url(&a.url).is_none() { return None; }
        if !a.entry.is_empty() && !is_valid_keychain_entry(&a.entry) { return None; }
        Some(a)
    }
}

impl DavAccount for FileAccount {
    fn base_url(&self) -> &str { &self.url }
    fn auth_header(&self) -> Option<String> {
        if !self.entry.is_empty() {
            if !is_valid_keychain_entry(&self.entry) { return None; }
            return Some(alloc::format!("Basic {{{{secret {} base64}}}}", self.entry));
        }
        if self.user.is_empty() { return None; }
        let mut pair = String::from(&self.user);
        pair.push(':');
        pair.push_str(&self.password);
        let mut out = String::from("Basic ");
        out.push_str(&base64(pair.as_bytes()));
        Some(out)
    }
    fn keychain_entry(&self) -> Option<&str> {
        is_valid_keychain_entry(&self.entry).then_some(self.entry.as_str())
    }
}

pub(crate) fn is_safe_header_value(v: &str) -> bool {
    !v.bytes().any(|b| b < 0x20 || b == 0x7f)
}

pub(crate) fn is_safe_path(path: &str) -> bool {
    path.starts_with('/') && is_safe_header_value(path)
}

pub(crate) fn is_valid_keychain_entry(entry: &str) -> bool {
    !entry.is_empty()
        && entry.len() <= 64
        && entry.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn base64(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `http://host:port/a/b` as its origin (`http://host:port`) and path (`/a/b`).
pub fn split_url(url: &str) -> Option<(&str, &str)> {
    if !is_safe_header_value(url) { return None; }
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"))?;
    let host_end = rest.find('/').unwrap_or(rest.len());
    let host = &rest[..host_end];
    if host.is_empty() || host.bytes().any(|b| b <= 0x20 || matches!(b, b'?' | b'#' | b'\\')) {
        return None;
    }
    let at = url.len() - rest.len() + host_end;
    Some((&url[..at], if at == url.len() { "/" } else { &url[at..] }))
}

fn normalize_path(raw: &str) -> String {
    let (path, suffix) = match raw.find(['?', '#']) {
        Some(i) => (&raw[..i], &raw[i..]),
        None => (raw, ""),
    };
    let trailing = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..") || path == "." || path == "..";
    let mut segs: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => { segs.pop(); }
            s => segs.push(s),
        }
    }
    let mut out = String::with_capacity(raw.len().max(1));
    out.push('/');
    for (idx, seg) in segs.iter().enumerate() {
        if idx > 0 { out.push('/'); }
        out.push_str(seg);
    }
    if trailing && !out.ends_with('/') { out.push('/'); }
    out.push_str(suffix);
    out
}

/// An href from a reply as a path on the same origin: an absolute path stays, a full
/// URL loses its origin, a relative one is joined to `base` (a collection path).
/// Dot segments (`.` and `..`) are normalized without escaping `/`.
pub fn resolve(base: &str, href: &str) -> String {
    let href = href.trim();
    if let Some((_, path)) = split_url(href) { return normalize_path(path); }
    if href.starts_with('/') { return normalize_path(href); }
    let base = split_url(base).map_or(base, |(_, path)| path);
    let mut out = String::from(&base[..base.rfind('/').map_or(0, |i| i + 1)]);
    if out.is_empty() { out.push('/'); }
    out.push_str(href);
    normalize_path(&out)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-decoding for comparing hrefs (`%40` and `@` are the same resource).
pub fn unpercent(path: &str) -> String {
    let b = path.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| String::from(path))
}

/// A resource name made from a UID: letters, digits and `-_.@` kept, the rest `_`.
pub fn resource_name(uid: &str, ext: &str) -> String {
    let mut out: String = uid.chars().take(120).map(|c| if c.is_ascii_alphanumeric() || "-_.@".contains(c) { c } else { '_' }).collect();
    if out.is_empty() || out.bytes().all(|b| b == b'.') {
        out.clear();
        out.push_str("item");
    }
    out.push_str(ext);
    out
}
