// SPDX-License-Identifier: GPL-3.0-only
//! Mail for Valentine, SexOS's inbox: IMAP (with IDLE) and SMTP clients, RFC 5322 and
//! MIME parsing, conversation threading, and [`fixture`], a small in-memory IMAP+SMTP
//! server the host tests and the QEMU gate talk to.
//!
//! Protocols run over a [`Conn`]: on SexOS that is a sex-net TCP flow with TLS; in tests
//! it is the fixture. Authentication is a separate step ([`imap::Client::authenticate`],
//! [`smtp::Client::authenticate`]) so Multipass can run it with the secret from Shibari
//! and hand Valentine the already-authenticated flow: Valentine never sees a password.
#![no_std]
extern crate alloc;

pub mod b64;
pub mod compose;
pub mod contacts;
pub mod date;
pub mod fixture;
pub mod imap;
pub mod message;
pub mod oauth;
pub mod outbox;
pub mod search;
pub mod smtp;
pub mod store;
pub mod sync;
pub mod thread;

use alloc::string::String;
use alloc::vec::Vec;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The connection closed or failed.
    Io,
    /// The server said something we could not parse.
    Protocol(String),
    /// The server refused (IMAP NO/BAD, SMTP 4xx/5xx), with its text.
    Refused(String),
}

pub type Result<T> = core::result::Result<T, Error>;

/// A byte stream: a TLS flow on SexOS, an in-memory server in tests.
pub trait Conn {
    fn write_all(&mut self, data: &[u8]) -> Result<()>;
    /// Read at least one byte, blocking until some arrive. Returns 0 at end of stream.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize>;
    /// Non-blocking read for event loops (IMAP IDLE): returns `Ok(None)` when no bytes
    /// are ready yet, `Ok(Some(0))` at end of stream, or `Ok(Some(n))` with bytes read.
    fn read_nonblocking(&mut self, _buf: &mut [u8]) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Upgrade a plaintext TCP connection to TLS in place (STARTTLS on IMAP 143 / SMTP 587).
    fn start_tls(&mut self) -> Result<()> {
        Err(Error::Refused("STARTTLS is not supported on this connection".into()))
    }
    /// Send `data`, in which `{{secret NAME ...}}` stands for a Leeloo keychain value,
    /// with the value filled in by whoever holds it (on SexOS the network service, on
    /// the flow's checked TLS host only). The program never sees the value.
    fn write_secret(&mut self, _data: &[u8]) -> Result<()> {
        Err(Error::Refused("this connection can't fill keychain secrets".into()))
    }
}

/// Line reader over a [`Conn`], keeping leftovers between calls.
pub struct Lines<C: Conn> { pub conn: C, buf: Vec<u8> }

impl<C: Conn> Lines<C> {
    pub fn new(conn: C) -> Self { Self { conn, buf: Vec::new() } }

    fn fill(&mut self) -> Result<()> {
        let mut tmp = [0u8; 4096];
        let n = self.conn.read(&mut tmp)?;
        if n == 0 { return Err(Error::Io); }
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(())
    }

    /// Non-blocking fill for IDLE polling. Returns `true` if any bytes arrived.
    pub fn try_fill(&mut self) -> Result<bool> {
        let mut tmp = [0u8; 4096];
        match self.conn.read_nonblocking(&mut tmp)? {
            None => Ok(false),
            Some(0) => Err(Error::Io),
            Some(n) => {
                self.buf.extend_from_slice(&tmp[..n]);
                Ok(true)
            }
        }
    }

    /// One line without its CRLF.
    pub fn line(&mut self) -> Result<Vec<u8>> {
        loop {
            if let Some(i) = self.buf.windows(2).position(|w| w == b"\r\n") {
                let line = self.buf[..i].to_vec();
                self.buf.drain(..i + 2);
                return Ok(line);
            }
            if self.buf.len() > 1 << 20 { return Err(Error::Protocol("line too long".into())); }
            self.fill()?;
        }
    }

    /// Non-blocking line read: returns `Ok(None)` if no complete CRLF line is buffered yet.
    pub fn try_line(&mut self) -> Result<Option<Vec<u8>>> {
        loop {
            if let Some(i) = self.buf.windows(2).position(|w| w == b"\r\n") {
                let line = self.buf[..i].to_vec();
                self.buf.drain(..i + 2);
                return Ok(Some(line));
            }
            if self.buf.len() > 1 << 20 { return Err(Error::Protocol("line too long".into())); }
            if !self.try_fill()? { return Ok(None); }
        }
    }

    /// Reject trailing pipelined plaintext bytes before starting TLS (CVE-2021-33503 / STARTTLS buffering).
    pub fn ensure_clean_starttls(&self) -> Result<()> {
        if !self.buf.is_empty() {
            return Err(Error::Protocol("unexpected pipelined data before STARTTLS".into()));
        }
        Ok(())
    }

    /// Exactly `n` bytes (an IMAP literal).
    pub fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        while self.buf.len() < n { self.fill()?; }
        Ok(self.buf.drain(..n).collect())
    }

    pub fn send(&mut self, data: &[u8]) -> Result<()> { self.conn.write_all(data) }
}

/// Authentication material, supplied by Multipass from Shibari.
pub enum Auth<'a> {
    Plain { user: &'a str, password: &'a str },
    /// OAuth 2 bearer (Gmail, Outlook): SASL XOAUTH2.
    XOAuth2 { user: &'a str, token: &'a str },
    /// The secret is the Leeloo keychain entry `entry`: the sign-in goes as a
    /// placeholder through [`Conn::write_secret`].
    Keychain { mech: Mech, user: &'a str, entry: &'a str },
}

/// The SASL mechanism of a keychain sign-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mech { Plain, XOAuth2 }

impl Auth<'_> {
    pub(crate) fn sasl(&self) -> Result<(&'static str, String)> {
        let has_ctl = |s: &str| s.bytes().any(|b| b < 0x20 || b == 0x7f);
        let has_keychain_bad = |s: &str| {
            s.is_empty()
                || s.bytes()
                    .any(|b| b <= 0x20 || b == 0x7f || b == b'{' || b == b'}')
        };
        match self {
            Auth::Plain { user, password } => {
                if has_ctl(user) || password.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
                    return Err(Error::Protocol("invalid control character in SASL PLAIN credentials".into()));
                }
                let mut raw = Vec::with_capacity(user.len() + password.len() + 2);
                raw.push(0);
                raw.extend_from_slice(user.as_bytes());
                raw.push(0);
                raw.extend_from_slice(password.as_bytes());
                Ok(("PLAIN", b64::encode(&raw)))
            }
            Auth::XOAuth2 { user, token } => {
                if has_ctl(user) || has_ctl(token) || token.bytes().any(|b| b.is_ascii_whitespace()) {
                    return Err(Error::Protocol("invalid character in SASL XOAUTH2 credentials".into()));
                }
                Ok((
                    "XOAUTH2",
                    b64::encode(alloc::format!("user={user}\x01auth=Bearer {token}\x01\x01").as_bytes()),
                ))
            }
            Auth::Keychain { mech, user, entry } => {
                if has_keychain_bad(entry) || has_keychain_bad(user) {
                    return Err(Error::Protocol("invalid character in keychain auth parameters".into()));
                }
                match mech {
                    Mech::Plain => Ok(("PLAIN", alloc::format!("{{{{secret {entry} plain {user}}}}}"))),
                    Mech::XOAuth2 => Ok(("XOAUTH2", alloc::format!("{{{{secret {entry} xoauth2 {user}}}}}"))),
                }
            }
        }
    }
    pub(crate) fn is_secret(&self) -> bool { matches!(self, Auth::Keychain { .. }) }
}
