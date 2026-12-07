// SPDX-License-Identifier: GPL-3.0-only
//! Kaleidoscope agent control ("co-browsing"): the pieces of the browser's MCP server
//! that need no window or network, so they are tested on the host.
//!
//! - [`http`]: HTTP/1.1 requests read off a loopback connection, and replies.
//! - [`mcp`]: the Model Context Protocol (JSON-RPC 2.0, protocol 2025-06-18) over
//!   Streamable HTTP: `initialize`, `tools/list`, `tools/call` and their answers.
//! - [`snapshot`]: a page as text in reading order, its controls numbered, password
//!   fields never with their value.
//! - [`png`]: the window's pixels as a PNG for `browser_screenshot`.
//!
//! The browser (apps/web/src/agent.rs) owns the listener, the tab and the handoff.
#![no_std]
extern crate alloc;

pub mod http;
pub mod mcp;
pub mod png;
pub mod snapshot;

/// Where the server listens: `http://127.0.0.1:PORT/mcp`.
pub const PORT: u16 = 9223;
/// The token clients send as `Authorization: Bearer TOKEN`, kept in Kaleidoscope's own
/// folder (no other program can read it). A client gets it by pairing: it POSTs
/// `{"name": "Vegavis"}` to `/pair`, the person presses Allow on the card Kaleidoscope
/// shows, and the answer is `{"token": "...", "endpoint": "http://127.0.0.1:9223/mcp"}`.
/// The client keeps it in its own folder; it stays good until the person forgets it.
pub const TOKEN_PATH: &[u8] = b"Kaleidoscope/agent.token";
/// Where a client pairs.
pub const PAIR_PATH: &str = "/pair";

/// A pairing client's name as the card shows it: printable, at most 40 characters.
pub fn client_name(body: &[u8]) -> alloc::string::String {
    let name = serde_json::from_slice::<serde_json::Value>(body).ok().and_then(|v| v.get("name").and_then(|n| n.as_str()).map(alloc::string::String::from)).unwrap_or_default();
    let clean: alloc::string::String = name.chars().filter(|c| !c.is_control() && *c != '"').take(40).collect();
    if clean.trim().is_empty() { alloc::string::String::from("A program") } else { alloc::string::String::from(clean.trim()) }
}

/// `bytes` as standard base64 (with padding).
pub fn base64(bytes: &[u8]) -> alloc::string::String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Compares two secrets in time that doesn't depend on where they differ.
pub fn same_secret(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() { return false; }
    a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base64_matches_rfc4648() {
        for (i, o) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(i.as_bytes()), o);
        }
    }
    #[test]
    fn pairing_names_are_tidied() {
        assert_eq!(client_name(br#"{"name":"Vegavis"}"#), "Vegavis");
        assert_eq!(client_name(br#"{"name":"a\nb\"c"}"#), "abc");
        assert_eq!(client_name(b"junk"), "A program");
        assert_eq!(client_name(br#"{"name":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#).len(), 40);
    }
    #[test]
    fn secrets_compare() {
        assert!(same_secret(b"abc", b"abc"));
        assert!(!same_secret(b"abc", b"abd"));
        assert!(!same_secret(b"abc", b"ab"));
    }
}
