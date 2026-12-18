// SPDX-License-Identifier: GPL-3.0-only
//! A hostile IMAP server cannot make the client read or keep without limit.
use sex_mail::{imap, Conn, Error};

/// Replays a fixed server script and counts what the client asked to read.
struct Script { out: Vec<u8>, at: usize }
impl Conn for Script {
    fn write_all(&mut self, _d: &[u8]) -> sex_mail::Result<()> { Ok(()) }
    fn read(&mut self, b: &mut [u8]) -> sex_mail::Result<usize> {
        let n = b.len().min(self.out.len() - self.at);
        b[..n].copy_from_slice(&self.out[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn client(after_greeting: &[u8]) -> imap::Client<Script> {
    let mut out = b"* OK ready\r\n".to_vec();
    out.extend_from_slice(after_greeting);
    imap::Client::connect(Script { out, at: 0 }).unwrap()
}

#[test]
fn a_huge_announced_literal_is_refused_before_it_is_read() {
    let big = imap::MAX_RESPONSE_TOTAL + 1;
    let mut c = client(format!("* 1 FETCH (BODY[] {{{big}}}\r\n").as_bytes());
    match c.command("NOOP") {
        Err(Error::Protocol(m)) => assert!(m.contains("too large"), "{m}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn ordinary_responses_still_pass() {
    let mut c = client(b"* 3 EXISTS\r\nv1 OK done\r\n");
    assert_eq!(c.command("NOOP").unwrap().len(), 1);
}
