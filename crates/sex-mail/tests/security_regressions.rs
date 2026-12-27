// SPDX-License-Identifier: GPL-3.0-only
//! Security & protocol-hardening regression tests for `sex-mail`:
//! SMTP/IMAP command injection, RFC 5322 header injection, `compose::answer`
//! validation, OAuth PKCE/CSRF/chunked/JSON/keychain hardening, and contact cache bounds.

use sex_mail::compose::{self, Answer, File, Mail};
use sex_mail::contacts::{Contact, ContactCache};
use sex_mail::fixture::{FixtureConn, Store};
use sex_mail::message::{self, Draft};
use sex_mail::oauth::{
    self, decode_chunked, parse_http_response, parse_token_response, token_host, OAuthError,
    OAuthMeta, OAuthTokenStore, PkceSession, StoredOAuthToken, GOOGLE_OAUTH, LOOPBACK_REDIRECT_URI,
};
use sex_mail::{imap, smtp, Auth, Conn, Error, Mech, Result as MailResult};

/// Recording connection that logs every byte written (regular or secret) and replays a script.
struct RecordingConn {
    in_buf: Vec<u8>,
    at: usize,
    written: Vec<u8>,
    written_secret: Vec<u8>,
}

impl RecordingConn {
    fn new(server_script: &[u8]) -> Self {
        Self {
            in_buf: server_script.to_vec(),
            at: 0,
            written: Vec::new(),
            written_secret: Vec::new(),
        }
    }
}

impl Conn for RecordingConn {
    fn write_all(&mut self, data: &[u8]) -> MailResult<()> {
        self.written.extend_from_slice(data);
        Ok(())
    }
    fn write_secret(&mut self, data: &[u8]) -> MailResult<()> {
        self.written_secret.extend_from_slice(data);
        Ok(())
    }
    fn read(&mut self, buf: &mut [u8]) -> MailResult<usize> {
        let n = buf.len().min(self.in_buf.len() - self.at);
        buf[..n].copy_from_slice(&self.in_buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn authed_smtp() -> (smtp::Client<RecordingConn>, usize) {
    let conn = RecordingConn::new(
        b"220 test.example ESMTP\r\n250-test.example\r\n250 AUTH PLAIN XOAUTH2\r\n",
    );
    let c = smtp::Client::connect(conn, "client.example").unwrap();
    let baseline = 0; // We'll inspect deltas via into_conn when needed.
    (c, baseline)
}

fn ready_imap(greeting: &[u8]) -> imap::Client<RecordingConn> {
    imap::Client::connect(RecordingConn::new(greeting)).unwrap()
}

// ---------- SMTP injection & bounds regressions ----------

#[test]
fn smtp_rejects_ehlo_crlf_nul_and_whitespace_injection() {
    for bad in [
        "",
        "host\r\nMAIL FROM:<evil@x.org>",
        "host\nMAIL FROM:<evil@x.org>",
        "host\rMAIL FROM:<evil@x.org>",
        "host\0evil",
        "host\x01evil",
        "host with space",
    ] {
        let conn = RecordingConn::new(b"220 test.example ESMTP\r\n");
        let err = smtp::Client::connect(conn, bad).err().expect("must fail");
        assert!(matches!(err, Error::Protocol(_)), "bad EHLO `{bad:?}` -> {err:?}");
    }
}

#[test]
fn smtp_rejects_command_crlf_nul_and_ctl_injection() {
    for bad in [
        "",
        "NOOP\r\nRCPT TO:<evil@attacker.org>",
        "NOOP\nQUIT",
        "NOOP\rQUIT",
        "NOOP\0QUIT",
        "NOOP\x7f",
        "NOOP\tARG",
    ] {
        let (mut c, _) = authed_smtp();
        let err = c.command(bad, 250).err().expect("must fail");
        assert!(matches!(err, Error::Protocol(_)), "bad cmd `{bad:?}` -> {err:?}");
        let wire = String::from_utf8_lossy(&c.into_conn().written).into_owned();
        assert_eq!(wire, "EHLO client.example\r\n", "no injected bytes sent on wire");
    }
}

#[test]
fn smtp_rejects_mail_from_rcpt_to_and_nul_body_injection() {
    let bad_addrs = [
        "",
        "alice@example.org>\r\nRCPT TO:<evil@attacker.org>",
        "alice@example.org>\nRCPT TO:<evil@attacker.org>",
        "alice@example.org\0",
        "alice@example.org> BODY=8BITMIME",
        "<alice@example.org> <evil@attacker.org>",
        "Alice <alice@example.org> EXTRA",
        "Alice\r\nDATA <alice@example.org>",
        "Alice <alice@example.org>\r\nDATA",
        "not-an-address",
        "a@b..c",
        "a@.b.c",
        "a@b.c.",
    ];
    for bad in bad_addrs {
        let (mut c, _) = authed_smtp();
        let err = c.send(bad, &["bob@example.org"], b"Subject: Hi\r\n\r\nBody\r\n").unwrap_err();
        assert!(matches!(err, Error::Protocol(_)), "MAIL FROM `{bad:?}` -> {err:?}");
        let wire = String::from_utf8_lossy(&c.into_conn().written).into_owned();
        assert_eq!(wire, "EHLO client.example\r\n");

        let (mut c, _) = authed_smtp();
        let err = c.send("alice@example.org", &[bad], b"Subject: Hi\r\n\r\nBody\r\n").unwrap_err();
        assert!(matches!(err, Error::Protocol(_)), "RCPT TO `{bad:?}` -> {err:?}");
        let wire = String::from_utf8_lossy(&c.into_conn().written).into_owned();
        assert_eq!(wire, "EHLO client.example\r\n");
    }

    // Empty recipient list must be rejected before sending MAIL FROM.
    let (mut c, _) = authed_smtp();
    assert!(matches!(c.send("alice@example.org", &[], b"Hi"), Err(Error::Protocol(_))));
    assert_eq!(c.into_conn().written, b"EHLO client.example\r\n");

    // NUL byte in DATA body must be rejected before sending MAIL FROM.
    let (mut c, _) = authed_smtp();
    assert!(matches!(
        c.send("alice@example.org", &["bob@example.org"], b"Subject: Hi\r\n\r\nfoo\0bar"),
        Err(Error::Protocol(_))
    ));
    assert_eq!(c.into_conn().written, b"EHLO client.example\r\n");
}

#[test]
fn smtp_rejects_auth_injection() {
    let bad_auths = [
        Auth::Keychain { mech: Mech::Plain, user: "a@b.org\r\nMAIL FROM:<x@y.org>", entry: "mail.a" },
        Auth::Keychain { mech: Mech::XOAuth2, user: "a@b.org", entry: "mail.a}}\r\nQUIT" },
        Auth::Keychain { mech: Mech::Plain, user: "a@b.org extra", entry: "mail.a" },
        Auth::Keychain { mech: Mech::Plain, user: "a@b.org", entry: "mail.a\0" },
        Auth::Plain { user: "a\0b@x.org", password: "pw" },
        Auth::Plain { user: "a@x.org", password: "pw\0extra" },
        Auth::Plain { user: "a@x.org\r\n", password: "pw" },
        Auth::XOAuth2 { user: "a@x.org\x01auth=Bearer forged", token: "tok" },
        Auth::XOAuth2 { user: "a@x.org", token: "tok\r\nQUIT" },
        Auth::XOAuth2 { user: "a@x.org", token: "tok with space" },
    ];
    for auth in &bad_auths {
        let (mut c, _) = authed_smtp();
        assert!(matches!(c.authenticate(auth), Err(Error::Protocol(_))));
        let conn = c.into_conn();
        assert_eq!(conn.written, b"EHLO client.example\r\n");
        assert!(conn.written_secret.is_empty());
    }
}

#[test]
fn smtp_dot_stuff_prevents_smuggling_variants() {
    // Bare LF and bare CR around a dot line must become CRLF + doubled dot + CRLF.
    assert_eq!(smtp::dot_stuff(b"hi\n.\nQUIT"), b"hi\r\n..\r\nQUIT\r\n");
    assert_eq!(smtp::dot_stuff(b"hi\r.\rQUIT"), b"hi\r\n..\r\nQUIT\r\n");
    assert_eq!(smtp::dot_stuff(b"hi\r\r\n.\r\n"), b"hi\r\n\r\n..\r\n");
    assert_eq!(smtp::dot_stuff(b"."), b"..\r\n");
    assert_eq!(smtp::dot_stuff(b""), b"\r\n");
}

#[test]
fn smtp_bounds_unbounded_multiline_reply() {
    let mut script = b"220 test.example ESMTP\r\n".to_vec();
    for _ in 0..(smtp::MAX_REPLY_LINES + 5) {
        script.extend_from_slice(b"250-line\r\n");
    }
    script.extend_from_slice(b"250 done\r\n");
    let err = smtp::Client::connect(RecordingConn::new(&script), "client.example").err().unwrap();
    assert!(matches!(err, Error::Protocol(_)));
}

// ---------- IMAP injection & bounds regressions ----------

#[test]
fn imap_quote_strips_controls_and_escapes_specials() {
    assert_eq!(imap::quote("a\"b\\c"), "\"a\\\"b\\\\c\"");
    let q = imap::quote("INBOX\"\r\nA2 LOGOUT\0\x07");
    assert!(!q.contains('\r') && !q.contains('\n') && !q.contains('\0') && !q.contains('\x07'));
    assert_eq!(q, "\"INBOX\\\"A2 LOGOUT\"");
}

#[test]
fn imap_rejects_mailbox_crlf_nul_and_ctl_injection() {
    let bad_boxes = [
        "",
        "INBOX\"\r\nA2 LOGOUT",
        "INBOX\r\nA2 EXPUNGE",
        "INBOX\nA2 EXPUNGE",
        "INBOX\rA2 EXPUNGE",
        "INBOX\0evil",
        "INBOX\x1b",
    ];
    for bad in bad_boxes {
        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.select(bad), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());

        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.create(bad), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());

        let mut c = ready_imap(b"* OK [CAPABILITY IMAP4rev1 MOVE] ready\r\n");
        assert!(matches!(c.uid_move("1", bad), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());

        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.append(bad, &["\\Seen"], b"Subject: Hi\r\n\r\nBody"), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());
    }
}

#[test]
fn imap_rejects_command_search_sequence_flag_tag_and_auth_injection() {
    // Raw command and SEARCH criteria
    for bad in ["", "NOOP\r\nA2 LOGOUT", "NOOP\nA2 LOGOUT", "NOOP\0", "NOOP\x7f"] {
        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.command(bad), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());

        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.uid_search(bad), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());
    }

    // Sequence sets
    for bad_set in ["", "0", "1 2", "1:* (BODY[])", "1\r\nA2 LOGOUT", "1,,2", ":5", "1:2:3", "abc"] {
        let mut c = ready_imap(b"* OK [CAPABILITY IMAP4rev1 MOVE UIDPLUS] ready\r\n");
        assert!(matches!(c.uid_fetch(bad_set), Err(Error::Protocol(_))), "fetch {bad_set:?}");
        assert!(matches!(c.uid_fetch_flags(bad_set), Err(Error::Protocol(_))), "flags {bad_set:?}");
        assert!(matches!(c.uid_move(bad_set, "Trash"), Err(Error::Protocol(_))), "move {bad_set:?}");
        assert!(matches!(c.uid_expunge(bad_set), Err(Error::Protocol(_))), "expunge {bad_set:?}");
        assert!(matches!(c.uid_store(bad_set, "+FLAGS", &["\\Seen"]), Err(Error::Protocol(_))), "store {bad_set:?}");
        assert!(c.into_conn().written.is_empty());
    }

    // STORE op and flags
    let mut c = ready_imap(b"* OK ready\r\n");
    assert!(matches!(c.uid_store("1", "+FLAGS (\\Deleted)\r\nA2 LOGOUT", &["\\Seen"]), Err(Error::Protocol(_))));
    assert!(matches!(c.uid_store("1", "BADOP", &["\\Seen"]), Err(Error::Protocol(_))));
    assert!(matches!(c.uid_store("1", "+FLAGS", &["\\Seen) (\\Deleted"]), Err(Error::Protocol(_))));
    assert!(matches!(c.uid_store("1", "+FLAGS", &["\\Seen\r\nA2 LOGOUT"]), Err(Error::Protocol(_))));
    assert!(matches!(c.uid_store("1", "+FLAGS", &[""]), Err(Error::Protocol(_))));
    assert!(matches!(c.append("Sent", &["\\Seen) {0}\r\nA2 LOGOUT"], b"x"), Err(Error::Protocol(_))));
    assert!(matches!(c.append("Sent", &["\\Seen"], b"has\0nul"), Err(Error::Protocol(_))));
    assert!(c.into_conn().written.is_empty());

    // IDLE tag validation
    for bad_tag in ["", "*", "+", "v1\r\nA2 LOGOUT", "v1 bad"] {
        let mut c = ready_imap(b"* OK ready\r\n");
        assert!(matches!(c.idle_done(bad_tag), Err(Error::Protocol(_))));
        assert!(c.into_conn().written.is_empty());
    }

    // AUTH injection
    for auth in [
        Auth::Keychain { mech: Mech::XOAuth2, user: "a@b.org\r\nA2 LOGOUT", entry: "e" },
        Auth::Keychain { mech: Mech::Plain, user: "a@b.org", entry: "e}} extra" },
        Auth::Plain { user: "a\0b", password: "pw" },
        Auth::XOAuth2 { user: "a@b.org\x01auth=Bearer x", token: "tok" },
    ] {
        let mut c = ready_imap(b"* OK [CAPABILITY IMAP4rev1 SASL-IR] ready\r\n");
        assert!(matches!(c.authenticate(&auth), Err(Error::Protocol(_))));
        let conn = c.into_conn();
        assert!(conn.written.is_empty() && conn.written_secret.is_empty());
    }
}

#[test]
fn imap_greeting_capability_stops_at_bracket_and_bounds_parser_and_auth() {
    // Greeting text after `]` must NOT be parsed as capabilities.
    let c = ready_imap(b"* OK [CAPABILITY IMAP4rev1 IDLE] server disabled STARTTLS and MOVE\r\n");
    assert!(c.has("IMAP4REV1"));
    assert!(c.has("IDLE"));
    assert!(!c.has("STARTTLS"), "greeting text after ] must not spoof STARTTLS");
    assert!(!c.has("MOVE"), "greeting text after ] must not spoof MOVE");

    // Deeply nested parens must fail cleanly instead of overflowing the stack.
    let mut nested = b"* OK ready\r\n* 1 FETCH ".to_vec();
    nested.extend(std::iter::repeat_n(b'(', 200));
    nested.extend(std::iter::repeat_n(b')', 200));
    nested.extend_from_slice(b"\r\nv1 OK done\r\n");
    let mut c = imap::Client::connect(RecordingConn::new(&nested)).unwrap();
    assert!(matches!(c.command("NOOP"), Err(Error::Protocol(_))));

    // Hostile server spamming `+ ` during AUTHENTICATE must fail with Protocol error.
    let mut spam = b"* OK [CAPABILITY IMAP4rev1 SASL-IR] ready\r\n".to_vec();
    for _ in 0..20 {
        spam.extend_from_slice(b"+ \r\n");
    }
    let mut c = imap::Client::connect(RecordingConn::new(&spam)).unwrap();
    assert!(matches!(
        c.authenticate(&Auth::XOAuth2 { user: "u@x.org", token: "tok" }),
        Err(Error::Protocol(_))
    ));
}

#[test]
fn starttls_rejects_pipelined_plaintext_bytes_for_imap_and_smtp() {
    // IMAP: server pipelines plaintext bytes right after STARTTLS OK (CVE-2021-33503).
    struct PipelinedImap(RecordingConn);
    impl Conn for PipelinedImap {
        fn write_all(&mut self, data: &[u8]) -> MailResult<()> { self.0.write_all(data) }
        fn read(&mut self, buf: &mut [u8]) -> MailResult<usize> { self.0.read(buf) }
        fn start_tls(&mut self) -> MailResult<()> { Ok(()) }
    }
    let imap_conn = PipelinedImap(RecordingConn::new(
        b"* OK [CAPABILITY IMAP4rev1 STARTTLS] ready\r\nv1 OK Begin TLS\r\n* OK injected plaintext\r\n",
    ));
    let err = imap::Client::connect_starttls(imap_conn).err().unwrap();
    assert!(matches!(err, Error::Protocol(_)), "IMAP STARTTLS must reject pipelined data: {err:?}");

    // SMTP: server pipelines plaintext bytes right after 220 Ready to start TLS.
    let smtp_conn = PipelinedImap(RecordingConn::new(
        b"220 test ESMTP\r\n250-test\r\n250 STARTTLS\r\n220 Go ahead\r\n250 injected plaintext\r\n",
    ));
    let err = smtp::Client::connect_starttls(smtp_conn, "client.example").err().unwrap();
    assert!(matches!(err, Error::Protocol(_)), "SMTP STARTTLS must reject pipelined data: {err:?}");
}

#[test]
fn imap_quoted_mailbox_with_quotes_and_backslashes_works_in_fixture() {
    let store = Store::shared();
    store.borrow_mut().add_user("a@x.org", "pw");
    let mut c = imap::Client::connect(FixtureConn::imap(&store)).unwrap();
    c.authenticate(&Auth::Plain { user: "a@x.org", password: "pw" }).unwrap();
    c.create("Work \"2026\"\\Inbox").unwrap();
    c.select("Work \"2026\"\\Inbox").unwrap();
}

// ---------- Compose, answer, valid_address & header injection regressions ----------

#[test]
fn valid_address_blocks_header_and_angle_bracket_bypasses() {
    assert!(compose::valid_address("alice@example.org"));
    assert!(compose::valid_address("Alice <alice@example.org>"));
    assert!(compose::valid_address("\"Doe, Jane\" <jane@example.org>"));
    assert!(compose::valid_address("=?UTF-8?B?UmVuw6ll?= <renee@gmail.com>"));

    for bad in [
        "Alice\r\nBcc: evil@attacker.org <alice@example.org>",
        "Alice <alice@example.org>\r\nBcc: evil@attacker.org",
        "Alice\nBcc: evil@attacker.org <alice@example.org>",
        "Alice\0 <alice@example.org>",
        "<victim@example.org> <evil@attacker.org>",
        "Alice <alice@example.org> trailing",
        "alice@example.org> BODY=8BITMIME",
        "a@b..c",
        "a@b.c,evil@d.org",
        "Bcc: evil@attacker.org",
    ] {
        assert!(!compose::valid_address(bad), "should reject `{bad:?}`");
    }
}

#[test]
fn compose_answer_filters_invalid_and_header_injected_incoming_fields() {
    // Incoming hostile email using RFC 2047 encoded CRLFs in Reply-To, Cc, Subject, and filename.
    // "alice@example.org\r\nBcc: evil@attacker.org" base64 = YWxpY2VAZXhhbXBsZS5vcmcNCkJjYzogZXZpbEBhdHRhY2tlci5vcmc=
    // "Hello\r\nBcc: evil@attacker.org" base64 = SGVsbG8NCkJjYzogZXZpbEBhdHRhY2tlci5vcmc=
    // "a.pdf\"\r\nX-Injected: yes" base64 = YS5wZGYiDQpYLUluamVjdGVkOiB5ZXM=
    let raw = concat!(
        "From: Legit Sender <legit@example.org>\r\n",
        "Reply-To: =?UTF-8?B?YWxpY2VAZXhhbXBsZS5vcmcNCkJjYzogZXZpbEBhdHRhY2tlci5vcmc=?=\r\n",
        "To: me@example.org, not-valid, Bob <bob@example.org>\r\n",
        "Cc: =?UTF-8?B?YWxpY2VAZXhhbXBsZS5vcmcNCmV2aWxAYXR0YWNrZXIub3Jn?=\r\n",
        "Subject: =?UTF-8?B?SGVsbG8NCkJjYzogZXZpbEBhdHRhY2tlci5vcmc=?=\r\n",
        "Message-ID: <m1@example.org>\r\n",
        "References: <m0@example.org> <bad id>\r\n",
        "Content-Type: multipart/mixed; boundary=\"b1\"\r\n",
        "\r\n",
        "--b1\r\n",
        "Content-Type: text/plain\r\n\r\nhi\r\n",
        "--b1\r\n",
        "Content-Type: application/pdf; name=\"=?UTF-8?B?YS5wZGYiDQpYLUluamVjdGVkOiB5ZXM=?=\"\r\n",
        "Content-Disposition: attachment; filename=\"=?UTF-8?B?YS5wZGYiDQpYLUluamVjdGVkOiB5ZXM=?=\"\r\n",
        "Content-Transfer-Encoding: base64\r\n\r\n",
        "JVBERg==\r\n",
        "--b1--\r\n",
    );
    let m = message::parse(raw.as_bytes());

    // Reply: tainted Reply-To must be discarded and fall back to valid From.
    let reply = compose::answer(&m, Answer::Reply, "Me <me@example.org>", "", 0);
    assert_eq!(reply.to, vec!["Legit Sender <legit@example.org>"]);
    assert!(!reply.subject.contains('\r') && !reply.subject.contains('\n'));
    assert_eq!(reply.references, vec!["m0@example.org", "m1@example.org"]);

    // ReplyAll: invalid "not-valid" and tainted Cc must be excluded; valid Bob kept.
    let all = compose::answer(&m, Answer::ReplyAll, "Me <me@example.org>", "", 0);
    assert_eq!(all.to, vec!["Legit Sender <legit@example.org>"]);
    assert_eq!(all.cc, vec!["Bob <bob@example.org>"]);

    // Forward: attachment name/content-type must not inject MIME headers on build.
    let mut fwd = compose::answer(&m, Answer::Forward, "Me <me@example.org>", "", 0);
    fwd.to = vec!["bob@example.org".into()];
    let built = fwd.build("id1", 1_794_621_600, 0);
    let (hdrs, body) = message::split(&built);
    assert!(hdrs.get("bcc").is_none(), "Subject must not inject Bcc header");
    let body_str = String::from_utf8_lossy(body);
    assert!(!body_str.contains("\r\nX-Injected:"), "Attachment must not inject MIME headers");
}

#[test]
fn mail_build_and_message_compose_prevent_all_header_injections() {
    let mail = Mail {
        from: "Me\r\nBcc: evil@x.org <me@example.org>".into(),
        to: vec!["Bob\r\nX-To-Inj: 1 <bob@example.org>".into()],
        cc: vec!["Carol\nX-Cc-Inj: 1 <carol@example.org>".into()],
        subject: "Hi\r\nBcc: evil@x.org".into(),
        body: "Hello".into(),
        in_reply_to: Some("parent@x.org>\r\nX-Irt-Inj: 1".into()),
        references: vec!["ref@x.org>\r\nX-Ref-Inj: 1".into()],
        attachments: vec![File {
            name: "doc.pdf\"\r\nX-Att-Inj: 1".into(),
            content_type: "application/pdf\r\nX-Ct-Inj: 1".into(),
            data: b"data".to_vec(),
        }],
        ..Mail::default()
    };
    assert!(!mail.problems().is_empty(), "problems() must reject tainted From/To/Cc");

    let raw = mail.build("id\r\nX-Mid-Inj: 1", 1_794_621_600, 0);
    let (hdrs, body) = message::split(&raw);
    for forbidden in ["bcc", "x-to-inj", "x-cc-inj", "x-irt-inj", "x-ref-inj", "x-mid-inj"] {
        assert!(hdrs.get(forbidden).is_none(), "header `{forbidden}` must not be injected");
    }
    let body_str = String::from_utf8_lossy(body);
    assert!(!body_str.contains("\r\nX-Att-Inj:") && !body_str.contains("\r\nX-Ct-Inj:"));

    // Direct message::compose(&Draft) path as well.
    let draft_raw = message::compose(&Draft {
        from: "Me\r\nBcc: evil@x.org <me@example.org>",
        to: &["Bob\r\nX-To-Inj: 1 <bob@example.org>"],
        subject: "Subj\r\nX-Subj-Inj: 1",
        body: "Hello",
        message_id: "m1@x.org>\r\nX-Mid-Inj: 1",
        date: "Sat, 14 Nov 2026 02:00:00 +0000\r\nX-Date-Inj: 1",
        in_reply_to: Some("p@x.org>\r\nX-Irt-Inj: 1"),
        references: &["r@x.org>\r\nX-Ref-Inj: 1"],
    });
    let (dhdrs, _) = message::split(&draft_raw);
    for forbidden in ["bcc", "x-to-inj", "x-subj-inj", "x-mid-inj", "x-date-inj", "x-irt-inj", "x-ref-inj"] {
        assert!(dhdrs.get(forbidden).is_none(), "Draft header `{forbidden}` must not be injected");
    }
}

// ---------- OAuth & Contacts regressions (#1675) ----------

#[test]
fn oauth_extract_code_enforces_csrf_state_and_rejects_controls() {
    let sess = PkceSession::try_start(
        &GOOGLE_OAUTH,
        "alice@gmail.com",
        LOOPBACK_REDIRECT_URI,
        Some("cid-123"),
        [3u8; 48],
    )
    .unwrap();

    // Missing state in callback URL must fail with StateMismatch (OAuth CSRF defense).
    assert_eq!(
        sess.extract_code("http://127.0.0.1:48123/callback?code=attacker_code"),
        Err(OAuthError::StateMismatch)
    );
    assert_eq!(
        sess.extract_code("code=attacker_code"),
        Err(OAuthError::StateMismatch)
    );
    // Raw OOB code with embedded control char must be rejected.
    assert_eq!(sess.extract_code("raw_code\r\nInjected"), Err(OAuthError::MissingCode));
    assert_eq!(sess.extract_code("raw_code\0"), Err(OAuthError::MissingCode));
    // Valid OOB code still works.
    assert_eq!(sess.extract_code("4/0A_valid_oob_code").unwrap(), "4/0A_valid_oob_code");
    // Valid callback with matching state still works.
    let ok_cb = format!("{LOOPBACK_REDIRECT_URI}?code=good_code&state={}", sess.state);
    assert_eq!(sess.extract_code(&ok_cb).unwrap(), "good_code");
}

#[test]
fn oauth_token_host_keychain_body_and_meta_note_block_injection_and_panics() {
    assert_eq!(token_host("https://oauth2.googleapis.com/token"), Some("oauth2.googleapis.com"));
    assert_eq!(token_host("https://oauth2.googleapis.com:443/token"), Some("oauth2.googleapis.com"));
    // Query/fragment delimiters must terminate authority instead of leaking into the host.
    assert_eq!(token_host("https://oauth2.googleapis.com?x=1"), Some("oauth2.googleapis.com"));
    assert_eq!(token_host("https://oauth2.googleapis.com#frag"), Some("oauth2.googleapis.com"));

    // Must reject comma (Leeloo Keychain host-list delimiter), userinfo, CRLF, bad port, HTTP.
    for bad_url in [
        "https://oauth2.googleapis.com,evil.com/token",
        "https://oauth2.googleapis.com@evil.com/token",
        "https://evil.com\r\nHost: oauth2.googleapis.com/token",
        "https://evil.com:99999/token",
        "https://evil.com:0/token",
        "https://*.googleapis.com/token",
        "http://oauth2.googleapis.com/token",
        "https://evil..com/token",
    ] {
        assert_eq!(token_host(bad_url), None, "token_host must reject `{bad_url:?}`");
    }

    // Keychain placeholder injection in refresh_token_keychain_body.
    let body = PkceSession::refresh_token_keychain_body("cid", "entry}}&evil=1\r\n");
    assert!(!body.contains("\r") && !body.contains("\n"));
    assert!(body.contains("refresh_token={{secret entryevil1 url}}"));

    // OAuthMeta::to_note must strip `|` & CRLF so client_id cannot forge token_url.
    let forged = OAuthMeta {
        account_id: "a".into(),
        token_url: "https://oauth2.googleapis.com/token".into(),
        client_id: "bad|https://evil.com\r\n".into(),
        expires_at_ms: 12345,
        has_refresh: true,
    };
    let forged_note = forged.to_note();
    assert!(!forged_note.contains('\r') && !forged_note.contains('\n'));
    assert_eq!(forged_note.matches('|').count(), 3);
    let parsed = OAuthMeta::from_note("a", &forged_note).unwrap();
    assert_eq!(parsed.token_url, "https://oauth2.googleapis.com/token");

    // And must not panic on multibyte UTF-8 truncation at 200 bytes.
    let long_utf8 = OAuthMeta {
        account_id: "a".into(),
        token_url: "https://oauth2.googleapis.com/token".into(),
        client_id: "é".repeat(120),
        expires_at_ms: 12345,
        has_refresh: true,
    };
    let note = long_utf8.to_note();
    assert!(note.len() <= 200);
    assert!(core::str::from_utf8(note.as_bytes()).is_ok());
}

#[test]
fn oauth_http_chunked_and_json_parser_resist_overflow_oom_and_spoofing() {
    // Integer overflow in chunk size (`usize::MAX` / `usize::MAX - 1`) must return Err, not panic.
    assert!(decode_chunked(b"ffffffffffffffff\r\nabc\r\n").is_err());
    assert!(decode_chunked(b"fffffffffffffffe\r\nabc\r\n").is_err());
    // Signed hex size must be rejected.
    assert!(decode_chunked(b"+5\r\nhello\r\n0\r\n\r\n").is_err());
    // Oversized Content-Length and truncated body must be rejected.
    assert!(parse_http_response(b"HTTP/1.1 200 OK\r\nContent-Length: 99999999\r\n\r\n{}").is_err());
    assert!(parse_http_response(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{}").is_err());
    assert!(
        parse_http_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\n{}")
            .is_err()
    );

    // Multi-byte UTF-8 after `\u` must NOT panic.
    assert_eq!(
        parse_token_response("{\"access_token\":\"\\u123é\"}".as_bytes()),
        Err(OAuthError::InvalidJson)
    );
    // CRLF inside decoded token must be rejected.
    assert_eq!(
        parse_token_response(br#"{"access_token":"tok\r\nA2 LOGOUT"}"#),
        Err(OAuthError::InvalidJson)
    );
    assert_eq!(
        parse_token_response(br#"{"access_token":"ok","refresh_token":"ref\nX"}"#),
        Err(OAuthError::InvalidJson)
    );
    // Keys inside nested objects or string values must NOT spoof top-level error/access_token.
    let tok = parse_token_response(
        br#"{"meta":{"error":"nested_fake"},"note":"\"error\":\"string_fake\"","access_token":"real_tok","expires_in":3600}"#,
    )
    .unwrap();
    assert_eq!(tok.access_token, "real_tok");
    assert_eq!(tok.expires_in, Some(3600));
}

#[test]
fn oauth_debug_redacts_secrets_and_store_parse_filters_controls() {
    let sess = PkceSession::try_start(
        &GOOGLE_OAUTH,
        "alice@gmail.com",
        LOOPBACK_REDIRECT_URI,
        Some("cid"),
        [5u8; 48],
    )
    .unwrap();
    let sess_dbg = format!("{sess:?}");
    assert!(!sess_dbg.contains(&sess.verifier), "PkceSession Debug must redact verifier");
    assert!(sess_dbg.contains("[REDACTED]"));

    let tok = parse_token_response(
        br#"{"access_token":"secret_access_xyz","refresh_token":"secret_refresh_abc","expires_in":3600}"#,
    )
    .unwrap();
    let tok_dbg = format!("{tok:?}");
    assert!(!tok_dbg.contains("secret_access_xyz"));
    assert!(!tok_dbg.contains("secret_refresh_abc"));

    let stored = StoredOAuthToken {
        account_id: "a".into(),
        token_url: GOOGLE_OAUTH.token_url.into(),
        client_id: "cid".into(),
        access_token: "secret_access_xyz".into(),
        refresh_token: Some("secret_refresh_abc".into()),
        expires_at_ms: 1000,
    };
    let stored_dbg = format!("{stored:?}");
    assert!(!stored_dbg.contains("secret_access_xyz"));
    assert!(!stored_dbg.contains("secret_refresh_abc"));

    // OAuthTokenStore::parse rejects tokens containing percent-encoded CRLF.
    let tainted = "acc\thttps%3A%2F%2Foauth2.googleapis.com%2Ftoken\tcid\ttok%0D%0Aevil\tref\t1000\n";
    assert!(OAuthTokenStore::parse(tainted).tokens.is_empty());
    // And caps maximum entries loaded.
    let mut big = String::new();
    for i in 0..400 {
        big.push_str(&format!(
            "acc{i}\thttps%3A%2F%2Foauth2.googleapis.com%2Ftoken\tcid\ttok{i}\tref{i}\t1000\n"
        ));
    }
    assert!(OAuthTokenStore::parse(&big).tokens.len() <= 256);
    assert!(oauth::MAX_OAUTH_RESPONSE_BYTES >= 65536);
}

#[test]
fn contacts_blocks_injection_quotes_commas_and_bounds_parse() {
    // ContactCache::parse must sanitize display names (no \n/\0/</>) and bound size <= 2048.
    let parsed = ContactCache::parse("alice@example.org\tAlice\\nBcc: evil@x.org\t5\t100\n");
    assert_eq!(parsed.items.len(), 1);
    assert!(parsed.items[0].name.is_empty(), "newline-tainted name must be cleared");
    assert_eq!(parsed.items[0].formatted(), "alice@example.org");

    // Non-bare email with angle brackets must be rejected in parse & observe.
    let bad = ContactCache::parse("Alice <alice@example.org>\tAlice\t1\t10\n");
    assert!(bad.items.is_empty());

    // Comma in display name must be quoted when formatted.
    let c = Contact {
        name: "Lovelace, Ada".into(),
        email: "ada@example.org".into(),
        count: 1,
        last_seen: 1,
    };
    assert_eq!(c.formatted(), "\"Lovelace, Ada\" <ada@example.org>");

    // Bound ContactCache::parse to MAX_CONTACTS (2048).
    let mut many = String::new();
    for i in 0..2500 {
        many.push_str(&format!("u{i}@example.org\tUser {i}\t1\t{i}\n"));
    }
    let loaded = ContactCache::parse(&many);
    assert!(loaded.items.len() <= 2048);
}

// ---------- GAP_AUDITOR P0 & WSP regressions ----------

#[test]
fn oauth_json_non_ascii_outside_quotes_rejected_without_panic() {
    for malformed in [
        "{\"x\":[é],\"access_token\":\"tok\"}",
        "{\"x\":{é},\"access_token\":\"tok\"}",
        "{\"x\":[{\"y\":é}],\"access_token\":\"tok\"}",
    ] {
        assert_eq!(
            parse_token_response(malformed.as_bytes()),
            Err(OAuthError::InvalidJson),
            "must reject non-ASCII outside JSON strings without panicking: {malformed:?}"
        );
    }
    // Valid multi-byte UTF-8 inside nested JSON strings still parses cleanly.
    let ok = parse_token_response(
        "{\"meta\":{\"note\":\"café\"},\"access_token\":\"real_tok\",\"expires_in\":3600}".as_bytes(),
    )
    .unwrap();
    assert_eq!(ok.access_token, "real_tok");
    assert_eq!(ok.expires_in, Some(3600));
}

#[test]
fn imap_unmatched_top_level_closing_paren_does_not_loop() {
    // Greeting containing a smiley `)` at top level must parse cleanly.
    let mut c = imap::Client::connect(RecordingConn::new(
        b"* OK Welcome :)\r\n* )\r\n* OK still good :)\r\nv1 OK done\r\n",
    ))
    .unwrap();
    let rs = c.command("NOOP").unwrap();
    assert_eq!(rs.len(), 2);
}

#[test]
fn mime_adjacent_boundaries_empty_part_does_not_panic() {
    // CRLF adjacent boundaries (empty part between --b\r\n and --b--).
    let raw_crlf = b"Content-Type: multipart/mixed; boundary=\"b\"\r\n\r\n--b\r\n--b--\r\n";
    let _ = message::parse(raw_crlf);

    // LF-only adjacent boundaries.
    let raw_lf = b"Content-Type: multipart/mixed; boundary=\"b\"\n\n--b\n--b--\n";
    let _ = message::parse(raw_lf);

    // Empty boundary parameter must not panic.
    let raw_empty_b = b"Content-Type: multipart/mixed; boundary=\"\"\r\n\r\n--\r\n----\r\n";
    let _ = message::parse(raw_empty_b);

    // Empty first part followed by valid text/plain part must still parse the valid part.
    let raw_then_text = concat!(
        "Content-Type: multipart/mixed; boundary=\"b\"\r\n\r\n",
        "--b\r\n",
        "--b\r\n",
        "Content-Type: text/plain\r\n\r\n",
        "hello after empty part\r\n",
        "--b--\r\n",
    );
    let m = message::parse(raw_then_text.as_bytes());
    assert_eq!(m.text.as_deref(), Some("hello after empty part"));
}

#[test]
fn compose_answer_allows_rfc5322_wsp_tabs_in_address_headers() {
    let raw = concat!(
        "From: Alice <alice@example.org>\r\n",
        "To: me@example.org,\tBob\t<bob@example.org>\r\n",
        "Cc:\tCarol <carol@example.org>\r\n",
        "Subject: Tab WSP test\r\n",
        "Message-ID: <tab1@example.org>\r\n",
        "\r\n",
        "Body\r\n",
    );
    let m = message::parse(raw.as_bytes());
    let all = compose::answer(&m, Answer::ReplyAll, "Me <me@example.org>", "", 0);
    assert_eq!(all.to, vec!["Alice <alice@example.org>"]);
    assert_eq!(all.cc, vec!["Bob <bob@example.org>", "Carol <carol@example.org>"]);
    assert!(all.problems().is_empty());

    // Tabs inside display names are allowed by valid_address, but tabs inside bare addr-spec are rejected.
    assert!(compose::valid_address("Bob\t<bob@example.org>"));
    assert!(!compose::valid_address("bob\t@example.org"));
    assert!(!compose::valid_address("Bob\r<bob@example.org>"));
    assert!(!compose::valid_address("Bob\n<bob@example.org>"));
    assert!(!compose::valid_address("Bob\0<bob@example.org>"));

    // Built message has no raw tabs or control chars in headers.
    let built = all.build("tab2", 1_794_621_600, 0);
    let (hdrs, _) = message::split(&built);
    assert_eq!(hdrs.get("cc"), Some("Bob <bob@example.org>, Carol <carol@example.org>"));
}
