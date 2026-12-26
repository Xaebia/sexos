// SPDX-License-Identifier: GPL-3.0-only
//! Security & DoS regression tests for `sex_torrent::rpc`.

use sex_torrent::rpc::{
    base64_encode, json, parse_request, HttpError, HttpOutcome, Request, Response, RpcBackend,
    RpcConfig, RpcServer, SessionChanges, SessionSettings, SessionStats, TorrentAction,
    TorrentChanges, TorrentInfo, AddOutcome, AddRequest, MAX_BODY, MAX_HEAD,
};

#[derive(Default)]
struct TestBackend {
    session: SessionSettings,
    torrents: Vec<TorrentInfo>,
    last_ids: Vec<u64>,
    torrents_calls: core::cell::Cell<usize>,
}

impl TestBackend {
    fn with_torrents(torrents: Vec<TorrentInfo>) -> Self {
        Self {
            session: SessionSettings::default(),
            torrents,
            last_ids: Vec::new(),
            torrents_calls: core::cell::Cell::new(0),
        }
    }
}

impl RpcBackend for TestBackend {
    fn session(&self) -> SessionSettings {
        self.session.clone()
    }
    fn set_session(&mut self, c: &SessionChanges) -> Result<(), String> {
        self.session.apply(c);
        Ok(())
    }
    fn stats(&self) -> SessionStats {
        SessionStats::default()
    }
    fn torrents(&self, ids: Option<&[u64]>, _detail: bool) -> Vec<TorrentInfo> {
        self.torrents_calls.set(self.torrents_calls.get() + 1);
        match ids {
            None => self.torrents.clone(),
            Some(want) => self
                .torrents
                .iter()
                .filter(|t| want.contains(&t.id))
                .cloned()
                .collect(),
        }
    }
    fn recently_active(&self) -> Vec<u64> {
        Vec::new()
    }
    fn recently_removed(&self) -> Vec<u64> {
        Vec::new()
    }
    fn add(&mut self, _req: AddRequest) -> Result<AddOutcome, String> {
        Err(String::from("unused"))
    }
    fn action(&mut self, ids: &[u64], _action: TorrentAction) -> Result<(), String> {
        self.last_ids = ids.to_vec();
        Ok(())
    }
    fn set(&mut self, ids: &[u64], _changes: &TorrentChanges) -> Result<(), String> {
        self.last_ids = ids.to_vec();
        Ok(())
    }
    fn set_location(&mut self, ids: &[u64], _loc: &str, _mv: bool) -> Result<(), String> {
        self.last_ids = ids.to_vec();
        Ok(())
    }
    fn free_space(&self, _path: &str) -> Option<(u64, u64)> {
        None
    }
}

fn make_server(auth: bool, password: &str) -> RpcServer {
    let cfg = RpcConfig {
        auth_required: auth,
        username: String::from("admin"),
        password: String::from(password),
        ..RpcConfig::default()
    };
    RpcServer::new(cfg, &mut |b| {
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
    })
}

fn status_code(bytes: &[u8]) -> u16 {
    let s = core::str::from_utf8(&bytes[9..12]).unwrap();
    s.parse().unwrap()
}

fn rpc_post(s: &RpcServer, body: &str) -> Vec<u8> {
    format!(
        "POST /transmission/rpc HTTP/1.1\r\nHost: 127.0.0.1:9091\r\nX-Transmission-Session-Id: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        s.session_id(),
        body.len(),
        body
    )
    .into_bytes()
}

#[test]
fn rejects_duplicate_and_conflicting_framing_headers() {
    let bad_requests: &[&[u8]] = &[
        // Duplicate Content-Length (differing and identical).
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\n0123456789",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n01234",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5, 5\r\n\r\n01234",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5, 6\r\n\r\n012345",
        // Duplicate Transfer-Encoding.
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        // Transfer-Encoding + Content-Length conflict (both orders).
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\nContent-Length: 5\r\n\r\nhello",
        // Non-strict Transfer-Encoding token checks.
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: not-chunked\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked, gzip\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked;ext=1\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: \r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked,\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: ,chunked\r\n\r\n0\r\n\r\n",
        // HTTP/1.0 must not use Transfer-Encoding.
        b"POST /x HTTP/1.0\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    ];
    for req in bad_requests {
        assert_eq!(
            parse_request(req),
            Err(HttpError::BadRequest),
            "expected BadRequest for {:?}",
            String::from_utf8_lossy(req)
        );
    }

    // Valid chunked variants (case-insensitive + OWS).
    for te in ["chunked", "CHUNKED", "Chunked", " \tchunked\t "] {
        let raw = format!(
            "POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding:{te}\r\n\r\n2\r\nok\r\n0\r\n\r\n"
        );
        let (req, used) = parse_request(raw.as_bytes()).unwrap();
        assert_eq!(req.body, b"ok");
        assert_eq!(used, raw.len());
    }
}

#[test]
fn rejects_signed_whitespace_and_non_ascii_lengths_and_chunk_sizes() {
    let bad_cl: &[&[u8]] = &[
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: +2\r\n\r\nhi",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: -2\r\n\r\nhi",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 1_0\r\n\r\n0123456789",
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 1 0\r\n\r\n0123456789",
        "POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: \u{00a0}2\r\n\r\nhi".as_bytes(),
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: \x0b2\r\n\r\nhi",
        "POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: \u{0662}\r\n\r\nhi".as_bytes(),
        b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: \r\n\r\n",
    ];
    for req in bad_cl {
        assert_eq!(
            parse_request(req),
            Err(HttpError::BadRequest),
            "bad Content-Length accepted: {:?}",
            String::from_utf8_lossy(req)
        );
    }

    // Overflow past MAX_BODY / usize::MAX returns TooLarge without allocating.
    assert_eq!(
        parse_request(b"POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: 999999999999999999999999999999\r\n\r\n"),
        Err(HttpError::TooLarge)
    );
    assert_eq!(
        parse_request(format!("POST /x HTTP/1.1\r\nHost: h\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1).as_bytes()),
        Err(HttpError::TooLarge)
    );

    let bad_chunk: &[&[u8]] = &[
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n+2\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n-2\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0x2\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n1_0\r\n0123456789abcdef\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n 2\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n\t2\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n2 \r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n2;a\x01b\r\nhi\r\n0\r\n\r\n",
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhiXX0\r\n\r\n",
    ];
    for req in bad_chunk {
        assert_eq!(
            parse_request(req),
            Err(HttpError::BadRequest),
            "bad chunk size accepted: {:?}",
            String::from_utf8_lossy(req)
        );
    }

    assert_eq!(
        parse_request(b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffffffffffff\r\n"),
        Err(HttpError::TooLarge)
    );

    // Optional BWS before chunk extension `;` is valid per RFC 9112 §7.1.1.
    let (req, _) = parse_request(
        b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n2 ;ext=1\r\nhi\r\n0\r\n\r\n",
    )
    .unwrap();
    assert_eq!(req.body, b"hi");
}

#[test]
fn validates_trailers_request_line_headers_and_connection_lists() {
    let bad: &[&[u8]] = &[
        // Invalid HTTP versions.
        b"GET / HTTP/1.9\r\nHost: h\r\n\r\n",
        b"GET / HTTP/1.2\r\nHost: h\r\n\r\n",
        b"GET / HTTP/1.x\r\nHost: h\r\n\r\n",
        b"GET / HTTP/1.\r\nHost: h\r\n\r\n",
        // CTLs in target, header name, header value.
        b"GET /\t/x HTTP/1.1\r\nHost: h\r\n\r\n",
        b"GET /\r/x HTTP/1.1\r\nHost: h\r\n\r\n",
        b"GET / HTTP/1.1\r\nBad\tName: v\r\n\r\n",
        b"GET / HTTP/1.1\r\nBad(Name): v\r\n\r\n",
        b"GET / HTTP/1.1\r\nX-A: ok\nX-B: 1\r\n\r\n",
        b"GET / HTTP/1.1\r\nX-A: ok\rX-B: 1\r\n\r\n",
        b"GET / HTTP/1.1\r\nX-A: ok\x00evil\r\n\r\n",
        b"GET / HTTP/1.1\r\nX-A: \x0bval\r\n\r\n",
        // Malformed or forbidden chunk trailers.
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nNoColon\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-T: a\nb\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nContent-Length: 5\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nHost: evil.example\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nAuthorization: Basic AA==\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Transmission-Session-Id: abc\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nCookie: SID=evil\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nProxy-Authorization: Basic AA==\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nTrailer: X-Foo\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nTE: trailers\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nExpect: 100-continue\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nUpgrade: h2c\r\n\r\n",
        // Obsolete line folding (RFC 9112 §5.2).
        b"GET / HTTP/1.1\r\nHost: h\r\nX-A: 1\r\n cont\r\n\r\n",
        b"GET / HTTP/1.1\r\nHost: h\r\nX-A: 1\r\n\tcont\r\n\r\n",
        // HTTP/1.1 missing or duplicate Host header (RFC 9112 §3.2).
        b"GET / HTTP/1.1\r\n\r\n",
        b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
        b"GET / HTTP/1.0\r\nHost: a\r\nHost: b\r\n\r\n",
    ];
    for req in bad {
        assert_eq!(
            parse_request(req),
            Err(HttpError::BadRequest),
            "expected BadRequest for {:?}",
            String::from_utf8_lossy(req)
        );
    }

    // Trailer header count cap (headers + trailers > MAX_HEADERS).
    let mut too_many_trailers =
        b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    for i in 0..70 {
        too_many_trailers.extend_from_slice(format!("X-T{i}: v\r\n").as_bytes());
    }
    too_many_trailers.extend_from_slice(b"\r\n");
    assert_eq!(parse_request(&too_many_trailers), Err(HttpError::TooLarge));

    // Exact MAX_HEAD boundary overflow check.
    let mut big_head = b"GET / HTTP/1.1\r\nHost: h\r\nX-Big: ".to_vec();
    big_head.resize(MAX_HEAD + 1, b'a');
    big_head.extend_from_slice(b"\r\n\r\n");
    assert_eq!(parse_request(&big_head), Err(HttpError::TooLarge));

    // MAX_HEAD incremental read: MAX_HEAD + 1..=MAX_HEAD + 3 without CRLFCRLF stays Incomplete.
    let mut max_ok = b"GET / HTTP/1.1\r\nHost: h\r\nX-Big: ".to_vec();
    max_ok.resize(MAX_HEAD, b'a');
    max_ok.extend_from_slice(b"\r\n\r\n");
    assert_eq!(parse_request(&max_ok[..MAX_HEAD + 1]), Err(HttpError::Incomplete));
    assert_eq!(parse_request(&max_ok[..MAX_HEAD + 3]), Err(HttpError::Incomplete));
    assert!(parse_request(&max_ok).is_ok());
    let mut no_end = vec![b'a'; MAX_HEAD + 4];
    no_end[..25].copy_from_slice(b"GET / HTTP/1.1\r\nHost: h\r\n");
    assert_eq!(parse_request(&no_end), Err(HttpError::TooLarge));

    // Chunked zero-trailer near MAX_HEAD retains 2-byte budget for terminating CRLF.
    let mut near_max = b"POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nX-P: ".to_vec();
    near_max.resize(MAX_HEAD - 2, b'p');
    near_max.extend_from_slice(b"\r\n\r\n0\r\n\r\n");
    let (r_near, used_near) = parse_request(&near_max).unwrap();
    assert_eq!((r_near.body.len(), used_near), (0, near_max.len()));
    let mut near_with_trailer = near_max[..near_max.len() - 2].to_vec();
    near_with_trailer.extend_from_slice(b"X-T: 1\r\n\r\n");
    assert_eq!(parse_request(&near_with_trailer), Err(HttpError::TooLarge));

    // Chunked trailing-byte pipelining preserves exact `consumed`.
    let pipe_first = b"POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\nX-T: 1\r\n\r\n";
    let pipe_second = b"GET /next HTTP/1.0\r\n\r\n";
    let mut piped = pipe_first.to_vec();
    piped.extend_from_slice(pipe_second);
    let (p1, used1) = parse_request(&piped).unwrap();
    assert_eq!((p1.body.as_slice(), used1), (&b"Wiki"[..], pipe_first.len()));
    let (p2, used2) = parse_request(&piped[used1..]).unwrap();
    assert_eq!((p2.path.as_str(), used2), ("/next", pipe_second.len()));

    // Connection token lists and multiple headers.
    let (r, _) = parse_request(b"GET / HTTP/1.1\r\nHost: h\r\nConnection: keep-alive, close\r\n\r\n").unwrap();
    assert!(r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.1\r\nHost: h\r\nConnection: close, keep-alive\r\n\r\n").unwrap();
    assert!(r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.1\r\nHost: h\r\nConnection: upgrade, CLOSE\r\n\r\n").unwrap();
    assert!(r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.1\r\nHost: h\r\nConnection: keep-alive\r\nConnection: close\r\n\r\n").unwrap();
    assert!(r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.0\r\nHost: h\r\nConnection: keep-alive\r\nConnection: close\r\n\r\n").unwrap();
    assert!(r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.0\r\nHost: h\r\nConnection: upgrade, keep-alive\r\n\r\n").unwrap();
    assert!(!r.close);
    let (r, _) = parse_request(b"GET / HTTP/1.1\r\nHost: h\r\nConnection: x-close\r\n\r\n").unwrap();
    assert!(!r.close);

    // Response strips NUL as well as CR/LF.
    let resp = Response::new(200, "text/plain", Vec::new())
        .with("X-T", "a\0b\r\nc")
        .to_bytes();
    assert!(resp.windows(10).any(|w| w == b"X-T: abc\r\n"));
}

#[test]
fn host_auth_and_csrf_edge_cases() {
    let mut s = make_server(true, "s3cret");
    let mut b = TestBackend::default();

    // Duplicate Authorization header rejected even if one is valid.
    let valid_b64 = base64_encode(b"admin:s3cret");
    let dup_auth = format!(
        "GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {}\r\nAuthorization: Basic {}\r\n\r\n",
        valid_b64,
        base64_encode(b"admin:wrong")
    );
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(dup_auth.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 401);

    // Case-insensitive Basic scheme accepted (RFC 7235 §2.1).
    let upper_scheme = format!(
        "GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: BASIC {}\r\n\r\n",
        valid_b64
    );
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(upper_scheme.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 200);

    // URL-safe base64 / embedded whitespace in Basic token rejected.
    let ws_auth = format!(
        "GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {} {}\r\n\r\n",
        &valid_b64[..4],
        &valid_b64[4..]
    );
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(ws_auth.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 401);

    // Non-canonical RFC 4648 base64 in Basic auth rejected; canonical padded accepted.
    let mut s_pass = make_server(true, "pass");
    let valid_pass = "YWRtaW46cGFzcw==";
    assert_eq!(base64_encode(b"admin:pass"), valid_pass);
    let ok_b64 = format!("GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {valid_pass}\r\n\r\n");
    let HttpOutcome::Reply { bytes, .. } = s_pass.handle_http(ok_b64.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 200);
    for bad_b64 in ["YWRtaW46cGFzcw", "=", "=======", "YWRtaW46cGFzcx==", "YWRtaW46 cGFzcw=="] {
        let req = format!("GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {bad_b64}\r\n\r\n");
        let HttpOutcome::Reply { bytes, .. } = s_pass.handle_http(req.as_bytes(), &mut b) else { panic!() };
        assert_eq!(status_code(&bytes), 401, "non-canonical Basic token accepted: {bad_b64:?}");
    }

    // Missing ':' in Basic credentials rejected even when configured password is empty.
    let mut s_empty = make_server(true, "");
    let no_colon = format!(
        "GET /swingers/ HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {}\r\n\r\n",
        base64_encode(b"admin")
    );
    let HttpOutcome::Reply { bytes, .. } = s_empty.handle_http(no_colon.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 401);

    // Duplicate X-Transmission-Session-Id rejected with 409.
    let mut s_noauth = make_server(false, "");
    let sid = s_noauth.session_id().to_owned();
    let body = r#"{"method":"session-get"}"#;
    let dup_sid = format!(
        "POST /transmission/rpc HTTP/1.1\r\nHost: localhost\r\nX-Transmission-Session-Id: {sid}\r\nX-Transmission-Session-Id: bogus\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let HttpOutcome::Reply { bytes, .. } = s_noauth.handle_http(dup_sid.as_bytes(), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 409);

    // Direct Request host checks: Unicode whitespace, leading/trailing dot, double dot, leading-zero port.
    s_noauth.config.host_whitelist = vec![String::from("a.*")];
    for bad_host in ["localhost\u{00a0}", ".localhost", "localhost.", "127.0.0.1.", "a.", "a..localhost", "localhost:00080"] {
        let req = Request {
            method: String::from("GET"),
            path: String::from("/swingers/"),
            headers: vec![(String::from("Host"), String::from(bad_host))],
            ..Request::default()
        };
        let resp = s_noauth.handle(&req, &mut b);
        assert_eq!(resp.status, 421, "bad host accepted: {bad_host:?}");
    }

    // Even with host_whitelist_enabled = false, host_ok rejects missing/dup/malformed HTTP/1.1 Host.
    s_noauth.config.host_whitelist_enabled = false;
    for bad_req in [
        Request { method: String::from("GET"), path: String::from("/swingers/"), ..Request::default() },
        Request {
            method: String::from("GET"),
            path: String::from("/swingers/"),
            headers: vec![
                (String::from("Host"), String::from("localhost")),
                (String::from("Host"), String::from("evil.example")),
            ],
            ..Request::default()
        },
        Request {
            method: String::from("GET"),
            path: String::from("/swingers/"),
            headers: vec![(String::from("Host"), String::from("localhost."))],
            ..Request::default()
        },
        Request {
            method: String::from("GET"),
            path: String::from("/swingers/"),
            headers: vec![(String::from("Host"), String::from("[not-ipv6]:80"))],
            ..Request::default()
        },
    ] {
        assert_eq!(s_noauth.handle(&bad_req, &mut b).status, 421, "bad host bypassed disabled whitelist: {:?}", bad_req.headers);
    }
    // HTTP/1.0 without Host remains allowed when whitelist is disabled.
    let h10 = Request { method: String::from("GET"), path: String::from("/swingers/"), http10: true, ..Request::default() };
    assert_eq!(s_noauth.handle(&h10, &mut b).status, 200);
}

#[test]
fn resolve_args_semantics_dedup_cap_and_no_quadratic_dos() {
    let h_dup = String::from("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    let h_two = String::from("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    let torrents = vec![
        TorrentInfo { id: 10, hash_string: h_dup.clone(), ..TorrentInfo::default() },
        TorrentInfo { id: 20, hash_string: h_dup.clone(), ..TorrentInfo::default() },
        TorrentInfo { id: 30, hash_string: h_two.clone(), ..TorrentInfo::default() },
    ];
    let mut b = TestBackend::with_torrents(torrents);
    let mut s = make_server(false, "");

    // First-match semantics for duplicate hashes + ordering + deduplication.
    let body = r#"{"method":"torrent-stop","arguments":{"ids":["BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",10,"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",30,"42","+99"]}}"#;
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(&rpc_post(&s, body), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 200);
    assert_eq!(b.last_ids, vec![30, 10, 42]);

    // Oversized ids (> 100_000) cleanly rejected instead of silently truncated.
    let mut big = String::from(r#"{"method":"torrent-stop","arguments":{"ids":["#);
    for i in 0..100_001 {
        if i > 0 {
            big.push(',');
        }
        big.push('1');
    }
    big.push_str("]}}");
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(&rpc_post(&s, &big), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 200);
    let p = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let j = json::parse(&bytes[p + 4..]).unwrap();
    assert_eq!(j.get("result").and_then(|v| v.as_str()), Some("too many ids"));

    // 100_000 duplicate numeric IDs collapse to [1] and never scan backend torrents.
    let mut dups = String::from(r#"{"method":"torrent-stop","arguments":{"ids":["#);
    for i in 0..100_000 {
        if i > 0 {
            dups.push(',');
        }
        dups.push('1');
    }
    dups.push_str("]}}");
    b.torrents_calls.set(0);
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(&rpc_post(&s, &dups), &mut b) else { panic!() };
    assert_eq!(status_code(&bytes), 200);
    assert_eq!(b.last_ids, vec![1]);
    assert_eq!(b.torrents_calls.get(), 0);

    // Alternating duplicate fields in torrent-get are deduplicated.
    let mut fields = String::from(r#"{"method":"torrent-get","arguments":{"ids":[10],"fields":["#);
    for i in 0..200 {
        if i > 0 {
            fields.push(',');
        }
        fields.push_str(if i % 2 == 0 { r#""id""# } else { r#""name""# });
    }
    fields.push_str("]}}");
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(&rpc_post(&s, &fields), &mut b) else { panic!() };
    let p = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let j = json::parse(&bytes[p + 4..]).unwrap();
    let obj = j.get("arguments").unwrap().get("torrents").unwrap().as_arr().unwrap()[0].as_obj().unwrap();
    assert_eq!(obj.len(), 2);
}

#[test]
fn resolve_args_no_quadratic_dos() {
    // DoS probe: 20_000 bogus hash strings against 5_000 torrents must complete in O(1)/lookup time.
    let many_torrents: Vec<TorrentInfo> = (0..5_000u64)
        .map(|i| TorrentInfo {
            id: i + 1,
            hash_string: format!("{i:040x}"),
            ..TorrentInfo::default()
        })
        .collect();
    let mut b_big = TestBackend::with_torrents(many_torrents);
    let mut s = make_server(false, "");
    let mut payload = String::from(r#"{"method":"torrent-stop","arguments":{"ids":["#);
    for i in 0..20_000u64 {
        if i > 0 {
            payload.push(',');
        }
        payload.push('"');
        payload.push_str(&format!("f{:039x}", i + 100_000));
        payload.push('"');
    }
    payload.push_str(r#","000000000000000000000000000000000000002a"]}}"#);
    let req_bytes = rpc_post(&s, &payload);
    let start = std::time::Instant::now();
    let HttpOutcome::Reply { bytes, .. } = s.handle_http(&req_bytes, &mut b_big) else { panic!() };
    let elapsed = start.elapsed();
    eprintln!("resolve_args(20k_bogus_x_5k_torrents) = {elapsed:?}");
    assert_eq!(status_code(&bytes), 200);
    assert_eq!(b_big.last_ids, vec![0x2a + 1]);
    assert!(elapsed.as_secs() < 5, "resolve_args too slow: {elapsed:?}");
}
