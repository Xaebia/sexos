// SPDX-License-Identifier: GPL-3.0-only
//! Modern HTTP/2 + HTTP/3/QUIC multiplexed transport, WebTransport, and Server-Sent
//! Events (`sex-http` + `sex-tls`) with automatic HTTP/1.1 fallback (`net::Exchange`).
//!
//! - Uses `sex_tls::open::Session::start_http_with_cache` (ALPN `["h2", "http/1.1"]`,
//!   plus automatic TLS 1.2 compatibility fallback when TLS 1.3 is rejected).
//! - Multiplexes concurrent streams onto a single pooled `sex_http::h2::Client`
//!   connection per `(scheme, host, port)` when ALPN negotiates `h2`, with a
//!   lossless outbound write queue across TLS backpressure polls.
//! - Upgrades origins advertising `Alt-Svc: h3=...` via `sex_http::h3::H3Client` +
//!   `QuicSession` over `net::UdpSocket`, falling back to H2 or `net::Exchange` on timeout.
//! - Exposes `SseParser` for incremental `text/event-stream` decoding and
//!   `WebTransportSession` for `Document.webtransport` / `webtransport_bytes`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;
use sex_app::{net, Window};
use sex_fetch::{Framing, Head, Url};
use sex_http::h2::{Client as H2Client, Error as H2Error, Event as H2Event, Header as H2Header};
use sex_http::h3::{parse_alt_svc, AltSvcHint, H3Event};
use sex_http::sse_webtransport::{SseEvent, SseParser, WebTransportSession};
use sex_tls::open::quic::QuicSession;
use sex_tls::open::{ClientCache, Session as TlsSession, Stage as TlsStage};
use sex_web::identity::{sec_fetch_site, IdentityOverrides, IdentityProfile};
use sex_web::Origin;

/// How long an HTTP/2 handshake may take before falling back to HTTP/1.1.
const MUX_CONNECT_TIMEOUT_MS: u64 = 4_000;
/// How long an encrypted QUIC v1 / HTTP/3 handshake may take before falling back to H2/H1.
const H3_CONNECT_TIMEOUT_MS: u64 = 1_500;
const MAX_H2_STREAMS_PER_CONN: usize = 64;
/// Backpressure ceiling above which new streams avoid piling onto an already-congested H2 conn.
const MAX_H2_PENDING_OUT: usize = 1024 * 1024;
/// Maximum bounded outbound flush / TLS pump rounds per `H2Conn::step` poll.
const H2_WRITE_PUMP_ROUNDS: usize = 8;
/// Inclusive Unix epoch second window enforced by `sex-tls` certificate verification
/// (`2020-01-01T00:00:00Z..=2099-12-31T23:59:59Z`).
const TLS_MIN_UNIX_SECS: u64 = 1_577_836_800;
const TLS_MAX_UNIX_SECS: u64 = 4_102_444_799;

/// Validate a civil-time reading in milliseconds since Unix epoch for TLS/QUIC cert checks.
///
/// Rejects unset (`None`/`0`), boot-uptime-scale, and out-of-range timestamps cleanly so
/// `sex-tls` never sees uptime seconds and rejects every origin with `Error::Clock`.
fn validated_unix_secs_from_ms(civil_ms: Option<u64>) -> Option<u32> {
    let secs = civil_ms? / 1000;
    (TLS_MIN_UNIX_SECS..=TLS_MAX_UNIX_SECS)
        .contains(&secs)
        .then_some(secs as u32)
}

/// Current validated Unix epoch seconds from `sex_pdx::civil_time_ms()` (matches `main::wall`).
fn unix_now_secs() -> Option<u32> {
    validated_unix_secs_from_ms(sex_pdx::civil_time_ms().ok())
}

/// Derive a fresh per-handshake 32-byte seed without leaving `state` zeroed when
/// `sex-tls` wipes its seed argument after reseeding.
fn derive_tls_seed(state: &mut [u8; 32], now_ticks: u64, salt: u64) -> [u8; 32] {
    let civil = sex_pdx::civil_time_ms().unwrap_or(0);
    let mix = now_ticks
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ civil.rotate_left(19)
        ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mix_bytes = mix.to_le_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let next = state[i]
            .wrapping_add(mix_bytes[i & 7])
            .wrapping_add((i as u8).wrapping_mul(37))
            ^ state[(i + 13) & 31].rotate_left(3);
        state[i] = next;
        out[i] = next ^ mix_bytes[(i + 3) & 7];
    }
    out
}

/// Lossless, bounded FIFO outbound buffer for HTTP/2 wire bytes across partial / zero-byte
/// backpressure writes on TLS or TCP.
#[derive(Default)]
struct H2OutQueue {
    buf: Vec<u8>,
    offset: usize,
}

impl H2OutQueue {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
        }
    }

    /// Appends `bytes` only if the resulting pending length stays within `cap`.
    /// Returns `false` (leaving the queue unchanged) when `cap` would be exceeded.
    fn try_enqueue(&mut self, bytes: &[u8], cap: usize) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if self.len().saturating_add(bytes.len()) > cap {
            return false;
        }
        if self.offset > 0 && self.buf.len().saturating_add(bytes.len()) > self.buf.capacity() {
            self.compact();
        }
        self.buf.extend_from_slice(bytes);
        true
    }

    fn is_empty(&self) -> bool {
        self.offset >= self.buf.len()
    }

    fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.offset)
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    fn pending(&self) -> &[u8] {
        &self.buf[self.offset..]
    }

    fn consume(&mut self, n: usize) {
        let take = n.min(self.len());
        if take == 0 {
            return;
        }
        self.offset += take;
        if self.offset >= self.buf.len() {
            self.buf.clear();
            self.offset = 0;
            if self.buf.capacity() > 65_536 {
                self.buf.shrink_to(16_384);
            }
        } else if self.offset >= 16_384 && self.offset * 2 >= self.buf.len() {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.offset == 0 {
            return;
        }
        let rem = self.buf.len().saturating_sub(self.offset);
        if rem == 0 {
            self.buf.clear();
            if self.buf.capacity() > 65_536 {
                self.buf.shrink_to(16_384);
            }
        } else {
            self.buf.copy_within(self.offset.., 0);
            self.buf.truncate(rem);
        }
        self.offset = 0;
    }

    /// Drains queued bytes using `write_fn` in at most `max_rounds` calls.
    /// Stops cleanly on a `0` return (backpressure) without dropping any unsent bytes.
    fn flush_with<F>(&mut self, max_rounds: usize, mut write_fn: F) -> usize
    where
        F: FnMut(&[u8]) -> usize,
    {
        let mut total = 0;
        for _ in 0..max_rounds {
            if self.is_empty() {
                break;
            }
            let n = write_fn(self.pending()).min(self.len());
            if n == 0 {
                break;
            }
            self.consume(n);
            total += n;
        }
        total
    }
}

/// Pulls queued outbound bytes from `h2` ONLY when `pending_out` is completely drained.
///
/// Leaving `h2.output()` untouched while previous wire bytes are stalled preserves
/// `H2Client`'s `pending_ping_acks` / `pending_settings_acks` (`ENHANCE_YOUR_CALM`)
/// flood protection across polls (CVE-2019-9512 / CVE-2019-9515).
fn pull_h2_output(h2: &mut H2Client, pending_out: &mut H2OutQueue) -> Result<(), net::Error> {
    if h2.has_output() && pending_out.is_empty() {
        let out = h2.output();
        if !pending_out.try_enqueue(&out, MAX_H2_PENDING_OUT) {
            return Err(net::Error::Connect);
        }
    }
    Ok(())
}

/// Validates and uppercases an HTTP request method matching `sex_fetch::encode`.
fn normalize_method(raw: &str) -> Result<String, net::Error> {
    let m = if raw.is_empty() { "GET" } else { raw };
    if !sex_fetch::valid_token(m) {
        return Err(net::Error::Address);
    }
    Ok(m.to_ascii_uppercase())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginProto {
    Auto,
    H3,
    H2,
    Http1Only,
}

#[derive(Clone)]
pub struct AltSvcEntry {
    pub hint: AltSvcHint,
    pub observed_at: u64,
}

#[derive(Clone)]
pub struct StreamReply {
    pub head: Option<Head>,
    pub head_lines_ready: bool,
    pub body: VecDeque<u8>,
    pub total_received: usize,
    pub ended: bool,
    pub error: Option<net::Error>,
    pub max_body: usize,
}

impl StreamReply {
    fn new(max_body: usize) -> Self {
        Self {
            head: None,
            head_lines_ready: false,
            body: VecDeque::new(),
            total_received: 0,
            ended: false,
            error: None,
            max_body,
        }
    }

    fn push_body(&mut self, bytes: &[u8]) -> bool {
        if self.total_received.saturating_add(bytes.len()) > self.max_body {
            self.error = Some(net::Error::TooLarge);
            self.ended = true;
            false
        } else {
            self.total_received += bytes.len();
            self.body.extend(bytes);
            true
        }
    }
}

enum TcpOrTls {
    Connecting {
        stream: net::TcpStream,
        tls: bool,
        host: String,
    },
    TlsHandshake {
        stream: net::TcpStream,
        tls: TlsSession,
        host: String,
        retried_tls12: bool,
    },
    Ready {
        stream: net::TcpStream,
        tls: Option<TlsSession>,
    },
    Failed(net::Error),
}

struct QueuedH3Req {
    method: String,
    scheme: String,
    authority: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

pub struct H3Conn {
    pub id: u64,
    pub origin_key: (String, String, u16),
    peer_ip: net::IpAddr,
    peer_port: u16,
    socket: Option<net::UdpSocket>,
    quic: QuicSession,
    queued: BTreeMap<u64, QueuedH3Req>,
    stream_to_token: BTreeMap<u64, u64>,
    replies: BTreeMap<u64, StreamReply>,
    started_at: u64,
    idle_polls: u32,
    failed: Option<net::Error>,
    going_away: bool,
}

impl H3Conn {
    fn ready_for_requests(&self) -> bool {
        self.failed.is_none() && !self.going_away && self.socket.is_some()
    }

    fn enqueue_request(
        &mut self,
        token_id: u64,
        method: &str,
        scheme: &str,
        authority: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
    ) -> Result<(), net::Error> {
        self.replies.insert(token_id, StreamReply::new(max_body));
        let lower: Vec<(String, String)> = headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), String::from(*v)))
            .collect();
        if self.quic.is_ready() {
            let hdr_refs: Vec<(&[u8], &[u8])> = lower
                .iter()
                .map(|(k, v)| (k.as_bytes(), v.as_bytes()))
                .collect();
            let body_opt = (!body.is_empty()).then_some(body);
            let sid = self
                .quic
                .request(
                    method.as_bytes(),
                    scheme.as_bytes(),
                    authority.as_bytes(),
                    path.as_bytes(),
                    &hdr_refs,
                    body_opt,
                )
                .map_err(|_| net::Error::Failed)?;
            self.stream_to_token.insert(sid, token_id);
        } else {
            self.queued.insert(
                token_id,
                QueuedH3Req {
                    method: String::from(method),
                    scheme: String::from(scheme),
                    authority: String::from(authority),
                    path: String::from(path),
                    headers: lower,
                    body: body.to_vec(),
                },
            );
        }
        Ok(())
    }

    fn flush_queued(&mut self) -> bool {
        if !self.quic.is_ready() || self.queued.is_empty() {
            return false;
        }
        let mut progressed = false;
        let pending = core::mem::take(&mut self.queued);
        for (token_id, req) in pending {
            let hdr_refs: Vec<(&[u8], &[u8])> = req
                .headers
                .iter()
                .map(|(k, v)| (k.as_bytes(), v.as_bytes()))
                .collect();
            let body_opt = (!req.body.is_empty()).then_some(req.body.as_slice());
            match self.quic.request(
                req.method.as_bytes(),
                req.scheme.as_bytes(),
                req.authority.as_bytes(),
                req.path.as_bytes(),
                &hdr_refs,
                body_opt,
            ) {
                Ok(sid) => {
                    self.stream_to_token.insert(sid, token_id);
                    progressed = true;
                }
                Err(_) => {
                    if let Some(rep) = self.replies.get_mut(&token_id) {
                        rep.error = Some(net::Error::Failed);
                    }
                }
            }
        }
        progressed
    }

    fn step(&mut self, window: &mut Window) -> bool {
        if self.failed.is_some() {
            return false;
        }
        let now = sex_pdx::get_ticks();
        let mut progressed = self.flush_queued();

        let Some(sock) = self.socket.as_mut() else {
            self.failed = Some(net::Error::Connect);
            return false;
        };

        for dgram in self.quic.take_datagrams() {
            match sock.send_to(window, &dgram, &self.peer_ip, self.peer_port) {
                Ok(true) => progressed = true,
                Ok(false) => break,
                Err(e) => {
                    self.fail_all(window, e);
                    return true;
                }
            }
        }

        let mut buf = [0u8; 1600];
        for _ in 0..16 {
            let sock = self.socket.as_mut().expect("socket checked");
            match sock.recv_from(window, &mut buf) {
                Ok(Some((n, from_ip, from_port))) => {
                    if from_ip != self.peer_ip || from_port != self.peer_port {
                        continue;
                    }
                    progressed = true;
                    if let Err(_) = self.quic.offer_datagram(&buf[..n]) {
                        self.fail_all(window, net::Error::Secure);
                        return true;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    self.fail_all(window, e);
                    return true;
                }
            }
        }

        progressed |= self.flush_queued();

        if let Some(sock) = self.socket.as_mut() {
            for dgram in self.quic.take_datagrams() {
                let _ = sock.send_to(window, &dgram, &self.peer_ip, self.peer_port);
                progressed = true;
            }
        }

        for ev in self.quic.poll_h3_events() {
            progressed = true;
            match ev {
                H3Event::Settings(_) => {}
                H3Event::Headers { stream, status, headers, trailers } => {
                    if let Some(&token_id) = self.stream_to_token.get(&stream) {
                        if let Some(rep) = self.replies.get_mut(&token_id) {
                            if !trailers {
                                rep.head = Some(h2_headers_to_head(status, &headers));
                            }
                        }
                    }
                }
                H3Event::Data { stream, bytes } => {
                    if let Some(&token_id) = self.stream_to_token.get(&stream) {
                        if let Some(rep) = self.replies.get_mut(&token_id) {
                            rep.push_body(&bytes);
                        }
                    }
                }
                H3Event::End { stream } => {
                    if let Some(token_id) = self.stream_to_token.remove(&stream) {
                        if let Some(rep) = self.replies.get_mut(&token_id) {
                            rep.ended = true;
                        }
                    }
                }
                H3Event::GoAway { .. } => {
                    self.going_away = true;
                }
            }
        }

        if self.quic.closed_error.is_some() {
            self.fail_all(window, net::Error::Connect);
            return true;
        }

        if !self.quic.is_ready() && now.saturating_sub(self.started_at) > H3_CONNECT_TIMEOUT_MS {
            self.fail_all(window, net::Error::TooSlow);
            return true;
        }

        if progressed {
            self.idle_polls = 0;
        } else {
            self.idle_polls = self.idle_polls.saturating_add(1);
        }
        progressed
    }

    fn fail_all(&mut self, window: &mut Window, err: net::Error) {
        self.failed = Some(err);
        if let Some(sock) = self.socket.take() {
            sock.close(window);
        }
        for rep in self.replies.values_mut() {
            if !rep.ended && rep.error.is_none() {
                rep.error = Some(err);
            }
        }
    }
}

pub struct H2Conn {
    pub id: u64,
    pub origin_key: (String, String, u16),
    pub alpn_h2: bool,
    transport: TcpOrTls,
    h2: H2Client,
    pending_out: H2OutQueue,
    replies: BTreeMap<u32, StreamReply>,
    started_at: u64,
    idle_polls: u32,
}

impl H2Conn {
    fn ready_for_requests(&self) -> bool {
        matches!(self.transport, TcpOrTls::Ready { .. })
            && self.alpn_h2
            && self.h2.broken().is_none()
            && self.replies.len() < MAX_H2_STREAMS_PER_CONN
            && self.pending_out.is_empty()
    }

    fn enqueue_request(
        &mut self,
        method: &str,
        scheme: &str,
        authority: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
    ) -> Result<u32, net::Error> {
        let lower_hdrs: Vec<(Vec<u8>, Vec<u8>)> = headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase().into_bytes(), v.as_bytes().to_vec()))
            .collect();
        let hdr_refs: Vec<(&[u8], &[u8])> = lower_hdrs
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        let body_opt = (!body.is_empty()).then_some(body);
        let stream_id = self
            .h2
            .request(
                method.as_bytes(),
                scheme.as_bytes(),
                authority.as_bytes(),
                path.as_bytes(),
                &hdr_refs,
                body_opt,
            )
            .map_err(|e| match e {
                H2Error::GoingAway | H2Error::Connection(_) => net::Error::Connect,
                H2Error::Stream => net::Error::Failed,
            })?;
        self.replies.insert(stream_id, StreamReply::new(max_body));
        Ok(stream_id)
    }

    fn fail_conn(&mut self, err: net::Error) {
        self.transport = TcpOrTls::Failed(err);
        self.fail_all_streams(err);
    }

    fn step(
        &mut self,
        window: &mut Window,
        tls_cache: &ClientCache,
        seed: &mut [u8; 32],
    ) -> bool {
        let now = sex_pdx::get_ticks();
        let mut progressed = false;

        match core::mem::replace(&mut self.transport, TcpOrTls::Failed(net::Error::Failed)) {
            TcpOrTls::Connecting { stream, tls, host } => {
                match stream.poll_open(window) {
                    Ok(true) => {
                        progressed = true;
                        if tls {
                            if let Some(unix_secs) = unix_now_secs() {
                                let mut conn_seed = derive_tls_seed(seed, now, self.id);
                                match TlsSession::start_http_with_cache(
                                    &host,
                                    &mut conn_seed,
                                    unix_secs,
                                    tls_cache,
                                ) {
                                    Ok(sess) => {
                                        self.transport = TcpOrTls::TlsHandshake {
                                            stream,
                                            tls: sess,
                                            host,
                                            retried_tls12: false,
                                        };
                                    }
                                    Err(_) => {
                                        stream.close(window);
                                        self.fail_conn(net::Error::Secure);
                                    }
                                }
                            } else {
                                stream.close(window);
                                self.fail_conn(net::Error::Secure);
                            }
                        } else {
                            self.alpn_h2 = true;
                            self.transport = TcpOrTls::Ready { stream, tls: None };
                        }
                    }
                    Ok(false) => {
                        if now.saturating_sub(self.started_at) > MUX_CONNECT_TIMEOUT_MS {
                            stream.close(window);
                            self.fail_conn(net::Error::TooSlow);
                        } else {
                            self.transport = TcpOrTls::Connecting { stream, tls, host };
                        }
                    }
                    Err(e) => {
                        stream.close(window);
                        self.fail_conn(e);
                    }
                }
            }
            TcpOrTls::TlsHandshake {
                mut stream,
                mut tls,
                host,
                retried_tls12,
            } => {
                if let Some(reason) = step_tls_wire(&mut stream, &mut tls, window, &mut progressed)
                {
                    let peer = stream.peer();
                    stream.close(window);
                    if tls.should_retry_tls12() && !retried_tls12 {
                        if let Some(unix_secs) = unix_now_secs() {
                            if let Ok(new_stream) = net::TcpStream::begin(window, &peer.0, peer.1) {
                                let mut conn_seed = derive_tls_seed(seed, now, self.id ^ 0x1201);
                                if let Ok(new_tls) = TlsSession::start_tls12_fallback(
                                    &host,
                                    &mut conn_seed,
                                    unix_secs,
                                    sex_tls::open::DEFAULT_HTTP_ALPN,
                                    tls_cache,
                                ) {
                                    self.started_at = now;
                                    self.transport = TcpOrTls::TlsHandshake {
                                        stream: new_stream,
                                        tls: new_tls,
                                        host,
                                        retried_tls12: true,
                                    };
                                    return true;
                                }
                                new_stream.close(window);
                            }
                        }
                    }
                    self.fail_conn(reason);
                    return true;
                }
                match tls.poll() {
                    TlsStage::Ready => {
                        progressed = true;
                        let alpn = tls.alpn().map(|a| a.to_vec());
                        self.alpn_h2 = alpn.as_deref() == Some(b"h2");
                        self.transport = TcpOrTls::Ready {
                            stream,
                            tls: Some(tls),
                        };
                    }
                    TlsStage::Handshake => {
                        if now.saturating_sub(self.started_at) > MUX_CONNECT_TIMEOUT_MS {
                            stream.close(window);
                            self.fail_conn(net::Error::TooSlow);
                        } else {
                            self.transport = TcpOrTls::TlsHandshake {
                                stream,
                                tls,
                                host,
                                retried_tls12,
                            };
                        }
                    }
                    TlsStage::Finished | TlsStage::Failed(_) => {
                        let peer = stream.peer();
                        stream.close(window);
                        if tls.should_retry_tls12() && !retried_tls12 {
                            if let Some(unix_secs) = unix_now_secs() {
                                if let Ok(new_stream) = net::TcpStream::begin(window, &peer.0, peer.1) {
                                    let mut conn_seed = derive_tls_seed(seed, now, self.id ^ 0x1202);
                                    if let Ok(new_tls) = TlsSession::start_tls12_fallback(
                                        &host,
                                        &mut conn_seed,
                                        unix_secs,
                                        sex_tls::open::DEFAULT_HTTP_ALPN,
                                        tls_cache,
                                    ) {
                                        self.started_at = now;
                                        self.transport = TcpOrTls::TlsHandshake {
                                            stream: new_stream,
                                            tls: new_tls,
                                            host,
                                            retried_tls12: true,
                                        };
                                        return true;
                                    }
                                    new_stream.close(window);
                                }
                            }
                        }
                        self.fail_conn(net::Error::Secure);
                    }
                }
            }
            TcpOrTls::Ready {
                mut stream,
                mut tls,
            } => {
                if !self.alpn_h2 {
                    // Server negotiated http/1.1 via ALPN: fail fast so HttpMux falls back to Exchange.
                    stream.close(window);
                    self.fail_conn(net::Error::Failed);
                    return true;
                }
                // Pull newly generated HTTP/2 bytes only once prior wire bytes have fully drained
                // to TLS/TCP so H2Client retains its 64-ACK PING/SETTINGS flood guard under stalls.
                if let Err(err) = pull_h2_output(&mut self.h2, &mut self.pending_out) {
                    stream.close(window);
                    self.fail_conn(err);
                    return true;
                }
                match tls.as_mut() {
                    Some(t) => {
                        let mut wire_err: Option<net::Error> = None;
                        let mut tls_failed = false;
                        for _ in 0..H2_WRITE_PUMP_ROUNDS {
                            let mut round_progressed = false;
                            if !self.pending_out.is_empty() {
                                let sent = self.pending_out.flush_with(1, |chunk| t.send(chunk));
                                if sent > 0 {
                                    round_progressed = true;
                                    progressed = true;
                                    t.finish_request();
                                }
                            }
                            if let Some(err) =
                                step_tls_wire(&mut stream, t, window, &mut round_progressed)
                            {
                                wire_err = Some(err);
                                break;
                            }
                            if round_progressed {
                                progressed = true;
                            }
                            if matches!(t.poll(), TlsStage::Failed(_)) {
                                tls_failed = true;
                                break;
                            }
                            if t.wire_waiting() > 0 {
                                if let Some(err) =
                                    step_tls_wire(&mut stream, t, window, &mut round_progressed)
                                {
                                    wire_err = Some(err);
                                    break;
                                }
                                if round_progressed {
                                    progressed = true;
                                }
                            }
                            if self.pending_out.is_empty() || !round_progressed {
                                break;
                            }
                        }
                        if let Some(err) = wire_err {
                            stream.close(window);
                            self.fail_conn(err);
                            return true;
                        }
                        if tls_failed {
                            stream.close(window);
                            self.fail_conn(net::Error::Secure);
                            return true;
                        }
                    }
                    None => {
                        let mut write_err: Option<net::Error> = None;
                        for _ in 0..H2_WRITE_PUMP_ROUNDS {
                            if self.pending_out.is_empty() {
                                break;
                            }
                            match stream.write(window, self.pending_out.pending()) {
                                Ok(0) => break,
                                Ok(n) => {
                                    self.pending_out.consume(n);
                                    progressed = true;
                                }
                                Err(e) => {
                                    write_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(err) = write_err {
                            stream.close(window);
                            self.fail_conn(err);
                            return true;
                        }
                    }
                }
                // Read decrypted H2 wire bytes into h2::Client
                let mut plain = [0u8; 16384];
                let got = match tls.as_mut() {
                    Some(t) => t.receive(&mut plain),
                    None => stream.read(window, &mut plain).unwrap_or(0),
                };
                if got > 0 {
                    progressed = true;
                    if let Err(_) = self.h2.receive(&plain[..got]) {
                        stream.close(window);
                        self.fail_conn(net::Error::Failed);
                        return true;
                    }
                } else {
                    let peer_done = match tls.as_ref() {
                        Some(t) => t.drained(),
                        None => stream.is_closed(window).unwrap_or(false),
                    };
                    if peer_done {
                        stream.close(window);
                        self.fail_conn(net::Error::Connect);
                        return true;
                    }
                }
                // Pump H2 events into StreamReply buffers
                while let Some(ev) = self.h2.event() {
                    progressed = true;
                    match ev {
                        H2Event::Headers {
                            stream: sid,
                            status,
                            headers,
                            trailers,
                        } => {
                            if !trailers {
                                if let Some(rep) = self.replies.get_mut(&sid) {
                                    rep.head = Some(h2_headers_to_head(status, &headers));
                                    rep.head_lines_ready = true;
                                }
                            }
                        }
                        H2Event::Data { stream: sid, bytes } => {
                            if let Some(rep) = self.replies.get_mut(&sid) {
                                if !rep.push_body(&bytes) {
                                    self.h2.cancel(sid);
                                }
                            }
                        }
                        H2Event::End { stream: sid } => {
                            if let Some(rep) = self.replies.get_mut(&sid) {
                                rep.ended = true;
                            }
                        }
                        H2Event::Reset { stream: sid, .. } => {
                            if let Some(rep) = self.replies.get_mut(&sid) {
                                rep.error = Some(net::Error::Failed);
                                rep.ended = true;
                            }
                        }
                        H2Event::GoAway { last, .. } => {
                            for (&sid, rep) in self.replies.iter_mut() {
                                if sid > last && !rep.ended {
                                    rep.error = Some(net::Error::Connect);
                                    rep.ended = true;
                                }
                            }
                        }
                    }
                }
                self.transport = TcpOrTls::Ready { stream, tls };
            }
            TcpOrTls::Failed(e) => {
                self.fail_all_streams(e);
                self.transport = TcpOrTls::Failed(e);
            }
        }
        if progressed {
            self.idle_polls = 0;
        } else {
            self.idle_polls = self.idle_polls.saturating_add(1);
        }
        progressed
    }

    fn fail_all_streams(&mut self, err: net::Error) {
        for rep in self.replies.values_mut() {
            if !rep.ended {
                rep.error = Some(err);
                rep.ended = true;
            }
        }
    }
}

fn step_tls_wire(
    stream: &mut net::TcpStream,
    tls: &mut TlsSession,
    window: &mut Window,
    progressed: &mut bool,
) -> Option<net::Error> {
    let mut wire = [0u8; 4096];
    while tls.wire_waiting() > 0 {
        let n = tls.take_wire(&mut wire);
        if n == 0 {
            break;
        }
        *progressed = true;
        if let Err(e) = stream.write_all(window, &wire[..n]) {
            return Some(e);
        }
    }
    let room = tls.wire_room().min(wire.len());
    if room > 0 {
        match stream.read(window, &mut wire[..room]) {
            Ok(k) if k > 0 => {
                *progressed = true;
                tls.offer_wire(&wire[..k]);
            }
            Ok(_) => {
                if stream.is_closed(window).unwrap_or(false) {
                    tls.peer_closed();
                }
            }
            Err(e) => return Some(e),
        }
    }
    None
}

fn h2_headers_to_head(status: u16, headers: &[H2Header]) -> Head {
    let parsed = headers
        .iter()
        .map(|h| {
            (
                String::from_utf8_lossy(&h.0).to_ascii_lowercase(),
                String::from_utf8_lossy(&h.1).trim().to_string(),
            )
        })
        .collect();
    Head {
        status,
        reason: String::new(),
        headers: parsed,
    }
}

/// A single in-flight HTTP request backed by HTTP/3 (encrypted QUIC v1), HTTP/2, or HTTP/1.1.
pub enum MuxExchange {
    Http1(net::Exchange),
    H2 {
        conn_id: u64,
        stream_id: u32,
        method: String,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        trusted_origin: bool,
        referrer: Option<String>,
        cookie: Option<String>,
        max_body: usize,
        received: usize,
        fallback_ex: Option<net::Exchange>,
    },
    H3 {
        conn_id: u64,
        token_id: u64,
        method: String,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        trusted_origin: bool,
        referrer: Option<String>,
        cookie: Option<String>,
        max_body: usize,
        received: usize,
        fallback: Option<alloc::boxed::Box<MuxExchange>>,
    },
}

impl MuxExchange {
    pub fn poll(&mut self, window: &mut Window, mux: &mut HttpMux) -> Result<bool, net::Error> {
        match self {
            MuxExchange::Http1(ex) => ex.poll(window),
            MuxExchange::H3 {
                conn_id,
                token_id,
                method,
                url,
                headers,
                body,
                trusted_origin,
                referrer,
                cookie,
                max_body,
                received,
                fallback,
            } => {
                if let Some(fb) = fallback.as_mut() {
                    return fb.poll(window, mux);
                }
                mux.step_h3(*conn_id, window);
                let mut fallback_info: Option<(String, u16, net::Error, bool)> = None;
                let mut h3_confirmed: Option<(String, u16)> = None;
                let mut is_ended = false;
                if let Some(conn) = mux.h3_conns.iter().find(|c| c.id == *conn_id) {
                    if let Some(rep) = conn.replies.get(token_id) {
                        *received = rep.total_received;
                        if let Some(err) = rep.error {
                            fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, err, rep.head.is_none()));
                        } else {
                            if rep.head.is_some() {
                                h3_confirmed = Some((conn.origin_key.1.clone(), conn.origin_key.2));
                            }
                            is_ended = rep.ended;
                        }
                    } else if let Some(err) = conn.failed {
                        fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, err, true));
                    } else {
                        return Err(net::Error::Failed);
                    }
                } else if let Ok(parsed) = Url::parse(url) {
                    fallback_info = Some((parsed.host, parsed.port, net::Error::Connect, *received == 0));
                } else {
                    return Err(net::Error::Connect);
                }
                if let Some((host, port)) = h3_confirmed {
                    mux.mark_proto(&host, port, OriginProto::H3);
                }
                if let Some((host, port, err, no_head)) = fallback_info {
                    if no_head {
                        mux.mark_proto(&host, port, OriginProto::H2);
                        let hdr_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                        let req = sex_fetch::Request {
                            method,
                            url,
                            headers: &hdr_refs,
                            body,
                            trusted_origin: *trusted_origin,
                            referrer: referrer.as_deref(),
                        };
                        let fb = if let Ok(parsed) = Url::parse(url) {
                            match mux.start_h2(window, &req, &parsed, cookie.as_deref(), *max_body) {
                                Ok(ex) => ex,
                                Err(_) => MuxExchange::Http1(net::Exchange::start_trusted_browser(
                                    window,
                                    &req,
                                    cookie.as_deref(),
                                    *max_body,
                                )?),
                            }
                        } else {
                            MuxExchange::Http1(net::Exchange::start_trusted_browser(
                                window,
                                &req,
                                cookie.as_deref(),
                                *max_body,
                            )?)
                        };
                        *fallback = Some(alloc::boxed::Box::new(fb));
                        return fallback.as_mut().unwrap().poll(window, mux);
                    }
                    return Err(err);
                }
                Ok(is_ended)
            }
            MuxExchange::H2 {
                conn_id,
                stream_id,
                method,
                url,
                headers,
                body,
                trusted_origin,
                referrer,
                cookie,
                max_body,
                received,
                fallback_ex,
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    return ex.poll(window);
                }
                mux.step_h2(*conn_id, window);
                let mut fallback_info: Option<(String, u16, Option<net::Error>, bool)> = None;
                let mut h2_confirmed: Option<(String, u16)> = None;
                let mut is_ended = false;
                if let Some(conn) = mux.h2_conns.iter().find(|c| c.id == *conn_id) {
                    if let Some(rep) = conn.replies.get(stream_id) {
                        *received = rep.total_received;
                        if let Some(err) = rep.error {
                            fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, Some(err), rep.head.is_none()));
                        } else {
                            if rep.head.is_some() {
                                h2_confirmed = Some((conn.origin_key.1.clone(), conn.origin_key.2));
                            }
                            is_ended = rep.ended;
                        }
                    } else if let TcpOrTls::Failed(err) = conn.transport {
                        fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, Some(err), true));
                    } else {
                        return Err(net::Error::Failed);
                    }
                } else if let Ok(parsed) = Url::parse(url) {
                    fallback_info = Some((parsed.host, parsed.port, Some(net::Error::Connect), *received == 0));
                } else {
                    return Err(net::Error::Connect);
                }
                if let Some((host, port)) = h2_confirmed {
                    mux.mark_proto(&host, port, OriginProto::H2);
                }
                if let Some((host, port, Some(err), no_head)) = fallback_info {
                    if no_head {
                        mux.mark_proto(&host, port, OriginProto::Http1Only);
                        let hdr_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                        let req = sex_fetch::Request {
                            method,
                            url,
                            headers: &hdr_refs,
                            body,
                            trusted_origin: *trusted_origin,
                            referrer: referrer.as_deref(),
                        };
                        let ex = net::Exchange::start_trusted_browser(
                            window,
                            &req,
                            cookie.as_deref(),
                            *max_body,
                        )?;
                        *fallback_ex = Some(ex);
                        return fallback_ex.as_mut().unwrap().poll(window);
                    }
                    return Err(err);
                }
                Ok(is_ended)
            }
        }
    }

    pub fn head(&self, mux: &HttpMux) -> Option<Head> {
        match self {
            MuxExchange::Http1(ex) => ex.head(),
            MuxExchange::H3 {
                conn_id,
                token_id,
                fallback,
                ..
            } => {
                if let Some(fb) = fallback {
                    return fb.head(mux);
                }
                mux.h3_conns
                    .iter()
                    .find(|c| c.id == *conn_id)
                    .and_then(|c| c.replies.get(token_id))
                    .and_then(|r| r.head.clone())
            }
            MuxExchange::H2 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex {
                    return ex.head();
                }
                mux.h2_conns
                    .iter()
                    .find(|c| c.id == *conn_id)
                    .and_then(|c| c.replies.get(stream_id))
                    .and_then(|r| r.head.clone())
            }
        }
    }

    pub fn chunked_body(&self) -> Option<&[u8]> {
        match self {
            MuxExchange::Http1(ex) => ex.chunked_body(),
            MuxExchange::H3 { fallback, .. } => {
                fallback.as_ref().and_then(|fb| fb.chunked_body())
            }
            MuxExchange::H2 { fallback_ex, .. } => {
                fallback_ex.as_ref().and_then(|ex| ex.chunked_body())
            }
        }
    }

    pub fn is_streamable(&self, mux: &HttpMux) -> bool {
        match self {
            MuxExchange::Http1(ex) => {
                ex.chunked_body().is_some()
                    || ex.head().is_some_and(|h| {
                        h.get("content-encoding")
                            .is_none_or(|e| e.trim().is_empty() || e.trim().eq_ignore_ascii_case("identity"))
                            && h.framing("GET").is_ok_and(|f| !matches!(f, Framing::Empty))
                    })
            }
            MuxExchange::H3 { fallback, .. } => {
                if let Some(fb) = fallback {
                    return fb.is_streamable(mux);
                }
                self.head(mux).is_some()
            }
            MuxExchange::H2 { fallback_ex, .. } => {
                if let Some(ex) = fallback_ex {
                    return ex.chunked_body().is_some() || ex.head().is_some();
                }
                self.head(mux).is_some()
            }
        }
    }

    pub fn stream(&mut self, into: &mut Vec<u8>, mux: &mut HttpMux) -> Option<Option<u64>> {
        match self {
            MuxExchange::Http1(ex) => ex.stream(into),
            MuxExchange::H3 {
                conn_id,
                token_id,
                fallback,
                ..
            } => {
                if let Some(fb) = fallback.as_mut() {
                    return fb.stream(into, mux);
                }
                let conn = mux.h3_conns.iter_mut().find(|c| c.id == *conn_id)?;
                let rep = conn.replies.get_mut(token_id)?;
                let head = rep.head.as_ref()?;
                if head.get("content-encoding").is_some_and(|e| !e.trim().is_empty() && !e.trim().eq_ignore_ascii_case("identity")) {
                    return None;
                }
                let total = head
                    .get("content-length")
                    .and_then(|v| v.trim().parse::<u64>().ok());
                if !rep.body.is_empty() {
                    into.extend(rep.body.drain(..));
                }
                Some(total)
            }
            MuxExchange::H2 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    return ex.stream(into);
                }
                let conn = mux.h2_conns.iter_mut().find(|c| c.id == *conn_id)?;
                let rep = conn.replies.get_mut(stream_id)?;
                let head = rep.head.as_ref()?;
                if head.get("content-encoding").is_some_and(|e| !e.trim().is_empty() && !e.trim().eq_ignore_ascii_case("identity")) {
                    return None;
                }
                let total = head
                    .get("content-length")
                    .and_then(|v| v.trim().parse::<u64>().ok());
                if !rep.body.is_empty() {
                    into.extend(rep.body.drain(..));
                }
                Some(total)
            }
        }
    }

    pub fn finish(self, mux: &mut HttpMux) -> Result<net::Response, net::Error> {
        match self {
            MuxExchange::Http1(ex) => ex.finish(),
            MuxExchange::H3 {
                conn_id,
                token_id,
                method,
                max_body,
                fallback,
                ..
            } => {
                if let Some(fb) = fallback {
                    return fb.finish(mux);
                }
                let conn = mux
                    .h3_conns
                    .iter_mut()
                    .find(|c| c.id == conn_id)
                    .ok_or(net::Error::Failed)?;
                let rep = conn.replies.remove(&token_id).ok_or(net::Error::Failed)?;
                if let Some(err) = rep.error {
                    return Err(err);
                }
                let head = rep.head.ok_or(net::Error::Failed)?;
                let raw: Vec<u8> = rep.body.into_iter().collect();
                let body = sex_fetch::decode(&head, &method, &raw, max_body)
                    .map_err(|_| net::Error::Failed)?;
                Ok(net::Response { head, body })
            }
            MuxExchange::H2 {
                conn_id,
                stream_id,
                method,
                max_body,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex {
                    return ex.finish();
                }
                let conn = mux
                    .h2_conns
                    .iter_mut()
                    .find(|c| c.id == conn_id)
                    .ok_or(net::Error::Failed)?;
                let rep = conn.replies.remove(&stream_id).ok_or(net::Error::Failed)?;
                if let Some(err) = rep.error {
                    return Err(err);
                }
                let head = rep.head.ok_or(net::Error::Failed)?;
                let raw: Vec<u8> = rep.body.into_iter().collect();
                let body = sex_fetch::decode(&head, &method, &raw, max_body)
                    .map_err(|_| net::Error::Failed)?;
                Ok(net::Response { head, body })
            }
        }
    }

    pub fn cancel(&mut self, window: &mut Window, mux: &mut HttpMux) {
        match self {
            MuxExchange::Http1(ex) => ex.cancel(window),
            MuxExchange::H3 {
                conn_id,
                token_id,
                fallback,
                ..
            } => {
                if let Some(fb) = fallback.as_mut() {
                    fb.cancel(window, mux);
                    return;
                }
                if let Some(conn) = mux.h3_conns.iter_mut().find(|c| c.id == *conn_id) {
                    conn.queued.remove(token_id);
                    conn.replies.remove(token_id);
                }
            }
            MuxExchange::H2 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    ex.cancel(window);
                    return;
                }
                if let Some(conn) = mux.h2_conns.iter_mut().find(|c| c.id == *conn_id) {
                    conn.h2.cancel(*stream_id);
                    conn.replies.remove(stream_id);
                }
            }
        }
    }

    pub fn idle(&self, mux: &HttpMux) -> u32 {
        match self {
            MuxExchange::Http1(ex) => ex.idle(),
            MuxExchange::H3 {
                conn_id,
                fallback,
                ..
            } => fallback.as_ref().map_or_else(
                || {
                    mux.h3_conns
                        .iter()
                        .find(|c| c.id == *conn_id)
                        .map_or(1, |c| c.idle_polls)
                },
                |fb| fb.idle(mux),
            ),
            MuxExchange::H2 {
                conn_id,
                fallback_ex,
                ..
            } => fallback_ex.as_ref().map_or_else(
                || {
                    mux.h2_conns
                        .iter()
                        .find(|c| c.id == *conn_id)
                        .map_or(1, |c| c.idle_polls)
                },
                |ex| ex.idle(),
            ),
        }
    }

    pub fn received(&self) -> usize {
        match self {
            MuxExchange::Http1(ex) => ex.received(),
            MuxExchange::H3 {
                received,
                fallback,
                ..
            } => fallback.as_ref().map_or(*received, |fb| fb.received()),
            MuxExchange::H2 {
                received,
                fallback_ex,
                ..
            } => fallback_ex.as_ref().map_or(*received, |ex| ex.received()),
        }
    }

    pub fn phase(&self) -> &'static str {
        match self {
            MuxExchange::Http1(ex) => ex.phase(),
            MuxExchange::H3 { fallback, .. } => fallback.as_ref().map_or("h3", |fb| fb.phase()),
            MuxExchange::H2 { fallback_ex, .. } => {
                fallback_ex.as_ref().map_or("h2", |ex| ex.phase())
            }
        }
    }

    pub fn resume_after_pause(&mut self) {
        match self {
            MuxExchange::Http1(ex) => ex.resume_after_pause(),
            MuxExchange::H3 { fallback, .. } => {
                if let Some(fb) = fallback {
                    fb.resume_after_pause();
                }
            }
            MuxExchange::H2 { fallback_ex, .. } => {
                if let Some(ex) = fallback_ex {
                    ex.resume_after_pause();
                }
            }
        }
    }

    pub fn limit_body(&mut self, max: usize) {
        match self {
            MuxExchange::Http1(ex) => ex.limit_body(max),
            MuxExchange::H3 {
                max_body,
                fallback,
                ..
            } => {
                *max_body = (*max_body).min(max);
                if let Some(fb) = fallback {
                    fb.limit_body(max);
                }
            }
            MuxExchange::H2 {
                max_body,
                fallback_ex,
                ..
            } => {
                *max_body = (*max_body).min(max);
                if let Some(ex) = fallback_ex {
                    ex.limit_body(max);
                }
            }
        }
    }

    pub fn into_http1_exchange(self) -> Option<net::Exchange> {
        match self {
            MuxExchange::Http1(ex) => Some(ex),
            MuxExchange::H3 { fallback, .. } => fallback.and_then(|fb| fb.into_http1_exchange()),
            MuxExchange::H2 { fallback_ex, .. } => fallback_ex,
        }
    }
}

/// Standalone WebTransport session hub shareable via `Rc<RefCell<WtHub>>` with `sex_js::Document`.
pub struct WtHub {
    pub sessions: BTreeMap<u32, WebTransportSession>,
}

impl WtHub {
    pub fn new() -> Self {
        Self { sessions: BTreeMap::new() }
    }

    pub fn command(&mut self, _owner: u64, args: &[&str]) -> Option<String> {
        let cmd = *args.first()?;
        let id: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
        match cmd {
            "open" => {
                if let Ok(sess) = WebTransportSession::new_client((id as u64) * 4) {
                    self.sessions.insert(id, sess);
                    Some(String::from("1"))
                } else {
                    Some(String::from("0"))
                }
            }
            "open-bi" => {
                let sess = self.sessions.get_mut(&id)?;
                sess.grant_bi_stream_credit(4);
                sess.grant_session_send_credit(65_536);
                let (sid, _hdr) = sess.open_bi_stream().ok()?;
                Some(format!("{sid}"))
            }
            "open-uni" => {
                let sess = self.sessions.get_mut(&id)?;
                sess.grant_uni_stream_credit(4);
                sess.grant_session_send_credit(65_536);
                let (sid, _hdr) = sess.open_uni_stream().ok()?;
                Some(format!("{sid}"))
            }
            "close" => {
                if let Some(mut sess) = self.sessions.remove(&id) {
                    let _ = sess.close(0, args.get(2).copied().unwrap_or(""));
                }
                Some(String::from("1"))
            }
            _ => Some(String::new()),
        }
    }

    pub fn bytes(&mut self, _owner: u64, args: &[&[u8]]) -> Option<Vec<u8>> {
        let cmd = core::str::from_utf8(args.first()?).ok()?;
        let id: u32 = args.get(1).and_then(|s| core::str::from_utf8(s).ok()).and_then(|s| s.parse().ok()).unwrap_or(1);
        let sess = self.sessions.get_mut(&id)?;
        match cmd {
            "datagram" => {
                let data = *args.get(2).unwrap_or(&&[][..]);
                sess.send_datagram(data).ok()
            }
            "write-bi" => {
                let sid: u64 = args.get(2).and_then(|s| core::str::from_utf8(s).ok()).and_then(|s| s.parse().ok()).unwrap_or(0);
                let data = *args.get(3).unwrap_or(&&[][..]);
                let _ = sess.write_bi(sid, data);
                Some(Vec::new())
            }
            "write-uni" => {
                let sid: u64 = args.get(2).and_then(|s| core::str::from_utf8(s).ok()).and_then(|s| s.parse().ok()).unwrap_or(0);
                let data = *args.get(3).unwrap_or(&&[][..]);
                let _ = sess.write_uni(sid, data);
                Some(Vec::new())
            }
            "read-bi" => {
                let sid: u64 = args.get(2).and_then(|s| core::str::from_utf8(s).ok()).and_then(|s| s.parse().ok()).unwrap_or(0);
                sess.bi_stream_mut(sid).map(|s| s.take_inbound())
            }
            _ => Some(Vec::new()),
        }
    }
}

/// Central multiplexer + WebTransport + SSE hub for Kaleidoscope.
pub struct HttpMux {
    tls_cache: ClientCache,
    seed: [u8; 32],
    next_id: u64,
    pub alt_svc: BTreeMap<(String, u16), AltSvcEntry>,
    pub proto_caps: BTreeMap<(String, u16), OriginProto>,
    pub h3_conns: Vec<H3Conn>,
    pub h2_conns: Vec<H2Conn>,
    pub wt: Rc<RefCell<WtHub>>,
    pub sse_streams: BTreeMap<u32, SseParser>,
}

impl HttpMux {
    pub fn new() -> Self {
        let now = sex_pdx::get_ticks();
        let mut seed = [0u8; 32];
        for (i, b) in seed.iter_mut().enumerate() {
            *b = ((now.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64)) >> 8) as u8;
        }
        Self {
            tls_cache: ClientCache::new(),
            seed,
            next_id: 1,
            alt_svc: BTreeMap::new(),
            proto_caps: BTreeMap::new(),
            h3_conns: Vec::new(),
            h2_conns: Vec::new(),
            wt: Rc::new(RefCell::new(WtHub::new())),
            sse_streams: BTreeMap::new(),
        }
    }

    /// Genuine RFC 9001 QUIC v1 Initial CRYPTO + TLS 1.3 AEAD + Header Protection is active.
    pub const fn quic_crypto_enabled() -> bool {
        true
    }

    pub fn has_valid_alt_svc(&self, host: &str, port: u16, now_ms: u64) -> bool {
        self.alt_svc.get(&(String::from(host), port)).is_some_and(|e| {
            !e.hint.max_age.is_some_and(|ma| now_ms.saturating_sub(e.observed_at) > (ma as u64).saturating_mul(1000))
        })
    }

    pub fn observe_alt_svc(&mut self, origin_url: &str, header_val: &str) {
        let Ok(u) = Url::parse(origin_url) else { return };
        if let Some(hint) = parse_alt_svc(header_val.as_bytes()) {
            let key = (u.host, u.port);
            sex_pdx::serial_record!(
                "[web.http.altsvc] host={} port={} h3_port={}",
                key.0,
                key.1,
                hint.port
            );
            self.alt_svc.insert(
                key,
                AltSvcEntry {
                    hint,
                    observed_at: sex_pdx::get_ticks(),
                },
            );
        }
    }

    pub fn mark_proto(&mut self, host: &str, port: u16, proto: OriginProto) {
        self.proto_caps.insert((String::from(host), port), proto);
    }

    /// Starts an HTTP request using HTTP/3 (if `Alt-Svc: h3`), pooled HTTP/2 (`h2` ALPN),
    /// or clean HTTP/1.1 (`net::Exchange`) fallback.
    pub fn start(
        &mut self,
        window: &mut Window,
        req: &sex_fetch::Request,
        cookie: Option<&str>,
        max_body: usize,
        prefer_mux: bool,
    ) -> Result<MuxExchange, net::Error> {
        let url = Url::parse(req.url).map_err(|_| net::Error::Address)?;
        if !prefer_mux {
            return Ok(MuxExchange::Http1(net::Exchange::start_trusted_browser(
                window, req, cookie, max_body,
            )?));
        }

        let key = (url.host.clone(), url.port);
        let proto = self.proto_caps.get(&key).copied().unwrap_or(OriginProto::Auto);

        if proto == OriginProto::Http1Only {
            return Ok(MuxExchange::Http1(net::Exchange::start_trusted_browser(
                window, req, cookie, max_body,
            )?));
        }

        if Self::quic_crypto_enabled()
            && url.secure
            && proto != OriginProto::H2
            && self.has_valid_alt_svc(&url.host, url.port, sex_pdx::get_ticks())
        {
            if let Ok(ex) = self.start_h3(window, req, &url, cookie, max_body) {
                return Ok(ex);
            }
        }

        // Try multiplexed HTTP/2 over HTTPS (ALPN `h2` + TLS 1.2 compatibility fallback).
        if url.secure {
            if let Ok(ex) = self.start_h2(window, req, &url, cookie, max_body) {
                return Ok(ex);
            }
        }

        // 3. Clean HTTP/1.1 fallback.
        Ok(MuxExchange::Http1(net::Exchange::start_trusted_browser(
            window, req, cookie, max_body,
        )?))
    }

    fn build_request_headers(
        req: &sex_fetch::Request,
        url: &Url,
        cookie: Option<&str>,
    ) -> Result<Vec<(String, String)>, net::Error> {
        let mut caller_hdrs: Vec<(String, String)> = Vec::with_capacity(req.headers.len());
        for &(k, v) in req.headers {
            if !sex_fetch::valid_header(k, v) {
                return Err(net::Error::Address);
            }
            let gpc = k.eq_ignore_ascii_case("sec-gpc") && v.trim() == "1";
            let browser_sec = sex_fetch::is_browser_sec_header(k);
            let allowed_origin = k.eq_ignore_ascii_case("origin") && req.trusted_origin;
            if sex_fetch::forbidden_header(k) && !allowed_origin && !gpc && !browser_sec {
                continue;
            }
            caller_hdrs.push((k.to_ascii_lowercase(), String::from(v.trim())));
        }

        let has_hdr = |name: &str| caller_hdrs.iter().any(|(k, _)| k == name);
        let has_ua = has_hdr("user-agent");
        let has_accept = has_hdr("accept");
        let has_accept_lang = has_hdr("accept-language");
        let has_sec_ch = caller_hdrs.iter().any(|(k, _)| k.starts_with("sec-ch-ua"));
        let has_fetch_site = has_hdr("sec-fetch-site");
        let has_fetch_mode = has_hdr("sec-fetch-mode");
        let has_fetch_dest = has_hdr("sec-fetch-dest");

        let origin_str = url.origin();
        let req_origin = Origin::parse(&origin_str);
        let trustworthy = req_origin.as_ref().is_some_and(Origin::is_trustworthy);
        let profile = IdentityProfile::for_origin(
            IdentityProfile::LinuxCompat,
            &origin_str,
            &IdentityOverrides::default_seed(),
        );

        let mut out = Vec::with_capacity(caller_hdrs.len() + 10);
        if !has_ua {
            out.push((String::from("user-agent"), String::from(profile.user_agent())));
        }
        if !has_accept {
            out.push((String::from("accept"), String::from("*/*")));
        }
        if !has_accept_lang {
            out.push((
                String::from("accept-language"),
                profile.accept_language("en-US"),
            ));
        }
        out.push((
            String::from("accept-encoding"),
            String::from("gzip, deflate, br, zstd"),
        ));
        if trustworthy {
            // Only synthesize default low-entropy Sec-CH-UA* when the caller did not
            // already choose an explicit User-Agent/IdentityProfile (keeps NativeSexos
            // and custom-UA callers free of conflicting Chromium hints).
            if !has_ua && !has_sec_ch {
                for (k, v) in profile.sec_ch_ua_headers() {
                    out.push((k.to_ascii_lowercase(), v));
                }
            }
            if !has_fetch_site {
                let doc_origin = req.referrer.and_then(Origin::parse);
                let site = req_origin
                    .as_ref()
                    .map_or("none", |o| sec_fetch_site(doc_origin.as_ref(), o));
                out.push((String::from("sec-fetch-site"), String::from(site)));
            }
            if !has_fetch_mode {
                let mode = if req.referrer.is_none() { "navigate" } else { "no-cors" };
                out.push((String::from("sec-fetch-mode"), String::from(mode)));
            }
            if !has_fetch_dest {
                let dest = if req.referrer.is_none() { "document" } else { "empty" };
                out.push((String::from("sec-fetch-dest"), String::from(dest)));
            }
        }
        if let Some(r) = req.referrer.filter(|r| !r.is_empty()) {
            if sex_fetch::valid_header("referer", r) {
                out.push((String::from("referer"), String::from(r.trim())));
            }
        }
        if let Some(c) = cookie.filter(|c| !c.is_empty()) {
            if !sex_fetch::valid_header("cookie", c) {
                return Err(net::Error::Address);
            }
            out.push((String::from("cookie"), String::from(c)));
        }
        out.extend(caller_hdrs);
        Ok(out)
    }

    fn start_h2(
        &mut self,
        window: &mut Window,
        req: &sex_fetch::Request,
        url: &Url,
        cookie: Option<&str>,
        max_body: usize,
    ) -> Result<MuxExchange, net::Error> {
        if url.secure && unix_now_secs().is_none() {
            return Err(net::Error::Secure);
        }
        let method = normalize_method(req.method)?;
        let scheme = if url.secure { "https" } else { "http" };
        let authority = if (url.secure && url.port == 443) || (!url.secure && url.port == 80) {
            url.host.clone()
        } else {
            format!("{}:{}", url.host, url.port)
        };
        let origin_key = (String::from(scheme), url.host.clone(), url.port);
        let hdrs = Self::build_request_headers(req, url, cookie)?;
        let hdr_refs: Vec<(&str, &str)> =
            hdrs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let orig_headers: Vec<(String, String)> = req
            .headers
            .iter()
            .map(|&(k, v)| (String::from(k), String::from(v)))
            .collect();

        // Reuse an already-negotiated H2 connection to this origin.
        if let Some(conn) = self
            .h2_conns
            .iter_mut()
            .find(|c| c.origin_key == origin_key && c.ready_for_requests())
        {
            let stream_id = conn.enqueue_request(
                &method,
                scheme,
                &authority,
                &url.target,
                &hdr_refs,
                req.body,
                max_body,
            )?;
            return Ok(MuxExchange::H2 {
                conn_id: conn.id,
                stream_id,
                method,
                url: String::from(req.url),
                headers: orig_headers,
                body: req.body.to_vec(),
                trusted_origin: req.trusted_origin,
                referrer: req.referrer.map(String::from),
                cookie: cookie.map(String::from),
                max_body,
                received: 0,
                fallback_ex: None,
            });
        }

        // Open a new pooled TCP + ALPN H2 connection if the pool has room.
        if self.h2_conns.len() >= 12 {
            self.h2_conns
                .retain(|c| !matches!(c.transport, TcpOrTls::Failed(_)) && !c.replies.is_empty());
        }
        let ips = net::resolve(window, url.host.as_bytes())?;
        let ip = ips.first().copied().ok_or(net::Error::NoName)?;
        let tcp = net::TcpStream::begin(window, &ip, url.port)?;
        let conn_id = self.next_id;
        self.next_id += 1;
        let mut conn = H2Conn {
            id: conn_id,
            origin_key,
            alpn_h2: !url.secure,
            transport: TcpOrTls::Connecting {
                stream: tcp,
                tls: url.secure,
                host: url.host.clone(),
            },
            h2: H2Client::new(),
            pending_out: H2OutQueue::new(),
            replies: BTreeMap::new(),
            started_at: sex_pdx::get_ticks(),
            idle_polls: 0,
        };
        let stream_id = conn.enqueue_request(
            &method,
            scheme,
            &authority,
            &url.target,
            &hdr_refs,
            req.body,
            max_body,
        )?;
        self.h2_conns.push(conn);
        Ok(MuxExchange::H2 {
            conn_id,
            stream_id,
            method,
            url: String::from(req.url),
            headers: orig_headers,
            body: req.body.to_vec(),
            trusted_origin: req.trusted_origin,
            referrer: req.referrer.map(String::from),
            cookie: cookie.map(String::from),
            max_body,
            received: 0,
            fallback_ex: None,
        })
    }

    fn start_h3(
        &mut self,
        window: &mut Window,
        req: &sex_fetch::Request,
        url: &Url,
        cookie: Option<&str>,
        max_body: usize,
    ) -> Result<MuxExchange, net::Error> {
        let unix_secs = unix_now_secs().ok_or(net::Error::Secure)?;
        let method = normalize_method(req.method)?;
        let authority = if url.port == 443 {
            url.host.clone()
        } else {
            format!("{}:{}", url.host, url.port)
        };
        let origin_key = (String::from("https"), url.host.clone(), url.port);
        let hdrs = Self::build_request_headers(req, url, cookie)?;
        let hdr_refs: Vec<(&str, &str)> =
            hdrs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let orig_headers: Vec<(String, String)> = req
            .headers
            .iter()
            .map(|&(k, v)| (String::from(k), String::from(v)))
            .collect();

        if let Some(conn) = self
            .h3_conns
            .iter_mut()
            .find(|c| c.origin_key == origin_key && c.ready_for_requests())
        {
            let token_id = self.next_id;
            self.next_id += 1;
            conn.enqueue_request(
                token_id,
                &method,
                "https",
                &authority,
                &url.target,
                &hdr_refs,
                req.body,
                max_body,
            )?;
            return Ok(MuxExchange::H3 {
                conn_id: conn.id,
                token_id,
                method,
                url: String::from(req.url),
                headers: orig_headers,
                body: req.body.to_vec(),
                trusted_origin: req.trusted_origin,
                referrer: req.referrer.map(String::from),
                cookie: cookie.map(String::from),
                max_body,
                received: 0,
                fallback: None,
            });
        }

        let hint = self
            .alt_svc
            .get(&(url.host.clone(), url.port))
            .map(|e| e.hint.clone())
            .ok_or(net::Error::Address)?;
        let target_host = hint
            .host
            .as_deref()
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or(&url.host);
        let ips = net::resolve(window, target_host.as_bytes())?;
        let peer_ip = ips.first().copied().ok_or(net::Error::NoName)?;
        let sock = net::UdpSocket::bind(window, 0)?;

        let now = sex_pdx::get_ticks();
        let conn_id = self.next_id;
        let token_id = self.next_id + 1;
        self.next_id += 2;

        let mut dcid = [0u8; 8];
        let mut scid = [0u8; 8];
        let mix = now ^ (conn_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        dcid.copy_from_slice(&mix.to_le_bytes());
        scid.copy_from_slice(&mix.rotate_left(17).to_be_bytes());
        let mut conn_seed = derive_tls_seed(&mut self.seed, now, conn_id ^ 0x3300);

        let quic = QuicSession::new(
            &url.host,
            dcid.to_vec(),
            scid.to_vec(),
            unix_secs,
            &mut conn_seed,
        )
        .map_err(|_| net::Error::Secure)?;

        if self.h3_conns.len() >= 8 {
            self.h3_conns.retain(|c| c.failed.is_none() && !c.replies.is_empty());
        }

        let mut conn = H3Conn {
            id: conn_id,
            origin_key,
            peer_ip,
            peer_port: hint.port,
            socket: Some(sock),
            quic,
            queued: BTreeMap::new(),
            stream_to_token: BTreeMap::new(),
            replies: BTreeMap::new(),
            started_at: now,
            idle_polls: 0,
            failed: None,
            going_away: false,
        };
        conn.enqueue_request(
            token_id,
            &method,
            "https",
            &authority,
            &url.target,
            &hdr_refs,
            req.body,
            max_body,
        )?;
        self.h3_conns.push(conn);
        Ok(MuxExchange::H3 {
            conn_id,
            token_id,
            method,
            url: String::from(req.url),
            headers: orig_headers,
            body: req.body.to_vec(),
            trusted_origin: req.trusted_origin,
            referrer: req.referrer.map(String::from),
            cookie: cookie.map(String::from),
            max_body,
            received: 0,
            fallback: None,
        })
    }

    fn step_h3(&mut self, conn_id: u64, window: &mut Window) {
        if let Some(conn) = self.h3_conns.iter_mut().find(|c| c.id == conn_id) {
            conn.step(window);
        }
    }

    fn step_h2(&mut self, conn_id: u64, window: &mut Window) {
        if let Some(conn) = self.h2_conns.iter_mut().find(|c| c.id == conn_id) {
            conn.step(window, &self.tls_cache, &mut self.seed);
        }
    }

    pub fn feed_sse(&mut self, fetch_id: u32, chunk: &[u8]) -> Vec<SseEvent> {
        self.sse_streams
            .entry(fetch_id)
            .or_insert_with(SseParser::new)
            .feed(chunk)
    }

    pub fn finish_sse(&mut self, fetch_id: u32) -> Vec<SseEvent> {
        self.sse_streams
            .remove(&fetch_id)
            .map(|mut p| p.finish())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alt_svc_h3_tracks_expiry_and_quic_crypto_is_enabled() {
        let mut mux = HttpMux::new();
        assert!(HttpMux::quic_crypto_enabled());
        mux.observe_alt_svc("https://example.com/", "h3=\":443\"; ma=60");
        let now = sex_pdx::get_ticks();
        assert!(mux.has_valid_alt_svc("example.com", 443, now));
        assert!(!mux.has_valid_alt_svc("example.com", 443, now + 120_000));
    }

    #[test]
    fn unix_clock_helper_rejects_uptime_and_accepts_valid_epoch() {
        // Unset or boot-uptime millisecond values must be rejected (never passed to sex-tls).
        assert_eq!(validated_unix_secs_from_ms(None), None);
        assert_eq!(validated_unix_secs_from_ms(Some(0)), None);
        assert_eq!(validated_unix_secs_from_ms(Some(12_345)), None);
        assert_eq!(validated_unix_secs_from_ms(Some(3_600_000)), None);
        assert_eq!(validated_unix_secs_from_ms(Some(1_577_836_799_999)), None);
        assert_eq!(validated_unix_secs_from_ms(Some(4_102_444_800_000)), None);

        // Valid Unix epoch timestamps within sex-tls window convert cleanly to u32 seconds.
        assert_eq!(
            validated_unix_secs_from_ms(Some(1_577_836_800_000)),
            Some(1_577_836_800)
        );
        assert_eq!(
            validated_unix_secs_from_ms(Some(1_750_000_000_555)),
            Some(1_750_000_000)
        );
        assert_eq!(
            validated_unix_secs_from_ms(Some(4_102_444_799_999)),
            Some(4_102_444_799)
        );
    }

    #[test]
    fn h2_out_queue_flushes_64kib_losslessly_across_backpressure_and_zero_writes() {
        let mut q = H2OutQueue::new();
        let payload: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) & 0xff) as u8)
            .collect();
        let first_half = &payload[..32 * 1024];
        let second_half = &payload[32 * 1024..];

        assert!(q.try_enqueue(first_half, MAX_H2_PENDING_OUT));
        assert_eq!(q.len(), first_half.len());

        // Simulated TLS send window pattern with repeated 0-byte backpressure stalls and uneven chunks.
        let schedule = [4096usize, 0, 0, 8192, 137, 0, 16_384, 0, 3000, 1024, 0, 7777];
        let mut step_idx = 0usize;
        let mut received = Vec::with_capacity(payload.len());
        let mut appended_second = false;

        for _ in 0..200 {
            if q.is_empty() && appended_second {
                break;
            }
            let _ = q.flush_with(2, |chunk| {
                let cap = schedule[step_idx % schedule.len()];
                step_idx += 1;
                let take = cap.min(chunk.len());
                received.extend_from_slice(&chunk[..take]);
                take
            });
            if !appended_second && received.len() >= 12_000 {
                assert!(q.try_enqueue(second_half, MAX_H2_PENDING_OUT));
                appended_second = true;
            }
        }

        assert!(appended_second);
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
        assert_eq!(received.len(), payload.len());
        assert_eq!(received, payload);
    }

    #[test]
    fn h2_out_queue_enforces_cap_and_shrinks_oversized_capacity_after_drain() {
        let mut q = H2OutQueue::new();
        let half = alloc::vec![0xABu8; MAX_H2_PENDING_OUT / 2];
        assert!(q.try_enqueue(&half, MAX_H2_PENDING_OUT));
        assert!(q.try_enqueue(&half, MAX_H2_PENDING_OUT));
        assert_eq!(q.len(), MAX_H2_PENDING_OUT);
        // One extra byte over MAX_H2_PENDING_OUT must be rejected without mutating the queue.
        assert!(!q.try_enqueue(&[1u8], MAX_H2_PENDING_OUT));
        assert_eq!(q.len(), MAX_H2_PENDING_OUT);
        assert!(q.capacity() > 65_536);

        // Fully draining shrinks oversized backing buffer cleanly.
        let mut drained = 0usize;
        while !q.is_empty() {
            drained += q.flush_with(16, |chunk| chunk.len().min(16_384));
        }
        assert_eq!(drained, MAX_H2_PENDING_OUT);
        assert!(q.is_empty());
        assert!(
            q.capacity() <= 65_536,
            "oversized queue capacity must shrink after drain (got {})",
            q.capacity()
        );
    }

    #[test]
    fn normalize_method_uppercases_valid_and_rejects_smuggling() {
        assert_eq!(normalize_method("").unwrap(), "GET");
        assert_eq!(normalize_method("post").unwrap(), "POST");
        assert_eq!(normalize_method("Delete").unwrap(), "DELETE");
        assert_eq!(normalize_method("GET X"), Err(net::Error::Address));
        assert_eq!(normalize_method("GET\r\nHost: evil"), Err(net::Error::Address));
    }

    #[test]
    fn stalled_h2_out_queue_preserves_ping_flood_enhance_your_calm() {
        let mut h2 = H2Client::new();
        let mut pending = H2OutQueue::new();

        // First poll pulls client preface + SETTINGS into pending_out; simulate a stalled write
        // by leaving pending_out non-empty across subsequent polls.
        assert_eq!(pull_h2_output(&mut h2, &mut pending), Ok(()));
        assert!(!pending.is_empty());

        // RFC 9113 §3.5: server's first frame must be SETTINGS.
        let server_settings: [u8; 9] = [0, 0, 0, sex_http::h2::SETTINGS, 0, 0, 0, 0, 0];
        assert_eq!(h2.receive(&server_settings), Ok(()));

        let ping_frame: [u8; 17] = [
            0, 0, 8, sex_http::h2::PING, 0, 0, 0, 0, 0, // 9-byte H2 PING header (flags=0, stream=0)
            1, 2, 3, 4, 5, 6, 7, 8, // 8-byte opaque payload
        ];
        // First 64 PINGs succeed across repeated polls because pull_h2_output does NOT drain h2
        // while pending_out is non-empty, keeping H2Client::pending_ping_acks intact.
        for i in 0..64 {
            assert_eq!(pull_h2_output(&mut h2, &mut pending), Ok(()));
            assert_eq!(h2.receive(&ping_frame), Ok(()), "ping #{i} should succeed");
        }
        // 65th PING under stalled write MUST trigger ENHANCE_YOUR_CALM (CVE-2019-9512).
        assert_eq!(pull_h2_output(&mut h2, &mut pending), Ok(()));
        assert_eq!(
            h2.receive(&ping_frame),
            Err(H2Error::Connection(sex_http::h2::ENHANCE_YOUR_CALM))
        );

        // On a healthy connection, draining pending_out lets pull_h2_output pull new frames cleanly.
        let mut healthy = H2Client::new();
        let mut healthy_q = H2OutQueue::new();
        assert_eq!(pull_h2_output(&mut healthy, &mut healthy_q), Ok(()));
        assert!(healthy_q.flush_with(8, |chunk| chunk.len()) > 0);
        assert!(healthy_q.is_empty());
        assert_eq!(healthy.receive(&server_settings), Ok(()));
        assert_eq!(healthy.receive(&ping_frame), Ok(()));
        assert!(healthy.has_output());
        assert_eq!(pull_h2_output(&mut healthy, &mut healthy_q), Ok(()));
        assert!(!healthy_q.is_empty());
    }

    #[test]
    fn h2_request_headers_attach_identity_defaults_and_preserve_caller_headers() {
        let url = Url::parse("https://example.com/page").unwrap();
        let bare = sex_fetch::Request::get("https://example.com/page");
        let hdrs = HttpMux::build_request_headers(&bare, &url, Some("sid=42")).unwrap();

        let find_all = |name: &str| -> Vec<&str> {
            hdrs.iter()
                .filter(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
                .collect()
        };
        assert_eq!(find_all("user-agent"), alloc::vec![sex_fetch::USER_AGENT]);
        assert_eq!(find_all("accept"), alloc::vec!["*/*"]);
        assert_eq!(
            find_all("accept-language"),
            alloc::vec![sex_fetch::DEFAULT_ACCEPT_LANGUAGE]
        );
        assert_eq!(
            find_all("accept-encoding"),
            alloc::vec!["gzip, deflate, br, zstd"]
        );
        assert_eq!(find_all("cookie"), alloc::vec!["sid=42"]);
        assert_eq!(find_all("sec-ch-ua-platform"), alloc::vec!["\"Linux\""]);
        assert_eq!(find_all("sec-ch-ua-mobile"), alloc::vec!["?0"]);
        assert_eq!(find_all("sec-ch-ua").len(), 1);
        assert_eq!(find_all("sec-fetch-site"), alloc::vec!["none"]);
        assert_eq!(find_all("sec-fetch-mode"), alloc::vec!["navigate"]);
        assert_eq!(find_all("sec-fetch-dest"), alloc::vec!["document"]);

        // Caller-supplied headers + IdentityProfile headers must not duplicate or mangle.
        let custom = sex_fetch::Request {
            method: "POST",
            url: "https://example.com/api",
            headers: &[
                ("User-Agent", sex_fetch::USER_AGENT),
                ("Accept", "application/json"),
                ("Accept-Language", "en-US,en;q=0.9"),
                ("Sec-CH-UA", "\"Chromium\";v=\"159\""),
                ("Sec-CH-UA-Mobile", "?0"),
                ("Sec-CH-UA-Platform", "\"Linux\""),
                ("Sec-Fetch-Site", "same-origin"),
                ("Sec-Fetch-Mode", "cors"),
                ("Sec-Fetch-Dest", "empty"),
                ("Sec-GPC", "1"),
                ("Origin", "https://example.com"),
                ("Content-Type", "application/json"),
                // Smuggling / forbidden headers must be stripped:
                ("Host", "evil.example"),
                ("Transfer-Encoding", "chunked"),
                ("Content-Length", "999"),
                ("Connection", "keep-alive"),
                ("Accept-Encoding", "identity"),
                ("Sec-Fetch-Evil", "1"),
                ("Sec-CH-UA-Custom", "spoof"),
            ],
            body: b"{}",
            trusted_origin: true,
            referrer: Some("https://example.com/"),
        };
        let hdrs2 = HttpMux::build_request_headers(&custom, &url, None).unwrap();
        let find2 = |name: &str| -> Vec<&str> {
            hdrs2
                .iter()
                .filter(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
                .collect()
        };
        assert_eq!(find2("user-agent"), alloc::vec![sex_fetch::USER_AGENT]);
        assert_eq!(find2("accept"), alloc::vec!["application/json"]);
        assert_eq!(find2("accept-language"), alloc::vec!["en-US,en;q=0.9"]);
        assert_eq!(find2("accept-encoding"), alloc::vec!["gzip, deflate, br, zstd"]);
        assert_eq!(find2("sec-ch-ua"), alloc::vec!["\"Chromium\";v=\"159\""]);
        assert_eq!(find2("sec-fetch-site"), alloc::vec!["same-origin"]);
        assert_eq!(find2("sec-fetch-mode"), alloc::vec!["cors"]);
        assert_eq!(find2("sec-fetch-dest"), alloc::vec!["empty"]);
        assert_eq!(find2("sec-gpc"), alloc::vec!["1"]);
        assert_eq!(find2("origin"), alloc::vec!["https://example.com"]);
        assert_eq!(find2("referer"), alloc::vec!["https://example.com/"]);
        assert_eq!(find2("content-type"), alloc::vec!["application/json"]);
        assert!(find2("host").is_empty());
        assert!(find2("transfer-encoding").is_empty());
        assert!(find2("content-length").is_empty());
        assert!(find2("connection").is_empty());
        assert!(find2("sec-fetch-evil").is_empty());
        assert!(find2("sec-ch-ua-custom").is_empty());
    }

    #[test]
    fn h2_request_headers_respect_native_sexos_and_reject_crlf() {
        let sexos_url = Url::parse("https://sexos.org/").unwrap();
        let req = sex_fetch::Request::get("https://sexos.org/");
        let hdrs = HttpMux::build_request_headers(&req, &sexos_url, None).unwrap();
        assert!(hdrs
            .iter()
            .any(|(k, v)| k == "user-agent" && v == sex_web::NATIVE_SEXOS_USER_AGENT));
        assert!(!hdrs.iter().any(|(k, _)| k.starts_with("sec-ch-ua")));

        let bad = sex_fetch::Request {
            headers: &[("X-Test", "ok\r\nInjected: 1")],
            ..sex_fetch::Request::get("https://sexos.org/")
        };
        assert_eq!(
            HttpMux::build_request_headers(&bad, &sexos_url, None),
            Err(net::Error::Address)
        );
    }
}
