// SPDX-License-Identifier: GPL-3.0-only
//! Modern HTTP/2 + HTTP/3/QUIC multiplexed transport, WebTransport, and Server-Sent
//! Events (`sex-http` + `sex-tls`) with automatic HTTP/1.1 fallback (`net::Exchange`).
//!
//! - Uses `sex_tls::open::Session::start_http_with_cache` (ALPN `["h2", "http/1.1"]`,
//!   plus automatic TLS 1.2 compatibility fallback when TLS 1.3 is rejected).
//! - Multiplexes concurrent streams onto a single pooled `sex_http::h2::Client` +
//!   `H2Mux` connection per `(scheme, host, port)` when ALPN negotiates `h2`.
//! - Upgrades origins advertising `Alt-Svc: h3=...` via `sex_http::h3::H3Client` +
//!   `H3Session` over `net::UdpSocket`, falling back to H2 or `net::Exchange` on timeout.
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
use sex_http::h2_h3_mux::{
    ConnectionId, H2Mux, H3Session, NetworkInterface,
};
use sex_http::h3::quic::{LongPacketType, PacketHeader, QuicFrame, QUIC_VERSION_1};
use sex_http::h3::{parse_alt_svc, AltSvcHint, H3Client, H3Event};
use sex_http::sse_webtransport::{SseEvent, SseParser, WebTransportSession};
use sex_tls::open::{ClientCache, Session as TlsSession, Stage as TlsStage};

/// How long an HTTP/2 or HTTP/3 handshake may take before falling back to HTTP/1.1.
const MUX_CONNECT_TIMEOUT_MS: u64 = 4_000;
const H3_HANDSHAKE_TIMEOUT_MS: u64 = 1_500;
const MAX_H2_STREAMS_PER_CONN: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginProto {
    Auto,
    H2,
    H3,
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

pub struct H2Conn {
    pub id: u64,
    pub origin_key: (String, String, u16),
    pub alpn_h2: bool,
    transport: TcpOrTls,
    h2: H2Client,
    mux: H2Mux,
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
        // Mirror stream state in H2Mux WDRR scheduler so stream priorities & windows stay tracked.
        let _ = self.mux.open_stream(headers, 32, false);
        self.replies.insert(stream_id, StreamReply::new(max_body));
        Ok(stream_id)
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
                            match TlsSession::start_http_with_cache(
                                &host,
                                seed,
                                (now / 1000) as u32,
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
                                    self.transport = TcpOrTls::Failed(net::Error::Secure);
                                }
                            }
                        } else {
                            self.alpn_h2 = true;
                            self.transport = TcpOrTls::Ready { stream, tls: None };
                        }
                    }
                    Ok(false) => {
                        if now.saturating_sub(self.started_at) > MUX_CONNECT_TIMEOUT_MS {
                            stream.close(window);
                            self.transport = TcpOrTls::Failed(net::Error::TooSlow);
                        } else {
                            self.transport = TcpOrTls::Connecting { stream, tls, host };
                        }
                    }
                    Err(e) => {
                        stream.close(window);
                        self.transport = TcpOrTls::Failed(e);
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
                        if let Ok(new_stream) = net::TcpStream::begin(window, &peer.0, peer.1) {
                            if let Ok(new_tls) = TlsSession::start_tls12_fallback(
                                &host,
                                seed,
                                (now / 1000) as u32,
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
                    self.transport = TcpOrTls::Failed(reason);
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
                            self.transport = TcpOrTls::Failed(net::Error::TooSlow);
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
                            if let Ok(new_stream) = net::TcpStream::begin(window, &peer.0, peer.1) {
                                if let Ok(new_tls) = TlsSession::start_tls12_fallback(
                                    &host,
                                    seed,
                                    (now / 1000) as u32,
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
                        self.transport = TcpOrTls::Failed(net::Error::Secure);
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
                    self.transport = TcpOrTls::Failed(net::Error::Failed);
                    return true;
                }
                // Flush outgoing HTTP/2 bytes (preface, SETTINGS, HEADERS, DATA, WINDOW_UPDATE)
                if self.h2.has_output() {
                    let out = self.h2.output();
                    if !out.is_empty() {
                        progressed = true;
                        match tls.as_mut() {
                            Some(t) => {
                                let mut at = 0;
                                while at < out.len() {
                                    let n = t.send(&out[at..]);
                                    if n == 0 {
                                        break;
                                    }
                                    at += n;
                                }
                                t.finish_request();
                            }
                            None => {
                                let _ = stream.write_all(window, &out);
                            }
                        }
                    }
                }
                if let Some(t) = tls.as_mut() {
                    if let Some(err) = step_tls_wire(&mut stream, t, window, &mut progressed) {
                        stream.close(window);
                        self.transport = TcpOrTls::Failed(err);
                        self.fail_all_streams(err);
                        return true;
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
                        self.transport = TcpOrTls::Failed(net::Error::Failed);
                        self.fail_all_streams(net::Error::Failed);
                        return true;
                    }
                    let _ = self.mux.receive_bytes(&plain[..got]);
                } else if stream.is_closed(window).unwrap_or(false) {
                    stream.close(window);
                    self.transport = TcpOrTls::Failed(net::Error::Connect);
                    self.fail_all_streams(net::Error::Connect);
                    return true;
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
                                if rep.total_received.saturating_add(bytes.len()) > rep.max_body {
                                    rep.error = Some(net::Error::TooLarge);
                                    rep.ended = true;
                                    self.h2.cancel(sid);
                                } else {
                                    rep.total_received += bytes.len();
                                    rep.body.extend(bytes);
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

pub struct H3Conn {
    pub id: u64,
    pub origin_key: (String, u16),
    socket: net::UdpSocket,
    peer: (net::IpAddr, u16),
    h3: H3Client,
    session: H3Session,
    replies: BTreeMap<u64, StreamReply>,
    started_at: u64,
    pkt_num: u64,
    dcid: Vec<u8>,
    scid: Vec<u8>,
    failed: Option<net::Error>,
    idle_polls: u32,
}

impl H3Conn {
    fn step(&mut self, window: &mut Window) -> bool {
        let now = sex_pdx::get_ticks();
        if self.failed.is_some() {
            return false;
        }
        let mut progressed = false;

        // Flush pending QUIC frames from H3Client over UDP datagrams.
        while let Some(frame) = self.h3.poll_send() {
            progressed = true;
            let mut payload = Vec::new();
            if frame.encode(&mut payload).is_ok() {
                let mut pkt = Vec::new();
                let hdr = PacketHeader::Long {
                    packet_type: if self.session.is_handshake_complete() {
                        LongPacketType::ZeroRtt
                    } else {
                        LongPacketType::Initial
                    },
                    version: QUIC_VERSION_1,
                    dcid: self.dcid.clone(),
                    scid: self.scid.clone(),
                    token: Vec::new(),
                    payload_len: payload.len() as u64,
                };
                let _ = hdr.encode(&mut pkt);
                pkt.extend_from_slice(&payload);
                if pkt.len() <= 1350 {
                    let pn = self.pkt_num;
                    self.pkt_num += 1;
                    if let QuicFrame::Stream {
                        offset,
                        fin,
                        data,
                        ..
                    } = frame
                    {
                        let _ = self.session.send_stream_data(pn, &data, fin, offset);
                    }
                    let _ = self.socket.send_to(window, &pkt, &self.peer.0, self.peer.1);
                }
            }
        }

        // Poll incoming UDP datagrams and feed QUIC/H3 frames.
        let mut dgram = [0u8; 1500];
        while let Ok(Some((n, _, _))) = self.socket.recv_from(window, &mut dgram) {
            progressed = true;
            self.session.complete_handshake();
            if let Ok((_, hlen)) = PacketHeader::decode(&dgram[..n], self.scid.len()) {
                let mut at = hlen;
                while at < n {
                    match QuicFrame::decode(&dgram[at..n]) {
                        Ok((frame, used)) if used > 0 => {
                            at += used;
                            if let QuicFrame::Stream {
                                stream_id,
                                offset,
                                fin,
                                ref data,
                            } = frame
                            {
                                let _ = self.session
                                    .recv_stream_frame(stream_id, offset, data, fin);
                                let _ = self.h3.receive_quic_frame(&frame);
                            } else {
                                let _ = self.h3.receive_quic_frame(&frame);
                            }
                        }
                        _ => break,
                    }
                }
            }
        }

        while let Some(ev) = self.h3.next_event() {
            progressed = true;
            match ev {
                H3Event::Headers {
                    stream,
                    status,
                    headers,
                    trailers,
                } => {
                    if !trailers {
                        if let Some(rep) = self.replies.get_mut(&stream) {
                            rep.head = Some(h2_headers_to_head(status, &headers));
                            rep.head_lines_ready = true;
                        }
                    }
                }
                H3Event::Data { stream, bytes } => {
                    if let Some(rep) = self.replies.get_mut(&stream) {
                        if rep.total_received.saturating_add(bytes.len()) > rep.max_body {
                            rep.error = Some(net::Error::TooLarge);
                            rep.ended = true;
                        } else {
                            rep.total_received += bytes.len();
                            rep.body.extend(bytes);
                        }
                    }
                }
                H3Event::End { stream } => {
                    if let Some(rep) = self.replies.get_mut(&stream) {
                        rep.ended = true;
                    }
                }
                H3Event::GoAway { stream_id } => {
                    for (&sid, rep) in self.replies.iter_mut() {
                        if sid > stream_id && !rep.ended {
                            rep.error = Some(net::Error::Connect);
                            rep.ended = true;
                        }
                    }
                }
                H3Event::Settings(_) => {
                    self.session.complete_handshake();
                }
            }
        }

        if !self.session.is_handshake_complete()
            && now.saturating_sub(self.started_at) > H3_HANDSHAKE_TIMEOUT_MS
        {
            self.failed = Some(net::Error::TooSlow);
            for rep in self.replies.values_mut() {
                if !rep.ended {
                    rep.error = Some(net::Error::TooSlow);
                    rep.ended = true;
                }
            }
            return true;
        }
        if progressed {
            self.idle_polls = 0;
        } else {
            self.idle_polls = self.idle_polls.saturating_add(1);
        }
        progressed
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

/// A single in-flight HTTP request backed by HTTP/3, HTTP/2 multiplexed stream, or HTTP/1.1 `net::Exchange`.
pub enum MuxExchange {
    Http1(net::Exchange),
    H2 {
        conn_id: u64,
        stream_id: u32,
        method: String,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        cookie: Option<String>,
        max_body: usize,
        received: usize,
        fallback_ex: Option<net::Exchange>,
    },
    H3 {
        conn_id: u64,
        stream_id: u64,
        method: String,
        url: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        cookie: Option<String>,
        max_body: usize,
        received: usize,
        fallback_ex: Option<net::Exchange>,
    },
}

impl MuxExchange {
    pub fn poll(&mut self, window: &mut Window, mux: &mut HttpMux) -> Result<bool, net::Error> {
        match self {
            MuxExchange::Http1(ex) => ex.poll(window),
            MuxExchange::H2 {
                conn_id,
                stream_id,
                method,
                url,
                headers,
                body,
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
                let mut is_ended = false;
                if let Some(conn) = mux.h2_conns.iter().find(|c| c.id == *conn_id) {
                    if let Some(rep) = conn.replies.get(stream_id) {
                        *received = rep.total_received;
                        if let Some(err) = rep.error {
                            fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, Some(err), rep.head.is_none()));
                        } else {
                            is_ended = rep.ended;
                        }
                    } else if let TcpOrTls::Failed(err) = conn.transport {
                        fallback_info = Some((conn.origin_key.1.clone(), conn.origin_key.2, Some(err), true));
                    }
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
                            trusted_origin: true,
                            referrer: None,
                        };
                        let ex = net::Exchange::start(window, &req, cookie.as_deref(), *max_body)?;
                        *fallback_ex = Some(ex);
                        return fallback_ex.as_mut().unwrap().poll(window);
                    }
                    return Err(err);
                }
                Ok(is_ended)
            }
            MuxExchange::H3 {
                conn_id,
                stream_id,
                method,
                url,
                headers,
                body,
                cookie,
                max_body,
                received,
                fallback_ex,
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    return ex.poll(window);
                }
                mux.step_h3(*conn_id, window);
                let mut h3_fallback: Option<(String, u16, net::Error, bool)> = None;
                let mut is_ended = false;
                if let Some(conn) = mux.h3_conns.iter().find(|c| c.id == *conn_id) {
                    if let Some(rep) = conn.replies.get(stream_id) {
                        *received = rep.total_received;
                        if let Some(err) = rep.error {
                            h3_fallback = Some((conn.origin_key.0.clone(), conn.origin_key.1, err, rep.head.is_none()));
                        } else {
                            is_ended = rep.ended;
                        }
                    }
                }
                if let Some((host, port, err, no_head)) = h3_fallback {
                    if no_head {
                        mux.mark_proto(&host, port, OriginProto::H2);
                        let hdr_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                        let req = sex_fetch::Request {
                            method,
                            url,
                            headers: &hdr_refs,
                            body,
                            trusted_origin: true,
                            referrer: None,
                        };
                        let ex = net::Exchange::start(window, &req, cookie.as_deref(), *max_body)?;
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
            MuxExchange::H3 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex {
                    return ex.head();
                }
                mux.h3_conns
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
            MuxExchange::H2 { fallback_ex, .. } | MuxExchange::H3 { fallback_ex, .. } => {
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
            MuxExchange::H2 { fallback_ex, .. } | MuxExchange::H3 { fallback_ex, .. } => {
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
                let total = head
                    .get("content-length")
                    .and_then(|v| v.trim().parse::<u64>().ok());
                if !rep.body.is_empty() {
                    into.extend(rep.body.drain(..));
                }
                Some(total)
            }
            MuxExchange::H3 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    return ex.stream(into);
                }
                let conn = mux.h3_conns.iter_mut().find(|c| c.id == *conn_id)?;
                let rep = conn.replies.get_mut(stream_id)?;
                let head = rep.head.as_ref()?;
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
            MuxExchange::H3 {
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
                    .h3_conns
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
            MuxExchange::H3 {
                conn_id,
                stream_id,
                fallback_ex,
                ..
            } => {
                if let Some(ex) = fallback_ex.as_mut() {
                    ex.cancel(window);
                    return;
                }
                if let Some(conn) = mux.h3_conns.iter_mut().find(|c| c.id == *conn_id) {
                    conn.replies.remove(stream_id);
                }
            }
        }
    }

    pub fn idle(&self, mux: &HttpMux) -> u32 {
        match self {
            MuxExchange::Http1(ex) => ex.idle(),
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
            MuxExchange::H3 {
                conn_id,
                fallback_ex,
                ..
            } => fallback_ex.as_ref().map_or_else(
                || {
                    mux.h3_conns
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
            MuxExchange::H2 {
                received,
                fallback_ex,
                ..
            }
            | MuxExchange::H3 {
                received,
                fallback_ex,
                ..
            } => fallback_ex.as_ref().map_or(*received, |ex| ex.received()),
        }
    }

    pub fn phase(&self) -> &'static str {
        match self {
            MuxExchange::Http1(ex) => ex.phase(),
            MuxExchange::H2 { fallback_ex, .. } => {
                fallback_ex.as_ref().map_or("h2", |ex| ex.phase())
            }
            MuxExchange::H3 { fallback_ex, .. } => {
                fallback_ex.as_ref().map_or("h3", |ex| ex.phase())
            }
        }
    }

    pub fn limit_body(&mut self, max: usize) {
        match self {
            MuxExchange::Http1(ex) => ex.limit_body(max),
            MuxExchange::H2 {
                max_body,
                fallback_ex,
                ..
            }
            | MuxExchange::H3 {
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
            MuxExchange::H2 { fallback_ex, .. } | MuxExchange::H3 { fallback_ex, .. } => {
                fallback_ex
            }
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
    pub h2_conns: Vec<H2Conn>,
    pub h3_conns: Vec<H3Conn>,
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
            h2_conns: Vec::new(),
            h3_conns: Vec::new(),
            wt: Rc::new(RefCell::new(WtHub::new())),
            sse_streams: BTreeMap::new(),
        }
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
            return Ok(MuxExchange::Http1(net::Exchange::start(
                window, req, cookie, max_body,
            )?));
        }

        let key = (url.host.clone(), url.port);
        let proto = self.proto_caps.get(&key).copied().unwrap_or(OriginProto::Auto);

        if proto == OriginProto::Http1Only {
            return Ok(MuxExchange::Http1(net::Exchange::start(
                window, req, cookie, max_body,
            )?));
        }

        // 1. Try HTTP/3 QUIC if Alt-Svc advertised `h3` and has not expired.
        if (proto == OriginProto::H3 || proto == OriginProto::Auto) && url.secure {
            if let Some(entry) = self.alt_svc.get(&key).cloned() {
                let expired = entry.hint.max_age.is_some_and(|ma| {
                    sex_pdx::get_ticks().saturating_sub(entry.observed_at) > (ma as u64).saturating_mul(1000)
                });
                if !expired {
                    if let Ok(ex) = self.start_h3(window, req, &url, &entry.hint, cookie, max_body) {
                        return Ok(ex);
                    }
                }
            }
        }

        // 2. Try multiplexed HTTP/2 over HTTPS (ALPN `h2` + TLS 1.2 fallback).
        if url.secure {
            if let Ok(ex) = self.start_h2(window, req, &url, cookie, max_body) {
                return Ok(ex);
            }
        }

        // 3. Clean HTTP/1.1 fallback.
        Ok(MuxExchange::Http1(net::Exchange::start(
            window, req, cookie, max_body,
        )?))
    }

    fn build_request_headers(
        req: &sex_fetch::Request,
        url: &Url,
        cookie: Option<&str>,
    ) -> Vec<(String, String)> {
        let mut out = Vec::new();
        out.push((
            String::from("accept-encoding"),
            String::from("gzip, deflate, br, zstd"),
        ));
        if let Some(c) = cookie {
            if !c.is_empty() {
                out.push((String::from("cookie"), String::from(c)));
            }
        }
        if let Some(r) = req.referrer {
            if !r.is_empty() {
                out.push((String::from("referer"), String::from(r)));
            }
        }
        for (k, v) in req.headers {
            out.push((k.to_ascii_lowercase(), String::from(*v)));
        }
        let _ = url;
        out
    }

    fn start_h2(
        &mut self,
        window: &mut Window,
        req: &sex_fetch::Request,
        url: &Url,
        cookie: Option<&str>,
        max_body: usize,
    ) -> Result<MuxExchange, net::Error> {
        let scheme = if url.secure { "https" } else { "http" };
        let authority = if (url.secure && url.port == 443) || (!url.secure && url.port == 80) {
            url.host.clone()
        } else {
            format!("{}:{}", url.host, url.port)
        };
        let origin_key = (String::from(scheme), url.host.clone(), url.port);
        let hdrs = Self::build_request_headers(req, url, cookie);
        let hdr_refs: Vec<(&str, &str)> =
            hdrs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

        // Reuse an already-negotiated H2 connection to this origin.
        if let Some(conn) = self
            .h2_conns
            .iter_mut()
            .find(|c| c.origin_key == origin_key && c.ready_for_requests())
        {
            let stream_id = conn.enqueue_request(
                req.method,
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
                method: String::from(req.method),
                url: String::from(req.url),
                headers: hdrs,
                body: req.body.to_vec(),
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
            mux: H2Mux::new_client(),
            replies: BTreeMap::new(),
            started_at: sex_pdx::get_ticks(),
            idle_polls: 0,
        };
        let stream_id = conn.enqueue_request(
            req.method,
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
            method: String::from(req.method),
            url: String::from(req.url),
            headers: hdrs,
            body: req.body.to_vec(),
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
        hint: &AltSvcHint,
        cookie: Option<&str>,
        max_body: usize,
    ) -> Result<MuxExchange, net::Error> {
        let host_bytes = hint.host.as_deref().unwrap_or(url.host.as_bytes());
        let ips = net::resolve(window, host_bytes)?;
        let ip = ips.first().copied().ok_or(net::Error::NoName)?;
        let authority = if hint.port == 443 {
            url.host.clone()
        } else {
            format!("{}:{}", url.host, hint.port)
        };
        let hdrs = Self::build_request_headers(req, url, cookie);
        let lower_hdrs: Vec<(Vec<u8>, Vec<u8>)> = hdrs
            .iter()
            .map(|(k, v)| (k.as_bytes().to_vec(), v.as_bytes().to_vec()))
            .collect();
        let hdr_refs: Vec<(&[u8], &[u8])> = lower_hdrs
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();

        let origin_key = (url.host.clone(), hint.port);
        if let Some(conn) = self
            .h3_conns
            .iter_mut()
            .find(|c| c.origin_key == origin_key && c.failed.is_none())
        {
            let stream_id = conn
                .h3
                .request(
                    req.method.as_bytes(),
                    b"https",
                    authority.as_bytes(),
                    url.target.as_bytes(),
                    &hdr_refs,
                    (!req.body.is_empty()).then_some(req.body),
                )
                .map_err(|_| net::Error::Failed)?;
            let _ = conn.session.open_bidi_stream();
            conn.replies.insert(stream_id, StreamReply::new(max_body));
            return Ok(MuxExchange::H3 {
                conn_id: conn.id,
                stream_id,
                method: String::from(req.method),
                url: String::from(req.url),
                headers: hdrs,
                body: req.body.to_vec(),
                cookie: cookie.map(String::from),
                max_body,
                received: 0,
                fallback_ex: None,
            });
        }

        let socket = net::UdpSocket::bind(window, 0)?;
        let conn_id = self.next_id;
        self.next_id += 1;
        let dcid_bytes = (conn_id | 0xA000_0000).to_be_bytes().to_vec();
        let cid = ConnectionId::new(&dcid_bytes, 0, [0u8; 16]).map_err(|_| net::Error::Failed)?;
        let mut h3 = H3Client::new();
        let session = H3Session::new(cid, NetworkInterface::Ethernet);
        let stream_id = h3
            .request(
                req.method.as_bytes(),
                b"https",
                authority.as_bytes(),
                url.target.as_bytes(),
                &hdr_refs,
                (!req.body.is_empty()).then_some(req.body),
            )
            .map_err(|_| net::Error::Failed)?;
        let mut replies = BTreeMap::new();
        replies.insert(stream_id, StreamReply::new(max_body));
        self.h3_conns.push(H3Conn {
            id: conn_id,
            origin_key,
            socket,
            peer: (ip, hint.port),
            h3,
            session,
            replies,
            started_at: sex_pdx::get_ticks(),
            pkt_num: 1,
            dcid: dcid_bytes,
            scid: alloc::vec![0x53, 0x45, 0x58, 0x33],
            failed: None,
            idle_polls: 0,
        });
        Ok(MuxExchange::H3 {
            conn_id,
            stream_id,
            method: String::from(req.method),
            url: String::from(req.url),
            headers: hdrs,
            body: req.body.to_vec(),
            cookie: cookie.map(String::from),
            max_body,
            received: 0,
            fallback_ex: None,
        })
    }

    fn step_h2(&mut self, conn_id: u64, window: &mut Window) {
        if let Some(conn) = self.h2_conns.iter_mut().find(|c| c.id == conn_id) {
            conn.step(window, &self.tls_cache, &mut self.seed);
        }
    }

    fn step_h3(&mut self, conn_id: u64, window: &mut Window) {
        if let Some(conn) = self.h3_conns.iter_mut().find(|c| c.id == conn_id) {
            conn.step(window);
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
