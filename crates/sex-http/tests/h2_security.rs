// SPDX-License-Identifier: GPL-3.0-only
//! RFC 9113 security and DoS regression tests for `sex_http::h2::Client`.

use sex_http::h2::{
    hpack, Client, Error, Event, CONTINUATION, DATA, ENHANCE_YOUR_CALM, FLOW_CONTROL_ERROR,
    FRAME_SIZE_ERROR, GOAWAY, HEADERS, HEADER_LIST_MAX, NO_ERROR, PING, PRIORITY, PROTOCOL_ERROR,
    REFUSED_STREAM, RST_STREAM, SETTINGS, WINDOW_UPDATE,
};

const END_STREAM: u8 = 1;
const ACK: u8 = 1;
const END_HEADERS: u8 = 4;
const PADDED: u8 = 8;
const PRIORITY_FLAG: u8 = 0x20;
const MAX_PENDING_ACKS: usize = 64;

fn raw_frame(kind: u8, flags: u8, stream: u32, payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(9 + payload.len());
    v.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
    v.push(kind);
    v.push(flags);
    v.extend_from_slice(&stream.to_be_bytes());
    v.extend_from_slice(payload);
    v
}

fn settings_frame(pairs: &[(u16, u32)]) -> Vec<u8> {
    let mut p = Vec::with_capacity(pairs.len() * 6);
    for (id, val) in pairs {
        p.extend_from_slice(&id.to_be_bytes());
        p.extend_from_slice(&val.to_be_bytes());
    }
    raw_frame(SETTINGS, 0, 0, &p)
}

fn status_head(status: &[u8], extra: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut all = vec![(&b":status"[..], status)];
    all.extend_from_slice(extra);
    let mut block = Vec::new();
    hpack::encode(&mut block, &all);
    block
}

fn parse_frames(bytes: &[u8]) -> Vec<(u8, u8, u32, Vec<u8>)> {
    let mut b = bytes.strip_prefix(sex_http::h2::PREFACE).unwrap_or(bytes);
    let mut out = Vec::new();
    while b.len() >= 9 {
        let len = u32::from_be_bytes([0, b[0], b[1], b[2]]) as usize;
        let kind = b[3];
        let flags = b[4];
        let stream = u32::from_be_bytes([b[5], b[6], b[7], b[8]]) & 0x7fff_ffff;
        out.push((kind, flags, stream, b[9..9 + len].to_vec()));
        b = &b[9 + len..];
    }
    out
}

fn goaway_code(bytes: &[u8]) -> Option<u32> {
    parse_frames(bytes).into_iter().find_map(|(k, _, _, p)| {
        if k == GOAWAY && p.len() >= 8 {
            Some(u32::from_be_bytes([p[4], p[5], p[6], p[7]]))
        } else {
            None
        }
    })
}

fn ready_client() -> Client {
    let mut c = Client::new();
    c.receive(&settings_frame(&[])).unwrap();
    c.output();
    c
}

fn drain_events(c: &mut Client) -> Vec<Event> {
    let mut evs = Vec::new();
    while let Some(e) = c.event() {
        evs.push(e);
    }
    evs
}

#[test]
fn settings_initial_window_size_above_max_and_stream_overflow() {
    // SETTINGS_INITIAL_WINDOW_SIZE > 2^31 - 1 must fail with FLOW_CONTROL_ERROR.
    let mut c = Client::new();
    let res = c.receive(&settings_frame(&[(4, 0x8000_0000)]));
    assert_eq!(res, Err(Error::Connection(FLOW_CONTROL_ERROR)));
    assert_eq!(goaway_code(&c.output()), Some(FLOW_CONTROL_ERROR));

    // Existing open stream window adjusted above 2^31 - 1 must fail with FLOW_CONTROL_ERROR.
    let mut c = ready_client();
    let s = c.request(b"POST", b"https", b"example.org", b"/", &[], Some(b"x")).unwrap();
    c.output();
    let inc = 0x7fff_ffffu32 - 65534; // s.send_window starts at 65534 after sending 1 byte.
    c.receive(&raw_frame(WINDOW_UPDATE, 0, s, &inc.to_be_bytes())).unwrap();
    // Raising initial window by +1 pushes s.send_window to 0x8000_0000.
    let res = c.receive(&settings_frame(&[(4, 65536)]));
    assert_eq!(res, Err(Error::Connection(FLOW_CONTROL_ERROR)));
    assert_eq!(goaway_code(&c.output()), Some(FLOW_CONTROL_ERROR));
}

#[test]
fn settings_validation_rules() {
    // SETTINGS ACK before the server's initial non-ACK SETTINGS is PROTOCOL_ERROR (RFC 9113 3.4).
    let mut c = Client::new();
    assert_eq!(
        c.receive(&raw_frame(SETTINGS, ACK, 0, &[])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // SETTINGS on non-zero stream ID is PROTOCOL_ERROR.
    let mut c = Client::new();
    assert_eq!(
        c.receive(&raw_frame(SETTINGS, 0, 1, &[])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // SETTINGS ACK with non-empty payload is FRAME_SIZE_ERROR.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(SETTINGS, ACK, 0, &[0])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );

    // SETTINGS length not a multiple of 6 is FRAME_SIZE_ERROR.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(SETTINGS, 0, 0, &[0; 5])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );

    // MAX_FRAME_SIZE outside 16384..=16_777_215 is PROTOCOL_ERROR.
    for bad in [16383u32, 16_777_216u32] {
        let mut c = ready_client();
        assert_eq!(c.receive(&settings_frame(&[(5, bad)])), Err(Error::Connection(PROTOCOL_ERROR)));
    }

    // ENABLE_PUSH != 0 from a server is PROTOCOL_ERROR (RFC 9113 6.5.2).
    let mut c = ready_client();
    c.receive(&settings_frame(&[(2, 0)])).unwrap();
    for bad in [1u32, 2u32] {
        let mut c = ready_client();
        assert_eq!(c.receive(&settings_frame(&[(2, bad)])), Err(Error::Connection(PROTOCOL_ERROR)));
    }
}

#[test]
fn ping_flood_without_ack_is_capped() {
    let mut c = ready_client();
    let mut flood = Vec::new();
    for i in 0..1000u64 {
        flood.extend(raw_frame(PING, 0, 0, &i.to_be_bytes()));
    }
    let res = c.receive(&flood);
    assert_eq!(res, Err(Error::Connection(ENHANCE_YOUR_CALM)));
    let out = c.output();
    let fr = parse_frames(&out);
    let ping_acks = fr.iter().filter(|(k, f, _, _)| *k == PING && f & ACK != 0).count();
    assert!(ping_acks <= MAX_PENDING_ACKS, "unbounded PING ACKs queued: {ping_acks}");
    assert_eq!(goaway_code(&out), Some(ENHANCE_YOUR_CALM));
}

#[test]
fn settings_flood_without_ack_is_capped() {
    let mut c = ready_client();
    let mut flood = Vec::new();
    for _ in 0..1000 {
        flood.extend(raw_frame(SETTINGS, 0, 0, &[]));
    }
    let res = c.receive(&flood);
    assert_eq!(res, Err(Error::Connection(ENHANCE_YOUR_CALM)));
    let out = c.output();
    let fr = parse_frames(&out);
    let acks = fr.iter().filter(|(k, f, _, _)| *k == SETTINGS && f & ACK != 0).count();
    assert!(acks <= MAX_PENDING_ACKS, "unbounded SETTINGS ACKs queued: {acks}");
    assert_eq!(goaway_code(&out), Some(ENHANCE_YOUR_CALM));
}

#[test]
fn ping_keepalive_succeeds_when_output_drained() {
    let mut c = ready_client();
    for i in 0..100u64 {
        let data = i.to_be_bytes();
        c.receive(&raw_frame(PING, 0, 0, &data)).unwrap();
        let fr = parse_frames(&c.output());
        assert_eq!(fr, vec![(PING, ACK, 0, data.to_vec())]);
    }
}

#[test]
fn ping_stream_id_and_length_rules() {
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(PING, 0, 1, &[0; 8])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );
    for len in [0usize, 7, 9] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(PING, 0, 0, &vec![0u8; len])),
            Err(Error::Connection(FRAME_SIZE_ERROR))
        );
    }
}

#[test]
fn goaway_stream_id_length_and_monotonic_last_stream() {
    // GOAWAY on non-zero stream ID is PROTOCOL_ERROR (even if payload is short).
    for payload in [vec![0u8; 8], vec![0u8; 4]] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(GOAWAY, 0, 1, &payload)),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }

    // GOAWAY on stream 0 with payload < 8 bytes is FRAME_SIZE_ERROR.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(GOAWAY, 0, 0, &[0; 7])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );

    // Increasing last_stream_id across peer GOAWAY frames is PROTOCOL_ERROR (RFC 9113 6.8).
    let mut c = ready_client();
    let mut g1 = 3u32.to_be_bytes().to_vec();
    g1.extend_from_slice(&0u32.to_be_bytes());
    let mut g2 = 5u32.to_be_bytes().to_vec();
    g2.extend_from_slice(&0u32.to_be_bytes());
    c.receive(&raw_frame(GOAWAY, 0, 0, &g1)).unwrap();
    // Duplicate identical GOAWAY should not emit duplicate events.
    c.receive(&raw_frame(GOAWAY, 0, 0, &g1)).unwrap();
    assert_eq!(
        drain_events(&mut c).iter().filter(|e| matches!(e, Event::GoAway { .. })).count(),
        1
    );
    assert_eq!(
        c.receive(&raw_frame(GOAWAY, 0, 0, &g2)),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // Client close() sets local GOAWAY(0); peer GOAWAY(1) must still be accepted.
    let mut c = ready_client();
    c.close();
    c.output();
    let mut gp = 1u32.to_be_bytes().to_vec();
    gp.extend_from_slice(&0u32.to_be_bytes());
    c.receive(&raw_frame(GOAWAY, 0, 0, &gp)).unwrap();
    assert!(drain_events(&mut c).contains(&Event::GoAway { last: 1, code: 0 }));
}

#[test]
fn priority_stream_id_length_and_self_dependency() {
    // PRIORITY on stream 0 is always a connection PROTOCOL_ERROR.
    for payload in [vec![0u8; 5], vec![0u8; 4]] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(PRIORITY, 0, 0, &payload)),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }

    // PRIORITY with length != 5 on open stream resets only that stream with FRAME_SIZE_ERROR.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    c.output();
    c.receive(&raw_frame(PRIORITY, 0, s, &[0; 4])).unwrap();
    assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s, code: FRAME_SIZE_ERROR }]);
    assert_eq!(c.broken(), None);

    // PRIORITY self-dependency (including with exclusive bit set) resets stream with PROTOCOL_ERROR.
    for dep in [1u32, 0x8000_0001u32] {
        let mut c = ready_client();
        let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
        assert_eq!(s, 1);
        c.output();
        let mut p = dep.to_be_bytes().to_vec();
        p.push(15);
        c.receive(&raw_frame(PRIORITY, 0, s, &p)).unwrap();
        assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s, code: PROTOCOL_ERROR }]);
        assert_eq!(c.broken(), None);
    }

    // PRIORITY on an idle non-zero stream with valid length is allowed/ignored per RFC 9113 6.3.
    let mut c = ready_client();
    c.receive(&raw_frame(PRIORITY, 0, 99, &[0, 0, 0, 0, 15])).unwrap();
    assert_eq!(c.broken(), None);
}

#[test]
fn headers_priority_self_dependency_resets_stream_and_keeps_hpack_in_sync() {
    let mut c = ready_client();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"GET", b"https", b"example.org", b"/2", &[], None).unwrap();
    c.output();

    // Literal with incremental indexing: index 62 becomes ("x-dyn", "ok").
    let mut payload = s1.to_be_bytes().to_vec();
    payload.push(15); // weight
    payload.push(0x88); // :status: 200
    payload.push(0x40); // incremental indexing, literal name
    payload.push(5);
    payload.extend_from_slice(b"x-dyn");
    payload.push(2);
    payload.extend_from_slice(b"ok");
    c.receive(&raw_frame(HEADERS, PRIORITY_FLAG | END_HEADERS | END_STREAM, s1, &payload)).unwrap();
    assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s1, code: PROTOCOL_ERROR }]);

    // Stream 3 references dynamic index 62 (0x80 | 62 = 0xbe) inserted by s1's header block.
    c.receive(&raw_frame(HEADERS, END_HEADERS | END_STREAM, s2, &[0x88, 0xbe])).unwrap();
    let evs = drain_events(&mut c);
    assert_eq!(
        evs[0],
        Event::Headers {
            stream: s2,
            status: 200,
            headers: vec![(b"x-dyn".to_vec(), b"ok".to_vec())],
            trailers: false,
        }
    );
    assert_eq!(evs[1], Event::End { stream: s2 });
}

#[test]
fn continuation_empty_and_small_floods_and_byte_limit() {
    // Empty (0-byte) CONTINUATION flood without END_HEADERS.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    let mut flood = raw_frame(HEADERS, END_STREAM, s, &[]);
    for _ in 0..1000 {
        flood.extend(raw_frame(CONTINUATION, 0, s, &[]));
    }
    let res = c.receive(&flood);
    assert_eq!(res, Err(Error::Connection(ENHANCE_YOUR_CALM)));
    assert_eq!(goaway_code(&c.output()), Some(ENHANCE_YOUR_CALM));

    // 1-byte CONTINUATION flood without END_HEADERS.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    let mut flood = raw_frame(HEADERS, END_STREAM, s, &[0x88]);
    for _ in 0..100 {
        flood.extend(raw_frame(CONTINUATION, 0, s, &[0]));
    }
    let res = c.receive(&flood);
    assert_eq!(res, Err(Error::Connection(ENHANCE_YOUR_CALM)));

    // Total header block bytes exceeding HEADER_LIST_MAX * 2 must fail even within frame count cap.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    let chunk = vec![0u8; 65536];
    let chunks_needed = (HEADER_LIST_MAX * 2) / 65536 + 1;
    c.receive(&raw_frame(HEADERS, END_STREAM, s, &chunk)).unwrap();
    let mut err = Ok(());
    for _ in 1..chunks_needed {
        err = c.receive(&raw_frame(CONTINUATION, 0, s, &chunk));
        if err.is_err() {
            break;
        }
    }
    assert_eq!(err, Err(Error::Connection(PROTOCOL_ERROR)));
}

#[test]
fn continuation_ordering_and_single_empty_interop() {
    // Unsolicited CONTINUATION.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(CONTINUATION, END_HEADERS, 1, &[])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // Wrong stream ID on CONTINUATION.
    let mut c = ready_client();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"GET", b"https", b"example.org", b"/2", &[], None).unwrap();
    c.receive(&raw_frame(HEADERS, 0, s1, &[0x88])).unwrap();
    assert_eq!(
        c.receive(&raw_frame(CONTINUATION, END_HEADERS, s2, &[])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // Stream 0 on CONTINUATION.
    let mut c = ready_client();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    c.receive(&raw_frame(HEADERS, 0, s1, &[0x88])).unwrap();
    assert_eq!(
        c.receive(&raw_frame(CONTINUATION, END_HEADERS, 0, &[])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // Interleaved frame types during CONTINUATION.
    for other in [
        raw_frame(PING, 0, 0, &[0; 8]),
        raw_frame(SETTINGS, 0, 0, &[]),
        raw_frame(DATA, 0, 1, b"x"),
    ] {
        let mut c = ready_client();
        let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
        c.receive(&raw_frame(HEADERS, 0, s1, &[0x88])).unwrap();
        assert_eq!(c.receive(&other), Err(Error::Connection(PROTOCOL_ERROR)));
    }

    // One empty CONTINUATION frame followed by END_HEADERS remains valid per RFC 9113 6.10.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    let block = status_head(b"200", &[]);
    let mut wire = raw_frame(HEADERS, END_STREAM, s, &block);
    wire.extend(raw_frame(CONTINUATION, 0, s, &[]));
    wire.extend(raw_frame(CONTINUATION, END_HEADERS, s, &[]));
    c.receive(&wire).unwrap();
    assert_eq!(
        drain_events(&mut c),
        vec![
            Event::Headers { stream: s, status: 200, headers: vec![], trailers: false },
            Event::End { stream: s },
        ]
    );
}

#[test]
fn window_update_validation_rules() {
    // Bad payload length.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(WINDOW_UPDATE, 0, 0, &[0; 3])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );

    // Connection increment 0 -> PROTOCOL_ERROR.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(WINDOW_UPDATE, 0, 0, &0u32.to_be_bytes())),
        Err(Error::Connection(PROTOCOL_ERROR))
    );

    // Connection window overflow -> FLOW_CONTROL_ERROR.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(WINDOW_UPDATE, 0, 0, &0x7fff_ffffu32.to_be_bytes())),
        Err(Error::Connection(FLOW_CONTROL_ERROR))
    );

    // Stream increment 0 -> stream Reset(PROTOCOL_ERROR).
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    c.output();
    c.receive(&raw_frame(WINDOW_UPDATE, 0, s, &0u32.to_be_bytes())).unwrap();
    assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s, code: PROTOCOL_ERROR }]);

    // Stream window overflow -> stream Reset(FLOW_CONTROL_ERROR).
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    c.output();
    c.receive(&raw_frame(WINDOW_UPDATE, 0, s, &0x7fff_ffffu32.to_be_bytes())).unwrap();
    assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s, code: FLOW_CONTROL_ERROR }]);

    // Idle or even stream ID -> connection PROTOCOL_ERROR (RFC 9113 5.1).
    for bad_stream in [2u32, 99u32] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(WINDOW_UPDATE, 0, bad_stream, &1u32.to_be_bytes())),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }
}

#[test]
fn rst_stream_data_and_headers_stream_id_rules() {
    // RST_STREAM on stream 0, idle stream, even stream, and bad length.
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(RST_STREAM, 0, 0, &0u32.to_be_bytes())),
        Err(Error::Connection(PROTOCOL_ERROR))
    );
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(RST_STREAM, 0, 0, &[0; 3])),
        Err(Error::Connection(PROTOCOL_ERROR))
    );
    let mut c = ready_client();
    assert_eq!(
        c.receive(&raw_frame(RST_STREAM, 0, 1, &[0; 3])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );
    for bad_stream in [2u32, 99u32] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(RST_STREAM, 0, bad_stream, &0u32.to_be_bytes())),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }

    // DATA on stream 0, even stream, and idle stream.
    for bad_stream in [0u32, 2u32, 99u32] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(DATA, 0, bad_stream, b"x")),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }

    // HEADERS on stream 0, even stream, and idle stream.
    for bad_stream in [0u32, 2u32, 99u32] {
        let mut c = ready_client();
        assert_eq!(
            c.receive(&raw_frame(HEADERS, END_HEADERS, bad_stream, &[0x88])),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }
}

#[test]
fn queued_wire_idle_streams_enforce_idle_rules_without_desync() {
    // (a) MAX_CONCURRENT_STREAMS = 0: stream 1 stays queued (wire-idle).
    for bad_frame in [
        raw_frame(RST_STREAM, 0, 1, &0u32.to_be_bytes()),
        raw_frame(WINDOW_UPDATE, 0, 1, &1u32.to_be_bytes()),
        raw_frame(DATA, 0, 1, b"x"),
        raw_frame(HEADERS, END_HEADERS, 1, &[0x88]),
    ] {
        let mut c = ready_client();
        c.receive(&settings_frame(&[(3, 0)])).unwrap();
        let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
        assert_eq!(s, 1);
        c.output();
        assert_eq!(c.receive(&bad_frame), Err(Error::Connection(PROTOCOL_ERROR)));
    }

    // PRIORITY (self-dep or bad length) on a wire-idle queued stream must be a no-op.
    let mut c = ready_client();
    c.receive(&settings_frame(&[(3, 0)])).unwrap();
    let s = c.request(b"POST", b"https", b"example.org", b"/", &[], Some(b"ok")).unwrap();
    assert_eq!(s, 1);
    c.output();
    let mut self_dep = 1u32.to_be_bytes().to_vec();
    self_dep.push(15);
    c.receive(&raw_frame(PRIORITY, 0, s, &self_dep)).unwrap();
    c.receive(&raw_frame(PRIORITY, 0, s, &[0; 4])).unwrap();
    assert!(c.output().is_empty(), "must not emit RST_STREAM before HEADERS");
    assert!(drain_events(&mut c).is_empty());
    assert_eq!(c.active(), 1);

    // (b) MAX_CONCURRENT_STREAMS = 1 with s1 open and s2 queued:
    // PRIORITY(3, dep=3) + RST_STREAM(1) must cleanly launch s2 with its body intact.
    let mut c = ready_client();
    c.receive(&settings_frame(&[(3, 1)])).unwrap();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"POST", b"https", b"example.org", b"/2", &[], Some(b"hello")).unwrap();
    assert_eq!((s1, s2), (1, 3));
    c.output();
    let mut self_dep = s2.to_be_bytes().to_vec();
    self_dep.push(15);
    c.receive(&raw_frame(PRIORITY, 0, s2, &self_dep)).unwrap();
    assert!(c.output().is_empty());
    assert!(drain_events(&mut c).is_empty());
    c.receive(&raw_frame(RST_STREAM, 0, s1, &NO_ERROR.to_be_bytes())).unwrap();
    let fr = parse_frames(&c.output());
    assert!(fr.iter().any(|(k, _, st, _)| *k == HEADERS && *st == s2));
    assert!(fr.iter().any(|(k, f, st, p)| *k == DATA && *st == s2 && f & END_STREAM != 0 && p == b"hello"));
    assert_eq!(drain_events(&mut c), vec![Event::Reset { stream: s1, code: NO_ERROR }]);
    assert_eq!(c.active(), 1);

    // RST_STREAM on queued stream 3 is PROTOCOL_ERROR (wire-idle).
    let mut c = ready_client();
    c.receive(&settings_frame(&[(3, 1)])).unwrap();
    c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"GET", b"https", b"example.org", b"/2", &[], None).unwrap();
    c.output();
    assert_eq!(
        c.receive(&raw_frame(RST_STREAM, 0, s2, &NO_ERROR.to_be_bytes())),
        Err(Error::Connection(PROTOCOL_ERROR))
    );
}

#[test]
fn graceful_goaway_resets_queued_streams_once_without_orphans() {
    let mut c = ready_client();
    c.receive(&settings_frame(&[(3, 1)])).unwrap();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"GET", b"https", b"example.org", b"/2", &[], None).unwrap();
    let s3 = c.request(b"GET", b"https", b"example.org", b"/3", &[], None).unwrap();
    c.output();

    // Graceful GOAWAY(last=0x7fff_ffff): s1 remains open, queued s2 and s3 reset once each.
    let mut gp = 0x7fff_ffffu32.to_be_bytes().to_vec();
    gp.extend_from_slice(&NO_ERROR.to_be_bytes());
    c.receive(&raw_frame(GOAWAY, 0, 0, &gp)).unwrap();
    let evs = drain_events(&mut c);
    assert_eq!(
        evs,
        vec![
            Event::Reset { stream: s2, code: REFUSED_STREAM },
            Event::Reset { stream: s3, code: REFUSED_STREAM },
            Event::GoAway { last: 0x7fff_ffff, code: NO_ERROR },
        ]
    );
    assert_eq!(c.active(), 1);
    c.receive(&raw_frame(HEADERS, END_HEADERS | END_STREAM, s1, &[0x88])).unwrap();
    assert_eq!(c.active(), 0);

    // Partial GOAWAY(last=3) with queued s2=3 and s3=5 must also reset each queued stream exactly once.
    let mut c = ready_client();
    c.receive(&settings_frame(&[(3, 1)])).unwrap();
    let s1 = c.request(b"GET", b"https", b"example.org", b"/1", &[], None).unwrap();
    let s2 = c.request(b"GET", b"https", b"example.org", b"/2", &[], None).unwrap();
    let s3 = c.request(b"GET", b"https", b"example.org", b"/3", &[], None).unwrap();
    c.output();
    let mut gp = s2.to_be_bytes().to_vec();
    gp.extend_from_slice(&NO_ERROR.to_be_bytes());
    c.receive(&raw_frame(GOAWAY, 0, 0, &gp)).unwrap();
    let evs = drain_events(&mut c);
    assert_eq!(evs.iter().filter(|e| **e == Event::Reset { stream: s2, code: REFUSED_STREAM }).count(), 1);
    assert_eq!(evs.iter().filter(|e| **e == Event::Reset { stream: s3, code: REFUSED_STREAM }).count(), 1);
    assert!(evs.contains(&Event::GoAway { last: s2, code: NO_ERROR }));
    assert_eq!(c.active(), 1);
    c.receive(&raw_frame(HEADERS, END_HEADERS | END_STREAM, s1, &[0x88])).unwrap();
    assert_eq!(c.active(), 0);
}

#[test]
fn additional_rfc9113_edge_cases() {
    // (a) WINDOW_UPDATE on an already-closed stream is ignored; connection survives.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    c.output();
    c.receive(&raw_frame(HEADERS, END_HEADERS | END_STREAM, s, &[0x88])).unwrap();
    assert_eq!(c.active(), 0);
    c.receive(&raw_frame(WINDOW_UPDATE, 0, s, &100u32.to_be_bytes())).unwrap();
    assert_eq!(c.broken(), None);

    // (b) HEADERS with short PRIORITY, bad PADDED length, and PADDED|PRIORITY short payload.
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    assert_eq!(
        c.receive(&raw_frame(HEADERS, PRIORITY_FLAG | END_HEADERS, s, &[0; 4])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );
    for bad_pad in [vec![], vec![4, 1, 2, 3], vec![5, 1, 2]] {
        let mut c = ready_client();
        let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
        assert_eq!(
            c.receive(&raw_frame(HEADERS, PADDED | END_HEADERS, s, &bad_pad)),
            Err(Error::Connection(PROTOCOL_ERROR))
        );
    }
    let mut c = ready_client();
    let s = c.request(b"GET", b"https", b"example.org", b"/", &[], None).unwrap();
    assert_eq!(
        c.receive(&raw_frame(HEADERS, PADDED | PRIORITY_FLAG | END_HEADERS, s, &[0, 1, 2, 3, 4])),
        Err(Error::Connection(FRAME_SIZE_ERROR))
    );

    // (c) PING(ACK) flood neither triggers ENHANCE_YOUR_CALM nor queues output.
    let mut c = ready_client();
    let mut ack_flood = Vec::new();
    for i in 0..1000u64 {
        ack_flood.extend(raw_frame(PING, ACK, 0, &i.to_be_bytes()));
    }
    c.receive(&ack_flood).unwrap();
    assert!(c.output().is_empty());
    assert_eq!(c.broken(), None);

    // (d) GOAWAY with same last_stream_id and different error code emits the new event.
    let mut c = ready_client();
    let mut g1 = 3u32.to_be_bytes().to_vec();
    g1.extend_from_slice(&NO_ERROR.to_be_bytes());
    let mut g2 = 3u32.to_be_bytes().to_vec();
    g2.extend_from_slice(&PROTOCOL_ERROR.to_be_bytes());
    c.receive(&raw_frame(GOAWAY, 0, 0, &g1)).unwrap();
    c.receive(&raw_frame(GOAWAY, 0, 0, &g2)).unwrap();
    assert_eq!(
        drain_events(&mut c),
        vec![
            Event::GoAway { last: 3, code: NO_ERROR },
            Event::GoAway { last: 3, code: PROTOCOL_ERROR },
        ]
    );

    // (e) Negative SETTINGS_INITIAL_WINDOW_SIZE delta pauses body sending until recovered.
    let mut c = ready_client();
    c.receive(&settings_frame(&[(4, 100)])).unwrap();
    c.output();
    let body = vec![b'a'; 150];
    let s = c.request(b"POST", b"https", b"example.org", b"/", &[], Some(&body)).unwrap();
    let first_sent: usize =
        parse_frames(&c.output()).iter().filter(|(k, _, st, _)| *k == DATA && *st == s).map(|(_, _, _, p)| p.len()).sum();
    assert_eq!(first_sent, 100);
    // Shrink initial window to 40 -> stream window becomes 0 - 60 = -60.
    c.receive(&settings_frame(&[(4, 40)])).unwrap();
    c.output();
    // Raising initial window to 90 -> stream window becomes -10 (still paused).
    c.receive(&settings_frame(&[(4, 90)])).unwrap();
    let paused: usize =
        parse_frames(&c.output()).iter().filter(|(k, _, st, _)| *k == DATA && *st == s).map(|(_, _, _, p)| p.len()).sum();
    assert_eq!(paused, 0);
    // Raising initial window to 150 -> stream window becomes +50, sending the remaining 50 bytes.
    c.receive(&settings_frame(&[(4, 150)])).unwrap();
    let fr = parse_frames(&c.output());
    let rest: usize = fr.iter().filter(|(k, _, st, _)| *k == DATA && *st == s).map(|(_, _, _, p)| p.len()).sum();
    assert_eq!(rest, 50);
    assert!(fr.iter().any(|(k, f, st, _)| *k == DATA && *st == s && f & END_STREAM != 0));
}
