use sex_web::websocket_client::{
    apply_xor_mask, apply_xor_mask_at, compute_sec_websocket_accept, WsClient, WsError, WsEvent,
    WsFrame, WsOpcode, WsState, CLOSE_NORMAL, DEFAULT_MAX_MESSAGE_BYTES, MAX_FRAME_HEADER_BYTES,
};

const SAMPLE_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
const SAMPLE_ACCEPT: &str = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";

fn make_open_client(max_msg: usize) -> WsClient {
    let mut c = WsClient::new(SAMPLE_KEY, 0xCAFE_BABE).with_max_message_bytes(max_msg);
    c.accept_handshake(
        101,
        &[
            ("Upgrade", "websocket"),
            ("Connection", "Upgrade"),
            ("Sec-WebSocket-Accept", SAMPLE_ACCEPT),
        ],
    )
    .unwrap();
    c
}

fn scalar_mask_ref(buf: &mut [u8], mask: [u8; 4], offset: usize) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b ^= mask[(offset + i) & 3];
    }
}

#[test]
fn handshake_request_rejects_crlf_ctl_and_invalid_fields() {
    let client = WsClient::new(SAMPLE_KEY, 1);

    // Valid inputs succeed.
    for host in [
        "server.example.com",
        "server.example.com:8443",
        "127.0.0.1:8080",
        "[::1]",
        "[::1]:9000",
        "my_host.local",
    ] {
        let req = client
            .build_handshake_request(host, "/chat?room=42&t=a%20b", &["chat", "v1.proto"])
            .unwrap();
        assert!(req.contains(&format!("Host: {host}\r\n")));
        assert!(req.ends_with("\r\n\r\n"));
    }
    let root_req = client.build_handshake_request("example.com", "", &[]).unwrap();
    assert!(root_req.starts_with("GET / HTTP/1.1\r\n"));
    assert!(!root_req.contains("Sec-WebSocket-Protocol:"));

    // Malicious / invalid hosts.
    for bad_host in [
        "",
        "evil.com\r\nX-Injected: 1",
        "evil.com\nX-Injected: 1",
        "evil.com\rX-Injected: 1",
        "evil.com\0",
        "evil.com ",
        "user@evil.com",
        "evil.com/path",
        "evil.com\\path",
        "evil.com?x=1",
        "evil.com#frag",
        "evil.com:0",
        "evil.com:99999",
        "evil.com:abc",
        ":8080",
        "a:b:c",
        "[notipv6]",
        "[::1]:0",
        "[::1]extra",
    ] {
        assert!(
            matches!(
                client.build_handshake_request(bad_host, "/ws", &[]),
                Err(WsError::HandshakeFailed(_))
            ),
            "expected host {bad_host:?} to be rejected"
        );
    }

    // Malicious / invalid paths.
    for bad_path in [
        "chat",
        "http://evil.com/ws",
        "/ws HTTP/1.1\r\nHost: evil.com",
        "/ws\r\nX-Injected: 1",
        "/ws\nX-Injected: 1",
        "/ws\0",
        "/ws\t",
        "/ws with space",
        "/ws#frag",
        "/ws\\evil",
        "/ws\u{00e9}",
    ] {
        assert!(
            matches!(
                client.build_handshake_request("example.com", bad_path, &[]),
                Err(WsError::HandshakeFailed(_))
            ),
            "expected path {bad_path:?} to be rejected"
        );
    }

    // Malicious / invalid subprotocols.
    for bad_protos in [
        &[""][..],
        &["chat\r\nX-Evil: 1"][..],
        &["chat, other"][..],
        &["chat other"][..],
        &["chat;v=1"][..],
        &["chat\0"][..],
        &["chat", "chat"][..],
    ] {
        assert!(
            matches!(
                client.build_handshake_request("example.com", "/ws", bad_protos),
                Err(WsError::HandshakeFailed(_))
            ),
            "expected protocols {bad_protos:?} to be rejected"
        );
    }

    // Malicious / invalid Sec-WebSocket-Key.
    for bad_key in [
        "",
        "short",
        "dGhlIHNhbXBsZSBub25jZQ==\r\nX-Injected: 1",
        " dGhlIHNhbXBsZSBub25jZQ==",
        "dGhlIHNhbXBsZSBub25jZQ=\n",
        "not!valid!base64!key!===",
    ] {
        let bad_client = WsClient::new(bad_key, 1);
        assert!(
            matches!(
                bad_client.build_handshake_request("example.com", "/ws", &[]),
                Err(WsError::HandshakeFailed(_))
            ),
            "expected client_key {bad_key:?} to be rejected"
        );
    }
}

#[test]
fn accept_handshake_rejects_ctl_and_duplicate_accept_headers() {
    let valid_accept = compute_sec_websocket_accept(SAMPLE_KEY);
    let accept_crlf = format!("{valid_accept}\r\n");

    let mut c1 = WsClient::new(SAMPLE_KEY, 1);
    assert!(matches!(
        c1.accept_handshake(
            101,
            &[
                ("Upgrade", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Accept", &accept_crlf),
            ],
        ),
        Err(WsError::HandshakeFailed(_))
    ));
    assert_eq!(c1.state(), WsState::Connecting);

    let mut c2 = WsClient::new(SAMPLE_KEY, 1);
    assert!(matches!(
        c2.accept_handshake(
            101,
            &[
                ("Upgrade", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Accept", &valid_accept),
                ("Sec-WebSocket-Accept", "bogus"),
            ],
        ),
        Err(WsError::HandshakeFailed(_))
    ));

    let mut c3 = WsClient::new(SAMPLE_KEY, 1);
    assert!(matches!(
        c3.accept_handshake(
            101,
            &[
                ("Upgrade\r\nX-Bad", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Accept", &valid_accept),
            ],
        ),
        Err(WsError::HandshakeFailed(_))
    ));

    let mut c4 = WsClient::new("bad-key\r\n", 1);
    assert!(matches!(
        c4.accept_handshake(
            101,
            &[
                ("Upgrade", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Accept", &compute_sec_websocket_accept("bad-key\r\n")),
            ],
        ),
        Err(WsError::HandshakeFailed(_))
    ));
}

#[test]
fn rx_buffer_cap_early_masked_rejection_and_carryover_pipelining() {
    // Default rx buffer cap tracks max_message_bytes + MAX_FRAME_HEADER_BYTES.
    let c_default = make_open_client(128);
    assert_eq!(c_default.max_rx_buffer_bytes(), 128 + MAX_FRAME_HEADER_BYTES);

    // Explicit tight cap rejects oversized single frame header immediately.
    let mut c = make_open_client(DEFAULT_MAX_MESSAGE_BYTES).with_max_rx_buffer_bytes(64);
    assert_eq!(c.max_rx_buffer_bytes(), 64);
    // 100-byte binary frame header alone (len7=100 -> total 102 > 64).
    let err = c.feed_server_bytes(&[0x82, 100, 0x01, 0x02]);
    assert_eq!(err, Err(WsError::PayloadTooLarge { size: 102, max: 64 }));
    assert_eq!(c.rx_buf_len(), 0);

    // Incomplete 64-byte header drip: feeding 60 bytes ok, then header reveals 70 bytes total -> rejected.
    let mut drip = make_open_client(DEFAULT_MAX_MESSAGE_BYTES).with_max_rx_buffer_bytes(64);
    assert!(drip.feed_server_bytes(&[0x82]).unwrap().is_empty());
    assert_eq!(drip.rx_buf_len(), 1);
    assert_eq!(
        drip.feed_server_bytes(&[68]),
        Err(WsError::PayloadTooLarge { size: 70, max: 64 })
    );
    assert_eq!(drip.rx_buf_len(), 0);

    // Legitimate burst of 200 small 6-byte frames (1,200 B >> 64 B cap) passes zero-copy.
    let mut burst = Vec::new();
    for i in 0..200u32 {
        burst.extend_from_slice(
            &WsFrame::new(true, WsOpcode::Binary, i.to_le_bytes().to_vec())
                .encode()
                .unwrap(),
        );
    }
    let mut c_burst = make_open_client(DEFAULT_MAX_MESSAGE_BYTES).with_max_rx_buffer_bytes(64);
    let evs = c_burst.feed_server_bytes(&burst).unwrap();
    assert_eq!(evs.len(), 200);
    assert_eq!(c_burst.rx_buf_len(), 0);

    // Masked server frame claiming 16 MiB payload is rejected on the first 2 bytes!
    let mut c_masked = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    assert_eq!(
        c_masked.feed_server_bytes(&[0x82, 0xFE, 0xFF, 0xFF]),
        Err(WsError::UnexpectedMaskedServerFrame)
    );
    assert_eq!(c_masked.rx_buf_len(), 0);

    let mut c_masked_drip = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    assert!(c_masked_drip.feed_server_bytes(&[0x82]).unwrap().is_empty());
    assert_eq!(
        c_masked_drip.feed_server_bytes(&[0xFF]),
        Err(WsError::UnexpectedMaskedServerFrame)
    );
    assert_eq!(c_masked_drip.rx_buf_len(), 0);

    // Byte-by-byte empty frame [0x82], [0x00] completes immediately on byte 2.
    let mut c_empty = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    assert!(c_empty.feed_server_bytes(&[0x82]).unwrap().is_empty());
    assert_eq!(
        c_empty.feed_server_bytes(&[0x00]).unwrap(),
        vec![WsEvent::Binary(Vec::new())]
    );
    assert_eq!(c_empty.rx_buf_len(), 0);

    // Partial frame carryover followed by 100 pipelined frames in the next call.
    let mut stream = Vec::new();
    for i in 0..101u32 {
        stream.extend_from_slice(
            &WsFrame::new(true, WsOpcode::Binary, i.to_le_bytes().to_vec())
                .encode()
                .unwrap(),
        );
    }
    let mut c_carry = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    assert!(c_carry.feed_server_bytes(&stream[..3]).unwrap().is_empty());
    assert_eq!(c_carry.rx_buf_len(), 3);
    let evs = c_carry.feed_server_bytes(&stream[3..]).unwrap();
    assert_eq!(evs.len(), 101);
    assert_eq!(evs[0], WsEvent::Binary(0u32.to_le_bytes().to_vec()));
    assert_eq!(evs[100], WsEvent::Binary(100u32.to_le_bytes().to_vec()));
    assert_eq!(c_carry.rx_buf_len(), 0);
}

#[test]
fn ping_flood_coalesces_auto_pong_and_close_clears_pending_pong() {
    let mut c = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    let mut flood = Vec::new();
    for i in 0..5_000u32 {
        let payload = format!("p{i}").into_bytes();
        flood.extend_from_slice(
            &WsFrame::new(true, WsOpcode::Ping, payload)
                .encode()
                .unwrap(),
        );
    }

    let evs = c.feed_server_bytes(&flood).unwrap();
    assert_eq!(evs.len(), 5_000);
    assert_eq!(c.pending_outbound_len(), 1);
    assert_eq!(c.coalesced_pongs(), 4_999);

    let outbound = c.drain_outbound();
    assert_eq!(outbound.len(), 1);
    let (pong, _) = WsFrame::decode(&outbound[0], DEFAULT_MAX_MESSAGE_BYTES)
        .unwrap()
        .unwrap();
    assert_eq!(pong.opcode, WsOpcode::Pong);
    assert!(pong.mask.is_some());
    assert_eq!(pong.payload, b"p4999");
    assert!(c.drain_outbound().is_empty());

    // Ping followed immediately by Close drops stale Pong and sends only Close ack.
    let mut combo = Vec::new();
    combo.extend_from_slice(
        &WsFrame::new(true, WsOpcode::Ping, b"stale".to_vec())
            .encode()
            .unwrap(),
    );
    combo.extend_from_slice(
        &WsFrame::new(true, WsOpcode::Close, Vec::new())
            .encode()
            .unwrap(),
    );
    let evs2 = c.feed_server_bytes(&combo).unwrap();
    assert_eq!(c.state(), WsState::Closed);
    assert_eq!(
        evs2,
        vec![
            WsEvent::Ping(b"stale".to_vec()),
            WsEvent::Close {
                code: None,
                reason: String::new(),
            },
        ]
    );
    let out2 = c.drain_outbound();
    assert_eq!(out2.len(), 1);
    let (close_ack, _) = WsFrame::decode(&out2[0], DEFAULT_MAX_MESSAGE_BYTES)
        .unwrap()
        .unwrap();
    assert_eq!(close_ack.opcode, WsOpcode::Close);
    assert_eq!(close_ack.payload, CLOSE_NORMAL.to_be_bytes());
}

#[test]
fn apply_xor_mask_matches_scalar_reference_all_alignments_and_offsets() {
    let mask = [0xDE, 0xAD, 0xBE, 0xEF];
    for len in 0..=140 {
        for align in 0..16 {
            for offset in 0..8 {
                let mut backing = vec![0u8; len + align + 16];
                for (i, b) in backing[align..align + len].iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(37).wrapping_add(13);
                }
                let mut expected = backing[align..align + len].to_vec();
                scalar_mask_ref(&mut expected, mask, offset);

                apply_xor_mask_at(&mut backing[align..align + len], mask, offset);
                assert_eq!(
                    &backing[align..align + len],
                    &expected[..],
                    "mismatch for len={len} align={align} offset={offset}"
                );

                // Applying again restores original bytes.
                apply_xor_mask_at(&mut backing[align..align + len], mask, offset);
                for (i, &b) in backing[align..align + len].iter().enumerate() {
                    assert_eq!(b, (i as u8).wrapping_mul(37).wrapping_add(13));
                }
            }
        }
    }

    // Chunked masking across odd boundaries matches one-shot apply_xor_mask.
    let mut full = (0..1031u32).map(|i| (i * 29 + 7) as u8).collect::<Vec<_>>();
    let mut chunked = full.clone();
    apply_xor_mask(&mut full, mask);
    let mut pos = 0usize;
    let cuts = [1, 2, 3, 5, 7, 8, 13, 17, 64, 129, 255];
    for &step in cuts.iter().cycle() {
        if pos >= chunked.len() {
            break;
        }
        let end = (pos + step).min(chunked.len());
        apply_xor_mask_at(&mut chunked[pos..end], mask, pos);
        pos = end;
    }
    assert_eq!(chunked, full);

    // Zero mask is a no-op.
    let mut untouched = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9];
    apply_xor_mask(&mut untouched, [0, 0, 0, 0]);
    assert_eq!(untouched, vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9]);

    // Large unaligned buffer matches scalar reference.
    let mut big = vec![0u8; 128 * 1024 + 19];
    for (i, b) in big[3..].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(11).wrapping_add(3);
    }
    let mut big_ref = big[3..].to_vec();
    scalar_mask_ref(&mut big_ref, mask, 0);
    apply_xor_mask(&mut big[3..], mask);
    assert_eq!(&big[3..], &big_ref[..]);
}

#[test]
fn rfc6455_framing_edge_cases_are_enforced() {
    // RSV1, RSV2, RSV3, and combined RSV bits rejected.
    for (rsv_bits, expected) in [(0x40, 0x04), (0x20, 0x02), (0x10, 0x01), (0x70, 0x07)] {
        assert_eq!(
            WsFrame::decode(&[0x81 | rsv_bits, 0x00], DEFAULT_MAX_MESSAGE_BYTES),
            Err(WsError::ReservedBitsSet(expected))
        );
        let mut f = WsFrame::new(true, WsOpcode::Text, Vec::new());
        f.rsv = expected;
        assert_eq!(f.encode(), Err(WsError::ReservedBitsSet(expected)));
    }

    // Fragmented control frames rejected.
    for op in [0x08u8, 0x09, 0x0A] {
        assert_eq!(
            WsFrame::decode(&[op, 0x00], DEFAULT_MAX_MESSAGE_BYTES),
            Err(WsError::FragmentedControlFrame)
        );
    }

    // Reserved opcodes rejected.
    for op in (0x03u8..=0x07).chain(0x0Bu8..=0x0F) {
        assert_eq!(
            WsFrame::decode(&[0x80 | op, 0x00], DEFAULT_MAX_MESSAGE_BYTES),
            Err(WsError::InvalidOpcode(op))
        );
    }

    // Control frames > 125 rejected (16-bit and 64-bit extended length).
    for op in [0x88u8, 0x89, 0x8A] {
        assert_eq!(
            WsFrame::decode(&[op, 126, 0x00, 126], DEFAULT_MAX_MESSAGE_BYTES),
            Err(WsError::ControlFrameTooLarge(126))
        );
        assert_eq!(
            WsFrame::decode(
                &[op, 127, 0, 0, 0, 0, 0, 1, 0, 0],
                DEFAULT_MAX_MESSAGE_BYTES
            ),
            Err(WsError::ControlFrameTooLarge(65536))
        );
    }
    let mut c = make_open_client(DEFAULT_MAX_MESSAGE_BYTES);
    assert_eq!(
        c.send_ping(&[0u8; 126]),
        Err(WsError::ControlFrameTooLarge(126))
    );
    assert_eq!(
        c.send_pong(&[0u8; 126]),
        Err(WsError::ControlFrameTooLarge(126))
    );
    assert_eq!(
        c.initiate_close(CLOSE_NORMAL, &"x".repeat(124)),
        Err(WsError::ControlFrameTooLarge(126))
    );

    // 64-bit length MSB set rejected.
    assert!(matches!(
        WsFrame::decode(
            &[0x82, 127, 0x80, 0, 0, 0, 0, 0, 0, 0],
            DEFAULT_MAX_MESSAGE_BYTES
        ),
        Err(WsError::MalformedFrame(_))
    ));
    assert!(matches!(
        WsFrame::decode(
            &[0x82, 127, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            DEFAULT_MAX_MESSAGE_BYTES
        ),
        Err(WsError::MalformedFrame(_))
    ));

    // Non-minimal extended lengths rejected.
    assert_eq!(
        WsFrame::decode(&[0x82, 126, 0x00, 0x00], DEFAULT_MAX_MESSAGE_BYTES),
        Err(WsError::NonMinimalLength)
    );
    assert_eq!(
        WsFrame::decode(&[0x82, 126, 0x00, 125], DEFAULT_MAX_MESSAGE_BYTES),
        Err(WsError::NonMinimalLength)
    );
    assert_eq!(
        WsFrame::decode(
            &[0x82, 127, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF],
            DEFAULT_MAX_MESSAGE_BYTES
        ),
        Err(WsError::NonMinimalLength)
    );

    // Fragmented message exceeding max_message_bytes rejected.
    let mut c_frag = make_open_client(10);
    let f1 = WsFrame::new(false, WsOpcode::Binary, vec![1u8; 6])
        .encode()
        .unwrap();
    let f2 = WsFrame::new(true, WsOpcode::Continuation, vec![2u8; 5])
        .encode()
        .unwrap();
    assert!(c_frag.feed_server_bytes(&f1).unwrap().is_empty());
    assert_eq!(
        c_frag.feed_server_bytes(&f2),
        Err(WsError::PayloadTooLarge { size: 11, max: 10 })
    );

    // Interleaved data frame inside fragmented message rejected.
    let mut c_inter = make_open_client(64);
    let t1 = WsFrame::new(false, WsOpcode::Text, b"abc".to_vec())
        .encode()
        .unwrap();
    let t_bad = WsFrame::new(true, WsOpcode::Text, b"xyz".to_vec())
        .encode()
        .unwrap();
    assert!(c_inter.feed_server_bytes(&t1).unwrap().is_empty());
    assert_eq!(
        c_inter.feed_server_bytes(&t_bad),
        Err(WsError::ExpectedContinuation)
    );

    // Close frame with 1-byte payload, invalid code, and invalid UTF-8 reason rejected.
    let one_byte_close = WsFrame::new(true, WsOpcode::Close, vec![0x03])
        .encode()
        .unwrap();
    assert_eq!(
        make_open_client(64).feed_server_bytes(&one_byte_close),
        Err(WsError::InvalidClosePayload)
    );
    for bad_code in [1004u16, 1005, 1006, 1015] {
        let bad_close = WsFrame::new(true, WsOpcode::Close, bad_code.to_be_bytes().to_vec())
            .encode()
            .unwrap();
        assert_eq!(
            make_open_client(64).feed_server_bytes(&bad_close),
            Err(WsError::InvalidCloseCode(bad_code))
        );
    }
    let mut bad_reason = CLOSE_NORMAL.to_be_bytes().to_vec();
    bad_reason.extend_from_slice(&[0xC0, 0xAF]);
    let bad_close_utf8 = WsFrame::new(true, WsOpcode::Close, bad_reason)
        .encode()
        .unwrap();
    assert_eq!(
        make_open_client(64).feed_server_bytes(&bad_close_utf8),
        Err(WsError::InvalidUtf8)
    );
}
