// SPDX-License-Identifier: GPL-3.0-only

use sex_sxp9::{
    crc32_ieee, decode_frame, decode_infer_payload, encode_frame, encode_infer_payload,
    push_opt_str, push_str, push_str_list, try_encode_frame, InferPayload, Reader, WireError,
    MAX_SXP9_FRAME_BYTES, MAX_SXP9_PAYLOAD_BYTES, OP_EPOCH_STATUS, OP_FLIP, OP_INFER,
    OP_REPLY_EPOCHS, OP_REPLY_ERR, OP_REPLY_FLIPPED, OP_REPLY_OK, OP_REPLY_ROLLED_BACK,
    OP_REPLY_STATUS, OP_ROLLBACK, SXP9_CHANNEL_SOMA, SXP9_HEADER_LEN, SXP9_INFER_FLAG_RAW_TEXT,
    SXP9_MAGIC, SXP9_MIN_FRAME_LEN, SXP9_VERSION,
};

fn resign(mut body: Vec<u8>) -> Vec<u8> {
    let crc = crc32_ieee(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    body
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            for (dst, src) in chunk.iter_mut().zip(v.iter()) {
                *dst = *src;
            }
        }
    }
}

#[test]
fn constants_and_opcodes_match_spindle_wire_spec() {
    assert_eq!(SXP9_MAGIC, *b"SXP9");
    assert_eq!(SXP9_VERSION, 1);
    assert_eq!(SXP9_CHANNEL_SOMA, 0x534D);
    assert_eq!(SXP9_HEADER_LEN, 17);
    assert_eq!(SXP9_MIN_FRAME_LEN, 21);
    assert_eq!(MAX_SXP9_PAYLOAD_BYTES, 8 * 1024 * 1024);
    assert_eq!(
        MAX_SXP9_FRAME_BYTES,
        SXP9_MIN_FRAME_LEN + MAX_SXP9_PAYLOAD_BYTES
    );
    assert_eq!(SXP9_INFER_FLAG_RAW_TEXT, 0x01);

    assert_eq!(OP_EPOCH_STATUS, 0x01);
    assert_eq!(OP_FLIP, 0x02);
    assert_eq!(OP_ROLLBACK, 0x03);
    assert_eq!(OP_INFER, 0x04);

    assert_eq!(OP_REPLY_STATUS, 0x81);
    assert_eq!(OP_REPLY_EPOCHS, 0x82);
    assert_eq!(OP_REPLY_FLIPPED, 0x83);
    assert_eq!(OP_REPLY_ROLLED_BACK, 0x84);
    assert_eq!(OP_REPLY_OK, 0x85);
    assert_eq!(OP_REPLY_ERR, 0xFF);
}

#[test]
fn crc32_ieee_matches_standard_and_reference_poly() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(&[0x00]), 0xD202_EF8D);
    assert_eq!(crc32_ieee(&[0xFF; 4]), 0xFFFF_FFFF);

    // Independent reference IEEE 802.3 CRC-32 (0xEDB88320).
    let ref_crc = |data: &[u8]| {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    };

    for msg in [
        &b"SXP9"[..],
        &b"servers/soma"[..],
        &b"sxp9://localhost/servers/soma"[..],
        &[0x00, 0x01, 0x53, 0x4D, 0xFF, 0xFE, 0xFD],
    ] {
        assert_eq!(crc32_ieee(msg), ref_crc(msg));
    }
}

#[test]
fn roundtrip_vectors_all_opcodes_and_header_layout() {
    let cases: &[(u64, u8, &[u8])] = &[
        (0, OP_EPOCH_STATUS, &[0u8]),
        (1, OP_EPOCH_STATUS, &[1u8]),
        (42, OP_FLIP, &0x0102_0304_0506_0708u64.to_le_bytes()),
        (u64::MAX, OP_ROLLBACK, &[]),
        (7, OP_INFER, b"prompt-bytes"),
        (8, OP_REPLY_STATUS, b"status"),
        (9, OP_REPLY_EPOCHS, b"epochs"),
        (10, OP_REPLY_FLIPPED, b"flipped"),
        (11, OP_REPLY_ROLLED_BACK, b"rolled-back"),
        (12, OP_REPLY_OK, b"answer"),
        (13, OP_REPLY_ERR, b"\x0b\x00\x03\x00\x00\x00err"),
    ];

    for &(req_id, op, payload) in cases {
        let frame = encode_frame(req_id, op, payload);
        assert_eq!(Ok(frame.clone()), try_encode_frame(req_id, op, payload));
        assert_eq!(frame.len(), SXP9_MIN_FRAME_LEN + payload.len());
        assert_eq!(&frame[0..4], b"SXP9");
        assert_eq!(&frame[4..6], &[0x01, 0x00]);
        assert_eq!(&frame[6..8], &[0x4D, 0x53]); // 0x534D LE
        assert_eq!(&frame[8..16], &req_id.to_le_bytes());
        assert_eq!(frame[16], op);
        assert_eq!(&frame[17..17 + payload.len()], payload);
        let expected_crc = crc32_ieee(&frame[..frame.len() - 4]);
        assert_eq!(&frame[frame.len() - 4..], &expected_crc.to_le_bytes());

        let decoded = decode_frame(&frame).expect("valid frame");
        assert_eq!(decoded.request_id, req_id);
        assert_eq!(decoded.opcode, op);
        assert_eq!(decoded.payload, payload);
    }
}

#[test]
fn golden_spindle_wire_parity_vector() {
    // Manually assembled matching crates/spindle-shell/src/soma_ops.rs
    // and servers/soma/src/spindle_bridge.rs (PR #2063).
    let mut body = Vec::new();
    body.extend_from_slice(b"SXP9");
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&0x534Du16.to_le_bytes());
    body.extend_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
    body.push(0x04); // OP_INFER
    push_str(&mut body, "servers/soma");
    push_str(&mut body, "sxp9://localhost/servers/soma");
    push_str(&mut body, "hello soma");
    push_opt_str(&mut body, Some("rust-nostd"));
    body.extend_from_slice(&128u32.to_le_bytes());
    body.push(SXP9_INFER_FLAG_RAW_TEXT);
    let wire = resign(body);

    let frame = decode_frame(&wire).expect("parity frame decodes");
    assert_eq!(frame.request_id, 0x1234_5678_9ABC_DEF0);
    assert_eq!(frame.opcode, OP_INFER);

    let mut r = Reader::new(frame.payload);
    assert_eq!(r.read_str().unwrap(), "servers/soma");
    assert_eq!(r.read_str().unwrap(), "sxp9://localhost/servers/soma");
    let infer = decode_infer_payload(r.remaining()).expect("infer payload decodes");
    assert_eq!(
        infer,
        InferPayload {
            prompt: String::from("hello soma"),
            craft_id: Some(String::from("rust-nostd")),
            max_tokens: 128,
            raw_text: true,
        }
    );
}

#[test]
fn infer_payload_raw_text_flag_and_compat() {
    let legacy = encode_infer_payload("SYS_ENDPOINT", Some("rust-nostd"), 64, false);
    let raw = encode_infer_payload("SYS_ENDPOINT", Some("rust-nostd"), 64, true);
    assert_eq!(raw.len(), legacy.len() + 1);
    assert_eq!(raw.last().copied(), Some(SXP9_INFER_FLAG_RAW_TEXT));

    let dec_legacy = decode_infer_payload(&legacy).expect("decode legacy");
    assert!(!dec_legacy.raw_text);
    assert_eq!(dec_legacy.prompt, "SYS_ENDPOINT");
    assert_eq!(dec_legacy.craft_id.as_deref(), Some("rust-nostd"));
    assert_eq!(dec_legacy.max_tokens, 64);

    let dec_raw = decode_infer_payload(&raw).expect("decode raw");
    assert!(dec_raw.raw_text);
    assert_eq!(dec_raw.prompt, "SYS_ENDPOINT");
    assert_eq!(dec_raw.craft_id.as_deref(), Some("rust-nostd"));
    assert_eq!(dec_raw.max_tokens, 64);

    // Explicit 0x00 trailing flag byte decodes as raw_text = false.
    let mut zero_flag = legacy.clone();
    zero_flag.push(0x00);
    assert_eq!(decode_infer_payload(&zero_flag), Ok(dec_legacy));

    // None craft_id with raw_text = true.
    let none_craft = encode_infer_payload("", None, 0, true);
    let dec_none = decode_infer_payload(&none_craft).expect("decode none craft");
    assert_eq!(
        dec_none,
        InferPayload {
            prompt: String::new(),
            craft_id: None,
            max_tokens: 0,
            raw_text: true,
        }
    );

    // Reject unknown flag bits.
    for bad in [0x02u8, 0x03, 0x04, 0x10, 0x80, 0xFE, 0xFF] {
        let mut buf = legacy.clone();
        buf.push(bad);
        assert_eq!(decode_infer_payload(&buf), Err(WireError::InvalidFlags(bad)));
    }

    // Reject 2+ trailing bytes.
    let mut extra = raw;
    extra.push(0x00);
    assert_eq!(decode_infer_payload(&extra), Err(WireError::TrailingBytes));

    // Reject truncated and invalid UTF-8 payloads.
    assert_eq!(
        decode_infer_payload(&legacy[..legacy.len() - 1]),
        Err(WireError::TruncatedPayload)
    );
    let mut bad_utf8 = Vec::new();
    bad_utf8.extend_from_slice(&2u32.to_le_bytes());
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
    assert_eq!(decode_infer_payload(&bad_utf8), Err(WireError::InvalidUtf8));
}

#[test]
fn single_bit_crc_flip_detection_every_bit() {
    let frame = encode_frame(0xCAFE_BABE_DEAD_BEEF, OP_INFER, b"sexos-soma-sxp9");
    for byte_idx in 0..frame.len() {
        for bit in 0..8u8 {
            let mut corrupted = frame.clone();
            corrupted[byte_idx] ^= 1u8 << bit;
            assert!(
                matches!(
                    decode_frame(&corrupted),
                    Err(WireError::ChecksumMismatch { .. })
                ),
                "expected ChecksumMismatch at byte {byte_idx} bit {bit}"
            );
        }
    }
}

#[test]
fn truncation_rejected_for_every_prefix_length() {
    let frame = encode_frame(99, OP_REPLY_OK, b"truncated-check");
    for len in 0..SXP9_MIN_FRAME_LEN {
        assert_eq!(decode_frame(&frame[..len]), Err(WireError::TooShort));
    }
    for len in SXP9_MIN_FRAME_LEN..frame.len() {
        assert!(matches!(
            decode_frame(&frame[..len]),
            Err(WireError::ChecksumMismatch { .. })
        ));
    }
}

#[test]
fn trailing_garbage_rejected() {
    let frame = encode_frame(77, OP_ROLLBACK, &[]);
    for extra in [1usize, 4, 16] {
        let mut extended = frame.clone();
        extended.resize(extended.len() + extra, 0xA5);
        assert!(matches!(
            decode_frame(&extended),
            Err(WireError::ChecksumMismatch { .. })
        ));
    }

    let mut r = Reader::new(b"\x01\x02");
    assert_eq!(r.read_u8(), Ok(0x01));
    assert_eq!(r.finish(), Err(WireError::TrailingBytes));
}

#[test]
fn wrong_magic_version_and_channel_rejected() {
    let base_frame = encode_frame(123, OP_EPOCH_STATUS, &[1]);
    let base_body = &base_frame[..base_frame.len() - 4];

    for bad_magic in [*b"SXP8", *b"XP9S", *b"\0\0\0\0", *b"sxp9"] {
        let mut body = base_body.to_vec();
        body[0..4].copy_from_slice(&bad_magic);
        assert_eq!(decode_frame(&resign(body)), Err(WireError::InvalidMagic));
    }

    for bad_ver in [0u16, 2, 0x00FF, u16::MAX] {
        let mut body = base_body.to_vec();
        body[4..6].copy_from_slice(&bad_ver.to_le_bytes());
        assert_eq!(
            decode_frame(&resign(body)),
            Err(WireError::UnsupportedVersion(bad_ver))
        );
    }

    for bad_ch in [0x0000u16, 0x5358, 0x4D53, 0xFFFF] {
        let mut body = base_body.to_vec();
        body[6..8].copy_from_slice(&bad_ch.to_le_bytes());
        assert_eq!(
            decode_frame(&resign(body)),
            Err(WireError::UnexpectedChannel(bad_ch))
        );
    }
}

#[test]
fn oversized_payload_rejected_before_allocation() {
    let oversized_len = MAX_SXP9_PAYLOAD_BYTES + 1;
    let oversized_payload = vec![0x42u8; oversized_len];

    assert_eq!(
        try_encode_frame(1, OP_INFER, &oversized_payload),
        Err(WireError::PayloadTooLarge {
            len: oversized_len,
            max: MAX_SXP9_PAYLOAD_BYTES,
        })
    );
    assert!(encode_frame(1, OP_INFER, &oversized_payload).is_empty());
    assert_eq!(
        decode_infer_payload(&oversized_payload),
        Err(WireError::PayloadTooLarge {
            len: oversized_len,
            max: MAX_SXP9_PAYLOAD_BYTES,
        })
    );

    // Oversized wire frame rejected before CRC scan / allocation.
    let mut oversized_frame = Vec::with_capacity(SXP9_MIN_FRAME_LEN + oversized_len);
    oversized_frame.extend_from_slice(&SXP9_MAGIC);
    oversized_frame.extend_from_slice(&SXP9_VERSION.to_le_bytes());
    oversized_frame.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    oversized_frame.extend_from_slice(&1u64.to_le_bytes());
    oversized_frame.push(OP_INFER);
    oversized_frame.extend_from_slice(&oversized_payload);
    oversized_frame.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        decode_frame(&oversized_frame),
        Err(WireError::PayloadTooLarge {
            len: oversized_len,
            max: MAX_SXP9_PAYLOAD_BYTES,
        })
    );
    drop(oversized_frame);
    drop(oversized_payload);

    // Reader rejects huge length prefixes without allocating.
    let huge_u32 = u32::MAX.to_le_bytes();
    let mut r_huge = Reader::new(&huge_u32);
    assert_eq!(
        r_huge.read_str(),
        Err(WireError::PayloadTooLarge {
            len: u32::MAX as usize,
            max: MAX_SXP9_PAYLOAD_BYTES,
        })
    );

    let just_over = ((MAX_SXP9_PAYLOAD_BYTES + 1) as u32).to_le_bytes();
    let mut r_over = Reader::new(&just_over);
    assert_eq!(
        r_over.read_str(),
        Err(WireError::PayloadTooLarge {
            len: MAX_SXP9_PAYLOAD_BYTES + 1,
            max: MAX_SXP9_PAYLOAD_BYTES,
        })
    );

    let huge_list_count = u16::MAX.to_le_bytes();
    let mut r_list = Reader::new(&huge_list_count);
    assert_eq!(r_list.read_str_list(), Err(WireError::TruncatedPayload));
}

#[test]
fn reader_helpers_and_error_display_roundtrip() {
    let mut buf = Vec::new();
    push_str(&mut buf, "soma");
    push_opt_str(&mut buf, None);
    push_opt_str(&mut buf, Some("craft-1"));
    push_str_list(&mut buf, &[String::from("a"), String::from("b")]);
    buf.push(1);
    buf.extend_from_slice(&0x1234u16.to_le_bytes());
    buf.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());

    let mut r = Reader::new(&buf);
    assert_eq!(r.read_str(), Ok(String::from("soma")));
    assert_eq!(r.read_opt_str(), Ok(None));
    assert_eq!(r.read_opt_str(), Ok(Some(String::from("craft-1"))));
    assert_eq!(
        r.read_str_list(),
        Ok(vec![String::from("a"), String::from("b")])
    );
    assert_eq!(r.read_bool(), Ok(true));
    assert_eq!(r.read_u16(), Ok(0x1234));
    assert_eq!(r.read_u32(), Ok(0xDEAD_BEEF));
    assert_eq!(r.read_u64(), Ok(0x0102_0304_0506_0708));
    assert_eq!(r.finish(), Ok(()));

    for err in [
        WireError::TooShort,
        WireError::PayloadTooLarge { len: 9, max: 8 },
        WireError::InvalidMagic,
        WireError::UnsupportedVersion(2),
        WireError::UnexpectedChannel(0x5358),
        WireError::ChecksumMismatch {
            expected: 1,
            actual: 2,
        },
        WireError::UnknownOpcode(0x99),
        WireError::InvalidFlags(0xFE),
        WireError::TruncatedPayload,
        WireError::TrailingBytes,
        WireError::InvalidUtf8,
    ] {
        assert!(!format!("{err}").is_empty());
    }
}

#[test]
fn deterministic_fuzz_1000_buffers() {
    let mut rng = XorShift64::new(0x5358_5039_CAFE_BABE);
    let seed_frame = encode_frame(
        0x1122_3344_5566_7788,
        OP_INFER,
        &encode_infer_payload("fuzz prompt", Some("craft-fuzz"), 32, true),
    );

    let mut valid_roundtrips = 0usize;
    for i in 0..1_000usize {
        let buf = match i % 4 {
            // Pure random bytes across lengths 0..512.
            0 => {
                let len = rng.next_usize(512);
                let mut b = vec![0u8; len];
                rng.fill_bytes(&mut b);
                b
            }
            // Mutated valid frame (bit flips, truncations, appends).
            1 => {
                let mut b = seed_frame.clone();
                let flips = 1 + rng.next_usize(4);
                for _ in 0..flips {
                    let idx = rng.next_usize(b.len());
                    b[idx] ^= (rng.next_u64() as u8) | 1;
                }
                if rng.next_usize(3) == 0 {
                    let new_len = rng.next_usize(b.len());
                    b.truncate(new_len);
                } else if rng.next_usize(3) == 1 {
                    let extra = 1 + rng.next_usize(16);
                    let start = b.len();
                    b.resize(start + extra, 0);
                    rng.fill_bytes(&mut b[start..]);
                }
                b
            }
            // Re-signed valid envelope with random header fields and payload.
            2 => {
                let payload_len = rng.next_usize(96);
                let mut body = Vec::with_capacity(SXP9_HEADER_LEN + payload_len);
                if rng.next_usize(2) == 0 {
                    body.extend_from_slice(&SXP9_MAGIC);
                } else {
                    let mut m = [0u8; 4];
                    rng.fill_bytes(&mut m);
                    body.extend_from_slice(&m);
                }
                let ver = if rng.next_usize(2) == 0 {
                    SXP9_VERSION
                } else {
                    rng.next_u64() as u16
                };
                let ch = if rng.next_usize(2) == 0 {
                    SXP9_CHANNEL_SOMA
                } else {
                    rng.next_u64() as u16
                };
                body.extend_from_slice(&ver.to_le_bytes());
                body.extend_from_slice(&ch.to_le_bytes());
                body.extend_from_slice(&rng.next_u64().to_le_bytes());
                body.push(rng.next_u64() as u8);
                let mut payload = vec![0u8; payload_len];
                rng.fill_bytes(&mut payload);
                body.extend_from_slice(&payload);
                resign(body)
            }
            // Valid frame carrying arbitrary INFER payload + optional trailing garbage.
            _ => {
                let payload_len = rng.next_usize(64);
                let mut payload = vec![0u8; payload_len];
                rng.fill_bytes(&mut payload);
                encode_frame(i as u64, OP_INFER, &payload)
            }
        };

        if let Ok(decoded) = decode_frame(&buf) {
            valid_roundtrips += 1;
            let reencoded = try_encode_frame(decoded.request_id, decoded.opcode, decoded.payload)
                .expect("decoded frame must re-encode within bounds");
            assert_eq!(reencoded, buf);
            let _ = decode_infer_payload(decoded.payload);
            let mut r = Reader::new(decoded.payload);
            let _ = r.read_str();
            let _ = r.read_opt_str();
            let _ = r.read_str_list();
            let _ = r.read_u64();
            let _ = r.finish();
        }
        let _ = decode_infer_payload(&buf);
    }

    assert!(valid_roundtrips >= 250, "expected >=250 valid fuzz frames");
}
