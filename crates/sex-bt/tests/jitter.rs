// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests for `sex_bt::jitter`: RFC 3550 sequence wraparound, RTP v2 header parsing,
//! fixed-capacity zero-allocation jitter buffering, reordering, PLC, drops, and resync.

use sex_bt::jitter::{
    seq_delta, JitterError, JitterStats, PopOutcome, PushOutcome, RtpError, RtpHeader,
    RtpJitterBuffer, RTP_HEADER_MIN_LEN, RTP_VERSION,
};

#[test]
fn seq_delta_handles_wraparound_and_half_space() {
    assert_eq!(seq_delta(0, 0), 0);
    assert_eq!(seq_delta(0x0000, 0xFFFF), 1);
    assert_eq!(seq_delta(0xFFFF, 0x0000), -1);
    assert_eq!(seq_delta(0x0004, 0xFFFC), 8);
    assert_eq!(seq_delta(0xFFFC, 0x0004), -8);
    assert_eq!(seq_delta(0x7FFF, 0x0000), i16::MAX);
    assert_eq!(seq_delta(0x8000, 0x0000), i16::MIN);
}

#[test]
fn rtp_header_round_trip_minimal_and_marker() {
    let hdr = RtpHeader::new(96, 0x1234, 0xDEAD_BEEF, 0xCAFE_BABE)
        .unwrap()
        .with_marker(true);
    let wire = hdr.to_be_bytes();
    assert_eq!(wire.len(), RTP_HEADER_MIN_LEN);
    assert_eq!(wire[0], 0x80);
    assert_eq!(wire[1], 0x80 | 96);

    let parsed = RtpHeader::from_be_bytes(&wire).unwrap();
    assert_eq!(parsed, hdr);
    assert_eq!(parsed.version(), RTP_VERSION);
    assert!(!parsed.padding());
    assert!(!parsed.extension());
    assert_eq!(parsed.csrc_count(), 0);
    assert!(parsed.marker());
    assert_eq!(parsed.payload_type(), 96);
    assert_eq!(parsed.seq(), 0x1234);
    assert_eq!(parsed.timestamp(), 0xDEAD_BEEF);
    assert_eq!(parsed.ssrc(), 0xCAFE_BABE);
    assert_eq!(parsed.header_len(), 12);

    let (pkt_hdr, payload) = RtpHeader::parse_packet(&wire).unwrap();
    assert_eq!(pkt_hdr, hdr);
    assert!(payload.is_empty());
}

#[test]
fn rtp_header_parses_csrc_and_extension_bounds() {
    let mut pkt = vec![
        0x92, // V=2, P=0, X=1, CC=2
        96,   // M=0, PT=96
        0x00, 0x2A, // seq=42
        0x00, 0x00, 0x03, 0xE8, // ts=1000
        0x11, 0x22, 0x33, 0x44, // ssrc
        // 2 CSRCs (8 bytes)
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        // Extension header: profile=0xBEDE, length=2 words (8 bytes)
        0xBE, 0xDE, 0x00, 0x02,
        // Extension body (8 bytes)
        0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x10, 0x20,
    ];
    pkt.extend_from_slice(&[0x55, 0x66, 0x77]);

    let (hdr, payload) = RtpHeader::parse_packet(&pkt).unwrap();
    assert_eq!(hdr.csrc_count(), 2);
    assert!(hdr.extension());
    assert_eq!(hdr.seq(), 42);
    assert_eq!(hdr.timestamp(), 1000);
    assert_eq!(hdr.ssrc(), 0x1122_3344);
    assert_eq!(hdr.header_len(), 32);
    assert_eq!(payload, &[0x55, 0x66, 0x77]);
}

#[test]
fn rtp_header_strips_valid_padding() {
    let mut pkt = RtpHeader::new(96, 7, 480, 1).unwrap().to_be_bytes().to_vec();
    pkt[0] |= 0x20; // P=1
    pkt.extend_from_slice(&[0xAA, 0xBB, 0x00, 0x00, 0x03]); // 2 payload bytes + 3 padding bytes

    let (hdr, payload) = RtpHeader::parse_packet(&pkt).unwrap();
    assert!(hdr.padding());
    assert_eq!(payload, &[0xAA, 0xBB]);
}

#[test]
fn rtp_header_rejects_truncated_and_wrong_version() {
    assert_eq!(RtpHeader::from_be_bytes(&[]), Err(RtpError::Truncated));
    assert_eq!(
        RtpHeader::from_be_bytes(&[0x80; 11]),
        Err(RtpError::Truncated)
    );

    for bad_ver in [0u8, 1, 3] {
        let mut hdr = [0u8; 12];
        hdr[0] = bad_ver << 6;
        assert_eq!(
            RtpHeader::from_be_bytes(&hdr),
            Err(RtpError::UnsupportedVersion(bad_ver))
        );
    }

    assert_eq!(
        RtpHeader::new(128, 0, 0, 0),
        Err(RtpError::InvalidPayloadType(128))
    );
}

#[test]
fn rtp_header_rejects_malformed_csrc_extension_and_padding() {
    // CC=2 claims 20 bytes, only 16 available.
    let mut short_csrc = [0u8; 16];
    short_csrc[0] = 0x82;
    assert_eq!(
        RtpHeader::from_be_bytes(&short_csrc),
        Err(RtpError::InvalidCsrcBounds)
    );

    // X=1 with missing 4-byte extension header.
    let mut no_ext_hdr = [0u8; 14];
    no_ext_hdr[0] = 0x90;
    assert_eq!(
        RtpHeader::from_be_bytes(&no_ext_hdr),
        Err(RtpError::InvalidExtensionBounds)
    );

    // X=1 with ext_words = u16::MAX (overflow check).
    let mut overflow_ext = [0u8; 16];
    overflow_ext[0] = 0x90;
    overflow_ext[14] = 0xFF;
    overflow_ext[15] = 0xFF;
    assert_eq!(
        RtpHeader::from_be_bytes(&overflow_ext),
        Err(RtpError::InvalidExtensionBounds)
    );

    // P=1 with no bytes after header.
    let mut no_pad_byte = [0u8; 12];
    no_pad_byte[0] = 0xA0;
    assert_eq!(
        RtpHeader::from_be_bytes(&no_pad_byte),
        Err(RtpError::InvalidPadding)
    );

    // P=1 with pad_len = 0.
    let mut zero_pad = [0u8; 14];
    zero_pad[0] = 0xA0;
    zero_pad[13] = 0;
    assert_eq!(
        RtpHeader::from_be_bytes(&zero_pad),
        Err(RtpError::InvalidPadding)
    );

    // P=1 with pad_len exceeding payload length.
    let mut over_pad = [0u8; 14];
    over_pad[0] = 0xA0;
    over_pad[13] = 3;
    assert_eq!(
        RtpHeader::from_be_bytes(&over_pad),
        Err(RtpError::InvalidPadding)
    );
}

#[test]
fn rtp_header_arbitrary_bytes_never_panic() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut buf = [0u8; 64];
    for len in 0..=64 {
        for _ in 0..32 {
            for b in &mut buf[..len] {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *b = (seed & 0xFF) as u8;
            }
            let _ = RtpHeader::from_be_bytes(&buf[..len]);
            let _ = RtpHeader::parse_packet(&buf[..len]);
        }
    }
}

#[test]
fn try_new_rejects_invalid_capacities_and_target_depth() {
    assert!(matches!(
        RtpJitterBuffer::<0, 64>::try_new(0),
        Err(JitterError::InvalidCapacity(0))
    ));
    assert!(matches!(
        RtpJitterBuffer::<1, 64>::try_new(1),
        Err(JitterError::InvalidCapacity(1))
    ));
    assert!(matches!(
        RtpJitterBuffer::<3, 64>::try_new(1),
        Err(JitterError::InvalidCapacity(3))
    ));
    assert!(matches!(
        RtpJitterBuffer::<6, 64>::try_new(2),
        Err(JitterError::InvalidCapacity(6))
    ));
    assert!(matches!(
        RtpJitterBuffer::<32768, 8>::try_new(2),
        Err(JitterError::InvalidCapacity(32768))
    ));
    assert!(matches!(
        RtpJitterBuffer::<8, 64>::try_new(9),
        Err(JitterError::InvalidTargetDepth {
            target_depth: 9,
            capacity: 8
        })
    ));

    let jb = RtpJitterBuffer::<8, 64>::try_new(3).unwrap();
    assert_eq!(jb.capacity(), 8);
    assert_eq!(jb.target_depth(), 3);
    assert_eq!(jb.len(), 0);
    assert!(jb.is_empty());
    assert_eq!(jb.next_seq(), None);

    const CONST_JB: RtpJitterBuffer<4, 16> = RtpJitterBuffer::new(2);
    assert_eq!(CONST_JB.capacity(), 4);
    assert_eq!(CONST_JB.target_depth(), 2);
}

#[test]
fn buffering_until_target_depth_then_in_order_playout() {
    let mut jb = RtpJitterBuffer::<8, 32>::new(3);
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);

    assert_eq!(jb.push(10, 1000, b"f10"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);

    assert_eq!(jb.push(11, 1128, b"f11"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);

    assert_eq!(jb.push(12, 1256, b"f12"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.next_seq(), Some(10));

    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 10,
            timestamp: 1000,
            data: b"f10"
        }
    );
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 11,
            timestamp: 1128,
            data: b"f11"
        }
    );
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 12,
            timestamp: 1256,
            data: b"f12"
        }
    );
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(
        jb.stats(),
        JitterStats {
            received: 3,
            played: 3,
            reordered: 0,
            duplicates: 0,
            late_dropped: 0,
            plc_concealed: 0,
            resyncs: 0,
            buffered: 0,
        }
    );
}

#[test]
fn u16_max_to_zero_wraparound_in_order_and_reordered() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(3);
    // Out-of-order burst straddling u16::MAX -> 0
    assert_eq!(jb.push(0xFFFD, 10, b"fd"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0xFFFF, 30, b"ff"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0xFFFE, 20, b"fe"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(0x0002, 60, b"02"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0x0000, 40, b"00"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(0x0001, 50, b"01"), Ok(PushOutcome::Reordered));

    let expected = [
        (0xFFFDu16, 10u32, &b"fd"[..]),
        (0xFFFE, 20, b"fe"),
        (0xFFFF, 30, b"ff"),
        (0x0000, 40, b"00"),
        (0x0001, 50, b"01"),
        (0x0002, 60, b"02"),
    ];
    for (seq, ts, payload) in expected {
        assert_eq!(
            jb.pop_next(),
            PopOutcome::Frame {
                seq,
                timestamp: ts,
                data: payload
            }
        );
    }
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(jb.stats().reordered, 3);
    assert_eq!(jb.stats().played, 6);
}

#[test]
fn out_of_order_reverse_burst_at_startup() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(4);
    assert_eq!(jb.push(3, 300, b"3"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(2, 200, b"2"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(1, 100, b"1"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(0, 0, b"0"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.next_seq(), Some(0));

    for i in 0u16..4 {
        let b = [b'0' + i as u8];
        assert_eq!(
            jb.pop_next(),
            PopOutcome::Frame {
                seq: i,
                timestamp: (i as u32) * 100,
                data: &b
            }
        );
    }
    assert_eq!(jb.stats().reordered, 3);
}

#[test]
fn out_of_order_burst_mid_stream() {
    let mut jb = RtpJitterBuffer::<16, 16>::new(2);
    assert_eq!(jb.push(98, 98, b"98"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(99, 99, b"99"), Ok(PushOutcome::InOrder));
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 98, .. }));

    // Push burst [103, 101, 104, 100, 102]
    assert_eq!(jb.push(103, 103, b"103"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(101, 101, b"101"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(104, 104, b"104"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(100, 100, b"100"), Ok(PushOutcome::Reordered));
    assert_eq!(jb.push(102, 102, b"102"), Ok(PushOutcome::Reordered));

    for s in 99u16..=104 {
        assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq, .. } if seq == s));
    }
    assert_eq!(jb.stats().reordered, 3);
    assert_eq!(jb.stats().played, 7);
}

#[test]
fn duplicate_packets_are_dropped_preserving_original_payload() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(2);
    assert_eq!(jb.push(0xFFFF, 1, b"orig"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0x0000, 2, b"next"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0xFFFF, 99, b"dup1"), Ok(PushOutcome::Duplicate));
    assert_eq!(jb.push(0x0000, 99, b"dup2"), Ok(PushOutcome::Duplicate));

    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 0xFFFF,
            timestamp: 1,
            data: b"orig"
        }
    );
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 0x0000,
            timestamp: 2,
            data: b"next"
        }
    );
    assert_eq!(jb.stats().duplicates, 2);
    assert_eq!(jb.stats().received, 4);
}

#[test]
fn late_packets_dropped_after_playout_and_plc() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(2);
    assert_eq!(jb.push(10, 100, b"10"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(12, 120, b"12"), Ok(PushOutcome::InOrder));

    // Pop 10, then PLC conceal missing 11, leaving 12 buffered.
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 10, .. }));
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 11 });

    // Packet 10 and 11 arrive too late.
    assert_eq!(jb.push(10, 100, b"late10"), Ok(PushOutcome::Late));
    assert_eq!(jb.push(11, 110, b"late11"), Ok(PushOutcome::Late));

    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 12,
            timestamp: 120,
            data: b"12"
        }
    );
    assert_eq!(jb.stats().late_dropped, 2);
    assert_eq!(jb.stats().plc_concealed, 1);
}

#[test]
fn late_packets_across_wraparound_dropped_not_resynced() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(2);
    assert_eq!(jb.push(0xFFFF, 1, b"a"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0x0000, 2, b"b"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(0x0001, 3, b"c"), Ok(PushOutcome::InOrder));
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 0xFFFF, .. }));
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 0x0000, .. }));

    // 0xFFFE and 0xFFFF are behind next_seq=0x0001 across wraparound.
    assert_eq!(jb.push(0xFFFE, 0, b"old1"), Ok(PushOutcome::Late));
    assert_eq!(jb.push(0xFFFF, 1, b"old2"), Ok(PushOutcome::Late));
    assert_eq!(jb.stats().late_dropped, 2);
    assert_eq!(jb.stats().resyncs, 0);
}

#[test]
fn plc_conceals_single_and_multi_packet_gaps() {
    let mut jb = RtpJitterBuffer::<16, 16>::new(2);
    assert_eq!(jb.push(10, 10, b"a"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(14, 14, b"e"), Ok(PushOutcome::InOrder));

    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 10, .. }));
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 11 });
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 12 });
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 13 });
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 14,
            timestamp: 14,
            data: b"e"
        }
    );
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(jb.stats().plc_concealed, 3);
    assert_eq!(jb.stats().played, 2);
}

#[test]
fn forward_window_overflow_triggers_resync() {
    let mut jb = RtpJitterBuffer::<4, 16>::new(2);
    assert_eq!(jb.push(10, 100, b"10"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(11, 110, b"11"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(12, 120, b"12"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(13, 130, b"13"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.len(), 4);

    // seq=14 is at offset N=4 (beyond [10..14)), forcing a resync.
    assert_eq!(jb.push(14, 140, b"14"), Ok(PushOutcome::Resynced));
    assert_eq!(jb.len(), 1);
    assert_eq!(jb.next_seq(), Some(14));
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);

    assert_eq!(jb.push(15, 150, b"15"), Ok(PushOutcome::InOrder));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 14,
            timestamp: 140,
            data: b"14"
        }
    );
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 15,
            timestamp: 150,
            data: b"15"
        }
    );
    assert_eq!(jb.stats().resyncs, 1);
}

#[test]
fn backward_stream_restart_triggers_resync() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(2);
    assert_eq!(jb.push(30_000, 1, b"x"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(30_001, 2, b"y"), Ok(PushOutcome::InOrder));
    assert!(matches!(
        jb.pop_next(),
        PopOutcome::Frame { seq: 30_000, .. }
    ));

    // Remote restarts from seq=50 (far behind 30_001, outside late window).
    assert_eq!(jb.push(50, 10, b"new0"), Ok(PushOutcome::Resynced));
    assert_eq!(jb.push(51, 20, b"new1"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.next_seq(), Some(50));
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 50, .. }));
    assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq: 51, .. }));
    assert_eq!(jb.stats().resyncs, 1);
}

#[test]
fn payload_too_large_returns_error_without_state_change() {
    let mut jb = RtpJitterBuffer::<4, 8>::new(1);
    assert_eq!(jb.push(1, 10, b"ok"), Ok(PushOutcome::InOrder));
    let before = jb.stats();

    assert_eq!(
        jb.push(2, 20, &[0xAA; 9]),
        Err(JitterError::PayloadTooLarge { len: 9, max: 8 })
    );
    assert_eq!(jb.stats(), before);
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 1,
            timestamp: 10,
            data: b"ok"
        }
    );
}

#[test]
fn underrun_re_enters_buffering_until_target_depth_refilled() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(3);
    for s in 0u16..3 {
        assert_eq!(jb.push(s, s as u32, &[s as u8]), Ok(PushOutcome::InOrder));
    }
    for s in 0u16..3 {
        assert!(matches!(jb.pop_next(), PopOutcome::Frame { seq, .. } if seq == s));
    }
    // Buffer drained to empty -> underrun.
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);

    assert_eq!(jb.push(3, 3, &[3]), Ok(PushOutcome::InOrder));
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(jb.push(4, 4, &[4]), Ok(PushOutcome::InOrder));
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(jb.push(5, 5, &[5]), Ok(PushOutcome::InOrder));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 3,
            timestamp: 3,
            data: &[3]
        }
    );
}

#[test]
fn zero_max_frame_and_reset_behavior() {
    let mut jb = RtpJitterBuffer::<4, 0>::try_new(1).unwrap();
    assert_eq!(jb.push(7, 70, &[]), Ok(PushOutcome::InOrder));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 7,
            timestamp: 70,
            data: &[]
        }
    );
    assert_eq!(jb.push(8, 80, &[]), Ok(PushOutcome::InOrder));
    assert_eq!(jb.len(), 1);

    jb.reset();
    assert!(jb.is_empty());
    assert_eq!(jb.next_seq(), None);
    assert_eq!(jb.pop_next(), PopOutcome::Buffering);
    assert_eq!(jb.stats().buffered, 0);
}

#[test]
fn try_new_rejects_zero_target_depth() {
    assert_eq!(
        RtpJitterBuffer::<8, 64>::try_new(0).err(),
        Some(JitterError::InvalidTargetDepth {
            target_depth: 0,
            capacity: 8,
        })
    );
}

#[test]
fn half_range_seq_jump_i16_min_triggers_resync() {
    let mut jb = RtpJitterBuffer::<8, 16>::new(1);
    assert_eq!(jb.push(100, 10, b"a"), Ok(PushOutcome::InOrder));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 100,
            timestamp: 10,
            data: b"a"
        }
    );

    // Exact half-range jump: seq = next_seq.wrapping_add(0x8000) -> seq_delta == i16::MIN.
    let jump_seq = 101u16.wrapping_add(0x8000);
    assert_eq!(seq_delta(jump_seq, 101), i16::MIN);
    assert_eq!(jb.push(jump_seq, 20, b"b"), Ok(PushOutcome::Resynced));
    assert_eq!(jb.next_seq(), Some(jump_seq));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: jump_seq,
            timestamp: 20,
            data: b"b"
        }
    );
    assert_eq!(jb.stats().resyncs, 1);
}

#[test]
fn startup_rewind_boundary_aliasing_drops_late_and_preserves_slot() {
    // N = 4: 9 & 3 == 13 & 3 == 1. Pushing 10, 13, then 9 has span == 4 == N,
    // so 9 must be rejected as Late without overwriting 13.
    let mut jb = RtpJitterBuffer::<4, 16>::new(2);
    assert_eq!(jb.push(10, 100, b"ten"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(13, 130, b"thirteen"), Ok(PushOutcome::InOrder));
    assert_eq!(jb.push(9, 90, b"nine"), Ok(PushOutcome::Late));

    assert_eq!(jb.len(), 2);
    assert_eq!(jb.next_seq(), Some(10));
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 10,
            timestamp: 100,
            data: b"ten"
        }
    );
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 11 });
    assert_eq!(jb.pop_next(), PopOutcome::PlcConceal { missing_seq: 12 });
    assert_eq!(
        jb.pop_next(),
        PopOutcome::Frame {
            seq: 13,
            timestamp: 130,
            data: b"thirteen"
        }
    );
    assert_eq!(jb.stats().late_dropped, 1);
}

#[test]
fn rtp_header_zero_word_ext_full_padding_and_combined_flags() {
    // 1) X=1 with ext_words=0 (4-byte extension header, 0 extension body words).
    let mut zero_ext = RtpHeader::new(96, 1, 10, 2).unwrap().to_be_bytes().to_vec();
    zero_ext[0] |= 0x10; // X=1
    zero_ext.extend_from_slice(&[0xBE, 0xDE, 0x00, 0x00]); // ext_words = 0
    zero_ext.extend_from_slice(&[0xAA, 0xBB]);
    let (hdr, payload) = RtpHeader::parse_packet(&zero_ext).unwrap();
    assert!(hdr.extension());
    assert_eq!(hdr.header_len(), 16);
    assert_eq!(payload, &[0xAA, 0xBB]);

    // 2) P=1 full-padding packet yielding an empty payload (pad_len == remaining).
    let mut full_pad = RtpHeader::new(96, 2, 20, 3).unwrap().to_be_bytes().to_vec();
    full_pad[0] |= 0x20; // P=1
    full_pad.extend_from_slice(&[0x00, 0x00, 0x00, 0x04]);
    let (hdr, payload) = RtpHeader::parse_packet(&full_pad).unwrap();
    assert!(hdr.padding());
    assert_eq!(hdr.header_len(), 12);
    assert!(payload.is_empty());

    // 3) Combined CC=2 + X=1 (ext_words=1) + P=1 (pad_len=2).
    let mut combined = vec![
        0xB2, // V=2, P=1, X=1, CC=2
        0x80 | 97, // M=1, PT=97
        0x00, 0x05, // seq=5
        0x00, 0x00, 0x00, 0x64, // ts=100
        0x01, 0x02, 0x03, 0x04, // ssrc
        // 2 CSRCs (8 bytes)
        0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23,
        // Extension header (ext_words = 1) + 4-byte body = 8 bytes
        0xAB, 0xCD, 0x00, 0x01, 0xDE, 0xAD, 0xBE, 0xEF,
        // Payload (2 bytes) + Padding (2 bytes)
        0xCA, 0xFE, 0x00, 0x02,
    ];
    let (hdr, payload) = RtpHeader::parse_packet(&combined).unwrap();
    assert!(hdr.padding());
    assert!(hdr.extension());
    assert_eq!(hdr.csrc_count(), 2);
    assert!(hdr.marker());
    assert_eq!(hdr.payload_type(), 97);
    assert_eq!(hdr.header_len(), 28);
    assert_eq!(payload, &[0xCA, 0xFE]);

    // Exact boundary: reducing by 1 byte breaks padding.
    combined.pop();
    assert_eq!(RtpHeader::parse_packet(&combined), Err(RtpError::InvalidPadding));
}
