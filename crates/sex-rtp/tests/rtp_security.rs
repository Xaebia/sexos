// SPDX-License-Identifier: GPL-3.0-only
//! Security, bounds, and arithmetic-hardening regression tests for `sex-rtp`.
use sex_rtp::codec::{Depacketizer, Frame, H264, MAX_FRAME_BYTES, Opus, Packetizer, Vp8, Vp9};
use sex_rtp::rtcp::{ReceiveStats, Rtcp, TransportCc, TwccRecorder};
use sex_rtp::{BandwidthEstimator, Error, JitterBuffer, JitterConfig, Packet};

#[test]
fn receive_stats_clock_regress_and_overflow_safe() {
    let mut st = ReceiveStats::default();
    st.packet(1, 9000, 9000);
    // SR arrives at now_ms = 5_000.
    st.sender_report(0x1122_3344_5566_7788, 5_000);
    // Clock goes backward (now_ms < last_sr_at_ms): must not underflow panic.
    let rb = st.report(0xdead_beef, 1_000);
    assert_eq!(rb.last_sr, 0x3344_5566);
    assert_eq!(rb.delay_since_last_sr, 0);

    // Extreme elapsed time: must not overflow u64 or wrap u32.
    let rb_huge = st.report(0xdead_beef, u64::MAX);
    assert_eq!(rb_huge.delay_since_last_sr, u32::MAX);

    // Huge timestamp delta in jitter calculation must not panic.
    st.packet(2, 0, i32::MAX as u32);
    st.packet(3, i32::MAX as u32, 0);
    let _ = st.report(0xdead_beef, 10_000);
}

#[test]
fn vp8_missing_marker_flood_bounded_and_recovers() {
    let mut rx = Vp8::default();
    let chunk = vec![0xaa; 32 * 1024];
    // Start packet: X=0, S=1, PID=0; frame tag byte 0x00 (keyframe).
    let mut start = vec![0x10];
    start.extend_from_slice(&chunk);
    assert!(rx.push(&start, false).is_none());

    // Flood continuation fragments without marker past MAX_FRAME_BYTES.
    let mut cont = vec![0x00];
    cont.extend_from_slice(&chunk);
    let mut overflowed = false;
    for _ in 0..=(MAX_FRAME_BYTES / chunk.len()) + 2 {
        assert!(rx.push(&cont, false).is_none());
        overflowed = true;
    }
    assert!(overflowed);

    // Even if a marker finally arrives after overflow, partial garbage must not be emitted.
    assert!(rx.push(&cont, true).is_none());

    // Valid frame after attack recovers cleanly.
    let mut tx = Vp8::default();
    let valid_payload: Vec<u8> = (0..1200u32).map(|i| (i as u8) & 0xfe).collect();
    let pkts = tx.packetize(&valid_payload, 500);
    let mut out = None;
    for (i, p) in pkts.iter().enumerate() {
        out = out.or(rx.push(p, i + 1 == pkts.len()));
    }
    assert_eq!(out, Some(Frame { data: valid_payload, keyframe: true }));
}

#[test]
fn vp9_missing_marker_flood_bounded_and_recovers() {
    let mut rx = Vp9::default();
    let chunk = vec![0x55; 32 * 1024];
    // B=1, E=0, P=0 (keyframe), 1-byte descriptor 0x08.
    let mut start = vec![0x08];
    start.extend_from_slice(&chunk);
    assert!(rx.push(&start, false).is_none());

    let mut cont = vec![0x00];
    cont.extend_from_slice(&chunk);
    for _ in 0..=(MAX_FRAME_BYTES / chunk.len()) + 2 {
        assert!(rx.push(&cont, false).is_none());
    }
    assert!(rx.push(&cont, true).is_none());

    // Valid frame recovers cleanly.
    let mut tx = Vp9::default();
    (tx.keyframe, tx.width, tx.height) = (true, 640, 480);
    let valid_payload = vec![0x42; 1500];
    let pkts = tx.packetize(&valid_payload, 600);
    let mut out = None;
    for (i, p) in pkts.iter().enumerate() {
        out = out.or(rx.push(p, i + 1 == pkts.len()));
    }
    assert_eq!(out, Some(Frame { data: valid_payload, keyframe: true }));
}

#[test]
fn h264_fua_missing_end_and_missing_marker_bounded_and_recovers() {
    let mut rx = H264::default();
    let frag = vec![0x11; 32 * 1024];

    // FU-A start (S=1, E=0, type=5 IDR).
    let mut fu_start = vec![0x7c, 0x85];
    fu_start.extend_from_slice(&frag);
    assert!(rx.push(&fu_start, false).is_none());

    // Flood FU-A middle fragments (S=0, E=0) past MAX_FRAME_BYTES.
    let mut fu_mid = vec![0x7c, 0x05];
    fu_mid.extend_from_slice(&frag);
    for _ in 0..=(MAX_FRAME_BYTES / frag.len()) + 2 {
        assert!(rx.push(&fu_mid, false).is_none());
    }
    // Late FU-A end + marker after overflow must NOT emit truncated garbage.
    let fu_end = vec![0x7c, 0x45, 0x99];
    assert!(rx.push(&fu_end, true).is_none());

    // Also test single-NAL missing-marker flood into `self.buf`.
    let mut big_nal = vec![0x65];
    big_nal.extend_from_slice(&frag);
    let nal_wire_len = 4 + big_nal.len();
    let fit_count = MAX_FRAME_BYTES / nal_wire_len;
    for _ in 0..fit_count {
        assert!(rx.push(&big_nal, false).is_none());
    }
    // Next NAL crosses MAX_FRAME_BYTES even with marker=true: must drop & reset, returning None.
    assert!(rx.push(&big_nal, true).is_none());

    // Valid frame after attack recovers cleanly.
    let mut tx = H264::default();
    let valid = vec![0, 0, 0, 1, 0x65, 1, 2, 3, 4];
    let pkts = tx.packetize(&valid, 1200);
    let mut out = None;
    for (i, p) in pkts.iter().enumerate() {
        out = out.or(rx.push(p, i + 1 == pkts.len()));
    }
    assert_eq!(out, Some(Frame { data: valid, keyframe: true }));
}

#[test]
fn depacketizer_timestamp_jump_resets_partial_frame() {
    // VP8 partial frame dropped on timestamp jump.
    let mut vp8 = Vp8::default();
    assert!(vp8.push_timestamped(&[0x10, 0x00, 0xaa], 1000, false).is_none());
    // Timestamp jumps without marker, orphan continuation is ignored, new start succeeds.
    assert!(vp8.push_timestamped(&[0x00, 0xbb], 2000, true).is_none());
    assert_eq!(
        vp8.push_timestamped(&[0x10, 0x01, 0xcc], 3000, true),
        Some(Frame { data: vec![0x01, 0xcc], keyframe: false })
    );

    // H264 partial FU-A dropped on timestamp jump.
    let mut h264 = H264::default();
    assert!(h264.push_timestamped(&[0x7c, 0x85, 0x11], 1000, false).is_none());
    assert!(h264.push_timestamped(&[0x7c, 0x45, 0x22], 2000, true).is_none());
    assert_eq!(
        h264.push_timestamped(&[0x41, 0x33], 3000, true),
        Some(Frame { data: vec![0, 0, 0, 1, 0x41, 0x33], keyframe: false })
    );

    // Opus enforces MAX_FRAME_BYTES.
    let mut opus = Opus;
    let too_big = vec![0u8; MAX_FRAME_BYTES + 1];
    assert!(opus.push(&too_big, true).is_none());
    assert!(opus.push(&[0xfc, 1, 2], true).is_some());
}

#[test]
fn packet_csrc_and_header_limits_rejected() {
    // 15 CSRCs is the RFC 3550 maximum and must succeed.
    let mut p = Packet {
        payload_type: 96,
        seq: 42,
        timestamp: 90000,
        ssrc: 0x1234_5678,
        csrc: (0..15).collect(),
        payload: vec![1, 2, 3],
        ..Default::default()
    };
    let bytes = p.try_write().expect("15 CSRCs valid");
    assert_eq!(bytes[0] & 0x0f, 15);
    assert_eq!(Packet::parse(&bytes).unwrap(), p);

    // 16 and 256 CSRCs must be rejected with Error::TooLarge, never corrupting header bits.
    p.csrc = (0..16).collect();
    assert_eq!(p.try_write(), Err(Error::TooLarge));
    p.csrc = (0..256).collect();
    assert_eq!(p.try_write(), Err(Error::TooLarge));

    // Payload type > 127 must not corrupt marker bit.
    p.csrc.clear();
    p.payload_type = 128;
    assert_eq!(p.try_write(), Err(Error::Malformed));

    // Extension ID 0 and two-byte extension length > 255 must be rejected.
    p.payload_type = 96;
    p.set_extension(0, vec![1]);
    assert_eq!(p.try_write(), Err(Error::Malformed));
    p.extensions.clear();
    p.set_extension(20, vec![1; 256]);
    assert_eq!(p.try_write(), Err(Error::TooLarge));
}

#[test]
fn malformed_rtp_packets_rejected() {
    // Too short & bad version.
    assert_eq!(Packet::parse(&[0x80; 11]), Err(Error::Malformed));
    assert_eq!(Packet::parse(&[0x40; 12]), Err(Error::Malformed));

    // Truncated CSRC list (CC = 3 -> needs 24 bytes).
    let mut short_csrc = [0u8; 20];
    short_csrc[0] = 0x83;
    assert_eq!(Packet::parse(&short_csrc), Err(Error::Malformed));

    // Header extension bit set without extension header, or overflowing length.
    let mut bad_ext = vec![0x90, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    assert_eq!(Packet::parse(&bad_ext), Err(Error::Malformed));
    bad_ext.extend_from_slice(&[0xbe, 0xde, 0xff, 0xff]); // claims 262140 bytes
    assert_eq!(Packet::parse(&bad_ext), Err(Error::Malformed));

    // One-byte extension with id=0 and nonzero length nibble.
    let ext_id0 = vec![0x90, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0xbe, 0xde, 0x00, 0x01, 0x01, 0xaa, 0x00, 0x00];
    assert_eq!(Packet::parse(&ext_id0), Err(Error::Malformed));

    // Padding bit set with 0 payload bytes, pad_len == 0, and pad_len > payload.
    let pad_no_payload = vec![0xa0, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    assert_eq!(Packet::parse(&pad_no_payload), Err(Error::Malformed));
    let pad_zero = vec![0xa0, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0xaa, 0x00];
    assert_eq!(Packet::parse(&pad_zero), Err(Error::Malformed));
    let pad_too_big = vec![0xa0, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0xaa, 0x05];
    assert_eq!(Packet::parse(&pad_too_big), Err(Error::Malformed));
}

#[test]
fn malformed_and_oversized_rtcp_rejected() {
    // Wrong version, truncated length, invalid padding.
    assert_eq!(Rtcp::parse_compound(&[0x40, 200, 0, 1, 0, 0, 0, 0]), Err(Error::Malformed));
    assert_eq!(Rtcp::parse_compound(&[0x80, 201, 0, 10, 0, 0, 0, 0]), Err(Error::Malformed));
    assert_eq!(Rtcp::parse_compound(&[0xa0, 201, 0, 1, 0, 0, 0, 0]), Err(Error::Malformed)); // pad=0
    assert_eq!(Rtcp::parse_compound(&[0xa0, 201, 0, 1, 0, 0, 0, 5]), Err(Error::Malformed)); // pad=5 > len-4

    // TWCC with count=65535 on 16-byte body must fail immediately without huge allocation.
    let twcc_dos = [
        0x8f, 205, 0x00, 0x04, // V=2, FMT=15, PT=205, len=4 (20 bytes total -> 16-byte body)
        0, 0, 0, 1, 0, 0, 0, 2, // sender, media SSRCs
        0, 1, 0xff, 0xff, // base_seq=1, count=65535
        0, 0, 0, 0, // ref_time + fb_count
    ];
    assert_eq!(Rtcp::parse_compound(&twcc_dos), Err(Error::Malformed));

    // TWCC with run-length 0 chunk must be rejected.
    let twcc_zero_run = [
        0x8f, 205, 0x00, 0x05, // 24 bytes total -> 20-byte body
        0, 0, 0, 1, 0, 0, 0, 2,
        0, 1, 0, 1, // base_seq=1, count=1
        0, 0, 0, 0,
        0x00, 0x00, 0x00, 0x00, // run chunk with n=0
    ];
    assert_eq!(Rtcp::parse_compound(&twcc_zero_run), Err(Error::Malformed));

    // REMB exponent overflow (mant=1 << 64 overflows u64) must be rejected.
    let remb_overflow = [
        0x8f, 206, 0x00, 0x04,
        0, 0, 0, 1, 0, 0, 0, 0,
        b'R', b'E', b'M', b'B',
        0,          // n = 0 SSRCs
        63 << 2 | 0, 0, 2, // exp = 63, mant = 2 -> 2 << 63 overflows u64
    ];
    assert_eq!(Rtcp::parse_compound(&remb_overflow), Err(Error::Malformed));

    // SDES missing null terminator & BYE truncated reason.
    let sdes_no_end = [0x81, 202, 0x00, 0x02, 0, 0, 0, 1, 1, 2, b'a', b'b'];
    assert_eq!(Rtcp::parse_compound(&sdes_no_end), Err(Error::Malformed));
    let bye_trunc = [0x81, 203, 0x00, 0x02, 0, 0, 0, 1, 10, b'a', b'b', 0];
    assert_eq!(Rtcp::parse_compound(&bye_trunc), Err(Error::Malformed));

    // Rtcp::try_write rejects >31 RC/SC/BYE SSRCs, >255 REMB SSRCs, >65535 TWCC deltas.
    let too_many_sdes = Rtcp::Sdes((0..32).map(|i| (i, "c".into())).collect());
    assert_eq!(Rtcp::try_compound(&[too_many_sdes]), Err(Error::TooLarge));
    let too_many_bye = Rtcp::Bye { ssrcs: (0..32).collect(), reason: None };
    assert_eq!(Rtcp::try_compound(&[too_many_bye]), Err(Error::TooLarge));
    let too_many_remb = Rtcp::Remb { sender_ssrc: 1, bitrate: 1000, ssrcs: (0..256).collect() };
    assert_eq!(Rtcp::try_compound(&[too_many_remb]), Err(Error::TooLarge));
    let too_many_twcc = Rtcp::TransportCc(TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 0,
        reference_time: 0,
        fb_count: 0,
        deltas: vec![None; 65536],
    });
    assert_eq!(Rtcp::try_compound(&[too_many_twcc]), Err(Error::TooLarge));

    // TwccRecorder remains bounded even if feedback() is never called for >100k packets.
    let mut rec = TwccRecorder::default();
    for i in 0..20_000u32 {
        rec.record(i as u16, i as u64 * 1000);
    }
    let fb = rec.feedback(1, 2).unwrap();
    let raw = Rtcp::try_compound(&[Rtcp::TransportCc(fb.clone())]).unwrap();
    assert_eq!(Rtcp::parse_compound(&raw).unwrap(), vec![Rtcp::TransportCc(fb)]);
}

#[test]
fn jitter_buffer_and_bwe_boundary_hardening() {
    // JitterBuffer: audio mode skip_frame must not underflow if seq unwraps to 0, and nacks handles clock regress.
    let mut jb = JitterBuffer::new(JitterConfig::audio());
    jb.push(Packet { seq: 0, ..Default::default() }, 100);
    jb.push(Packet { seq: 65530, ..Default::default() }, 100); // s < next, rewound before delivery
    assert!(jb.pop(100).is_some());

    // Simulate capacity eviction with missing packets: missing map stays bounded.
    let mut jb_cap = JitterBuffer::new(JitterConfig { max_delay_ms: 500, frame_per_packet: false, max_nacks: 10, capacity: 4 });
    for i in (0..100u16).step_by(2) {
        jb_cap.push(Packet { seq: i, ..Default::default() }, 100);
    }
    assert!(jb_cap.nacks(50).len() <= 8);

    // BWE: min_bps > max_bps must not panic in clamp; backward timestamps must not panic.
    let mut bwe = BandwidthEstimator::new(300_000, 500_000, 100_000);
    assert_eq!(bwe.target_bps(), 500_000);
    bwe.on_sent(1, 1200, 10_000);
    let fb = TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 1,
        reference_time: 10,
        fb_count: 0,
        deltas: vec![Some(10)],
    };
    bwe.on_feedback(&fb, 5_000);
    bwe.on_feedback(&fb, 1_000);
    assert!(bwe.target_bps() >= 500_000);
}
