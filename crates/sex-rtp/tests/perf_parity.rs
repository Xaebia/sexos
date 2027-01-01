// SPDX-License-Identifier: GPL-3.0-only
//! Wire-exact parity, security regression, and release benchmarks for `sex-rtp`.

use sex_rtp::codec::{annexb_nals, Depacketizer, Frame, H264, MAX_FRAME_BYTES, Opus, Packetizer, Vp8, Vp9};
use sex_rtp::packet::{abs_send_time, abs_send_time_us, twcc_seq, MAX_EXTENSIONS};
use sex_rtp::rtcp::{nack_pairs, nack_seqs, Rtcp, TransportCc};
use sex_rtp::{BandwidthEstimator, Error, JitterBuffer, JitterConfig, Packet, PacketRef, RtpStream, TwccRecorder};
use std::hint::black_box;
use std::time::Instant;

fn naive_annexb_nals(d: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= d.len() {
        if d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut v = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(d.len(), |&n| n - 3);
        while e > s && d[e - 1] == 0 && k + 1 < starts.len() {
            e -= 1;
        }
        if e > s {
            v.push(&d[s..e]);
        }
    }
    v
}

#[test]
fn packet_ref_and_zero_alloc_framing_exact_parity() {
    let cases = [
        // Plain minimal packet
        Packet {
            marker: false,
            payload_type: 96,
            seq: 0,
            timestamp: 0,
            ssrc: 0x1122_3344,
            payload: vec![],
            ..Default::default()
        },
        // One-byte extensions + CSRCs + padding
        Packet {
            marker: true,
            payload_type: 111,
            seq: 65535,
            timestamp: u32::MAX,
            ssrc: 0xdead_beef,
            csrc: vec![1, 2, 3, 4, 5],
            extensions: vec![
                (1, abs_send_time(12_345_678).to_vec()),
                (2, vec![0xab, 0xcd]),
                (14, vec![0x42; 16]),
            ],
            payload: (0..1200).map(|i| (i & 0xff) as u8).collect(),
            padding: 7,
        },
        // Two-byte extensions (id > 14, len > 16, len == 0) + max 15 CSRCs
        Packet {
            marker: false,
            payload_type: 127,
            seq: 42,
            timestamp: 90_000,
            ssrc: 0x0102_0304,
            csrc: (0..15).collect(),
            extensions: vec![
                (1, vec![0xaa; 25]),
                (20, vec![]),
                (255, vec![0x55; 200]),
            ],
            payload: vec![9, 8, 7, 6],
            padding: 1,
        },
    ];

    let mut reusable_wire = Vec::new();
    let mut reusable_pkt = Packet::default();
    for p in &cases {
        let w = p.try_write().unwrap();
        assert_eq!(w.len(), p.wire_len().unwrap());

        reusable_wire.clear();
        p.try_write_into(&mut reusable_wire).unwrap();
        assert_eq!(reusable_wire, w);

        let parsed = Packet::parse(&w).unwrap();
        assert_eq!(&parsed, p);

        let pref = PacketRef::parse(&w).unwrap();
        assert_eq!(pref.marker, p.marker);
        assert_eq!(pref.payload_type, p.payload_type);
        assert_eq!(pref.seq, p.seq);
        assert_eq!(pref.timestamp, p.timestamp);
        assert_eq!(pref.ssrc, p.ssrc);
        assert_eq!(pref.padding, p.padding);
        assert_eq!(pref.csrc_count(), p.csrc.len());
        assert_eq!(pref.csrcs().collect::<Vec<_>>(), p.csrc);
        for (idx, &expected) in p.csrc.iter().enumerate() {
            assert_eq!(pref.csrc(idx), Some(expected));
        }
        assert_eq!(pref.csrc(p.csrc.len()), None);
        assert_eq!(pref.payload(), p.payload.as_slice());
        assert_eq!(pref.to_owned(), *p);
        for (id, data) in &p.extensions {
            assert_eq!(pref.extension(*id), Some(data.as_slice()));
        }
        assert_eq!(pref.extension(99), None);

        reusable_pkt.parse_into(&w).unwrap();
        assert_eq!(&reusable_pkt, p);
    }

    // Verify abs-send-time & twcc_seq roundtrip on borrowed extension slice.
    let w = cases[1].try_write().unwrap();
    let pref = PacketRef::parse(&w).unwrap();
    assert_eq!(abs_send_time_us(pref.extension(1).unwrap()).is_some(), true);
    assert_eq!(twcc_seq(pref.extension(2).unwrap()), Some(0xabcd));

    // Error parity between PacketRef::parse and Packet::parse on malformed inputs.
    let mut too_many_exts = vec![0x90, 96, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0xbe, 0xde, 0x00, 33];
    for _ in 0..=MAX_EXTENSIONS {
        too_many_exts.extend_from_slice(&[0x10, 0xaa]);
    }
    too_many_exts.extend_from_slice(&[0, 0]);
    assert_eq!(PacketRef::parse(&too_many_exts), Err(Error::Malformed));
    assert_eq!(Packet::parse(&too_many_exts), Err(Error::Malformed));

    // Atomic try_write_into: leaves dst untouched on error.
    let mut dst = vec![0xde, 0xad];
    let mut bad = Packet::default();
    bad.csrc = (0..16).collect();
    assert_eq!(bad.try_write_into(&mut dst), Err(Error::TooLarge));
    assert_eq!(dst, vec![0xde, 0xad]);
}

#[test]
fn annexb_swar_matches_naive_on_all_edge_patterns() {
    let patterns: Vec<Vec<u8>> = vec![
        vec![],
        vec![0],
        vec![0, 0],
        vec![0, 0, 0],
        vec![0, 0, 1],
        vec![0, 0, 0, 1],
        vec![0, 0, 1, 0x65],
        vec![0, 0, 0, 1, 0x65, 0, 0, 0],
        vec![0, 1, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 0, 1, 0x68, 3, 0, 0, 5, 0, 0, 1, 0x65, 0, 0],
        // Alignment stress across 0..32 offsets
        (0..32usize)
            .flat_map(|pad| {
                let mut v = vec![0xfe; pad];
                v.extend_from_slice(&[0, 0, 1, 0x41, 0x00, 0x02, 0x00, 0x00, 0x05]);
                v
            })
            .collect(),
    ];
    for p in &patterns {
        assert_eq!(annexb_nals(p), naive_annexb_nals(p));
    }

    // Pseudo-random stream with frequent zeros and start codes.
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut buf = Vec::with_capacity(65_536);
    for _ in 0..65_536 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let b = match state % 19 {
            0..=4 => 0,
            5 => 1,
            _ => (state & 0xff) as u8,
        };
        buf.push(b);
    }
    assert_eq!(annexb_nals(&buf), naive_annexb_nals(&buf));
}

#[test]
fn h264_direct_fua_depacketizer_edge_and_security_parity() {
    // 1. Valid multi-NAL frame (SPS + PPS + large IDR via FU-A)
    let mut frame = vec![0, 0, 0, 1, 0x67, 1, 2, 3, 0, 0, 1, 0x68, 4, 5, 0, 0, 0, 1, 0x65];
    frame.extend((0..10_000u32).map(|i| ((i * 13) % 251) as u8 + 2));
    let mut tx = H264::default();
    let mut rx = H264::default();
    let pkts = tx.packetize(&frame, 1200);
    assert!(pkts.len() >= 9);
    let mut out = None;
    for (i, p) in pkts.iter().enumerate() {
        assert!(p.len() <= 1200);
        out = rx.push(p, i + 1 == pkts.len());
    }
    let f = out.unwrap();
    assert!(f.keyframe);
    let mut expected = vec![0, 0, 0, 1, 0x67, 1, 2, 3, 0, 0, 0, 1, 0x68, 4, 5, 0, 0, 0, 1, 0x65];
    expected.extend((0..10_000u32).map(|i| ((i * 13) % 251) as u8 + 2));
    assert_eq!(f.data, expected);

    // 2. Incomplete FU-A aborted by marker preserves prior complete NALs and drops partial FU-A.
    let mut rx = H264::default();
    assert!(rx.push(&[0x67, 0xaa, 0xbb], false).is_none()); // complete SPS
    assert!(rx.push(&[0x7c, 0x85, 0x11, 0x22], false).is_none()); // FU-A start (no E)
    let f = rx.push(&[0x7c, 0x05, 0x33, 0x44], true).unwrap(); // FU-A mid + marker (still no E!)
    assert_eq!(f, Frame { data: vec![0, 0, 0, 1, 0x67, 0xaa, 0xbb], keyframe: true });

    // 3. Mismatched FU-A type aborts only the FU-A and rejects; S&E simultaneous rejected.
    let mut rx = H264::default();
    assert!(rx.push(&[0x7c, 0x85, 0x11], false).is_none());
    assert!(rx.push(&[0x7c, 0x41, 0x22], true).is_none());
    assert!(rx.push(&[0x7c, 0xc5, 0x11], true).is_none());

    // 4. FU-A fragment bomb capped at MAX_FRAME_BYTES and recovers.
    let mut rx = H264::default();
    let chunk = vec![0x77; 32 * 1024];
    let mut s = vec![0x7c, 0x85];
    s.extend_from_slice(&chunk);
    assert!(rx.push(&s, false).is_none());
    let mut m = vec![0x7c, 0x05];
    m.extend_from_slice(&chunk);
    for _ in 0..=(MAX_FRAME_BYTES / chunk.len()) + 2 {
        assert!(rx.push(&m, false).is_none());
    }
    assert!(rx.push(&[0x7c, 0x45, 0xaa], true).is_none());
    assert_eq!(
        rx.push(&[0x41, 0x99], true),
        Some(Frame { data: vec![0, 0, 0, 1, 0x41, 0x99], keyframe: false })
    );
}

#[test]
fn jitter_ring_overflow_and_rtpstream_o1_resend_parity() {
    // 1. RtpStream O(1) ring across 2048 packets including u16::MAX wraparound.
    let mut stream = RtpStream::new(0x1234, 96, 65_400);
    for i in 0..2048u32 {
        stream.packets(vec![vec![(i & 0xff) as u8, ((i >> 8) & 0xff) as u8]], i * 3000);
    }
    // Last 512 packets (indices 1536..2048) must all be present and exact.
    for i in 1536..2048u32 {
        let seq = 65_400u16.wrapping_add(i as u16);
        let p = stream.resend(seq).unwrap();
        assert_eq!(p.seq, seq);
        assert_eq!(p.payload, vec![(i & 0xff) as u8, ((i >> 8) & 0xff) as u8]);
    }
    // Older packets must not match (evicted by 512-slot ring).
    assert!(stream.resend(65_400u16.wrapping_add(1535)).is_none());

    // 2. JitterBuffer: reordered video frames across u16::MAX wraparound + pre-delivery rewind.
    let mut jb = JitterBuffer::new(JitterConfig::video());
    jb.push(Packet { marker: true, seq: 2, payload: vec![2], ..Default::default() }, 10);
    jb.push(Packet { marker: false, seq: 0, payload: vec![0], ..Default::default() }, 11);
    jb.push(Packet { marker: false, seq: 1, payload: vec![1], ..Default::default() }, 12);
    let f = jb.pop(12).unwrap();
    assert_eq!(f.iter().map(|p| p.seq).collect::<Vec<_>>(), vec![0, 1, 2]);

    // 3. JitterBuffer: small capacity forces overflow + promotion cleanly.
    let mut jb_small = JitterBuffer::new(JitterConfig {
        max_delay_ms: 500,
        frame_per_packet: true,
        max_nacks: 5,
        capacity: 16,
    });
    jb_small.push(Packet { seq: 100, payload: vec![1], ..Default::default() }, 0);
    assert_eq!(jb_small.pop(0).unwrap()[0].seq, 100);
    // Push sparse packets beyond ring_cap (16) -> exercises overflow & promotion!
    jb_small.push(Packet { seq: 102, payload: vec![2], ..Default::default() }, 10);
    jb_small.push(Packet { seq: 130, payload: vec![3], ..Default::default() }, 20);
    assert!(jb_small.pop(100).is_none());
    // After max_delay_ms, skips missing 101 and delivers 102, then skips to 130.
    assert_eq!(jb_small.pop(600).unwrap()[0].seq, 102);
    assert_eq!(jb_small.pop(1200).unwrap()[0].seq, 130);
    assert_eq!(jb_small.lost_frames, 2);
}

#[test]
fn twcc_ring_and_bwe_parity() {
    let mut rec = TwccRecorder::default();
    let mut bwe = BandwidthEstimator::new(500_000, 50_000, 5_000_000);
    let mut seq = 65_500u16;
    let mut t_us = 1_000_000u64;
    for round in 0..30u64 {
        for j in 0..40u64 {
            let s = seq.wrapping_add(j as u16);
            bwe.on_sent(s, 1200, (t_us + j * 1000) as i64);
            if j != 13 {
                // Deliberate reordering of pairs
                let arr = t_us + j * 1000 + 20_000 + if j % 2 == 0 { 500 } else { 0 };
                rec.record(s, arr);
            }
        }
        seq = seq.wrapping_add(40);
        let fb = rec.feedback(1, 2).unwrap();
        assert_eq!(fb.arrivals(), fb.arrivals_iter().collect::<Vec<_>>());
        let wire = Rtcp::try_compound(&[Rtcp::TransportCc(fb.clone())]).unwrap();
        let parsed = Rtcp::parse_compound(&wire).unwrap();
        assert_eq!(parsed, vec![Rtcp::TransportCc(fb.clone())]);
        bwe.on_feedback(&fb, (t_us + 60_000) as i64);
        t_us += 50_000 + round * 100;
    }
    assert!(bwe.target_bps() >= 50_000 && bwe.target_bps() <= 5_000_000);
    assert!(bwe.acked_bps().is_some());

    // NACK bit-scan parity across all 16 BLP bits and wraparound.
    let seqs: Vec<u16> = vec![65525, 65526, 65530, 65535, 0, 5, 100, 116, 117];
    let pairs = nack_pairs(&seqs);
    assert_eq!(nack_seqs(&pairs), seqs);
}

#[test]
fn opus_and_vp8_vp9_parity() {
    let mut opus = Opus;
    let pkt = opus.packetize(&[0xfc, 1, 2, 3, 4], 1200);
    assert_eq!(opus.push(&pkt[0], true).unwrap().data, vec![0xfc, 1, 2, 3, 4]);

    let mut vp8_tx = Vp8::default();
    let mut vp8_rx = Vp8::default();
    let frame: Vec<u8> = (0..4000u32).map(|i| (i as u8) & 0xfe).collect();
    let pkts = vp8_tx.packetize(&frame, 900);
    let mut got = None;
    for (i, p) in pkts.iter().enumerate() {
        got = vp8_rx.push(p, i + 1 == pkts.len());
    }
    assert_eq!(got, Some(Frame { data: frame.clone(), keyframe: true }));

    let mut vp9_tx = Vp9::default();
    (vp9_tx.keyframe, vp9_tx.width, vp9_tx.height) = (true, 1920, 1080);
    let mut vp9_rx = Vp9::default();
    let pkts = vp9_tx.packetize(&frame, 900);
    let mut got = None;
    for (i, p) in pkts.iter().enumerate() {
        got = vp9_rx.push(p, i + 1 == pkts.len());
    }
    assert_eq!(got, Some(Frame { data: frame, keyframe: true }));
}

#[test]
fn ring_overflow_disjointness_regressions_all_three_structures() {
    // 1. JitterBuffer: overflow packet enters [ring_base, ring_base + ring_cap) after pop() advances ring_base
    // while ring_count > 0. Must be promoted immediately so complete frame delivers AND duplicate is rejected.
    let mut jb = JitterBuffer::new(JitterConfig {
        max_delay_ms: 500,
        frame_per_packet: false,
        max_nacks: 5,
        capacity: 16,
    });
    jb.push(Packet { marker: true, seq: 100, payload: vec![100], ..Default::default() }, 0);
    jb.push(Packet { marker: false, seq: 101, payload: vec![101], ..Default::default() }, 1);
    // 116 == 100 + 16 -> goes into overflow while ring_base == 100.
    jb.push(Packet { marker: true, seq: 116, payload: vec![116], ..Default::default() }, 2);
    let f0 = jb.pop(2).unwrap();
    assert_eq!(f0.len(), 1);
    assert_eq!(f0[0].seq, 100);
    // ring_base is now 101 -> 116 MUST have been promoted into ring!
    let late_before = jb.late_packets;
    jb.push(Packet { marker: true, seq: 116, payload: vec![255], ..Default::default() }, 3);
    assert_eq!(jb.late_packets, late_before + 1, "duplicate 116 must be counted as late");
    for s in 102..=115u16 {
        jb.push(Packet { marker: false, seq: s, payload: vec![s as u8], ..Default::default() }, 4);
    }
    let f1 = jb.pop(4).expect("complete frame 101..=116 must deliver without stalling");
    assert_eq!(f1.len(), 16);
    assert_eq!(f1.first().unwrap().seq, 101);
    assert_eq!(f1.last().unwrap().seq, 116);
    assert_eq!(f1.last().unwrap().payload, vec![116], "original 116 payload must be preserved");

    // 2. TwccRecorder: overflow arrival enters [ring_base, ring_base + ring_cap) after evict_one() AND grow_ring(),
    // including when an earlier < ring_base key is also present in overflow.
    let mut rec = TwccRecorder::default();
    rec.record(0, 1_000_000);
    rec.record(8192, 2_000_000); // overflow (>= 0 + 8192)
    for s in 1..=8191u16 {
        rec.record(s, 1_000_000 + s as u64 * 100);
    }
    // Total hit 8193 -> evict_one() evicted seq 0, ring_base 0->1, promoting 8192 into ring.
    // Duplicate record(8192) must preserve original arrival_us (2_000_000) per .or_insert() semantics.
    rec.record(8192, 9_999_999);
    let fb = rec.feedback(1, 2).unwrap();
    let arr = fb.arrivals();
    let last = arr.last().copied().unwrap();
    assert_eq!(last.0, 8192);
    assert!(last.1.is_some(), "8192 must NOT be reported lost after promotion");
    // Quantized arrival difference from seq 1 (1_000_100 us) to seq 8192 (2_000_000 us) ~= 999_900 us.
    let first_t = arr.first().unwrap().1.unwrap();
    let delta_us = last.1.unwrap() - first_t;
    assert!((999_000..=1_001_000).contains(&delta_us), "unexpected delta_us={delta_us}");

    // TwccRecorder with < ring_base key in overflow PLUS >= ring_base + cap key that enters on grow_ring:
    let mut rec2 = TwccRecorder::default();
    rec2.record(100, 1_000_000);
    rec2.record(90, 990_000); // < ring_base (100) -> overflow
    rec2.record(300, 1_200_000); // >= 100 + 128 -> overflow
    rec2.record(250, 1_150_000); // grows ring 128 -> 256 (window [100, 356)), MUST promote 300 while keeping 90!
    let fb2 = rec2.feedback(1, 2).unwrap();
    let arr2 = fb2.arrivals();
    assert!(arr2.iter().any(|&(s, t)| s == 90 && t.is_some()));
    assert!(arr2.iter().any(|&(s, t)| s == 100 && t.is_some()));
    assert!(arr2.iter().any(|&(s, t)| s == 250 && t.is_some()));
    assert!(arr2.iter().any(|&(s, t)| s == 300 && t.is_some()));

    // 3. BandwidthEstimator: overflow sent packet enters [sent_base, sent_base + cap) on evict_sent_first(),
    // grow_sent_ring(), and prune_sent_below() (including when < sent_base key exists in sent_overflow).
    let mut bwe = BandwidthEstimator::new(1_000_000, 50_000, 10_000_000);
    bwe.on_sent(0, 1200, 0);
    bwe.on_sent(16384, 1200, 16_384_000); // overflow
    for s in 1..=10_000u16 {
        bwe.on_sent(s, 1200, s as i64 * 1000);
    }
    // evict_sent_first() evicted 0 -> sent_base 0->1 -> 16384 promoted into sent_ring.
    bwe.on_sent(16385, 1200, 16_600_000);
    let fb = TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 16384,
        reference_time: 260, // 260 * 64_000 = 16_640_000 us
        fb_count: 0,
        // 16384 arrives at ref+0, 16385 arrives at ref + 800*250 = +200_000 us (> 100_000 us span for acked_bps)
        deltas: vec![Some(0), Some(800)],
    };
    bwe.on_feedback(&fb, 17_000_000);
    assert!(bwe.acked_bps().is_some(), "16384 must be found and acked after promotion");

    // BWE grow_sent_ring + < sent_base overflow + prune_sent_below while sent_count > 0:
    let mut bwe2 = BandwidthEstimator::new(1_000_000, 50_000, 10_000_000);
    bwe2.on_sent(100, 1200, 100_000);
    bwe2.on_sent(50, 1200, 50_000); // < sent_base -> sent_overflow
    bwe2.on_sent(3000, 1200, 3_000_000); // >= 100 + 2048 -> sent_overflow
    bwe2.on_sent(2500, 1200, 2_500_000); // grows ring 2048 -> 4096 (window [100, 4196)), promotes 3000!
    bwe2.on_sent(3001, 1200, 3_200_000);
    let fb_grow = TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 3000,
        reference_time: 50,
        fb_count: 0,
        deltas: vec![Some(0), Some(800)],
    };
    bwe2.on_feedback(&fb_grow, 3_500_000);
    assert!(bwe2.acked_bps().is_some(), "3000 must be promoted on grow_sent_ring");

    // BWE prune_sent_below while sent_count > 0 promotes overflow entry into [floor, floor + cap):
    let mut bwe3 = BandwidthEstimator::new(1_000_000, 50_000, 10_000_000);
    bwe3.on_sent(0, 1200, 0);
    bwe3.on_sent(15_000, 1200, 15_000_000); // grows ring to 16384, window [0, 16384)
    bwe3.on_sent(16_400, 1200, 16_400_000); // overflow (>= 16384)
    // Feedback triggers prune_sent_below(floor = 16400 - 2000 = 14400):
    // 15_000 stays in sent_ring (sent_count == 1 > 0), sent_base advances 0 -> 14400,
    // so 16_400 enters [14400, 14400 + 16384) and MUST be promoted!
    let fb_empty = TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 1,
        reference_time: 10,
        fb_count: 0,
        deltas: vec![None],
    };
    bwe3.on_feedback(&fb_empty, 16_500_000);
    bwe3.on_sent(16_401, 1200, 16_600_000);
    let fb_after_prune = TransportCc {
        sender_ssrc: 1,
        media_ssrc: 2,
        base_seq: 16_400,
        reference_time: 260,
        fb_count: 1,
        deltas: vec![Some(0), Some(800)],
    };
    bwe3.on_feedback(&fb_after_prune, 17_000_000);
    assert!(bwe3.acked_bps().is_some(), "16400 must be promoted on prune_sent_below while sent_count > 0");
}

fn median_ns(iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..200 {
        f(i);
    }
    let mut s = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = Instant::now();
        for i in 0..iters {
            f(i);
        }
        s.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    s.sort_by(|a, b| a.total_cmp(b));
    s[3]
}

#[test]
#[ignore]
fn bench_rtp_perf_parity() {
    let mut pkt = Packet {
        marker: true,
        payload_type: 96,
        seq: 1234,
        timestamp: 90000,
        ssrc: 0xdead_beef,
        payload: vec![0x5a; 1200],
        ..Default::default()
    };
    pkt.set_extension(2, vec![0x0a, 0x0b, 0x0c]);
    pkt.set_extension(3, vec![0x01, 0x02]);
    pkt.set_extension(4, b"0".to_vec());
    let wire = pkt.write();

    let ns_parse = median_ns(20_000, |_| {
        black_box(Packet::parse(black_box(&wire)).unwrap());
    });
    let ns_parse_ref = median_ns(50_000, |_| {
        let r = PacketRef::parse(black_box(&wire)).unwrap();
        black_box((r.seq, r.extension(3), r.payload().len()));
    });
    let ns_write = median_ns(20_000, |_| {
        black_box(pkt.try_write().unwrap());
    });
    let mut reusable = Vec::with_capacity(1400);
    let ns_write_into = median_ns(50_000, |_| {
        reusable.clear();
        pkt.try_write_into(&mut reusable).unwrap();
        black_box(reusable.len());
    });
    println!("RTP_PARSE_1200B_3EXT: {ns_parse:.1} ns/pkt (zero-copy PacketRef: {ns_parse_ref:.1} ns/pkt)");
    println!("RTP_WRITE_1200B_3EXT: {ns_write:.1} ns/pkt (try_write_into: {ns_write_into:.1} ns/pkt)");

    let mut h264_frame = vec![0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x1f, 0xda, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80, 0, 0, 0, 1, 0x65];
    h264_frame.extend((0..32_000u32).map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 251) as u8 + 2));
    let ns_annexb = median_ns(10_000, |_| {
        black_box(annexb_nals(black_box(&h264_frame)));
    });
    let mut h264_tx = H264::default();
    let ns_h264_pack = median_ns(5_000, |_| {
        black_box(h264_tx.packetize(black_box(&h264_frame), 1200));
    });
    let h264_pkts = h264_tx.packetize(&h264_frame, 1200);
    let mut h264_rx = H264::default();
    let ns_h264_depack = median_ns(5_000, |_| {
        let mut out = None;
        for (i, p) in h264_pkts.iter().enumerate() {
            out = h264_rx.push(black_box(p), i + 1 == h264_pkts.len());
        }
        black_box(out.unwrap());
    });
    println!("H264_ANNEXB_32K: {ns_annexb:.1} ns/frame");
    println!("H264_PACK_32K: {ns_h264_pack:.1} ns/frame");
    println!("H264_DEPACK_32K: {ns_h264_depack:.1} ns/frame");

    let mut jb = JitterBuffer::new(JitterConfig::video());
    let mut seq = 0u16;
    let ns_jb_inorder = median_ns(5_000, |_| {
        for i in 0..5u16 {
            jb.push(
                Packet {
                    marker: i == 4,
                    payload_type: 96,
                    seq,
                    timestamp: 90000,
                    ssrc: 1,
                    payload: vec![1u8; 64],
                    ..Default::default()
                },
                100,
            );
            seq = seq.wrapping_add(1);
        }
        black_box(jb.pop(100).unwrap());
    });
    println!("JITTER_VIDEO_5PKT_FRAME: {ns_jb_inorder:.1} ns/frame");

    let mut jb_gap = JitterBuffer::new(JitterConfig::video());
    jb_gap.push(Packet { marker: true, seq: 0, payload: vec![1u8; 64], ..Default::default() }, 100);
    assert!(jb_gap.pop(100).is_some());
    for i in 2..=501u16 {
        jb_gap.push(
            Packet { marker: i % 10 == 0, seq: i, payload: vec![1u8; 64], ..Default::default() },
            100 + i as u64,
        );
    }
    let ns_jb_incomplete = median_ns(50_000, |_| {
        assert!(black_box(jb_gap.pop(200)).is_none());
    });
    println!("JITTER_INCOMPLETE_POP_500BUF: {ns_jb_incomplete:.1} ns/call");

    let mut stream = RtpStream::new(1, 96, 0);
    for f in 0..512u32 {
        stream.packets(vec![vec![0u8; 64]], f * 3000);
    }
    let ns_resend = median_ns(50_000, |i| {
        black_box(stream.resend(black_box((i % 512) as u16)).unwrap());
    });
    println!("RTPSTREAM_RESEND_512: {ns_resend:.1} ns/lookup");

    let mut rec = TwccRecorder::default();
    let mut twcc_seq = 0u16;
    let ns_twcc_rt = median_ns(5_000, |iter| {
        let base_t = iter as u64 * 50_000;
        for j in 0..100u64 {
            rec.record(twcc_seq, base_t + j * 500);
            twcc_seq = twcc_seq.wrapping_add(1);
        }
        let fb = rec.feedback(1, 2).unwrap();
        let bytes = Rtcp::compound(&[Rtcp::TransportCc(fb)]);
        let parsed = Rtcp::parse_compound(&bytes).unwrap();
        black_box(parsed);
    });
    println!("TWCC_100PKT_ROUNDTRIP: {ns_twcc_rt:.1} ns/100pkts");

    let mut bwe = BandwidthEstimator::new(1_000_000, 50_000, 10_000_000);
    let mut bwe_seq = 0u16;
    let mut bwe_rec = TwccRecorder::default();
    let ns_bwe = median_ns(2_000, |iter| {
        let base_t = iter as i64 * 50_000;
        for j in 0..100i64 {
            bwe.on_sent(bwe_seq, 1200, base_t + j * 500);
            bwe_rec.record(bwe_seq, (base_t + j * 500 + 20_000) as u64);
            bwe_seq = bwe_seq.wrapping_add(1);
        }
        let fb = bwe_rec.feedback(1, 2).unwrap();
        bwe.on_feedback(&fb, base_t + 70_000);
        black_box(bwe.target_bps());
    });
    println!("BWE_100PKT_CYCLE: {ns_bwe:.1} ns/100pkts");
}
