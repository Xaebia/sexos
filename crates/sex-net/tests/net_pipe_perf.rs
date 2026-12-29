// SPDX-License-Identifier: GPL-3.0-only
//! Host micro-benchmark and pipe verification for `sex-net` (`Engine`).
//!
//! Measures end-to-end 1,500-byte Ethernet frame throughput through
//! `submit_frame` + `advance` + `take_frame` with `open_attach` active
//! (covering RX/TX frame queueing, `poll_maintenance`, and `loopback_tx`
//! across both pure-external and mixed loopback/external traffic).

use core::hint::black_box;
use sex_net::{
    Address, DnsMetadata, Engine, OpenBuffers, DNS_BYTES, FLOW_BYTES, MAX_FRAME,
};
use std::time::Instant;

const OUR_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
const PEER_MAC: [u8; 6] = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
const PREFIX6: [u8; 8] = [0xfd, 0x00, 0x00, 0x5e, 0x00, 0x00, 0x00, 0x01];
const PEER_LL6: [u8; 16] = [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
const PEER6: [u8; 16] = [0xfd, 0x00, 0x00, 0x5e, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1];
const OUR6: [u8; 16] = [
    0xfd, 0x00, 0x00, 0x5e, 0, 0, 0, 1, 0x50, 0x54, 0x00, 0xff, 0xfe, 0x12, 0x34, 0x56,
];
const ALL_NODES: [u8; 16] = [0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];

fn inet_checksum(bytes: &[u8]) -> u16 {
    let mut s = 0u32;
    for c in bytes.chunks(2) {
        s += u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]) as u32;
    }
    while s >> 16 != 0 {
        s = (s & 0xffff) + (s >> 16);
    }
    !(s as u16)
}

fn ip6_frame(
    dst_mac: [u8; 6],
    src: [u8; 16],
    dst: [u8; 16],
    next: u8,
    payload: &[u8],
    hop: u8,
) -> Vec<u8> {
    let mut p = payload.to_vec();
    let csum_at = match next {
        58 => 2,
        6 => 16,
        _ => 6,
    };
    p[csum_at..csum_at + 2].fill(0);
    let mut pseudo = Vec::with_capacity(40 + p.len());
    pseudo.extend_from_slice(&src);
    pseudo.extend_from_slice(&dst);
    pseudo.extend_from_slice(&(p.len() as u32).to_be_bytes());
    pseudo.extend_from_slice(&[0, 0, 0, next]);
    pseudo.extend_from_slice(&p);
    let check = inet_checksum(&pseudo);
    p[csum_at..csum_at + 2].copy_from_slice(&check.to_be_bytes());

    let mut frame = Vec::with_capacity(14 + 40 + p.len());
    frame.extend_from_slice(&dst_mac);
    frame.extend_from_slice(&PEER_MAC);
    frame.extend_from_slice(&[0x86, 0xdd, 0x60, 0, 0, 0]);
    frame.extend_from_slice(&(p.len() as u16).to_be_bytes());
    frame.push(next);
    frame.push(hop);
    frame.extend_from_slice(&src);
    frame.extend_from_slice(&dst);
    frame.extend_from_slice(&p);
    frame
}

fn udp6_frame(src: [u8; 16], dst: [u8; 16], sport: u16, dport: u16, body: &[u8]) -> Vec<u8> {
    let mut u = Vec::with_capacity(8 + body.len());
    u.extend_from_slice(&sport.to_be_bytes());
    u.extend_from_slice(&dport.to_be_bytes());
    u.extend_from_slice(&((8 + body.len()) as u16).to_be_bytes());
    u.extend_from_slice(&[0, 0]);
    u.extend_from_slice(body);
    ip6_frame(OUR_MAC, src, dst, 17, &u, 64)
}

fn router_advert_frame() -> Vec<u8> {
    let mut b = vec![134, 0, 0, 0, 64, 0, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1];
    b.extend_from_slice(&PEER_MAC);
    b.extend_from_slice(&[3, 4, 64, 0xc0]);
    b.extend_from_slice(&86400u32.to_be_bytes());
    b.extend_from_slice(&14400u32.to_be_bytes());
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&PREFIX6);
    b.extend_from_slice(&[0; 8]);
    ip6_frame([0x33, 0x33, 0, 0, 0, 1], PEER_LL6, ALL_NODES, 58, &b, 255)
}

fn neighbor_advert_frame(target: [u8; 16], dst: [u8; 16]) -> Vec<u8> {
    let mut na = vec![136, 0, 0, 0, 0xe0, 0, 0, 0];
    na.extend_from_slice(&target);
    na.extend_from_slice(&[2, 1]);
    na.extend_from_slice(&PEER_MAC);
    ip6_frame(OUR_MAC, target, dst, 58, &na, 255)
}

fn setup_open_engine(burst: usize) -> (Engine<'static>, u64, usize) {
    let mut e = Engine::new(
        sex_net_config::Config::CONTROLLED,
        OUR_MAC,
        0,
        0x7365786f735f7769,
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
    )
    .expect("engine init");
    e.open_attach(OpenBuffers {
        dns_rx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 4])),
        dns_rx: Box::leak(Box::new([0; 2048])),
        dns_tx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 4])),
        dns_tx: Box::leak(Box::new([0; 1024])),
    })
    .expect("open_attach");
    e.set_burst_capacity(burst);

    let mut now = 1u64;
    for _ in 0..4 {
        now += 1;
        e.advance(now);
        while e.take_frame().is_some() {}
    }
    e.submit_frame(&router_advert_frame()).unwrap();
    for _ in 0..4 {
        now += 1;
        e.advance(now);
        while e.take_frame().is_some() {}
    }
    assert_eq!(e.open_global6(), Some(OUR6));
    assert_eq!(e.open_router6(), Some(PEER_LL6));

    let sock = e.open_add_udp().unwrap();
    e.open_udp_bind(sock, 9000).unwrap();
    assert_eq!(
        e.open_udp_send(sock, Address::V6(PEER6), 9001, b"seed"),
        Ok(true)
    );
    let mut seed_emitted = false;
    for _ in 0..8 {
        now += 1;
        e.advance(now);
        while let Some(f) = e.take_frame() {
            let b = &f.bytes[..f.length];
            if b.len() >= 78 && b[12..14] == [0x86, 0xdd] && b[20] == 58 && b[54] == 135 {
                let target: [u8; 16] = b[62..78].try_into().unwrap();
                let src: [u8; 16] = b[22..38].try_into().unwrap();
                e.submit_frame(&neighbor_advert_frame(target, src)).unwrap();
            } else if b.len() >= 62 && b[12..14] == [0x86, 0xdd] && b[20] == 17 {
                seed_emitted = true;
            }
        }
    }
    assert!(seed_emitted, "seed UDP packet must be emitted after NA");
    (e, now, sock)
}

fn answer_if_ns(e: &mut Engine<'static>, b: &[u8]) -> bool {
    if b.len() >= 78 && b[12..14] == [0x86, 0xdd] && b[20] == 58 && b[54] == 135 {
        let target: [u8; 16] = b[62..78].try_into().unwrap();
        let src: [u8; 16] = b[22..38].try_into().unwrap();
        let _ = e.submit_frame(&neighbor_advert_frame(target, src));
        true
    } else {
        false
    }
}

fn run_pipe_round(
    e: &mut Engine<'static>,
    now: &mut u64,
    sock: usize,
    rx_frame: &[u8],
    tx_payload: &[u8],
    total_frames: usize,
    burst: usize,
    include_loopback: bool,
) -> (usize, usize, usize) {
    assert_eq!(rx_frame.len(), 1500);
    let mut rx_buf = [0u8; MAX_FRAME];
    let mut rx_delivered = 0usize;
    let mut tx_emitted = 0usize;
    let mut lb_delivered = 0usize;
    let mut remaining = total_frames;

    while remaining > 0 {
        let batch = remaining.min(burst);
        for _ in 0..batch {
            e.submit_frame(black_box(rx_frame)).unwrap();
        }
        *now += 1;
        e.advance(*now);
        while let Ok(Some((_, _, n))) = e.open_udp_receive(sock, &mut rx_buf) {
            black_box(rx_buf[0]);
            if n == tx_payload.len() {
                rx_delivered += 1;
            }
        }

        let mut want_ext = 0usize;
        let mut want_lb = 0usize;
        for i in 0..batch {
            let is_lb = include_loopback && i == 0;
            let (dst, dport) = if is_lb {
                want_lb += 1;
                (Address::V6(OUR6), 9000)
            } else {
                want_ext += 1;
                (Address::V6(PEER6), 9001)
            };
            assert_eq!(
                e.open_udp_send(sock, dst, dport, black_box(tx_payload)),
                Ok(true)
            );
        }

        let mut got_ext = 0usize;
        let mut got_lb = 0usize;
        let mut guard = 0usize;
        while got_ext < want_ext || got_lb < want_lb {
            guard += 1;
            assert!(guard <= batch + 8, "egress stalled: got_ext={got_ext}/{want_ext} got_lb={got_lb}/{want_lb}");
            *now += 1;
            e.advance(*now);
            while let Some(frame) = e.take_frame() {
                let b = &frame.bytes[..frame.length];
                if answer_if_ns(e, b) {
                    continue;
                }
                if b.len() == 1500 && b[12..14] == [0x86, 0xdd] && b[20] == 17 {
                    black_box(b[62]);
                    got_ext += 1;
                }
            }
            while let Ok(Some((_, _, n))) = e.open_udp_receive(sock, &mut rx_buf) {
                black_box(rx_buf[0]);
                if n == tx_payload.len() {
                    got_lb += 1;
                }
            }
        }
        tx_emitted += got_ext;
        lb_delivered += got_lb;
        remaining -= batch;
    }
    (rx_delivered, tx_emitted, lb_delivered)
}

#[test]
fn bench_engine_pipe_10k_1500b_frames() {
    const TOTAL_FRAMES: usize = 10_000;
    const BURST: usize = 32;
    const PAYLOAD_LEN: usize = 1500 - 14 - 40 - 8; // 1438 B -> exact 1500 B Ethernet frame
    const ROUNDS: usize = 5;

    let tx_payload: Vec<u8> = (0..PAYLOAD_LEN)
        .map(|i| (i.wrapping_mul(31) ^ 0x5a) as u8)
        .collect();
    let rx_frame = udp6_frame(PEER6, OUR6, 9001, 9000, &tx_payload);
    assert_eq!(rx_frame.len(), 1500);

    let (mut e, mut now, sock) = setup_open_engine(64);

    // Warmup
    let (w_rx, w_tx, w_lb) =
        run_pipe_round(&mut e, &mut now, sock, &rx_frame, &tx_payload, 512, BURST, false);
    assert_eq!((w_rx, w_tx, w_lb), (512, 512, 0));

    // Measured burst-32 external rounds (10,000 RX + 10,000 TX = 20,000 x 1,500 B frames per round)
    let mut burst_ns = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        let (rx_n, tx_n, lb_n) = run_pipe_round(
            &mut e,
            &mut now,
            sock,
            &rx_frame,
            &tx_payload,
            TOTAL_FRAMES,
            BURST,
            false,
        );
        let dt = t0.elapsed();
        assert_eq!((rx_n, tx_n, lb_n), (TOTAL_FRAMES, TOTAL_FRAMES, 0));
        burst_ns.push(dt.as_nanos() as f64 / (rx_n + tx_n) as f64);
    }
    burst_ns.sort_by(|a, b| a.total_cmp(b));
    let b_min = burst_ns[0];
    let b_p50 = burst_ns[ROUNDS / 2];
    let b_p99 = burst_ns[ROUNDS - 1];
    let b_mib_s = (1500.0 / (b_p50 * 1e-9)) / (1024.0 * 1024.0);

    // Measured burst-1 (1 RX + 1 TX per advance) rounds to isolate per-frame overhead
    let mut single_ns = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        let (rx_n, tx_n, lb_n) = run_pipe_round(
            &mut e,
            &mut now,
            sock,
            &rx_frame,
            &tx_payload,
            2_000,
            1,
            false,
        );
        let dt = t0.elapsed();
        assert_eq!((rx_n, tx_n, lb_n), (2_000, 2_000, 0));
        single_ns.push(dt.as_nanos() as f64 / (rx_n + tx_n) as f64);
    }
    single_ns.sort_by(|a, b| a.total_cmp(b));
    let s_p50 = single_ns[ROUNDS / 2];
    let s_mib_s = (1500.0 / (s_p50 * 1e-9)) / (1024.0 * 1024.0);

    // Mixed loopback + external round (verifies loopback correctness + non-loopback skip)
    let t0 = Instant::now();
    let (mix_rx, mix_tx, mix_lb) =
        run_pipe_round(&mut e, &mut now, sock, &rx_frame, &tx_payload, 2048, BURST, true);
    let mix_dt = t0.elapsed();
    assert_eq!(mix_rx, 2048);
    assert_eq!(mix_lb, 2048 / BURST);
    assert_eq!(mix_tx, 2048 - (2048 / BURST));
    let mix_ns = mix_dt.as_nanos() as f64 / (mix_rx + mix_tx + mix_lb) as f64;
    let looped = e.loopback_counts();
    assert!(
        looped[1] >= (2048 / BURST) as u64,
        "loopback frames must be delivered locally"
    );
    assert!(
        looped[3] >= (TOTAL_FRAMES * ROUNDS) as u64,
        "external frames must be counted"
    );

    println!(
        "[sex-net.pipe.perf] burst32_1500b: min={:.1} p50={:.1} p99={:.1} ns/frame ({:.2} MiB/s) | single_1500b: p50={:.1} ns/frame ({:.2} MiB/s) | mixed_lb={:.1} ns/frame looped={:?}",
        b_min, b_p50, b_p99, b_mib_s, s_p50, s_mib_s, mix_ns, looped
    );
}

#[test]
fn zero_copy_tx_peek_and_consume_matches_fifo_and_benchmarks_wifi_path() {
    const TOTAL_FRAMES: usize = 10_000;
    const BURST: usize = 32;
    const PAYLOAD_LEN: usize = 1500 - 14 - 40 - 8;
    const ROUNDS: usize = 5;

    let tx_payload: Vec<u8> = (0..PAYLOAD_LEN)
        .map(|i| (i.wrapping_mul(19) ^ 0xa5) as u8)
        .collect();
    let rx_frame = udp6_frame(PEER6, OUR6, 9001, 9000, &tx_payload);
    let (mut e, mut now, sock) = setup_open_engine(64);
    let mut rx_buf = [0u8; MAX_FRAME];

    let mut run_zero_copy = |total: usize| -> (usize, usize) {
        let mut rx_n = 0usize;
        let mut tx_n = 0usize;
        let mut rem = total;
        while rem > 0 {
            let batch = rem.min(BURST);
            for _ in 0..batch {
                e.submit_frame(black_box(&rx_frame)).unwrap();
            }
            now += 1;
            e.advance(now);
            while let Ok(Some((_, _, n))) = e.open_udp_receive(sock, &mut rx_buf) {
                black_box(rx_buf[0]);
                if n == PAYLOAD_LEN {
                    rx_n += 1;
                }
            }
            for _ in 0..batch {
                assert_eq!(
                    e.open_udp_send(sock, Address::V6(PEER6), 9001, black_box(&tx_payload)),
                    Ok(true)
                );
            }
            now += 1;
            e.advance(now);
            // Zero-copy batch drain mirroring `servers/sexnet/src/main.rs` Wi-Fi TX path.
            let mut got = 0usize;
            while e.tx_queued() > 0 {
                let mut count = 0usize;
                let mut ns_frame: Option<Vec<u8>> = None;
                while count < 16 {
                    let Some(frame) = e.peek_tx_frame(count) else { break };
                    let b = &frame.bytes[..frame.length];
                    if b.len() >= 78 && b[12..14] == [0x86, 0xdd] && b[20] == 58 && b[54] == 135 {
                        ns_frame = Some(b.to_vec());
                        break;
                    }
                    if b.len() == 1500 && b[12..14] == [0x86, 0xdd] && b[20] == 17 {
                        black_box(b[62]);
                        got += 1;
                    }
                    count += 1;
                }
                if count > 0 {
                    assert_eq!(e.consume_tx_frames(count), count);
                }
                if let Some(ns) = ns_frame {
                    assert_eq!(e.consume_tx_frames(1), 1);
                    answer_if_ns(&mut e, &ns);
                } else if count == 0 {
                    break;
                }
            }
            assert_eq!(got, batch, "single burst advance must emit full batch");
            tx_n += got;
            rem -= batch;
        }
        (rx_n, tx_n)
    };

    // Warmup
    assert_eq!(run_zero_copy(512), (512, 512));

    let mut samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        let (rx_n, tx_n) = run_zero_copy(TOTAL_FRAMES);
        let dt = t0.elapsed();
        assert_eq!((rx_n, tx_n), (TOTAL_FRAMES, TOTAL_FRAMES));
        samples.push(dt.as_nanos() as f64 / (rx_n + tx_n) as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let p50 = samples[ROUNDS / 2];
    let mib_s = (1500.0 / (p50 * 1e-9)) / (1024.0 * 1024.0);
    println!(
        "[sex-net.pipe.perf] zerocopy_batch16_1500b: min={:.1} p50={:.1} p99={:.1} ns/frame ({:.2} MiB/s)",
        samples[0],
        p50,
        samples[ROUNDS - 1],
        mib_s
    );
}
