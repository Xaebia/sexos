// SPDX-License-Identifier: GPL-3.0-only
//! Wire-exact parity, security regression, and release benchmarks for `sex-srtp`.

use sex_srtp::{Context, Error, Profile};
use std::hint::black_box;
use std::time::Instant;

const CM_KEY: [u8; 16] = [
    0xe1, 0xf9, 0x7a, 0x0d, 0x3e, 0x01, 0x8b, 0xe0, 0xd6, 0x4f, 0xa3, 0x2c, 0x06, 0xde, 0x41, 0x39,
];
const CM_SALT: [u8; 14] = [
    0x0e, 0xc6, 0x75, 0xad, 0x49, 0x8a, 0xfe, 0xeb, 0xb6, 0x96, 0x0b, 0x3a, 0xab, 0xe6,
];
const GCM_KEY: [u8; 16] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
];
const GCM_SALT: [u8; 12] = [
    0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xab,
];

const PROFILES: [Profile; 3] = [
    Profile::Aes128CmHmacSha1_80,
    Profile::Aes128CmHmacSha1_32,
    Profile::AeadAes128Gcm,
];

fn make_ctx(p: Profile) -> Context {
    if p == Profile::AeadAes128Gcm {
        Context::new(p, &GCM_KEY, &GCM_SALT).unwrap()
    } else {
        Context::new(p, &CM_KEY, &CM_SALT).unwrap()
    }
}

fn make_rtp(seq: u16, ssrc: u32, payload_len: usize) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(12 + payload_len);
    pkt.extend_from_slice(&[0x80, 96]);
    pkt.extend_from_slice(&seq.to_be_bytes());
    pkt.extend_from_slice(&((seq as u32).wrapping_mul(3000)).to_be_bytes());
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    pkt.extend((0..payload_len).map(|i| (i as u8).wrapping_mul(17).wrapping_add(seq as u8)));
    pkt
}

fn make_rtcp(ssrc: u32, payload_len: usize) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(8 + payload_len);
    pkt.extend_from_slice(&[0x81, 0xc8, 0x00, 0x0b]);
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    pkt.extend((0..payload_len).map(|i| (i as u8).wrapping_mul(13).wrapping_add(0x33)));
    pkt
}

#[test]
fn in_place_and_slice_apis_wire_exact_parity_all_lengths() {
    // Cover AES-CM 4/8-block remainder cases (0..129) AND SHA-1 64-byte padding/ROC boundaries (40..68).
    let lengths = [
        0usize, 1, 15, 16, 17, 31, 32, 40, 44, 47, 48, 49, 50, 51, 52, 53, 55, 56, 63, 64, 65,
        111, 112, 127, 128, 129, 160, 1200,
    ];
    for p in PROFILES {
        let mut tx_alloc = make_ctx(p);
        let mut tx_inplace = make_ctx(p);
        let mut tx_slice = make_ctx(p);
        let mut tx_into = make_ctx(p);

        let mut rx_alloc = make_ctx(p);
        let mut rx_inplace = make_ctx(p);
        let mut rx_slice = make_ctx(p);
        let mut rx_into = make_ctx(p);

        let mut reusable = Vec::with_capacity(1400);
        let mut reusable_rx = Vec::with_capacity(1400);

        for (idx, &len) in lengths.iter().enumerate() {
            let seq = (idx as u16).wrapping_add(10);
            let rtp = make_rtp(seq, 0xcafe_babe, len);

            let wire_alloc = tx_alloc.protect_rtp(&rtp).unwrap();

            let mut buf_ip = rtp.clone();
            tx_inplace.protect_rtp_in_place(&mut buf_ip).unwrap();
            assert_eq!(buf_ip, wire_alloc, "protect_rtp_in_place mismatch {p:?} len={len}");

            tx_into.protect_rtp_into(&rtp, &mut reusable).unwrap();
            assert_eq!(reusable, wire_alloc, "protect_rtp_into mismatch {p:?} len={len}");

            let mut buf_sl = vec![0u8; rtp.len() + p.rtp_overhead()];
            buf_sl[..rtp.len()].copy_from_slice(&rtp);
            let new_len = tx_slice.protect_rtp_slice(&mut buf_sl, rtp.len()).unwrap();
            assert_eq!(&buf_sl[..new_len], wire_alloc.as_slice(), "protect_rtp_slice mismatch {p:?} len={len}");

            // Unprotect parity
            assert_eq!(rx_alloc.unprotect_rtp(&wire_alloc).unwrap(), rtp);

            let mut dec_ip = wire_alloc.clone();
            rx_inplace.unprotect_rtp_in_place(&mut dec_ip).unwrap();
            assert_eq!(dec_ip, rtp);

            rx_into.unprotect_rtp_into(&wire_alloc, &mut reusable_rx).unwrap();
            assert_eq!(reusable_rx, rtp);

            let mut dec_sl = wire_alloc.clone();
            let plain_len = rx_slice.unprotect_rtp_slice(&mut dec_sl).unwrap();
            assert_eq!(&dec_sl[..plain_len], rtp.as_slice());
        }

        // RTCP parity across all lengths
        for &len in &[0usize, 1, 16, 48, 52, 56, 60, 64, 128, 300] {
            let rtcp = make_rtcp(0x0102_0304, len);
            let wire_alloc = tx_alloc.protect_rtcp(&rtcp).unwrap();

            let mut buf_ip = rtcp.clone();
            tx_inplace.protect_rtcp_in_place(&mut buf_ip).unwrap();
            assert_eq!(buf_ip, wire_alloc, "protect_rtcp_in_place mismatch {p:?} len={len}");

            let mut buf_sl = vec![0u8; rtcp.len() + p.rtcp_overhead()];
            buf_sl[..rtcp.len()].copy_from_slice(&rtcp);
            let new_len = tx_slice.protect_rtcp_slice(&mut buf_sl, rtcp.len()).unwrap();
            assert_eq!(&buf_sl[..new_len], wire_alloc.as_slice());

            assert_eq!(rx_alloc.unprotect_rtcp(&wire_alloc).unwrap(), rtcp);

            let mut dec_ip = wire_alloc.clone();
            rx_inplace.unprotect_rtcp_in_place(&mut dec_ip).unwrap();
            assert_eq!(dec_ip, rtcp);

            let mut dec_sl = wire_alloc.clone();
            let plain_len = rx_slice.unprotect_rtcp_slice(&mut dec_sl).unwrap();
            assert_eq!(&dec_sl[..plain_len], rtcp.as_slice());
        }
    }
}

#[test]
fn inline_cache_to_overflow_and_inplace_security_invariants() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);

        // Exercise inline cache slots 0..4 and seamless spillover into overflow BTreeMap.
        for ssrc in 1..=12u32 {
            let mut pkt = make_rtp(1, ssrc, 48);
            tx.protect_rtp_in_place(&mut pkt).unwrap();
            let saved = pkt.clone();

            // Tampered tag must fail without mutating replay window or plaintext (for CM).
            let mut tampered = pkt.clone();
            let last = tampered.len() - 1;
            tampered[last] ^= 0x01;
            let tampered_before = tampered.clone();
            assert_eq!(rx.unprotect_rtp_slice(&mut tampered), Err(Error::Auth));
            if p != Profile::AeadAes128Gcm {
                assert_eq!(tampered, tampered_before, "CM auth failure must not mutate buffer");
            }

            // Valid packet still opens cleanly, then replay is rejected.
            rx.unprotect_rtp_in_place(&mut pkt).unwrap();
            assert_eq!(pkt, make_rtp(1, ssrc, 48));
            let mut replay = saved;
            assert_eq!(rx.unprotect_rtp_in_place(&mut replay), Err(Error::Replay));
        }

        // Undersized slice buffer must return Err(Error::Malformed) without advancing state.
        let rtp2 = make_rtp(2, 1, 32);
        let mut too_small = vec![0u8; rtp2.len() + p.rtp_overhead() - 1];
        too_small[..rtp2.len()].copy_from_slice(&rtp2);
        assert_eq!(tx.protect_rtp_slice(&mut too_small, rtp2.len()), Err(Error::Malformed));
        // Seq 2 must STILL be accepted when a properly sized buffer is provided!
        let ok = tx.protect_rtp(&rtp2).unwrap();
        assert_eq!(rx.unprotect_rtp(&ok).unwrap(), rtp2);

        // Undersized RTCP slice must not advance rtcp_next.
        let rtcp = make_rtcp(1, 24);
        let mut rtcp_small = vec![0u8; rtcp.len() + p.rtcp_overhead() - 1];
        rtcp_small[..rtcp.len()].copy_from_slice(&rtcp);
        assert_eq!(tx.protect_rtcp_slice(&mut rtcp_small, rtcp.len()), Err(Error::Malformed));
        let srtcp = tx.protect_rtcp(&rtcp).unwrap();
        assert_eq!(rx.unprotect_rtcp(&srtcp).unwrap(), rtcp);
    }
}

fn median_ns(iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..500 {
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
fn bench_srtp_in_place_perf() {
    let iters = 5_000usize;
    let total = 500 + 7 * iters;
    for &payload_len in &[160usize, 1200usize] {
        for p in PROFILES {
            let mut tx = make_ctx(p);
            let mut rx = make_ctx(p);
            let base = make_rtp(0, 0x0102_0304, payload_len);
            let mut buf = vec![0u8; base.len() + p.rtp_overhead()];
            let mut seq = 0u16;
            let ns_prot_slice = median_ns(iters, |_| {
                buf[..base.len()].copy_from_slice(&base);
                buf[2..4].copy_from_slice(&seq.to_be_bytes());
                seq = seq.wrapping_add(1);
                let n = tx.protect_rtp_slice(black_box(&mut buf), base.len()).unwrap();
                black_box(n);
            });

            let mut tx_pre = make_ctx(p);
            let mut prebuilt: Vec<Vec<u8>> = (0..total)
                .map(|i| {
                    let mut pbuf = base.clone();
                    pbuf[2..4].copy_from_slice(&(i as u16).to_be_bytes());
                    tx_pre.protect_rtp(&pbuf).unwrap()
                })
                .collect();
            let mut idx = 0usize;
            let ns_unprot_slice = median_ns(iters, |_| {
                let n = rx.unprotect_rtp_slice(black_box(&mut prebuilt[idx])).unwrap();
                idx += 1;
                black_box(n);
            });
            let mib_p = (payload_len as f64 / (1024.0 * 1024.0)) / (ns_prot_slice * 1e-9);
            let mib_u = (payload_len as f64 / (1024.0 * 1024.0)) / (ns_unprot_slice * 1e-9);
            println!(
                "INPLACE_RTP {p:?} {payload_len}B: protect={ns_prot_slice:.1} ns/pkt ({mib_p:.1} MiB/s), unprotect={ns_unprot_slice:.1} ns/pkt ({mib_u:.1} MiB/s)"
            );
        }
    }
}
