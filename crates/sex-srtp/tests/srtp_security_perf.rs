// SPDX-License-Identifier: GPL-3.0-only
//! Security regression tests and release micro-benchmarks for `sex-srtp`.

use sex_srtp::{rtp_header_len, Context, Error, Profile, ReplayWindow};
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
    pkt.extend((0..payload_len).map(|i| (i as u8).wrapping_add(seq as u8)));
    pkt
}

fn make_rtcp(ssrc: u32, payload_len: usize) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(8 + payload_len);
    pkt.extend_from_slice(&[0x81, 0xc8, 0x00, 0x0b]);
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    pkt.extend((0..payload_len).map(|i| (i as u8).wrapping_mul(3).wrapping_add(0x5a)));
    pkt
}

#[test]
fn pre_auth_rtp_flood_does_not_insert_streams() {
    for p in PROFILES {
        let mut rx = make_ctx(p);
        for ssrc in 0..2000u32 {
            let mut forged = make_rtp(1, ssrc, 32);
            forged.resize(forged.len() + p.rtp_overhead(), 0xff);
            assert_eq!(rx.unprotect_rtp(&forged), Err(Error::Auth), "{p:?} ssrc {ssrc}");
            assert_eq!(rx.roc(ssrc), None, "{p:?} pre-auth inserted ssrc {ssrc}");
        }
        // Legitimate stream still works cleanly after forged flood.
        let mut tx = make_ctx(p);
        let good = tx.protect_rtp(&make_rtp(1, 0x1234, 32)).unwrap();
        assert_eq!(rx.unprotect_rtp(&good).unwrap(), make_rtp(1, 0x1234, 32));
        assert_eq!(rx.roc(0x1234), Some(0));
    }
}

#[test]
fn pre_auth_rtcp_flood_does_not_insert_streams() {
    for p in PROFILES {
        let mut rx = make_ctx(p);
        for ssrc in 0..2000u32 {
            let mut forged = make_rtcp(ssrc, 24);
            forged.resize(forged.len() + p.rtcp_overhead(), 0x80);
            assert_eq!(rx.unprotect_rtcp(&forged), Err(Error::Auth), "{p:?} ssrc {ssrc}");
            assert_eq!(rx.roc(ssrc), None, "{p:?} pre-auth inserted ssrc {ssrc}");
        }
    }
}

#[test]
fn roc_zero_underflow_rejected() {
    for p in PROFILES {
        // RX: establish roc = 0, s_l = 10; then present a validly signed packet at roc = u32::MAX, seq = 40000.
        let mut tx_init = make_ctx(p);
        let mut rx = make_ctx(p);
        let p10 = tx_init.protect_rtp(&make_rtp(10, 42, 16)).unwrap();
        rx.unprotect_rtp(&p10).unwrap();
        assert_eq!(rx.roc(42), Some(0));

        let mut tx_wrap = make_ctx(p);
        tx_wrap.set_roc(42, u32::MAX);
        let p40k = tx_wrap.protect_rtp(&make_rtp(40_000, 42, 16)).unwrap();
        assert_eq!(
            rx.unprotect_rtp(&p40k),
            Err(Error::IndexExhausted),
            "{p:?} RX accepted ROC 0 underflow as u32::MAX"
        );
        assert_eq!(rx.roc(42), Some(0), "{p:?} RX corrupted ROC");

        // TX: protect seq = 10 at roc = 0, then seq = 40000 must fail instead of wrapping ROC to u32::MAX.
        assert_eq!(
            tx_init.protect_rtp(&make_rtp(40_000, 42, 16)),
            Err(Error::IndexExhausted),
            "{p:?} TX wrapped ROC 0"
        );
        assert_eq!(tx_init.roc(42), Some(0), "{p:?} TX corrupted ROC");

        // Boundary per RFC 3711 Appendix A: s_l = 0, roc = 0 -> seq = 32768 stays roc 0; seq = 32769 underflows.
        let mut tx_b = make_ctx(p);
        let mut rx_b = make_ctx(p);
        let p0 = tx_b.protect_rtp(&make_rtp(0, 77, 16)).unwrap();
        rx_b.unprotect_rtp(&p0).unwrap();
        let p32768 = tx_b.protect_rtp(&make_rtp(32_768, 77, 16)).unwrap();
        assert_eq!(rx_b.unprotect_rtp(&p32768).unwrap(), make_rtp(32_768, 77, 16));
        assert_eq!(rx_b.roc(77), Some(0));

        let mut tx_b2 = make_ctx(p);
        let mut rx_b2 = make_ctx(p);
        let p0b = tx_b2.protect_rtp(&make_rtp(0, 78, 16)).unwrap();
        rx_b2.unprotect_rtp(&p0b).unwrap();
        assert_eq!(
            tx_b2.protect_rtp(&make_rtp(32_769, 78, 16)),
            Err(Error::IndexExhausted),
            "{p:?} TX boundary 32769"
        );
        let mut tx_b2_fake = make_ctx(p);
        tx_b2_fake.set_roc(78, u32::MAX);
        let p32769 = tx_b2_fake.protect_rtp(&make_rtp(32_769, 78, 16)).unwrap();
        assert_eq!(
            rx_b2.unprotect_rtp(&p32769),
            Err(Error::IndexExhausted),
            "{p:?} RX boundary 32769"
        );
        assert_eq!(rx_b2.roc(78), Some(0));
    }
}

#[test]
fn roc_max_overflow_rejected() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);
        tx.set_roc(99, u32::MAX);
        rx.set_roc(99, u32::MAX);
        let p_hi = tx.protect_rtp(&make_rtp(65_530, 99, 16)).unwrap();
        rx.unprotect_rtp(&p_hi).unwrap();
        assert_eq!(tx.roc(99), Some(u32::MAX));
        assert_eq!(rx.roc(99), Some(u32::MAX));

        // TX must not wrap u32::MAX -> 0.
        assert_eq!(
            tx.protect_rtp(&make_rtp(3, 99, 16)),
            Err(Error::IndexExhausted),
            "{p:?} TX wrapped ROC u32::MAX"
        );
        assert_eq!(tx.roc(99), Some(u32::MAX));

        // RX must not wrap u32::MAX -> 0.
        let mut tx_zero = make_ctx(p);
        let p_zero = tx_zero.protect_rtp(&make_rtp(3, 99, 16)).unwrap();
        assert_eq!(
            rx.unprotect_rtp(&p_zero),
            Err(Error::IndexExhausted),
            "{p:?} RX wrapped ROC u32::MAX"
        );
        assert_eq!(rx.roc(99), Some(u32::MAX));

        // Boundary: s_l = 32768 -> seq = 0 does not increment ROC (rejected as stale TX replay);
        // s_l = 32769 -> seq = 0 overflows ROC u32::MAX (IndexExhausted).
        let mut tx_b = make_ctx(p);
        tx_b.set_roc(100, u32::MAX);
        assert!(tx_b.protect_rtp(&make_rtp(32_768, 100, 16)).is_ok());
        assert_eq!(
            tx_b.protect_rtp(&make_rtp(0, 100, 16)),
            Err(Error::Replay),
            "{p:?} TX boundary 32768->0 must not reuse stale index"
        );
        assert_eq!(tx_b.roc(100), Some(u32::MAX));

        let mut tx_b2 = make_ctx(p);
        tx_b2.set_roc(101, u32::MAX);
        assert!(tx_b2.protect_rtp(&make_rtp(32_769, 101, 16)).is_ok());
        assert_eq!(
            tx_b2.protect_rtp(&make_rtp(0, 101, 16)),
            Err(Error::IndexExhausted),
            "{p:?} TX boundary 32769->0"
        );
        assert_eq!(tx_b2.roc(101), Some(u32::MAX));
    }
}

#[test]
fn srtcp_index_exhaustion_rejected() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);
        tx.first_srtcp_index = 0x7fff_ffff;
        let last = tx.protect_rtcp(&make_rtcp(55, 16)).unwrap();
        let word_at = if p == Profile::AeadAes128Gcm { last.len() - 4 } else { last.len() - 14 };
        let word = u32::from_be_bytes(last[word_at..word_at + 4].try_into().unwrap());
        assert_eq!(word, 0xffff_ffff, "{p:?} expected E=1, index=0x7fff_ffff");
        assert_eq!(rx.unprotect_rtcp(&last).unwrap(), make_rtcp(55, 16));

        // Next SRTCP packet MUST fail instead of wrapping to index 0.
        assert_eq!(
            tx.protect_rtcp(&make_rtcp(55, 16)),
            Err(Error::IndexExhausted),
            "{p:?} SRTCP silently wrapped"
        );

        // Starting past 31-bit index space must also fail immediately.
        let mut tx_bad = make_ctx(p);
        tx_bad.first_srtcp_index = 0x8000_0000;
        assert_eq!(
            tx_bad.protect_rtcp(&make_rtcp(56, 16)),
            Err(Error::IndexExhausted),
            "{p:?} SRTCP masked index"
        );
    }
}

#[test]
fn stream_limit_bounds_authenticated_ssrcs() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);
        for ssrc in 0..1024u32 {
            let srtp = tx.protect_rtp(&make_rtp(1, ssrc, 16)).unwrap();
            assert_eq!(rx.unprotect_rtp(&srtp).unwrap(), make_rtp(1, ssrc, 16));
        }
        assert_eq!(tx.protect_rtp(&make_rtp(1, 1024, 16)), Err(Error::StreamLimit));
        assert_eq!(tx.protect_rtcp(&make_rtcp(1024, 16)), Err(Error::StreamLimit));
        let mut tx_extra = make_ctx(p);
        let extra_rtp = tx_extra.protect_rtp(&make_rtp(1, 1024, 16)).unwrap();
        let extra_rtcp = tx_extra.protect_rtcp(&make_rtcp(1024, 16)).unwrap();
        assert_eq!(rx.unprotect_rtp(&extra_rtp), Err(Error::StreamLimit));
        assert_eq!(rx.unprotect_rtcp(&extra_rtcp), Err(Error::StreamLimit));
        assert_eq!(rx.roc(1024), None);

        // Existing tracked SSRCs keep flowing normally.
        let next = tx.protect_rtp(&make_rtp(2, 0, 16)).unwrap();
        assert_eq!(rx.unprotect_rtp(&next).unwrap(), make_rtp(2, 0, 16));
    }
}

#[test]
fn protect_rtp_rejects_nonce_reuse_and_backward_jump() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let pkt10 = make_rtp(10, 0xaaaa, 16);
        assert!(tx.protect_rtp(&pkt10).is_ok());
        assert_eq!(tx.protect_rtp(&pkt10), Err(Error::Replay), "{p:?} duplicate (ssrc, seq)");

        // Unsent seq within the 64-packet window is allowed once, then rejected.
        let pkt9 = make_rtp(9, 0xaaaa, 16);
        assert!(tx.protect_rtp(&pkt9).is_ok());
        assert_eq!(tx.protect_rtp(&pkt9), Err(Error::Replay), "{p:?} reordered duplicate");

        // Backward jump >= 64 packets behind top must be rejected so no nonce can ever repeat.
        assert!(tx.protect_rtp(&make_rtp(100, 0xaaaa, 16)).is_ok());
        assert_eq!(
            tx.protect_rtp(&make_rtp(36, 0xaaaa, 16)),
            Err(Error::Replay),
            "{p:?} backward jump >= 64"
        );

        // Terminal 48-bit index (u32::MAX, 65535) may only be sent once.
        let mut tx_end = make_ctx(p);
        tx_end.set_roc(0xbbbb, u32::MAX);
        let last = make_rtp(65_535, 0xbbbb, 16);
        assert!(tx_end.protect_rtp(&last).is_ok());
        assert_eq!(
            tx_end.protect_rtp(&last),
            Err(Error::Replay),
            "{p:?} repeat at (u32::MAX, 65535)"
        );
    }
}

#[test]
fn cm_payload_limit_prevents_counter_carry() {
    const MAX_CM_PAYLOAD: usize = 1 << 20;
    for p in [Profile::Aes128CmHmacSha1_80, Profile::Aes128CmHmacSha1_32] {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);

        // Exact 1 MiB payload fits in the 16-bit AES-CM block counter (0..=0xffff).
        let ok_rtp = make_rtp(1, 0x5555, MAX_CM_PAYLOAD);
        let srtp = tx.protect_rtp(&ok_rtp).unwrap();
        assert_eq!(rx.unprotect_rtp(&srtp).unwrap(), ok_rtp);

        let over_rtp = make_rtp(2, 0x5555, MAX_CM_PAYLOAD + 1);
        assert_eq!(tx.protect_rtp(&over_rtp), Err(Error::Malformed), "{p:?} protect_rtp > 1MiB");
        let mut fake_srtp = over_rtp.clone();
        fake_srtp.resize(fake_srtp.len() + p.rtp_overhead(), 0);
        assert_eq!(rx.unprotect_rtp(&fake_srtp), Err(Error::Malformed), "{p:?} unprotect_rtp > 1MiB");

        // Exact 1 MiB encrypted RTCP payload succeeds; +1 fails without advancing index.
        let ok_rtcp = make_rtcp(0x5555, MAX_CM_PAYLOAD);
        let srtcp = tx.protect_rtcp(&ok_rtcp).unwrap();
        assert_eq!(rx.unprotect_rtcp(&srtcp).unwrap(), ok_rtcp);

        let over_rtcp = make_rtcp(0x5555, MAX_CM_PAYLOAD + 1);
        assert_eq!(tx.protect_rtcp(&over_rtcp), Err(Error::Malformed), "{p:?} protect_rtcp > 1MiB");
        let mut fake_srtcp = over_rtcp;
        // RFC 3711 CM SRTCP trailer: 4-byte E|index word followed by 10-byte auth tag.
        fake_srtcp.extend_from_slice(&0x8000_0001u32.to_be_bytes());
        fake_srtcp.extend_from_slice(&[0u8; 10]);
        assert_eq!(
            rx.unprotect_rtcp(&fake_srtcp),
            Err(Error::Malformed),
            "{p:?} unprotect_rtcp > 1MiB"
        );
    }
}

#[test]
fn set_roc_preserves_first_srtcp_index() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        tx.first_srtcp_index = 1;
        tx.set_roc(88, 5);
        let srtcp = tx.protect_rtcp(&make_rtcp(88, 16)).unwrap();
        let word_at = if p == Profile::AeadAes128Gcm { srtcp.len() - 4 } else { srtcp.len() - 14 };
        let word = u32::from_be_bytes(srtcp[word_at..word_at + 4].try_into().unwrap());
        assert_eq!(word, 0x8000_0001, "{p:?} set_roc clobbered first_srtcp_index");
    }
}

#[test]
fn truncated_and_malformed_packets_no_panic() {
    for p in PROFILES {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);
        for len in 0..40 {
            let pkt = vec![0x80u8; len];
            let _ = rtp_header_len(&pkt);
            let _ = tx.protect_rtp(&pkt);
            let _ = rx.unprotect_rtp(&pkt);
            let _ = tx.protect_rtcp(&pkt);
            let _ = rx.unprotect_rtcp(&pkt);
        }
        // Version != 2, huge CSRC/extension claims.
        let mut bad_ver = make_rtp(1, 1, 16);
        bad_ver[0] = 0x40;
        assert_eq!(rtp_header_len(&bad_ver), Err(Error::Malformed));
        assert_eq!(tx.protect_rtp(&bad_ver), Err(Error::Malformed));
        assert_eq!(rx.unprotect_rtp(&bad_ver), Err(Error::Malformed));

        let mut bad_ext = make_rtp(1, 1, 16);
        bad_ext[0] = 0x9f; // V=2, X=1, CC=15
        bad_ext.extend_from_slice(&[0xff; 64]);
        assert_eq!(rtp_header_len(&bad_ext), Err(Error::Malformed));
    }
}

#[test]
fn replay_window_edge_cases() {
    let mut rw = ReplayWindow::default();
    assert!(rw.check(0));
    rw.accept(0);
    assert!(!rw.check(0));
    assert!(rw.check(63));
    rw.accept(63);
    assert!(!rw.check(0));
    assert!(rw.check(1));
    rw.accept(64);
    assert!(!rw.check(0));
    assert!(rw.check(1));
    rw.accept(u64::MAX - 1);
    assert!(rw.check(u64::MAX));
    rw.accept(u64::MAX);
    assert!(!rw.check(u64::MAX));
    assert!(rw.check(u64::MAX - 63));
    assert!(!rw.check(u64::MAX - 64));
}

fn median_ns_per_iter(iters: usize, mut f: impl FnMut(usize)) -> f64 {
    // Warmup
    for i in 0..500 {
        f(i);
    }
    let mut samples = Vec::with_capacity(7);
    for _ in 0..7 {
        let start = Instant::now();
        for i in 0..iters {
            f(i);
        }
        let elapsed = start.elapsed().as_nanos() as f64;
        samples.push(elapsed / iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
#[ignore]
fn bench_srtp_throughput() {
    let iters = 5_000usize;
    let total = 500 + 7 * iters;
    for &payload_len in &[160usize, 1200usize] {
        for p in PROFILES {
            let mut tx = make_ctx(p);
            let mut rx = make_ctx(p);
            let mut pkt = make_rtp(0, 0x0102_0304, payload_len);
            let mut seq = 0u16;
            let ns_prot = median_ns_per_iter(iters, |_| {
                pkt[2..4].copy_from_slice(&seq.to_be_bytes());
                seq = seq.wrapping_add(1);
                let out = tx.protect_rtp(black_box(&pkt)).unwrap();
                black_box(out);
            });
            let mut tx_pre = make_ctx(p);
            let prebuilt: Vec<Vec<u8>> = (0..total)
                .map(|i| {
                    let mut pbuf = pkt.clone();
                    pbuf[2..4].copy_from_slice(&(i as u16).to_be_bytes());
                    tx_pre.protect_rtp(&pbuf).unwrap()
                })
                .collect();
            let mut pkt_idx = 0usize;
            let ns_unprot = median_ns_per_iter(iters, |_| {
                let out = rx.unprotect_rtp(black_box(&prebuilt[pkt_idx])).unwrap();
                pkt_idx += 1;
                black_box(out);
            });
            let mib_prot = (payload_len as f64 / (1024.0 * 1024.0)) / (ns_prot * 1e-9);
            let mib_unprot = (payload_len as f64 / (1024.0 * 1024.0)) / (ns_unprot * 1e-9);
            println!(
                "RTP {p:?} payload={payload_len}B: protect={ns_prot:.1} ns/pkt ({mib_prot:.1} MiB/s), unprotect={ns_unprot:.1} ns/pkt ({mib_unprot:.1} MiB/s)"
            );
        }
    }
    // RTCP 128B payload
    for p in [Profile::Aes128CmHmacSha1_80, Profile::AeadAes128Gcm] {
        let mut tx = make_ctx(p);
        let mut rx = make_ctx(p);
        let base = make_rtcp(0x0102_0304, 128);
        let ns_prot = median_ns_per_iter(iters, |_| {
            let out = tx.protect_rtcp(black_box(&base)).unwrap();
            black_box(out);
        });
        let mut tx_pre = make_ctx(p);
        let prebuilt: Vec<Vec<u8>> = (0..total)
            .map(|_| tx_pre.protect_rtcp(&base).unwrap())
            .collect();
        let mut pkt_idx = 0usize;
        let ns_unprot = median_ns_per_iter(iters, |_| {
            let out = rx.unprotect_rtcp(black_box(&prebuilt[pkt_idx])).unwrap();
            pkt_idx += 1;
            black_box(out);
        });
        println!(
            "RTCP {p:?} payload=128B: protect={ns_prot:.1} ns/pkt, unprotect={ns_unprot:.1} ns/pkt"
        );
    }
    // Forged RTP flood rejection (bad tag)
    for p in [Profile::Aes128CmHmacSha1_80, Profile::AeadAes128Gcm] {
        let mut rx = make_ctx(p);
        let mut forged = make_rtp(1, 0xdead_beef, 1200);
        forged.resize(forged.len() + p.rtp_overhead(), 0x55);
        let ns_bad = median_ns_per_iter(iters, |i| {
            forged[8..12].copy_from_slice(&(i as u32).to_be_bytes());
            let res = rx.unprotect_rtp(black_box(&forged));
            black_box(res).unwrap_err();
        });
        println!("FORGED_RTP {p:?} payload=1200B: reject={ns_bad:.1} ns/pkt");
    }
    // Context::new setup latency
    for p in PROFILES {
        let ns_new = median_ns_per_iter(2_000, |_| {
            black_box(make_ctx(p));
        });
        println!("CTX_NEW {p:?}: {ns_new:.1} ns/ctx");
    }
}
