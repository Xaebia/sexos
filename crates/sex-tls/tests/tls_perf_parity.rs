// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, security/DoS edge cases, and `--release` `black_box` benchmarks
//! for `sex-tls` (both core `#![no_std]` driver and `open-web` TLS 1.2/1.3 + QUIC v1 stack).

use std::hint::black_box;
use std::time::Instant;

use sex_tls::{controlled_self_check, Error as CoreError, Failure, Session as CoreSession, State as CoreState, QUEUE_BYTES};

#[test]
fn core_session_ring_wraparound_and_dos_edge_cases() {
    // 1. Controlled verifier self-check parity (cached root & name).
    for _ in 0..16 {
        controlled_self_check(sex_trust_config::PROFILE, 1_793_367_907).unwrap();
    }
    assert!(controlled_self_check(0, 1_793_367_907).is_err());
    assert!(controlled_self_check(sex_trust_config::PROFILE, 1_577_836_799).is_err());

    // 2. Partial take_outgoing + repeated offer_incoming exercises ring wraparound cleanly.
    let mut seed = [0x5Au8; 32];
    let mut session = CoreSession::prepare(&mut seed, 1_793_367_907, sex_trust_config::PROFILE).unwrap();
    assert_eq!(seed, [0u8; 32]);
    for _ in 0..16 {
        if session.poll() == CoreState::HelloPending {
            break;
        }
    }
    assert_eq!(session.state(), CoreState::HelloPending);

    // Drain ClientHello in odd chunk sizes (17 bytes at a time) and verify wire header parity.
    let total_hello = session.outgoing_len();
    assert!(total_hello > 100 && total_hello < 1024);
    let mut wire = Vec::with_capacity(total_hello);
    let mut small = [0u8; 17];
    loop {
        let n = session.take_outgoing(&mut small);
        if n == 0 {
            break;
        }
        wire.extend_from_slice(&small[..n]);
    }
    assert_eq!(wire.len(), total_hello);
    assert_eq!(session.outgoing_len(), 0);
    assert_eq!(wire[0], 22);
    assert_eq!(u16::from_be_bytes([wire[3], wire[4]]) as usize, wire.len() - 5);
    assert_eq!(wire[5], 1);

    // 3. Oversized ingress rejected atomically with no partial mutation.
    assert_eq!(session.offer_incoming(&vec![0xAA; QUEUE_BYTES + 1]), Err(CoreError::Capacity));
    assert_eq!(session.incoming_capacity(), QUEUE_BYTES);

    // 4. Malformed record transitions permanently to Rejected and denies further ingress.
    session.offer_incoming(&[22, 3, 3, 0, 4, 255, 0, 0, 0]).unwrap();
    for _ in 0..8 {
        session.poll();
    }
    assert_eq!(session.state(), CoreState::Rejected);
    assert_eq!(session.failure(), Some(Failure::Handshake));
    assert_eq!(session.offer_incoming(&[1, 2, 3]), Err(CoreError::Terminal));
    assert_eq!(session.incoming_capacity(), 0);
}

#[test]
fn bench_core_volatile_erase_and_ring_vs_shift() {
    fn erase_baseline_byte(bytes: &mut [u8]) {
        for b in bytes {
            unsafe {
                core::ptr::write_volatile(b, 0);
            }
        }
    }
    fn erase_optimized_u64(bytes: &mut [u8]) {
        let ptr = bytes.as_mut_ptr();
        let len = bytes.len();
        let prefix = ptr.align_offset(core::mem::align_of::<u64>()).min(len);
        unsafe {
            for i in 0..prefix {
                core::ptr::write_volatile(ptr.add(i), 0u8);
            }
            let words = (len - prefix) / 8;
            let word_ptr = ptr.add(prefix).cast::<u64>();
            for i in 0..words {
                core::ptr::write_volatile(word_ptr.add(i), 0u64);
            }
            let tail_start = prefix + words * 8;
            for i in tail_start..len {
                core::ptr::write_volatile(ptr.add(i), 0u8);
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    // Verify bit-exact erasure on aligned and unaligned sub-slices.
    let mut check = vec![0xA5u8; 4111];
    for offset in 0..16 {
        check.fill(0xA5);
        erase_optimized_u64(&mut check[offset..offset + 123]);
        assert!(check[..offset].iter().all(|&b| b == 0xA5));
        assert!(check[offset..offset + 123].iter().all(|&b| b == 0));
        assert!(check[offset + 123..].iter().all(|&b| b == 0xA5));
    }

    let iters = if cfg!(debug_assertions) { 64 } else { 4_000 };
    let mut buf = vec![0x5Au8; 12 * 1024];
    let t0 = Instant::now();
    for _ in 0..iters {
        buf[0] = black_box(0x5A);
        erase_baseline_byte(black_box(&mut buf));
        black_box(buf[0]);
    }
    let base_ns = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    for _ in 0..iters {
        buf[0] = black_box(0x5A);
        erase_optimized_u64(black_box(&mut buf));
        black_box(buf[0]);
    }
    let opt_ns = t1.elapsed().as_nanos();

    // Pipe ring-buffer vs copy_within shift benchmark (4 KiB queue drained in 512 B turns).
    let rounds = if cfg!(debug_assertions) { 64 } else { 20_000 };
    let payload = [0x3Cu8; QUEUE_BYTES];
    let mut out = [0u8; 512];

    let mut q_shift = [0u8; QUEUE_BYTES];
    let mut acc_shift = 0u64;
    let t2 = Instant::now();
    for _ in 0..rounds {
        q_shift.copy_from_slice(black_box(&payload));
        let mut len = QUEUE_BYTES;
        while len > 0 {
            let n = len.min(512);
            out[..n].copy_from_slice(&q_shift[..n]);
            q_shift.copy_within(n..len, 0);
            len -= n;
            erase_baseline_byte(&mut q_shift[len..len + n]);
            acc_shift = acc_shift.wrapping_add(black_box(out[0]) as u64);
        }
    }
    let shift_ns = t2.elapsed().as_nanos();

    let mut q_ring = [0u8; QUEUE_BYTES];
    let mut acc_ring = 0u64;
    let t3 = Instant::now();
    for _ in 0..rounds {
        q_ring.copy_from_slice(black_box(&payload));
        let mut head = 0usize;
        let mut len = QUEUE_BYTES;
        while len > 0 {
            let n = len.min(512);
            let first = (QUEUE_BYTES - head).min(n);
            out[..first].copy_from_slice(&q_ring[head..head + first]);
            erase_optimized_u64(&mut q_ring[head..head + first]);
            if first < n {
                let rem = n - first;
                out[first..n].copy_from_slice(&q_ring[..rem]);
                erase_optimized_u64(&mut q_ring[..rem]);
            }
            len -= n;
            head = if len == 0 { 0 } else { (head + n) & (QUEUE_BYTES - 1) };
            acc_ring = acc_ring.wrapping_add(black_box(out[0]) as u64);
        }
    }
    let ring_ns = t3.elapsed().as_nanos();
    assert_eq!(acc_shift, acc_ring);

    println!(
        "[bench.core] erase 12KiB x{iters}: before={:.2}ms after={:.2}ms speedup={:.2}x | pipe 4KiB/512B x{rounds}: before={:.2}ms after={:.2}ms speedup={:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6,
        base_ns as f64 / opt_ns.max(1) as f64,
        shift_ns as f64 / 1e6,
        ring_ns as f64 / 1e6,
        shift_ns as f64 / ring_ns.max(1) as f64,
    );
}

#[cfg(feature = "open-web")]
mod open_web_parity_and_bench {
    use std::collections::VecDeque;
    use std::hint::black_box;
    use std::time::Instant;

    use aes_gcm::aes::cipher::{BlockEncrypt, KeyInit as AesKeyInit};
    use aes_gcm::aead::{generic_array::GenericArray, AeadInPlace};
    use sex_http::h3::quic::{LongPacketType, PacketHeader, QuicFrame, TransportParams, QUIC_VERSION_1};
    use sex_tls::open::quic::{
        hkdf_expand, hkdf_expand_label, hkdf_extract, initial_keys, open_packet, open_packet_into,
        seal_packet, seal_packet_into, EncLevel, QuicCipherSuite, QuicCryptoError, QuicSession,
        QuicTlsClient, QuicTrafficKeys, QUIC_INITIAL_DGRAM_MIN,
    };
    use sex_tls::open::{ClientCache, CursorBuf};

    #[test]
    fn cursor_buf_bit_exact_parity_vs_vecdeque_and_zero_cap_growth() {
        let mut cb = CursorBuf::new();
        cb.try_reserve_exact(68 * 1024).unwrap();
        let mut ref_q: VecDeque<u8> = VecDeque::new();
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            prng
        };

        let mut chunk = vec![0u8; 8192];
        let mut out_cb = vec![0u8; 8192];
        let mut out_ref = vec![0u8; 8192];

        for step in 0..500usize {
            let room = (68 * 1024) - cb.len();
            let push_len = ((next_u64() as usize) % 6000).min(room);
            for (i, b) in chunk[..push_len].iter_mut().enumerate() {
                *b = ((step.wrapping_mul(31) ^ i) & 0xFF) as u8;
            }
            cb.extend_from_slice(&chunk[..push_len]);
            ref_q.extend(&chunk[..push_len]);
            assert_eq!(cb.len(), ref_q.len());

            let pop_len = (next_u64() as usize) % 5000;
            if step % 3 == 0 {
                let n = cb.read_into(&mut out_cb[..pop_len]);
                let m = pop_len.min(ref_q.len());
                assert_eq!(n, m);
                for b in &mut out_ref[..m] {
                    *b = ref_q.pop_front().unwrap();
                }
                assert_eq!(&out_cb[..n], &out_ref[..m]);
            } else {
                let m = pop_len.min(ref_q.len());
                assert_eq!(&cb.as_slice()[..m], {
                    for b in &mut out_ref[..m] {
                        *b = ref_q.pop_front().unwrap();
                    }
                    &out_ref[..m]
                });
                cb.consume(m);
            }
            assert_eq!(cb.len(), ref_q.len());
        }

        // Drain remainder and verify empty reset.
        let mut rem = vec![0u8; cb.len()];
        let n = cb.read_into(&mut rem);
        let expected: Vec<u8> = ref_q.into_iter().collect();
        assert_eq!(n, expected.len());
        assert_eq!(rem, expected);
        assert!(cb.is_empty());
    }

    #[test]
    fn quic_packet_parity_all_suites_headers_pn_lens_and_large_token() {
        let suites = [
            QuicCipherSuite::Aes128GcmSha256,
            QuicCipherSuite::Aes256GcmSha384,
            QuicCipherSuite::ChaCha20Poly1305Sha256,
        ];
        let secret = [0x42u8; 48];
        let mut sealed_scratch = Vec::new();
        let mut open_scratch = Vec::new();

        for suite in suites {
            let hlen = suite.hash_len();
            let keys = QuicTrafficKeys::from_secret(suite, &secret[..hlen]);

            // Short header across all PN lengths 1..=4 and payload lengths 0..=1200.
            let dcid = b"12345678".to_vec();
            for pn_len in 1..=4usize {
                for &pt_len in &[0usize, 1, 3, 16, 255, 1180] {
                    let pt: Vec<u8> = (0..pt_len).map(|i| ((i * 37 + pn_len) & 0xFF) as u8).collect();
                    let hdr = PacketHeader::Short {
                        spin: pn_len % 2 == 0,
                        key_phase: pn_len >= 3,
                        dcid: dcid.clone(),
                    };
                    let pn = 0x10_0000u64 + (pn_len as u64) * 17 + pt_len as u64;
                    let pkt_alloc = seal_packet(&hdr, pn, pn_len, &pt, &keys, 0).unwrap();
                    seal_packet_into(&hdr, pn, pn_len, &pt, &keys, 0, &mut sealed_scratch).unwrap();
                    assert_eq!(pkt_alloc, sealed_scratch, "seal_packet vs seal_packet_into mismatch");

                    let (dec_hdr, dec_pn, dec_pt, used) =
                        open_packet(&pkt_alloc, dcid.len(), pn.saturating_sub(1), &keys).unwrap();
                    assert_eq!(used, pkt_alloc.len());
                    assert_eq!(dec_pn, pn);
                    assert!(matches!(dec_hdr, PacketHeader::Short { .. }));
                    assert!(dec_pt.starts_with(&pt));
                    assert!(dec_pt[pt.len()..].iter().all(|&b| b == 0));

                    let (_dec_hdr2, dec_pn2, used2) = open_packet_into(
                        &pkt_alloc,
                        dcid.len(),
                        pn.saturating_sub(1),
                        &keys,
                        &mut open_scratch,
                    )
                    .unwrap();
                    assert_eq!(used2, used);
                    assert_eq!(dec_pn2, dec_pn);
                    assert_eq!(open_scratch, dec_pt);
                }
            }

            // Long Initial header with 300-byte token (> 256B stack AAD threshold -> exercises heap AAD path)
            // and 1200-byte RFC 9000 Section 14.1 padding.
            let big_token = vec![0x7Eu8; 300];
            let long_hdr = PacketHeader::Long {
                packet_type: LongPacketType::Initial,
                version: QUIC_VERSION_1,
                dcid: b"dcid0001".to_vec(),
                scid: b"scid0002".to_vec(),
                token: big_token,
                payload_len: 0,
            };
            let pt = b"initial-with-large-token-payload";
            let sealed = seal_packet(&long_hdr, 7, 2, pt, &keys, QUIC_INITIAL_DGRAM_MIN).unwrap();
            assert_eq!(sealed.len(), QUIC_INITIAL_DGRAM_MIN);
            let (_h, pn, dec, used) = open_packet(&sealed, 8, 0, &keys).unwrap();
            assert_eq!(used, QUIC_INITIAL_DGRAM_MIN);
            assert_eq!(pn, 7);
            assert!(dec.starts_with(pt));
            assert!(dec[pt.len()..].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn quic_hkdf_and_malformed_packet_and_dos_edge_cases() {
        // 1. HKDF long info (>128B heap fallback) vs short info parity.
        let prk = hkdf_extract(QuicCipherSuite::Aes256GcmSha384, b"salt", b"ikm");
        assert_eq!(prk.len(), 48);
        let long_ctx = vec![0x55u8; 160];
        let derived = hkdf_expand_label(
            QuicCipherSuite::Aes256GcmSha384,
            &prk,
            b"long label test",
            &long_ctx,
            64,
        );
        assert_eq!(derived.len(), 64);
        let mut expected_info = Vec::new();
        expected_info.extend_from_slice(&64u16.to_be_bytes());
        expected_info.push((6 + b"long label test".len()) as u8);
        expected_info.extend_from_slice(b"tls13 long label test");
        expected_info.push(long_ctx.len() as u8);
        expected_info.extend_from_slice(&long_ctx);
        assert_eq!(derived, hkdf_expand(QuicCipherSuite::Aes256GcmSha384, &prk, &expected_info, 64));

        // 2. Malformed QUIC packets: bad pn_len, oversized CID, bad fixed bit, truncated, tampered AAD/tag.
        let pair = initial_keys(b"01234567");
        let short_hdr = PacketHeader::Short {
            spin: false,
            key_phase: false,
            dcid: b"01234567".to_vec(),
        };
        assert_eq!(
            seal_packet(&short_hdr, 1, 0, b"hi", &pair.client, 0).err(),
            Some(QuicCryptoError::InvalidPacket)
        );
        assert_eq!(
            seal_packet(&short_hdr, 1, 5, b"hi", &pair.client, 0).err(),
            Some(QuicCryptoError::InvalidPacket)
        );
        let bad_cid_hdr = PacketHeader::Short {
            spin: false,
            key_phase: false,
            dcid: vec![0u8; 21],
        };
        assert_eq!(
            seal_packet(&bad_cid_hdr, 1, 2, b"hi", &pair.client, 0).err(),
            Some(QuicCryptoError::InvalidPacket)
        );

        let valid = seal_packet(&short_hdr, 42, 2, b"authenticated payload", &pair.client, 0).unwrap();
        // Truncated packet rejected.
        assert_eq!(open_packet(&valid[..10], 8, 41, &pair.client).err(), Some(QuicCryptoError::InvalidPacket));
        // Cleared fixed bit rejected.
        let mut no_fixed = valid.clone();
        no_fixed[0] &= !0x40;
        assert_eq!(open_packet(&no_fixed, 8, 41, &pair.client).err(), Some(QuicCryptoError::InvalidPacket));
        // Flipped ciphertext/tag bit rejected with DecryptFailed.
        let mut bad_tag = valid.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x80;
        assert_eq!(open_packet(&bad_tag, 8, 41, &pair.client).err(), Some(QuicCryptoError::DecryptFailed));
        // Flipped DCID (AAD) bit rejected with DecryptFailed.
        let mut bad_aad = valid.clone();
        bad_aad[2] ^= 0x01;
        assert_eq!(open_packet(&bad_aad, 8, 41, &pair.client).err(), Some(QuicCryptoError::DecryptFailed));

        // 3. QuicTlsClient CRYPTO DoS bounds: oversized single message & incomplete buffer flood.
        let tp = TransportParams::default();
        let mut seed = [0x99u8; 32];
        let mut tls = QuicTlsClient::new("dos.sexos.test", 1_780_000_000, &tp, &mut seed).unwrap();
        assert_eq!(seed, [0u8; 32]);
        // Claim a 65,537-byte ServerHello (above 65,536 hard cap).
        assert_eq!(
            tls.feed_crypto(EncLevel::Initial, &[2, 0x01, 0x00, 0x01]),
            Err(QuicCryptoError::TlsHandshake("handshake message too large"))
        );
        // Feed > 128 KiB incomplete handshake bytes across two chunks.
        let mut tls2 = QuicTlsClient::new("dos.sexos.test", 1_780_000_000, &tp, &mut [0x11u8; 32]).unwrap();
        let mut valid_incomplete = vec![0u8; 65_500];
        valid_incomplete[0] = 2;
        valid_incomplete[1] = 0x00;
        valid_incomplete[2] = 0xFF;
        valid_incomplete[3] = 0xFF; // claims 65,535 bytes + 4 = 65,539 > 65,500 -> stays buffered
        tls2.feed_crypto(EncLevel::Initial, &valid_incomplete).unwrap();
        assert_eq!(
            tls2.feed_crypto(EncLevel::Initial, &vec![0u8; 70_000]),
            Err(QuicCryptoError::TlsHandshake("crypto buffer overflow"))
        );

        // 4. QuicSession out-of-order CRYPTO fragment DoS cap (rejects > 64 KiB gap flood).
        let dcid = b"dos-dcid".to_vec();
        let scid = b"dos-scid".to_vec();
        let mut sess = QuicSession::new("dos.sexos.test", dcid.clone(), scid.clone(), 1_780_000_000, &mut [0x22u8; 32]).unwrap();
        let srv_keys = initial_keys(&dcid).server;
        let mut hit_limit = false;
        for i in 0..80u64 {
            let mut frames = Vec::new();
            QuicFrame::Crypto {
                offset: 100 + i * 1024, // leave gap at offset 0 so all fragments queue out-of-order
                data: vec![0xAB; 1024],
            }
            .encode(&mut frames)
            .unwrap();
            let hdr = PacketHeader::Long {
                packet_type: LongPacketType::Initial,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            };
            let dgram = seal_packet(&hdr, i, 2, &frames, &srv_keys, 0).unwrap();
            match sess.offer_datagram(&dgram) {
                Ok(()) => {}
                Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded")) => {
                    hit_limit = true;
                    break;
                }
                Err(other) => panic!("unexpected error on OOO flood: {other:?}"),
            }
        }
        assert!(hit_limit, "out-of-order CRYPTO flood must trip hard reassembler DoS cap");
    }

    /// Exact pre-optimization baseline `seal_packet` + `open_packet` (re-expanding AES-GCM + AES-ECB HP
    /// key schedules on every packet + allocating header/AAD/payload copies), verified bit-identical
    /// against our optimized `seal_packet_into` + `open_packet_into`.
    fn baseline_seal_aes128(
        dcid: &[u8],
        pn: u64,
        plaintext: &[u8],
        key: &[u8],
        iv: &[u8; 12],
        hp: &[u8],
    ) -> Vec<u8> {
        let hdr = PacketHeader::Short { spin: false, key_phase: false, dcid: dcid.to_vec() };
        let mut out = Vec::new();
        hdr.encode(&mut out).unwrap();
        out[0] = (out[0] & !0x03) | 1; // pn_len = 2
        let pn_offset = out.len();
        out.extend_from_slice(&pn.to_be_bytes()[6..8]);
        let aad = out.clone();
        let mut enc = plaintext.to_vec();
        let mut nonce = *iv;
        let pn_be = pn.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= pn_be[i];
        }
        let c = aes_gcm::Aes128Gcm::new_from_slice(key).unwrap();
        let tag = c.encrypt_in_place_detached(GenericArray::from_slice(&nonce), &aad, &mut enc).unwrap();
        enc.extend_from_slice(&tag);
        out.extend_from_slice(&enc);
        let hp_c = aes_gcm::aes::Aes128::new_from_slice(hp).unwrap();
        let mut blk = GenericArray::clone_from_slice(&out[pn_offset + 4..pn_offset + 20]);
        hp_c.encrypt_block(&mut blk);
        out[0] ^= blk[0] & 0x1f;
        out[pn_offset] ^= blk[1];
        out[pn_offset + 1] ^= blk[2];
        out
    }

    fn baseline_open_aes128(
        input: &[u8],
        dcid_len: usize,
        largest_pn: u64,
        key: &[u8],
        iv: &[u8; 12],
        hp: &[u8],
    ) -> Vec<u8> {
        let (_hdr, pn_offset) = PacketHeader::decode(input, dcid_len).unwrap();
        let mut pkt = input.to_vec();
        let hp_c = aes_gcm::aes::Aes128::new_from_slice(hp).unwrap();
        let mut blk = GenericArray::clone_from_slice(&pkt[pn_offset + 4..pn_offset + 20]);
        hp_c.encrypt_block(&mut blk);
        pkt[0] ^= blk[0] & 0x1f;
        let pn_len = (pkt[0] & 0x03) as usize + 1;
        let mut trunc_pn = 0u64;
        for i in 0..pn_len {
            pkt[pn_offset + i] ^= blk[1 + i];
            trunc_pn = (trunc_pn << 8) | (pkt[pn_offset + i] as u64);
        }
        let pn = sex_http::h3::quic::decode_packet_number(largest_pn, trunc_pn, pn_len * 8);
        let (aad, ct) = pkt.split_at_mut(pn_offset + pn_len);
        let at = ct.len() - 16;
        let (body, tag) = ct.split_at_mut(at);
        let mut nonce = *iv;
        let pn_be = pn.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= pn_be[i];
        }
        let c = aes_gcm::Aes128Gcm::new_from_slice(key).unwrap();
        c.decrypt_in_place_detached(GenericArray::from_slice(&nonce), aad, body, GenericArray::from_slice(tag)).unwrap();
        body.to_vec()
    }

    #[test]
    fn bench_quic_seal_open_before_vs_after() {
        let packets = if cfg!(debug_assertions) { 128 } else { 4_000 };
        let dcid = b"benchcid".to_vec();
        let hdr = PacketHeader::Short { spin: false, key_phase: false, dcid: dcid.clone() };
        let keys = QuicTrafficKeys::from_secret(QuicCipherSuite::Aes128GcmSha256, &[0x44u8; 32]);
        let payload: Vec<u8> = (0..1200).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();

        // First prove 100% bit-exact wire parity between baseline and optimized!
        let ref_wire = baseline_seal_aes128(&dcid, 123, &payload, &keys.key, &keys.iv, &keys.hp);
        let opt_wire = seal_packet(&hdr, 123, 2, &payload, &keys, 0).unwrap();
        assert_eq!(ref_wire, opt_wire, "optimized QUIC wire bytes must match baseline bit-for-bit");
        let ref_pt = baseline_open_aes128(&ref_wire, dcid.len(), 122, &keys.key, &keys.iv, &keys.hp);
        let (_, _, opt_pt, _) = open_packet(&opt_wire, dcid.len(), 122, &keys).unwrap();
        assert_eq!(ref_pt, opt_pt);
        assert_eq!(opt_pt, payload);

        // BEFORE benchmark (baseline uncached AES-GCM + HP key schedule + multi-alloc).
        let mut acc_before = 0u64;
        let t0 = Instant::now();
        for pn in 1..=packets as u64 {
            let w = baseline_seal_aes128(
                &dcid,
                pn,
                black_box(&payload),
                &keys.key,
                &keys.iv,
                &keys.hp,
            );
            let p = baseline_open_aes128(black_box(&w), dcid.len(), pn - 1, &keys.key, &keys.iv, &keys.hp);
            acc_before = acc_before.wrapping_add(black_box(p[0]) as u64 + black_box(p[1199]) as u64);
        }
        let before_ns = t0.elapsed().as_nanos();

        // AFTER benchmark (pre-expanded AEAD+HP cipher + single-alloc/reusable scratch).
        let mut acc_after = 0u64;
        let mut seal_buf = Vec::with_capacity(1280);
        let mut open_buf = Vec::with_capacity(1280);
        let t1 = Instant::now();
        for pn in 1..=packets as u64 {
            seal_packet_into(&hdr, pn, 2, black_box(&payload), &keys, 0, &mut seal_buf).unwrap();
            open_packet_into(black_box(&seal_buf), dcid.len(), pn - 1, &keys, &mut open_buf).unwrap();
            acc_after = acc_after.wrapping_add(black_box(open_buf[0]) as u64 + black_box(open_buf[1199]) as u64);
        }
        let after_ns = t1.elapsed().as_nanos();
        assert_eq!(acc_before, acc_after);

        println!(
            "[bench.quic.aes128.1200B] {}x 1200B seal+open: before={:.2}ms after={:.2}ms speedup={:.2}x",
            packets,
            before_ns as f64 / 1e6,
            after_ns as f64 / 1e6,
            before_ns as f64 / after_ns.max(1) as f64,
        );

        // Also benchmark small 64B QUIC ACK/control packets where per-packet key schedule + allocs dominate.
        let small_payload = [0x1Du8; 64];
        let mut s_before = 0u64;
        let t2 = Instant::now();
        for pn in 1..=packets as u64 {
            let w = baseline_seal_aes128(&dcid, pn, black_box(&small_payload), &keys.key, &keys.iv, &keys.hp);
            let p = baseline_open_aes128(black_box(&w), dcid.len(), pn - 1, &keys.key, &keys.iv, &keys.hp);
            s_before = s_before.wrapping_add(black_box(p[0]) as u64 + black_box(p[63]) as u64);
        }
        let s_before_ns = t2.elapsed().as_nanos();

        let mut s_after = 0u64;
        let t3 = Instant::now();
        for pn in 1..=packets as u64 {
            seal_packet_into(&hdr, pn, 2, black_box(&small_payload), &keys, 0, &mut seal_buf).unwrap();
            open_packet_into(black_box(&seal_buf), dcid.len(), pn - 1, &keys, &mut open_buf).unwrap();
            s_after = s_after.wrapping_add(black_box(open_buf[0]) as u64 + black_box(open_buf[63]) as u64);
        }
        let s_after_ns = t3.elapsed().as_nanos();
        assert_eq!(s_before, s_after);

        println!(
            "[bench.quic.aes128.64B] {}x 64B seal+open: before={:.2}ms after={:.2}ms speedup={:.2}x",
            packets,
            s_before_ns as f64 / 1e6,
            s_after_ns as f64 / 1e6,
            s_before_ns as f64 / s_after_ns.max(1) as f64,
        );
    }

    #[derive(Debug)]
    struct BenchTime(u64);
    impl rustls::time_provider::TimeProvider for BenchTime {
        fn current_time(&self) -> Option<rustls_pki_types::UnixTime> {
            Some(rustls_pki_types::UnixTime::since_unix_epoch(
                std::time::Duration::from_secs(self.0),
            ))
        }
    }

    #[test]
    fn bench_client_cache_config_build_before_vs_after() {
        let iters = if cfg!(debug_assertions) { 10 } else { 500 };

        // Warm once so the static shared provider + WebPkiServerVerifier is initialized.
        let seed_cfg = ClientCache::new().config_for(1_780_000_000, &[b"h2", b"http/1.1"]).unwrap();
        let prov = seed_cfg.crypto_provider().clone();
        let time = std::sync::Arc::new(BenchTime(1_780_000_000));

        // BEFORE: rebuilding RootCertStore (~140 TrustAnchors) + WebPkiServerVerifier + ClientConfig on every build_config.
        let mut before_acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut roots_store = rustls::RootCertStore::empty();
            roots_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let verifier = rustls::client::WebPkiServerVerifier::builder_with_provider(
                std::sync::Arc::new(roots_store),
                prov.clone(),
            )
            .build()
            .unwrap();
            let mut cfg = rustls::ClientConfig::builder_with_details(prov.clone(), time.clone())
                .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
                .unwrap()
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth();
            cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            before_acc = before_acc.wrapping_add(black_box(cfg.alpn_protocols.len()));
        }
        let before_ns = t0.elapsed().as_nanos();

        // AFTER: ClientCache::new().config_for(...) reuses process-wide cached provider + WebPkiServerVerifier.
        let mut after_acc = 0usize;
        let t1 = Instant::now();
        for i in 0..iters {
            let cache = ClientCache::new();
            let cfg = cache.config_for(1_780_000_000 + i as u32, &[b"h2", b"http/1.1"]).unwrap();
            after_acc = after_acc.wrapping_add(black_box(cfg.alpn_protocols.len()));
        }
        let after_ns = t1.elapsed().as_nanos();
        assert_eq!(before_acc, after_acc);

        println!(
            "[bench.config_build] x{iters}: before={:.2}ms after={:.2}ms speedup={:.2}x",
            before_ns as f64 / 1e6,
            after_ns as f64 / 1e6,
            before_ns as f64 / after_ns.max(1) as f64,
        );
    }

    #[test]
    fn bench_cursor_buf_vs_vec_drain_framing() {
        let records = if cfg!(debug_assertions) { 64 } else { 2_048 };
        let rec_len = 16 * 1024;
        let record = vec![0x77u8; rec_len];
        let mut out = vec![0u8; 4096];

        // BEFORE: Vec::drain(..n) in 4 KiB chunks from a 64 KiB backlog (O(N^2) shift).
        let mut v = Vec::with_capacity(68 * 1024);
        let mut acc_drain = 0u64;
        let t0 = Instant::now();
        for _ in 0..records {
            v.extend_from_slice(black_box(&record));
            while v.len() >= 48 * 1024 {
                out.copy_from_slice(&v[..4096]);
                v.drain(..4096);
                acc_drain = acc_drain.wrapping_add(black_box(out[0]) as u64);
            }
        }
        while !v.is_empty() {
            let n = v.len().min(4096);
            out[..n].copy_from_slice(&v[..n]);
            v.drain(..n);
            acc_drain = acc_drain.wrapping_add(black_box(out[0]) as u64);
        }
        let drain_ns = t0.elapsed().as_nanos();

        // AFTER: CursorBuf high-water cursor (zero per-drain shifts).
        let mut cb = CursorBuf::new();
        cb.try_reserve_exact(68 * 1024).unwrap();
        let mut acc_cursor = 0u64;
        let t1 = Instant::now();
        for _ in 0..records {
            cb.extend_from_slice(black_box(&record));
            while cb.len() >= 48 * 1024 {
                let n = cb.read_into(&mut out);
                debug_assert_eq!(n, 4096);
                acc_cursor = acc_cursor.wrapping_add(black_box(out[0]) as u64);
            }
        }
        while !cb.is_empty() {
            let n = cb.read_into(&mut out);
            acc_cursor = acc_cursor.wrapping_add(black_box(out[0]) as u64 + (n & 0) as u64);
        }
        let cursor_ns = t1.elapsed().as_nanos();
        assert_eq!(acc_drain, acc_cursor);

        println!(
            "[bench.framing] {}x 16KiB records: Vec::drain={:.2}ms CursorBuf={:.2}ms speedup={:.2}x",
            records,
            drain_ns as f64 / 1e6,
            cursor_ns as f64 / 1e6,
            drain_ns as f64 / cursor_ns.max(1) as f64,
        );
    }
}
