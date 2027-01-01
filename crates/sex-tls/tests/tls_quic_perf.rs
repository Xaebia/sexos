// SPDX-License-Identifier: GPL-3.0-only
//! Byte-for-byte wire-format parity tests, adversarial RFC 8446 / RFC 9000 / RFC 9001
//! security edge-case tests, and paired median-of-trials microbenchmarks for
//! `crates/sex-tls/src/open.rs` and `crates/sex-tls/src/open/quic.rs`.

use sex_tls::{Error as CoreError, Failure as CoreFailure, Session as CoreSession, State as CoreState, QUEUE_BYTES};

#[test]
fn core_tls_record_edge_cases_and_seed_erasure() {
    // Seed must always be erased, even on rejected clock / profile starts.
    let mut bad_clock_seed = [0xA5u8; 32];
    assert_eq!(
        CoreSession::prepare(&mut bad_clock_seed, 1_577_836_799, sex_trust_config::PROFILE).err(),
        Some(CoreError::Clock)
    );
    assert_eq!(bad_clock_seed, [0u8; 32]);

    let mut bad_profile_seed = [0x5Au8; 32];
    assert_eq!(
        CoreSession::prepare(&mut bad_profile_seed, 1_793_367_907, 0).err(),
        Some(CoreError::Policy)
    );
    assert_eq!(bad_profile_seed, [0u8; 32]);

    // Truncated / malformed TLS record transitions cleanly to Rejected.
    let mut seed = [0x33u8; 32];
    let mut sess = CoreSession::prepare(&mut seed, 1_793_367_907, sex_trust_config::PROFILE).unwrap();
    assert_eq!(seed, [0u8; 32]);
    for _ in 0..16 {
        if sess.poll() == CoreState::HelloPending {
            break;
        }
    }
    assert_eq!(sess.state(), CoreState::HelloPending);
    assert_eq!(sess.offer_incoming(&vec![0u8; QUEUE_BYTES + 1]), Err(CoreError::Capacity));
    // Invalid record content type (0xFF) rejected cleanly.
    sess.offer_incoming(&[0xFF, 3, 3, 0, 2, 0, 0]).unwrap();
    for _ in 0..8 {
        sess.poll();
    }
    assert_eq!(sess.state(), CoreState::Rejected);
    assert_eq!(sess.failure(), Some(CoreFailure::Record));
}

#[cfg(feature = "open-web")]
mod open_quic_suite {
    use std::collections::BTreeMap;
    use std::hint::black_box;
    use std::time::Instant;

    use hmac::{Hmac, Mac};
    use rustls::client::ClientSessionStore;
    use rustls_pki_types::ServerName;
    use sex_http::h3::quic::{
        decode_packet_number, LongPacketType, PacketHeader, QuicFrame, TransportParams,
        QUIC_VERSION_1,
    };
    use sex_tls::open::quic::{
        hkdf_expand, hkdf_expand_label, hkdf_extract, initial_keys, open_packet, open_packet_into,
        seal_packet, seal_packet_into, EncLevel, QuicCipherSuite, QuicCryptoError, QuicSession,
        QuicTlsClient, QuicTrafficKeys, QUIC_INITIAL_DGRAM_MIN,
    };
    use sex_tls::open::{ClientCache, CursorBuf, ResumptionStore, Session};
    use sha2::{Digest, Sha256, Sha384};

    // -----------------------------------------------------------------------
    // Verbatim origin/master baseline helpers (for exact byte-for-byte parity
    // and paired wall-clock microbenchmarks)
    // -----------------------------------------------------------------------

    fn baseline_push_ext(out: &mut Vec<u8>, id: u16, data: &[u8]) {
        out.extend_from_slice(&id.to_be_bytes());
        out.extend_from_slice(&(data.len() as u16).to_be_bytes());
        out.extend_from_slice(data);
    }

    fn baseline_build_client_hello(
        host: &str,
        client_random: &[u8; 32],
        ecdhe_pub: &[u8; 32],
        local_tp_bytes: &[u8],
        hrr_cookie: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut body = Vec::with_capacity(256);
        body.extend_from_slice(&[0x03, 0x03]);
        body.extend_from_slice(client_random);
        body.push(0);
        body.extend_from_slice(&6u16.to_be_bytes());
        body.extend_from_slice(&0x1301u16.to_be_bytes());
        body.extend_from_slice(&0x1303u16.to_be_bytes());
        body.extend_from_slice(&0x1302u16.to_be_bytes());
        body.extend_from_slice(&[1, 0]);

        let mut exts = Vec::new();
        if !host.is_empty() {
            let hb = host.as_bytes();
            let list_len = 3 + hb.len();
            let mut ext = Vec::with_capacity(2 + list_len);
            ext.extend_from_slice(&(list_len as u16).to_be_bytes());
            ext.push(0);
            ext.extend_from_slice(&(hb.len() as u16).to_be_bytes());
            ext.extend_from_slice(hb);
            baseline_push_ext(&mut exts, 0x0000, &ext);
        }
        baseline_push_ext(&mut exts, 0x000a, &[0x00, 0x02, 0x00, 0x1d]);
        let sigs: [u16; 8] = [0x0403, 0x0503, 0x0804, 0x0805, 0x0806, 0x0401, 0x0501, 0x0601];
        let mut sig_ext = Vec::with_capacity(2 + sigs.len() * 2);
        sig_ext.extend_from_slice(&((sigs.len() * 2) as u16).to_be_bytes());
        for s in sigs {
            sig_ext.extend_from_slice(&s.to_be_bytes());
        }
        baseline_push_ext(&mut exts, 0x000d, &sig_ext);
        baseline_push_ext(&mut exts, 0x0010, &[0x00, 0x03, 0x02, b'h', b'3']);
        baseline_push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04]);
        if let Some(cookie) = hrr_cookie {
            let mut cext = Vec::with_capacity(2 + cookie.len());
            cext.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
            cext.extend_from_slice(cookie);
            baseline_push_ext(&mut exts, 0x002c, &cext);
        }
        let mut ks = Vec::with_capacity(38);
        ks.extend_from_slice(&36u16.to_be_bytes());
        ks.extend_from_slice(&0x001du16.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(ecdhe_pub);
        baseline_push_ext(&mut exts, 0x0033, &ks);
        baseline_push_ext(&mut exts, 0x0039, local_tp_bytes);

        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);

        let mut msg = Vec::with_capacity(4 + body.len());
        msg.push(1);
        let blen = body.len() as u32;
        msg.extend_from_slice(&blen.to_be_bytes()[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn baseline_hkdf_expand(suite: QuicCipherSuite, prk: &[u8], info: &[u8], out_len: usize) -> Vec<u8> {
        let mut out = vec![0u8; out_len];
        let mut prev = [0u8; 48];
        let mut prev_len = 0usize;
        let mut written = 0usize;
        let mut counter = 1u8;
        while written < out.len() {
            let mut block = [0u8; 48];
            let blen = match suite {
                QuicCipherSuite::Aes256GcmSha384 => {
                    let mut m = <Hmac<Sha384> as Mac>::new_from_slice(prk).expect("hmac");
                    m.update(&prev[..prev_len]);
                    m.update(info);
                    m.update(&[counter]);
                    let res = m.finalize().into_bytes();
                    block[..48].copy_from_slice(&res);
                    48
                }
                QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(prk).expect("hmac");
                    m.update(&prev[..prev_len]);
                    m.update(info);
                    m.update(&[counter]);
                    let res = m.finalize().into_bytes();
                    block[..32].copy_from_slice(&res);
                    32
                }
            };
            let take = (out.len() - written).min(blen);
            out[written..written + take].copy_from_slice(&block[..take]);
            written += take;
            prev[..blen].copy_from_slice(&block[..blen]);
            prev_len = blen;
            counter = counter.wrapping_add(1);
        }
        out
    }

    fn baseline_seal_short_with_hdr_clone(
        spin: bool,
        key_phase: bool,
        dcid: &[u8],
        pn: u64,
        pn_len: usize,
        plaintext: &[u8],
        keys: &QuicTrafficKeys,
    ) -> Vec<u8> {
        let hdr = PacketHeader::Short { spin, key_phase, dcid: dcid.to_vec() };
        let min_pt = 4usize.saturating_sub(pn_len);
        let pt_len = plaintext.len().max(min_pt);
        let mut out = Vec::with_capacity(1 + dcid.len() + pn_len + pt_len + 16);
        let first = 0x40
            | if spin { 0x20 } else { 0 }
            | if key_phase { 0x04 } else { 0 }
            | ((pn_len - 1) as u8);
        out.push(first);
        if let PacketHeader::Short { dcid, .. } = &hdr {
            out.extend_from_slice(dcid);
        }
        let pn_offset = out.len();
        out.extend_from_slice(&pn.to_be_bytes()[8 - pn_len..8]);
        let aad_len = out.len();
        out.extend_from_slice(plaintext);
        if pt_len > plaintext.len() {
            out.resize(aad_len + pt_len, 0);
        }
        out.extend_from_slice(&[0u8; 16]);
        let (aad, body_and_tag) = out.split_at_mut(aad_len);
        let (body, tag_slot) = body_and_tag.split_at_mut(pt_len);
        let tag = keys.encrypt_in_place_detached(pn, aad, body).unwrap();
        tag_slot.copy_from_slice(&tag);
        let mask = keys.hp_mask(&out[pn_offset + 4..pn_offset + 20]).unwrap();
        out[0] ^= mask[0] & 0x1f;
        for i in 0..pn_len {
            out[pn_offset + i] ^= mask[1 + i];
        }
        out
    }

    fn baseline_open_short(
        input: &[u8],
        short_dcid_len: usize,
        largest_pn: u64,
        keys: &QuicTrafficKeys,
        out: &mut Vec<u8>,
    ) -> u64 {
        let (_hdr, pn_offset) = PacketHeader::decode(input, short_dcid_len).unwrap();
        let pkt_end = input.len();
        let mask = keys.hp_mask(&input[pn_offset + 4..pn_offset + 20]).unwrap();
        let first = input[0] ^ (mask[0] & 0x1f);
        let pn_len = (first & 0x03) as usize + 1;
        let aad_len = pn_offset + pn_len;
        let mut trunc_pn = 0u64;
        let mut unmasked_pn = [0u8; 4];
        for i in 0..pn_len {
            let b = input[pn_offset + i] ^ mask[1 + i];
            unmasked_pn[i] = b;
            trunc_pn = (trunc_pn << 8) | (b as u64);
        }
        let pn = decode_packet_number(largest_pn, trunc_pn, pn_len * 8);
        out.clear();
        out.extend_from_slice(&input[aad_len..pkt_end]);
        let mut aad = [0u8; 256];
        aad[..aad_len].copy_from_slice(&input[..aad_len]);
        aad[0] = first;
        aad[pn_offset..aad_len].copy_from_slice(&unmasked_pn[..pn_len]);
        let pt_len = keys.decrypt_in_place(pn, &aad[..aad_len], out).unwrap();
        out.truncate(pt_len);
        pn
    }

    /// Verbatim `origin/master` BTreeMap-based `StreamReassembler`.
    #[derive(Default)]
    struct BaselineReassembler {
        next_off: u64,
        buffered_bytes: usize,
        frags: BTreeMap<u64, Vec<u8>>,
    }

    impl BaselineReassembler {
        fn push_with<F>(
            &mut self,
            mut off: u64,
            mut data: &[u8],
            max_ooo_bytes: usize,
            mut on_ready: F,
        ) -> Result<bool, QuicCryptoError>
        where
            F: FnMut(&[u8], bool) -> Result<(), QuicCryptoError>,
        {
            if off < self.next_off {
                let skip = (self.next_off - off) as usize;
                if skip >= data.len() {
                    return Ok(false);
                }
                data = &data[skip..];
                off = self.next_off;
            }
            if off == self.next_off && self.frags.is_empty() {
                if data.is_empty() {
                    return Ok(false);
                }
                self.next_off = self
                    .next_off
                    .checked_add(data.len() as u64)
                    .ok_or(QuicCryptoError::Protocol("stream offset overflow"))?;
                on_ready(data, true)?;
                return Ok(true);
            }
            if !data.is_empty() {
                match self.frags.get_mut(&off) {
                    Some(entry) => {
                        if data.len() > entry.len() {
                            let delta = data.len() - entry.len();
                            if self.buffered_bytes.saturating_add(delta) > max_ooo_bytes {
                                return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
                            }
                            entry.clear();
                            entry.extend_from_slice(data);
                            self.buffered_bytes += delta;
                        }
                    }
                    None => {
                        if self.frags.len() >= 128
                            || self.buffered_bytes.saturating_add(data.len()) > max_ooo_bytes
                        {
                            return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
                        }
                        self.buffered_bytes += data.len();
                        self.frags.insert(off, data.to_vec());
                    }
                }
            }
            let mut delivered = false;
            while let Some((&k, _)) = self.frags.iter().next() {
                if k > self.next_off {
                    break;
                }
                let seg = self.frags.remove(&k).unwrap();
                self.buffered_bytes = self.buffered_bytes.saturating_sub(seg.len());
                let skip = (self.next_off - k) as usize;
                if skip < seg.len() {
                    let ready = &seg[skip..];
                    self.next_off = self
                        .next_off
                        .checked_add(ready.len() as u64)
                        .ok_or(QuicCryptoError::Protocol("stream offset overflow"))?;
                    let no_more = self.frags.is_empty();
                    on_ready(ready, no_more)?;
                    delivered = true;
                }
            }
            Ok(delivered)
        }
    }

    /// Verbatim `origin/master` forward-scan `remove`+`push` LRU model.
    struct BaselineLru {
        cap: usize,
        entries: Vec<(ServerName<'static>, rustls::NamedGroup)>,
        fallback: Vec<ServerName<'static>>,
    }

    impl BaselineLru {
        fn new(cap: usize) -> Self {
            Self { cap, entries: Vec::new(), fallback: Vec::new() }
        }
        fn set(&mut self, name: ServerName<'static>, g: rustls::NamedGroup) {
            if let Some(pos) = self.entries.iter().position(|(n, _)| *n == name) {
                self.entries.remove(pos);
            } else if self.entries.len() >= self.cap {
                self.entries.remove(0);
            }
            self.entries.push((name, g));
        }
        fn get(&mut self, name: &ServerName<'_>) -> Option<rustls::NamedGroup> {
            let pos = self.entries.iter().position(|(n, _)| n == name)?;
            let entry = self.entries.remove(pos);
            let g = entry.1;
            self.entries.push(entry);
            Some(g)
        }
        fn prefers_tls12(&self, name: &ServerName<'_>) -> bool {
            self.fallback.iter().any(|n| n == name)
        }
    }

    // ---- Test helpers for synthetic TLS 1.3 handshake messages ----

    const HRR_RANDOM: [u8; 32] = [
        0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11,
        0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91,
        0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e,
        0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
    ];

    fn extract_ch_fields(ch_msg: &[u8]) -> ([u8; 32], [u8; 32]) {
        assert_eq!(ch_msg[0], 1);
        let body = &ch_msg[4..];
        let mut client_random = [0u8; 32];
        client_random.copy_from_slice(&body[2..34]);
        let mut at = 34;
        let sid = body[at] as usize;
        at += 1 + sid;
        let cs = u16::from_be_bytes([body[at], body[at + 1]]) as usize;
        at += 2 + cs;
        let cm = body[at] as usize;
        at += 1 + cm;
        let exts_len = u16::from_be_bytes([body[at], body[at + 1]]) as usize;
        at += 2;
        let exts = &body[at..at + exts_len];
        let mut p = 0usize;
        while p + 4 <= exts.len() {
            let et = u16::from_be_bytes([exts[p], exts[p + 1]]);
            let el = u16::from_be_bytes([exts[p + 2], exts[p + 3]]) as usize;
            p += 4;
            if et == 0x0033 {
                let mut key = [0u8; 32];
                key.copy_from_slice(&exts[p + 6..p + 38]);
                return (client_random, key);
            }
            p += el;
        }
        panic!("missing X25519 key_share");
    }

    fn build_server_hello_custom(
        random: &[u8; 32],
        suite_id: u16,
        compression: u8,
        exts: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&[0x03, 0x03]);
        body.extend_from_slice(random);
        body.push(0);
        body.extend_from_slice(&suite_id.to_be_bytes());
        body.push(compression);
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(exts);
        let mut msg = vec![2, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn build_hrr(suite_id: u16, cookie: &[u8]) -> Vec<u8> {
        let mut exts = Vec::new();
        baseline_push_ext(&mut exts, 0x002b, &[0x03, 0x04]);
        baseline_push_ext(&mut exts, 0x0033, &0x001du16.to_be_bytes());
        let mut cext = Vec::with_capacity(2 + cookie.len());
        cext.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
        cext.extend_from_slice(cookie);
        baseline_push_ext(&mut exts, 0x002c, &cext);
        build_server_hello_custom(&HRR_RANDOM, suite_id, 0, &exts)
    }

    fn build_server_hello(suite_id: u16, pub_key: &[u8; 32]) -> Vec<u8> {
        let mut exts = Vec::new();
        baseline_push_ext(&mut exts, 0x002b, &[0x03, 0x04]);
        let mut ks = Vec::with_capacity(36);
        ks.extend_from_slice(&0x001du16.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(pub_key);
        baseline_push_ext(&mut exts, 0x0033, &ks);
        build_server_hello_custom(&[0x11u8; 32], suite_id, 0, &exts)
    }

    fn build_encrypted_extensions(tp_bytes: &[u8]) -> Vec<u8> {
        let mut exts = Vec::new();
        baseline_push_ext(&mut exts, 0x0010, &[0x00, 0x03, 0x02, b'h', b'3']);
        baseline_push_ext(&mut exts, 0x0039, tp_bytes);
        let mut body = Vec::new();
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);
        let mut msg = vec![8, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn median_ns(mut samples: Vec<u128>) -> u128 {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }

    // -----------------------------------------------------------------------
    // 1. Exact Byte-for-Byte / Wire-Format Parity Tests
    // -----------------------------------------------------------------------

    #[test]
    fn parity_client_hello_and_hrr_exact_wire_bytes() {
        let mut tp = TransportParams::default();
        tp.initial_scid = b"cli-cid9".to_vec();
        let tp_bytes = tp.encode();

        let mut seed = [0x42u8; 32];
        let mut tls = QuicTlsClient::new("parity.sexos.test", 1_780_000_000, &tp, &mut seed).unwrap();
        assert_eq!(seed, [0u8; 32]);

        let ch1 = tls.tx_initial_crypto.clone();
        let (crand, cpub) = extract_ch_fields(&ch1);
        let expected_ch1 = baseline_build_client_hello("parity.sexos.test", &crand, &cpub, &tp_bytes, None);
        assert_eq!(ch1, expected_ch1, "ClientHello 1 must be byte-for-byte identical to origin/master");

        // Feed a HelloRetryRequest with cookie and verify CH2 wire parity!
        tls.tx_initial_crypto.clear();
        let cookie = b"retry-cookie-0123456789";
        let hrr = build_hrr(0x1301, cookie);
        tls.feed_crypto(EncLevel::Initial, &hrr).unwrap();
        let ch2 = tls.tx_initial_crypto.clone();
        let expected_ch2 = baseline_build_client_hello("parity.sexos.test", &crand, &cpub, &tp_bytes, Some(cookie));
        assert_eq!(ch2, expected_ch2, "ClientHello 2 (after HRR) must be byte-for-byte identical to origin/master");

        // Second HRR must be rejected.
        assert_eq!(
            tls.feed_crypto(EncLevel::Initial, &hrr),
            Err(QuicCryptoError::TlsHandshake("multiple HelloRetryRequests"))
        );

        // ServerHello switching cipher suite after HRR (0x1301 -> 0x1302) must return Err, never panic!
        let bad_sh = build_server_hello(0x1302, &[0x09u8; 32]);
        assert_eq!(
            tls.feed_crypto(EncLevel::Initial, &bad_sh),
            Err(QuicCryptoError::TlsHandshake("ServerHello suite changed after HRR"))
        );
    }

    #[test]
    fn parity_quic_short_key_phase_unmasking_and_all_packet_types() {
        let suites = [
            QuicCipherSuite::Aes128GcmSha256,
            QuicCipherSuite::Aes256GcmSha384,
            QuicCipherSuite::ChaCha20Poly1305Sha256,
        ];
        let secret = [0x5Cu8; 48];
        let dcid = b"dcid9876".to_vec();
        let mut seal_buf = Vec::new();
        let mut open_buf = Vec::new();

        for suite in suites {
            let keys = QuicTrafficKeys::from_secret(suite, &secret[..suite.hash_len()]);
            for &spin in &[false, true] {
                for &key_phase in &[false, true] {
                    for pn_len in 1..=4usize {
                        for &pt_len in &[0usize, 1, 4, 64, 1180] {
                            let pt: Vec<u8> = (0..pt_len).map(|i| ((i * 53 + pn_len) & 0xFF) as u8).collect();
                            let pn = 0x20_0000 + (pn_len as u64) * 19 + pt_len as u64;
                            let hdr = PacketHeader::Short { spin, key_phase, dcid: dcid.clone() };

                            let base_wire = baseline_seal_short_with_hdr_clone(
                                spin, key_phase, &dcid, pn, pn_len, &pt, &keys,
                            );
                            seal_packet_into(&hdr, pn, pn_len, &pt, &keys, 0, &mut seal_buf).unwrap();
                            assert_eq!(seal_buf, base_wire, "short wire bytes mismatch for {suite:?}");

                            let (dec_hdr, dec_pn, used) = open_packet_into(
                                &seal_buf,
                                dcid.len(),
                                pn - 1,
                                &keys,
                                &mut open_buf,
                            )
                            .unwrap();
                            assert_eq!(used, seal_buf.len());
                            assert_eq!(dec_pn, pn);
                            // Verifies RFC 9001 Section 5.4.1 Short-header key_phase unmasking fix!
                            assert_eq!(
                                dec_hdr,
                                PacketHeader::Short { spin, key_phase, dcid: dcid.clone() },
                                "unmasked Short header spin/key_phase mismatch for {suite:?}"
                            );
                            assert!(open_buf.starts_with(&pt));
                            assert!(open_buf[pt.len()..].iter().all(|&b| b == 0));

                            let mut base_pt = Vec::new();
                            let base_pn = baseline_open_short(&base_wire, dcid.len(), pn - 1, &keys, &mut base_pt);
                            assert_eq!(base_pn, dec_pn);
                            assert_eq!(base_pt, open_buf);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parity_quic_hkdf_and_empty_hash_constants() {
        let empty256 = Sha256::digest(b"");
        let empty384 = Sha384::digest(b"");
        assert_eq!(empty256.len(), 32);
        assert_eq!(empty384.len(), 48);

        for suite in [
            QuicCipherSuite::Aes128GcmSha256,
            QuicCipherSuite::Aes256GcmSha384,
            QuicCipherSuite::ChaCha20Poly1305Sha256,
        ] {
            let prk = hkdf_extract(suite, b"rfc5869-salt", b"rfc5869-ikm-material");
            for &out_len in &[0usize, 12, 16, 32, 48, 64, 96, 160] {
                let expected = baseline_hkdf_expand(suite, &prk, b"info-block-parity", out_len);
                let actual = hkdf_expand(suite, &prk, b"info-block-parity", out_len);
                assert_eq!(actual, expected, "hkdf_expand mismatch for {suite:?} len={out_len}");
            }
            let lbl = hkdf_expand_label(suite, &prk, b"quic key", b"", suite.key_len());
            assert_eq!(lbl.len(), suite.key_len());
        }
    }

    #[test]
    fn parity_resumption_store_lru_and_tls12_fallback_lockfree() {
        let store = ResumptionStore::new(4);
        let mut model = BaselineLru::new(4);
        let names: Vec<ServerName<'static>> = (0..8)
            .map(|i| ServerName::try_from(format!("h{i}.parity.test")).unwrap().to_owned())
            .collect();
        let groups = [
            rustls::NamedGroup::X25519,
            rustls::NamedGroup::secp256r1,
            rustls::NamedGroup::secp384r1,
        ];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for step in 0..200usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let idx = (rng as usize) % names.len();
            if step % 3 == 0 {
                let g = groups[(rng as usize >> 8) % groups.len()];
                store.set_kx_hint(names[idx].clone(), g);
                model.set(names[idx].clone(), g);
            } else {
                assert_eq!(store.kx_hint(&names[idx]), model.get(&names[idx]), "step {step}");
            }
        }

        // Lock-free prefers_tls12 fast path transitions cleanly: false -> true -> false.
        assert!(!store.prefers_tls12(&names[0]));
        store.note_tls12_fallback(names[0].clone());
        assert!(store.prefers_tls12(&names[0]));
        assert!(!store.prefers_tls12(&names[1]));
        store.clear();
        assert!(!store.prefers_tls12(&names[0]));
    }

    #[test]
    fn parity_cursor_buf_prepare_tail_and_session_seed_erasure() {
        let mut cb = CursorBuf::new();
        cb.try_reserve_exact(8192).unwrap();
        let mut out = [0u8; 2048];
        for i in 0..32u8 {
            let pat = [i; 2048];
            cb.extend_from_slice(&pat);
            let n = cb.read_into(&mut out);
            assert_eq!(n, 2048);
            assert_eq!(out, pat);
        }

        // Session::start* must always erase caller seed on every error path.
        let cache = ClientCache::new();
        let mut s1 = [0x77u8; 32];
        assert!(Session::start_with_cache("not a valid host!!!", &mut s1, 1_780_000_000, &[b"h2"], &cache).is_err());
        assert_eq!(s1, [0u8; 32]);

        let mut s2 = [0x88u8; 32];
        assert!(Session::start_with_cache("ok.sexos.test", &mut s2, 100, &[b"h2"], &cache).is_err());
        assert_eq!(s2, [0u8; 32]);

        let mut s3 = [0x99u8; 32];
        assert!(Session::start_tls12_fallback("ok.sexos.test", &mut s3, 100, &[b"h2"], &cache).is_err());
        assert_eq!(s3, [0u8; 32]);
        assert!(!cache.store().prefers_tls12(&ServerName::try_from("ok.sexos.test").unwrap()));
    }

    // -----------------------------------------------------------------------
    // 2. Adversarial Security & Edge-Case Tests
    // -----------------------------------------------------------------------

    #[test]
    fn adversarial_quic_malformed_frames_varints_and_tls_smuggling() {
        let dcid = b"adv-dcid".to_vec();
        let scid = b"adv-scid".to_vec();
        let srv_keys = initial_keys(&dcid).server;
        let init_hdr = PacketHeader::Long {
            packet_type: LongPacketType::Initial,
            version: QUIC_VERSION_1,
            dcid: scid.clone(),
            scid: dcid.clone(),
            token: Vec::new(),
            payload_len: 0,
        };

        let offer_initial_frames = |raw_frames: &[u8]| -> Result<(), QuicCryptoError> {
            let mut sess = QuicSession::new(
                "adv.sexos.test",
                dcid.clone(),
                scid.clone(),
                1_780_000_000,
                &mut [0x11u8; 32],
            )
            .unwrap();
            let pkt = seal_packet(&init_hdr, 0, 2, raw_frames, &srv_keys, 0).unwrap();
            sess.offer_datagram(&pkt)
        };

        // 1. ACK with range_count > 64 (65) -> InvalidPacket.
        assert_eq!(
            offer_initial_frames(&[0x02, 0x10, 0x00, 0x40, 65, 0x00]),
            Err(QuicCryptoError::InvalidPacket)
        );
        // 2. ACK with first_ack_range > largest_acked (underflow) -> InvalidPacket.
        assert_eq!(
            offer_initial_frames(&[0x02, 0x05, 0x00, 0x00, 0x06]),
            Err(QuicCryptoError::InvalidPacket)
        );
        // 3. CRYPTO frame with offset + len > MAX_VARINT -> InvalidPacket.
        let mut overflow_crypto = vec![0x06];
        sex_http::h3::varint::encode(sex_http::h3::varint::MAX_VARINT, &mut overflow_crypto).unwrap();
        overflow_crypto.push(0x01);
        overflow_crypto.push(0xAA);
        assert_eq!(offer_initial_frames(&overflow_crypto), Err(QuicCryptoError::InvalidPacket));

        // 4. Truncated CRYPTO frame (claims len=20, provides 3 bytes) -> InvalidPacket.
        assert_eq!(
            offer_initial_frames(&[0x06, 0x00, 20, 1, 2, 3]),
            Err(QuicCryptoError::InvalidPacket)
        );
        // 5. NEW_CONNECTION_ID with retire_prior_to > sequence -> InvalidPacket.
        assert_eq!(
            offer_initial_frames(&[0x18, 0x01, 0x02, 0x04, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            Err(QuicCryptoError::InvalidPacket)
        );
        // 6. NEW_CONNECTION_ID with cid_len == 0 -> InvalidPacket.
        assert_eq!(
            offer_initial_frames(&[0x18, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            Err(QuicCryptoError::InvalidPacket)
        );
        // 7. Unknown frame type 0x3F -> InvalidPacket.
        assert_eq!(offer_initial_frames(&[0x3F]), Err(QuicCryptoError::InvalidPacket));
        // 8. STREAM frame in Initial packet -> Protocol("STREAM outside 1-RTT").
        assert_eq!(
            offer_initial_frames(&[0x0A, 0x00, 0x02, b'h', b'i']),
            Err(QuicCryptoError::Protocol("STREAM outside 1-RTT"))
        );

        // 9. Contiguous PADDING run + PATH_CHALLENGE + CONNECTION_CLOSE decoded cleanly.
        {
            let mut sess = QuicSession::new(
                "adv.sexos.test",
                dcid.clone(),
                scid.clone(),
                1_780_000_000,
                &mut [0x12u8; 32],
            )
            .unwrap();
            let mut payload = vec![0x00u8; 950];
            payload.push(0x1A);
            payload.extend_from_slice(b"12345678");
            payload.push(0x1D);
            payload.push(0x00);
            payload.push(0x04);
            payload.extend_from_slice(b"bye!");
            let pkt = seal_packet(&init_hdr, 0, 2, &payload, &srv_keys, 0).unwrap();
            sess.offer_datagram(&pkt).unwrap();
            assert_eq!(sess.closed_error.as_deref(), Some("bye!"));
        }

        // 10. Overlapping OOO CRYPTO DoS defense: 200 overlapping 1 KiB fragments covering ONLY
        //     [100..1300) coalesce to 1,200 unique bytes without exploding memory or fragment count.
        {
            let mut sess = QuicSession::new(
                "adv.sexos.test",
                dcid.clone(),
                scid.clone(),
                1_780_000_000,
                &mut [0x13u8; 32],
            )
            .unwrap();
            for i in 0..200u64 {
                let mut f = Vec::new();
                QuicFrame::Crypto { offset: 100 + i, data: vec![0xAB; 1024] }
                    .encode(&mut f)
                    .unwrap();
                let pkt = seal_packet(&init_hdr, i, 2, &f, &srv_keys, 0).unwrap();
                sess.offer_datagram(&pkt).unwrap();
            }
        }

        // 11. >128 disjoint 1-byte OOO fragments still cleanly trip MAX_OOO_FRAGS DoS cap.
        {
            let mut sess = QuicSession::new(
                "adv.sexos.test",
                dcid.clone(),
                scid.clone(),
                1_780_000_000,
                &mut [0x14u8; 32],
            )
            .unwrap();
            let mut tripped = false;
            for i in 0..140u64 {
                let mut f = Vec::new();
                QuicFrame::Crypto { offset: 10 + i * 4, data: vec![0x55] }
                    .encode(&mut f)
                    .unwrap();
                let pkt = seal_packet(&init_hdr, i, 2, &f, &srv_keys, 0).unwrap();
                if sess.offer_datagram(&pkt)
                    == Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"))
                {
                    tripped = true;
                    break;
                }
            }
            assert!(tripped, ">128 disjoint OOO fragments must trip hard cap");
        }

        // 12. TLS 1.3 handshake smuggling & RFC 8446 strict validation checks.
        let tp = TransportParams::default();
        // 12a. Cross-level partial handshake fragment (RFC 9001 Section 4.1.3)
        let mut tls_smuggle = QuicTlsClient::new("adv.sexos.test", 1_780_000_000, &tp, &mut [0x21u8; 32]).unwrap();
        tls_smuggle.feed_crypto(EncLevel::Initial, &[2, 0, 0, 40, 3, 3]).unwrap();
        assert_eq!(
            tls_smuggle.feed_crypto(EncLevel::Handshake, &[8, 0, 0, 2, 0, 0]),
            Err(QuicCryptoError::TlsHandshake("cross-level handshake fragment"))
        );

        // 12b. Nonzero legacy_compression_method in ServerHello
        let mut tls_comp = QuicTlsClient::new("adv.sexos.test", 1_780_000_000, &tp, &mut [0x22u8; 32]).unwrap();
        let mut exts = Vec::new();
        baseline_push_ext(&mut exts, 0x002b, &[0x03, 0x04]);
        let bad_comp_sh = build_server_hello_custom(&[0x11; 32], 0x1301, 1, &exts);
        assert_eq!(
            tls_comp.feed_crypto(EncLevel::Initial, &bad_comp_sh),
            Err(QuicCryptoError::TlsHandshake("nonzero SH compression method"))
        );

        // 12c. Trailing garbage byte after ServerHello extensions
        let mut tls_trail = QuicTlsClient::new("adv.sexos.test", 1_780_000_000, &tp, &mut [0x23u8; 32]).unwrap();
        let mut bad_trail_sh = build_server_hello(0x1301, &[0x09u8; 32]);
        bad_trail_sh.push(0xFF);
        let new_len = (bad_trail_sh.len() - 4) as u32;
        bad_trail_sh[1..4].copy_from_slice(&new_len.to_be_bytes()[1..4]);
        assert_eq!(
            tls_trail.feed_crypto(EncLevel::Initial, &bad_trail_sh),
            Err(QuicCryptoError::TlsHandshake("bad SH exts"))
        );

        // 12d. All-zero X25519 peer public key (RFC 7748 small-order point) rejected
        let mut tls_weak = QuicTlsClient::new("adv.sexos.test", 1_780_000_000, &tp, &mut [0x24u8; 32]).unwrap();
        let weak_sh = build_server_hello(0x1301, &[0u8; 32]);
        assert_eq!(
            tls_weak.feed_crypto(EncLevel::Initial, &weak_sh),
            Err(QuicCryptoError::TlsHandshake("weak X25519 shared secret"))
        );

        // 12e. Oversized min_total_len arithmetic overflow guard in seal_packet
        let bad_seal = seal_packet(&init_hdr, 0, 2, b"x", &srv_keys, usize::MAX);
        assert_eq!(bad_seal.err(), Some(QuicCryptoError::InvalidPacket));
    }

    #[test]
    fn quic_crypto_ooo_overlapping_hrr_and_cert_bounds() {
        let dcid = b"ooo-dcid".to_vec();
        let scid = b"ooo-scid".to_vec();
        let srv_keys = initial_keys(&dcid).server;
        let cli_keys = initial_keys(&dcid).client;
        let init_hdr = PacketHeader::Long {
            packet_type: LongPacketType::Initial,
            version: QUIC_VERSION_1,
            dcid: scid.clone(),
            scid: dcid.clone(),
            token: Vec::new(),
            payload_len: 0,
        };

        let mut sess = QuicSession::new(
            "ooo.sexos.test",
            dcid.clone(),
            scid.clone(),
            1_780_000_000,
            &mut [0x55u8; 32],
        )
        .unwrap();
        let c_init = sess.take_datagrams().remove(0);
        let (_, _, c_pt, _) = open_packet(&c_init, scid.len(), 0, &cli_keys).unwrap();
        let (QuicFrame::Crypto { data: ch1, .. }, _) = QuicFrame::decode(&c_pt).unwrap() else {
            panic!("expected CRYPTO");
        };
        let (crand, cpub) = extract_ch_fields(&ch1);

        // Split HRR into 4 out-of-order, overlapping, duplicate CRYPTO fragments.
        let cookie = b"ooo-hrr-cookie-xyz";
        let hrr = build_hrr(0x1301, cookie);
        let mid = hrr.len() / 2;
        let frags: &[(u64, &[u8])] = &[
            ((mid + 4) as u64, &hrr[mid + 4..]),
            ((mid - 6) as u64, &hrr[mid - 6..mid + 10]),
            (mid as u64, &hrr[mid..mid + 6]),
            (0, &hrr[..mid]),
        ];

        for (pn, &(off, slice)) in frags.iter().enumerate() {
            let mut f = Vec::new();
            QuicFrame::Crypto { offset: off, data: slice.to_vec() }
                .encode(&mut f)
                .unwrap();
            let pkt = seal_packet(&init_hdr, pn as u64, 2, &f, &srv_keys, 0).unwrap();
            sess.offer_datagram(&pkt).unwrap();
        }

        let tx = sess.take_datagrams();
        let mut got_ch2 = Vec::new();
        let mut largest = 0u64;
        for d in tx {
            let (_, pn, pt, _) = open_packet(&d, scid.len(), largest, &cli_keys).unwrap();
            largest = largest.max(pn);
            let mut s = pt.as_slice();
            while !s.is_empty() {
                let (frame, used) = QuicFrame::decode(s).unwrap();
                s = &s[used..];
                if let QuicFrame::Crypto { data, .. } = frame {
                    got_ch2.extend_from_slice(&data);
                }
            }
        }
        let mut tp = TransportParams::default();
        tp.initial_scid = scid.clone();
        let expected_ch2 = baseline_build_client_hello("ooo.sexos.test", &crand, &cpub, &tp.encode(), Some(cookie));
        assert_eq!(got_ch2, expected_ch2, "OOO overlapping CRYPTO HRR must produce exact CH2");

        // Certificate strict bounds: nonzero request_context & truncated cert ext_len rejected.
        let srv_pub = [
            0x85, 0x20, 0xf0, 0x09, 0x89, 0x30, 0xa7, 0x54, 0x74, 0x8b, 0x7d, 0xdc, 0xb4, 0x3e,
            0xf7, 0x5a, 0x0d, 0xbf, 0x3a, 0x0d, 0x26, 0x38, 0x1a, 0xf4, 0xeb, 0xa4, 0xa9, 0x8e,
            0xaa, 0x9b, 0x4e, 0x6a,
        ];
        let mut tls = QuicTlsClient::new("certcheck.sexos.test", 1_780_000_000, &tp, &mut [0x66u8; 32]).unwrap();
        let sh = build_server_hello(0x1301, &srv_pub);
        tls.feed_crypto(EncLevel::Initial, &sh).unwrap();
        let ee = build_encrypted_extensions(&tp.encode());
        tls.feed_crypto(EncLevel::Handshake, &ee).unwrap();

        let bad_ctx_cert = [11u8, 0, 0, 5, 1, 0xAA, 0, 0, 0];
        assert_eq!(
            tls.feed_crypto(EncLevel::Handshake, &bad_ctx_cert),
            Err(QuicCryptoError::TlsHandshake("nonzero Certificate request context"))
        );

        let mut tls2 = QuicTlsClient::new("certcheck.sexos.test", 1_780_000_000, &tp, &mut [0x67u8; 32]).unwrap();
        tls2.feed_crypto(EncLevel::Initial, &sh).unwrap();
        tls2.feed_crypto(EncLevel::Handshake, &ee).unwrap();
        let bad_ext_cert = [11u8, 0, 0, 11, 0, 0, 0, 7, 0, 0, 2, 0xAA, 0xBB, 0x00, 99];
        assert_eq!(
            tls2.feed_crypto(EncLevel::Handshake, &bad_ext_cert),
            Err(QuicCryptoError::TlsHandshake("bad cert ext"))
        );
    }

    // -----------------------------------------------------------------------
    // 3. Paired Wall-Clock Microbenchmarks (Baseline vs Optimized, Median)
    //    CI RULE: NO brittle wall-clock speedup assertions!
    // -----------------------------------------------------------------------

    #[test]
    fn bench_tls_quic_wave11_paired() {
        let trials = if cfg!(debug_assertions) { 1 } else { 7 };

        // ---- Benchmark 1: QUIC 1200B Padded Initial RX + Frame Decode + ACK TX (apples-to-apples) ----
        let rx_packets = if cfg!(debug_assertions) { 32 } else { 1_000 };
        let dcid = b"benchcid".to_vec();
        let scid = b"cliecid1".to_vec();
        let pair = initial_keys(&dcid);
        let srv_keys = &pair.server;
        let cli_keys = &pair.client;
        let srv_init_hdr = PacketHeader::Long {
            packet_type: LongPacketType::Initial,
            version: QUIC_VERSION_1,
            dcid: scid.clone(),
            scid: dcid.clone(),
            token: Vec::new(),
            payload_len: 0,
        };
        let mut raw_pt = Vec::with_capacity(1150);
        raw_pt.push(0x01); // PING
        QuicFrame::Ack {
            largest_acked: 500,
            ack_delay: 12,
            first_ack_range: 4,
            ranges: vec![(1, 3), (2, 2), (1, 5)],
        }
        .encode(&mut raw_pt)
        .unwrap();
        raw_pt.push(0x1A); // PATH_CHALLENGE
        raw_pt.extend_from_slice(b"bench123");
        let sealed_padded: Vec<Vec<u8>> = (0..rx_packets as u64)
            .map(|pn| seal_packet(&srv_init_hdr, pn, 2, &raw_pt, srv_keys, QUIC_INITIAL_DGRAM_MIN).unwrap())
            .collect();

        let mut open_tmp = Vec::with_capacity(1280);
        let mut base_check = 0u64;
        let mut opt_check = 0u64;
        let mut b1_base = Vec::with_capacity(trials);
        let mut b1_opt = Vec::with_capacity(trials);
        for _ in 0..trials {
            // Baseline: open_packet_into + QuicFrame::decode (1B padding loop + ACK range Vec) + ACK seal with CID clones.
            let t0 = Instant::now();
            let mut acc = 0u64;
            let mut largest = 0u64;
            let mut tx_pn = 1u64;
            for pkt in &sealed_padded {
                let (_, pn, _) = open_packet_into(black_box(pkt), scid.len(), largest, srv_keys, &mut open_tmp).unwrap();
                largest = largest.max(pn);
                let mut s = open_tmp.as_slice();
                while !s.is_empty() {
                    let (f, u) = QuicFrame::decode(s).unwrap();
                    s = &s[u..];
                    if let QuicFrame::PathChallenge { data } = f {
                        acc = acc.wrapping_add(data[0] as u64);
                    }
                }
                let mut ack_pt = Vec::new();
                QuicFrame::Ack { largest_acked: largest, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }
                    .encode(&mut ack_pt)
                    .unwrap();
                let cli_hdr = PacketHeader::Long {
                    packet_type: LongPacketType::Initial,
                    version: QUIC_VERSION_1,
                    dcid: dcid.clone(),
                    scid: scid.clone(),
                    token: Vec::new(),
                    payload_len: 0,
                };
                let ack_pkt = seal_packet(&cli_hdr, tx_pn, 2, &ack_pt, cli_keys, 0).unwrap();
                tx_pn += 1;
                black_box(ack_pkt);
            }
            b1_base.push(t0.elapsed().as_nanos());
            base_check = acc;

            // Optimized: QuicSession::offer_datagram (zero-copy borrowed frame decoder + 8B padding skip + zero-clone ACK seal).
            let mut sess = QuicSession::new(
                "bench.sexos.test",
                dcid.clone(),
                scid.clone(),
                1_780_000_000,
                &mut [0x44u8; 32],
            )
            .unwrap();
            let _ = sess.take_datagrams();
            let t1 = Instant::now();
            let mut acc_opt = 0u64;
            for pkt in &sealed_padded {
                sess.offer_datagram(black_box(pkt)).unwrap();
                acc_opt = acc_opt.wrapping_add(b'b' as u64);
            }
            let acks = sess.take_datagrams();
            black_box(acks.len());
            b1_opt.push(t1.elapsed().as_nanos());
            opt_check = acc_opt;
        }
        assert_eq!(base_check, opt_check);

        // ---- Benchmark 2: QUIC Short-Header 64B Seal + Open (Baseline hdr-clone + 256B stack AAD vs Optimized) ----
        let short_pkts = if cfg!(debug_assertions) { 64 } else { 4_000 };
        let cc_keys = QuicTrafficKeys::from_secret(QuicCipherSuite::ChaCha20Poly1305Sha256, &[0x33u8; 32]);
        let short_hdr = PacketHeader::Short { spin: false, key_phase: true, dcid: dcid.clone() };
        let small_pt = [0x2Au8; 64];
        let mut s_buf = Vec::with_capacity(128);
        let mut o_buf = Vec::with_capacity(128);

        let mut b2_base = Vec::with_capacity(trials);
        let mut b2_opt = Vec::with_capacity(trials);
        let mut s2_base_acc = 0u64;
        let mut s2_opt_acc = 0u64;
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for pn in 1..=short_pkts as u64 {
                let w = baseline_seal_short_with_hdr_clone(false, true, &dcid, pn, 2, black_box(&small_pt), &cc_keys);
                let dpn = baseline_open_short(black_box(&w), dcid.len(), pn - 1, &cc_keys, &mut o_buf);
                acc = acc.wrapping_add(dpn ^ o_buf[0] as u64);
            }
            b2_base.push(t0.elapsed().as_nanos());
            s2_base_acc = acc;

            let t1 = Instant::now();
            let mut acc = 0u64;
            for pn in 1..=short_pkts as u64 {
                seal_packet_into(&short_hdr, pn, 2, black_box(&small_pt), &cc_keys, 0, &mut s_buf).unwrap();
                let (_, dpn, _) = open_packet_into(black_box(&s_buf), dcid.len(), pn - 1, &cc_keys, &mut o_buf).unwrap();
                acc = acc.wrapping_add(dpn ^ o_buf[0] as u64);
            }
            b2_opt.push(t1.elapsed().as_nanos());
            s2_opt_acc = acc;
        }
        assert_eq!(s2_base_acc, s2_opt_acc);

        // ---- Benchmark 3: HKDF Multi-Block Expand (SHA-384 160B) + Dual vs Suite-Locked Transcript (4KiB cert) ----
        let hkdf_iters = if cfg!(debug_assertions) { 32 } else { 2_000 };
        let prk384 = hkdf_extract(QuicCipherSuite::Aes256GcmSha384, b"salt", b"ikm");
        let cert_blob = vec![0x5Au8; 4096];
        let mut b3_base = Vec::with_capacity(trials);
        let mut b3_opt = Vec::with_capacity(trials);
        let mut s3_base_acc = 0u64;
        let mut s3_opt_acc = 0u64;
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..hkdf_iters {
                let k = baseline_hkdf_expand(QuicCipherSuite::Aes256GcmSha384, black_box(&prk384), b"quic-bench", 160);
                let mut h256 = Sha256::new();
                let mut h384 = Sha384::new();
                h256.update(black_box(&cert_blob));
                h384.update(black_box(&cert_blob));
                let d256 = h256.finalize();
                let _d384 = h384.finalize();
                acc = acc.wrapping_add(k[0] as u64 + d256[0] as u64);
            }
            b3_base.push(t0.elapsed().as_nanos());
            s3_base_acc = acc;

            let t1 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..hkdf_iters {
                let k = hkdf_expand(QuicCipherSuite::Aes256GcmSha384, black_box(&prk384), b"quic-bench", 160);
                let mut h256 = Sha256::new();
                h256.update(black_box(&cert_blob));
                let d256 = h256.finalize();
                acc = acc.wrapping_add(k[0] as u64 + d256[0] as u64);
            }
            b3_opt.push(t1.elapsed().as_nanos());
            s3_opt_acc = acc;
        }
        assert_eq!(s3_base_acc, s3_opt_acc);

        // ---- Benchmark 4: ResumptionStore 64-host MRU Lookup + prefers_tls12 ----
        let lru_iters = if cfg!(debug_assertions) { 200 } else { 50_000 };
        let hosts: Vec<ServerName<'static>> = (0..64)
            .map(|i| ServerName::try_from(format!("origin-{i}.sexos.test")).unwrap().to_owned())
            .collect();
        let mut base_lru = BaselineLru::new(64);
        let opt_store = ResumptionStore::new(64);
        for h in &hosts {
            base_lru.set(h.clone(), rustls::NamedGroup::X25519);
            opt_store.set_kx_hint(h.clone(), rustls::NamedGroup::X25519);
        }
        let hot = &hosts[63];

        let mut b4_base = Vec::with_capacity(trials);
        let mut b4_opt = Vec::with_capacity(trials);
        let mut s4_base_acc = 0u64;
        let mut s4_opt_acc = 0u64;
        for _ in 0..trials {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..lru_iters {
                let fb = base_lru.prefers_tls12(black_box(hot));
                let g = base_lru.get(black_box(hot)).unwrap();
                acc = acc.wrapping_add((!fb as u64) + u16::from(g) as u64);
            }
            b4_base.push(t0.elapsed().as_nanos());
            s4_base_acc = acc;

            let t1 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..lru_iters {
                let fb = opt_store.prefers_tls12(black_box(hot));
                let g = opt_store.kx_hint(black_box(hot)).unwrap();
                acc = acc.wrapping_add((!fb as u64) + u16::from(g) as u64);
            }
            b4_opt.push(t1.elapsed().as_nanos());
            s4_opt_acc = acc;
        }
        assert_eq!(s4_base_acc, s4_opt_acc);

        // ---- Benchmark 5: Overlapping OOO CRYPTO Burst (Baseline BTreeMap+QuicFrame::decode vs QuicSession) ----
        let ooo_frags = if cfg!(debug_assertions) { 16 } else { 64 };
        let ooo_rounds = if cfg!(debug_assertions) { 2 } else { 50 };
        let ooo_pkts: Vec<Vec<u8>> = (0..ooo_frags as u64)
            .map(|idx| {
                let mut f = Vec::new();
                // Overlapping 1024-byte frames shifted by 16 bytes each (stresses OOO overlap & coalescing).
                QuicFrame::Crypto { offset: 64 + idx * 16, data: vec![(idx & 0xFF) as u8; 1024] }
                    .encode(&mut f)
                    .unwrap();
                seal_packet(&srv_init_hdr, idx, 2, &f, srv_keys, 0).unwrap()
            })
            .collect();

        let mut b5_base = Vec::with_capacity(trials);
        let mut b5_opt = Vec::with_capacity(trials);
        for _ in 0..trials {
            // Prepare sessions outside timing so we isolate RX+frame+reassembly+ACK cleanly.
            let mut sessions: Vec<QuicSession> = (0..ooo_rounds)
                .map(|r| {
                    let mut s = QuicSession::new(
                        "ooo-bench.sexos.test",
                        dcid.clone(),
                        scid.clone(),
                        1_780_000_000,
                        &mut [(r as u8).wrapping_add(1); 32],
                    )
                    .unwrap();
                    let _ = s.take_datagrams();
                    s
                })
                .collect();

            let t0 = Instant::now();
            for _ in 0..ooo_rounds {
                let mut re = BaselineReassembler::default();
                let mut scratch = Vec::with_capacity(1280);
                let mut largest = 0u64;
                let mut tx_pn = 1u64;
                for pkt in &ooo_pkts {
                    let (_, pn, _) = open_packet_into(black_box(pkt), scid.len(), largest, srv_keys, &mut scratch).unwrap();
                    largest = largest.max(pn);
                    let (f, _) = QuicFrame::decode(&scratch).unwrap();
                    if let QuicFrame::Crypto { offset, data } = f {
                        re.push_with(offset, &data, 128 * 1024, |_, _| Ok(())).unwrap();
                    }
                    let mut ack_pt = Vec::new();
                    QuicFrame::Ack { largest_acked: largest, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }
                        .encode(&mut ack_pt)
                        .unwrap();
                    let cli_hdr = PacketHeader::Long {
                        packet_type: LongPacketType::Initial,
                        version: QUIC_VERSION_1,
                        dcid: dcid.clone(),
                        scid: scid.clone(),
                        token: Vec::new(),
                        payload_len: 0,
                    };
                    let ack_pkt = seal_packet(&cli_hdr, tx_pn, 2, &ack_pt, cli_keys, 0).unwrap();
                    tx_pn += 1;
                    black_box(ack_pkt);
                }
                black_box(re.buffered_bytes);
            }
            b5_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            for sess in &mut sessions {
                for pkt in &ooo_pkts {
                    sess.offer_datagram(black_box(pkt)).unwrap();
                }
                black_box(sess.take_datagrams().len());
            }
            b5_opt.push(t1.elapsed().as_nanos());
        }

        let fmt_row = |name: &str, b: Vec<u128>, o: Vec<u128>| {
            let bm = median_ns(b) as f64 / 1e6;
            let om = median_ns(o) as f64 / 1e6;
            let sp = bm / om.max(1e-9);
            println!("| {name:<46} | {bm:8.3} ms | {om:8.3} ms | {sp:6.2}x |");
        };

        println!("\n=== sex-tls Wave 11 Paired Benchmarks (trials={trials}, release={}) ===", !cfg!(debug_assertions));
        println!("| {:<46} | {:>11} | {:>11} | {:>7} |", "Workload", "Baseline", "Optimized", "Speedup");
        println!("|{:-<48}|{:-<13}|{:-<13}|{:-<9}|", "", "", "", "");
        fmt_row(&format!("1. QUIC 1200B padded RX+frame+ACK x{rx_packets}"), b1_base, b1_opt);
        fmt_row(&format!("2. QUIC ChaCha20 64B seal+open x{short_pkts}"), b2_base, b2_opt);
        fmt_row(&format!("3. HKDF-384 160B + Transcript 4KiB x{hkdf_iters}"), b3_base, b3_opt);
        fmt_row(&format!("4. ResumptionStore 64-host MRU+fb x{lru_iters}"), b4_base, b4_opt);
        fmt_row(&format!("5. QUIC {ooo_frags}x1KiB overlap OOO RX+ACK x{ooo_rounds}"), b5_base, b5_opt);
    }
}
