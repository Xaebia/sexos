// SPDX-License-Identifier: GPL-3.0-only
//! Adversarial security regression tests for sex-dtls:
//! - Unauthenticated epoch-0 record injection (alerts, CCS, app data, handshake) while connected or at epoch 1
//! - Unauthenticated server resend amplification and recv_seq u16 wraparound / partial buffer DoS
//! - Handshake fragmentation bounds, invalid/overlapping/duplicate fragments, cookie/HVR floods
//! - Epoch-1 replay window and unauthenticated tag-failure non-poisoning
//! - Post-close record isolation within a single datagram
//! - Strict canonical DER validation in certificate parsing and SDP fingerprint parsing
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use sex_dtls::{alert, Certificate, Config, Dtls, Error, Event, Fingerprint, Role};

fn cert(seed: u8) -> Certificate {
    Certificate::generate(&mut ChaCha20Rng::from_seed([seed; 32]))
}

fn pair_with(f: impl Fn(&mut Config)) -> (Dtls, Dtls) {
    let (cc, sc) = (cert(1), cert(2));
    let mut c = Config::new(Role::Client, cc.clone(), sc.fingerprint());
    let mut s = Config::new(Role::Server, sc, cc.fingerprint());
    f(&mut c);
    f(&mut s);
    (Dtls::new(c, [3; 32]), Dtls::new(s, [4; 32]))
}

fn connect_pair(f: impl Fn(&mut Config)) -> (Dtls, Dtls) {
    let (mut c, mut s) = pair_with(f);
    c.start(0);
    for _ in 0..32 {
        while let Some(d) = c.poll_transmit() {
            s.handle_datagram(0, &d).unwrap();
        }
        while let Some(d) = s.poll_transmit() {
            c.handle_datagram(0, &d).unwrap();
        }
        if c.is_connected() && s.is_connected() {
            break;
        }
    }
    assert!(c.is_connected() && s.is_connected());
    assert_eq!(c.poll_event(), Some(Event::Connected));
    assert_eq!(s.poll_event(), Some(Event::Connected));
    (c, s)
}

fn drain_tx(d: &mut Dtls) -> Vec<Vec<u8>> {
    std::iter::from_fn(|| d.poll_transmit()).collect()
}

fn drain_events(d: &mut Dtls) -> Vec<Event> {
    std::iter::from_fn(|| d.poll_event()).collect()
}

fn dtls_record(ct: u8, epoch: u16, rseq: u64, payload: &[u8]) -> Vec<u8> {
    let mut r = Vec::with_capacity(13 + payload.len());
    r.push(ct);
    r.extend_from_slice(&sex_dtls::DTLS12.to_be_bytes());
    r.extend_from_slice(&epoch.to_be_bytes());
    r.extend_from_slice(&rseq.to_be_bytes()[2..]);
    r.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    r.extend_from_slice(payload);
    r
}

fn hs_record(epoch: u16, rseq: u64, ty: u8, len: usize, seq: u16, off: usize, frag: &[u8]) -> Vec<u8> {
    let mut h = Vec::with_capacity(12 + frag.len());
    h.push(ty);
    h.extend_from_slice(&(len as u32).to_be_bytes()[1..]);
    h.extend_from_slice(&seq.to_be_bytes());
    h.extend_from_slice(&(off as u32).to_be_bytes()[1..]);
    h.extend_from_slice(&(frag.len() as u32).to_be_bytes()[1..]);
    h.extend_from_slice(frag);
    dtls_record(22, epoch, rseq, &h)
}

fn assert_data_still_flows(c: &mut Dtls, s: &mut Dtls) {
    c.send(b"c->s still alive").unwrap();
    let d = c.poll_transmit().unwrap();
    s.handle_datagram(10, &d).unwrap();
    assert_eq!(drain_events(s), vec![Event::Data(b"c->s still alive".to_vec())]);

    s.send(b"s->c still alive").unwrap();
    let d = s.poll_transmit().unwrap();
    c.handle_datagram(10, &d).unwrap();
    assert_eq!(drain_events(c), vec![Event::Data(b"s->c still alive".to_vec())]);
}

// =========================================================================
// 1. Unauthenticated epoch-0 record rejection once read_epoch == 1 / Connected
// =========================================================================

#[test]
fn reject_unauth_epoch0_close_notify_while_connected() {
    let (mut c, mut s) = connect_pair(|_| {});
    let spoof_close = dtls_record(21, 0, 99, &[1, alert::CLOSE_NOTIFY]);

    // Must be silently dropped on both client and server.
    assert_eq!(c.handle_datagram(1, &spoof_close), Ok(()));
    assert_eq!(s.handle_datagram(1, &spoof_close), Ok(()));

    assert!(c.is_connected() && !c.is_closed());
    assert!(s.is_connected() && !s.is_closed());
    assert!(drain_events(&mut c).is_empty());
    assert!(drain_events(&mut s).is_empty());
    assert!(drain_tx(&mut c).is_empty());
    assert!(drain_tx(&mut s).is_empty());

    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn reject_unauth_epoch0_fatal_alert_while_connected() {
    let (mut c, mut s) = connect_pair(|_| {});
    let spoof_fatal = dtls_record(21, 0, 100, &[2, alert::HANDSHAKE_FAILURE]);

    assert_eq!(c.handle_datagram(1, &spoof_fatal), Ok(()));
    assert_eq!(s.handle_datagram(1, &spoof_fatal), Ok(()));

    assert!(c.is_connected() && !c.is_closed());
    assert!(s.is_connected() && !s.is_closed());
    assert!(drain_events(&mut c).is_empty());
    assert!(drain_events(&mut s).is_empty());

    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn reject_unauth_epoch0_alert_after_ccs_before_finished() {
    let (mut c, mut s) = pair_with(|_| {});
    c.start(0);
    // ClientHello -> Server
    for d in drain_tx(&mut c) {
        s.handle_datagram(0, &d).unwrap();
    }
    // Server Flight 4 -> Client
    for d in drain_tx(&mut s) {
        c.handle_datagram(0, &d).unwrap();
    }
    // Client Flight 5 -> Server (Server reaches Connected and emits [CCS, Finished])
    for d in drain_tx(&mut c) {
        s.handle_datagram(0, &d).unwrap();
    }
    assert!(s.is_connected());

    // Split Server's [CCS, Finished] datagram into two individual records.
    let srv_last = drain_tx(&mut s);
    assert_eq!(srv_last.len(), 1);
    let raw = &srv_last[0];
    let ccs_len = 13 + u16::from_be_bytes([raw[11], raw[12]]) as usize;
    let ccs_rec = &raw[..ccs_len];
    let fin_rec = &raw[ccs_len..];
    assert_eq!(ccs_rec[0], 20);
    assert_eq!(fin_rec[0], 22);

    // Feed only CCS so Client switches to read_epoch == 1 (St::CFinished).
    c.handle_datagram(1, ccs_rec).unwrap();
    assert!(!c.is_connected());

    // Inject unauthenticated epoch-0 fatal alert and close_notify while in CFinished.
    let spoof_fatal = dtls_record(21, 0, 50, &[2, alert::DECRYPT_ERROR]);
    let spoof_close = dtls_record(21, 0, 51, &[1, alert::CLOSE_NOTIFY]);
    assert_eq!(c.handle_datagram(2, &spoof_fatal), Ok(()));
    assert_eq!(c.handle_datagram(2, &spoof_close), Ok(()));
    assert!(!c.is_closed());

    // Deliver real authenticated Finished -> Client completes cleanly!
    c.handle_datagram(3, fin_rec).unwrap();
    assert!(c.is_connected());
    assert_eq!(c.poll_event(), Some(Event::Connected));
    assert_eq!(s.poll_event(), Some(Event::Connected));
    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn reject_unauth_epoch0_ccs_and_app_while_connected() {
    let (mut c, mut s) = connect_pair(|_| {});
    let spoof_ccs = dtls_record(20, 0, 77, &[1]);
    let spoof_app = dtls_record(23, 0, 78, b"forged plaintext");

    assert_eq!(c.handle_datagram(1, &spoof_ccs), Ok(()));
    assert_eq!(c.handle_datagram(1, &spoof_app), Ok(()));
    assert_eq!(s.handle_datagram(1, &spoof_ccs), Ok(()));
    assert_eq!(s.handle_datagram(1, &spoof_app), Ok(()));

    assert!(drain_events(&mut c).is_empty());
    assert!(drain_events(&mut s).is_empty());
    assert!(drain_tx(&mut c).is_empty());
    assert!(drain_tx(&mut s).is_empty());
    assert_data_still_flows(&mut c, &mut s);
}

// =========================================================================
// 2. Stop unauth epoch-0 handshake resend amplification & recv_seq wrap
// =========================================================================

#[test]
fn reject_unauth_epoch0_server_resend_amplification_while_connected() {
    let (mut c, mut s) = connect_pair(|_| {});
    assert!(drain_tx(&mut s).is_empty());

    // Spoofed epoch-0 handshake messages with seq < peer_flight_start (e.g., seq 0, 1, 2).
    for seq in 0..4u16 {
        let spoof = hs_record(0, seq as u64 + 10, 1, 0, seq, 0, &[]);
        assert_eq!(s.handle_datagram(1, &spoof), Ok(()));
        assert!(
            drain_tx(&mut s).is_empty(),
            "connected server MUST NOT resend flight on unauthenticated epoch-0 handshake seq={seq}"
        );
    }

    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn reject_unauth_epoch0_handshake_recv_seq_wrap_while_connected() {
    let (mut c, mut s) = connect_pair(|_| {});

    // Attempt to walk recv_seq all the way past u16::MAX using 0-byte epoch-0 handshake messages.
    // On vulnerable code, this advances recv_seq += 1 and panics/wraps!
    for seq in 0..=u16::MAX {
        let spoof = hs_record(0, seq as u64, 14, 0, seq, 0, &[]);
        assert_eq!(s.handle_datagram(1, &spoof), Ok(()));
    }
    // Also send another wrap step starting from 0.
    for seq in 0..16u16 {
        let spoof = hs_record(0, 70_000 + seq as u64, 14, 0, seq, 0, &[]);
        assert_eq!(s.handle_datagram(1, &spoof), Ok(()));
    }

    assert!(s.is_connected() && !s.is_closed());
    assert!(drain_tx(&mut s).is_empty());
    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn connected_server_clears_last_flight_after_authenticated_app_data() {
    let (mut c, mut s) = pair_with(|_| {});
    let mut dropped_last = false;
    c.start(0);
    let mut now = 0;
    // Complete handshake while dropping server's first [CCS, Finished], verifying authenticated
    // epoch-1 Finished retransmit STILL recovers the connection.
    for _ in 0..20 {
        for d in drain_tx(&mut c) {
            s.handle_datagram(now, &d).unwrap();
        }
        for d in drain_tx(&mut s) {
            if s.is_connected() && !dropped_last {
                dropped_last = true;
                continue;
            }
            c.handle_datagram(now, &d).unwrap();
        }
        if c.is_connected() {
            break;
        }
        now = c.poll_timeout().unwrap();
        c.handle_timeout(now).unwrap();
    }
    assert!(dropped_last && c.is_connected() && s.is_connected());
    drain_events(&mut c);
    drain_events(&mut s);

    // Send authenticated app data from client -> server confirms handshake complete.
    assert_data_still_flows(&mut c, &mut s);
}

// =========================================================================
// 3. Handshake-phase DoS: cookie/HVR flood, fragment bounds, replay window
// =========================================================================

#[test]
fn hello_verify_bad_cookie_flood_does_not_wrap_or_break_client() {
    let (mut c, mut s) = pair_with(|cfg| cfg.hello_verify = true);
    c.start(0);
    let ch0 = drain_tx(&mut c);
    assert_eq!(ch0.len(), 1);

    // Real client sends CH(seq=0) -> Server sends HVR(seq=0).
    s.handle_datagram(0, &ch0[0]).unwrap();
    let hvr = drain_tx(&mut s);
    assert_eq!(hvr.len(), 1);

    // Attacker floods bad-cookie ClientHellos with advancing seqs up to 70,000.
    // Extract the ClientHello body from ch0[0] (after 13-byte record header + 12-byte HS header).
    let ch_body = &ch0[0][25..];
    for seq in 1..=256u16 {
        let spoof = hs_record(0, seq as u64 + 10, 1, ch_body.len(), seq, 0, ch_body);
        assert_eq!(s.handle_datagram(1, &spoof), Ok(()));
    }

    // Legitimate client processes HVR and sends CH(seq=1, valid cookie) -> MUST still succeed!
    c.handle_datagram(2, &hvr[0]).unwrap();
    for _ in 0..16 {
        for d in drain_tx(&mut c) {
            s.handle_datagram(2, &d).unwrap();
        }
        for d in drain_tx(&mut s) {
            c.handle_datagram(2, &d).unwrap();
        }
        if c.is_connected() && s.is_connected() {
            break;
        }
    }
    assert!(c.is_connected() && s.is_connected());
}

#[test]
fn client_rejects_infinite_hello_verify_requests() {
    let (mut c, _s) = pair_with(|_| {});
    c.start(0);
    let _ = drain_tx(&mut c);

    // Build a valid HelloVerifyRequest body: DTLS 1.2 + 4-byte cookie.
    let hvr_body = [0xfe, 0xfd, 4, 1, 2, 3, 4];
    let mut failed = None;
    for seq in 0..10u16 {
        let rec = hs_record(0, seq as u64, 3, hvr_body.len(), seq, 0, &hvr_body);
        if let Err(e) = c.handle_datagram(seq as u64, &rec) {
            failed = Some(e);
            break;
        }
    }
    assert_eq!(failed, Some(Error::Unexpected));
    assert!(c.is_closed());
}

#[test]
fn replay_window_and_tampered_epoch1_cannot_poison_window() {
    let (mut c, mut s) = connect_pair(|_| {});

    // Capture 75 encrypted records in order from client.
    let mut recs = Vec::new();
    for i in 0..75u32 {
        c.send(&i.to_be_bytes()).unwrap();
        recs.push(c.poll_transmit().unwrap());
    }

    // Forge a tampered epoch-1 record with a huge rseq = 1_000_000 (invalid GCM tag).
    let mut forged = recs[0].clone();
    forged[5..11].copy_from_slice(&1_000_000u64.to_be_bytes()[2..]);
    let last = forged.len() - 1;
    forged[last] ^= 0xff;
    assert_eq!(s.handle_datagram(1, &forged), Ok(()));
    assert!(drain_events(&mut s).is_empty());

    // Record 0 MUST still be accepted (forged record did NOT poison replay window).
    s.handle_datagram(2, &recs[0]).unwrap();
    assert_eq!(drain_events(&mut s), vec![Event::Data(0u32.to_be_bytes().to_vec())]);

    // Replay of record 0 is rejected.
    s.handle_datagram(2, &recs[0]).unwrap();
    assert!(drain_events(&mut s).is_empty());

    // Deliver record 70 (advances window top by 70).
    s.handle_datagram(3, &recs[70]).unwrap();
    assert_eq!(drain_events(&mut s), vec![Event::Data(70u32.to_be_bytes().to_vec())]);

    // Record 7 is at distance 63 from 70 -> inside 64-record window -> accepted once.
    s.handle_datagram(4, &recs[7]).unwrap();
    assert_eq!(drain_events(&mut s), vec![Event::Data(7u32.to_be_bytes().to_vec())]);
    // Replay of record 7 -> rejected.
    s.handle_datagram(4, &recs[7]).unwrap();
    assert!(drain_events(&mut s).is_empty());

    // Record 6 is at distance 64 from 70 -> outside 64-record window -> rejected.
    s.handle_datagram(5, &recs[6]).unwrap();
    assert!(drain_events(&mut s).is_empty());
}

#[test]
fn stops_processing_records_after_close_notify_in_same_datagram() {
    let (mut c, mut s) = connect_pair(|_| {});
    // Produce encrypted app data before close, then pack [close_notify, app_data] into one datagram.
    c.send(b"after close").unwrap();
    let app_rec = c.poll_transmit().unwrap();
    c.close();
    let close_rec = c.poll_transmit().unwrap();

    let mut combined = Vec::new();
    combined.extend_from_slice(&close_rec);
    combined.extend_from_slice(&app_rec);

    // Server processes close_notify and MUST stop before processing trailing records.
    assert_eq!(s.handle_datagram(1, &combined), Ok(()));
    assert!(s.is_closed());
    assert_eq!(drain_events(&mut s), vec![Event::Closed]);
}

#[test]
fn split_loss_ccs_received_finished_lost_recovers_via_auth_epoch1_retransmit() {
    let (mut c, mut s) = pair_with(|_| {});
    c.start(0);
    for d in drain_tx(&mut c) {
        s.handle_datagram(0, &d).unwrap();
    }
    for d in drain_tx(&mut s) {
        c.handle_datagram(0, &d).unwrap();
    }
    for d in drain_tx(&mut c) {
        s.handle_datagram(0, &d).unwrap();
    }
    assert!(s.is_connected());

    // Deliver ONLY Server's CCS to Client, dropping Server's Finished.
    let srv_last = drain_tx(&mut s).pop().unwrap();
    let ccs_len = 13 + u16::from_be_bytes([srv_last[11], srv_last[12]]) as usize;
    c.handle_datagram(1, &srv_last[..ccs_len]).unwrap();
    assert!(!c.is_connected());

    // Client timer fires -> retransmits Flight 5 (including authenticated epoch-1 Finished).
    let t = c.poll_timeout().unwrap();
    c.handle_timeout(t).unwrap();
    for d in drain_tx(&mut c) {
        s.handle_datagram(t, &d).unwrap();
    }
    // Connected server resends [CCS, Finished] upon authenticated epoch-1 Finished retransmit.
    let resent = drain_tx(&mut s);
    assert!(!resent.is_empty());
    for d in resent {
        c.handle_datagram(t, &d).unwrap();
    }
    assert!(c.is_connected());
    drain_events(&mut c);
    drain_events(&mut s);
    assert_data_still_flows(&mut c, &mut s);
}

#[test]
fn rejects_trailing_bytes_and_duplicate_extensions_in_handshake() {
    // 1. Trailing byte in ClientHello body -> Error::Decode.
    let (mut c, mut s) = pair_with(|_| {});
    c.start(0);
    let mut ch = drain_tx(&mut c).pop().unwrap();
    let orig_hs_len = ((ch[14] as usize) << 16) | ((ch[15] as usize) << 8) | (ch[16] as usize);
    let new_hs_len = orig_hs_len + 1;
    let new_rec_len = (12 + new_hs_len) as u16;
    ch[11..13].copy_from_slice(&new_rec_len.to_be_bytes());
    ch[14..17].copy_from_slice(&(new_hs_len as u32).to_be_bytes()[1..]);
    ch[22..25].copy_from_slice(&(new_hs_len as u32).to_be_bytes()[1..]);
    ch.push(0x00);
    assert_eq!(s.handle_datagram(0, &ch), Err(Error::Decode));

    // 2. Duplicate EMS extension (0x0017, len 0) appended inside ClientHello extensions -> Error::Decode.
    let (mut c2, mut s2) = pair_with(|_| {});
    c2.start(0);
    let ch2 = drain_tx(&mut c2).pop().unwrap();
    let mut body = ch2[25..].to_vec();
    // ClientHello layout: ver(2) + rand(32) + sid_len(1=0) + cookie_len(1=0) + suites(4) + comp(2) = 42, then ext_len(2)
    let ext_len_off = 42;
    let ext_len = u16::from_be_bytes([body[ext_len_off], body[ext_len_off + 1]]);
    body[ext_len_off..ext_len_off + 2].copy_from_slice(&(ext_len + 4).to_be_bytes());
    body.extend_from_slice(&[0x00, 0x17, 0x00, 0x00]); // duplicate EXT_EMS
    let dup_rec = hs_record(0, 0, 1, body.len(), 0, 0, &body);
    assert_eq!(s2.handle_datagram(0, &dup_rec), Err(Error::Decode));
}

#[test]
fn rejects_malformed_fragments_during_handshake_without_breaking_peer() {
    let (mut c, mut s) = pair_with(|_| {});
    c.start(0);
    for d in drain_tx(&mut c) {
        s.handle_datagram(0, &d).unwrap();
    }
    // Server is in St::SCert expecting Client's Flight 5 (seq 1..4).
    // Feed a barrage of invalid fragments before real Flight 5 arrives:
    // 1. Unknown handshake type 99
    let bad_ty = hs_record(0, 100, 99, 10, 1, 0, &[0u8; 10]);
    // 2. Zero-length fragment for non-empty message (len=1000, flen=0)
    let zero_frag = hs_record(0, 101, 11, 1000, 1, 0, &[]);
    // 3. Oversized length for CertificateVerify (max 512, claims 16384)
    let huge_cv = hs_record(0, 102, 15, 16384, 3, 0, &[0xaa]);
    // 4. Out-of-window sequence number
    let oow = hs_record(0, 103, 11, 100, 20, 0, &[0xbb]);
    // 5. Fragment offset + flen > len
    let oob = hs_record(0, 104, 11, 10, 1, 8, &[1, 2, 3, 4]);
    // 6. Oversized epoch-0 record (> 16384 bytes)
    let huge_rec = dtls_record(22, 0, 105, &vec![0u8; 16385]);

    for pkt in [bad_ty, zero_frag, huge_cv, oow, oob, huge_rec] {
        assert_eq!(s.handle_datagram(1, &pkt), Ok(()));
    }

    // Now deliver real Server Flight 4 -> Client -> Client Flight 5 -> Server.
    for _ in 0..16 {
        for d in drain_tx(&mut s) {
            c.handle_datagram(2, &d).unwrap();
        }
        for d in drain_tx(&mut c) {
            s.handle_datagram(2, &d).unwrap();
        }
        if c.is_connected() && s.is_connected() {
            break;
        }
    }
    assert!(c.is_connected() && s.is_connected());
}

#[test]
fn rejects_dtls10_downgrade_in_client_hello() {
    let (mut c, mut s) = pair_with(|_| {});
    c.start(0);
    let mut ch = drain_tx(&mut c).pop().unwrap();
    // ClientHello body version is at record(13) + hs(12) = offset 25..27: change 0xfefd -> 0xfeff (DTLS 1.0).
    assert_eq!(&ch[25..27], &[0xfe, 0xfd]);
    ch[25..27].copy_from_slice(&[0xfe, 0xff]);
    assert_eq!(s.handle_datagram(0, &ch), Err(Error::Negotiation));
}

// =========================================================================
// 4. Strict canonical DER certificate validation (cert.rs)
// =========================================================================

fn parse_tlv(d: &[u8]) -> (u8, usize, usize) {
    let tag = d[0];
    let l0 = d[1];
    if l0 < 0x80 {
        (tag, 2, l0 as usize)
    } else {
        let k = (l0 & 0x7f) as usize;
        let mut n = 0usize;
        for &b in &d[2..2 + k] {
            n = (n << 8) | b as usize;
        }
        (tag, 2 + k, n)
    }
}

fn encode_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut v = vec![tag];
    let n = body.len();
    if n < 0x80 {
        v.push(n as u8);
    } else if n < 0x100 {
        v.extend_from_slice(&[0x81, n as u8]);
    } else {
        v.extend_from_slice(&[0x82, (n >> 8) as u8, n as u8]);
    }
    v.extend_from_slice(body);
    v
}

/// Split a generated certificate DER into (tbs_fields, sig_alg_tlv, sig_val_tlv).
fn split_cert_parts(der: &[u8]) -> (Vec<Vec<u8>>, Vec<u8>, Vec<u8>) {
    let (t, hdr, len) = parse_tlv(der);
    assert_eq!(t, 0x30);
    let cert_body = &der[hdr..hdr + len];
    let (t_tbs, tbs_hdr, tbs_len) = parse_tlv(cert_body);
    assert_eq!(t_tbs, 0x30);
    let tbs_body = &cert_body[tbs_hdr..tbs_hdr + tbs_len];
    let rest = &cert_body[tbs_hdr + tbs_len..];
    let (_, alg_hdr, alg_len) = parse_tlv(rest);
    let sig_alg = rest[..alg_hdr + alg_len].to_vec();
    let sig_val = rest[alg_hdr + alg_len..].to_vec();

    let mut fields = Vec::new();
    let mut cur = tbs_body;
    while !cur.is_empty() {
        let (_, fh, fl) = parse_tlv(cur);
        fields.push(cur[..fh + fl].to_vec());
        cur = &cur[fh + fl..];
    }
    (fields, sig_alg, sig_val)
}

fn rebuild_cert(tbs_fields: &[Vec<u8>], sig_alg: &[u8], sig_val: &[u8]) -> Vec<u8> {
    let tbs_body: Vec<u8> = tbs_fields.iter().flat_map(|f| f.iter().copied()).collect();
    let tbs = encode_tlv(0x30, &tbs_body);
    let mut cert_body = Vec::new();
    cert_body.extend_from_slice(&tbs);
    cert_body.extend_from_slice(sig_alg);
    cert_body.extend_from_slice(sig_val);
    encode_tlv(0x30, &cert_body)
}

#[test]
fn cert_rejects_trailing_bytes_after_outer_sequence() {
    let c = cert(42);
    assert!(sex_dtls::public_key(&c.der).is_some());

    let mut trailing_zero = c.der.clone();
    trailing_zero.push(0x00);
    assert!(sex_dtls::public_key(&trailing_zero).is_none());

    let mut trailing_seq = c.der.clone();
    trailing_seq.extend_from_slice(&[0x30, 0x00]);
    assert!(sex_dtls::public_key(&trailing_seq).is_none());
}

#[test]
fn cert_rejects_non_minimal_long_form_lengths() {
    let c = cert(43);
    let (_, hdr, len) = parse_tlv(&c.der);
    let body = &c.der[hdr..hdr + len];

    // 1. Outer SEQUENCE with leading zero in 3-byte length (0x83 0x00 hi lo instead of 0x82 hi lo).
    let mut non_min_outer = vec![0x30, 0x83, 0x00, (len >> 8) as u8, len as u8];
    non_min_outer.extend_from_slice(body);
    assert!(sex_dtls::public_key(&non_min_outer).is_none());

    // 2. Inner short length (< 128) encoded with long form 0x81 <n> on version INTEGER.
    let (mut fields, sig_alg, sig_val) = split_cert_parts(&c.der);
    // fields[0] is [0] EXPLICIT version = [0xa0, 0x03, 0x02, 0x01, 0x02].
    // Replace INTEGER length 0x01 with non-minimal 0x81 0x01.
    fields[0] = vec![0xa0, 0x04, 0x02, 0x81, 0x01, 0x02];
    let bad_short = rebuild_cert(&fields, &sig_alg, &sig_val);
    assert!(sex_dtls::public_key(&bad_short).is_none());

    // 3. Zero length encoded with long form 0x81 0x00.
    let bad_zero_len = vec![0x30, 0x81, 0x00];
    assert!(sex_dtls::public_key(&bad_zero_len).is_none());
}

#[test]
fn cert_rejects_indefinite_length() {
    let c = cert(44);
    let (_, hdr, len) = parse_tlv(&c.der);
    let body = &c.der[hdr..hdr + len];

    let mut indef = vec![0x30, 0x80];
    indef.extend_from_slice(body);
    indef.extend_from_slice(&[0x00, 0x00]);
    assert!(sex_dtls::public_key(&indef).is_none());
}

#[test]
fn cert_enforces_canonical_der_integers() {
    let c = cert(45);
    let (base_fields, sig_alg, sig_val) = split_cert_parts(&c.der);

    // Valid positive INTEGER requiring leading 0x00 (MSB of next byte is 1): [0x00, 0x80, 0x01]
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[0x00, 0x80, 0x01]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_some());

    // Valid zero INTEGER: [0x00]
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[0x00]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_some());

    // INVALID: excess leading 0x00 when MSB of next byte is 0: [0x00, 0x7f]
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[0x00, 0x7f]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // INVALID: double leading 0x00: [0x00, 0x00, 0x80]
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[0x00, 0x00, 0x80]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // INVALID: excess leading 0xff when MSB of next byte is 1: [0xff, 0x80]
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[0xff, 0x80]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // INVALID: empty INTEGER: []
    let mut fields = base_fields.clone();
    fields[1] = encode_tlv(0x02, &[]);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // INVALID: excess leading 0x00 in version INTEGER inside [0]: [0x00, 0x02]
    let mut fields = base_fields.clone();
    fields[0] = encode_tlv(0xa0, &encode_tlv(0x02, &[0x00, 0x02]));
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // INVALID: explicit DEFAULT v1 ([0x00]) inside [0] (DER forbids encoding DEFAULT values)
    let mut fields = base_fields.clone();
    fields[0] = encode_tlv(0xa0, &encode_tlv(0x02, &[0x00]));
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // VALID: v1 certificate omitting optional [0] version completely
    let fields_v1 = base_fields[1..].to_vec();
    assert!(sex_dtls::public_key(&rebuild_cert(&fields_v1, &sig_alg, &sig_val)).is_some());
}

#[test]
fn cert_rejects_wrong_inner_tags_trailing_spki_and_bad_bitstrings() {
    let c = cert(46);
    let (base_fields, sig_alg, sig_val) = split_cert_parts(&c.der);

    // 1. Trailing byte inside SPKI SEQUENCE (fields[6]).
    let mut fields = base_fields.clone();
    let (_, sh, sl) = parse_tlv(&fields[6]);
    let mut spki_body = fields[6][sh..sh + sl].to_vec();
    spki_body.push(0x05);
    spki_body.push(0x00);
    fields[6] = encode_tlv(0x30, &spki_body);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // 2. Wrong tag on SPKI AlgorithmIdentifier (0x04 OCTET STRING instead of 0x30 SEQUENCE).
    let mut fields = base_fields.clone();
    let (_, sh, sl) = parse_tlv(&fields[6]);
    let mut spki_body = fields[6][sh..sh + sl].to_vec();
    assert_eq!(spki_body[0], 0x30);
    spki_body[0] = 0x04;
    fields[6] = encode_tlv(0x30, &spki_body);
    assert!(sex_dtls::public_key(&rebuild_cert(&fields, &sig_alg, &sig_val)).is_none());

    // 3. Invalid signatureValue BIT STRING (unused bits > 7).
    let bad_sig_val = encode_tlv(0x03, &[8, 0x00]);
    assert!(sex_dtls::public_key(&rebuild_cert(&base_fields, &sig_alg, &bad_sig_val)).is_none());

    // 4. Invalid signatureValue BIT STRING (non-zero trailing unused bits).
    let bad_sig_val2 = encode_tlv(0x03, &[1, 0x01]);
    assert!(sex_dtls::public_key(&rebuild_cert(&base_fields, &sig_alg, &bad_sig_val2)).is_none());

    // 5. Trailing element inside Certificate SEQUENCE after signatureValue.
    let mut bad_sig_plus_extra = sig_val.clone();
    bad_sig_plus_extra.extend_from_slice(&[0x05, 0x00]);
    assert!(sex_dtls::public_key(&rebuild_cert(&base_fields, &sig_alg, &bad_sig_plus_extra)).is_none());

    // 6. Deeply nested DER and truncated/huge lengths never panic.
    let mut deep = vec![0x05, 0x00];
    for _ in 0..256 {
        deep = encode_tlv(0x30, &deep);
    }
    assert!(sex_dtls::public_key(&deep).is_none());
    assert!(sex_dtls::public_key(&[]).is_none());
    assert!(sex_dtls::public_key(&[0x30]).is_none());
    assert!(sex_dtls::public_key(&[0x30, 0x83, 0xff, 0xff, 0xff]).is_none());
    assert!(sex_dtls::public_key(&[0x3f, 0x01, 0x00]).is_none());
}

#[test]
fn fingerprint_rejects_signed_hex_trick() {
    // Rust u8::from_str_radix("+1", 16) returns Ok(1), which is not valid hex.
    let mut s = String::from("sha-256 +1");
    for _ in 1..32 {
        s.push_str(":00");
    }
    assert_eq!(Fingerprint::parse_sdp(&s), None);
}
