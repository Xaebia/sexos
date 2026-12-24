// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for WPA3-SAE transition/downgrade protection and 802.1X
//! EAP-TTLS / PEAP framing with fail-closed X.509 P-256 certificate validation.

use p256::elliptic_curve::bigint::U256;
use p256::elliptic_curve::ff::PrimeField;
use p256::elliptic_curve::ops::Reduce;
use p256::elliptic_curve::point::AffineCoordinates;
use p256::elliptic_curve::sec1::ToEncodedPoint;
use p256::{ProjectivePoint, Scalar};
use sha2::{Digest, Sha256};
use sex_wifi::eap::{
    build_eapol_start, derive_eap_msk, encode_eap_tls_payload, EapError, EapMethod, EapState,
    EapSupplicant, ServerCertPolicy, EAP_FAILURE, EAP_REQUEST, EAP_RESPONSE, EAP_SUCCESS,
    EAP_TYPE_IDENTITY, EAP_TYPE_NAK, EAP_TYPE_PEAP, EAP_TYPE_TLS, EAP_TYPE_TTLS, FLAG_START,
};
use sex_wifi::eapol::{self, Akm, GroupKey, Supplicant};
use sex_wifi::ieee80211::{self as w, OwnAkm, Security};
use sex_wifi::wpa3_sae::{negotiate_akm, ApSecurityOffer, OfferedAkm, SaeError, SecurityPolicy, Wpa3PinCache};

struct SigningKey {
    d: Scalar,
}

impl SigningKey {
    fn from_slice(bytes: &[u8]) -> Result<Self, ()> {
        let arr: [u8; 32] = bytes.try_into().map_err(|_| ())?;
        let d: Option<Scalar> = Scalar::from_repr(arr.into()).into();
        Ok(Self { d: d.ok_or(())? })
    }

    fn pub_sec1(&self) -> Vec<u8> {
        (ProjectivePoint::GENERATOR * self.d).to_affine().to_encoded_point(false).as_bytes().to_vec()
    }

    fn sign_der(&self, msg: &[u8]) -> Vec<u8> {
        let digest = Sha256::digest(msg);
        let z = <Scalar as Reduce<U256>>::reduce_bytes(&digest);
        // Deterministic test nonce k derived from key + digest
        let k_hash = Sha256::new().chain_update(self.d.to_bytes()).chain_update(digest).finalize();
        let k = <Scalar as Reduce<U256>>::reduce_bytes(&k_hash);
        let r_pt = (ProjectivePoint::GENERATOR * k).to_affine();
        let r = <Scalar as Reduce<U256>>::reduce_bytes(&r_pt.x());
        let k_inv: Scalar = Option::from(k.invert()).unwrap();
        let s = k_inv * (z + r * self.d);

        fn der_int(bytes: &[u8]) -> Vec<u8> {
            let mut trimmed = bytes;
            while trimmed.len() > 1 && trimmed[0] == 0 {
                trimmed = &trimmed[1..];
            }
            let mut v = Vec::new();
            if trimmed[0] & 0x80 != 0 {
                v.push(0);
            }
            v.extend_from_slice(trimmed);
            tlv(0x02, &v)
        }
        let r_der = der_int(&r.to_bytes());
        let s_der = der_int(&s.to_bytes());
        tlv(0x30, &[r_der, s_der].concat())
    }
}

fn tlv(tag: u8, val: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    if val.len() < 128 {
        out.push(val.len() as u8);
    } else if val.len() < 256 {
        out.push(0x81);
        out.push(val.len() as u8);
    } else {
        out.push(0x82);
        out.extend_from_slice(&(val.len() as u16).to_be_bytes());
    }
    out.extend_from_slice(val);
    out
}

fn rdn(cn: &str) -> Vec<u8> {
    // SEQUENCE { SET { SEQUENCE { OID 2.5.4.3, UTF8String cn } } }
    let oid = tlv(0x06, &[0x55, 0x04, 0x03]);
    let val = tlv(0x0C, cn.as_bytes());
    let atv = tlv(0x30, &[oid, val].concat());
    let set = tlv(0x31, &atv);
    tlv(0x30, &set)
}

fn spki_p26(key: &SigningKey) -> Vec<u8> {
    let alg_oid = tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01]);
    let curve_oid = tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07]);
    let alg = tlv(0x30, &[alg_oid, curve_oid].concat());
    let mut bits = vec![0u8];
    bits.extend_from_slice(&key.pub_sec1());
    let pk = tlv(0x03, &bits);
    tlv(0x30, &[alg, pk].concat())
}

fn ext_basic_constraints(is_ca: bool) -> Vec<u8> {
    let oid = tlv(0x06, &[0x55, 0x1d, 0x13]);
    let inner = if is_ca { tlv(0x30, &tlv(0x01, &[0xff])) } else { tlv(0x30, &[]) };
    tlv(0x30, &[oid, tlv(0x04, &inner)].concat())
}

fn ext_eku_server_auth() -> Vec<u8> {
    let oid = tlv(0x06, &[0x55, 0x1d, 0x25]);
    let sa_oid = tlv(0x06, &[0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]);
    let seq = tlv(0x30, &sa_oid);
    tlv(0x30, &[oid, tlv(0x04, &seq)].concat())
}

fn ext_san_dns(dns: &str) -> Vec<u8> {
    let oid = tlv(0x06, &[0x55, 0x1d, 0x11]);
    let gn = tlv(0x82, dns.as_bytes());
    let seq = tlv(0x30, &gn);
    tlv(0x30, &[oid, tlv(0x04, &seq)].concat())
}

fn build_cert(
    subject_cn: &str,
    issuer_cn: &str,
    not_before: &str,
    not_after: &str,
    subject_key: &SigningKey,
    issuer_key: &SigningKey,
    is_ca: bool,
    san_dns: Option<&str>,
) -> Vec<u8> {
    let ver = tlv(0xA0, &tlv(0x02, &[0x02]));
    let serial = tlv(0x02, &[0x01]);
    let sig_alg = tlv(0x30, &tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02]));
    let issuer = rdn(issuer_cn);
    let validity = tlv(0x30, &[tlv(0x17, not_before.as_bytes()), tlv(0x17, not_after.as_bytes())].concat());
    let subject = rdn(subject_cn);
    let spki = spki_p26(subject_key);

    let mut exts = Vec::new();
    exts.extend_from_slice(&ext_basic_constraints(is_ca));
    if !is_ca {
        exts.extend_from_slice(&ext_eku_server_auth());
    }
    if let Some(d) = san_dns {
        exts.extend_from_slice(&ext_san_dns(d));
    }
    let exts_wrap = tlv(0xA3, &tlv(0x30, &exts));

    let mut tbs_body = Vec::new();
    tbs_body.extend_from_slice(&ver);
    tbs_body.extend_from_slice(&serial);
    tbs_body.extend_from_slice(&sig_alg);
    tbs_body.extend_from_slice(&issuer);
    tbs_body.extend_from_slice(&validity);
    tbs_body.extend_from_slice(&subject);
    tbs_body.extend_from_slice(&spki);
    tbs_body.extend_from_slice(&exts_wrap);
    let tbs = tlv(0x30, &tbs_body);

    let sig_der = issuer_key.sign_der(&tbs);
    let mut sig_bits = vec![0u8];
    sig_bits.extend_from_slice(&sig_der);
    let sig_tlv = tlv(0x03, &sig_bits);

    tlv(0x30, &[tbs, sig_alg, sig_tlv].concat())
}

fn wrap_eap_request(id: u8, eap_type: u8, payload: &[u8]) -> Vec<u8> {
    let eap_len = 5 + payload.len();
    let mut out = vec![2u8, 0, (eap_len >> 8) as u8, eap_len as u8, EAP_REQUEST, id, (eap_len >> 8) as u8, eap_len as u8, eap_type];
    out.extend_from_slice(payload);
    out
}

fn wrap_eap_status(code: u8, id: u8) -> Vec<u8> {
    vec![2, 0, 0, 4, code, id, 0, 4]
}

#[test]
fn wpa3_transition_mode_prefers_sae_and_rejects_downgrade_and_transition_disable() {
    let mut rsn_buf = [0u8; 32];
    let n = w::own_rsn_akm(OwnAkm::EapSha256, true, &mut rsn_buf);
    let parsed_eap = w::parse_rsn(&rsn_buf[2..n]).unwrap();
    assert_eq!(parsed_eap.security(), Security::Wpa3Enterprise);

    // Beacon with WPA3 Transition + MFPC=1 + Transition Disable IE
    let mut frame = vec![0u8; 24 + 12];
    frame[0] = 0x80; // beacon
    frame[16..22].copy_from_slice(&[0xaa; 6]);
    frame[34..36].copy_from_slice(&0x0011u16.to_le_bytes()); // privacy
    frame.extend_from_slice(&[0, 4, b'C', b'o', b'r', b'p']);
    frame.extend_from_slice(&[3, 1, 36]);
    // RSN IE: PSK + SAE + MFPC
    let rsn_body: &[u8] = &[
        1, 0,
        0x00, 0x0f, 0xac, 4,
        1, 0, 0x00, 0x0f, 0xac, 4,
        2, 0, 0x00, 0x0f, 0xac, 2, 0x00, 0x0f, 0xac, 8,
        0x80, 0x00, // MFPC
    ];
    frame.push(48);
    frame.push(rsn_body.len() as u8);
    frame.extend_from_slice(rsn_body);
    // WFA Transition Disable IE (bit 0 = WPA3-Personal)
    frame.extend_from_slice(&[221, 5, 0x50, 0x6f, 0x9a, 0x20, 0x01]);

    let bss = w::parse_bss(&frame).unwrap();
    assert_eq!(bss.security, Security::Wpa3Transition);
    assert!(bss.transition_disabled);

    let mut akm_buf = [OfferedAkm::Open; 8];
    let offered = bss.offered_akms(&mut akm_buf);
    let offer = ApSecurityOffer {
        offered_akms: offered,
        mfp_capable: bss.rsn.mfpc,
        mfp_required: bss.rsn.mfpr,
        transition_disabled: bss.transition_disabled,
    };
    // Because transition_disabled is true, MFPR=false must be rejected!
    assert_eq!(negotiate_akm(SecurityPolicy::Wpa3Transition, &offer), Err(SaeError::MfpRequired));

    // With MFPR=true, SAE is chosen (never downgraded to PSK).
    let offer_ok = ApSecurityOffer { mfp_required: true, ..offer };
    assert_eq!(negotiate_akm(SecurityPolicy::Wpa3Transition, &offer_ok), Ok(OfferedAkm::Sae));
}

#[test]
fn wpa3_pin_cache_rotates_fifo_and_blocks_downgrade_bypass() {
    let mut pins = Wpa3PinCache::new();
    for i in 0..16u8 {
        let ssid = format!("net-{:02}", i);
        pins.pin(ssid.as_bytes());
    }
    assert!(pins.is_pinned(b"net-00"));
    assert!(pins.is_pinned(b"net-15"));

    // 17th pin evicts net-00 (slot 0); 18th evicts net-01 (slot 1), keeping net-16.
    pins.pin(b"net-16");
    assert!(!pins.is_pinned(b"net-00"));
    assert!(pins.is_pinned(b"net-01"));
    assert!(pins.is_pinned(b"net-16"));

    pins.pin(b"net-17");
    assert!(!pins.is_pinned(b"net-01"));
    assert!(pins.is_pinned(b"net-16"));
    assert!(pins.is_pinned(b"net-17"));

    let make_beacon = |ssid: &[u8], rsn: Option<&[u8]>| -> w::Bss {
        let mut frame = vec![0u8; 24 + 12];
        frame[0] = 0x80;
        frame[16..22].copy_from_slice(&[0xbb; 6]);
        if rsn.is_some() {
            frame[34..36].copy_from_slice(&0x0011u16.to_le_bytes());
        }
        frame.push(0);
        frame.push(ssid.len() as u8);
        frame.extend_from_slice(ssid);
        frame.extend_from_slice(&[3, 1, 36]);
        if let Some(body) = rsn {
            frame.push(48);
            frame.push(body.len() as u8);
            frame.extend_from_slice(body);
        }
        w::parse_bss(&frame).unwrap()
    };

    // Pinned SSID downgraded to Open beacon must be rejected!
    let evil_open = make_beacon(b"net-17", None);
    assert_eq!(pins.evaluate_bss(&evil_open), Err(SaeError::DowngradeRejected));

    // Pinned SSID downgraded to WPA2-Personal beacon must be rejected!
    let wpa2_rsn: &[u8] = &[1, 0, 0x00, 0x0f, 0xac, 4, 1, 0, 0x00, 0x0f, 0xac, 4, 1, 0, 0x00, 0x0f, 0xac, 2, 0x80, 0x00];
    let evil_wpa2 = make_beacon(b"net-17", Some(wpa2_rsn));
    assert_eq!(pins.evaluate_bss(&evil_wpa2), Err(SaeError::DowngradeRejected));

    // Pinned SSID claiming WPA3-Transition without MFPR must be rejected!
    let trans_no_mfpr: &[u8] = &[
        1, 0, 0x00, 0x0f, 0xac, 4, 1, 0, 0x00, 0x0f, 0xac, 4,
        2, 0, 0x00, 0x0f, 0xac, 2, 0x00, 0x0f, 0xac, 8, 0x80, 0x00,
    ];
    let evil_trans = make_beacon(b"net-17", Some(trans_no_mfpr));
    assert_eq!(pins.evaluate_bss(&evil_trans), Err(SaeError::MfpRequired));

    // Pinned SSID with SAE + MFPR succeeds and selects SAE!
    let trans_mfpr: &[u8] = &[
        1, 0, 0x00, 0x0f, 0xac, 4, 1, 0, 0x00, 0x0f, 0xac, 4,
        2, 0, 0x00, 0x0f, 0xac, 2, 0x00, 0x0f, 0xac, 8, 0xc0, 0x00,
    ];
    let ok_trans = make_beacon(b"net-17", Some(trans_mfpr));
    assert_eq!(pins.evaluate_bss(&ok_trans), Ok(true));
}

#[test]
fn eap_cert_boundary_fails_closed_without_trusted_ca_or_bad_cert() {
    let ca_key = SigningKey::from_slice(&[0x11; 32]).unwrap();
    let foreign_key = SigningKey::from_slice(&[0x22; 32]).unwrap();
    let srv_key = SigningKey::from_slice(&[0x33; 32]).unwrap();

    let ca_der = build_cert("SexOS Root CA", "SexOS Root CA", "250101000000Z", "300101000000Z", &ca_key, &ca_key, true, None);
    let ca_expired_der = build_cert("SexOS Root CA", "SexOS Root CA", "200101000000Z", "220101000000Z", &ca_key, &ca_key, true, None);
    let leaf_valid = build_cert("radius.corp.example", "SexOS Root CA", "250101000000Z", "300101000000Z", &srv_key, &ca_key, false, Some("radius.corp.example"));
    let leaf_foreign = build_cert("radius.corp.example", "Evil CA", "250101000000Z", "300101000000Z", &srv_key, &foreign_key, false, Some("radius.corp.example"));
    let leaf_expired = build_cert("radius.corp.example", "SexOS Root CA", "200101000000Z", "220101000000Z", &srv_key, &ca_key, false, Some("radius.corp.example"));
    let leaf_wrong_host = build_cert("other.example", "SexOS Root CA", "250101000000Z", "300101000000Z", &srv_key, &ca_key, false, Some("other.example"));

    let now = 1_760_000_000u64; // 2025-10-09 UTC

    // 1. Missing CA fails closed before construction.
    assert_eq!(
        EapSupplicant::new(EapMethod::TtlsPap, b"alice@corp", b"s3cr3t", &ServerCertPolicy {
            ca_der: &[],
            expected_server_name: "radius.corp.example",
            now_unix_secs: now,
        }).err(),
        Some(EapError::MissingTrustedCa)
    );

    // 1b. Expired trusted CA fails closed even when leaf certificate is valid.
    assert_eq!(
        sex_wifi::eap::verify_server_cert(
            &ServerCertPolicy {
                ca_der: &ca_expired_der,
                expected_server_name: "radius.corp.example",
                now_unix_secs: now,
            },
            &leaf_valid,
        ),
        Err(EapError::CertificateExpired)
    );

    // 2. Foreign CA, expired cert, wrong SAN all fail closed and block Phase 2 credentials.
    for (bad_leaf, expected_err) in [
        (&leaf_foreign, EapError::UntrustedCa),
        (&leaf_expired, EapError::CertificateExpired),
        (&leaf_wrong_host, EapError::HostnameMismatch),
    ] {
        let mut sup = EapSupplicant::new(EapMethod::PeapGtc, b"alice@corp", b"s3cr3t", &ServerCertPolicy {
            ca_der: &ca_der,
            expected_server_name: "radius.corp.example",
            now_unix_secs: now,
        }).unwrap();
        let mut out = [0u8; 512];
        assert!(sup.on_eapol(&wrap_eap_request(1, EAP_TYPE_IDENTITY, &[]), &mut out).is_ok());
        let mut start_tls = [0u8; 8];
        let sn = encode_eap_tls_payload(FLAG_START, None, &[], &mut start_tls).unwrap();
        assert!(sup.on_eapol(&wrap_eap_request(2, EAP_TYPE_PEAP, &start_tls[..sn]), &mut out).is_ok());

        assert_eq!(sup.verify_peer_certificate(bad_leaf), Err(expected_err));
        assert_eq!(sup.state, EapState::Failed(expected_err));
        let mut p2 = [0u8; 128];
        assert_eq!(sup.build_phase2_payload(3, &mut p2), Err(EapError::CertNotVerified));
        assert_eq!(sup.on_eapol(&wrap_eap_status(EAP_SUCCESS, 4), &mut out), Err(expected_err));
        assert_eq!(sup.pmk(), None);
    }

    // 3. Valid CA + leaf completes EAP-TTLS, derives MSK -> PMK, and completes 4-way handshake!
    let mut sup = EapSupplicant::new(EapMethod::TtlsPap, b"alice@corp", b"s3cr3t", &ServerCertPolicy {
        ca_der: &ca_der,
        expected_server_name: "radius.corp.example",
        now_unix_secs: now,
    }).unwrap();

    let mut start = [0u8; 4];
    assert_eq!(build_eapol_start(&mut start), Ok(4));
    let mut out = [0u8; 512];
    let n = sup.on_eapol(&wrap_eap_request(1, EAP_TYPE_IDENTITY, &[]), &mut out).unwrap();
    assert_eq!(out[4], EAP_RESPONSE);
    assert_eq!(out[8], EAP_TYPE_IDENTITY);
    assert_eq!(&out[9..n], b"alice@corp");

    // Unsupported method triggers EAP-NAK suggesting EAP-TTLS (21)
    let n_nak = sup.on_eapol(&wrap_eap_request(2, EAP_TYPE_TLS, &[FLAG_START]), &mut out).unwrap();
    assert_eq!(out[8], EAP_TYPE_NAK);
    assert_eq!(&out[9..n_nak], &[EAP_TYPE_TTLS]);

    let mut ttls_start = [0u8; 8];
    let sn = encode_eap_tls_payload(FLAG_START, None, &[], &mut ttls_start).unwrap();
    assert!(sup.on_eapol(&wrap_eap_request(3, EAP_TYPE_TTLS, &ttls_start[..sn]), &mut out).is_ok());

    // Cannot emit Phase 2 AVPs prior to cert check
    let mut avps = [0u8; 256];
    assert_eq!(sup.build_phase2_payload(4, &mut avps), Err(EapError::CertNotVerified));

    // Verify authentic cert, emit Diameter AVPs, install TLS keys, accept EAP-Success
    sup.verify_peer_certificate(&leaf_valid).unwrap();
    let avp_len = sup.build_phase2_payload(4, &mut avps).unwrap();
    assert!(avp_len >= 16);
    assert_eq!(&avps[0..4], &1u32.to_be_bytes()); // AVP_USER_NAME

    let msk = derive_eap_msk(&[0x55; 48], &[0x66; 32], &[0x77; 32]);
    sup.install_tls_session_keys(&[0x55; 48], &[0x66; 32], &[0x77; 32]).unwrap();
    assert_eq!(sup.on_eapol(&wrap_eap_status(EAP_SUCCESS, 5), &mut out), Ok(0));
    assert_eq!(sup.state, EapState::Authenticated);
    let pmk = sup.pmk().unwrap();
    assert_eq!(pmk, msk[..32]);

    // Feed MSK-derived PMK into EAPOL-Key 4-way handshake (`Akm::EapSha256`)
    let aa = [0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0xee];
    let spa = [0x02, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mut own_rsn = [0u8; 32];
    let own_len = w::own_rsn_akm(OwnAkm::EapSha256, true, &mut own_rsn);
    let mut eap_sup = Supplicant::new(Akm::EapSha256, pmk, aa, spa, [0x99; 32], &own_rsn[..own_len], &own_rsn[..own_len]);
    let mut m1 = [0u8; eapol::MAX_FRAME];
    let m1_len = eapol::authenticator::message1(&mut m1, Akm::EapSha256, 1, &[0x44; 32]);
    let mut m2 = [0u8; eapol::MAX_FRAME];
    let (m2_len, _) = eap_sup.receive(&m1[..m1_len], &mut m2).unwrap();
    let (ptk, _) = eapol::authenticator::check_message2(&m2[..m2_len], Akm::EapSha256, &pmk, &aa, &spa, &[0x44; 32]).unwrap();
    let mut m3 = [0u8; eapol::MAX_FRAME];
    let gtk = GroupKey { id: 1, key: [0x88; 16], rsc: 0 };
    let m3_len = eapol::authenticator::message3(&mut m3, Akm::EapSha256, &ptk, 2, &[0x44; 32], &own_rsn[..own_len], &gtk, None);
    let mut m4 = [0u8; eapol::MAX_FRAME];
    let (m4_len, install) = eap_sup.receive(&m3[..m3_len], &mut m4).unwrap();
    assert!(m4_len > 0);
    assert_eq!(install.pairwise, Some(ptk.tk));
    assert_eq!(install.group, Some(gtk));
    assert_eq!(eap_sup.state, eapol::State::Done);
    eapol::authenticator::check_message4(&m4[..m4_len], Akm::EapSha256, &ptk).unwrap();

    // Ensure EAP_FAILURE fails closed too.
    let mut sup2 = EapSupplicant::new(EapMethod::PeapMschapv2, b"bob", b"pw", &ServerCertPolicy {
        ca_der: &ca_der,
        expected_server_name: "radius.corp.example",
        now_unix_secs: now,
    }).unwrap();
    assert_eq!(sup2.on_eapol(&wrap_eap_status(EAP_FAILURE, 9), &mut out), Err(EapError::PeerRejected));
}
